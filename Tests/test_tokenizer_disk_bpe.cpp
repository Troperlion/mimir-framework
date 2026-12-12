#ifdef NDEBUG
#undef NDEBUG
#endif
#include "TokenizerCountsSpool.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#endif

int main() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() /
                      ("mimir-disk-bpe-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};
    Tokenizer initial(64);
    Tokenizer::BPECounts counts;
    initial.countBPEText(
        "bananas bananas banana banana aaaaaa aaaaaa alphabet alphabet ΩΩΩΩ ΩΩΩΩ ! ?", counts);
    // Enough distinct words to interrupt between preparation/index/apply blocks.
    for (size_t i = 0; i < 18000; ++i) {
        auto n = i;
        std::string suffix;
        do {
            suffix.push_back(char('a' + n % 26));
            n /= 26;
        } while (n);
        counts["bananas" + suffix] = i % 5 + 1;
    }
    // Cross the byte limits independently of the entry count, including one
    // indivisible word larger than a decoded block and multibyte symbols.
    counts[std::string(70000, 'a') + "Ω"] = 1;
    for (size_t i = 0; i < 260; ++i)
        counts[std::string(400, 'b') + std::to_string(i)] = 1;
    auto utf8 = [](unsigned n) {
        return std::string{char(0xc0 | (n >> 6)), char(0x80 | (n & 63))};
    };
    // More distinct pairs than the delta buffer: exercise bounded flushes and
    // cancellation of repeated positive/negative deltas in a transaction.
    for (unsigned a = 0; a < 80; ++a)
        for (unsigned b = 0; b < 80; ++b)
            counts["Ω" + utf8(0x400 + a) + utf8(0x500 + b)] = 1;
    Tokenizer reference = initial;
    reference.learnBPEFromCounts(counts, 12, true, 1);
    const auto journal = root / "counts";
    uint64_t committed = 0;
    {
        TokenizerCountsSpool spool(journal, 0);
        for (size_t i = 0; i < 1100; ++i)
            spool.append({{"shared", 1}});
        // Remove the shared test word from the learner's input parity fixture.
        counts["shared"] = 1100;
        spool.append(counts);
        counts["shared"] = 2200;
        spool.sync();
        committed = spool.position();
    }
    reference = initial;
    reference.learnBPEFromCounts(counts, 12, true, 1);
    // Interrupt external reduction after a committed group, then reuse the group.
    {
        TokenizerCountsSpool spool(journal, committed);
        bool cut = false;
        try {
            spool.visitCounts([](const std::string &, size_t) {},
                              [&](size_t group) {
                                  if (group == 2)
                                      throw std::runtime_error("cut");
                              });
        } catch (const std::runtime_error &e) {
            cut = std::string(e.what()) == "cut";
        }
        assert(cut);
        size_t first = 0;
        Tokenizer::BPECounts restored;
        spool.visitCounts(
            [&](const std::string &word, size_t frequency) { restored[word] = frequency; },
            [&](size_t group) {
                if (!first)
                    first = group;
            });
        assert(first == 3 && restored == counts);
    }
    for (const auto &phase : {"prepare", "index", "apply", "choose", "done"}) {
        const auto database = (root / (std::string(phase) + ".sqlite")).string();
        bool cut = false;
        {
            Tokenizer partial = initial;
            TokenizerCountsSpool spool(journal, committed);
            try {
                partial.learnBPEFromSpool(
                    spool, database, "test", 12, 3, [&](const std::string &stage, size_t cursor) {
                        if (stage == phase &&
                            (cursor > 0 || stage == "done" ||
                             (stage == "choose" && partial.getBPEMergeCount() > 0))) {
                            if (stage == "prepare" || stage == "index")
                                assert(cursor < counts.size());
                            throw std::runtime_error("cut");
                        }
                    });
            } catch (const std::runtime_error &e) {
                cut = std::string(e.what()) == "cut";
                if (!cut)
                    throw;
            }
        }
        assert(cut);
        Tokenizer resumed = initial;
        TokenizerCountsSpool spool(journal, committed);
        assert(resumed.learnBPEFromSpool(spool, database, "test", 12, 2) == counts.size());
        assert(resumed.to_json() == reference.to_json());
        assert(resumed.tokenizeBPE("bananas ΩΩΩΩ aaaaaa !") ==
               reference.tokenizeBPE("bananas ΩΩΩΩ aaaaaa !"));
    }
    // Existing BPE rules must be replayed exactly; a changed source identity
    // discards the derived database instead of accepting an unrelated tokenizer.
    {
        Tokenizer prefix = initial;
        prefix.learnBPEFromCounts(counts, 4, true, 1);
        Tokenizer expected = prefix;
        expected.learnBPEFromCounts(counts, 8, true, 1);
        Tokenizer resumed = prefix;
        TokenizerCountsSpool spool(journal, committed);
        resumed.learnBPEFromSpool(spool, (root / "prepare.sqlite").string(), "changed-input", 8, 2);
        assert(resumed.to_json() == expected.to_json());
    }
#ifndef _WIN32
    // SIGKILL after a durable block exercises real WAL recovery and lock release.
    int pipefd[2];
    assert(::pipe(pipefd) == 0);
    const auto child = ::fork();
    assert(child >= 0);
    if (child == 0) {
        ::close(pipefd[0]);
        Tokenizer partial = initial;
        TokenizerCountsSpool spool(journal, committed);
        partial.learnBPEFromSpool(spool, (root / "killed.sqlite").string(), "kill", 12, 2,
                                  [&](const std::string &phase, size_t cursor) {
                                      if (phase == "apply" && cursor > 0) {
                                          char ready = '!';
                                          if (::write(pipefd[1], &ready, 1) != 1)
                                              ::_exit(2);
                                          for (;;)
                                              ::pause();
                                      }
                                  });
        ::_exit(3);
    }
    ::close(pipefd[1]);
    char ready = 0;
    assert(::read(pipefd[0], &ready, 1) == 1 && ready == '!');
    ::close(pipefd[0]);
    assert(::kill(child, SIGKILL) == 0);
    int status = 0;
    assert(::waitpid(child, &status, 0) == child && WIFSIGNALED(status));
    Tokenizer recovered = initial;
    TokenizerCountsSpool spool(journal, committed);
    recovered.learnBPEFromSpool(spool, (root / "killed.sqlite").string(), "kill", 12, 2);
    assert(recovered.to_json() == reference.to_json());
#endif
    std::cout
        << "TOKENIZER_DISK_BPE_OK exact parity, reduction/preparation/index/merge/done recovery, SIGKILL WAL recovery\n";
}
