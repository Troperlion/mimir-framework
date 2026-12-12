#ifdef NDEBUG
#undef NDEBUG
#endif
#include "TokenizerPreparationCache.hpp"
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
                      ("mimir-tokenizer-buffer-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};
    const auto path = root / "preparation.buffer";
    Tokenizer::BPECounts counts;
    Tokenizer initial(64);
    initial.countBPEText(
        "bananas bananas banana banana alphabet alphabet abacaba abacaba ΩΩΩΩ ΩΩΩΩ", counts);
    const json state = {{"identity", "test"}, {"phase", "bpe"}, {"bpe_completed", 0}};
    {
        TokenizerPreparationCache cache(path);
        cache.save(state, initial, counts);
        bool locked = false;
        try {
            TokenizerPreparationCache competing(path);
        } catch (const std::exception &) {
            locked = true;
        }
        assert(locked);
        // A half-written temporary file cannot replace the committed snapshot.
        std::ofstream(path.string() + ".tmp") << "incomplete";
        json restored;
        Tokenizer::BPECounts restored_counts;
        std::string reason;
        assert(cache.load("test", restored, restored_counts, reason));
        assert(restored.at("tokenizer") == initial.to_json() && restored_counts == counts);
        assert(!cache.load("changed", restored, restored_counts, reason));
        assert(reason.find("changed") != std::string::npos);
    }
    Tokenizer reference = initial;
    reference.learnBPEFromCounts(counts, 40, true, 1);
    {
        TokenizerPreparationCache cache(path);
        Tokenizer partial = initial;
        bool interrupted = false;
        try {
            partial.learnBPEFromCounts(counts, 40, true, 3, [&](size_t learned, bool done) {
                if (!done && learned == 5) {
                    auto current = state;
                    current["bpe_completed"] = learned;
                    cache.save(current, partial, counts);
                    throw std::runtime_error("simulated interruption");
                }
            });
        } catch (const std::exception &error) {
            interrupted = std::string(error.what()) == "simulated interruption";
        }
        assert(interrupted);
        json restored;
        Tokenizer::BPECounts restored_counts;
        std::string reason;
        assert(cache.load("test", restored, restored_counts, reason));
        Tokenizer resumed;
        resumed.from_json(restored.at("tokenizer"));
        resumed.learnBPEFromCounts(restored_counts, 40 - restored.at("bpe_completed").get<int>(),
                                   true, 2);
        assert(resumed.to_json() == reference.to_json());
        // Corrupt the committed payload: reject it without publishing any state.
        std::fstream corrupt(path, std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekg(-1, std::ios::end);
        char last = 0;
        corrupt.get(last);
        corrupt.seekp(-1, std::ios::end);
        corrupt.put(last ^ 1);
        corrupt.close();
        json untouched = {{"keep", true}};
        Tokenizer::BPECounts original = restored_counts;
        assert(!cache.load("test", untouched, restored_counts, reason));
        assert(untouched == json({{"keep", true}}) && restored_counts == original);
    }
    // More than 32*32 runs exercises bounded fan-in and multiple merge passes.
    const auto spool_path = root / "counts";
    uint64_t committed = 0;
    Tokenizer::BPECounts expected;
    {
        TokenizerCountsSpool spool(spool_path, 0);
        for (int i = 0; i < 1100; ++i) {
            Tokenizer::BPECounts block{{"shared", 1},
                                       {"word" + std::to_string(i % 173), size_t(i + 1)}};
            spool.append(block);
            for (const auto &item : block)
                expected[item.first] += item.second;
        }
        spool.sync();
        committed = spool.position();
        // An uncommitted tail must be discarded on resume, never counted twice.
        spool.append({{"discarded", 999}});
        spool.sync();
    }
    {
        TokenizerCountsSpool spool(spool_path, committed);
        Tokenizer::BPECounts actual;
        spool.loadCounts(actual);
        assert(actual == expected);
        Tokenizer::BPECounts releasable = actual;
        Tokenizer low_memory(64);
        low_memory.learnBPEFromCounts(releasable, 10, true, 2, [&](size_t learned, bool done) {
            if (!learned && !done) {
                releasable.clear();
                releasable.rehash(0);
            }
        });
        assert(releasable.empty());
        Tokenizer ordinary(64);
        ordinary.learnBPEFromCounts(actual, 10, true, 1);
        assert(low_memory.to_json() == ordinary.to_json());
    }
    const auto corrupt_spool = root / "corrupt-counts";
    fs::copy_file(spool_path, corrupt_spool);
    {
        std::fstream damage(corrupt_spool, std::ios::binary | std::ios::in | std::ios::out);
        damage.seekg(32);
        char byte = 0;
        damage.get(byte);
        damage.seekp(32);
        damage.put(byte ^ 1);
    }
    bool bad_counts = false;
    try {
        TokenizerCountsSpool corrupted(corrupt_spool, committed);
        Tokenizer::BPECounts output;
        corrupted.loadCounts(output);
    } catch (const std::exception &) {
        bad_counts = true;
    }
    assert(bad_counts);
#ifndef _WIN32
    int pipefd[2];
    assert(::pipe(pipefd) == 0);
    const auto child = ::fork();
    assert(child >= 0);
    if (child == 0) {
        ::close(pipefd[0]);
        TokenizerPreparationCache cache(path);
        cache.save(state, reference, counts);
        {
            std::ofstream out(path.string() + ".tmp");
            out << "writer killed before rename";
        }
        const char ready = '!';
        if (::write(pipefd[1], &ready, 1) != 1)
            ::_exit(2);
        for (;;)
            ::pause();
    }
    ::close(pipefd[1]);
    char ready = 0;
    assert(::read(pipefd[0], &ready, 1) == 1 && ready == '!');
    ::close(pipefd[0]);
    assert(::kill(child, SIGKILL) == 0);
    int status = 0;
    assert(::waitpid(child, &status, 0) == child && WIFSIGNALED(status));
    TokenizerPreparationCache after_kill(path);
    json restored;
    Tokenizer::BPECounts restored_counts;
    std::string reason;
    assert(after_kill.load("test", restored, restored_counts, reason));
    assert(restored["tokenizer"] == reference.to_json() && restored_counts == counts);
#endif
    std::cout
        << "TOKENIZER_PREPARATION_CACHE_OK atomic snapshot, integrity, lock release after SIGKILL, exact BPE continuation\n";
}
