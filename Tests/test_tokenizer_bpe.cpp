#include "test_utils.hpp"

#include "Tokenizer.hpp"
#include "TokenizerScanWorkers.hpp"
#include "BPEParallelExecutor.hpp"
#include <cstdint>
#include <algorithm>

int main() {
    Tokenizer tok(512);

    const size_t v0 = tok.getVocabSize();

    // Train BPE on a tiny corpus with a very frequent pair: foo + bar.
    std::vector<std::string> corpus = {
        "foo bar foo bar foo bar",
        "foo bar baz",
        "foo bar",
    };

    tok.learnBPEFromCorpus(corpus, 10);
    const size_t v1 = tok.getVocabSize();

    // learnBPEFromCorpus should add at least one merged token when frequency>=2.
    TASSERT_TRUE(v1 > v0);

    // The merged token is a concatenation without separator: "foobar".
    {
        auto ids = tok.tokenizeBPE("foobar");
        TASSERT_TRUE(ids.size() >= 1);
        // Should not map to <UNK> if merge created token.
        TASSERT_TRUE(ids[0] != tok.getUnkId());
    }

    // Golden output from the full-recount learner: overlapping pairs must be
    // weighted per occurrence, while affected words are updated only once.
    Tokenizer overlapping(4096);
    const std::string text =
        "aaaaa aaaaa aaaaa abababa abababa banana banana banana éééé éééé bonjour bonjour bonjour\n";
    overlapping.learnBPEFromCorpus({text}, 1000);
    const auto encoded = overlapping.tokenizeBPE(text);
    uint64_t hash = 0;
    for (int id : encoded)
        hash = hash * 131 + id;
    TASSERT_TRUE(overlapping.getBPEMergeCount() == 20);
    TASSERT_TRUE(encoded.size() == 16);
    TASSERT_TRUE(hash == UINT64_C(13873373338714940693));

    // Streaming frequency accumulation must produce the same rules and IDs as
    // the ordinary corpus entry point, including repeated Unicode words.
    Tokenizer counted(4096);
    Tokenizer::BPECounts frequencies;
    counted.countBPEText(text, frequencies);
    counted.learnBPEFromCounts(frequencies, 1000);
    TASSERT_TRUE(counted.to_json()["bpe_merges"] == overlapping.to_json()["bpe_merges"]);
    TASSERT_TRUE(counted.tokenizeBPE(text) == encoded);
    Tokenizer covered(16);
    Tokenizer::BPECounts large_alphabet;
    covered.countBPEText("ΩΩΩΩ ΩΩΩΩ 漢字 漢字 αβγδεζηθικλμνξοπρστυφχψω @", large_alphabet);
    covered.learnBPEFromCounts(large_alphabet, 10, true);
    const auto unicode_ids = covered.tokenizeBPE("ΩΩΩΩ 漢字 αβγδεζηθικλμνξοπρστυφχψω @");
    TASSERT_TRUE(std::find(unicode_ids.begin(), unicode_ids.end(), covered.getUnkId()) ==
                 unicode_ids.end());
    TASSERT_TRUE(covered.getVocabSize() > 16);

    // Parallel normalization plus ordered vocabulary updates must match the
    // serial path, even when a raw word can equal a previously added BPE unit.
    Tokenizer serial_append = overlapping, parallel_append = overlapping;
    const std::vector<std::string> chunks = {"a Ω漢 漢Ω", "▁a ##a Ω漢", "🙂 a🙂 漢字"};
    TokenizerScanWorkers workers(parallel_append, false, 3);
    std::vector<std::future<TokenizerScanWorkers::Result>> pending;
    for (const auto &chunk : chunks) {
        pending.push_back(workers.submit(chunk));
        serial_append.appendMissingTokens(chunk);
    }
    for (auto &future : pending)
        parallel_append.appendNormalizedTokens(future.get().words);
    TASSERT_TRUE(serial_append.to_json() == parallel_append.to_json());

    // More than 64 distinct affected words exercises the parallel BPE merge path.
    Tokenizer::BPECounts stress;
    std::string probe;
    for (size_t i = 0; i < 2048; ++i) {
        const auto word = "commonprefixaaaa" + std::to_string(i) + "é漢";
        stress[word] = 1 + i % 7;
        if (i % 100 == 0)
            probe += word + " ";
    }
    Tokenizer one(4096), three(4096);
    one.learnBPEFromCounts(stress, 80, true, 1);
    three.learnBPEFromCounts(stress, 80, true, 3);
    TASSERT_TRUE(one.to_json() == three.to_json());
    TASSERT_TRUE(one.tokenizeBPE(probe) == three.tokenizeBPE(probe));
    one.learnBPEFromCounts(stress, 20, true, 1);
    three.learnBPEFromCounts(stress, 20, true, 3);
    TASSERT_TRUE(one.to_json() == three.to_json());
    BPEParallelExecutor failing(3);
    bool caught = false;
    try {
        failing.forEach(256, [](size_t i) {
            if (i == 5)
                throw std::runtime_error("expected worker failure");
        });
    } catch (const std::runtime_error &) {
        caught = true;
    }
    TASSERT_TRUE(caught);
    std::atomic<size_t> completed{0};
    failing.forEach(256, [&](size_t) { ++completed; });
    TASSERT_TRUE(completed == 256);

    // Encoding results must never survive vocabulary mutation or loading.
    Tokenizer restored(4096);
    restored.from_json(overlapping.to_json());
    TASSERT_TRUE(restored.tokenizeBPE(text) == encoded);
    overlapping.addToken("banana");
    TASSERT_TRUE(overlapping.tokenizeBPE("banana banana") != restored.tokenizeBPE("banana banana"));
    return 0;
}
