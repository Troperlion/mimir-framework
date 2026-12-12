#pragma once
#include "Tokenizer.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace Mimir {
// A verified source is tokenized incrementally once, into resumable disk blocks.
// Each reader retains at most a source chunk, one lexical token and one token block.
class TextTokenCache {
  public:
    struct Stats {
        uint64_t source_bytes_read = 0, tokenized_bytes = 0, integrity_bytes_read = 0,
                 cache_hits = 0;
    };
    class Reader {
      public:
        ~Reader();
        Reader(Reader &&) noexcept;
        Reader &operator=(Reader &&) noexcept;
        std::vector<int> nextWindow(size_t sequence_length, int padding_id);
        void seekToken(uint64_t offset);
        uint64_t tellToken() const;
        uint64_t cachedTokens() const;
        bool complete() const;
        bool exhausted() const;
        const Stats &stats() const;

      private:
        struct Impl;
        explicit Reader(std::unique_ptr<Impl>);
        std::unique_ptr<Impl> impl_;
        friend class TextTokenCache;
    };
    TextTokenCache(const Tokenizer &tokenizer, std::filesystem::path directory,
                   size_t block_bytes = 256 * 1024, bool use_bpe = false);
    // POSIX readers hold an exclusive per-source cache lock until destruction.
    // Reuse the reader (seekToken) instead of reopening that source concurrently.
    std::unique_ptr<Reader> open(const std::filesystem::path &source,
                                 const std::string &expected_sha256 = "") const;

  private:
    const Tokenizer &tokenizer_;
    std::filesystem::path directory_;
    size_t block_bytes_;
    bool use_bpe_;
    std::string tokenizer_identity_;
    uint64_t tokenizer_revision_;
};
}
