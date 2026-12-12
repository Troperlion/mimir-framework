#pragma once
#include <algorithm>
#include <cstddef>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

// Working-set bounds for dataset preparation, independent of corpus size.
// A single indivisible word may exceed a block's byte target. These are buffer
// budgets, not a limit on total model/process RSS.
namespace TokenizerMemoryBudget {
constexpr size_t max_workers = 8;
constexpr size_t scan_block_bytes = 64 * 1024;
constexpr size_t max_scan_jobs = 8;
constexpr size_t max_scan_input_bytes = 1024 * 1024;
constexpr size_t bpe_block_words = 256;
constexpr size_t bpe_source_bytes = 64 * 1024;
constexpr size_t bpe_decoded_bytes = 256 * 1024;
constexpr size_t sqlite_cache_kib = 8192;
constexpr size_t bpe_commit_max_blocks = 64;
constexpr size_t bpe_commit_interval_ms = 1000;
constexpr size_t bpe_pending_pairs = 4096;
inline size_t workers(size_t requested) {
    return std::max<size_t>(1, std::min(requested, max_workers));
}
inline void releaseUnusedHeap() {
#if defined(__GLIBC__)
    // Worker arenas can otherwise retain completed block dictionaries even
    // after all objects and threads have been destroyed.
    ::malloc_trim(0);
#endif
}
struct ReleaseOnExit {
    ~ReleaseOnExit() { releaseUnusedHeap(); }
};
}
