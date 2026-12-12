#pragma once
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace Mimir {
// Stable, counter-based routing. Each cycle visits every shard once; shard
// weights are deliberately equal, so small specialist shards remain visible.
struct CausalCorpusSampling {
    struct Location {
        size_t file;
        uint64_t offset;
    };
    static uint64_t mix(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static Location select(const std::vector<uint64_t> &sizes, uint64_t ordinal, uint64_t seed,
                           uint64_t budget) {
        if (sizes.empty() || !budget)
            throw std::invalid_argument("empty causal sampling domain");
        const size_t n = sizes.size();
        size_t stride = size_t(mix(seed) % n) + 1;
        while (std::gcd(stride, n) != 1)
            stride = stride % n + 1;
        const size_t file = (size_t(ordinal % n) * stride + size_t(mix(seed + 1) % n)) % n;
        if (!sizes[file])
            throw std::invalid_argument("empty causal shard");
        const uint64_t range = sizes[file] > budget ? sizes[file] - budget + 1 : 1;
        return {file, mix(seed ^ mix(ordinal)) % range};
    }
};
}
