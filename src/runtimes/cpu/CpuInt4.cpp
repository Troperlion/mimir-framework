#include "CpuInt4.hpp"
#include "SimdDispatch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if !defined(MIMIR_LOW_PRECISION_PORTABLE_ONLY) &&                                                 \
    (!defined(MIMIR_SIMD_ENABLED) || MIMIR_SIMD_ENABLED) &&                                        \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define MIMIR_INT4_NATIVE 1
#include <immintrin.h>
#else
#define MIMIR_INT4_NATIVE 0
#endif
namespace RuntimeCpuInt4 {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::invalid_argument("Packed INT4 matrix geometry overflow");
    return a * b;
}
float scalarDot(const float *a, const std::uint8_t *packed, std::size_t k) {
    float sum = 0;
    for (std::size_t d = 0; d < k; ++d) {
        const int q = int((packed[d / 2] >> (4 * (d % 2))) & 15) - 8;
        sum = std::fma(a[d], float(q), sum);
    }
    return sum;
}
#if MIMIR_INT4_NATIVE
__attribute__((target("avx2,fma"))) float avx2Dot(const float *a, const std::uint8_t *packed,
                                                  std::size_t k) {
    __m256 sum = _mm256_setzero_ps();
    const auto mask = _mm_set1_epi8(15);
    const auto center = _mm256_set1_epi32(8);
    std::size_t d = 0;
    for (; d + 8 <= k; d += 8) {
        std::uint32_t word;
        std::memcpy(&word, packed + d / 2, sizeof(word));
        const auto bytes = _mm_cvtsi32_si128(static_cast<int>(word));
        const auto low = _mm_and_si128(bytes, mask),
                   high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        const auto codes = _mm_unpacklo_epi8(low, high);
        const auto integers = _mm256_sub_epi32(_mm256_cvtepu8_epi32(codes), center);
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_cvtepi32_ps(integers), sum);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    float value = 0;
    for (float lane : lanes)
        value += lane;
    for (; d < k; ++d) {
        const int q = int((packed[d / 2] >> (4 * (d % 2))) & 15) - 8;
        value = std::fma(a[d], float(q), value);
    }
    return value;
}
#endif
bool allowed() {
    return !RuntimeSimd::selectionIsFixed() ||
           RuntimeSimd::selectedIsa() == RuntimeSimd::Isa::AVX2 ||
           RuntimeSimd::selectedIsa() == RuntimeSimd::Isa::AVX512;
}
}
bool compiled() { return MIMIR_INT4_NATIVE; }
bool available() {
#if MIMIR_INT4_NATIVE
    const auto &f = RuntimeSimd::features();
    return f.avx2 && f.fma;
#else
    return false;
#endif
}
const char *selectedBackend() {
    const char *mode = std::getenv("MIMIR_CPU_LOW_PRECISION");
    const bool supported = available() && allowed();
    if (!mode || std::strcmp(mode, "auto") == 0)
        return supported ? "avx2" : "scalar";
    if (std::strcmp(mode, "scalar") == 0)
        return "scalar";
    if (std::strcmp(mode, "avx2") == 0) {
        if (!supported)
            throw std::invalid_argument(
                "Packed INT4 AVX2 is unavailable for this architecture/build/ISA restriction");
        return "avx2";
    }
    throw std::invalid_argument(
        "Packed INT4 supports MIMIR_CPU_LOW_PRECISION=auto, scalar, or avx2");
}
const char *matmul(const float *a, std::size_t ac, const std::uint8_t *b, std::size_t bc,
                   const float *scales, std::size_t sc, float *c, std::size_t cc, std::size_t m,
                   std::size_t n, std::size_t k, int workers) {
    const auto as = product(m, k), stride = k / 2 + k % 2, bs = product(n, stride),
               cs = product(m, n);
    if (ac < as || bc < bs || sc < n || cc < cs || (as && !a) || (bs && !b) || (n && !scales) ||
        (cs && !c) || as > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        n > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        cs > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Invalid packed INT4 matrix buffers");
    for (std::size_t i = 0; i < as; ++i)
        if (!std::isfinite(a[i]))
            throw std::invalid_argument("Packed INT4 requires finite activations");
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(scales[i]) || scales[i] <= 0.f)
            throw std::invalid_argument("Packed INT4 requires finite positive row scales");
    const char *backend = selectedBackend();
    std::vector<float> result(cs, 0.f);
    using Dot = float (*)(const float *, const std::uint8_t *, std::size_t);
    Dot dot = scalarDot;
    const char *mode = std::getenv("MIMIR_CPU_LOW_PRECISION");
    if ((!mode || std::strcmp(mode, "auto") == 0) && m >= 4 && n >= 16 && k >= 32 &&
        RuntimeSimd::selectedIsa() != RuntimeSimd::Isa::Scalar) {
        // Decode each bounded panel once for the whole batch, rather than once per
        // output dot product. Keep packed storage and 24 KiB of scratch per worker.
        constexpr std::size_t columns = 192, reductions = 32;
        const auto runRows = [&](std::size_t first, std::size_t count) {
            std::array<float, columns * reductions> panel;
            for (std::size_t col = 0; col < n; col += columns) {
                const auto nc = std::min(columns, n - col);
                for (std::size_t red = 0; red < k; red += reductions) {
                    const auto nk = std::min(reductions, k - red);
                    for (std::size_t j = 0; j < nc; ++j)
                        for (std::size_t r = 0; r < nk; ++r) {
                            const auto d = red + r;
                            const auto byte = b[(col + j) * stride + d / 2];
                            panel[r * nc + j] = float(int((byte >> (4 * (d % 2))) & 15) - 8);
                        }
                    RuntimeSimd::matmulStridedContinue(result.data() + first * n + col,
                                                       a + first * k + red, panel.data(), count, nc,
                                                       nk, k, 1, nc, 1, n, true, 1);
                }
            }
        };
#ifdef _OPENMP
        const int team = std::max(
            1, std::min(workers, int(std::min(m, std::size_t(std::numeric_limits<int>::max())))));
        if (team > 1 && !omp_in_parallel()) {
            const auto isa = RuntimeSimd::selectedIsa();
#pragma omp parallel num_threads(team)
            {
                RuntimeSimd::IsaScope scope(isa);
                const auto id = std::size_t(omp_get_thread_num()),
                           size = std::size_t(omp_get_num_threads());
                const auto first = id * m / size, last = (id + 1) * m / size;
                runRows(first, last - first);
            }
        } else
#endif
            runRows(0, m);
        for (std::size_t i = 0; i < cs; ++i)
            result[i] *= scales[i % n];
        backend = "fp32";
    } else {
#if MIMIR_INT4_NATIVE
        if (std::strcmp(backend, "avx2") == 0)
            dot = avx2Dot;
#endif
        auto work = [&](std::size_t index) {
            const auto row = index / n, col = index % n;
            result[index] =
                dot(k ? a + row * k : a, stride ? b + col * stride : b, k) * scales[col];
        };
#ifdef _OPENMP
        workers = std::max(
            1, std::min(workers, int(std::min(cs, std::size_t(std::numeric_limits<int>::max())))));
        if (workers > 1 && !omp_in_parallel()) {
#pragma omp parallel for num_threads(workers) schedule(static)
            for (std::size_t index = 0; index < cs; ++index)
                work(index);
        } else
#else
        (void)workers;
#endif
            for (std::size_t index = 0; index < cs; ++index)
                work(index);
    }
    for (float value : result)
        if (!std::isfinite(value))
            throw std::overflow_error("Packed INT4 result is non-finite");
    if (cs)
        std::memcpy(c, result.data(), cs * sizeof(float));
    return backend;
}
}
