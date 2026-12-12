#include "CpuLowPrecision.hpp"
#include "CpuHardware.hpp"
#include "SimdDispatch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if !defined(MIMIR_LOW_PRECISION_PORTABLE_ONLY) &&                                                 \
    (!defined(MIMIR_SIMD_ENABLED) || MIMIR_SIMD_ENABLED) &&                                        \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define MIMIR_LP_X86 1
#include <immintrin.h>
#define MIMIR_LP_TARGET(isa) __attribute__((target(isa)))
#else
#define MIMIR_LP_X86 0
#endif
#if MIMIR_LP_X86 &&                                                                                \
    ((defined(__clang__) && __clang_major__ >= 14) || (!defined(__clang__) && __GNUC__ >= 12))
#define MIMIR_LP_AMX 1
#define MIMIR_LP_VNNI 1
#define MIMIR_LP_BF16 1
#else
#define MIMIR_LP_AMX 0
#define MIMIR_LP_VNNI 0
#define MIMIR_LP_BF16 0
#endif
#if MIMIR_LP_AMX &&                                                                                \
    ((defined(__clang__) && __clang_major__ >= 18) || (!defined(__clang__) && __GNUC__ >= 14))
#define MIMIR_LP_AMX_FP16 1
#else
#define MIMIR_LP_AMX_FP16 0
#endif

namespace RuntimeCpuLowPrecision {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::invalid_argument("Low-precision matrix geometry overflow");
    return a * b;
}
template <class T, class U>
void validate(const T *a, std::size_t ac, const T *b, std::size_t bc, U *c, std::size_t cc,
              std::size_t m, std::size_t n, std::size_t k) {
    const auto as = product(m, k), bs = product(n, k), cs = product(m, n);
    if (ac < as || bc < bs || cc < cs || (as && !a) || (bs && !b) || (cs && !c) ||
        as > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
        bs > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
        cs > std::numeric_limits<std::size_t>::max() / sizeof(U))
        throw std::invalid_argument("Invalid low-precision matrix buffers");
}
template <class Fn> void forRows(std::size_t rows, int workers, const Fn &fn) {
#ifdef _OPENMP
    workers = std::max(
        1, std::min(workers, int(std::min(rows, std::size_t(std::numeric_limits<int>::max())))));
    if (workers > 1 && !omp_in_parallel()) {
#pragma omp parallel for num_threads(workers) schedule(static)
        for (std::size_t row = 0; row < rows; ++row)
            fn(row);
        return;
    }
#else
    (void)workers;
#endif
    for (std::size_t row = 0; row < rows; ++row)
        fn(row);
}
float bf16(std::uint16_t x) {
    std::uint32_t bits = std::uint32_t(x) << 16;
    float y;
    std::memcpy(&y, &bits, sizeof(y));
    return y;
}
float f16(std::uint16_t x) {
    const unsigned exponent = (x >> 10) & 31, mantissa = x & 1023;
    const std::uint32_t sign = std::uint32_t(x & 0x8000) << 16;
    if (!exponent) {
        const float value = std::ldexp(float(mantissa), -24);
        return sign ? -value : value;
    }
    const std::uint32_t bits =
        sign | (exponent == 31 ? 0x7f800000u : std::uint32_t(exponent + 112) << 23) |
        (std::uint32_t(mantissa) << 13);
    float y;
    std::memcpy(&y, &bits, sizeof(y));
    return y;
}
std::int64_t scalarI8(const std::int8_t *a, const std::int8_t *b, std::size_t k) {
    std::int64_t sum = 0;
    for (std::size_t d = 0; d < k; ++d)
        sum += std::int64_t(a[d]) * b[d];
    return sum;
}
template <bool Half>
float scalarFloat(const std::uint16_t *a, const std::uint16_t *b, std::size_t k) {
    float sum = 0;
    for (std::size_t d = 0; d < k; ++d)
        sum = std::fma(Half ? f16(a[d]) : bf16(a[d]), Half ? f16(b[d]) : bf16(b[d]), sum);
    return sum;
}
#if MIMIR_LP_X86
MIMIR_LP_TARGET("avx2")
std::int64_t avx2I8(const std::int8_t *a, const std::int8_t *b, std::size_t k) {
    std::int64_t sum = 0;
    std::size_t d = 0;
    while (d + 16 <= k) {
        const auto end = d + std::min(std::size_t(4096), (k - d) / 16 * 16);
        __m256i acc = _mm256_setzero_si256();
        for (; d < end; d += 16) {
            const auto aa =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + d)));
            const auto bb =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + d)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aa, bb));
        }
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), acc);
        for (auto v : lanes)
            sum += v;
    }
    for (; d < k; ++d)
        sum += std::int64_t(a[d]) * b[d];
    return sum;
}
// FP32 dot products over packed low-precision input. AVX2 expands BF16 by
// bit movement; F16C conversion is exact. FMA accumulates eight independent lanes.
template <bool Half>
MIMIR_LP_TARGET("avx2,fma,f16c")
float avx2Float(const std::uint16_t *a, const std::uint16_t *b, std::size_t k) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8 <= k; d += 8) {
        const auto aa = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + d)),
                   bb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + d));
        __m256 av, bv;
        if constexpr (Half) {
            av = _mm256_cvtph_ps(aa);
            bv = _mm256_cvtph_ps(bb);
        } else {
            av = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(aa), 16));
            bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bb), 16));
        }
        sum = _mm256_fmadd_ps(av, bv, sum);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum);
    float result = 0;
    for (auto v : lanes)
        result += v;
    for (; d < k; ++d)
        result = std::fma(Half ? f16(a[d]) : bf16(a[d]), Half ? f16(b[d]) : bf16(b[d]), result);
    return result;
}
#endif
#if MIMIR_LP_VNNI
MIMIR_LP_TARGET("avx2,avxvnni")
std::int64_t vnniI8(const std::int8_t *a, const std::int8_t *b, std::size_t k) {
    std::int64_t sum = 0;
    std::size_t d = 0;
    const auto sign = _mm256_set1_epi8(char(0x80)), ones = _mm256_set1_epi8(1);
    while (d + 32 <= k) {
        const auto end = d + std::min(std::size_t(4096), (k - d) / 32 * 32);
        auto acc = _mm256_setzero_si256(), correction = acc;
        for (; d < end; d += 32) {
            const auto aa = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + d)), sign);
            const auto bb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + d));
            acc = _mm256_dpbusd_avx_epi32(acc, aa, bb);
            correction = _mm256_dpbusd_avx_epi32(correction, ones, bb);
        }
        acc = _mm256_sub_epi32(acc, _mm256_slli_epi32(correction, 7));
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), acc);
        for (auto v : lanes)
            sum += v;
    }
    for (; d < k; ++d)
        sum += std::int64_t(a[d]) * b[d];
    return sum;
}
MIMIR_LP_TARGET("avx512f,avx512bw,avx512vnni")
std::int64_t vnni512I8(const std::int8_t *a, const std::int8_t *b, std::size_t k) {
    std::int64_t sum = 0;
    std::size_t d = 0;
    const auto sign = _mm512_set1_epi8(char(0x80)), ones = _mm512_set1_epi8(1);
    while (d + 64 <= k) {
        const auto end = d + std::min(std::size_t(4096), (k - d) / 64 * 64);
        auto acc = _mm512_setzero_si512(), correction = acc;
        for (; d < end; d += 64) {
            const auto aa = _mm512_xor_si512(_mm512_loadu_si512(a + d), sign),
                       bb = _mm512_loadu_si512(b + d);
            acc = _mm512_dpbusd_epi32(acc, aa, bb);
            correction = _mm512_dpbusd_epi32(correction, ones, bb);
        }
        acc = _mm512_sub_epi32(acc, _mm512_slli_epi32(correction, 7));
        alignas(64) std::int32_t lanes[16];
        _mm512_store_si512(lanes, acc);
        for (auto v : lanes)
            sum += v;
    }
    for (; d < k; ++d)
        sum += std::int64_t(a[d]) * b[d];
    return sum;
}
#endif
#if MIMIR_LP_BF16
MIMIR_LP_TARGET("avx512f,avx512bw,avx512bf16")
float avx512Bf16(const std::uint16_t *a, const std::uint16_t *b, std::size_t k) {
    __m512 sum = _mm512_setzero_ps();
    std::size_t d = 0;
    for (; d + 32 <= k; d += 32)
        sum = _mm512_dpbf16_ps(sum, (__m512bh)_mm512_loadu_si512(a + d),
                               (__m512bh)_mm512_loadu_si512(b + d));
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, sum);
    float result = 0;
    for (auto v : lanes)
        result += v;
    for (; d < k; ++d)
        result = std::fma(bf16(a[d]), bf16(b[d]), result);
    return result;
}
#endif
#if MIMIR_LP_AMX
struct alignas(64) TileConfig {
    std::uint8_t palette = 1, start = 0, reserved[14] = {};
    std::uint16_t columns[16] = {};
    std::uint8_t rows[16] = {};
};
static_assert(sizeof(TileConfig) == 64, "AMX configuration layout");
TileConfig tileConfig() {
    TileConfig cfg;
    for (unsigned i = 0; i < 3; ++i) {
        cfg.columns[i] = 64;
        cfg.rows[i] = 16;
    }
    return cfg;
}
MIMIR_LP_TARGET("amx-tile,amx-int8")
void tileI8(const std::int8_t *a, const std::int8_t *b, std::int32_t *c, const TileConfig *cfg) {
    _tile_loadconfig(cfg);
    _tile_zero(0);
    _tile_loadd(1, a, 64);
    _tile_loadd(2, b, 64);
    _tile_dpbssd(0, 1, 2);
    _tile_stored(0, c, 64);
    _tile_release();
}
MIMIR_LP_TARGET("amx-tile,amx-bf16")
void tileBf16(const std::uint16_t *a, const std::uint16_t *b, float *c, const TileConfig *cfg) {
    _tile_loadconfig(cfg);
    _tile_zero(0);
    _tile_loadd(1, a, 64);
    _tile_loadd(2, b, 64);
    _tile_dpbf16ps(0, 1, 2);
    _tile_stored(0, c, 64);
    _tile_release();
}
#if MIMIR_LP_AMX_FP16
MIMIR_LP_TARGET("amx-tile,amx-fp16")
void tileF16(const std::uint16_t *a, const std::uint16_t *b, float *c, const TileConfig *cfg) {
    _tile_loadconfig(cfg);
    _tile_zero(0);
    _tile_loadd(1, a, 64);
    _tile_loadd(2, b, 64);
    _tile_dpfp16ps(0, 1, 2);
    _tile_stored(0, c, 64);
    _tile_release();
}
#endif
void amxI8(const std::int8_t *a, const std::int8_t *b, std::int64_t *result, std::size_t m,
           std::size_t n, std::size_t k, int workers) {
    const auto cfg = tileConfig();
    forRows((m + 15) / 16, workers, [&](std::size_t group) {
        const auto row = group * 16;
        alignas(64) std::int8_t aa[16 * 64], bb[16 * 64];
        alignas(64) std::int32_t cc[16 * 16];
        for (std::size_t col = 0; col < n; col += 16)
            for (std::size_t first = 0; first < k; first += 64) {
                // Packing happens before loading tile configuration, so no ABI call can
                // clobber live tile state. Every K chunk contributes an exact int64 delta.
                std::fill_n(aa, 16 * 64, 0);
                std::fill_n(bb, 16 * 64, 0);
                for (std::size_t r = 0; r < std::min(std::size_t(16), m - row); ++r)
                    for (std::size_t d = 0; d < std::min(std::size_t(64), k - first); ++d)
                        aa[r * 64 + d] = a[(row + r) * k + first + d];
                for (std::size_t c = 0; c < std::min(std::size_t(16), n - col); ++c)
                    for (std::size_t d = 0; d < std::min(std::size_t(64), k - first); ++d)
                        bb[(d / 4) * 64 + c * 4 + d % 4] = b[(col + c) * k + first + d];
                tileI8(aa, bb, cc, &cfg);
                for (std::size_t r = 0; r < std::min(std::size_t(16), m - row); ++r)
                    for (std::size_t c = 0; c < std::min(std::size_t(16), n - col); ++c)
                        result[(row + r) * n + col + c] += cc[r * 16 + c];
            }
    });
}
template <bool Half>
void amxFloat(const std::uint16_t *a, const std::uint16_t *b, float *result, std::size_t m,
              std::size_t n, std::size_t k, int workers) {
    const auto cfg = tileConfig();
    forRows((m + 15) / 16, workers, [&](std::size_t group) {
        const auto row = group * 16;
        alignas(64) std::uint16_t aa[16 * 32], bb[16 * 32];
        alignas(64) float cc[16 * 16];
        for (std::size_t col = 0; col < n; col += 16)
            for (std::size_t first = 0; first < k; first += 32) {
                std::fill_n(aa, 16 * 32, 0);
                std::fill_n(bb, 16 * 32, 0);
                for (std::size_t r = 0; r < std::min(std::size_t(16), m - row); ++r)
                    for (std::size_t d = 0; d < std::min(std::size_t(32), k - first); ++d)
                        aa[r * 32 + d] = a[(row + r) * k + first + d];
                for (std::size_t c = 0; c < std::min(std::size_t(16), n - col); ++c)
                    for (std::size_t d = 0; d < std::min(std::size_t(32), k - first); ++d)
                        bb[(d / 2) * 32 + c * 2 + d % 2] = b[(col + c) * k + first + d];
                if constexpr (Half) {
#if MIMIR_LP_AMX_FP16
                    tileF16(aa, bb, cc, &cfg);
#else
    throw std::invalid_argument("AMX FP16 kernel was not compiled");
#endif
                } else
                    tileBf16(aa, bb, cc, &cfg);
                for (std::size_t r = 0; r < std::min(std::size_t(16), m - row); ++r)
                    for (std::size_t c = 0; c < std::min(std::size_t(16), n - col); ++c)
                        result[(row + r) * n + col + c] += cc[r * 16 + c];
            }
    });
}
#endif
bool allowAvx2() {
    return !RuntimeSimd::selectionIsFixed() ||
           RuntimeSimd::selectedIsa() == RuntimeSimd::Isa::AVX2 ||
           RuntimeSimd::selectedIsa() == RuntimeSimd::Isa::AVX512;
}
bool allowAvx512() {
    return !RuntimeSimd::selectionIsFixed() ||
           RuntimeSimd::selectedIsa() == RuntimeSimd::Isa::AVX512;
}
bool amxAvailable(Kind kind) {
#if MIMIR_LP_AMX
    const auto &c = Mimir::CpuHardware::capabilities();
    return allowAvx512() && c.amx_tile && c.amx_os_supported &&
           (kind == Kind::Int8   ? c.amx_int8
            : kind == Kind::BF16 ? c.amx_bf16
                                 : (MIMIR_LP_AMX_FP16 && c.amx_fp16));
#else
    (void)kind;
    return false;
#endif
}
bool avx2Available(Kind kind) {
#if MIMIR_LP_X86
    const auto &c = RuntimeSimd::features();
    return allowAvx2() && c.avx2 && (kind == Kind::Int8 || (c.fma && c.f16c));
#else
    (void)kind;
    return false;
#endif
}
bool vnniAvailable() {
#if MIMIR_LP_VNNI
    const auto &c = Mimir::CpuHardware::capabilities();
    return (allowAvx2() && c.avx_vnni) || (allowAvx512() && c.avx512_vnni);
#else
    return false;
#endif
}
bool bf16Available() {
#if MIMIR_LP_BF16
    return allowAvx512() && Mimir::CpuHardware::capabilities().avx512_bf16;
#else
    return false;
#endif
}
const char *forced(const char *name, bool supported) {
    if (!supported)
        throw std::invalid_argument(std::string("MIMIR_CPU_LOW_PRECISION=") + name +
                                    " is unavailable for this data type/architecture/build");
    return name;
}
}
bool compiledBackend(const char *name) {
    if (!name)
        return false;
    if (std::strcmp(name, "scalar") == 0)
        return true;
    if (std::strcmp(name, "fp32") == 0)
        return true;
    if (std::strcmp(name, "avx2") == 0)
        return MIMIR_LP_X86;
    if (std::strcmp(name, "vnni") == 0)
        return MIMIR_LP_VNNI;
    if (std::strcmp(name, "avx512bf16") == 0)
        return MIMIR_LP_BF16;
    if (std::strcmp(name, "amx") == 0)
        return MIMIR_LP_AMX;
    return false;
}
const char *selectedBackend(Kind kind, std::size_t m, std::size_t n, std::size_t k) {
    const char *value = std::getenv("MIMIR_CPU_LOW_PRECISION");
    const bool automatic = !value || std::strcmp(value, "auto") == 0;
    if (automatic) {
        if (m >= 16 && n >= 16 && k >= (kind == Kind::Int8 ? 64 : 32) && amxAvailable(kind) &&
            Mimir::CpuHardware::requestAmxPermission())
            return "amx";
        if (kind == Kind::Int8 && vnniAvailable())
            return "vnni";
        if (kind == Kind::BF16 && bf16Available())
            return "avx512bf16";
        // Packed FP32 GEMM is substantially faster than per-output expansion on
        // measured Zen2 batched shapes. Keep direct expansion as an explicit option
        // until a shape-specific speed advantage has been established.
        if (avx2Available(kind) && (kind == Kind::Int8 || (m == 1 && k >= 64)))
            return "avx2";
        if (kind != Kind::Int8 && RuntimeSimd::selectedIsa() != RuntimeSimd::Isa::Scalar)
            return "fp32";
        return "scalar";
    }
    if (std::strcmp(value, "scalar") == 0)
        return "scalar";
    if (std::strcmp(value, "avx2") == 0)
        return forced("avx2", avx2Available(kind));
    if (std::strcmp(value, "vnni") == 0)
        return forced("vnni", kind == Kind::Int8 && vnniAvailable());
    if (std::strcmp(value, "avx512bf16") == 0)
        return forced("avx512bf16", kind == Kind::BF16 && bf16Available());
    if (std::strcmp(value, "amx") == 0)
        return forced("amx", amxAvailable(kind) && Mimir::CpuHardware::requestAmxPermission());
    throw std::invalid_argument(
        "MIMIR_CPU_LOW_PRECISION must be auto, scalar, avx2, vnni, avx512bf16, or amx");
}
const char *matmulInt8(const std::int8_t *a, std::size_t ac, const std::int8_t *b, std::size_t bc,
                       std::int64_t *c, std::size_t cc, std::size_t m, std::size_t n, std::size_t k,
                       int workers) {
    validate(a, ac, b, bc, c, cc, m, n, k);
    if (k > std::uint64_t(std::numeric_limits<std::int64_t>::max()) / 16384)
        throw std::invalid_argument("INT8 reduction exceeds exact int64 range");
    const auto backend = selectedBackend(Kind::Int8, m, n, k);
    std::vector<std::int64_t> result(product(m, n), 0);
#if MIMIR_LP_AMX
    if (std::strcmp(backend, "amx") == 0)
        amxI8(a, b, result.data(), m, n, k, workers);
    else
#endif
    {
        using Dot = std::int64_t (*)(const std::int8_t *, const std::int8_t *, std::size_t);
        Dot dot = scalarI8;
#if MIMIR_LP_VNNI
        if (std::strcmp(backend, "vnni") == 0)
            dot = (allowAvx512() && Mimir::CpuHardware::capabilities().avx512_vnni) ? vnni512I8
                                                                                    : vnniI8;
#endif
#if MIMIR_LP_X86
        if (std::strcmp(backend, "avx2") == 0)
            dot = avx2I8;
#endif
        forRows(product(m, n), workers, [&](std::size_t index) {
            const auto row = index / n, col = index % n;
            result[index] = dot(k ? a + row * k : a, k ? b + col * k : b, k);
        });
    }
    if (!result.empty())
        std::memcpy(c, result.data(), result.size() * sizeof(*c));
    return backend;
}
template <bool Half>
const char *floatMatmul(const std::uint16_t *a, std::size_t ac, const std::uint16_t *b,
                        std::size_t bc, float *c, std::size_t cc, std::size_t m, std::size_t n,
                        std::size_t k, int workers) {
    validate(a, ac, b, bc, c, cc, m, n, k);
    const auto backend = selectedBackend(Half ? Kind::F16 : Kind::BF16, m, n, k);
    std::vector<float> result(product(m, n), 0.f);
    if (std::strcmp(backend, "fp32") == 0) {
        // The direct API must use the same vectorized fallback as autocast, rather
        // than decoding both operands again for every scalar output dot product.
        std::vector<float> af(product(m, k)), bf(product(n, k));
        if constexpr (Half) {
            RuntimeSimd::fp16ToFp32(af.data(), a, af.size());
            RuntimeSimd::fp16ToFp32(bf.data(), b, bf.size());
        } else {
            const auto expand = [](float *dst, const std::uint16_t *src, std::size_t count) {
                for (std::size_t i = 0; i < count; ++i) {
                    const std::uint32_t bits = std::uint32_t(src[i]) << 16;
                    std::memcpy(dst + i, &bits, sizeof(bits));
                }
            };
            expand(af.data(), a, af.size());
            expand(bf.data(), b, bf.size());
        }
        RuntimeSimd::matmulTranspose(result.data(), af.data(), bf.data(), m, n, k, true, workers);
        if (!result.empty())
            std::memcpy(c, result.data(), result.size() * sizeof(*c));
        return backend;
    }
#if MIMIR_LP_AMX
    if (std::strcmp(backend, "amx") == 0)
        amxFloat<Half>(a, b, result.data(), m, n, k, workers);
    else
#endif
    {
        using Dot = float (*)(const std::uint16_t *, const std::uint16_t *, std::size_t);
        Dot dot = scalarFloat<Half>;
#if MIMIR_LP_BF16
        if constexpr (!Half) {
            if (std::strcmp(backend, "avx512bf16") == 0)
                dot = avx512Bf16;
        }
#endif
#if MIMIR_LP_X86
        if (std::strcmp(backend, "avx2") == 0)
            dot = avx2Float<Half>;
#endif
        forRows(product(m, n), workers, [&](std::size_t index) {
            const auto row = index / n, col = index % n;
            result[index] = dot(k ? a + row * k : a, k ? b + col * k : b, k);
        });
    }
    if (!result.empty())
        std::memcpy(c, result.data(), result.size() * sizeof(*c));
    return backend;
}
const char *matmulBf16(const std::uint16_t *a, std::size_t ac, const std::uint16_t *b,
                       std::size_t bc, float *c, std::size_t cc, std::size_t m, std::size_t n,
                       std::size_t k, int workers) {
    return floatMatmul<false>(a, ac, b, bc, c, cc, m, n, k, workers);
}
const char *matmulF16(const std::uint16_t *a, std::size_t ac, const std::uint16_t *b,
                      std::size_t bc, float *c, std::size_t cc, std::size_t m, std::size_t n,
                      std::size_t k, int workers) {
    return floatMatmul<true>(a, ac, b, bc, c, cc, m, n, k, workers);
}
}
