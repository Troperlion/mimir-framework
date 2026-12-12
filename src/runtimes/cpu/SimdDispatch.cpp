#include "SimdDispatch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define MIMIR_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#ifndef MIMIR_SIMD_ENABLED
#define MIMIR_SIMD_ENABLED 1
#endif
#if MIMIR_SIMD_ENABLED && defined(MIMIR_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
#define MIMIR_SIMD_MULTIVERSION 1
#if defined(__clang__)
#define MIMIR_SIMD_TARGET(isa) __attribute__((target(isa)))
#else
#define MIMIR_SIMD_TARGET(isa) __attribute__((target(isa), optimize("fp-contract=off")))
#endif
#else
#define MIMIR_SIMD_TARGET(isa)
#endif

namespace RuntimeSimd {
namespace {
std::atomic<int> requested{-1};
thread_local int scoped_isa = -1;
Features detect() {
    Features f;
#ifdef MIMIR_SIMD_X86
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, int(leaf), int(sub));
        eax = unsigned(r[0]);
        ebx = unsigned(r[1]);
        ecx = unsigned(r[2]);
        edx = unsigned(r[3]);
        return true;
#else
        return __get_cpuid_count(leaf, sub, &eax, &ebx, &ecx, &edx) != 0;
#endif
    };
    if (!cpuid(0, 0))
        return f;
    const unsigned maximum = eax;
    if (maximum < 1 || !cpuid(1, 0))
        return f;
    f.sse2 = (edx & (1u << 26)) != 0;
    f.sse3 = (ecx & 1) != 0;
    f.ssse3 = (ecx & (1u << 9)) != 0;
    f.sse41 = (ecx & (1u << 19)) != 0;
    f.sse42 = (ecx & (1u << 20)) != 0;
    const unsigned flags = ecx;
    // XGETBV is legal only after XSAVE and OSXSAVE have both been checked.
    if ((flags & (1u << 26)) && (flags & (1u << 27))) {
#if defined(_MSC_VER)
        f.xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        f.xcr0 = (std::uint64_t(hi) << 32) | lo;
#endif
    }
    f.avx = (flags & (1u << 28)) && ((f.xcr0 & 0x6) == 0x6);
    f.fma = f.avx && (flags & (1u << 12));
    f.f16c = f.avx && (flags & (1u << 29));
    if (maximum >= 7 && cpuid(7, 0)) {
        f.bmi1 = (ebx & (1u << 3)) != 0;
        f.bmi2 = (ebx & (1u << 8)) != 0;
        f.avx2 = f.avx && (ebx & (1u << 5));
        const bool zmm = f.avx && (f.xcr0 & 0xe6) == 0xe6;
        f.avx512f = zmm && (ebx & (1u << 16));
        f.avx512dq = f.avx512f && (ebx & (1u << 17));
        f.avx512bw = f.avx512f && (ebx & (1u << 30));
        f.avx512vl = f.avx512f && (ebx & (1u << 31));
    }
#endif
    return f;
}
Isa best() {
    for (Isa isa : {Isa::AVX512, Isa::AVX2, Isa::AVX, Isa::SSE2})
        if (supported(isa))
            return isa;
    return Isa::Scalar;
}
Isa environmentSelection() {
    const char *value = std::getenv("MIMIR_CPU_ISA");
    if (!value || !*value || std::strcmp(value, "auto") == 0)
        return best();
    Isa isa;
    if (std::strcmp(value, "scalar") == 0)
        isa = Isa::Scalar;
    else if (std::strcmp(value, "sse2") == 0 || std::strcmp(value, "sse") == 0)
        isa = Isa::SSE2;
    else if (std::strcmp(value, "avx") == 0 || std::strcmp(value, "avx256") == 0)
        isa = Isa::AVX;
    else if (std::strcmp(value, "avx2") == 0)
        isa = Isa::AVX2;
    else if (std::strcmp(value, "avx512") == 0 || std::strcmp(value, "avx512f") == 0)
        isa = Isa::AVX512;
    else
        throw std::invalid_argument(std::string("MIMIR_CPU_ISA invalide: ") + value);
    if (!supported(isa))
        throw std::invalid_argument(
            std::string("MIMIR_CPU_ISA indisponible pour ce CPU/OS/build: ") + value);
    return isa;
}

// No implicit FMA contraction: selecting a wider ISA never changes rounding.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
using Row = void (*)(float *, const float *, const float *, std::size_t, std::size_t, std::size_t,
                     std::size_t, bool, bool);
using Binary = void (*)(float *, const float *, const float *, std::size_t);
using Axpy = void (*)(float *, const float *, float, std::size_t);
template <bool Fused>
void rowScalar(float *c, const float *a, const float *b, std::size_t n, std::size_t k,
               std::size_t aStep, std::size_t bStep, bool accumulate, bool resume) {
    for (std::size_t j = 0; j < n; ++j) {
        float sum = resume ? c[j] : 0;
        for (std::size_t r = 0; r < k; ++r) {
            if constexpr (Fused)
                sum = std::fma(a[r * aStep], b[r * bStep + j], sum);
            else
                sum += a[r * aStep] * b[r * bStep + j];
        }
        if (accumulate)
            c[j] += sum;
        else
            c[j] = sum;
    }
}
void addScalar(float *c, const float *a, const float *b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        c[i] = a[i] + b[i];
}
void mulScalar(float *c, const float *a, const float *b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        c[i] = a[i] * b[i];
}
template <bool Fused> void axpyScalar(float *c, const float *a, float scale, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if constexpr (Fused)
            c[i] = std::fma(scale, a[i], c[i]);
        else
            c[i] += scale * a[i];
    }
}

#ifdef MIMIR_SIMD_MULTIVERSION
// Masked tails keep short output dimensions (for example 10 classes) on
// hardware FMA. Calling the generic scalar std::fma tail from a portable
// translation unit otherwise invokes libm once per reduction element.
MIMIR_SIMD_TARGET("avx,fma")
void rowTailFma(float *c, const float *a, const float *b, size_t n, size_t k, size_t ak, size_t bk,
                bool accumulate, bool resume) {
    for (size_t j = 0; j < n; j += 8) {
        const auto count = std::min(size_t(8), n - j);
        const auto mask = _mm256_set_epi32(
            count > 7 ? -1 : 0, count > 6 ? -1 : 0, count > 5 ? -1 : 0, count > 4 ? -1 : 0,
            count > 3 ? -1 : 0, count > 2 ? -1 : 0, count > 1 ? -1 : 0, count > 0 ? -1 : 0);
        auto sum = resume ? _mm256_maskload_ps(c + j, mask) : _mm256_setzero_ps();
        for (size_t r = 0; r < k; ++r)
            sum = _mm256_fmadd_ps(_mm256_set1_ps(a[r * ak]),
                                  _mm256_maskload_ps(b + r * bk + j, mask), sum);
        if (accumulate)
            sum = _mm256_add_ps(_mm256_maskload_ps(c + j, mask), sum);
        _mm256_maskstore_ps(c + j, mask, sum);
    }
}
// Six independent vector accumulators hide arithmetic latency while each
// output retains exactly the scalar reduction order, including short tails.
#define MIMIR_DEFINE_ROWS(NAME, TARGET, VEC, WIDTH, ZERO, SET, LOAD, STORE, ADD, MUL, FMADD,       \
                          FUSED)                                                                   \
    MIMIR_SIMD_TARGET(TARGET)                                                                      \
    void NAME(float *c, const float *a, const float *b, std::size_t n, std::size_t k,              \
              std::size_t aStep, std::size_t bStep, bool accumulate, bool resume) {                \
        std::size_t j = 0;                                                                         \
        for (; j + 6 * WIDTH <= n; j += 6 * WIDTH) {                                               \
            VEC s0 = resume ? LOAD(c + j) : ZERO(), s1 = resume ? LOAD(c + j + WIDTH) : ZERO(),    \
                s2 = resume ? LOAD(c + j + 2 * WIDTH) : ZERO();                                    \
            VEC s3 = resume ? LOAD(c + j + 3 * WIDTH) : ZERO(),                                    \
                s4 = resume ? LOAD(c + j + 4 * WIDTH) : ZERO(),                                    \
                s5 = resume ? LOAD(c + j + 5 * WIDTH) : ZERO();                                    \
            for (std::size_t r = 0; r < k; ++r) {                                                  \
                const VEC v = SET(a[r * aStep]);                                                   \
                const float *br = b + r * bStep + j;                                               \
                s0 = FMADD(v, LOAD(br), s0);                                                       \
                s1 = FMADD(v, LOAD(br + WIDTH), s1);                                               \
                s2 = FMADD(v, LOAD(br + 2 * WIDTH), s2);                                           \
                s3 = FMADD(v, LOAD(br + 3 * WIDTH), s3);                                           \
                s4 = FMADD(v, LOAD(br + 4 * WIDTH), s4);                                           \
                s5 = FMADD(v, LOAD(br + 5 * WIDTH), s5);                                           \
            }                                                                                      \
            if (accumulate) {                                                                      \
                s0 = ADD(LOAD(c + j), s0);                                                         \
                s1 = ADD(LOAD(c + j + WIDTH), s1);                                                 \
                s2 = ADD(LOAD(c + j + 2 * WIDTH), s2);                                             \
                s3 = ADD(LOAD(c + j + 3 * WIDTH), s3);                                             \
                s4 = ADD(LOAD(c + j + 4 * WIDTH), s4);                                             \
                s5 = ADD(LOAD(c + j + 5 * WIDTH), s5);                                             \
            }                                                                                      \
            STORE(c + j, s0);                                                                      \
            STORE(c + j + WIDTH, s1);                                                              \
            STORE(c + j + 2 * WIDTH, s2);                                                          \
            STORE(c + j + 3 * WIDTH, s3);                                                          \
            STORE(c + j + 4 * WIDTH, s4);                                                          \
            STORE(c + j + 5 * WIDTH, s5);                                                          \
        }                                                                                          \
        for (; j + 3 * WIDTH <= n; j += 3 * WIDTH) {                                               \
            VEC x = resume ? LOAD(c + j) : ZERO(), y = resume ? LOAD(c + j + WIDTH) : ZERO(),      \
                z = resume ? LOAD(c + j + 2 * WIDTH) : ZERO();                                     \
            for (std::size_t r = 0; r < k; ++r) {                                                  \
                const VEC v = SET(a[r * aStep]);                                                   \
                const float *br = b + r * bStep + j;                                               \
                x = FMADD(v, LOAD(br), x);                                                         \
                y = FMADD(v, LOAD(br + WIDTH), y);                                                 \
                z = FMADD(v, LOAD(br + 2 * WIDTH), z);                                             \
            }                                                                                      \
            if (accumulate) {                                                                      \
                x = ADD(LOAD(c + j), x);                                                           \
                y = ADD(LOAD(c + j + WIDTH), y);                                                   \
                z = ADD(LOAD(c + j + 2 * WIDTH), z);                                               \
            }                                                                                      \
            STORE(c + j, x);                                                                       \
            STORE(c + j + WIDTH, y);                                                               \
            STORE(c + j + 2 * WIDTH, z);                                                           \
        }                                                                                          \
        for (; j + WIDTH <= n; j += WIDTH) {                                                       \
            VEC sum = resume ? LOAD(c + j) : ZERO();                                               \
            for (std::size_t r = 0; r < k; ++r)                                                    \
                sum = FMADD(SET(a[r * aStep]), LOAD(b + r * bStep + j), sum);                      \
            if (accumulate) {                                                                      \
                sum = ADD(LOAD(c + j), sum);                                                       \
            }                                                                                      \
            STORE(c + j, sum);                                                                     \
        }                                                                                          \
        if (j < n) {                                                                               \
            if constexpr (FUSED)                                                                   \
                rowTailFma(c + j, a, k ? b + j : b, n - j, k, aStep, bStep, accumulate, resume);   \
            else                                                                                   \
                rowScalar<false>(c + j, a, k ? b + j : b, n - j, k, aStep, bStep, accumulate,      \
                                 resume);                                                          \
        }                                                                                          \
    }
#define MIMIR_SEPARATE128(a, b, c) _mm_add_ps(_mm_mul_ps(a, b), c)
#define MIMIR_SEPARATE256(a, b, c) _mm256_add_ps(_mm256_mul_ps(a, b), c)
#define MIMIR_SEPARATE512(a, b, c) _mm512_add_ps(_mm512_mul_ps(a, b), c)
MIMIR_DEFINE_ROWS(rowSse, "sse2", __m128, 4, _mm_setzero_ps, _mm_set1_ps, _mm_loadu_ps,
                  _mm_storeu_ps, _mm_add_ps, _mm_mul_ps, MIMIR_SEPARATE128, false)
MIMIR_DEFINE_ROWS(rowAvx, "avx", __m256, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps,
                  _mm256_storeu_ps, _mm256_add_ps, _mm256_mul_ps, MIMIR_SEPARATE256, false)
MIMIR_DEFINE_ROWS(rowAvx2, "avx2", __m256, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps,
                  _mm256_storeu_ps, _mm256_add_ps, _mm256_mul_ps, MIMIR_SEPARATE256, false)
MIMIR_DEFINE_ROWS(rowAvx512, "avx512f", __m512, 16, _mm512_setzero_ps, _mm512_set1_ps,
                  _mm512_loadu_ps, _mm512_storeu_ps, _mm512_add_ps, _mm512_mul_ps,
                  MIMIR_SEPARATE512, false)
MIMIR_DEFINE_ROWS(rowFma, "avx,fma", __m256, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps,
                  _mm256_storeu_ps, _mm256_add_ps, _mm256_mul_ps, _mm256_fmadd_ps, true)
MIMIR_DEFINE_ROWS(rowAvx512Fma, "avx512f", __m512, 16, _mm512_setzero_ps, _mm512_set1_ps,
                  _mm512_loadu_ps, _mm512_storeu_ps, _mm512_add_ps, _mm512_mul_ps, _mm512_fmadd_ps,
                  true)

// Four independent rows hide the FMA dependency latency even when the
// output width is shorter than a vector block (for example a 10-class head).
MIMIR_SIMD_TARGET("avx,fma")
void fourTailFma(float *c, const float *a, const float *b, size_t n, size_t k, size_t ar, size_t ak,
                 size_t bk, size_t cr, bool accumulate, bool resume) {
    for (size_t j = 0; j < n; j += 8) {
        const auto count = std::min(size_t(8), n - j);
        const auto mask = _mm256_set_epi32(
            count > 7 ? -1 : 0, count > 6 ? -1 : 0, count > 5 ? -1 : 0, count > 4 ? -1 : 0,
            count > 3 ? -1 : 0, count > 2 ? -1 : 0, count > 1 ? -1 : 0, count > 0 ? -1 : 0);
        auto s0 = resume ? _mm256_maskload_ps(c + j, mask) : _mm256_setzero_ps();
        auto s1 = resume ? _mm256_maskload_ps(c + cr + j, mask) : _mm256_setzero_ps();
        auto s2 = resume ? _mm256_maskload_ps(c + 2 * cr + j, mask) : _mm256_setzero_ps();
        auto s3 = resume ? _mm256_maskload_ps(c + 3 * cr + j, mask) : _mm256_setzero_ps();
        for (size_t r = 0; r < k; ++r) {
            const auto v = _mm256_maskload_ps(b + r * bk + j, mask);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(a[r * ak]), v, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(a[ar + r * ak]), v, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(a[2 * ar + r * ak]), v, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(a[3 * ar + r * ak]), v, s3);
        }
        if (accumulate) {
            s0 = _mm256_add_ps(_mm256_maskload_ps(c + j, mask), s0);
            s1 = _mm256_add_ps(_mm256_maskload_ps(c + cr + j, mask), s1);
            s2 = _mm256_add_ps(_mm256_maskload_ps(c + 2 * cr + j, mask), s2);
            s3 = _mm256_add_ps(_mm256_maskload_ps(c + 3 * cr + j, mask), s3);
        }
        _mm256_maskstore_ps(c + j, mask, s0);
        _mm256_maskstore_ps(c + cr + j, mask, s1);
        _mm256_maskstore_ps(c + 2 * cr + j, mask, s2);
        _mm256_maskstore_ps(c + 3 * cr + j, mask, s3);
    }
}
// Four output rows share each loaded weight vector. Each accumulator still
// visits k in increasing order; no horizontal reduction or reassociation.
using FourRows = void (*)(float *, const float *, const float *, size_t, size_t, size_t, size_t,
                          size_t, size_t, bool, bool);
#define MIMIR_DEFINE_FOUR_ROWS(NAME, TARGET, FMADD, FUSED)                                         \
    MIMIR_SIMD_TARGET(TARGET)                                                                      \
    void NAME(float *c, const float *a, const float *b, size_t n, size_t k, size_t ar, size_t ak,  \
              size_t bk, size_t cr, bool accumulate, bool resume) {                                \
        size_t j = 0;                                                                              \
        for (; j + 16 <= n; j += 16) {                                                             \
            __m256 s00 = resume ? _mm256_loadu_ps(c + j) : _mm256_setzero_ps(),                    \
                   s01 = resume ? _mm256_loadu_ps(c + j + 8) : _mm256_setzero_ps();                \
            __m256 s10 = resume ? _mm256_loadu_ps(c + cr + j) : _mm256_setzero_ps(),               \
                   s11 = resume ? _mm256_loadu_ps(c + cr + j + 8) : _mm256_setzero_ps();           \
            __m256 s20 = resume ? _mm256_loadu_ps(c + 2 * cr + j) : _mm256_setzero_ps(),           \
                   s21 = resume ? _mm256_loadu_ps(c + 2 * cr + j + 8) : _mm256_setzero_ps();       \
            __m256 s30 = resume ? _mm256_loadu_ps(c + 3 * cr + j) : _mm256_setzero_ps(),           \
                   s31 = resume ? _mm256_loadu_ps(c + 3 * cr + j + 8) : _mm256_setzero_ps();       \
            for (size_t r = 0; r < k; ++r) {                                                       \
                const __m256 b0 = _mm256_loadu_ps(b + r * bk + j),                                 \
                             b1 = _mm256_loadu_ps(b + r * bk + j + 8);                             \
                __m256 v = _mm256_set1_ps(a[r * ak]);                                              \
                s00 = FMADD(v, b0, s00);                                                           \
                s01 = FMADD(v, b1, s01);                                                           \
                v = _mm256_set1_ps(a[ar + r * ak]);                                                \
                s10 = FMADD(v, b0, s10);                                                           \
                s11 = FMADD(v, b1, s11);                                                           \
                v = _mm256_set1_ps(a[2 * ar + r * ak]);                                            \
                s20 = FMADD(v, b0, s20);                                                           \
                s21 = FMADD(v, b1, s21);                                                           \
                v = _mm256_set1_ps(a[3 * ar + r * ak]);                                            \
                s30 = FMADD(v, b0, s30);                                                           \
                s31 = FMADD(v, b1, s31);                                                           \
            }                                                                                      \
            if (accumulate) {                                                                      \
                s00 = _mm256_add_ps(_mm256_loadu_ps(c + j), s00);                                  \
                s01 = _mm256_add_ps(_mm256_loadu_ps(c + j + 8), s01);                              \
                s10 = _mm256_add_ps(_mm256_loadu_ps(c + cr + j), s10);                             \
                s11 = _mm256_add_ps(_mm256_loadu_ps(c + cr + j + 8), s11);                         \
                s20 = _mm256_add_ps(_mm256_loadu_ps(c + 2 * cr + j), s20);                         \
                s21 = _mm256_add_ps(_mm256_loadu_ps(c + 2 * cr + j + 8), s21);                     \
                s30 = _mm256_add_ps(_mm256_loadu_ps(c + 3 * cr + j), s30);                         \
                s31 = _mm256_add_ps(_mm256_loadu_ps(c + 3 * cr + j + 8), s31);                     \
            }                                                                                      \
            _mm256_storeu_ps(c + j, s00);                                                          \
            _mm256_storeu_ps(c + j + 8, s01);                                                      \
            _mm256_storeu_ps(c + cr + j, s10);                                                     \
            _mm256_storeu_ps(c + cr + j + 8, s11);                                                 \
            _mm256_storeu_ps(c + 2 * cr + j, s20);                                                 \
            _mm256_storeu_ps(c + 2 * cr + j + 8, s21);                                             \
            _mm256_storeu_ps(c + 3 * cr + j, s30);                                                 \
            _mm256_storeu_ps(c + 3 * cr + j + 8, s31);                                             \
        }                                                                                          \
        if constexpr (FUSED) {                                                                     \
            if (j < n)                                                                             \
                fourTailFma(c + j, a, k ? b + j : b, n - j, k, ar, ak, bk, cr, accumulate,         \
                            resume);                                                               \
        } else                                                                                     \
            for (size_t row = 0; row < 4; ++row)                                                   \
                rowAvx(c + row * cr + j, a + row * ar, k ? b + j : b, n - j, k, ak, bk,            \
                       accumulate, resume);                                                        \
    }
MIMIR_DEFINE_FOUR_ROWS(fourRowsFma, "avx,fma", _mm256_fmadd_ps, true)
MIMIR_DEFINE_FOUR_ROWS(fourRowsAvx, "avx", MIMIR_SEPARATE256, false)
#undef MIMIR_DEFINE_FOUR_ROWS
#define MIMIR_DEFINE_BINARY(NAME, TARGET, VEC, WIDTH, LOAD, STORE, OP)                             \
    MIMIR_SIMD_TARGET(TARGET) void NAME(float *c, const float *a, const float *b, std::size_t n) { \
        std::size_t i = 0;                                                                         \
        for (; i + WIDTH <= n; i += WIDTH)                                                         \
            STORE(c + i, OP(LOAD(a + i), LOAD(b + i)));                                            \
        for (; i < n; ++i)                                                                         \
            c[i] = OP##Scalar(a[i], b[i]);                                                         \
    }
// Use a scalar operator separately, rather than translating intrinsic names.
inline float _mm_add_psScalar(float a, float b) { return a + b; }
inline float _mm_mul_psScalar(float a, float b) { return a * b; }
inline float _mm256_add_psScalar(float a, float b) { return a + b; }
inline float _mm256_mul_psScalar(float a, float b) { return a * b; }
inline float _mm512_add_psScalar(float a, float b) { return a + b; }
inline float _mm512_mul_psScalar(float a, float b) { return a * b; }
MIMIR_DEFINE_BINARY(addSse, "sse2", __m128, 4, _mm_loadu_ps, _mm_storeu_ps, _mm_add_ps)
MIMIR_DEFINE_BINARY(mulSse, "sse2", __m128, 4, _mm_loadu_ps, _mm_storeu_ps, _mm_mul_ps)
MIMIR_DEFINE_BINARY(addAvx, "avx", __m256, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_add_ps)
MIMIR_DEFINE_BINARY(mulAvx, "avx", __m256, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_mul_ps)
MIMIR_DEFINE_BINARY(addAvx512, "avx512f", __m512, 16, _mm512_loadu_ps, _mm512_storeu_ps,
                    _mm512_add_ps)
MIMIR_DEFINE_BINARY(mulAvx512, "avx512f", __m512, 16, _mm512_loadu_ps, _mm512_storeu_ps,
                    _mm512_mul_ps)
#define MIMIR_DEFINE_AXPY(NAME, TARGET, VEC, WIDTH, SET, LOAD, STORE, FMADD, FUSED)                \
    MIMIR_SIMD_TARGET(TARGET) void NAME(float *c, const float *a, float scale, std::size_t n) {    \
        std::size_t i = 0;                                                                         \
        const VEC s = SET(scale);                                                                  \
        for (; i + WIDTH <= n; i += WIDTH)                                                         \
            STORE(c + i, FMADD(s, LOAD(a + i), LOAD(c + i)));                                      \
        axpyScalar<FUSED>(c + i, a + i, scale, n - i);                                             \
    }
MIMIR_DEFINE_AXPY(axpySse, "sse2", __m128, 4, _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps,
                  MIMIR_SEPARATE128, false)
MIMIR_DEFINE_AXPY(axpyAvx, "avx", __m256, 8, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps,
                  MIMIR_SEPARATE256, false)
MIMIR_DEFINE_AXPY(axpyAvx512, "avx512f", __m512, 16, _mm512_set1_ps, _mm512_loadu_ps,
                  _mm512_storeu_ps, MIMIR_SEPARATE512, false)
MIMIR_DEFINE_AXPY(axpyFma, "avx,fma", __m256, 8, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps,
                  _mm256_fmadd_ps, true)
MIMIR_DEFINE_AXPY(axpyAvx512Fma, "avx512f", __m512, 16, _mm512_set1_ps, _mm512_loadu_ps,
                  _mm512_storeu_ps, _mm512_fmadd_ps, true)
#undef MIMIR_DEFINE_ROWS
#undef MIMIR_DEFINE_BINARY
#undef MIMIR_DEFINE_AXPY
#undef MIMIR_SEPARATE128
#undef MIMIR_SEPARATE256
#undef MIMIR_SEPARATE512
#endif

Row rowFunction(bool fused) {
    const Isa isa = selectedIsa();
#ifdef MIMIR_SIMD_MULTIVERSION
    if (fused) {
        if (isa == Isa::AVX512)
            return rowAvx512Fma;
        if ((isa == Isa::AVX || isa == Isa::AVX2) && features().fma)
            return rowFma;
    } else {
        switch (isa) {
        case Isa::AVX512:
            return rowAvx512;
        case Isa::AVX2:
            return rowAvx2;
        case Isa::AVX:
            return rowAvx;
        case Isa::SSE2:
            return rowSse;
        default:
            break;
        }
    }
#else
    (void)isa;
#endif
    return fused ? rowScalar<true> : rowScalar<false>;
}
template <class Fn> void forRows(std::size_t rows, int workers, const Fn &fn) {
#ifdef _OPENMP
    workers = std::max(1, std::min(workers, int(std::min(rows, std::size_t(0x7fffffff)))));
    if (workers > 1 && !omp_in_parallel()) {
        const auto isa = selectedIsa();
#pragma omp parallel num_threads(workers)
        {
            IsaScope isa_scope(isa);
#pragma omp for schedule(static)
            for (std::size_t r = 0; r < rows; ++r)
                fn(r);
        }
        return;
    }
#else
    (void)workers;
#endif
    for (std::size_t r = 0; r < rows; ++r)
        fn(r);
}
void outputRows(float *c, const float *a, const float *b, size_t rows, size_t n, size_t k,
                size_t ar, size_t ak, size_t bk, size_t cr, bool accumulate, bool fused,
                bool resume) {
    if (!k) {
        const Row fn = rowFunction(fused);
        for (size_t row = 0; row < rows; ++row)
            fn(c + row * cr, a, b, n, 0, ak, bk, accumulate, resume);
        return;
    }
    size_t row = 0;
#ifdef MIMIR_SIMD_MULTIVERSION
    const auto isa = selectedIsa();
    // Keep AVX-512 on its wider existing kernel until measured independently.
    if ((n >= 16 || (fused && n >= 4)) && (isa == Isa::AVX || isa == Isa::AVX2) &&
        (!fused || features().fma)) {
        const auto fn = fused ? fourRowsFma : fourRowsAvx;
        for (; row + 4 <= rows; row += 4)
            fn(c + row * cr, a + row * ar, b, n, k, ar, ak, bk, cr, accumulate, resume);
    }
#endif
    const Row fn = rowFunction(fused);
    for (; row < rows; ++row)
        fn(c + row * cr, a + row * ar, b, n, k, ak, bk, accumulate, resume);
}
// Copy a B^T panel without the power-of-two leading-dimension cache conflicts
// of a scalar column gather. This is bitwise movement, never a reduction.
void packTransposeScalar(float *dst, const float *src, size_t columns, size_t reductions,
                         size_t stride) {
    for (size_t j = 0; j < columns; ++j)
        for (size_t r = 0; r < reductions; ++r)
            dst[r * columns + j] = src[j * stride + r];
}
#ifdef MIMIR_SIMD_MULTIVERSION
MIMIR_SIMD_TARGET("sse2")
void packTransposeSse(float *dst, const float *src, size_t columns, size_t reductions,
                      size_t stride) {
    size_t j = 0;
    for (; j + 4 <= columns; j += 4) {
        size_t r = 0;
        for (; r + 4 <= reductions; r += 4) {
            __m128 a = _mm_loadu_ps(src + j * stride + r),
                   b = _mm_loadu_ps(src + (j + 1) * stride + r);
            __m128 c = _mm_loadu_ps(src + (j + 2) * stride + r),
                   d = _mm_loadu_ps(src + (j + 3) * stride + r);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            _mm_storeu_ps(dst + r * columns + j, a);
            _mm_storeu_ps(dst + (r + 1) * columns + j, b);
            _mm_storeu_ps(dst + (r + 2) * columns + j, c);
            _mm_storeu_ps(dst + (r + 3) * columns + j, d);
        }
        for (; r < reductions; ++r)
            for (size_t lane = 0; lane < 4; ++lane)
                dst[r * columns + j + lane] = src[(j + lane) * stride + r];
    }
    for (; j < columns; ++j)
        for (size_t r = 0; r < reductions; ++r)
            dst[r * columns + j] = src[j * stride + r];
}
#endif
using PackTranspose = void (*)(float *, const float *, size_t, size_t, size_t);
PackTranspose transposePacker() {
#ifdef MIMIR_SIMD_MULTIVERSION
    if (selectedIsa() != Isa::Scalar && features().sse2)
        return packTransposeSse;
#endif
    return packTransposeScalar;
}
// Bounded, thread-local stack panels: reuse B over eight independent output
// rows, retaining increasing k order and adding to an existing C only once.
// Strides permit attention head slices without full transposes or copies.
void orderedGemm(float *c, const float *a, const float *b, size_t m, size_t n, size_t k, size_t ar,
                 size_t ak, size_t bk, size_t bc, size_t cr, bool accumulate, bool fused,
                 int workers, size_t batches = 1, size_t ab = 0, size_t bb = 0, size_t cb = 0,
                 bool resumeReduction = false) {
    if (!m || !n || !batches)
        return;
    // Contiguous right operands fitting a small cache working set do not need
    // packing; avoid setup overhead for small layers and convolution tiles.
    if (!k ||
        (bc == 1 && (m == 1 || (ak == 1 && k <= 64) || std::min(n, size_t(192)) <= 65536 / k))) {
        const size_t tile = workers > 1 ? 192 : n, tiles = (n + tile - 1) / tile;
        const size_t group = m >= 4 && n >= 16 ? 4 : 1, rowGroups = (m + group - 1) / group;
        forRows(batches * rowGroups * tiles, workers, [&](size_t task) {
            const size_t batch = task / (rowGroups * tiles),
                         row = ((task / tiles) % rowGroups) * group, j = (task % tiles) * tile;
            outputRows(c + batch * cb + row * cr + j, k ? a + batch * ab + row * ar : a,
                       k ? b + batch * bb + j : b, std::min(group, m - row), std::min(tile, n - j),
                       k, ar, ak, bk, cr, accumulate, fused, resumeReduction);
        });
        return;
    }
    constexpr size_t rowTile = 8, columnTile = 192, reductionTile = 32;
    const auto pack = transposePacker();
    const size_t rowTiles = (m + rowTile - 1) / rowTile,
                 columnTiles = (n + columnTile - 1) / columnTile;
    forRows(batches * rowTiles * columnTiles, workers, [&](size_t task) {
        const size_t batch = task / (rowTiles * columnTiles);
        task %= rowTiles * columnTiles;
        const float *batchA = a + batch * ab;
        const float *batchB = b + batch * bb;
        float *batchC = c + batch * cb;
        alignas(64) std::array<float, reductionTile * columnTile> panel;
        alignas(64) std::array<float, rowTile * columnTile> sums;
        const size_t firstRow = (task / columnTiles) * rowTile,
                     firstColumn = (task % columnTiles) * columnTile;
        const size_t rows = std::min(rowTile, m - firstRow),
                     columns = std::min(columnTile, n - firstColumn);
        if (resumeReduction)
            for (size_t row = 0; row < rows; ++row)
                std::copy_n(batchC + (firstRow + row) * cr + firstColumn, columns,
                            sums.data() + row * columns);
        for (size_t firstReduction = 0; firstReduction < k; firstReduction += reductionTile) {
            const size_t reductions = std::min(reductionTile, k - firstReduction);
            const float *source = batchB + firstReduction * bk + firstColumn * bc;
            if (bk == 1)
                pack(panel.data(), source, columns, reductions, bc);
            else
                for (size_t r = 0; r < reductions; ++r) {
                    if (bc == 1)
                        std::copy_n(source + r * bk, columns, panel.data() + r * columns);
                    else
                        for (size_t j = 0; j < columns; ++j)
                            panel[r * columns + j] = source[r * bk + j * bc];
                }
            outputRows(sums.data(), batchA + firstRow * ar + firstReduction * ak, panel.data(),
                       rows, columns, reductions, ar, ak, columns, columns, false, fused,
                       resumeReduction || firstReduction != 0);
        }
        for (size_t row = 0; row < rows; ++row)
            for (size_t j = 0; j < columns; ++j) {
                if (accumulate)
                    batchC[(firstRow + row) * cr + firstColumn + j] += sums[row * columns + j];
                else
                    batchC[(firstRow + row) * cr + firstColumn + j] = sums[row * columns + j];
            }
    });
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
} // namespace

const Features &features() {
    static const Features f = detect();
    return f;
}
bool supported(Isa isa) {
    if (isa == Isa::Scalar)
        return true;
#ifdef MIMIR_SIMD_MULTIVERSION
    const auto &f = features();
    switch (isa) {
    case Isa::SSE2:
        return f.sse2;
    case Isa::AVX:
        return f.avx;
    case Isa::AVX2:
        return f.avx2;
    case Isa::AVX512:
        return f.avx512f;
    default:
        return false;
    }
#else
    return false;
#endif
}
const char *isaName(Isa isa) {
    switch (isa) {
    case Isa::Scalar:
        return "scalar";
    case Isa::SSE2:
        return "sse2";
    case Isa::AVX:
        return "avx256";
    case Isa::AVX2:
        return "avx2";
    case Isa::AVX512:
        return "avx512f";
    }
    return "unknown";
}
namespace {
struct Environment {
    Isa isa;
    bool fixed;
};
const Environment &environment() {
    static const Environment value = [] {
        const char *setting = std::getenv("MIMIR_CPU_ISA");
        return Environment{environmentSelection(),
                           setting && *setting && std::strcmp(setting, "auto") != 0};
    }();
    return value;
}
}
Isa selectedIsa() {
    const int explicitIsa = requested.load(std::memory_order_relaxed);
    if (explicitIsa >= 0)
        return Isa(explicitIsa);
    const auto &setting = environment();
    if (setting.fixed)
        return setting.isa;
    return scoped_isa >= 0 ? Isa(scoped_isa) : setting.isa;
}
IsaScope::IsaScope(Isa isa) : previous_(scoped_isa) {
    if (!supported(isa))
        throw std::invalid_argument("Unsupported scoped CPU ISA");
    scoped_isa = int(isa);
}
IsaScope::~IsaScope() { scoped_isa = previous_; }
bool selectionIsFixed() {
    return requested.load(std::memory_order_relaxed) >= 0 || environment().fixed || scoped_isa >= 0;
}
std::vector<Isa> calibrationCandidates() {
    const auto selected = selectedIsa();
    if (selectionIsFixed())
        return {selected};
    std::vector<Isa> choices{selected};
    if (supported(Isa::AVX512) && supported(Isa::AVX2) && selected != Isa::AVX2)
        choices.push_back(Isa::AVX2);
    // A narrow-vector baseline is useful for small memory/pointwise kernels;
    // precision remains unchanged and every candidate must pass exact parity.
    if (supported(Isa::SSE2) && selected != Isa::SSE2)
        choices.push_back(Isa::SSE2);
    return choices;
}
bool requestIsa(Isa isa) {
    if (!supported(isa))
        return false;
    requested.store(int(isa), std::memory_order_relaxed);
    return true;
}
void clearIsaRequest() { requested.store(-1, std::memory_order_relaxed); }
void matmul(float *c, const float *a, const float *b, std::size_t m, std::size_t n, std::size_t k,
            bool accumulate, bool fused, int workers) {
    orderedGemm(c, a, b, m, n, k, k, 1, n, 1, n, accumulate, fused, workers);
}
void matmulBatched(float *c, const float *a, const float *b, std::size_t batches, std::size_t m,
                   std::size_t n, std::size_t k, bool fused, int workers) {
    orderedGemm(c, a, b, m, n, k, k, 1, n, 1, n, false, fused, workers, batches, m * k, k * n,
                m * n);
}
void matmulTranspose(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                     std::size_t k, bool fused, int workers) {
    if (!m || !n)
        return;
    if (!k) {
        matmul(c, a, b, m, n, 0, false, fused, workers);
        return;
    }
    // Fixed scratch: 24 KiB per active worker, independent of matrix sizes.
    // Keep accumulators live numerically across reduction tiles: resume loads
    // the previous FP32 accumulator, rather than summing partial dot products.
    const auto pack = transposePacker();
    constexpr std::size_t reductionTile = 32, columnTile = 192, rowTile = 16;
    const std::size_t rowTiles = (m + rowTile - 1) / rowTile,
                      columnTiles = (n + columnTile - 1) / columnTile;
    forRows(rowTiles * columnTiles, workers, [&](std::size_t task) {
        std::array<float, reductionTile * columnTile> packed;
        const std::size_t firstRow = (task / columnTiles) * rowTile,
                          firstColumn = (task % columnTiles) * columnTile;
        const std::size_t columns = std::min(columnTile, n - firstColumn),
                          lastRow = std::min(m, firstRow + rowTile);
        for (std::size_t firstReduction = 0; firstReduction < k; firstReduction += reductionTile) {
            const std::size_t reductions = std::min(reductionTile, k - firstReduction);
            pack(packed.data(), b + firstColumn * k + firstReduction, columns, reductions, k);
            outputRows(c + firstRow * n + firstColumn, a + firstRow * k + firstReduction,
                       packed.data(), lastRow - firstRow, columns, reductions, k, 1, columns, n,
                       false, fused, firstReduction != 0);
        }
    });
}
void matmulLeftTranspose(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                         std::size_t k, bool fused, int workers) {
    orderedGemm(c, a, b, k, n, m, 1, k, n, 1, n, false, fused, workers);
}
void matmulStrided(float *c, const float *a, const float *b, size_t m, size_t n, size_t k,
                   size_t ar, size_t ak, size_t bk, size_t bc, size_t cr, bool accumulate,
                   bool fused, int workers) {
    orderedGemm(c, a, b, m, n, k, ar, ak, bk, bc, cr, accumulate, fused, workers);
}
void matmulStridedContinue(float *c, const float *a, const float *b, size_t m, size_t n, size_t k,
                           size_t ar, size_t ak, size_t bk, size_t bc, size_t cr, bool fused,
                           int workers) {
    orderedGemm(c, a, b, m, n, k, ar, ak, bk, bc, cr, false, fused, workers, 1, 0, 0, 0, true);
}
void matmulTransposeBiased(float *c, const float *a, const float *b, const float *bias, size_t m,
                           size_t n, size_t k, int workers) {
    if (!bias) {
        matmulTranspose(c, a, b, m, n, k, false, workers);
        return;
    }
    if (!m || !n)
        return;
    const Row fn = rowFunction(false);
    const auto pack = transposePacker();
    constexpr size_t kt = 32, nt = 192, mt = 16;
    const size_t columns = (n + nt - 1) / nt, rows = (m + mt - 1) / mt;
    forRows(rows * columns, workers, [&](size_t task) {
        std::array<float, kt * nt> panel;
        const size_t r0 = (task / columns) * mt, j0 = (task % columns) * nt;
        const size_t nr = std::min(mt, m - r0), nc = std::min(nt, n - j0);
        for (size_t row = 0; row < nr; ++row)
            std::copy_n(bias + j0, nc, c + (r0 + row) * n + j0);
        for (size_t k0 = 0; k0 < k; k0 += kt) {
            const size_t nk = std::min(kt, k - k0);
            pack(panel.data(), b + j0 * k + k0, nc, nk, k);
            for (size_t row = 0; row < nr; ++row)
                fn(c + (r0 + row) * n + j0, a + (r0 + row) * k + k0, panel.data(), nc, nk, 1, nc,
                   false, true);
        }
    });
}
void add(float *c, const float *a, const float *b, std::size_t n) {
    Binary fn = addScalar;
#ifdef MIMIR_SIMD_MULTIVERSION
    switch (selectedIsa()) {
    case Isa::AVX512:
        fn = addAvx512;
        break;
    case Isa::AVX:
    case Isa::AVX2:
        fn = addAvx;
        break;
    case Isa::SSE2:
        fn = addSse;
        break;
    default:
        break;
    }
#endif
    if (n)
        fn(c, a, b, n);
}
void mul(float *c, const float *a, const float *b, std::size_t n) {
    Binary fn = mulScalar;
#ifdef MIMIR_SIMD_MULTIVERSION
    switch (selectedIsa()) {
    case Isa::AVX512:
        fn = mulAvx512;
        break;
    case Isa::AVX:
    case Isa::AVX2:
        fn = mulAvx;
        break;
    case Isa::SSE2:
        fn = mulSse;
        break;
    default:
        break;
    }
#endif
    if (n)
        fn(c, a, b, n);
}
AxpyKernel preparedAxpy(bool fused) {
    Axpy fn = fused ? axpyScalar<true> : axpyScalar<false>;
#ifdef MIMIR_SIMD_MULTIVERSION
    const Isa isa = selectedIsa();
    if (fused) {
        if (isa == Isa::AVX512)
            fn = axpyAvx512Fma;
        else if ((isa == Isa::AVX || isa == Isa::AVX2) && features().fma)
            fn = axpyFma;
    } else {
        switch (isa) {
        case Isa::AVX512:
            fn = axpyAvx512;
            break;
        case Isa::AVX:
        case Isa::AVX2:
            fn = axpyAvx;
            break;
        case Isa::SSE2:
            fn = axpySse;
            break;
        default:
            break;
        }
    }
#endif
    return fn;
}
void axpy(float *c, const float *a, float scale, std::size_t n, bool fused) {
    if (n)
        preparedAxpy(fused)(c, a, scale, n);
}

#ifdef MIMIR_SIMD_MULTIVERSION
MIMIR_SIMD_TARGET("avx,fma")
static float dotFmaContinue(const float *a, const float *b, size_t n, float result, size_t as,
                            size_t bs) {
    for (size_t i = 0; i < n; ++i)
        result = std::fma(a[i * as], b[i * bs], result);
    return result;
}
#endif
float dotContinue(const float *a, const float *b, size_t n, float result, size_t as, size_t bs,
                  bool fused) {
#ifdef MIMIR_SIMD_MULTIVERSION
    if (fused) {
        const auto isa = selectedIsa();
        if ((isa == Isa::AVX || isa == Isa::AVX2 || isa == Isa::AVX512) && features().fma)
            return dotFmaContinue(a, b, n, result, as, bs);
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        if (fused)
            result = std::fma(a[i * as], b[i * bs], result);
        else
            result += a[i * as] * b[i * bs];
    }
    return result;
}
float dot(const float *a, const float *b, std::size_t n, bool fused) {
    return dotContinue(a, b, n, 0.f, 1, 1, fused);
}

namespace {
std::uint16_t encodeHalf(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u, exponent = (bits >> 23) & 0xffu;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 255)
        return std::uint16_t(sign | 0x7c00u | (mantissa ? 0x200u : 0));
    const int e = int(exponent) - 112;
    if (e >= 31)
        return std::uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10)
            return std::uint16_t(sign);
        mantissa |= 0x800000u;
        const unsigned shift = unsigned(14 - e);
        return std::uint16_t(
            sign | ((mantissa + ((1u << (shift - 1)) - 1u) + ((mantissa >> shift) & 1u)) >> shift));
    }
    return std::uint16_t(
        sign | ((std::uint32_t(e) << 10) + ((mantissa + 0xfffu + ((mantissa >> 13) & 1u)) >> 13)));
}
float decodeHalf(std::uint16_t half) {
    const std::uint32_t sign = (half & 0x8000u) << 16, exponent = (half >> 10) & 31u;
    std::uint32_t mantissa = half & 0x3ffu, bits;
    if (exponent == 0) {
        bits = sign;
        if (mantissa) {
            int e = -14;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                --e;
            }
            bits |= (std::uint32_t(e + 127) << 23) | ((mantissa & 0x3ffu) << 13);
        }
    } else if (exponent == 31)
        bits = sign | 0x7f800000u | (mantissa << 13);
    else
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
#ifdef MIMIR_SIMD_MULTIVERSION
MIMIR_SIMD_TARGET("avx,f16c") void encodeF16c(std::uint16_t *dst, const float *src, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    for (; i < n; ++i)
        dst[i] = encodeHalf(src[i]);
}
MIMIR_SIMD_TARGET("avx,f16c") void decodeF16c(float *dst, const std::uint16_t *src, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(
            dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i))));
    for (; i < n; ++i)
        dst[i] = decodeHalf(src[i]);
}
#endif
}
void fp32ToFp16(std::uint16_t *dst, const float *src, std::size_t count) {
#ifdef MIMIR_SIMD_MULTIVERSION
    const Isa isa = selectedIsa();
    if (features().f16c && (isa == Isa::AVX || isa == Isa::AVX2 || isa == Isa::AVX512)) {
        encodeF16c(dst, src, count);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = encodeHalf(src[i]);
}
void fp16ToFp32(float *dst, const std::uint16_t *src, std::size_t count) {
#ifdef MIMIR_SIMD_MULTIVERSION
    const Isa isa = selectedIsa();
    if (features().f16c && (isa == Isa::AVX || isa == Isa::AVX2 || isa == Isa::AVX512)) {
        decodeF16c(dst, src, count);
        return;
    }
#endif
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = decodeHalf(src[i]);
}
} // namespace RuntimeSimd
