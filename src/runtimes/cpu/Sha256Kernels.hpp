#pragma once
#include <cstddef>
#include <cstdint>

// Private implementation: never include ISA types in the public hashing API.
#if !defined(MIMIR_SHA_PORTABLE_ONLY) && (defined(__x86_64__) || defined(_M_X64)) &&               \
    (defined(__GNUC__) || defined(__clang__))
#define MIMIR_SHA_NATIVE_KERNEL 1
#include <cpuid.h>
#include <immintrin.h>
#define MIMIR_SHA_TARGET __attribute__((target("sha,ssse3,sse2")))
#else
#define MIMIR_SHA_NATIVE_KERNEL 0
#endif

namespace Mimir::Sha256Acceleration::detail {
inline bool hardwareAvailable() {
#if MIMIR_SHA_NATIVE_KERNEL
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0, nullptr) < 7 || !__get_cpuid(1, &a, &b, &c, &d) || !(d & (1u << 26)) ||
        !(c & (1u << 9)))
        return false;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
        return false;
    return (b & (1u << 29)) != 0;
#else
    return false;
#endif
}

#if MIMIR_SHA_NATIVE_KERNEL
// Digest state is stored in ordinary ABCDEFGH order. SHA256RNDS2 operates
// on two interleaved halves (ABEF/CDGH). Four 128-bit messages form a circular
// SHA256MSG1/SHA256MSG2 schedule; no scalar expansion is required.
MIMIR_SHA_TARGET inline void transform(std::uint32_t *digest, const unsigned char *message,
                                       std::size_t blocks, const std::uint32_t *constants) {
    const __m128i byte_order = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i *>(digest));
    __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i *>(digest + 4));
    __m128i temp = _mm_shuffle_epi32(first, 0xb1);
    second = _mm_shuffle_epi32(second, 0x1b);
    first = _mm_alignr_epi8(temp, second, 8);
    second = _mm_unpacklo_epi64(second, _mm_srli_si128(temp, 8));
    for (std::size_t block = 0; block < blocks; ++block) {
        const __m128i saved_first = first, saved_second = second;
        __m128i words[4];
        const auto *source = message + block * 64;
        for (unsigned i = 0; i < 4; ++i)
            words[i] = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(source + i * 16)), byte_order);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 16
#endif
        for (unsigned group = 0; group < 16; ++group) {
            const unsigned i = group & 3;
            if (group >= 4) {
                words[i] = _mm_sha256msg1_epu32(words[i], words[(i + 1) & 3]);
                const auto middle = _mm_alignr_epi8(words[(i + 3) & 3], words[(i + 2) & 3], 4);
                words[i] = _mm_add_epi32(words[i], middle);
                words[i] = _mm_sha256msg2_epu32(words[i], words[(i + 3) & 3]);
            }
            __m128i rounds = _mm_add_epi32(
                words[i],
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(constants + group * 4)));
            second = _mm_sha256rnds2_epu32(second, first, rounds);
            rounds = _mm_shuffle_epi32(rounds, 0x0e);
            first = _mm_sha256rnds2_epu32(first, second, rounds);
        }
        first = _mm_add_epi32(first, saved_first);
        second = _mm_add_epi32(second, saved_second);
    }
    temp = _mm_shuffle_epi32(first, 0x1b);
    second = _mm_shuffle_epi32(second, 0xb1);
    first = _mm_unpacklo_epi64(temp, _mm_srli_si128(second, 8));
    second = _mm_alignr_epi8(second, temp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(digest), first);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(digest + 4), second);
}
#endif
}
#if MIMIR_SHA_NATIVE_KERNEL
#undef MIMIR_SHA_TARGET
#endif
