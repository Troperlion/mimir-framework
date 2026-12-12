#pragma once
#include <cstddef>
#include <cstdint>

// Native low-precision GEMM: A[m,k] * transpose(B[n,k]) -> C[m,n].
// Counts are element counts, not bytes. All functions validate geometry and
// stage the complete result before replacing caller storage. Input/output
// aliasing is therefore supported. No storage ownership is transferred.
namespace RuntimeCpuLowPrecision {
enum class Kind { Int8, BF16, F16 };
// MIMIR_CPU_LOW_PRECISION=auto|scalar|avx2|vnni|avx512bf16|amx.
// A forced incompatible/unavailable path throws std::invalid_argument.
// Auto AVX2 BF16/F16 expansion is enabled for single-row GEMV (k >= 64).
// Other floating shapes fall back to "fp32": expand each operand once, then
// use ordered SIMD GEMM. "scalar" remains the explicit scalar implementation.
// The direct avx2 path remains explicitly selectable.
// Auto AMX also depends on geometry and Linux permission; it never changes
// the global machine configuration. Returns a literal static backend name.
const char *selectedBackend(Kind kind, std::size_t m = 16, std::size_t n = 16, std::size_t k = 64);
bool compiledBackend(const char *name);
const char *matmulInt8(const std::int8_t *a, std::size_t a_count, const std::int8_t *b,
                       std::size_t b_count, std::int64_t *c, std::size_t c_count, std::size_t m,
                       std::size_t n, std::size_t k, int workers = 1);
// Mixed precision: BF16/F16 inputs, FP32 accumulation. SIMD/AMX reductions
// follow their ISA grouping and may differ from scalar FP32 rounding.
const char *matmulBf16(const std::uint16_t *a, std::size_t a_count, const std::uint16_t *b,
                       std::size_t b_count, float *c, std::size_t c_count, std::size_t m,
                       std::size_t n, std::size_t k, int workers = 1);
const char *matmulF16(const std::uint16_t *a, std::size_t a_count, const std::uint16_t *b,
                      std::size_t b_count, float *c, std::size_t c_count, std::size_t m,
                      std::size_t n, std::size_t k, int workers = 1);
}
