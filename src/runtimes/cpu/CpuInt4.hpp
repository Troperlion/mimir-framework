#pragma once
#include <cstddef>
#include <cstdint>

// Explicit weight-only format, not an automatic conversion of an FP32 model:
// B[n,ceil(k/2)] stores low nibble first, each q in [0,15] means q-8,
// and scales[n] contains finite, strictly-positive per-output-row scales.
// An odd K ignores the unused high nibble at the end of each packed row.
namespace RuntimeCpuInt4 {
bool compiled();
bool available();
// MIMIR_CPU_LOW_PRECISION=auto|scalar|avx2. Other forced formats reject.
// The independent MIMIR_CPU_ISA/requestIsa restriction is always honored.
const char *selectedBackend();
// A[m,k] * transpose(dequantized B[n,k]) -> C[m,n], FP32 accumulation.
// Validates element/byte counts, finite A/scales and finite output. Results
// are staged before committing; caller buffers and aliases survive failures.
// SIMD reduction grouping can change final FP32 rounding, as in mixed precision.
// Auto batched GEMM decodes bounded panels once and returns "fp32" for this
// vectorized path. GEMV and forced backends retain direct packed dot products.
const char *matmul(const float *a, std::size_t a_count, const std::uint8_t *b,
                   std::size_t packed_bytes, const float *scales, std::size_t scale_count, float *c,
                   std::size_t c_count, std::size_t m, std::size_t n, std::size_t k,
                   int workers = 1);
}
