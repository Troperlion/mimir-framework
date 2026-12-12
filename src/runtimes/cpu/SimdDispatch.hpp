#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// CPU ISA dispatch is independent of GPU routing. No ISA-specific type escapes
// this header, including when CPU dispatch headers are parsed by nvcc or HIP.
namespace RuntimeSimd {
enum class Isa { Scalar, SSE2, AVX, AVX2, AVX512 };
struct Features {
    bool sse2 = false, sse3 = false, ssse3 = false, sse41 = false, sse42 = false;
    bool avx = false, avx2 = false, avx512f = false, avx512dq = false;
    bool avx512bw = false, avx512vl = false, fma = false, f16c = false;
    bool bmi1 = false, bmi2 = false;
    std::uint64_t xcr0 = 0;
};
const Features &features();
bool supported(Isa isa);
const char *isaName(Isa isa);
// MIMIR_CPU_ISA=auto/scalar/sse2/avx/avx256/avx2/avx512 is checked once.
// Invalid or unsupported environment requests throw, never run illegal code.
Isa selectedIsa();
bool requestIsa(Isa isa); // Unsupported requests return false, preserving selection.
void clearIsaRequest();

// Local overrides never override an explicit MIMIR_CPU_ISA or requestIsa().
// They are nested and thread-local; parallel helpers propagate the chosen ISA
// to their OpenMP workers instead of mutating the process-wide request.
class IsaScope {
    int previous_;

  public:
    explicit IsaScope(Isa isa);
    ~IsaScope();
    IsaScope(const IsaScope &) = delete;
    IsaScope &operator=(const IsaScope &) = delete;
};
bool selectionIsFixed();
std::vector<Isa> calibrationCandidates();
using AxpyKernel = void (*)(float *, const float *, float, std::size_t);
// Select once outside fine-grained loops; the returned pointer remains valid.
AxpyKernel preparedAxpy(bool fused = false);

// Every output accumulates k in increasing order; SIMD lanes are independent
// outputs, never a reassociated horizontal reduction. fused=false uses separate
// FP32 multiply/add. fused=true uses correctly rounded std::fma or hardware FMA
// consistently, including tails and the scalar fallback.
void matmul(float *c, const float *a, const float *b, std::size_t m, std::size_t n, std::size_t k,
            bool accumulate = false, bool fused = false, int workers = 1);
void matmulBatched(float *c, const float *a, const float *b, std::size_t batches, std::size_t m,
                   std::size_t n, std::size_t k, bool fused = false, int workers = 1);
void matmulTranspose(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                     std::size_t k, bool fused = false, int workers = 1);
// A[m,k], B[m,n] -> C[k,n].
void matmulLeftTranspose(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                         std::size_t k, bool fused = false, int workers = 1);
// Internal strided GEMM: A[row*ar+k*ak], B[k*bk+col*bc], C[row*cr+col].
// Each output reduces in increasing k order; accumulate adds the completed dot once.
void matmulStrided(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                   std::size_t k, std::size_t ar, std::size_t ak, std::size_t bk, std::size_t bc,
                   std::size_t cr, bool accumulate, bool fused, int workers = 1);
// Resume each ordered reduction from C. Unlike accumulate=true, this adds
// every product to the existing accumulator, rather than adding a partial dot.
void matmulStridedContinue(float *c, const float *a, const float *b, std::size_t m, std::size_t n,
                           std::size_t k, std::size_t ar, std::size_t ak, std::size_t bk,
                           std::size_t bc, std::size_t cr, bool fused = false, int workers = 1);
// Separate multiply/add with a bias SEED, preserving attention's original rounding.
void matmulTransposeBiased(float *c, const float *a, const float *b, const float *bias,
                           std::size_t m, std::size_t n, std::size_t k, int workers = 1);
void add(float *out, const float *a, const float *b, std::size_t count);
void mul(float *out, const float *a, const float *b, std::size_t count);
// out[i] += scale*x[i]; exact in-place aliasing is supported.
void axpy(float *out, const float *x, float scale, std::size_t count, bool fused = false);
float dot(const float *a, const float *b, std::size_t count, bool fused = false);
// Continue a single ordered reduction from a previous accumulator. Strides
// support convolution rows without packing or changing any FMA rounding.
float dotContinue(const float *a, const float *b, std::size_t count, float initial,
                  std::size_t a_step = 1, std::size_t b_step = 1, bool fused = false);
void fp32ToFp16(std::uint16_t *dst, const float *src, std::size_t count);
void fp16ToFp32(float *dst, const std::uint16_t *src, std::size_t count);
} // namespace RuntimeSimd
