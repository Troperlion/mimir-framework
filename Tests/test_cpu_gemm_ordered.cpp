#include "runtimes/cpu/SimdDispatch.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

// Register blocking must preserve each output's scalar reduction order,
// including non-fused gradients, accumulation, odd tails and packed panels.
int main() {
    using RuntimeSimd::Isa;
    unsigned cases = 0;
    for (auto isa : {Isa::SSE2, Isa::AVX, Isa::AVX2, Isa::AVX512}) {
        if (!RuntimeSimd::supported(isa))
            continue;
        for (bool fused : {false, true})
            for (int workers : {1, 2})
                for (size_t m : {size_t(1), size_t(4), size_t(7), size_t(17)})
                    for (size_t n : {size_t(10), size_t(16), size_t(33), size_t(193), size_t(769)})
                        for (size_t k :
                             {size_t(0), size_t(1), size_t(31), size_t(65), size_t(129)}) {
                            std::vector<float> a(m * k), b(n * k), expected(m * n), actual(m * n);
                            for (size_t i = 0; i < a.size(); ++i)
                                a[i] = float(int(i % 29) - 14) / 29;
                            for (size_t i = 0; i < b.size(); ++i)
                                b[i] = float(int(i % 23) - 11) / 23;
                            for (int kind = 0; kind < 5; ++kind) {
                                const auto run = [&](std::vector<float> &c) {
                                    if (kind == 0)
                                        RuntimeSimd::matmulTranspose(c.data(), a.data(), b.data(),
                                                                     m, n, k, fused, workers);
                                    else if (kind == 4)
                                        RuntimeSimd::matmulStridedContinue(c.data(), a.data(),
                                                                           b.data(), m, n, k, k, 1,
                                                                           n, 1, n, fused, workers);
                                    else
                                        RuntimeSimd::matmulStrided(c.data(), a.data(), b.data(), m,
                                                                   n, k, kind == 3 ? 1 : k,
                                                                   kind == 3 ? m : 1, n, 1, n,
                                                                   kind == 2, fused, workers);
                                };
                                expected.assign(m * n, .125f);
                                actual = expected;
                                RuntimeSimd::requestIsa(Isa::Scalar);
                                run(expected);
                                RuntimeSimd::requestIsa(isa);
                                run(actual);
                                if (std::memcmp(expected.data(), actual.data(),
                                                actual.size() * sizeof(float)))
                                    throw std::runtime_error(
                                        "GEMM changed ordered FP32 output bits");
                                ++cases;
                            }
                        }
    }
    RuntimeSimd::clearIsaRequest();
    std::cout << "CPU_GEMM_ORDERED_OK cases=" << cases << '\n';
}
