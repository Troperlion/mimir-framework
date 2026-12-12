// Explicit packed-weight microbenchmark. Expanded FP32 weights are prepared
// outside timing; no automatic model quantization or end-to-end gain claim.
#include "runtimes/cpu/CpuInt4.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
static volatile float sink = 0;
template <class F> double time(F &&fn) {
    std::vector<double> times;
    for (int i = 0; i < 7; ++i) {
        auto s = std::chrono::steady_clock::now();
        fn();
        times.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s)
                .count());
    }
    std::sort(times.begin(), times.end());
    return times[3];
}
static std::vector<int> workerCounts(int argc, char **argv) {
    int maximum = 3;
#ifdef _OPENMP
    maximum = std::min(maximum, std::min(omp_get_max_threads(), omp_get_num_procs()));
#else
    maximum = 1;
#endif
    if (const char *limit = std::getenv("OMP_THREAD_LIMIT"))
        maximum = std::min(maximum, std::stoi(limit));
    if (argc > 1)
        maximum = std::min(maximum, std::stoi(argv[1]));
    if (argc > 2 || maximum < 1)
        throw std::invalid_argument("Usage: benchmark_cpu_int4 [positive max_workers]");
    return maximum > 1 ? std::vector<int>{1, maximum} : std::vector<int>{1};
}
int main(int argc, char **argv) {
    const auto workersToTest = workerCounts(argc, argv);
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_LOW_PRECISION", "auto");
#else
    setenv("MIMIR_CPU_LOW_PRECISION", "auto", 1);
#endif
    std::cout << "{\"worker_limit\":" << workersToTest.back() << ",\"rows\":[";
    bool comma = false;
    for (const auto &shape :
         {std::vector<std::size_t>{1, 31005, 256}, std::vector<std::size_t>{256, 704, 256}})
        for (int workers : workersToTest) {
            const auto m = shape[0], n = shape[1], k = shape[2], stride = k / 2 + k % 2;
            std::vector<float> a(m * k), scales(n), expanded(n * k), native(m * n),
                reference(m * n);
            std::vector<std::uint8_t> packed(n * stride);
            for (std::size_t i = 0; i < a.size(); ++i)
                a[i] = float(int(i % 29) - 14) * .03125f;
            for (std::size_t i = 0; i < packed.size(); ++i)
                packed[i] = std::uint8_t((i * 37 + 19) % 256);
            for (std::size_t i = 0; i < n; ++i) {
                scales[i] = float(i % 17 + 1) / 128.f;
                for (std::size_t d = 0; d < k; ++d)
                    expanded[i * k + d] =
                        float(int((packed[i * stride + d / 2] >> (4 * (d % 2))) & 15) - 8) *
                        scales[i];
            }
            const char *actualBackend = nullptr;
            auto low = [&]() {
                actualBackend = RuntimeCpuInt4::matmul(
                    a.data(), a.size(), packed.data(), packed.size(), scales.data(), scales.size(),
                    native.data(), native.size(), m, n, k, workers);
                sink = native[0];
            };
            auto fp = [&]() {
                RuntimeSimd::matmulTranspose(reference.data(), a.data(), expanded.data(), m, n, k,
                                             true, workers);
                sink = reference[0];
            };
            low();
            fp();
            double error = 0;
            for (std::size_t i = 0; i < native.size(); ++i)
                error = std::max(error, std::abs(double(native[i]) - reference[i]));
            double x = time(low), y = time(fp);
            if (comma)
                std::cout << ',';
            comma = true;
            std::cout << "{\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k
                      << ",\"workers\":" << workers << ",\"backend\":\"" << actualBackend
                      << "\",\"packed_us\":" << x << ",\"expanded_fp32_us\":" << y
                      << ",\"fp32_over_packed\":" << y / x << ",\"max_error\":" << error << '}';
        }
    std::cout << "]}\n";
}
