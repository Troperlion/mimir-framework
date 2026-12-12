#include "runtimes/cpu/CpuLowPrecision.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
static volatile float sink = 0;
template <class Fn> double time(Fn &&fn) {
    std::vector<double> times;
    for (int i = 0; i < 7; ++i) {
        auto start = std::chrono::steady_clock::now();
        fn();
        times.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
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
    if (argc > 3 || maximum < 1)
        throw std::invalid_argument(
            "Usage: benchmark_cpu_low_precision [positive max_workers] [auto|avx2]");
    return maximum > 1 ? std::vector<int>{1, maximum} : std::vector<int>{1};
}
int main(int argc, char **argv) {
    const auto workersToTest = workerCounts(argc, argv);
    const char *requestedPolicy = argc > 2 ? argv[2] : "avx2";
    if (std::strcmp(requestedPolicy, "auto") && std::strcmp(requestedPolicy, "avx2"))
        throw std::invalid_argument("Low-precision benchmark policy must be auto or avx2");
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_LOW_PRECISION", requestedPolicy);
#else
    setenv("MIMIR_CPU_LOW_PRECISION", requestedPolicy, 1);
#endif
    std::cout << "{\"worker_limit\":" << workersToTest.back() << ",\"requested_policy\":\""
              << requestedPolicy << "\",\"rows\":[";
    bool comma = false;
    for (const auto &shape :
         {std::vector<std::size_t>{1, 256, 256}, std::vector<std::size_t>{1, 31005, 256},
          std::vector<std::size_t>{16, 256, 256}, std::vector<std::size_t>{256, 704, 256},
          std::vector<std::size_t>{256, 256, 704}})
        for (bool half : {false, true})
            for (int workers : workersToTest) {
                const auto m = shape[0], n = shape[1], k = shape[2];
                std::vector<std::uint16_t> a(m * k), b(n * k);
                std::vector<float> af(a.size()), bf(b.size()), low(m * n), reference(m * n);
                for (std::size_t i = 0; i < a.size(); ++i)
                    a[i] = half ? std::uint16_t(0x3800 + (i % 13) * 32)
                                : std::uint16_t(0x3f00 + (i % 13) * 4);
                for (std::size_t i = 0; i < b.size(); ++i)
                    b[i] = half ? std::uint16_t(0xb800 + (i % 17) * 16)
                                : std::uint16_t(0xbf00 + (i % 17) * 2);
                if (half) {
                    RuntimeSimd::fp16ToFp32(af.data(), a.data(), a.size());
                    RuntimeSimd::fp16ToFp32(bf.data(), b.data(), b.size());
                } else {
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        std::uint32_t v = std::uint32_t(a[i]) << 16;
                        std::memcpy(&af[i], &v, 4);
                    }
                    for (std::size_t i = 0; i < b.size(); ++i) {
                        std::uint32_t v = std::uint32_t(b[i]) << 16;
                        std::memcpy(&bf[i], &v, 4);
                    }
                }
                const char *actualBackend = nullptr;
                auto run = [&]() {
                    if (half)
                        actualBackend = RuntimeCpuLowPrecision::matmulF16(
                            a.data(), a.size(), b.data(), b.size(), low.data(), low.size(), m, n, k,
                            workers);
                    else
                        actualBackend = RuntimeCpuLowPrecision::matmulBf16(
                            a.data(), a.size(), b.data(), b.size(), low.data(), low.size(), m, n, k,
                            workers);
                    sink = low[0];
                };
                auto old = [&]() {
                    RuntimeSimd::matmulTranspose(reference.data(), af.data(), bf.data(), m, n, k,
                                                 true, workers);
                    sink = reference[0];
                };
                run();
                old();
                double error = 0;
                for (std::size_t i = 0; i < low.size(); ++i)
                    error = std::max(error, std::abs(double(low[i]) - reference[i]));
                const double native = time(run), fp32 = time(old);
                if (comma)
                    std::cout << ',';
                comma = true;
                std::cout << "{\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k
                          << ",\"workers\":" << workers << ",\"type\":\"" << (half ? "f16" : "bf16")
                          << "\",\"backend\":\"" << actualBackend << "\",\"native_us\":" << native
                          << ",\"expanded_fp32_us\":" << fp32
                          << ",\"fp32_over_native\":" << fp32 / native << ",\"max_error\":" << error
                          << '}';
            }
    std::cout << "]}\n";
}
