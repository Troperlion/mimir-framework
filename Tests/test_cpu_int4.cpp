#include "runtimes/cpu/CpuInt4.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
static void check(bool yes, const char *text) {
    if (!yes)
        throw std::runtime_error(text);
}
static void mode(const char *value) {
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_LOW_PRECISION", value ? value : "");
#else
    if (value)
        setenv("MIMIR_CPU_LOW_PRECISION", value, 1);
    else
        unsetenv("MIMIR_CPU_LOW_PRECISION");
#endif
}
static void parity(const char *backend, std::size_t m, std::size_t n, std::size_t k) {
    mode(backend);
    const auto stride = k / 2 + k % 2;
    std::vector<float> a(m * k + 1), scales(n + 2);
    std::vector<std::uint8_t> packed(n * stride + 3);
    std::vector<float> result(m * n, 51.f);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = float(int(i % 37) - 18) * .03125f;
    for (std::size_t i = 0; i < packed.size(); ++i)
        packed[i] = static_cast<std::uint8_t>((i * 17 + 3) % 256);
    for (std::size_t i = 0; i < scales.size(); ++i)
        scales[i] = float(i + 1) / 32.f;
    const auto selected = RuntimeCpuInt4::matmul(
        a.data() + 1, a.size() - 1, packed.data() + 3, packed.size() - 3, scales.data() + 1,
        scales.size() - 1, result.data(), result.size(), m, n, k, 3);
    check(std::string(backend) == "auto" || selected == std::string(backend),
          "wrong INT4 backend reporting");
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t col = 0; col < n; ++col) {
            double expected = 0, magnitude = 0;
            for (std::size_t d = 0; d < k; ++d) {
                const auto byte = packed[3 + col * stride + d / 2];
                const int q = int((byte >> (4 * (d % 2))) & 15) - 8;
                const double x = double(a[1 + row * k + d]) * q * scales[1 + col];
                expected += x;
                magnitude += std::abs(x);
            }
            check(std::abs(result[row * n + col] - expected) <= 4e-6 * (1 + magnitude),
                  "packed INT4 arithmetic mismatch");
        }
    // Explicit output/input alias. The first m*n floats overlap activations.
    if (a.size() - 1 >= m * n) {
        auto alias = a;
        RuntimeCpuInt4::matmul(alias.data() + 1, alias.size() - 1, packed.data() + 3,
                               packed.size() - 3, scales.data() + 1, scales.size() - 1,
                               alias.data() + 1, alias.size() - 1, m, n, k, 3);
        for (std::size_t i = 0; i < result.size(); ++i)
            check(result[i] == alias[1 + i], "INT4 alias result differs");
    }
    // Legal same-type overlap: C and per-row scales are both live float objects.
    if (m == 1) {
        auto alias_scales = scales;
        RuntimeCpuInt4::matmul(a.data() + 1, a.size() - 1, packed.data() + 3, packed.size() - 3,
                               alias_scales.data() + 1, alias_scales.size() - 1,
                               alias_scales.data() + 1, alias_scales.size() - 1, m, n, k, 3);
        for (std::size_t i = 0; i < result.size(); ++i)
            check(result[i] == alias_scales[1 + i], "INT4 scale/output alias result differs");
    }
}
int main() {
    try {
        const char *prior = std::getenv("MIMIR_CPU_LOW_PRECISION");
        const bool had = prior;
        const std::string saved = prior ? prior : "";
        unsigned cases = 0;
        for (const char *backend : {"auto", "scalar", "avx2"}) {
            mode(backend);
            try {
                (void)RuntimeCpuInt4::selectedBackend();
            } catch (const std::invalid_argument &) {
                check(std::string(backend) == "avx2", "portable packed INT4 unavailable");
                continue;
            }
            for (auto k :
                 {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(8), std::size_t(9),
                  std::size_t(31), std::size_t(32), std::size_t(33), std::size_t(129)}) {
                parity(backend, 3, 5, k);
                parity(backend, 1, 5, k);
                cases += 2;
            }
        }
        parity("auto", 16, 193, 65);
        parity("auto", 7, 17, 129);
        mode("auto");
        float a[3] = {1, 2, 3}, scale = 1, c = 41;
        std::uint8_t packed[2] = {0x89, 0xf7};
        auto failed = [&]() {
            bool rejected = false;
            try {
                RuntimeCpuInt4::matmul(a, 3, packed, 2, &scale, 1, &c, 1, 1, 1, 3);
            } catch (const std::exception &) {
                rejected = true;
            }
            check(rejected && c == 41, "failed INT4 operation changed caller output");
        };
        scale = 0;
        failed();
        scale = -1;
        failed();
        scale = std::numeric_limits<float>::quiet_NaN();
        failed();
        scale = std::numeric_limits<float>::infinity();
        failed();
        scale = 1;
        a[0] = std::numeric_limits<float>::quiet_NaN();
        failed();
        a[0] = 1;
        a[0] = std::numeric_limits<float>::max();
        scale = std::numeric_limits<float>::max();
        failed();
        a[0] = 1;
        scale = 1;
        mode("vnni");
        failed();
        mode("auto");
        bool rejected = false;
        try {
            RuntimeCpuInt4::matmul(a, 3, packed, 1, &scale, 1, &c, 1, 1, 1, 3);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && c == 41, "INT4 short packed buffer accepted");
        rejected = false;
        try {
            RuntimeCpuInt4::matmul(a, 3, packed, 2, &scale, 1, &c, 1,
                                   std::numeric_limits<std::size_t>::max(), 2, 3);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && c == 41, "INT4 geometry overflow accepted");
        RuntimeSimd::requestIsa(RuntimeSimd::Isa::Scalar);
        check(std::string(RuntimeCpuInt4::selectedBackend()) == "scalar",
              "INT4 escaped explicit scalar ISA");
        mode("avx2");
        failed();
        RuntimeSimd::clearIsaRequest();
        mode("auto");
        float zeros[1] = {0}, s = 1;
        RuntimeCpuInt4::matmul(nullptr, 0, nullptr, 0, &s, 1, zeros, 1, 1, 1, 0);
        check(zeros[0] == 0, "INT4 zero K mismatch");
        mode(had ? saved.c_str() : nullptr);
        std::cout
            << "CPU_INT4_OK cases=" << cases
            << " packed nibbles, offset8, per-row scales, FP32 accumulation, tails/unaligned, aliasing and atomic failures\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
