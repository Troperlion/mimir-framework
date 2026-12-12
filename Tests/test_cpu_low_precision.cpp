#include "runtimes/cpu/CpuLowPrecision.hpp"
#include "runtimes/cpu/CpuHardware.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
namespace LP = RuntimeCpuLowPrecision;
static void check(bool yes, const char *message) {
    if (!yes)
        throw std::runtime_error(message);
}
static void mode(const char *x) {
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_LOW_PRECISION", x ? x : "");
#else
    if (x)
        setenv("MIMIR_CPU_LOW_PRECISION", x, 1);
    else
        unsetenv("MIMIR_CPU_LOW_PRECISION");
#endif
}
static float bf16(std::uint16_t x) {
    std::uint32_t bits = std::uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static float half(std::uint16_t x) {
    unsigned exp = (x >> 10) & 31, m = x & 1023;
    float f = exp ? std::ldexp(1.f + float(m) / 1024.f, int(exp) - 15) : std::ldexp(float(m), -24);
    return x & 0x8000 ? -f : f;
}
static unsigned cases = 0;
static void ints(const char *backend, std::size_t m, std::size_t n, std::size_t k,
                 bool worst = false) {
    mode(backend);
    std::vector<std::int8_t> a(m * k + 3), b(n * k + 5);
    std::mt19937 rng(167);
    for (auto &x : a)
        x = worst ? -128 : static_cast<std::int8_t>(rng() % 256 - 128);
    for (auto &x : b)
        x = worst ? -128 : static_cast<std::int8_t>(rng() % 256 - 128);
    std::vector<std::int64_t> result(m * n, 37), expected(m * n, 0);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t d = 0; d < k; ++d)
                expected[i * n + j] += std::int64_t(a[1 + i * k + d]) * b[3 + j * k + d];
    const auto actual = LP::matmulInt8(a.data() + 1, a.size() - 1, b.data() + 3, b.size() - 3,
                                       result.data(), result.size(), m, n, k, 3);
    check(std::strcmp(actual, backend) == 0 || std::strcmp(backend, "auto") == 0,
          "wrong reported int8 backend");
    check(result == expected, "INT8 exact int64 mismatch");
    ++cases;
}
static void floats(const char *backend, LP::Kind kind, std::size_t m, std::size_t n,
                   std::size_t k) {
    mode(backend);
    std::vector<std::uint16_t> a(m * k + 1), b(n * k + 3);
    const std::uint16_t bf[] = {0,      0x8000, 0x3f80, 0xbf80, 0x3f00, 0xbf00,
                                0x3fc0, 0xbfc0, 0x3eab, 0xbeab, 0x0080};
    const std::uint16_t hf[] = {0,      0x8000, 0x3c00, 0xbc00, 0x3800, 0xb800,
                                0x3e00, 0xbe00, 0x3555, 0xb555, 0x0400, 0x0001};
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = kind == LP::Kind::BF16 ? bf[(i * 3 + 7) % 11] : hf[(i * 3 + 7) % 12];
    for (std::size_t i = 0; i < b.size(); ++i)
        b[i] = kind == LP::Kind::BF16 ? bf[(i * 7 + 3) % 11] : hf[(i * 7 + 3) % 12];
    std::vector<float> result(m * n, 37.f);
    auto decode = kind == LP::Kind::BF16 ? bf16 : half;
    const auto actual = kind == LP::Kind::BF16
                            ? LP::matmulBf16(a.data() + 1, a.size() - 1, b.data() + 3, b.size() - 3,
                                             result.data(), result.size(), m, n, k, 3)
                            : LP::matmulF16(a.data() + 1, a.size() - 1, b.data() + 3, b.size() - 3,
                                            result.data(), result.size(), m, n, k, 3);
    check(std::strcmp(actual, backend) == 0 || std::strcmp(backend, "auto") == 0,
          "wrong reported float backend");
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            double exact = 0, magnitude = 0;
            for (std::size_t d = 0; d < k; ++d) {
                double product = double(decode(a[1 + i * k + d])) * decode(b[3 + j * k + d]);
                exact += product;
                magnitude += std::abs(product);
            }
            check(std::isfinite(result[i * n + j]) &&
                      std::abs(result[i * n + j] - exact) <= 4e-6 * (1 + magnitude),
                  "low precision FP32 accumulation mismatch");
        }
    ++cases;
}
int main() {
    try {
        const char *inherited = std::getenv("MIMIR_CPU_LOW_PRECISION");
        const std::string saved = inherited ? inherited : "";
        const bool had = inherited;
        for (const char *backend : {"scalar", "auto", "avx2", "vnni", "avx512bf16", "amx"})
            for (const auto kind : {LP::Kind::Int8, LP::Kind::BF16, LP::Kind::F16}) {
                mode(backend);
                bool available = true;
                try {
                    (void)LP::selectedBackend(kind);
                } catch (const std::invalid_argument &) {
                    available = false;
                }
                if (!available) {
                    check(std::strcmp(backend, "auto") && std::strcmp(backend, "scalar"),
                          "portable backend must be available");
                    continue;
                }
                for (const std::size_t k :
                     {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(16),
                      std::size_t(31), std::size_t(32), std::size_t(33), std::size_t(63),
                      std::size_t(64), std::size_t(65), std::size_t(513)}) {
                    if (kind == LP::Kind::Int8)
                        ints(backend, 3, 5, k);
                    else
                        floats(backend, kind, 3, 5, k);
                }
                if (kind == LP::Kind::Int8) {
                    ints(backend, 17, 19, 137);
                    ints(backend, 1, 1, 262145, true);
                } else
                    floats(backend, kind, 17, 19, 137);
            }
        floats("auto", LP::Kind::BF16, 1, 1025, 65);
        floats("auto", LP::Kind::F16, 1, 1025, 65);
        // Small GEMV must not silently choose the slow scalar expansion. Batched
        // shapes use the packed FP32 fallback when no native matrix ISA is present.
        mode("auto");
        if (LP::compiledBackend("avx2") && RuntimeSimd::supported(RuntimeSimd::Isa::AVX2) &&
            RuntimeSimd::features().fma && RuntimeSimd::features().f16c) {
            RuntimeSimd::requestIsa(RuntimeSimd::Isa::AVX2);
            for (auto kind : {LP::Kind::BF16, LP::Kind::F16}) {
                check(std::strcmp(LP::selectedBackend(kind, 1, 256, 256), "avx2") == 0,
                      "small GEMV selected scalar expansion");
                check(std::strcmp(LP::selectedBackend(kind, 16, 256, 256), "fp32") == 0,
                      "batched GEMM lost packed FP32 fallback");
                floats("auto", kind, 1, 256, 256);
                floats("auto", kind, 16, 256, 65);
            }
            RuntimeSimd::clearIsaRequest();
        }
        mode("auto");
        std::int8_t a[3] = {1, -128, 127}, b[3] = {1, -128, 127};
        std::int64_t output = 99;
        bool rejected = false;
        try {
            LP::matmulInt8(a, 2, b, 3, &output, 1, 1, 1, 3);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && output == 99, "bad geometry modified caller output");
        rejected = false;
        try {
            LP::matmulInt8(a, 3, b, 3, &output, 1, std::numeric_limits<std::size_t>::max(), 2, 2);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && output == 99, "overflow geometry modified caller output");
        mode("invalid");
        rejected = false;
        try {
            LP::matmulInt8(a, 3, b, 3, &output, 1, 1, 1, 3);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected && output == 99, "invalid forced backend accepted");
        mode("auto");
        LP::matmulInt8(nullptr, 0, nullptr, 0, nullptr, 0, 0, 0, 0);
        mode("auto");
        check(RuntimeSimd::requestIsa(RuntimeSimd::Isa::Scalar), "scalar ISA request");
        for (auto kind : {LP::Kind::Int8, LP::Kind::BF16, LP::Kind::F16})
            check(std::strcmp(LP::selectedBackend(kind), "scalar") == 0,
                  "LP escaped explicit scalar ISA");
        for (const char *forced : {"avx2", "vnni", "avx512bf16", "amx"}) {
            mode(forced);
            rejected = false;
            try {
                (void)LP::selectedBackend(LP::Kind::Int8);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "forced LP escaped explicit scalar ISA");
        }
        RuntimeSimd::clearIsaRequest();
        mode(had ? saved.c_str() : nullptr);
        std::cout
            << "CPU_LOW_PRECISION_OK cases=" << cases
            << " INT8 all signed values/exact int64, packed BF16/F16 FP32 accumulation, tails, padding, threading and backend rejection\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
