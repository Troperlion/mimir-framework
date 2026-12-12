#include "runtimes/cpu/CpuRuntime.hpp"
#include "runtimes/cpu/CpuLowPrecision.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include "Layers.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>
static void check(bool b, const char *message) {
    if (!b)
        throw std::runtime_error(message);
}
int main() {
    try {
        CpuRuntime cpu;
        RuntimeConfig cfg;
        check(cpu.initialize(cfg), "CPU initialize");
        for (int k : {1, 17, 65, 129}) {
            Mimir::TypedTensor a({3, k}, Mimir::DType::I8), b({5, k}, Mimir::DType::I8),
                bias({5}, Mimir::DType::I8), out({3, 5}, Mimir::DType::I8);
            for (size_t i = 0; i < a.numel(); ++i)
                a.set(i, int(i % 256) - 128);
            for (size_t i = 0; i < b.numel(); ++i)
                b.set(i, int((i * 39) % 256) - 128);
            for (int i = 0; i < 5; ++i)
                bias.set(i, i - 3);
            check(cpu.linearForwardTyped(a, b, &bias, out), "typed I8 route");
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 5; ++c) {
                    long long sum = c - 3;
                    for (int d = 0; d < k; ++d)
                        sum += static_cast<long long>(a.get(r * k + d)) *
                               static_cast<long long>(b.get(c * k + d));
                    const double ref = std::max(-128LL, std::min(127LL, sum));
                    check(out.get(r * 5 + c) == ref, "typed integer contract changed");
                }
        }
        for (auto dtype : {Mimir::DType::BF16, Mimir::DType::F16})
            for (int rows : {1, 3}) {
                constexpr int k = 65, n = 1025;
                Layer l("amp", "Linear", 0);
                l.in_features = k;
                l.out_features = n;
                l.seq_len = rows;
                l.use_bias = true;
                l.weights.resize(size_t(n) * k + n);
                for (size_t i = 0; i < l.weights.size(); ++i)
                    l.weights[i] = float(int(i % 23) - 11) * .001f;
                std::vector<float> x(size_t(rows) * k);
                for (size_t i = 0; i < x.size(); ++i)
                    x[i] = float(int(i % 17) - 8) * .01f;
                RuntimeForwardContext context;
                context.autocast_dtype = dtype;
                std::vector<std::vector<float>> output;
                check(cpu.forwardLayerWithContext({&x}, output, l, false, context),
                      "AMP native route");
                const auto rx = Mimir::TypedTensor::fromFloat32(x, {rows, k}, dtype).toFloat32();
                const auto rw =
                    Mimir::TypedTensor::fromFloat32(l.weights, {int(l.weights.size())}, dtype)
                        .toFloat32();
                std::vector<float> expected(size_t(rows) * n);
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < n; ++c) {
                        float sum = 0;
                        for (int d = 0; d < k; ++d)
                            sum = std::fma(rx[r * k + d], rw[c * k + d], sum);
                        expected[r * n + c] = sum + rw[size_t(n) * k + c];
                    }
                expected = Mimir::TypedTensor::fromFloat32(expected, {rows, n}, dtype).toFloat32();
                check(output.size() == 1 && output[0].size() == expected.size(),
                      "AMP output shape");
                for (size_t i = 0; i < expected.size(); ++i)
                    check(std::isfinite(output[0][i]) && std::abs(output[0][i] - expected[i]) <=
                                                             1e-5f + .01f * std::abs(expected[i]),
                          "AMP lowprecision contract");
            }
        std::cout << "CPU_LOW_PRECISION_RUNTIME_OK typedI8 exact and BF16/F16 AMP\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
