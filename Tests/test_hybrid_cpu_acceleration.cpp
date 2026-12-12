#include "runtimes/cpu/HybridAttentionKernels.hpp"
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
using CpuHybridAttention::Vec;
static void check(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
static void same(const Vec &a, const Vec &b, const char *name) {
    check(a.size() == b.size() &&
              (!a.size() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float))),
          name);
}
int main() {
    try {
        const auto native = RuntimeSimd::selectedIsa();
        std::mt19937 random(3123);
        std::uniform_real_distribution<float> sample(-.1f, .1f);
        struct Shape {
            int steps, model, heads, kv, key, value;
        };
        for (const auto type : {LayerType::GatedDeltaNet, LayerType::GatedQueryAttention})
            for (const auto shape : {Shape{1, 7, 2, 1, 4, 3}, Shape{5, 17, 4, 2, 8, 7},
                                     Shape{33, 64, 8, 2, 16, 17}, Shape{256, 256, 8, 2, 32, 32},
                                     Shape{513, 64, 2, 1, 16, 16}, Shape{513, 256, 2, 1, 16, 16}}) {
                Layer layer("hybrid", "GatedDeltaNet", 0);
                layer.type_enum = type;
                layer.type = LayerRegistry::type_to_string(type);
                layer.embed_dim = shape.model;
                layer.num_heads = shape.heads;
                layer.num_kv_heads = shape.kv;
                layer.head_dim = shape.key;
                layer.out_features = shape.value;
                layer.kernel_size = 4;
                layer.seq_len = shape.steps;
                layer.causal = true;
                layer.use_bias = false;
                layer.rope_theta = 10000.f;
                layer.partial_rotary_factor = .5f;
                layer.eps = 1e-5f;
                const auto g = RuntimeHybridAttention::geometry(layer);
                layer.weights.resize(g.parameters);
                for (auto &v : layer.weights)
                    v = sample(random);
                const int norms = type == LayerType::GatedDeltaNet ? shape.value : 2 * shape.key;
                std::fill_n(layer.weights.data() + g.norm, norms, 1.f);
                Vec x(size_t(shape.steps) * shape.model), dy(x.size());
                for (auto &v : x)
                    v = sample(random);
                for (auto &v : dy)
                    v = sample(random);
                if (x.size() >= 4) {
                    x[0] = -0.f;
                    x[1] = 0.f;
                    x[2] = std::numeric_limits<float>::denorm_min();
                    x[3] = -std::numeric_limits<float>::denorm_min();
                }
                Vec reference, reference_dx, reference_dw;
                check(RuntimeSimd::requestIsa(RuntimeSimd::Isa::Scalar), "scalar ISA request");
                {
                    Mimir::Planning::ExecutionPolicy::CpuScope serial(1);
                    CpuHybridAttention::run(layer, x, &dy, reference, &reference_dx, &reference_dw);
                }
                check(RuntimeSimd::requestIsa(native), "native ISA request");
                for (int workers : {1, 2, 6}) {
                    Mimir::Planning::ExecutionPolicy::CpuScope scope(workers);
                    Vec y, dx, dw;
                    CpuHybridAttention::run(layer, x, &dy, y, &dx, &dw);
                    same(y, reference, "accelerated output changed strict arithmetic");
                    same(dx, reference_dx, "accelerated input gradient changed strict arithmetic");
                    same(dw, reference_dw,
                         "accelerated parameter gradient changed strict arithmetic");
                    Vec forward;
                    CpuHybridAttention::run(layer, x, nullptr, forward, nullptr, nullptr);
                    same(forward, reference, "inference/training forward mismatch");
                }
                {
                    Mimir::Planning::ExecutionPolicy::CpuScope serial(1);
                    Mimir::Planning::ExecutionPolicy::VaeCpuMatmulScope bounded(true);
                    Vec y, dx, dw;
                    CpuHybridAttention::run(layer, x, &dy, y, &dx, &dw);
                    same(y, reference, "bounded fallback changed output");
                    same(dx, reference_dx, "bounded fallback changed input gradient");
                    same(dw, reference_dw, "bounded fallback changed parameter gradient");
                }
                std::cout << layer.type << " steps=" << shape.steps << " model=" << shape.model
                          << " bitwise scalar/native/parallel OK\n";
            }
        RuntimeSimd::clearIsaRequest();
        std::cout << "HYBRID_CPU_ACCELERATION_OK isa=" << RuntimeSimd::isaName(native) << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
