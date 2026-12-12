#include "runtimes/cpu/HybridAttentionKernels.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using CpuHybridAttention::Vec;
static void check(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
static double objective(Layer &layer, const Vec &x, const Vec &dy) {
    Vec y;
    CpuHybridAttention::run(layer, x, nullptr, y, nullptr, nullptr);
    double loss = 0.;
    for (size_t i = 0; i < y.size(); ++i)
        loss += double(y[i]) * dy[i];
    return loss;
}
static void recurrenceOracle() {
    Layer layer("oracle", "GatedDeltaNet", 0);
    layer.embed_dim = 2;
    layer.num_heads = layer.num_kv_heads = 1;
    layer.head_dim = layer.out_features = layer.kernel_size = 1;
    layer.seq_len = 3;
    layer.causal = true;
    layer.use_bias = false;
    layer.eps = 1e-5f;
    const auto g = RuntimeHybridAttention::geometry(layer);
    layer.weights.assign(g.parameters, 0.f);
    auto &w = layer.weights;
    w[g.qkv] = 1.f;
    w[g.qkv + 3] = 1.f;
    w[g.qkv + 4] = .7f;
    w[g.qkv + 5] = -.4f;
    w[g.z + 1] = 1.f;
    std::fill_n(w.data() + g.conv, 3, 1.f);
    w[g.norm] = 1.f;
    w[g.out] = 1.f;
    w[g.out + 1] = -.5f;
    Vec x = {1.f, 1.f, .5f, 1.f, 1.5f, 1.f}, y;
    CpuHybridAttention::run(layer, x, nullptr, y, nullptr, nullptr);
    auto activation = [](double v) { return v / (1. + std::exp(-v)); };
    double state = 0.;
    for (size_t t = 0; t < 3; ++t) {
        double q = activation(x[2 * t]), k = activation(x[2 * t + 1]);
        q /= std::sqrt(q * q + 1e-6);
        k /= std::sqrt(k * k + 1e-6);
        const double value =
            activation(double(w[g.qkv + 4]) * x[2 * t] + double(w[g.qkv + 5]) * x[2 * t + 1]);
        state = .5 * state + .5 * k * (value - .5 * state * k);
        const double out = q * state,
                     expected = out / std::sqrt(out * out + layer.eps) * activation(x[2 * t + 1]);
        check(std::abs(y[2 * t] - expected) < 2e-6 && std::abs(y[2 * t + 1] + .5 * expected) < 2e-6,
              "scalar delta-rule oracle mismatch");
    }
}
static void attentionOracle() {
    Layer layer("oracle", "GatedQueryAttention", 0);
    layer.embed_dim = layer.head_dim = 2;
    layer.num_heads = layer.num_kv_heads = 1;
    layer.seq_len = 2;
    layer.causal = true;
    layer.use_bias = false;
    layer.rope_theta = 10000.f;
    layer.partial_rotary_factor = 1.f;
    layer.eps = 1e-5f;
    const auto g = RuntimeHybridAttention::geometry(layer);
    layer.weights.assign(g.parameters, 0.f);
    for (size_t offset : {g.qkv, g.beta, g.alpha, g.out}) {
        layer.weights[offset] = 1.f;
        layer.weights[offset + 3] = 1.f;
    }
    std::fill_n(layer.weights.data() + g.norm, 4, 1.f);
    Vec x = {.3f, .7f, -.2f, .8f}, y;
    CpuHybridAttention::run(layer, x, nullptr, y, nullptr, nullptr);
    double inv0 = 1. / std::sqrt((double(x[0]) * x[0] + double(x[1]) * x[1]) / 2. + layer.eps);
    double inv1 = 1. / std::sqrt((double(x[2]) * x[2] + double(x[3]) * x[3]) / 2. + layer.eps);
    double q0 = x[2] * inv1 * std::cos(1.) - x[3] * inv1 * std::sin(1.);
    double q1 = x[2] * inv1 * std::sin(1.) + x[3] * inv1 * std::cos(1.);
    double a = (q0 * x[0] * inv0 + q1 * x[1] * inv0) / std::sqrt(2.),
           b = (q0 * q0 + q1 * q1) / std::sqrt(2.);
    const double p = 1. / (1. + std::exp(b - a));
    for (size_t d = 0; d < 2; ++d) {
        check(std::abs(y[d] - .5 * x[d]) < 2e-6, "first causal attention token oracle mismatch");
        check(std::abs(y[2 + d] - .5 * (p * x[d] + (1. - p) * x[2 + d])) < 2e-6,
              "gated softmax attention oracle mismatch");
    }
}
int main() {
    Mimir::Planning::ExecutionPolicy::CpuScope serial(1);
    recurrenceOracle();
    attentionOracle();
    std::mt19937 rng(191);
    std::uniform_real_distribution<float> values(-.4f, .4f);
    for (const auto type : {LayerType::GatedDeltaNet, LayerType::GatedQueryAttention}) {
        Layer layer("hybrid", LayerRegistry::type_to_string(type), 0);
        layer.embed_dim = 4;
        layer.num_heads = 2;
        layer.num_kv_heads = 1;
        layer.head_dim = 4;
        layer.out_features = 3;
        layer.kernel_size = 3;
        layer.seq_len = 4;
        layer.causal = true;
        layer.use_bias = false;
        layer.rope_theta = 10000.f;
        layer.partial_rotary_factor = .5f;
        layer.eps = 1e-5f;
        const auto g = RuntimeHybridAttention::geometry(layer);
        layer.weights.resize(g.parameters);
        for (float &w : layer.weights)
            w = values(rng);
        if (type == LayerType::GatedDeltaNet) {
            std::fill_n(layer.weights.data() + g.norm, g.value_dim, 1.f);
            for (int h = 0; h < g.heads; ++h) {
                layer.weights[g.decay + h] = -.7f;
                layer.weights[g.dt + h] = -.3f;
            }
        } else
            std::fill_n(layer.weights.data() + g.norm, 2 * g.key_dim, 1.f);
        Vec x(size_t(layer.seq_len) * layer.embed_dim), dy(x.size());
        for (float &v : x)
            v = values(rng);
        for (float &v : dy)
            v = values(rng);
        Vec y, dx, dw;
        CpuHybridAttention::run(layer, x, &dy, y, &dx, &dw);
        check(y.size() == x.size() && dx.size() == x.size() && dw.size() == g.parameters,
              "native gradient shapes");
        double worst = 0.;
        for (size_t i = 0; i < layer.weights.size(); ++i) {
            const float old = layer.weights[i], eps = 2e-4f;
            layer.weights[i] = old + eps;
            const double plus = objective(layer, x, dy);
            layer.weights[i] = old - eps;
            const double minus = objective(layer, x, dy);
            layer.weights[i] = old;
            const double numerical = (plus - minus) / (2 * eps),
                         error = std::abs(numerical - dw[i]);
            worst = std::max(worst, error);
            if (error > 4e-3 * (1. + std::abs(numerical)))
                throw std::runtime_error(
                    "dW mismatch " + std::to_string(int(type)) + " index=" + std::to_string(i) +
                    " analytic=" + std::to_string(dw[i]) + " numeric=" + std::to_string(numerical));
        }
        for (size_t i = 0; i < x.size(); ++i) {
            const float old = x[i], eps = 2e-4f;
            x[i] = old + eps;
            const double plus = objective(layer, x, dy);
            x[i] = old - eps;
            const double minus = objective(layer, x, dy);
            x[i] = old;
            const double numerical = (plus - minus) / (2 * eps);
            check(std::abs(numerical - dx[i]) < 4e-3 * (1. + std::abs(numerical)),
                  "dX finite-difference mismatch");
        }
        Vec changed = x;
        for (size_t i = 2 * layer.embed_dim; i < x.size(); ++i)
            changed[i] += 3.f;
        Vec causal;
        CpuHybridAttention::run(layer, changed, nullptr, causal, nullptr, nullptr);
        for (size_t i = 0; i < 2 * size_t(layer.embed_dim); ++i)
            check(y[i] == causal[i], "future tokens must not influence prefix");
        // Full prefixes and shorter standalone sequences have identical states/positions.
        Layer short_layer = layer;
        short_layer.seq_len = 2;
        Vec prefix(x.begin(), x.begin() + 2 * layer.embed_dim), short_y;
        CpuHybridAttention::run(short_layer, prefix, nullptr, short_y, nullptr, nullptr);
        for (size_t i = 0; i < short_y.size(); ++i)
            check(std::abs(short_y[i] - y[i]) < 1e-6f, "sequence prefixes must agree");
        Vec preserved = {19.f};
        Vec invalid = x;
        invalid[0] = std::numeric_limits<float>::quiet_NaN();
        bool failed = false;
        try {
            CpuHybridAttention::run(layer, invalid, nullptr, preserved, nullptr, nullptr);
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        check(failed && preserved == Vec{19.f},
              "non-finite input must fail without replacing output");
        std::cout << layer.type << " gradients, GQA, causality, prefixes OK; max_error=" << worst
                  << '\n';
    }
}
