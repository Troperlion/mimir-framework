#pragma once
#include "../Layers.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace RuntimeHybridAttention {
inline bool supported(LayerType type) {
    return type == LayerType::GatedDeltaNet || type == LayerType::GatedQueryAttention;
}
inline size_t multiply(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a)
        throw std::invalid_argument("Hybrid attention geometry overflow");
    return a * b;
}
struct Geometry {
    int model = 0, heads = 0, kv_heads = 0, key_dim = 0, value_dim = 0, kernel = 0, rotary = 0;
    size_t q_width = 0, kv_width = 0, value_width = 0, mix_width = 0;
    size_t qkv = 0, z = 0, beta = 0, alpha = 0, conv = 0, decay = 0, dt = 0, norm = 0, out = 0,
           parameters = 0;
};
inline Geometry geometry(const Layer &layer) {
    if (!supported(layer.type_enum) || layer.embed_dim <= 0 || layer.num_heads <= 0 ||
        layer.num_kv_heads <= 0 || layer.num_heads % layer.num_kv_heads || layer.head_dim <= 0 ||
        !layer.causal || !std::isfinite(layer.eps) || layer.eps <= 0.f || layer.use_bias)
        throw std::invalid_argument("Invalid native hybrid attention geometry");
    Geometry g;
    g.model = layer.embed_dim;
    g.heads = layer.num_heads;
    g.kv_heads = layer.num_kv_heads;
    g.key_dim = layer.head_dim;
    g.value_dim = layer.type_enum == LayerType::GatedDeltaNet ? layer.out_features : layer.head_dim;
    if (g.value_dim <= 0)
        throw std::invalid_argument("Invalid hybrid value head dimension");
    g.q_width = multiply(size_t(g.heads), size_t(g.key_dim));
    g.kv_width = multiply(size_t(g.kv_heads), size_t(g.key_dim));
    g.value_width = multiply(size_t(g.heads), size_t(g.value_dim));
    if (g.q_width > size_t(std::numeric_limits<int>::max()) ||
        g.kv_width > size_t(std::numeric_limits<int>::max()) ||
        g.value_width > size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Hybrid head widths exceed CPU indexing range");
    size_t count = 0;
    auto reserve = [&](size_t n) {
        if (n > std::numeric_limits<size_t>::max() - count)
            throw std::invalid_argument("Hybrid parameter overflow");
        size_t at = count;
        count += n;
        return at;
    };
    if (layer.type_enum == LayerType::GatedDeltaNet) {
        g.kernel = layer.kernel_size;
        if (g.kernel < 1)
            throw std::invalid_argument("GatedDeltaNet needs a causal convolution kernel");
        g.mix_width = 2 * g.kv_width + g.value_width;
        if (g.mix_width > size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Hybrid QKV width exceeds CPU indexing range");
        g.qkv = reserve(multiply(g.mix_width, g.model));
        g.z = reserve(multiply(g.value_width, g.model));
        g.beta = reserve(multiply(g.heads, g.model));
        g.alpha = reserve(multiply(g.heads, g.model));
        g.conv = reserve(multiply(g.mix_width, g.kernel));
        g.decay = reserve(g.heads);
        g.dt = reserve(g.heads);
        g.norm = reserve(g.value_dim);
        g.out = reserve(multiply(g.model, g.value_width));
    } else {
        if (!std::isfinite(layer.partial_rotary_factor) || layer.partial_rotary_factor <= 0.f ||
            layer.partial_rotary_factor > 1.f || !std::isfinite(layer.rope_theta) ||
            layer.rope_theta <= 0.f)
            throw std::invalid_argument("Invalid gated attention RoPE geometry");
        g.rotary = int(double(g.key_dim) * double(layer.partial_rotary_factor));
        if (g.rotary < 2 || g.rotary % 2)
            throw std::invalid_argument("Partial RoPE dimension must be positive and even");
        g.qkv = reserve(multiply(g.q_width, g.model));
        g.z = reserve(multiply(g.q_width, g.model));
        g.beta = reserve(multiply(g.kv_width, g.model));
        g.alpha = reserve(multiply(g.kv_width, g.model));
        g.norm = reserve(2 * size_t(g.key_dim));
        g.out = reserve(multiply(g.model, g.q_width));
    }
    if (count > std::numeric_limits<size_t>::max() / sizeof(float))
        throw std::invalid_argument("Hybrid parameter byte count overflow");
    g.parameters = count;
    return g;
}
}
