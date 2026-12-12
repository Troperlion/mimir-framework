#pragma once
#include "Layers.hpp"
#include "runtimes/FusionOperations.hpp"
#include "Parallel.hpp"
#include "HardwareOpt.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <atomic>
#include <type_traits>

namespace Mimir::CpuFusion {
inline bool supports(LayerType t) { return Mimir::FusionOperations::supports(t); }
template <LayerType Type> inline float forward(float x, const Layer &l) {
    switch (Type) {
    case LayerType::SquaredReLU:
        return x > 0.f ? x * x : 0.f;
    case LayerType::Square:
        return x * x;
    case LayerType::SqrtAbs:
        return std::sqrt(std::abs(x));
    case LayerType::Exp:
        return std::exp(x);
    case LayerType::LogAbs:
        return std::log(std::abs(x));
    case LayerType::Abs:
        return std::abs(x);
    case LayerType::ReciprocalNoNan:
        return x == 0.f ? 0.f : 1.f / x;
    case LayerType::Sign:
        return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f);
    case LayerType::Sin:
        return std::sin(x);
    case LayerType::Cos:
        return std::cos(x);
    case LayerType::Identity:
        return x;
    case LayerType::ReLU:
        return std::max(0.f, x);
    case LayerType::LeakyReLU:
        return x > 0.f ? x : (l.leaky_relu_alpha > 0 ? l.leaky_relu_alpha : .01f) * x;
    case LayerType::GELU: {
        const float c = std::sqrt(2.f / 3.14159265359f);
        const float cdf = .5f * (1.f + std::tanh(c * (x + .044715f * x * x * x)));
        return x * cdf;
    }
    case LayerType::SiLU: {
        const float s = 1.f / (1.f + std::exp(-x));
        return x * s;
    }
    case LayerType::Tanh:
        return std::tanh(x);
    case LayerType::Sigmoid:
        return 1.f / (1.f + std::exp(-x));
    case LayerType::Softplus:
        return x > 20.f ? x : std::log1p(std::exp(x));
    case LayerType::Mish: {
        const float sp = x > 20.f ? x : std::log1p(std::exp(x));
        return x * std::tanh(sp);
    }
    case LayerType::HardSigmoid:
        return std::max(0.f, std::min(1.f, (x + 3.f) / 6.f));
    case LayerType::HardSwish: {
        const float s = std::max(0.f, std::min(1.f, (x + 3.f) / 6.f));
        return x * s;
    }
    default:
        return x;
    }
}
// Keep the original derivative expressions and multiplication order, including
// multiplication by dy at each logical edge (never multiply derivatives first).
template <LayerType Type> inline float backward(float x, float g, const Layer &l) {
    switch (Type) {
    case LayerType::SquaredReLU:
        return x > 0.f ? g * (2.f * x) : 0.f;
    case LayerType::Square:
        return g * (2.f * x);
    case LayerType::SqrtAbs:
        return ((.5f * g) * (x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f))) / std::sqrt(std::abs(x));
    case LayerType::Exp:
        return g * std::exp(x);
    case LayerType::LogAbs:
        return g / x;
    case LayerType::Abs:
        return g * (x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f));
    case LayerType::ReciprocalNoNan:
        return x == 0.f ? 0.f : -(g / x) / x;
    case LayerType::Sign:
        return 0.f;
    case LayerType::Sin:
        return g * std::cos(x);
    case LayerType::Cos:
        return (-g) * std::sin(x);
    case LayerType::Identity:
        return g;
    case LayerType::ReLU:
        return g * (x > 0.f ? 1.f : 0.f);
    case LayerType::LeakyReLU:
        return g * (x > 0.f ? 1.f : (l.leaky_relu_alpha > 0 ? l.leaky_relu_alpha : .01f));
    case LayerType::Sigmoid: {
        const float s = 1.f / (1.f + std::exp(-x));
        return g * s * (1.f - s);
    }
    case LayerType::Tanh: {
        const float t = std::tanh(x);
        return g * (1.f - t * t);
    }
    case LayerType::SiLU: {
        const float s = 1.f / (1.f + std::exp(-x));
        return g * (s + x * s * (1.f - s));
    }
    case LayerType::GELU: {
        const float c = std::sqrt(2.f / 3.14159265358979323846f), x2 = x * x, x3 = x2 * x;
        const float u = c * (x + .044715f * x3), t = std::tanh(u), sech2 = 1.f - t * t;
        if (t == 1.f)
            return g;
        // Keep the sign of a zero upstream gradient, as the unfused g*d does.
        if (t == -1.f)
            return g * 0.f;
        const float du = c * (1.f + 3.f * .044715f * x2);
        const float d = .5f * (1.f + t) + .5f * x * sech2 * du;
        return g * d;
    }
    case LayerType::Softplus:
        return g * (1.f / (1.f + std::exp(-x)));
    case LayerType::Mish: {
        const float sp = x > 20.f ? x : std::log1p(std::exp(x)), t = std::tanh(sp),
                    s = 1.f / (1.f + std::exp(-x));
        const float d = t + x * (1.f - t * t) * s;
        return g * d;
    }
    case LayerType::HardSigmoid:
        return g * ((x > -3.f && x < 3.f) ? 1.f / 6.f : 0.f);
    case LayerType::HardSwish: {
        float d;
        if (x <= -3.f)
            d = 0;
        else if (x >= 3.f)
            d = 1;
        else
            d = x / 3.f + .5f;
        return g * d;
    }
    default:
        return g;
    }
}

// Resolve the operation once per cache tile, outside the SIMD element loop.
template <class F> inline void visit(LayerType type, const F &f) {
#define MIMIR_POINTWISE_CASE(T)                                                                    \
    case LayerType::T:                                                                             \
        f(std::integral_constant<LayerType, LayerType::T>{});                                      \
        break
    switch (type) {
        MIMIR_POINTWISE_CASE(SquaredReLU);
        MIMIR_POINTWISE_CASE(Square);
        MIMIR_POINTWISE_CASE(SqrtAbs);
        MIMIR_POINTWISE_CASE(Exp);
        MIMIR_POINTWISE_CASE(LogAbs);
        MIMIR_POINTWISE_CASE(Abs);
        MIMIR_POINTWISE_CASE(ReciprocalNoNan);
        MIMIR_POINTWISE_CASE(Sign);
        MIMIR_POINTWISE_CASE(Sin);
        MIMIR_POINTWISE_CASE(Cos);
        MIMIR_POINTWISE_CASE(Flatten);
        MIMIR_POINTWISE_CASE(Reshape);
        MIMIR_POINTWISE_CASE(View);
        MIMIR_POINTWISE_CASE(Identity);
        MIMIR_POINTWISE_CASE(ReLU);
        MIMIR_POINTWISE_CASE(LeakyReLU);
        MIMIR_POINTWISE_CASE(GELU);
        MIMIR_POINTWISE_CASE(SiLU);
        MIMIR_POINTWISE_CASE(Tanh);
        MIMIR_POINTWISE_CASE(Sigmoid);
        MIMIR_POINTWISE_CASE(Softplus);
        MIMIR_POINTWISE_CASE(Mish);
        MIMIR_POINTWISE_CASE(HardSigmoid);
        MIMIR_POINTWISE_CASE(HardSwish);
    default:
        break;
    }
#undef MIMIR_POINTWISE_CASE
}
inline constexpr size_t tile_size =
    Mimir::Planning::ExecutionPolicy::Limits::pointwise_tile_elements;
inline void forwardChain(const std::vector<const Layer *> &chain, const std::vector<float> &input,
                         std::vector<std::vector<float>> &outputs, bool retain) {
    outputs.resize(retain ? chain.size() : 1);
    for (auto &output : outputs)
        output.resize(input.size());
    const size_t tiles = (input.size() + tile_size - 1) / tile_size;
    RuntimeParallel::forEach(tiles, RuntimeParallel::workers(input.size()), [&](size_t tile) {
        const size_t begin = tile * tile_size, count = std::min(tile_size, input.size() - begin);
        std::array<float, tile_size> scratch;
        const float *source = input.data() + begin;
        for (size_t j = 0; j < chain.size();) {
            // Lower adjacent operations into one element loop. Keep the
            // intermediate in F32, and expose it when backward needs it.
            if (j + 1 < chain.size()) {
                const Layer &first = *chain[j];
                const Layer &second = *chain[j + 1];
                float *intermediate = retain ? outputs[j].data() + begin : nullptr;
                float *target =
                    retain ? outputs[j + 1].data() + begin
                           : (j + 2 == chain.size() ? outputs[0].data() + begin : scratch.data());
                visit(first.type_enum, [&](auto first_tag) {
                    visit(second.type_enum, [&](auto second_tag) {
                        constexpr auto a = decltype(first_tag)::value;
                        constexpr auto b = decltype(second_tag)::value;
#pragma omp simd
                        for (size_t i = 0; i < count; ++i) {
                            const float value = forward<a>(source[i], first);
                            if (intermediate)
                                intermediate[i] = value;
                            target[i] = forward<b>(value, second);
                        }
                    });
                });
                source = target;
                j += 2;
                continue;
            }
            float *target =
                retain ? outputs[j].data() + begin
                       : (j + 1 == chain.size() ? outputs[0].data() + begin : scratch.data());
            const Layer &layer = *chain[j];
            visit(layer.type_enum, [&](auto tag) {
                constexpr auto type = decltype(tag)::value;
#pragma omp simd
                for (size_t i = 0; i < count; ++i)
                    target[i] = forward<type>(source[i], layer);
            });
            // A materialized tile retains the reference F32 rounding boundary.
            source = target;
            ++j;
        }
    });
}
inline bool linearForwardChain(const std::vector<const Layer *> &chain,
                               const std::vector<float> &input,
                               std::vector<std::vector<float>> &outputs, bool retain) {
    if (chain.size() < 2)
        return false;
    const Layer &linear = *chain.front();
    if (linear.in_features <= 0 || linear.out_features <= 0)
        return false;
    const size_t in = linear.in_features, out = linear.out_features;
    if (!in || !out || input.empty() || input.size() % in || !linear.getWeights() ||
        linear.getWeightsSize() / in < out ||
        (linear.use_bias && linear.getWeightsSize() - in * out < out))
        return false;
    const size_t rows = input.size() / in;
    if (linear.seq_len > 0 && rows != size_t(linear.seq_len))
        return false;
    const float *weights = linear.getWeights();
    const float *bias = linear.use_bias ? weights + in * out : nullptr;
    outputs.resize(retain ? chain.size() : 1);
    for (auto &output : outputs)
        output.resize(rows * out);
    constexpr size_t mr = 8, nr = 24;
    const size_t column_tiles = (out + nr - 1) / nr, row_tiles = (rows + mr - 1) / mr;
    const int workers = HardwareOpt::matmul_workers(rows * column_tiles, nr, in);
    std::atomic<bool> valid{true};
    RuntimeParallel::forEach(row_tiles * column_tiles, workers, [&](size_t tile) {
        const size_t first_row = (tile / column_tiles) * mr, first_col = (tile % column_tiles) * nr;
        const size_t m = std::min(mr, rows - first_row), n = std::min(nr, out - first_col);
        // The FMA k-order and the separate bias addition match Linear exactly.
        float *projected = outputs[0].data() + first_row * out + first_col;
        RuntimeSimd::matmulStrided(projected, input.data() + first_row * in,
                                   weights + first_col * in, m, n, in, in, 1, 1, in, out, false,
                                   true, 1);
        for (size_t row = 0; row < m; ++row)
            for (size_t col = 0; col < n; ++col) {
                if (bias)
                    projected[row * out + col] += bias[first_col + col];
                // Preserve the router's finite check on the logical Linear edge,
                // even when an aliased inference program only retains its final value.
                if (!std::isfinite(projected[row * out + col]))
                    valid.store(false, std::memory_order_relaxed);
            }
        const float *source = projected;
        for (size_t stage = 1; stage < chain.size(); ++stage) {
            const Layer &operation = *chain[stage];
            float *target = outputs[retain ? stage : 0].data() + first_row * out + first_col;
            visit(operation.type_enum, [&](auto tag) {
                constexpr auto type = decltype(tag)::value;
                for (size_t row = 0; row < m; ++row) {
#pragma omp simd
                    for (size_t col = 0; col < n; ++col) {
                        target[row * out + col] = forward<type>(source[row * out + col], operation);
                        if (!std::isfinite(target[row * out + col]))
                            valid.store(false, std::memory_order_relaxed);
                    }
                }
            });
            source = target;
        }
    });
    return valid.load(std::memory_order_relaxed);
}
inline void backwardChain(const std::vector<const Layer *> &chain,
                          const std::vector<const std::vector<float> *> &inputs,
                          const std::vector<float> &grad, std::vector<float> &result) {
    std::atomic<bool> valid{true};
    result.resize(grad.size());
    const size_t tiles = (grad.size() + tile_size - 1) / tile_size;
    RuntimeParallel::forEach(tiles, RuntimeParallel::workers(grad.size()), [&](size_t tile) {
        const size_t begin = tile * tile_size, count = std::min(tile_size, grad.size() - begin);
        int nonfinite = 0;
        const float *source = grad.data() + begin;
        float *target = result.data() + begin;
        for (size_t j = chain.size(); j > 0;) {
            if (j >= 2) {
                const Layer &last = *chain[j - 1];
                const Layer &previous = *chain[j - 2];
                const float *last_x = inputs[j - 1] ? inputs[j - 1]->data() + begin : nullptr;
                const float *previous_x = inputs[j - 2] ? inputs[j - 2]->data() + begin : nullptr;
                visit(last.type_enum, [&](auto last_tag) {
                    visit(previous.type_enum, [&](auto previous_tag) {
                        constexpr auto a = decltype(last_tag)::value;
                        constexpr auto b = decltype(previous_tag)::value;
#pragma omp simd reduction(| : nonfinite)
                        for (size_t i = 0; i < count; ++i) {
                            const float value =
                                backward<a>(last_x ? last_x[i] : 0.f, source[i], last);
                            target[i] =
                                backward<b>(previous_x ? previous_x[i] : 0.f, value, previous);
                            nonfinite |= !std::isfinite(value) || !std::isfinite(target[i]);
                        }
                    });
                });
                source = target;
                j -= 2;
                continue;
            }
            --j;
            const float *x = inputs[j] ? inputs[j]->data() + begin : nullptr;
            const Layer &layer = *chain[j];
            visit(layer.type_enum, [&](auto tag) {
                constexpr auto type = decltype(tag)::value;
#pragma omp simd reduction(| : nonfinite)
                for (size_t i = 0; i < count; ++i) {
                    target[i] = backward<type>(x ? x[i] : 0.f, source[i], layer);
                    nonfinite |= !std::isfinite(target[i]);
                }
            });
            source = target;
        }
        if (nonfinite)
            valid.store(false, std::memory_order_relaxed);
    });
    if (!valid.load(std::memory_order_relaxed))
        throw std::invalid_argument("Fusion: non-finite intermediate gradient");
}
}
