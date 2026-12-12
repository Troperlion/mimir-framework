#pragma once
#include "Layers.hpp"
#include "runtimes/cpu/FiniteCheckDispatch.hpp"
#include <cmath>
#include <limits>
#include <vector>

namespace RuntimeGradientCommit {
inline bool finite(const std::vector<float> &values) {
    return Mimir::RuntimeChecks::allFiniteDispatched(values.data(), values.size());
}
inline bool finite(const std::vector<std::vector<float>> &gradients) {
    for (const auto &gradient : gradients)
        if (!finite(gradient))
            return false;
    return true;
}
// Check every FP32 addition before touching authoritative gradients. Device
// results are deltas; a failed route must be safe to retry on another backend.
inline bool parameters(Layer &layer, const std::vector<float> &weights,
                       const std::vector<float> &bias, bool bias_already_packed = false,
                       size_t bias_offset = std::numeric_limits<size_t>::max()) {
    const size_t count = layer.getWeightsSize();
    if (weights.size() > count || bias.size() > count || !finite(weights) || !finite(bias) ||
        !finite(layer.grad_weights) || !finite(layer.grad_bias))
        return false;
    // Keep the historical tail layout for callers that do not specify an
    // offset. Device wrappers with split matrix/gamma and beta deltas pass the
    // actual forward offset, even when unused parameters follow the beta block.
    const size_t offset =
        bias_offset == std::numeric_limits<size_t>::max() ? count - bias.size() : bias_offset;
    if (offset > count || bias.size() > count - offset)
        return false;
    const bool have_weights = layer.grad_weights.size() == count;
    const bool have_bias = layer.grad_bias.size() == bias.size();
    if (have_weights && !Mimir::RuntimeChecks::allFiniteSumDispatched(
                            layer.grad_weights.data(), weights.data(), weights.size()))
        return false;
    // Preserve the two successive additions when a separate bias overlaps the
    // packed weight delta, including rejection of an overflowing intermediate.
    if (!bias_already_packed)
        for (size_t i = 0; i < bias.size(); ++i) {
            const size_t index = offset + i;
            float result = have_weights ? layer.grad_weights[index] : 0.f;
            if (index < weights.size())
                result += weights[index];
            result += bias[i];
            if (!std::isfinite(result))
                return false;
        }
    if (have_bias && !Mimir::RuntimeChecks::allFiniteSumDispatched(layer.grad_bias.data(),
                                                                   bias.data(), bias.size()))
        return false;
    if (!have_weights)
        layer.grad_weights.assign(count, 0.f);
    for (size_t i = 0; i < weights.size(); ++i)
        layer.grad_weights[i] += weights[i];
    if (!bias.empty()) {
        if (!have_bias)
            layer.grad_bias.assign(bias.size(), 0.f);
        for (size_t i = 0; i < bias.size(); ++i) {
            layer.grad_bias[i] += bias[i];
            if (!bias_already_packed)
                layer.grad_weights[offset + i] += bias[i];
        }
    }
    return true;
}
}
