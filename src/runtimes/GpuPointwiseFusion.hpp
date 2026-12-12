#pragma once
#include "Layers.hpp"
#include "runtimes/FusionOperations.hpp"
#include "runtimes/ProducerFusion.hpp"
#include "Planning/ExecutionPolicy.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>

namespace Mimir::GpuFusion {
inline bool supported(const std::vector<const Layer *> &chain, bool backward = false) {
    if (chain.size() < 2 ||
        chain.size() > Planning::ExecutionPolicy::Limits::portable_reduction_span)
        return false;
    for (size_t index = 0; index < chain.size(); ++index) {
        const auto *layer = chain[index];
        if (!backward && index == 0 && layer && FusionOperations::producer(layer->type_enum) &&
            (layer->inputs.size() <= 1 || layer->type_enum == LayerType::CrossAttention) &&
            !(layer->type_enum == LayerType::MultiHeadAttention && layer->num_kv_heads > 0 &&
              layer->rope_theta > 0.f))
            continue;
        int op;
        float alpha;
        if (!layer || layer->getWeightsSize() != 0 || layer->inputs.size() > 1 ||
            !FusionOperations::resolve(*layer, op, alpha))
            return false;
    }
    return true;
}
// One arena gives each device invocation exclusive ownership of its element
// through the entire chain. No intermediate device/host transfer is needed.
struct Program {
    std::vector<float> memory;
    int n = 0, stages = 0, input = 1, snapshots = 0, operations = 0, output = 0;
    size_t output_count = 0;
    int producer_kind = 0;
    std::vector<std::pair<int, int>> preparations;
    bool retain = false, backward = false, requested_retain = false;
    bool prepare(const std::vector<const Layer *> &chain, const std::vector<float> &x, bool keep,
                 const std::vector<const std::vector<float> *> *saved = nullptr,
                 const std::vector<float> *kv = nullptr, bool training = false) {
        backward = saved != nullptr;
        if (!supported(chain, backward))
            return false;
        requested_retain = keep;
        // A later saturating stage must never hide a non-finite primer edge.
        if (!backward)
            for (const auto *layer : chain)
                if (RuntimePrimer::unaryCode(layer->type_enum) >= 0)
                    keep = true;
        retain = keep;
        size_t count = x.size();
        const size_t depth = chain.size();
        const bool linear = chain.front()->type_enum == LayerType::Linear;
        size_t extra = 0;
        Producer producer;
        const bool produced = !linear && FusionOperations::producer(chain.front()->type_enum);
        preparations.clear();
        producer_kind = 0;
        if (produced) {
            if (!producer.build(*chain.front(), x, kv, training))
                return false;
            count = producer.output;
            extra = producer.payload.size();
            producer_kind = producer.opcode;
            keep = true;
            retain = true;
            if (producer_kind == 22)
                preparations.push_back({int(producer.groups), int(producer.payload[3])});
            if (producer_kind == 24) {
                const auto &p = producer.payload;
                preparations.push_back({int(producer.projection), int(std::max(p[2], p[3]))});
                preparations.push_back({int(p[4] * p[5]), int(p[6] * (p[2] / p[4] + 4))});
                preparations.push_back({int(producer.context), int(p[6])});
            }
        }
        if (linear) {
            const auto &layer = *chain.front();
            const size_t in = layer.in_features, out = layer.out_features;
            const size_t limit = Planning::ExecutionPolicy::Limits::portable_staged_elements;
            if (!in || !out || x.size() % in || in > limit / out || !layer.getWeights() ||
                layer.getWeightsSize() != in * out + (layer.use_bias ? out : 0) ||
                x.size() / in > limit / out ||
                (layer.seq_len > 0 && x.size() / in != size_t(layer.seq_len)))
                return false;
            count = x.size() / in * out;
            // Bound scalar-dot work per launch on portable watchdog runtimes.
            if (count > Planning::ExecutionPolicy::Limits::portable_parallel_invocations / in)
                return false;
            extra = 3 + layer.getWeightsSize();
            keep = true;
            retain = true;
        }
        if (backward) {
            if (saved->size() != depth)
                return false;
            for (size_t j = 0; j < depth; ++j)
                if (chain[j]->type_enum != LayerType::Identity &&
                    (!(*saved)[j] || (*saved)[j]->size() != count))
                    return false;
        }
        if (backward)
            for (size_t j = 0; j < depth; ++j) {
                if (chain[j]->type_enum == LayerType::LogAbs ||
                    chain[j]->type_enum == LayerType::SqrtAbs)
                    for (float value : *(*saved)[j])
                        if (value == 0.f)
                            return false;
            }
        const size_t limit = std::min(size_t(std::numeric_limits<int>::max()),
                                      Planning::ExecutionPolicy::Limits::portable_staged_elements);
        const size_t rows = backward ? depth + 2 : keep ? depth + 1 : 2;
        if (extra > limit - 1 || depth > (limit - 1 - extra) / 2 ||
            count > (limit - 1 - extra - depth * 2) / rows ||
            count > Planning::ExecutionPolicy::Limits::portable_parallel_invocations)
            return false;
        n = int(count);
        stages = int(depth);
        output_count = count * (keep && !backward ? depth : 1);
        const size_t storage =
            1 + x.size() + (backward ? depth * count : 0) + depth * 2 + extra + output_count;
        if (storage > limit)
            return false;
        memory.assign(storage, 0.f);
        std::copy(x.begin(), x.end(), memory.begin() + input);
        snapshots = int(1 + x.size());
        operations = int(1 + x.size() + (backward ? depth * count : 0));
        output = operations + int(depth * 2 + extra);
        if (produced)
            std::copy(producer.payload.begin(), producer.payload.end(),
                      memory.begin() + operations + depth * 2);
        if (linear) {
            const auto &layer = *chain.front();
            const size_t meta = size_t(operations) + depth * 2;
            memory[meta] = float(layer.in_features);
            memory[meta + 1] = float(layer.out_features);
            memory[meta + 2] = layer.use_bias ? 1.f : 0.f;
            std::copy(layer.getWeights(), layer.getWeights() + layer.getWeightsSize(),
                      memory.begin() + meta + 3);
        }
        for (size_t j = 0; j < depth; ++j) {
            int op = 10;
            float alpha = .01f;
            if (chain[j]->type_enum != LayerType::Identity)
                FusionOperations::resolve(*chain[j], op, alpha);
            if (linear && j == 0)
                op = 21;
            if (produced && j == 0)
                op = producer.opcode;
            memory[operations + 2 * j] = float(op);
            memory[operations + 2 * j + 1] = alpha;
            if (backward && chain[j]->type_enum != LayerType::Identity)
                std::copy((*saved)[j]->begin(), (*saved)[j]->end(),
                          memory.begin() + snapshots + j * count);
        }
        return true;
    }
    void forwardResult(std::vector<std::vector<float>> &destination) const {
        for (size_t i = 0; i < output_count; ++i)
            if (!std::isfinite(memory[output + i]))
                throw std::invalid_argument("Fusion: non-finite intermediate/result");
        std::vector<std::vector<float>> result(requested_retain ? size_t(stages) : 1);
        for (size_t j = 0; j < result.size(); ++j) {
            const size_t row = requested_retain ? j : retain ? size_t(stages - 1) : 0;
            result[j].assign(memory.begin() + output + row * n,
                             memory.begin() + output + (row + 1) * n);
        }
        destination = std::move(result);
    }
    void backwardResult(std::vector<float> &destination) const {
        for (int i = 0; i < n; ++i)
            if (!std::isfinite(memory[output + i]))
                throw std::invalid_argument("Fusion: non-finite gradient");
        destination.assign(memory.begin() + output, memory.begin() + output + n);
    }
};
}
