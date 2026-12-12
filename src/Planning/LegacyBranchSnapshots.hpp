#pragma once
#include "Layers.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace Mimir::Planning {
// This cache belongs only to legacy branch_sources. Named graph tensors and
// backward snapshots retain their existing ownership and public visibility.
class LegacyBranchSnapshots {
    static constexpr size_t unused = std::numeric_limits<size_t>::max();
    std::vector<size_t> last_use_, capacities_;
    std::vector<uint8_t> needed_, merges_;
    std::vector<std::vector<float>> values_;
    size_t retained_ = 0;
    void refresh(size_t index) {
        const size_t bytes = values_[index].capacity() * sizeof(float);
        retained_ = retained_ - capacities_[index] + bytes;
        capacities_[index] = bytes;
        peak_live_bytes = std::max(peak_live_bytes, retained_);
    }

  public:
    size_t copied_bytes = 0, peak_live_bytes = 0, snapshots = 0, released = 0;
    LegacyBranchSnapshots(const std::vector<Layer> &layers, bool active) {
        if (!active)
            return;
        last_use_.assign(layers.size(), unused);
        needed_.assign(layers.size(), 0);
        merges_.assign(layers.size(), 0);
        capacities_.assign(layers.size(), 0);
        values_.resize(layers.size());
        for (size_t index = 0; index < layers.size(); ++index) {
            const auto &layer = layers[index];
            if (layer.branch_type != BranchType::RESIDUAL || layer.branch_sources.empty())
                continue;
            const int source = layer.branch_sources.front();
            if (source < 0 || size_t(source) >= layers.size())
                continue;
            needed_[index] = 1;
            merges_[index] = 1;
            auto &last = last_use_[size_t(source)];
            last = last == unused ? index : std::max(last, index);
            // Forward references must still read an empty snapshot, as before.
            if (size_t(source) <= index)
                needed_[size_t(source)] = 1;
        }
    }
    std::vector<std::vector<float>> &buffers() { return values_; }
    void capture(size_t index, const std::vector<float> &data) {
        if (!needed_[index])
            return;
        values_[index] = data;
        copied_bytes += data.size() * sizeof(float);
        ++snapshots;
        refresh(index);
    }
    bool merges(size_t index) const { return merges_[index] != 0; }
    bool keep(size_t index) const { return last_use_[index] != unused && last_use_[index] > index; }
    void merged(size_t index) { refresh(index); }
    const std::vector<float> &copyForPublic(size_t index) {
        copied_bytes += values_[index].size() * sizeof(float);
        return values_[index];
    }
    std::vector<float> take(size_t index) {
        auto value = std::move(values_[index]);
        if (capacities_[index])
            ++released;
        std::vector<float>().swap(values_[index]);
        refresh(index);
        return value;
    }
    void consumed(size_t consumer, const Layer &layer) {
        if (layer.branch_type != BranchType::RESIDUAL || layer.branch_sources.empty())
            return;
        const int source = layer.branch_sources.front();
        if (source < 0 || size_t(source) >= values_.size() || size_t(source) == consumer ||
            last_use_[size_t(source)] != consumer)
            return;
        const size_t index = size_t(source);
        if (capacities_[index])
            ++released;
        std::vector<float>().swap(values_[index]);
        refresh(index);
    }
};
}
