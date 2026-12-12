#pragma once
#include "Layers.hpp"
#include "MemoryGuard.hpp"
#include "Serialization/LayerMetadata.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <utility>

namespace Mimir::BackwardStaging {
struct Statistics {
    size_t leases = 0, reused_leases = 0, numeric_allocations = 0;
    size_t gradient_bytes_copied = 0, parameter_bytes_copied = 0, parameter_bytes_avoided = 0;
    size_t gradient_commit_bytes_copied = 0;
};
inline size_t saturatedAdd(size_t a, size_t b) {
    return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
}
inline size_t storageBytes(const Layer &layer) {
    size_t bytes = 0;
    auto floats = [&](const auto &values) {
        bytes = saturatedAdd(bytes, values.capacity() * sizeof(float));
    };
    floats(layer.weights);
    floats(layer.bias);
    floats(layer.grad_weights);
    floats(layer.grad_bias);
    floats(layer.running_mean);
    floats(layer.running_var);
    namespace Metadata = Mimir::Serialization::LayerMetadata;
    auto integers = [&](const auto &fields) {
        for (const auto &field : fields)
            bytes = saturatedAdd(bytes, (layer.*field.second).capacity() * sizeof(int));
    };
    integers(Metadata::spatialVectors());
    integers(Metadata::commonIntegerVectors());
    for (const auto &field : Metadata::commonStrings())
        bytes = saturatedAdd(bytes, (layer.*field.second).capacity() + 1);
    bytes = saturatedAdd(bytes, layer.inputs.capacity() * sizeof(std::string));
    for (const auto &input : layer.inputs)
        bytes = saturatedAdd(bytes, input.capacity() + 1);
    return bytes;
}
// All ordinary copies remain isolated, including for third-party runtimes
// that mutate metadata/gradients before returning false or throwing.
class Pool {
    struct Slot {
        Layer layer{};
        bool busy = false;
        size_t bytes = 0;
    };
    std::array<Slot, 2> slots_;
    size_t bytes_ = 0;
    Statistics statistics_;
    size_t budget() const {
        const auto &guard = MemoryGuard::instance();
        if (guard.isBlocked() || guard.isFrozen())
            return 0;
        const size_t limit = guard.getLimit(), used = guard.getCurrentBytes();
        // Idle stages are already registered with MemoryGuard. Subtract that
        // ownership when computing the budget for the complete idle cache.
        const size_t other = used - std::min(used, bytes_);
        return std::min(limit / 64, limit - std::min(limit, other));
    }
    void discard(Slot &slot) noexcept {
        if (slot.bytes)
            MemoryGuard::instance().releaseAllocation(slot.bytes);
        bytes_ -= slot.bytes;
        slot.bytes = 0;
        slot.layer = Layer{};
    }
    void trim(size_t limit) noexcept {
        for (auto &slot : slots_)
            if (!slot.busy && bytes_ > limit)
                discard(slot);
    }

  public:
    ~Pool() { clear(); }
    static Pool &local() {
        thread_local Pool pool;
        return pool;
    }
    const Statistics &statistics() const { return statistics_; }
    size_t retainedBytes() const { return bytes_; }
    void resetStatistics() { statistics_ = {}; }
    void clear() noexcept {
        for (auto &slot : slots_)
            if (!slot.busy)
                discard(slot);
    }
    class Lease {
        Pool &pool_;
        Slot *slot_ = nullptr;
        Layer overflow_{};
        static constexpr auto floatFields() {
            return std::array<std::vector<float> Layer::*, 6>{
                {&Layer::weights, &Layer::bias, &Layer::grad_weights, &Layer::grad_bias,
                 &Layer::running_mean, &Layer::running_var}};
        }
        template <class Fields> void copyFields(const Layer &source, const Fields &fields) {
            for (const auto &field : fields)
                layer().*field.second = source.*field.second;
        }

      public:
        Lease() : pool_(Pool::local()) {
            pool_.trim(pool_.budget());
            ++pool_.statistics_.leases;
            for (auto &slot : pool_.slots_)
                if (!slot.busy) {
                    slot_ = &slot;
                    slot.busy = true;
                    if (slot.bytes)
                        ++pool_.statistics_.reused_leases;
                    if (slot.bytes)
                        MemoryGuard::instance().releaseAllocation(slot.bytes);
                    pool_.bytes_ -= slot.bytes;
                    slot.bytes = 0;
                    break;
                }
        }
        ~Lease() {
            if (!slot_)
                return;
            slot_->layer.weight_block =
                nullptr; // An idle cache never retains a usable borrowed tensor.
            const size_t bytes = storageBytes(slot_->layer), limit = pool_.budget();
            pool_.trim(limit > bytes ? limit - bytes : 0);
            slot_->busy = false;
            if (bytes > limit || !MemoryGuard::instance().requestAllocation(bytes)) {
                slot_->layer = Layer{};
                return;
            }
            slot_->bytes = bytes;
            pool_.bytes_ += bytes;
        }
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Layer &layer() { return slot_ ? slot_->layer : overflow_; }
        void copyFrom(const Layer &source, bool borrow_unified_cpu_weights = false) {
            auto &target = layer();
            std::array<const float *, 6> previous{};
            const auto fields = floatFields();
            for (size_t i = 0; i < fields.size(); ++i)
                previous[i] = (target.*fields[i]).data();
            if (borrow_unified_cpu_weights && source.weight_block) {
                // CpuRuntime is final; its kernels consume getWeights(), not the
                // redundant legacy vectors. Canonical field tables cover the
                // complete scalar/layout metadata, plus the enums below.
                namespace Metadata = Mimir::Serialization::LayerMetadata;
                copyFields(source, Metadata::spatialIntegers());
                copyFields(source, Metadata::commonIntegers());
                copyFields(source, Metadata::commonFloats());
                copyFields(source, Metadata::commonBooleans());
                copyFields(source, Metadata::spatialVectors());
                copyFields(source, Metadata::commonIntegerVectors());
                copyFields(source, Metadata::commonFloatVectors());
                copyFields(source, Metadata::commonStrings());
                copyFields(source, Metadata::commonStringVectors());
                copyFields(source, Metadata::commonSizes());
                copyFields(source, Metadata::commonDTypes());
                target.type_enum = source.type_enum;
                target.activation = source.activation;
                target.branch_type = source.branch_type;
                target.merge_op = source.merge_op;
                target.weight_block = source.weight_block;
                std::vector<float>().swap(target.weights);
                std::vector<float>().swap(target.bias);
                target.grad_weights = source.grad_weights;
                target.grad_bias = source.grad_bias;
                pool_.statistics_.parameter_bytes_avoided +=
                    (source.weights.size() + source.bias.size()) * sizeof(float);
            } else {
                target = source;
                pool_.statistics_.parameter_bytes_copied +=
                    (source.weights.size() + source.bias.size()) * sizeof(float);
            }
            pool_.statistics_.gradient_bytes_copied +=
                (source.grad_weights.size() + source.grad_bias.size()) * sizeof(float);
            for (size_t i = 0; i < fields.size(); ++i)
                if ((target.*fields[i]).capacity() && (target.*fields[i]).data() != previous[i])
                    ++pool_.statistics_.numeric_allocations;
        }
        void commitGradients(Layer &target) {
            // A large reusable stage must not donate its spare capacity to
            // every small (or parameter-free) layer it subsequently visits.
            // Prepare both possible allocations before committing either
            // gradient, so allocation failure preserves the original pair.
            struct Prepared {
                bool copy = false;
                std::optional<std::vector<float>> replacement;
            };
            auto prepare = [&](const auto &destination, const auto &source) {
                Prepared result;
                result.copy = source.capacity() > std::max(destination.capacity(), source.size());
                if (result.copy && destination.capacity() < source.size()) {
                    result.replacement.emplace(source.begin(), source.end());
                    ++pool_.statistics_.numeric_allocations;
                    pool_.statistics_.gradient_commit_bytes_copied += source.size() * sizeof(float);
                }
                return result;
            };
            auto weights = prepare(target.grad_weights, layer().grad_weights);
            auto bias = prepare(target.grad_bias, layer().grad_bias);
            auto commit = [&](auto &destination, auto &source, Prepared &prepared) noexcept {
                if (prepared.replacement)
                    destination.swap(*prepared.replacement);
                else if (prepared.copy) {
                    destination.resize(source.size()); // Existing capacity is sufficient.
                    std::copy(source.begin(), source.end(), destination.begin());
                    pool_.statistics_.gradient_commit_bytes_copied += source.size() * sizeof(float);
                } else
                    destination.swap(source);
            };
            commit(target.grad_weights, layer().grad_weights, weights);
            commit(target.grad_bias, layer().grad_bias, bias);
        }
    };
};
}
