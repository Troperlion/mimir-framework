#pragma once
#include "MemoryGuard.hpp"
#include "ParameterTransferStatistics.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <vector>

namespace Mimir::GpuMemory {
// Resources are private, read-only kernel inputs. Addresses identify candidates;
// memcmp of every byte establishes equality, including signed zeros and NaNs.
// A reused address or an in-place optimizer update can never return stale data.
// Stable residents are not displaced by a sequential stream larger than the
// budget. Mutating inputs cool down, avoiding a host mirror copy every step.
template <class Resource> class ExactParameterCache {
    struct Resident {
        const void *source = nullptr;
        size_t bytes = 0, charge = 0;
        std::vector<unsigned char> shadow;
        std::unique_ptr<Resource> resource;
        ~Resident() {
            resource.reset();
            std::vector<unsigned char>().swap(shadow);
            if (charge)
                MemoryGuard::instance().releaseAllocation(charge);
        }
    };
    struct Volatile {
        const void *source;
        size_t bytes;
        unsigned remaining;
    };
    // Aliased resource leases retain this Resident, including its shadow and
    // MemoryGuard reservation, until the submitting call has completed.
    std::list<std::shared_ptr<Resident>> entries_;
    std::list<Volatile> volatile_;
    ParameterTransferStatistics stats_;
    static constexpr size_t maximum_bytes = 64ULL * 1024 * 1024, maximum_entries = 256;
    static constexpr unsigned cooldown = 64;
    void erase(typename std::list<std::shared_ptr<Resident>>::iterator at) {
        stats_.resident_bytes -= (*at)->bytes;
        stats_.shadow_bytes -= (*at)->bytes;
        ++stats_.evictions;
        entries_.erase(at);
    }
    void markVolatile(const void *source, size_t bytes) {
        for (auto it = volatile_.begin(); it != volatile_.end(); ++it)
            if (it->source == source && it->bytes == bytes) {
                it->remaining = cooldown;
                return;
            }
        if (volatile_.size() == maximum_entries)
            volatile_.pop_front();
        try {
            volatile_.push_back({source, bytes, cooldown});
        } catch (const std::bad_alloc &) {
        }
    }

  public:
    size_t budget() const {
        const auto &guard = MemoryGuard::instance();
        const size_t limit = guard.getLimit(), used = guard.getCurrentBytes();
        if (!limit || guard.isBlocked() || guard.isFrozen())
            return 0;
        // Existing residents are already charged. Other caches and evicted but
        // still leased resources remain in 'used', and cannot be over-admitted.
        const size_t own = 2 * stats_.resident_bytes, other = used - std::min(used, own);
        if (other >= limit)
            return 0;
        return std::min({maximum_bytes, limit / 32, (limit - other) / 2});
    }
    ParameterTransferStatistics statistics() const { return stats_; }
    void noteUpload(size_t bytes) {
        ++stats_.uploads;
        stats_.uploaded_bytes += bytes;
    }
    void clear() {
        while (!entries_.empty())
            erase(entries_.begin());
        volatile_.clear();
    }
    template <class Factory, class Upload>
    std::shared_ptr<Resource> acquire(const void *source, size_t bytes, const Factory &factory,
                                      const Upload &upload) {
        const size_t cap = budget();
        while (stats_.resident_bytes > cap && !entries_.empty())
            erase(entries_.begin());
        if (!source || !bytes || bytes > cap) {
            ++stats_.admission_bypasses;
            return {};
        }
        for (auto at = volatile_.begin(); at != volatile_.end(); ++at)
            if (at->source == source && at->bytes == bytes) {
                if (at->remaining) {
                    --at->remaining;
                    ++stats_.volatile_bypasses;
                    return {};
                }
                volatile_.erase(at);
                break;
            }
        for (auto at = entries_.begin(); at != entries_.end(); ++at)
            if ((*at)->source == source) {
                auto resident = *at;
                if (resident->bytes == bytes &&
                    std::memcmp(resident->shadow.data(), source, bytes) == 0) {
                    ++stats_.hits;
                    stats_.avoided_upload_bytes += bytes;
                    return std::shared_ptr<Resource>(resident, resident->resource.get());
                }
                // Changed parameters use the ordinary upload path immediately.
                // Do not pay for copying a new shadow on every optimizer update.
                const bool mutation = resident->bytes == bytes;
                erase(at);
                if (mutation) {
                    markVolatile(source, bytes);
                    ++stats_.volatile_bypasses;
                    return {};
                }
                break;
            }
        if (entries_.size() == maximum_entries || bytes > cap - stats_.resident_bytes) {
            ++stats_.admission_bypasses;
            return {};
        }
        try {
            auto resident = std::make_shared<Resident>();
            if (!MemoryGuard::instance().requestAllocation(2 * bytes, "gpu/parameter_cache")) {
                ++stats_.admission_bypasses;
                return {};
            }
            resident->charge = 2 * bytes;
            resident->source = source;
            resident->bytes = bytes;
            resident->shadow.resize(bytes);
            std::memcpy(resident->shadow.data(), source, bytes);
            resident->resource = factory(bytes);
            if (!resident->resource) {
                clear();
                return {};
            }
            if (!upload(*resident->resource, source, bytes)) {
                clear();
                return {};
            }
            auto result = std::shared_ptr<Resource>(resident, resident->resource.get());
            entries_.push_back(std::move(resident));
            stats_.resident_bytes += bytes;
            stats_.shadow_bytes += bytes;
            ++stats_.uploads;
            stats_.uploaded_bytes += bytes;
            return result;
        } catch (const std::bad_alloc &) {
            clear();
            return {};
        }
    }
};
}
