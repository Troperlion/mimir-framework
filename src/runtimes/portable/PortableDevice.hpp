#pragma once
#include <memory>
#include <map>
#include <cstdint>
#include <string>
#include <vector>
#include <limits>
#include <cstdlib>
#include <cerrno>
#include <stdexcept>
#include <algorithm>
#include <cstring>
namespace PortableStaging {
struct BatchStatistics {
    uint64_t submissions = 0, kernels = 0, uploaded_bytes = 0, downloaded_bytes = 0;
    uint64_t staged_segment_batches = 0, host_arena_bytes_avoided = 0, host_copy_bytes_avoided = 0;
};
struct MemoryRange {
    size_t offset = 0, count = 0;
}; // Float elements in the staging arena.
// Borrowed, owned-by-caller shadow allocations. They stay alive until the
// synchronous batch returns. Device intermediates use offsets in one arena.
struct MemorySegment {
    float *host = nullptr;
    size_t offset = 0, count = 0;
};
struct DownloadSlice {
    float *host = nullptr;
    size_t offset = 0, count = 0;
};
inline bool sharedMemoryRequested() {
    const char *value = std::getenv("MIMIR_GPU_SHARED_MEMORY");
    if (!value || !*value || std::string(value) == "auto")
        return true;
    if (std::string(value) == "off")
        return false;
    throw std::invalid_argument("MIMIR_GPU_SHARED_MEMORY expects auto or off");
}
inline bool segmentPlan(size_t elements, const std::vector<MemorySegment> &segments,
                        const std::vector<MemoryRange> &downloads, std::vector<DownloadSlice> &plan,
                        std::vector<MemorySegment> *ordered_segments = nullptr) {
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
        return false;
    auto ordered = segments;
    std::sort(ordered.begin(), ordered.end(),
              [](const auto &a, const auto &b) { return a.offset < b.offset; });
    size_t end = 0;
    for (const auto &segment : ordered) {
        if (segment.offset > elements || segment.count > elements - segment.offset ||
            (segment.count && !segment.host))
            return false;
        if (!segment.count)
            continue;
        if (segment.offset < end)
            return false;
        end = segment.offset + segment.count;
    }
    std::vector<DownloadSlice> staged;
    if (downloads.empty()) {
        for (const auto &segment : ordered)
            if (segment.count)
                staged.push_back({segment.host, segment.offset, segment.count});
    } else
        for (const auto &range : downloads) {
            if (range.offset > elements || range.count > elements - range.offset)
                return false;
            size_t cursor = range.offset, remaining = range.count;
            for (const auto &segment : ordered) {
                if (!remaining)
                    break;
                if (!segment.count || segment.offset + segment.count <= cursor)
                    continue;
                if (segment.offset > cursor)
                    return false; // A download cannot target an unowned arena gap.
                const size_t n = std::min(remaining, segment.offset + segment.count - cursor);
                staged.push_back({segment.host + cursor - segment.offset, cursor, n});
                cursor += n;
                remaining -= n;
            }
            if (remaining)
                return false;
        }
    plan = std::move(staged);
    if (ordered_segments)
        *ordered_segments = std::move(ordered);
    return true;
}
class Device {
  protected:
    BatchStatistics batch_statistics_;

  public:
    BatchStatistics batchStatistics() const { return batch_statistics_; }
    virtual size_t maxAllocationBytes() const { return std::numeric_limits<size_t>::max(); }
    size_t allocationLimitBytes() const {
        size_t limit = maxAllocationBytes();
        const char *value = std::getenv("MIMIR_GPU_MAX_ALLOCATION_BYTES");
        if (value && *value) {
            char *end = nullptr;
            errno = 0;
            const auto requested = std::strtoull(value, &end, 10);
            if (*value == '-' || errno || *end || !requested ||
                requested > std::numeric_limits<size_t>::max())
                throw std::invalid_argument("Invalid MIMIR_GPU_MAX_ALLOCATION_BYTES");
            limit = std::min(limit, static_cast<size_t>(requested));
        }
        return limit;
    }
    void noteStreamedChunk(size_t bytes) {
        ++batch_statistics_.submissions;
        ++batch_statistics_.kernels;
        batch_statistics_.uploaded_bytes += bytes;
        batch_statistics_.downloaded_bytes += bytes;
    }
    virtual ~Device() = default;
    virtual bool run(std::vector<float> &memory, const std::vector<int> &arguments) = 0;
    virtual bool supportsStagedSegments() const { return false; }
    virtual bool runStagedSegments(size_t elements, const std::vector<MemorySegment> &segments,
                                   const std::vector<std::vector<int>> &commands,
                                   const std::vector<MemoryRange> &downloads = {},
                                   bool download_all_when_empty = true) {
        (void)sharedMemoryRequested();
        std::vector<DownloadSlice> plan;
        if (!segmentPlan(elements, segments, downloads, plan))
            return false;
        if (downloads.empty() && !download_all_when_empty)
            plan.clear();
        if (commands.empty())
            return true;
        std::vector<float> memory(elements, 0.f);
        for (const auto &segment : segments)
            if (segment.count)
                std::memcpy(memory.data() + segment.offset, segment.host,
                            segment.count * sizeof(float));
        // OpenCL rejects zero-byte reads. An all-empty request may download
        // the temporary arena internally, while its empty commit plan still
        // leaves every caller shadow untouched.
        std::vector<MemoryRange> reads;
        for (const auto &range : downloads)
            if (range.count)
                reads.push_back(range);
        if (!runBatch(memory, commands, reads))
            return false;
        // Validation and allocation precede execution: no caller buffer is
        // touched if any submission/read fails, even for a partial device result.
        for (const auto &slice : plan)
            std::memcpy(slice.host, memory.data() + slice.offset, slice.count * sizeof(float));
        return true;
    }
    virtual bool runBatch(std::vector<float> &memory, const std::vector<std::vector<int>> &commands,
                          const std::vector<MemoryRange> &downloads = {}) {
        for (const auto &command : commands) {
            if (!run(memory, command))
                return false;
            ++batch_statistics_.submissions;
            ++batch_statistics_.kernels;
            batch_statistics_.uploaded_bytes += memory.size() * sizeof(float);
            batch_statistics_.downloaded_bytes += memory.size() * sizeof(float);
        }
        return true;
    }
};
using DeviceCache = std::map<std::pair<std::string, int>, std::unique_ptr<Device>>;
std::unique_ptr<Device> createLossDevice(const std::string &backend, int index);
std::unique_ptr<Device> createOptimizerDevice(const std::string &backend, int index);
std::unique_ptr<Device> createDevice(const std::string &backend, int index);
}
