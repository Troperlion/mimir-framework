#include "DynamicTensorAllocator.hpp"
#include "tensors.hpp"
#include <filesystem>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <cstdlib>
#include <limits>
#include <fstream>
#if defined(__linux__)
#include <unistd.h>
#else
int main() { return 77; }
#endif

#if defined(__linux__)

static void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

int main() try {
    if (!StreamedTensorStorage::supported())
        return 77;
    const auto folder =
        std::filesystem::temp_directory_path() / ("mimir-stream-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(folder);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(path, e);
        }
    } cleanup{folder};
    setenv("MIMIR_TENSOR_STREAM_DIR", folder.c_str(), 1);
    setenv("MIMIR_TENSOR_STREAM_WINDOW_BYTES", "4096", 1);
    unsetenv("MIMIR_TENSOR_STREAM_THRESHOLD_BYTES");
    setenv("MIMIR_TENSOR_STREAMING", "1", 1);
    auto &guard = MemoryGuard::instance();
    guard.setLimit(4096);
    auto &allocator = DynamicTensorAllocator::instance();
    const auto before = allocator.getStatsSnapshot();
    const size_t count = 4096 * 3 + 19;
    std::vector<float> reference(count);
    for (size_t i = 0; i < count; ++i)
        reference[i] = std::sin(float(i) * .01f);
    {
        tensor weights(count, true);
        float *address = weights.getData();
        require(weights.isStreamed(), "oversized tensor did not stream");
        for (size_t i = 0; i < count; ++i)
            require(address[i] == 0.f, "new storage is not zeroed");
        size_t visited = 0, chunks = 0;
        weights.forEachChunk([&](float *values, size_t offset, size_t length) {
            require(offset == visited && length <= 1024, "invalid stream window");
            std::memcpy(values, reference.data() + offset, length * sizeof(float));
            visited += length;
            ++chunks;
        });
        require(visited == count && chunks > 1, "tensor was not traversed in chunks");
        weights.releaseStreamedPages();
        require(weights.getData() == address, "streaming invalidated a borrowed pointer");
        require(std::memcmp(address, reference.data(), count * sizeof(float)) == 0,
                "streamed data changed");
        allocator.compressTensor(
            static_cast<DynamicTensorAllocator::TensorHandle *>(weights.dynamic_handle));
        require(weights.getData() == address &&
                    std::memcmp(address, reference.data(), count * sizeof(float)) == 0,
                "LRU changed streamed storage or its pointer");
        const auto stats = allocator.getStatsSnapshot();
        require(stats.streamed_count == before.streamed_count + 1 &&
                    stats.streamed_bytes == before.streamed_bytes + count * sizeof(float),
                "streamed storage statistics missing");
        require(guard.getCurrentBytes() == before.reserved_bytes,
                "logical disk storage counted as heap allocation");
        require(std::filesystem::is_empty(folder), "backing file leaked into the directory");
    }
    require(allocator.getStatsSnapshot().tensor_count == before.tensor_count,
            "tensor handle leaked");
    require(allocator.getStatsSnapshot().streamed_bytes == before.streamed_bytes,
            "mapped storage leaked");
    {
        tensor small(16, true);
        require(small.getData() && !small.isStreamed(), "small tensor lost heap path");
        const size_t held = guard.getCurrentBytes();
        tensor large(count, true);
        require(large.getData() && large.isStreamed(),
                "large tensor failed beside a live allocation");
        require(guard.getCurrentBytes() == held, "streaming evicted a live heap tensor");
        require(small.getData()[0] == 0.f, "live heap data invalidated");
    }
    {
        tensor first(750, true), second(750, true);
        float *first_address = first.getData();
        first_address[0] = .75f;
        require(!first.isStreamed() && second.getData() && second.isStreamed(),
                "aggregate RAM pressure did not select streaming");
        require(first.getData() == first_address && first_address[0] == .75f,
                "aggregate pressure evicted an active pointer");
    }
    // A backing-store failure leaves no reservation or loaded pointer behind.
    const auto not_directory = folder / "not-a-directory";
    std::ofstream(not_directory) << "fixture";
    setenv("MIMIR_TENSOR_STREAM_DIR", not_directory.c_str(), 1);
    auto *failed_handle = allocator.allocateTensor(count, "failed backing store");
    bool backing_failed = false;
    try {
        (void)allocator.getTensorData(failed_handle);
    } catch (const std::exception &) {
        backing_failed = true;
    }
    require(backing_failed && !failed_handle->is_loaded && !failed_handle->data_ptr &&
                guard.getCurrentBytes() == 0,
            "backing-store failure leaked active state");
    allocator.freeTensor(failed_handle);
    setenv("MIMIR_TENSOR_STREAM_DIR", folder.c_str(), 1);
    guard.blockAllocations();
    auto *blocked = allocator.allocateTensor(count, "blocked");
    require(allocator.getTensorData(blocked) == nullptr, "streaming bypassed allocation block");
    allocator.freeTensor(blocked);
    guard.blockAllocations(false);
    bool rejected = false;
    try {
        allocator.allocateTensor(std::numeric_limits<size_t>::max(), "overflow");
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    require(rejected, "tensor size overflow accepted");
    std::cout << "TENSOR_STREAMING_OK exact=1 pointer_stable=1\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}

#endif
