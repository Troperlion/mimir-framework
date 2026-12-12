#pragma once
#include <cstddef>
#include <functional>
#include <string>

// File-backed CPU weights. The address remains stable for existing kernels;
// page residency belongs to the OS, not to the heap-allocation counter.
class StreamedTensorStorage {
  public:
    StreamedTensorStorage(size_t bytes, size_t window_bytes, const std::string &directory);
    ~StreamedTensorStorage();
    StreamedTensorStorage(const StreamedTensorStorage &) = delete;
    StreamedTensorStorage &operator=(const StreamedTensorStorage &) = delete;
    static bool supported();
    float *data() const { return static_cast<float *>(mapping_); }
    size_t sizeBytes() const { return bytes_; }
    size_t windowBytes() const { return window_; }
    void forEachChunk(const std::function<void(float *, size_t, size_t)> &visitor);
    void releasePages() const noexcept;

  private:
    void advise(size_t offset, size_t bytes, bool prefetch) const noexcept;
    void *mapping_ = nullptr;
    size_t bytes_ = 0, window_ = 0, page_ = 0;
};
