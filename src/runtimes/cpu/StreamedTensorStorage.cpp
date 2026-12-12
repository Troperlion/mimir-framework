#include "StreamedTensorStorage.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

bool StreamedTensorStorage::supported() {
#if defined(__linux__)
    return true;
#else
    return false;
#endif
}

StreamedTensorStorage::StreamedTensorStorage(size_t bytes, size_t window,
                                             const std::string &directory) {
#if defined(__linux__)
    if (!bytes || bytes % sizeof(float) || !window ||
        bytes > static_cast<size_t>(std::numeric_limits<off_t>::max()))
        throw std::invalid_argument("Invalid streamed tensor size/window");
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("Cannot query tensor streaming page size");
    page_ = static_cast<size_t>(page);
    window = std::max(page_, window - window % page_);
    std::filesystem::create_directories(directory);
    auto pattern = (std::filesystem::path(directory) / "mimir-stream-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back(0);
    int fd = mkstemp(name.data());
    if (fd < 0)
        throw std::runtime_error("Cannot create tensor streaming backing file");
    // Anonymous after creation: no stale artifacts or cross-process cleanup race.
    if (unlink(name.data()) != 0) {
        close(fd);
        throw std::runtime_error("Cannot detach tensor streaming file");
    }
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
        close(fd);
        throw std::runtime_error("Cannot protect tensor streaming descriptor");
    }
    // Reserve real disk space before mapping, rather than risk a late SIGBUS.
    const int error = posix_fallocate(fd, 0, static_cast<off_t>(bytes));
    if (error) {
        close(fd);
        throw std::runtime_error(std::string("Cannot reserve tensor streaming disk space: ") +
                                 std::strerror(error));
    }
    void *mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("Cannot map streamed tensor");
    }
    close(fd); // The mapping owns the unlinked inode; do not retain one FD per layer.
    mapping_ = mapping;
    bytes_ = bytes;
    window_ = std::min(bytes, window);
    advise(0, window_, true);
#else
    (void)bytes;
    (void)window;
    (void)directory;
    throw std::runtime_error("Tensor streaming is not supported on this platform");
#endif
}

StreamedTensorStorage::~StreamedTensorStorage() {
#if defined(__linux__)
    if (mapping_)
        munmap(mapping_, bytes_);
#endif
}

void StreamedTensorStorage::advise(size_t offset, size_t length, bool prefetch) const noexcept {
#if defined(__linux__)
    if (!length || offset >= bytes_ || length > bytes_ - offset)
        return;
    const size_t first = offset - offset % page_;
    (void)madvise(static_cast<char *>(mapping_) + first, length + offset - first,
                  prefetch ? MADV_WILLNEED : MADV_DONTNEED);
#else
    (void)offset;
    (void)length;
    (void)prefetch;
#endif
}

void StreamedTensorStorage::releasePages() const noexcept { advise(0, bytes_, false); }

void StreamedTensorStorage::forEachChunk(
    const std::function<void(float *, size_t, size_t)> &visitor) {
    for (size_t offset = 0; offset < bytes_;) {
        const size_t count = std::min(window_, bytes_ - offset);
        const size_t next = offset + count;
        if (next < bytes_)
            advise(next, std::min(window_, bytes_ - next), true);
        try {
            visitor(data() + offset / sizeof(float), offset / sizeof(float), count / sizeof(float));
        } catch (...) {
            releasePages();
            throw;
        }
        advise(offset, count, false);
        offset = next;
    }
}
