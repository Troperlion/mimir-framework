#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Mimir::Serialization::CheckpointFileIO {
namespace fs = std::filesystem;

inline fs::path sibling(const fs::path &target, const char *suffix) {
    static std::atomic<unsigned long long> sequence{0};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    return target.string() + suffix + std::to_string(pid) + "-" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
           std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
}

inline void syncFile(const fs::path &path) {
#ifdef _WIN32
    const int fd = _wopen(path.c_str(), _O_RDWR | _O_BINARY);
    if (fd < 0)
        throw std::runtime_error("Cannot sync checkpoint file: " + path.string());
    const int result = _commit(fd), saved_errno = errno;
    const int closed = _close(fd);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("Cannot sync checkpoint file: " + path.string() + ": " +
                                 std::strerror(errno));
    int result;
    do {
        result = ::fsync(fd);
    } while (result < 0 && errno == EINTR);
    const int saved_errno = errno;
    const int closed = ::close(fd);
#endif
    if (result < 0)
        throw std::runtime_error("Checkpoint file sync failed: " + path.string() + ": " +
                                 std::strerror(saved_errno));
    if (closed < 0)
        throw std::runtime_error("Checkpoint sync descriptor close failed: " + path.string());
}

// Buffered writes may succeed before a flush/close reports quota, disk-full or
// device errors. None of these errors may reach the publication step.
inline void closeChecked(std::ofstream &output, const fs::path &path) {
    output.flush();
    if (!output)
        throw std::runtime_error("Checkpoint write/flush failed: " + path.string());
    output.close();
    if (output.fail())
        throw std::runtime_error("Checkpoint close failed: " + path.string());
    syncFile(path);
}

class StagedFile {
  public:
    fs::path target, temporary;
    explicit StagedFile(fs::path destination) : target(std::move(destination)) {
        // Preserve the existing meaning of a checkpoint file symlink while
        // publishing the resolved file with one rename.
        for (unsigned depth = 0; fs::is_symlink(target); ++depth) {
            if (depth == 40)
                throw std::runtime_error("Checkpoint destination contains a symlink cycle: " +
                                         target.string());
            const auto link = fs::read_symlink(target);
            target = fs::weakly_canonical(link.is_absolute() ? link : target.parent_path() / link);
        }
        if (fs::exists(target) && !fs::is_regular_file(target))
            throw std::runtime_error("Checkpoint destination is not a regular file: " +
                                     target.string());
        const auto permissions =
            fs::exists(target) ? fs::status(target).permissions() : fs::perms::unknown;
        if (target.has_parent_path())
            fs::create_directories(target.parent_path());
        temporary = sibling(target, ".writing-");
        // Reserve exclusively and inherit the old file's permissions before
        // writing any model data, rather than widening a private checkpoint.
        bool reserved = false;
        try {
#ifdef _WIN32
            const auto file = ::CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr,
                                            CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE)
                throw std::runtime_error("Cannot create checkpoint stage: " + temporary.string());
            reserved = true;
            if (!::CloseHandle(file))
                throw std::runtime_error("Cannot close checkpoint stage: " + temporary.string());
#else
            const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL,
                                  permissions == fs::perms::unknown ? 0666 : 0600);
            if (fd < 0)
                throw std::runtime_error("Cannot create checkpoint stage: " + temporary.string());
            reserved = true;
            if (::close(fd) < 0)
                throw std::runtime_error("Cannot close checkpoint stage: " + temporary.string());
#endif
            if (permissions != fs::perms::unknown)
                fs::permissions(temporary, permissions, fs::perm_options::replace);
        } catch (...) {
            if (reserved) {
                std::error_code ignored;
                fs::remove(temporary, ignored);
            }
            throw;
        }
    }
    StagedFile(const StagedFile &) = delete;
    StagedFile &operator=(const StagedFile &) = delete;
    ~StagedFile() {
        std::error_code ignored;
        fs::remove(temporary, ignored);
    }
    void commit() {
#ifdef _WIN32
        if (!::MoveFileExW(temporary.c_str(), target.c_str(),
                           MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Cannot publish checkpoint: " + target.string());
#else
        fs::rename(temporary, target);
#endif
    }
};
}
