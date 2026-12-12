#pragma once
#include "CpuHardware.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(__linux__)
#include <sys/mman.h>
#endif
namespace Mimir::CpuMemory {
// Only complete, owned, huge-page-aligned interior ranges are advised. No
// allocation rounding, change of deleter, hidden reservation or global sysctl.
inline void validatePolicies() {
    const char *huge = std::getenv("MIMIR_CPU_HUGEPAGES");
    if (huge && std::strcmp(huge, "off") && std::strcmp(huge, "auto") &&
        std::strcmp(huge, "advise"))
        throw std::invalid_argument("MIMIR_CPU_HUGEPAGES must be auto, off or advise");
    const char *zero = std::getenv("MIMIR_CPU_ZERO");
    if (zero && std::strcmp(zero, "auto") && std::strcmp(zero, "libc") &&
        std::strcmp(zero, "clzero"))
        throw std::invalid_argument("MIMIR_CPU_ZERO must be auto, libc or clzero");
    if (zero && !std::strcmp(zero, "clzero") &&
        (!CpuHardware::capabilities().clzero || CpuHardware::capabilities().cache_line_bytes != 64))
        throw std::invalid_argument("CLZERO unavailable on this CPU");
}
inline std::atomic<size_t> advised_bytes{0}, advice_calls{0};
inline bool advise(void *pointer, size_t bytes) {
    const char *policy = std::getenv("MIMIR_CPU_HUGEPAGES");
    if (policy && std::strcmp(policy, "off") && std::strcmp(policy, "auto") &&
        std::strcmp(policy, "advise"))
        throw std::invalid_argument("MIMIR_CPU_HUGEPAGES must be auto, off or advise");
    if (policy && !std::strcmp(policy, "off"))
        return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t page = 2 * 1024 * 1024;
    if (!pointer || bytes < 2 * page)
        return false;
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (begin > UINTPTR_MAX - bytes || begin > UINTPTR_MAX - page + 1)
        return false;
    const auto first = (begin + page - 1) & ~std::uintptr_t(page - 1),
               last = (begin + bytes) & ~std::uintptr_t(page - 1);
    if (last <= first)
        return false;
    ++advice_calls;
    if (madvise(reinterpret_cast<void *>(first), last - first, MADV_HUGEPAGE) == 0) {
        advised_bytes += last - first;
        return true;
    }
#else
    (void)pointer;
    (void)bytes;
#endif
    return false;
}
inline void zero(void *pointer, size_t bytes) {
    if (bytes && !pointer)
        throw std::invalid_argument("CPU zero needs a valid owned buffer");
    const char *mode = std::getenv("MIMIR_CPU_ZERO");
    if (mode && std::strcmp(mode, "auto") && std::strcmp(mode, "libc") &&
        std::strcmp(mode, "clzero"))
        throw std::invalid_argument("MIMIR_CPU_ZERO must be auto, libc or clzero");
    // The local probe shows libc wins on reused tensor buffers. Auto deliberately
    // keeps that measured fast path; CLZERO is an explicit supported experiment.
    if (!mode || std::strcmp(mode, "clzero")) {
        if (bytes)
            std::memset(pointer, 0, bytes);
        return;
    }
    if (!CpuHardware::capabilities().clzero || CpuHardware::capabilities().cache_line_bytes != 64)
        throw std::invalid_argument("CLZERO unavailable on this CPU");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    auto *p = static_cast<unsigned char *>(pointer);
    size_t offset = 0;
    for (; offset < bytes && (reinterpret_cast<std::uintptr_t>(p + offset) & 63); ++offset)
        p[offset] = 0;
    for (; bytes - offset >= 64; offset += 64)
        asm volatile("clzero" ::"a"(p + offset) : "memory");
    if (offset < bytes)
        std::memset(p + offset, 0, bytes - offset);
    asm volatile("sfence" ::: "memory");
#else
    throw std::invalid_argument("CLZERO kernel not compiled for this target");
#endif
}
}
