#include "CpuHardware.hpp"
#include "SimdDispatch.hpp"
#include <cstring>
#include <atomic>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#define MIMIR_CPU_CPUID 1
#endif
#if defined(__linux__) && defined(__x86_64__)
#include <unistd.h>
#include <sys/syscall.h>
#endif
namespace Mimir::CpuHardware {
namespace {
std::atomic<bool> permitted{false};
Capabilities detect() {
    Capabilities f;
#ifdef MIMIR_CPU_CPUID
    unsigned a = 0, b = 0, c = 0, d = 0;
    const auto max = __get_cpuid_max(0, nullptr), ext = __get_cpuid_max(0x80000000, nullptr);
    if (__get_cpuid(0, &a, &b, &c, &d)) {
        char vendor[13] = {};
        std::memcpy(vendor, &b, 4);
        std::memcpy(vendor + 4, &d, 4);
        std::memcpy(vendor + 8, &c, 4);
        f.vendor = vendor;
    }
    if (ext >= 0x80000004) {
        char brand[49] = {};
        for (unsigned i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002 + i, &a, &b, &c, &d);
            std::memcpy(brand + i * 16, &a, 4);
            std::memcpy(brand + i * 16 + 4, &b, 4);
            std::memcpy(brand + i * 16 + 8, &c, 4);
            std::memcpy(brand + i * 16 + 12, &d, 4);
        }
        f.brand = brand;
    }
    if (max >= 1 && __get_cpuid(1, &a, &b, &c, &d))
        f.cache_line_bytes = ((b >> 8) & 255) * 8;
    const auto &simd = RuntimeSimd::features();
    f.xcr0 = simd.xcr0;
    if (max >= 7 && __get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        const unsigned subs = a;
        f.sha = (b & (1u << 29)) && simd.sse2 && simd.ssse3;
        f.avx512_vnni = simd.avx512f && simd.avx512bw && (c & (1u << 11));
        f.avx512_fp16 = simd.avx512f && (d & (1u << 23));
        f.waitpkg = (c & (1u << 5));
        f.cldemote = (c & (1u << 25));
        f.amx_tile = (d & (1u << 24));
        f.amx_bf16 = f.amx_tile && (d & (1u << 22));
        f.amx_int8 = f.amx_tile && (d & (1u << 25));
        if (subs >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) {
            f.avx_vnni = simd.avx2 && (a & (1u << 4));
            f.avx512_bf16 = simd.avx512f && simd.avx512bw && (a & (1u << 5));
            f.amx_fp16 = f.amx_tile && (a & (1u << 21));
        }
    }
    if (f.vendor == "AuthenticAMD") {
        if (ext >= 0x80000008 && __get_cpuid(0x80000008, &a, &b, &c, &d)) {
            f.clzero = b & 1;
            f.rdpru = b & (1u << 4);
        }
        if (ext >= 0x80000001 && __get_cpuid(0x80000001, &a, &b, &c, &d))
            f.ibs = c & (1u << 10);
    }
#if defined(__linux__) && defined(__x86_64__)
    if (f.amx_tile) {
        unsigned long supported = 0;
        if (syscall(SYS_arch_prctl, 0x1021, &supported) == 0)
            f.amx_os_supported =
                (supported & ((1UL << 17) | (1UL << 18))) == ((1UL << 17) | (1UL << 18));
    }
#endif
#endif
    return f;
}
}
const Capabilities &capabilities() {
    static const auto f = detect();
    return f;
}
bool amxPermitted() { return permitted.load(); }
bool requestAmxPermission() {
    if (permitted.load())
        return true;
    const auto &f = capabilities();
    if (!f.amx_tile || !f.amx_os_supported)
        return false;
#if defined(__linux__) && defined(__x86_64__)
    unsigned long enabled = 0;
    if (syscall(SYS_arch_prctl, 0x1022, &enabled) == 0 && (enabled & (1UL << 18))) {
        permitted.store(true);
        return true;
    }
    if (syscall(SYS_arch_prctl, 0x1023, 18UL) == 0) {
        permitted.store(true);
        return true;
    }
#endif
    return false;
}
}
