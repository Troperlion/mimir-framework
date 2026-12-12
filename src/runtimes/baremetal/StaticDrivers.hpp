#pragma once
#include "runtimes/AbstractRuntime.hpp"

// Static provider ABI v1. A developer archive implements one or more factories
// below, using this checkout's C++17 headers and the target compiler's C++ ABI.
// The provider owns the returned process-lifetime object; Mimir never deletes
// it. initialize() must retain cfg in config_ and report actual device readiness.
// Capabilities and operation results remain the provider's responsibility.
// No GPU operation is emulated or relabelled by this bridge.
extern "C" AbstractRuntime *mimir_baremetal_vulkan_runtime_v1();
extern "C" AbstractRuntime *mimir_baremetal_opencl_runtime_v1();
extern "C" AbstractRuntime *mimir_baremetal_cuda_runtime_v1();
extern "C" AbstractRuntime *mimir_baremetal_rocm_runtime_v1();

namespace Mimir::Baremetal {
// Returns an initialized static provider, or null when not linked, disabled,
// absent or unsuccessful. Strong factory references make a missing provider
// definition a link error instead of silently enabling an unavailable backend.
AbstractRuntime *runtime(RuntimeKind kind);
// Read-only state after the last initialization, for Model/Lua availability.
bool available(RuntimeKind kind);

namespace Services {
// PC firmware services for providers executing in the native CPL3 payload.
// PCI config reads return an unsigned 32-bit value in a nonnegative long, or
// negative errno. Writes return zero or negative errno. Kernel validation is
// authoritative: GPU/accelerator devices only; command bits 1/2 or vendor config
// offsets >=0x40; other control/header writes are forbidden. This does not grant
// raw port I/O, interrupt management, or access to BARs above the mapped 4 GiB.
inline long pciCall(long operation, long bdf, long offset, long value = 0) {
#if defined(__x86_64__)
    register long result asm("rax") = operation;
    asm volatile("syscall"
                 : "+a"(result)
                 : "D"(bdf), "S"(offset), "d"(value)
                 : "rcx", "r11", "memory");
    return result;
#else
    (void)operation;
    (void)bdf;
    (void)offset;
    (void)value;
    return -38; // ENOSYS: this provider service currently belongs to the PC BSP.
#endif
}
inline long pciRead32(uint8_t bus, uint8_t slot, uint8_t function, uint16_t offset) {
    if (slot >= 32 || function >= 8 || offset > 252 || (offset & 3))
        return -22;
    return pciCall(0x4d30, uint16_t(bus) << 8 | uint16_t(slot) << 3 | function, offset);
}
inline long pciWrite32(uint8_t bus, uint8_t slot, uint8_t function, uint16_t offset,
                       uint32_t value) {
    if (slot >= 32 || function >= 8 || offset > 252 || (offset & 3))
        return -22;
    return pciCall(0x4d31, uint16_t(bus) << 8 | uint16_t(slot) << 3 | function, offset, value);
}
}
}
