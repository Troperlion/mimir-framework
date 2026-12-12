// Polled virtio-mmio block transport for the QEMU ARM/RISC-V virt boards.
// This is a standalone firmware driver; it does not depend on Linux headers or
// services. Register/descriptor layouts follow the public virtio-mmio ABI.
#include <stdint.h>
#include <stddef.h>

namespace {
constexpr unsigned QueueSize = 8;
constexpr uint16_t DescriptorNext = 1, DescriptorWrite = 2;
constexpr uint32_t FeatureReadOnly = 1u << 5, FeatureFlush = 1u << 9;
struct Descriptor {
    uint64_t address;
    uint32_t bytes;
    uint16_t flags, next;
};
struct UsedElement {
    uint32_t id, bytes;
};
struct Header {
    uint32_t type, reserved;
    uint64_t sector;
};
static_assert(sizeof(Descriptor) == 16 && sizeof(Header) == 16);
alignas(4096) unsigned char ringMemory[8192];
alignas(16) Header requestHeader;
alignas(16) unsigned char requestData[512];
alignas(16) volatile unsigned char requestStatus;
uintptr_t device = 0;
uint32_t capacity = 0;
uint16_t availableIndex = 0, usedIndex = 0;
bool attempted = false, flushSupported = false, readOnly = false;

void fence() {
#if defined(__aarch64__)
    asm volatile("dmb sy" ::: "memory");
#elif defined(__riscv)
    asm volatile("fence iorw,iorw" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}
void pause() {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__riscv)
    asm volatile("nop");
#else
    asm volatile("pause");
#endif
}
uint32_t get(unsigned offset) { return *(volatile uint32_t *)(device + offset); }
void put(unsigned offset, uint32_t value) {
    *(volatile uint32_t *)(device + offset) = value;
    fence();
}
void address(unsigned offset, const void *pointer) {
    const auto value = (uintptr_t)pointer;
    put(offset, uint32_t(value));
    put(offset + 4, uint32_t(value >> 32));
}
Descriptor *descriptors() { return reinterpret_cast<Descriptor *>(ringMemory); }
volatile uint16_t *available() {
    return reinterpret_cast<volatile uint16_t *>(ringMemory + QueueSize * sizeof(Descriptor));
}
volatile uint16_t *used() { return reinterpret_cast<volatile uint16_t *>(ringMemory + 4096); }
volatile UsedElement *usedElements() {
    return reinterpret_cast<volatile UsedElement *>(ringMemory + 4100);
}
void zero(void *p, size_t n) {
    auto bytes = (unsigned char *)p;
    for (size_t i = 0; i < n; ++i)
        bytes[i] = 0;
}
void copy(void *to, const void *from, size_t n) {
    auto a = (unsigned char *)to;
    auto b = (const unsigned char *)from;
    for (size_t i = 0; i < n; ++i)
        a[i] = b[i];
}

bool initializeAt(uintptr_t base) {
    device = base;
    if (get(0) != 0x74726976 || get(8) != 2)
        return false;
    const uint32_t version = get(4);
    if (version != 1 && version != 2)
        return false;
    put(0x70, 0);
    for (unsigned tries = 0; get(0x70) && tries < 1000000; ++tries)
        pause();
    if (get(0x70))
        return false;
    put(0x70, 1); // ACKNOWLEDGE
    put(0x70, 3); // DRIVER
    put(0x14, 0);
    const uint32_t low = get(0x10);
    flushSupported = (low & FeatureFlush) != 0;
    readOnly = (low & FeatureReadOnly) != 0;
    const uint32_t accepted = low & (FeatureFlush | FeatureReadOnly);
    if (version == 2) {
        put(0x14, 1);
        if (!(get(0x10) & 1)) {
            put(0x70, 0x83);
            return false;
        } // VERSION_1 is mandatory.
        put(0x24, 1);
        put(0x20, 1);
    }
    put(0x24, 0);
    put(0x20, accepted);
    if (version == 2) {
        put(0x70, 11);
        if (!(get(0x70) & 8)) {
            put(0x70, 0x83);
            return false;
        }
    }
    put(0x30, 0);
    if (get(0x34) < QueueSize) {
        put(0x70, 0x83);
        return false;
    }
    zero(ringMemory, sizeof ringMemory);
    availableIndex = usedIndex = 0;
    available()[0] = 1; // NO_INTERRUPT: completion is explicitly polled.
    put(0x38, QueueSize);
    if (version == 1) {
        put(0x28, 4096);
        put(0x3c, 4096);
        put(0x40, uint32_t((uintptr_t)ringMemory >> 12));
    } else {
        address(0x80, ringMemory);
        address(0x90, ringMemory + QueueSize * sizeof(Descriptor));
        address(0xa0, ringMemory + 4096);
        put(0x44, 1);
    }
    put(0x70, version == 2 ? 15 : 7); // DRIVER_OK
    uint32_t before = 0, after = 0, lo = 0, hi = 0;
    for (unsigned tries = 0; tries < 16; ++tries) {
        before = version == 2 ? get(0xfc) : 0;
        lo = get(0x100);
        hi = get(0x104);
        after = version == 2 ? get(0xfc) : 0;
        if (before == after)
            break;
    }
    if (before != after || !(uint64_t(hi) << 32 | lo)) {
        put(0x70, get(0x70) | 0x80);
        return false;
    }
    capacity = hi ? 0xffffffffu : lo;
    return true;
}
void initialize() {
    if (attempted)
        return;
    attempted = true;
#if defined(BM_ARCH_AARCH64)
    constexpr uintptr_t base = 0x0a000000, step = 0x200;
    constexpr unsigned count = 32;
#elif defined(BM_ARCH_RISCV64)
    constexpr uintptr_t base = 0x10001000, step = 0x1000;
    constexpr unsigned count = 8;
#else
#error "virtio.cpp requires BM_ARCH_AARCH64 or BM_ARCH_RISCV64"
#endif
    for (unsigned i = 0; i < count; ++i)
        if (initializeAt(base + i * step))
            return;
    device = 0;
    capacity = 0;
}
bool request(uint32_t type, uint32_t sector, void *data) {
    if (!device || !capacity)
        return false;
    requestHeader = {type, 0, sector};
    requestStatus = 0xff;
    auto d = descriptors();
    d[0] = {(uintptr_t)&requestHeader, sizeof(Header), DescriptorNext, uint16_t(type == 4 ? 2 : 1)};
    d[1] = {(uintptr_t)requestData, 512,
            uint16_t(DescriptorNext | (type == 0 ? DescriptorWrite : 0)), 2};
    d[2] = {(uintptr_t)&requestStatus, 1, DescriptorWrite, 0};
    if (type == 1)
        copy(requestData, data, 512);
    fence();
    auto a = available();
    a[2 + (availableIndex % QueueSize)] = 0;
    fence();
    a[1] = ++availableIndex;
    fence();
    put(0x50, 0);
    bool complete = false;
    for (unsigned tries = 0; tries < 50000000; ++tries) {
        fence();
        if (used()[1] != usedIndex) {
            complete = true;
            break;
        }
        pause();
    }
    if (!complete) {
        put(0x70, get(0x70) | 0x80);
        capacity = 0;
        return false;
    }
    fence();
    const uint32_t id = usedElements()[usedIndex % QueueSize].id;
    ++usedIndex;
    const uint32_t interrupt = get(0x60);
    if (interrupt)
        put(0x64, interrupt);
    if (id != 0 || requestStatus != 0)
        return false;
    if (type == 0)
        copy(data, requestData, 512);
    return true;
}
}
extern "C" uint32_t bm_disk_sectors() {
    initialize();
    return capacity;
}
extern "C" bool bm_disk_sector(uint32_t lba, void *bytes, bool write) {
    initialize();
    if (lba >= capacity || (write && readOnly))
        return false;
    return request(write ? 1 : 0, lba, bytes);
}
extern "C" bool bm_disk_sync() {
    initialize();
    if (!capacity)
        return false;
    if (!flushSupported)
        return true;
    return request(4, 0, nullptr);
}
