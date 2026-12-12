// BIOS boot probe for the actual native e1000 DMA driver, no libc or host OS.
#include <stddef.h>
#include <stdint.h>
#include "../runtime/net.hpp"

static inline void out8(uint16_t port, uint8_t value) {
    asm volatile("outb %0,%1" ::"a"(value), "Nd"(port));
}
static inline uint8_t in8(uint16_t port) {
    uint8_t value;
    asm volatile("inb %1,%0" : "=a"(value) : "Nd"(port));
    return value;
}
extern "C" void *memcpy(void *destination, const void *source, size_t count) {
    auto *d = static_cast<uint8_t *>(destination);
    auto *s = static_cast<const uint8_t *>(source);
    for (size_t i = 0; i < count; ++i)
        d[i] = s[i];
    return destination;
}
extern "C" void *memset(void *destination, int value, size_t count) {
    auto *d = static_cast<uint8_t *>(destination);
    for (size_t i = 0; i < count; ++i)
        d[i] = value;
    return destination;
}
static void serial(const char *text) {
    while (*text) {
        while (!(in8(0x3fd) & 0x20)) {
        }
        out8(0x3f8, *text++);
    }
}
[[noreturn]] static void stop(unsigned code) {
    out8(0xf4, code);
    for (;;)
        asm volatile("cli; hlt");
}
extern "C" void bm_start_efi64() { stop(125); }
extern "C" void bm_fault() {
    serial("NATIVE_E1000_FAULT\n");
    stop(125);
}
extern "C" long bm_syscall(long, long, long, long, long, long, long) { return -38; }
extern "C" void bm_main(uint32_t, uint32_t) {
    out8(0x3f9, 0);
    out8(0x3fb, 0x80);
    out8(0x3f8, 1);
    out8(0x3f9, 0);
    out8(0x3fb, 3);
    out8(0x3fa, 0xc7);
    out8(0x3fc, 0xb);
    if (!bm_net_init()) {
        serial("NATIVE_E1000_MISSING\n");
        stop(1);
    }
    serial("NATIVE_E1000_READY\n");
    char line[128];
    size_t size = 0;
    for (;;) {
        char byte = 0;
        if (bm_net_read(&byte, 1) != 1) {
            asm volatile("pause");
            continue;
        }
        if (size < sizeof(line) - 1)
            line[size++] = byte;
        if (byte != '\n')
            continue;
        line[size] = 0;
        if (line[0] == 'e' && line[1] == 'x' && line[2] == 'i' && line[3] == 't') {
            serial("NATIVE_E1000_DRIVER_OK\n");
            stop(0);
        }
        bm_net_write(line, size);
        serial("NATIVE_E1000_STDIN_OK\n");
        size = 0;
    }
}
