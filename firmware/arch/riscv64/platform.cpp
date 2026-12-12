#include <stddef.h>
#include <stdint.h>

extern "C" void bm_boot(const void *, size_t, const void *, size_t);
extern "C" const unsigned char bm_payload_start[], bm_payload_end[];
extern "C" const unsigned char bm_archive_start[], bm_archive_end[];

namespace {
volatile uint8_t *const uart = reinterpret_cast<volatile uint8_t *>(0x10000000);
void character(char c) {
    while (!(uart[5] & 0x20))
        asm volatile("nop");
    uart[0] = static_cast<uint8_t>(c);
}
void hex(uint64_t value) {
    const char *digits = "0123456789abcdef";
    character('0');
    character('x');
    for (int bit = 60; bit >= 0; bit -= 4)
        character(digits[(value >> bit) & 15]);
}
}

extern "C" void bm_arch_init() {
    // QEMU virt NS16550A. The UART reference clock is 3.6864 MHz.
    uart[1] = 0;
    uart[3] = 0x80;
    uart[0] = 2;
    uart[1] = 0;
    uart[3] = 3;
    uart[2] = 7;
    uart[4] = 3;
    const char message[] = "MIMIR_FIRMWARE_ARCH riscv64 virt M -> U\n";
    for (size_t i = 0; i < sizeof(message) - 1; ++i)
        character(message[i]);
}
extern "C" void bm_arch_write(const char *bytes, size_t count) {
    for (size_t i = 0; i < count; ++i)
        character(bytes[i]);
}
extern "C" int bm_arch_read_char() { return (uart[5] & 1) ? int(uart[0]) : -1; }
extern "C" uint64_t bm_arch_hwcap() {
    uint64_t isa;
    asm volatile("csrr %0,misa" : "=r"(isa));
    // Linux HWCAP uses the alphabetic ISA-letter positions for these bits.
    return isa & ((1ull << 0) | (1ull << 2) | (1ull << 3) | (1ull << 5) | (1ull << 8) |
                  (1ull << 12) | (1ull << 21));
}
extern "C" uint64_t bm_arch_now_ns() {
    // virt's CLINT clock is 10 MHz; mcounteren also permits U-mode rdtime.
    const uint64_t ticks = *reinterpret_cast<volatile uint64_t *>(0x0200bff8);
    return ticks * 100;
}
extern "C" void bm_arch_set_tls(uint64_t address) {
    // RISC-V libc initializes tp in its own startup. This hook is available
    // for explicit runtime TLS requests; the trap restores the payload's tp.
    asm volatile("mv tp,%0" ::"r"(address) : "memory");
}
extern "C" [[noreturn]] void bm_arch_exit(int status) {
    const uint32_t code = status ? (uint32_t(status) << 16) | 0x3333u : 0x5555u;
    *reinterpret_cast<volatile uint32_t *>(0x00100000) = code;
    for (;;)
        asm volatile("wfi");
}
extern "C" [[noreturn]] void bm_riscv_fault(uint64_t cause, uint64_t pc, uint64_t value,
                                            const uint64_t *frame) {
    const char message[] = "\nMIMIR_FIRMWARE_FAULT riscv64 cause=";
    bm_arch_write(message, sizeof(message) - 1);
    hex(cause);
    bm_arch_write(" pc=", 4);
    hex(pc);
    bm_arch_write(" value=", 7);
    hex(value);
    if (frame) {
        bm_arch_write(" ra=", 4);
        hex(frame[1]);
        bm_arch_write(" sp=", 4);
        hex(frame[2]);
        bm_arch_write(" gp=", 4);
        hex(frame[3]);
        bm_arch_write(" tp=", 4);
        hex(frame[4]);
        if (frame[2] >= 0x80000000 && frame[2] < 0x100000000ull - 128) {
            bm_arch_write(" stack=", 7);
            auto stack = reinterpret_cast<const uint64_t *>(frame[2]);
            for (unsigned i = 0; i < 16; ++i) {
                hex(stack[i]);
                character(' ');
            }
        }
    }
    bm_arch_write("\n", 1);
    bm_arch_exit(127);
}
extern "C" void bm_riscv_boot() {
    bm_boot(bm_payload_start, size_t(bm_payload_end - bm_payload_start), bm_archive_start,
            size_t(bm_archive_end - bm_archive_start));
    bm_arch_exit(126);
}
