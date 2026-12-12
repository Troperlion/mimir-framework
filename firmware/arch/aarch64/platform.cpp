#include <stdint.h>
#include <stddef.h>

extern "C" void bm_boot(const void *, size_t, const void *, size_t);
extern "C" unsigned char bm_payload_start[], bm_payload_end[], bm_archive_start[], bm_archive_end[];
extern "C" void bm_aarch64_vectors();

namespace {
#if defined(BM_BOARD_RPI3)
constexpr uintptr_t Uart = 0x3f201000, Gpio = 0x3f200000;
#elif defined(BM_BOARD_RPI4)
constexpr uintptr_t Uart = 0xfe201000, Gpio = 0xfe200000;
#elif defined(BM_BOARD_RPI5)
constexpr uintptr_t Uart = 0x107d001000ull;
#else
constexpr uintptr_t Uart = 0x09000000;
#endif
bool archExiting = false;
static volatile uint32_t &uart(unsigned offset) { return *(volatile uint32_t *)(Uart + offset); }
alignas(4096) uint64_t translation[512];
alignas(4096) uint64_t lowRam[512];
static uint64_t counter_origin = 0, counter_frequency = 1;
static void character(char c) {
    while (uart(0x18) & (1u << 5))
        asm volatile("yield");
    uart(0) = static_cast<unsigned char>(c);
}
static void print(const char *s) {
    while (*s)
        character(*s++);
}
static void hex(uint64_t value) {
    const char *digits = "0123456789abcdef";
    print("0x");
    for (int bit = 60; bit >= 0; bit -= 4)
        character(digits[(value >> bit) & 15]);
}
static uint64_t counter() {
    uint64_t value;
    asm volatile("isb; mrs %0,cntvct_el0" : "=r"(value));
    return value;
}
}

extern "C" void bm_arch_write(const char *data, size_t size) {
    for (size_t i = 0; i < size; ++i)
        character(data[i]);
}
extern "C" int bm_arch_read_char() {
    if (uart(0x18) & (1u << 4))
        return -1;
    return int(uart(0) & 0xff);
}
extern "C" uint64_t bm_arch_now_ns() {
    uint64_t elapsed = counter() - counter_origin;
    return elapsed / counter_frequency * 1000000000ull +
           (elapsed % counter_frequency) * 1000000000ull / counter_frequency;
}
extern "C" void bm_arch_sync_code(uint64_t address, uint64_t size) {
    if (!size)
        return;
    uint64_t ctr;
    asm volatile("mrs %0,ctr_el0" : "=r"(ctr));
    const uint64_t dataLine = 4ull << ((ctr >> 16) & 15), instructionLine = 4ull << (ctr & 15);
    for (uint64_t p = address & ~(dataLine - 1); p < address + size; p += dataLine)
        asm volatile("dc cvau,%0" ::"r"(p) : "memory");
    asm volatile("dsb ish" ::: "memory");
    for (uint64_t p = address & ~(instructionLine - 1); p < address + size; p += instructionLine)
        asm volatile("ic ivau,%0" ::"r"(p) : "memory");
    asm volatile("dsb ish; isb" ::: "memory");
}
extern "C" void bm_arch_set_tls(uint64_t address) {
    asm volatile("msr tpidr_el0,%0; isb" ::"r"(address) : "memory");
}
extern "C" [[noreturn]] void bm_arch_exit(int status) {
    // On hardware without a debugger the semihosting HLT can itself fault.
    // A second exit request must halt instead of recursively faulting.
    if (archExiting)
        for (;;)
            asm volatile("wfe");
    archExiting = true;
    // QEMU virt exposes PSCI SYSTEM_OFF through HVC when no boot firmware runs.
    // Prefer semihosting's extended exit when enabled, preserving exit status.
    struct {
        uint64_t reason, code;
    } message{0x20026, static_cast<uint64_t>(status)};
    register uint64_t x0 asm("x0") = 0x20;
    register uintptr_t x1 asm("x1") = reinterpret_cast<uintptr_t>(&message);
    asm volatile("hlt #0xf000" : "+r"(x0), "+r"(x1)::"memory");
    register uint64_t function asm("x0") = 0x84000008;
    asm volatile("hvc #0" : "+r"(function)::"memory");
    for (;;)
        asm volatile("wfe");
}
extern "C" void bm_arch_init() {
    // Enable the FP/Advanced SIMD state used by both glibc and native Mimir.
    uint64_t cpacr = 3ull << 20;
    asm volatile("msr cpacr_el1,%0; isb; msr S3_3_C4_C4_0,xzr; msr S3_3_C4_C4_1,xzr" ::"r"(cpacr)
                 : "memory");
    uintptr_t vectors = reinterpret_cast<uintptr_t>(&bm_aarch64_vectors);
    asm volatile("msr vbar_el1,%0; isb" ::"r"(vectors) : "memory");
    for (unsigned i = 0; i < 512; ++i)
        translation[i] = 0;
    // A 39-bit VA, 4KiB-granule stage-1 table: level-one 1GiB blocks.
    // UART/MMIO is device memory visible only at EL1. RAM is normal WBWA;
    // libc atomics require normal memory, even on a single-core firmware.
    translation[0] = (1ull << 54) | (1ull << 53) | (1ull << 10) | (1ull << 2) | 1;
    constexpr uint64_t ramAttributes = (1ull << 10) | (3ull << 8) | (1ull << 6) | 1;
    for (unsigned i = 0; i < 512; ++i) {
        uint64_t attributes = ramAttributes;
        if (i < 8)
            attributes &= ~(1ull << 6); // Kernel must not be EL0-writable.
        lowRam[i] = (0x40000000ull + uint64_t(i) * 0x200000ull) | attributes;
    }
#if defined(BM_BOARD_RPI3) || defined(BM_BOARD_RPI4) || defined(BM_BOARD_RPI5)
    // Raspberry Pi starts RAM at zero. Its kernel is loaded at 0x80000 and
    // the native application at 32MiB. Preserve normal memory for atomics.
    for (unsigned i = 0; i < 512; ++i) {
        uint64_t attributes = ramAttributes;
        if (i < 16)
            attributes &= ~(1ull << 6);
#if defined(BM_BOARD_RPI3)
        if (i >= 504)
            attributes = (1ull << 54) | (1ull << 53) | (1ull << 10) | (1ull << 2) | 1;
#endif
        lowRam[i] = uint64_t(i) * 0x200000ull | attributes;
    }
    translation[0] = reinterpret_cast<uintptr_t>(lowRam) | 3;
    translation[1] = 0x40000000ull | ramAttributes;
    translation[2] = 0x80000000ull | ramAttributes;
    translation[3] = 0xc0000000ull | (1ull << 54) | (1ull << 53) | (1ull << 10) | (1ull << 2) | 1;
#if defined(BM_BOARD_RPI5)
    // The BCM2712 debug UART is in the SoC 0x10_00000000 bus window,
    // independently of the RP1 PCIe/GPIO complex.
    translation[Uart >> 30] =
        (Uart & ~((1ull << 30) - 1)) | (1ull << 54) | (1ull << 53) | (1ull << 10) | (1ull << 2) | 1;
#endif
#else
    translation[1] = reinterpret_cast<uintptr_t>(lowRam) | 3;
    translation[2] = 0x80000000ull | ramAttributes;
#endif
    constexpr uint64_t mair = 0x04ff;
    constexpr uint64_t tcr = 25ull | (1ull << 8) | (1ull << 10) | (3ull << 12) | (25ull << 16) |
                             (1ull << 23) | (2ull << 32);
    uintptr_t ttbr = reinterpret_cast<uintptr_t>(translation);
    asm volatile(
        "dsb sy; msr mair_el1,%0; msr tcr_el1,%1; msr ttbr0_el1,%2; isb; tlbi vmalle1; dsb sy; isb" ::
            "r"(mair),
        "r"(tcr), "r"(ttbr)
        : "memory");
    // RES1 bits plus M/C/I; UCT,DZE,UCI permit normal userspace cache queries.
    constexpr uint64_t sctlr =
        0x30d00800ull | 1 | (1ull << 2) | (1ull << 12) | (1ull << 14) | (1ull << 15) | (1ull << 26);
    asm volatile("msr sctlr_el1,%0; isb" ::"r"(sctlr) : "memory");
    uint64_t cntkctl = 3;
    asm volatile("msr cntkctl_el1,%0" ::"r"(cntkctl) : "memory");
    // The frequency output is read separately to avoid operand-direction
    // assumptions in compilers assembling the same freestanding source.
    asm volatile("mrs %0,cntfrq_el0" : "=r"(counter_frequency));
    if (!counter_frequency)
        counter_frequency = 1;
    counter_origin = counter();
#if defined(BM_BOARD_RPI3)
    print("MIMIR_FIRMWARE_ARCH aarch64 raspberry-pi-3 EL1 -> EL0\n");
#elif defined(BM_BOARD_RPI4)
    print("MIMIR_FIRMWARE_ARCH aarch64 raspberry-pi-4 EL1 -> EL0\n");
#elif defined(BM_BOARD_RPI5)
    print("MIMIR_FIRMWARE_ARCH aarch64 raspberry-pi-5 EL1 -> EL0\n");
#else
    print("MIMIR_FIRMWARE_ARCH aarch64 virt EL1 -> EL0\n");
#endif
}
extern "C" [[noreturn]] void bm_aarch64_fault(uint64_t syndrome, uint64_t address, uint64_t far) {
    if (archExiting)
        for (;;)
            asm volatile("wfe");
    print("\nMIMIR_FIRMWARE_FAULT aarch64 esr=");
    hex(syndrome);
    print(" elr=");
    hex(address);
    print(" far=");
    hex(far);
    print("\n");
    bm_arch_exit(127);
}
extern "C" [[noreturn]] void bm_aarch64_start() {
    uart(0x30) = 0;
    uart(0x44) = 0x7ff;
#if defined(BM_BOARD_RPI3) || defined(BM_BOARD_RPI4)
    auto reg = [](unsigned offset)->volatile uint32_t & {
        return *(volatile uint32_t *)(Gpio + offset);
    };
    uint32_t functions = reg(4);
    functions &= ~((7u << 12) | (7u << 15));
    functions |= (4u << 12) | (4u << 15);
    reg(4) = functions;
#if defined(BM_BOARD_RPI3)
    reg(0x94) = 0;
    for (unsigned i = 0; i < 150; ++i)
        asm volatile("nop");
    reg(0x98) = (1u << 14) | (1u << 15);
    for (unsigned i = 0; i < 150; ++i)
        asm volatile("nop");
    reg(0x98) = 0;
#else
    reg(0xe4) &= ~(15u << 28);
#endif
    uart(0x24) = 26;
    uart(0x28) = 3;
#elif defined(BM_BOARD_RPI5)
    // Official BCM2712 DTS supplies the dedicated UART10 a 9.216MHz clock.
    // GPIO routing belongs to RP1 and is intentionally not assumed here.
    uart(0x24) = 5;
    uart(0x28) = 0;
#else
    uart(0x24) = 13;
    uart(0x28) = 1;
#endif
    uart(0x2c) = 0x70;
    uart(0x30) = 0x301;
    bm_boot(bm_payload_start, static_cast<size_t>(bm_payload_end - bm_payload_start),
            bm_archive_start, static_cast<size_t>(bm_archive_end - bm_archive_start));
    bm_arch_exit(126);
}
