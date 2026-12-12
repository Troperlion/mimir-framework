// Polled Arasan SDHCI block I/O for the Raspberry Pi 3/4 board profiles.
// No disk writes occur during discovery. The common filesystem separately
// requires its initialized volume marker before publishing any checkpoint.
#include <stdint.h>
#include <stddef.h>
extern "C" uint64_t bm_arch_now_ns();
extern "C" void bm_print(const char *);

namespace {
#if defined(BM_BOARD_RPI3)
constexpr uintptr_t Controller = 0x3f300000;
constexpr uintptr_t Gpio = 0x3f200000;
#elif defined(BM_BOARD_RPI4)
constexpr uintptr_t Controller = 0xfe340000;
constexpr uintptr_t Gpio = 0xfe200000;
#else
#error "rpi_sd.cpp requires BM_BOARD_RPI3 or BM_BOARD_RPI4"
#endif
constexpr unsigned Block = 0x04, Argument = 0x08, Command = 0x0c, Response = 0x10, Data = 0x20,
                   State = 0x24, Control0 = 0x28, Control1 = 0x2c, Interrupt = 0x30,
                   InterruptEnable = 0x34, SignalEnable = 0x38, Capabilities = 0x40, Version = 0xfc;
constexpr uint32_t Complete = 1, DataComplete = 2, WriteReady = 16, ReadReady = 32,
                   Errors = 0xffff8000u, Response48 = 0x1a, Response136 = 9, ResponseBusy = 0x1b;
uintptr_t controller = Controller;
uint32_t capacity = 0, response[4]{};
uint16_t rca = 0;
bool attempted = false, highCapacity = false;
unsigned specification = 0, stage = 0;

void fence() { asm volatile("dmb sy" ::: "memory"); }
uint32_t get(unsigned offset) { return *(volatile uint32_t *)(controller + offset); }
void put(unsigned offset, uint32_t value) {
    *(volatile uint32_t *)(controller + offset) = value;
    fence();
}
void delay_us(unsigned us) {
    const uint64_t until = bm_arch_now_ns() + uint64_t(us) * 1000;
    while (bm_arch_now_ns() < until)
        asm volatile("yield");
}
bool wait(unsigned offset, uint32_t mask, uint32_t expected, unsigned milliseconds = 1000) {
    const uint64_t until = bm_arch_now_ns() + uint64_t(milliseconds) * 1000000;
    do {
        if ((get(offset) & mask) == expected)
            return true;
        asm volatile("yield");
    } while (bm_arch_now_ns() < until);
    return false;
}
void hex(uint64_t value) {
    char text[19] = {'0', 'x'};
    const char *digits = "0123456789abcdef";
    for (unsigned i = 0; i < 16; ++i)
        text[i + 2] = digits[(value >> (60 - i * 4)) & 15];
    text[18] = 0;
    bm_print(text);
}
void reset_lines() {
    put(Control1, get(Control1) | (3u << 25));
    wait(Control1, 3u << 25, 0, 100);
    put(Interrupt, 0xffffffff);
}
bool interrupt(uint32_t wanted, unsigned timeout = 1000) {
    const uint64_t until = bm_arch_now_ns() + uint64_t(timeout) * 1000000;
    do {
        const uint32_t status = get(Interrupt);
        if (status & Errors) {
            reset_lines();
            return false;
        }
        if (status & wanted) {
            put(Interrupt, wanted);
            return true;
        }
        asm volatile("yield");
    } while (bm_arch_now_ns() < until);
    reset_lines();
    return false;
}
bool command(unsigned number, uint32_t argument, uint32_t flags, uint16_t transfer = 0) {
    if (!wait(State, 1, 0))
        return false;
    if ((flags & 0x20) && !wait(State, 2, 0))
        return false;
    put(Interrupt, 0xffffffff);
    put(Argument, argument);
    put(Command, (number << 24) | (flags << 16) | transfer);
    if (!interrupt(Complete))
        return false;
    for (unsigned i = 0; i < 4; ++i)
        response[i] = get(Response + i * 4);
    if ((flags & 3) == 3 && !wait(State, 2, 0))
        return false;
    return true;
}
bool application(unsigned number, uint32_t argument, uint32_t flags) {
    return command(55, uint32_t(rca) << 16, Response48) && command(number, argument, flags);
}
bool clock(unsigned target) {
    unsigned mhz = (get(Capabilities) >> 8) & 0xff;
    if (!mhz)
        mhz = specification >= 2 ? 250 : 50;
    const uint32_t source = mhz * 1000000;
    unsigned divisor = source <= target ? 0 : (source + 2 * target - 1) / (2 * target);
    if (specification < 2) {
        unsigned power = 1;
        while (power < divisor && power < 128)
            power <<= 1;
        divisor = power;
    }
    if (divisor > 1023)
        divisor = 1023;
    uint32_t control = get(Control1) & ~0xffe7u; // gate card clock, preserve timeout/reset fields.
    put(Control1, control);
    control |= ((divisor & 0xff) << 8) | ((divisor & 0x300) >> 2) | 1;
    put(Control1, control);
    if (!wait(Control1, 2, 2, 100))
        return false;
    put(Control1, get(Control1) | 4);
    delay_us(1000);
    return true;
}
void gpio() {
#if defined(BM_BOARD_RPI3)
    // Pi 3 routes SD1 to GPIO48..53, ALT3. Pull up CMD/DAT; CLK needs no pull.
    for (unsigned pin = 48; pin <= 53; ++pin) {
        auto reg = (volatile uint32_t *)(Gpio + (pin / 10) * 4);
        unsigned shift = (pin % 10) * 3;
        *reg = (*reg & ~(7u << shift)) | (7u << shift);
    }
    auto pull = (volatile uint32_t *)(Gpio + 0x94), clock1 = (volatile uint32_t *)(Gpio + 0x9c);
    *pull = 2;
    delay_us(5);
    *clock1 = 0x3e0000;
    delay_us(5);
    *pull = 0;
    *clock1 = 0;
    fence();
#endif
}
bool initializeAt(uintptr_t base) {
    controller = base;
    stage = 1;
    const uint32_t version = get(Version);
    if (version == 0xffffffffu)
        return false;
    specification = (version >> 16) & 0xff;
    put(Control1, get(Control1) | (1u << 24));
    if (!wait(Control1, 1u << 24, 0, 100))
        return false;
    put(SignalEnable, 0);
    put(InterruptEnable, 0xffffffff);
    put(Interrupt, 0xffffffff);
    put(Control0, (get(Control0) & ~0xff00u) | 0x0f00u); // 3.3V power, one-bit SD bus.
    put(Control1, (get(Control1) & ~(0xfu << 16)) | (0xeu << 16));
    stage = 2;
    if (!clock(100000))
        return false;
    delay_us(1000);
    stage = 3;
    if (!command(0, 0, 0))
        return false;
    bool sd2 = command(8, 0x1aa, Response48);
    if (sd2 && (response[0] & 0xfff) != 0x1aa)
        return false;
    stage = 4;
    bool ready = false;
    for (unsigned tries = 0; tries < 100; ++tries) {
        if (!application(41, 0x00ff8000u | (sd2 ? 1u << 30 : 0), 2))
            return false;
        if (response[0] & (1u << 31)) {
            ready = true;
            highCapacity = (response[0] & (1u << 30)) != 0;
            break;
        }
        delay_us(10000);
    }
    if (!ready)
        return false;
    stage = 5;
    if (!command(2, 0, Response136) || !command(3, 0, Response48))
        return false;
    rca = uint16_t(response[0] >> 16);
    if (!rca)
        return false;
    stage = 6;
    if (!command(9, uint32_t(rca) << 16, Response136))
        return false;
    const uint32_t csd[4] = {response[3] << 8 | response[2] >> 24,
                             response[2] << 8 | response[1] >> 24,
                             response[1] << 8 | response[0] >> 24, response[0] << 8};
    uint64_t sectors = 0;
    if ((csd[0] >> 30) == 1) {
        const uint32_t size = (csd[1] & 0x3f) << 16 | csd[2] >> 16;
        sectors = uint64_t(size + 1) * 1024;
    } else if ((csd[0] >> 30) == 0) {
        const unsigned blockSize = (csd[1] >> 16) & 15, mult = (csd[2] >> 15) & 7;
        const uint32_t size = (csd[1] & 0x3ff) << 2 | csd[2] >> 30;
        sectors = (uint64_t(size + 1) << (mult + 2)) * (uint64_t(1) << blockSize) / 512;
    }
    if (!sectors)
        return false;
    stage = 7;
    if (!command(7, uint32_t(rca) << 16, ResponseBusy))
        return false;
    if (!highCapacity && !command(16, 512, Response48))
        return false;
    stage = 8;
    if (!clock(5000000))
        return false;
    capacity = sectors > 0xffffffffu ? 0xffffffffu : uint32_t(sectors);
    bm_print("MIMIR_SD_READY controller=");
    hex(controller);
    bm_print(" sectors=");
    hex(capacity);
    bm_print(highCapacity ? " SDHC\n" : " SDSC\n");
    return true;
}
void initialize() {
    if (attempted)
        return;
    attempted = true;
    gpio();
    if (initializeAt(Controller))
        return;
#if defined(BM_BOARD_RPI4)
    // QEMU and older board firmware can route the slot through EMMC1.
    if (initializeAt(0xfe300000))
        return;
#endif
    capacity = 0;
    bm_print("MIMIR_SD_INIT_FAILED controller=");
    hex(controller);
    bm_print(" stage=");
    hex(stage);
    bm_print(" status=");
    hex(get(Interrupt));
    bm_print("\n");
}
bool ready() {
    const uint64_t until = bm_arch_now_ns() + 1000000000;
    do {
        if (!command(13, uint32_t(rca) << 16, Response48))
            return false;
        if (response[0] & 0xfdffe008u)
            return false;
        if ((response[0] & (1u << 8)) && ((response[0] >> 9) & 15) == 4)
            return true;
        delay_us(1000);
    } while (bm_arch_now_ns() < until);
    return false;
}
}
extern "C" uint32_t bm_disk_sectors() {
    initialize();
    return capacity;
}
extern "C" bool bm_disk_sector(uint32_t lba, void *bytes, bool write) {
    initialize();
    if (lba >= capacity || (!highCapacity && lba > 0x7fffff))
        return false;
    put(Block, (1u << 16) | 512);
    if (!command(write ? 24 : 17, highCapacity ? lba : lba * 512, Response48 | 0x20,
                 write ? 2 : 0x12))
        return false;
    if (response[0] & 0xfdffe008u)
        return false;
    if (!interrupt(write ? WriteReady : ReadReady))
        return false;
    auto data = (unsigned char *)bytes;
    for (unsigned i = 0; i < 128; ++i) {
        if (write) {
            uint32_t word = uint32_t(data[i * 4]) | uint32_t(data[i * 4 + 1]) << 8 |
                            uint32_t(data[i * 4 + 2]) << 16 | uint32_t(data[i * 4 + 3]) << 24;
            put(Data, word);
        } else {
            uint32_t word = get(Data);
            data[i * 4] = word;
            data[i * 4 + 1] = word >> 8;
            data[i * 4 + 2] = word >> 16;
            data[i * 4 + 3] = word >> 24;
        }
    }
    if (!interrupt(DataComplete))
        return false;
    return !write || ready();
}
extern "C" bool bm_disk_sync() {
    initialize();
    return capacity && ready();
}
