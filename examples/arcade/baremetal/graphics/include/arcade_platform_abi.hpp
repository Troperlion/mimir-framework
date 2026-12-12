#pragma once
#include <cstdint>

// Register convention: Linux x86_64 syscall ABI. These are platform extensions,
// implemented by the standalone Arcade runtime, never forwarded to an OS.
namespace arcade_platform {
inline constexpr long framebuffer_syscall = 0x4d00;
inline constexpr long event_syscall = 0x4d01;
inline constexpr long present_syscall = 0x4d03;
struct FramebufferInfo {
    std::uint64_t address = 0;
    std::uint32_t width = 0, height = 0, pitch = 0, bpp = 0;
    std::uint8_t red_position = 16, green_position = 8, blue_position = 0, reserved = 0;
    std::uint32_t abi_version = 1;
};
static_assert(sizeof(FramebufferInfo) == 32);
struct InputEvent {
    std::uint32_t kind = 0, code = 0;
    std::int32_t x = 0, y = 0, value = 0;
    std::uint32_t reserved = 0;
};
static_assert(sizeof(InputEvent) == 24);
// kinds: 1=key press,2=key release,3=mouse move,4=button press,
// 5=button release,6=close. Key code is PS/2 set1 scancode, with bit8
// set for an E0-prefixed key. Mouse button0=left,1=right,2=middle.
inline long call(long number, void* pointer = nullptr) {
#if defined(__x86_64__)
    long result;
    asm volatile("syscall" : "=a"(result) : "a"(number), "D"(pointer) : "rcx", "r11", "memory");
    return result;
#else
    (void)number;(void)pointer;return -38;
#endif
}
}
