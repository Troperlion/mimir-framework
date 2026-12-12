#pragma once
#include <stddef.h>
#include <stdint.h>

// prepare runs once in the original EFI context, before the runtime replaces
// page tables and descriptor tables. The bridge restores that context for poll.
extern "C" bool bm_efi_prepare(uint32_t magic, uint32_t multiboot_info);
extern "C" void bm_efi_input_poll();
extern "C" bool bm_efi_has_keyboard();
extern "C" bool bm_efi_framebuffer(void *framebuffer_info_32_bytes);
extern "C" uintptr_t bm_efi_allocate(size_t bytes, uintptr_t fixed);
extern "C" bool bm_efi_relocate_module(uint32_t *start, uint32_t *end);

// Supplied by the architecture entry code / common event queue.
extern "C" uint64_t bm_efi_invoke(uint64_t (*function)(void *), void *context);
extern "C" bool bm_efi_reserve_arenas(uint32_t multiboot_info);
extern "C" void bm_input_key(uint32_t scancode_set1, bool down);
extern "C" void bm_input_mouse(int dx, int dy, unsigned buttons);
extern "C" void bm_input_absolute(unsigned x, unsigned y, unsigned max_x, unsigned max_y,
                                  unsigned buttons);

namespace bm_uefi {
struct KeyboardState {
    uint8_t modifiers = 0;
    uint8_t usages[6]{};
};
// Decode actual HID boot reports; absence from the next report means key-up.
// Exposed here so the native regression fixture exercises the exact decoder.
void keyboard_report(KeyboardState &state, const uint8_t *report, size_t size);
void release_keyboard(KeyboardState &state);
struct MouseReport {
    int dx = 0, dy = 0;
    unsigned buttons = 0;
};
bool mouse_report(const uint8_t *report, size_t size, MouseReport &result);
}
