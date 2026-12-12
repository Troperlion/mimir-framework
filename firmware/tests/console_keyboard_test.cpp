#define BM_ENABLE_CONSOLE 1
#include "../../examples/arcade/baremetal/runtime/kernel.cpp"
extern "C" {
uint64_t bm_gdt[7]{};
void *bm_exception_stubs[32]{};
void bm_syscall_entry() {}
void bm_enter_user(uint64_t, uint64_t) {}
long bm_fs_call(long, long, long, long, long, long, long) { return -38; }
void bm_fs_initialize() {}
void bm_fs_seed(const char *, const void *, size_t) {}
void bm_fs_mount_disk() {}
long bm_fs_flush() { return 0; }
bool bm_fs_volatile() { return false; }
uint64_t bm_efi_live = 0;
bool bm_efi_prepare(uint32_t, uint32_t) { return false; }
bool bm_efi_ps2_owned() { return false; }
void bm_efi_input_poll() {}
bool bm_efi_has_keyboard() { return false; }
bool bm_efi_framebuffer(void *) { return false; }
uintptr_t bm_efi_allocate(size_t, uintptr_t) { return 0; }
bool bm_efi_relocate_module(uint32_t *, uint32_t *) { return false; }
}
int main() {
#if defined(BM_KEYBOARD_FR) && BM_KEYBOARD_FR
    constexpr unsigned key_a = 0x10;
#else
    constexpr unsigned key_a = 0x1e;
#endif
    bm_input_key(key_a, true);
    bm_input_key(key_a, false);
    bm_input_key(0x2a, true);
    bm_input_key(key_a, true);
    bm_input_key(0x2a, false);
    bm_input_key(0x1d, true);
    bm_input_key(0x2e, true); // Ctrl-C.
    bm_input_key(0x1d, false);
    bm_input_key(0x1c, true);
    bm_input_key(0x0e, true);
    bm_input_key(0x148, true);
    constexpr char expected[] = {'a', 'A', 3, '\r', '\b', 27, '[', 'A'};
    if (keyboard_write != sizeof expected || event_write != 11)
        return 1;
    for (unsigned i = 0; i < sizeof expected; ++i)
        if (keyboard_bytes[i] != expected[i])
            return 2;
    if (event_queue[0].kind != 1 || event_queue[1].kind != 2)
        return 3;
    return 0;
}
