#pragma once
#include <stddef.h>
#include <stdint.h>
extern "C" {
void bm_arch_init();
void bm_arch_write(const char *, size_t);
int bm_arch_read_char();
uint64_t bm_arch_now_ns();
void bm_arch_set_tls(uint64_t);
[[noreturn]] void bm_arch_exit(int);
[[noreturn]] void bm_arch_enter(uint64_t, uint64_t);
[[noreturn]] void bm_boot(const void *, size_t, const void *, size_t);
long bm_syscall_native(long, long, long, long, long, long, long);
long bm_dispatch_native(long, long, long, long, long, long, long);
void *bm_alloc(size_t);
void bm_print(const char *);
}
