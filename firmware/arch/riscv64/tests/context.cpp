// Architecture-only regression, deliberately separate from real Mimir tests.
// A real U-mode ecall crosses the same register-saving path as native libc.
#include <stddef.h>
#include <stdint.h>
extern "C" void bm_arch_init();
extern "C" void bm_arch_write(const char *, size_t);
extern "C" void bm_arch_enter(uint64_t, uint64_t);
extern "C" [[noreturn]] void bm_arch_exit(int);

extern "C" long bm_syscall_native(long n, long a, long b, long c, long, long, long) {
    if (n == 64) {
        bm_arch_write((const char *)b, c);
        // Force a kernel-side FP clobber: the trap must restore the payload.
        asm volatile("fmv.d.x ft4,zero" ::: "ft4");
        return c;
    }
    if (n == 93)
        bm_arch_exit(a);
    return -38;
}
static void user_start() {
    const char message[] = "RV64_USER_ECALL_OK\n";
    register long n asm("a7") = 64, a asm("a0") = 1;
    register long b asm("a1") = (long)message, c asm("a2") = sizeof(message) - 1;
    const uint64_t original = 0x3ff4000000000000ULL;
    uint64_t fp, vector;
    asm volatile("fmv.d.x ft4,%0" ::"r"(original) : "ft4");
    // The test runs on cpu=max. Firmware C++ remains -march=rv64gc so no
    // kernel instruction uses the optional vector bank or its control CSRs.
    asm volatile(
        ".option push\n.option arch,+v\nvsetivli zero,1,e64,m1,ta,ma\nvmv.s.x v31,%0\n.option pop" ::
            "r"(original)
        : "memory");
    asm volatile("ecall" : "+r"(a) : "r"(n), "r"(b), "r"(c) : "memory");
    asm volatile("fmv.x.d %0,ft4" : "=r"(fp));
    asm volatile(".option push\n.option arch,+v\nvmv.x.s %0,v31\n.option pop" : "=r"(vector));
    n = 93;
    a = (fp == original && vector == original) ? 0 : 42;
    asm volatile("ecall" ::"r"(n), "r"(a) : "memory");
    for (;;) {
    }
}
extern "C" [[noreturn]] void bm_boot(const void *, size_t, const void *, size_t) {
    bm_arch_init();
    bm_arch_write("RV64_CONTEXT_BEGIN\n", 19);
    bm_arch_enter((uint64_t)&user_start, 0x9f800000);
    bm_arch_exit(43);
}
