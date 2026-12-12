#include "common.hpp"
#ifndef BM_ENABLE_NETWORK
#define BM_ENABLE_NETWORK 0
#endif
#if BM_ENABLE_NETWORK
#include "net.hpp"
#endif
#ifndef BM_ENABLE_CONSOLE
#define BM_ENABLE_CONSOLE 0
#endif
#ifndef BM_ENABLE_TUI
#define BM_ENABLE_TUI 0
#endif
#ifndef BM_DRIVER_VULKAN
#define BM_DRIVER_VULKAN 0
#endif
#ifndef BM_DRIVER_OPENCL
#define BM_DRIVER_OPENCL 0
#endif
#ifndef BM_DRIVER_CUDA
#define BM_DRIVER_CUDA 0
#endif
#ifndef BM_DRIVER_ROCM
#define BM_DRIVER_ROCM 0
#endif
#if BM_ENABLE_CONSOLE
#include "console.hpp"
#endif
extern "C" {
void bm_fs_initialize();
void bm_fs_seed(const char *, const void *, size_t);
void bm_fs_mount_disk();
long bm_fs_flush();
long bm_fs_call(long, long, long, long, long, long, long);
}
#if defined(BM_ARCH_AARCH64) &&                                                                    \
    (defined(BM_BOARD_RPI3) || defined(BM_BOARD_RPI4) || defined(BM_BOARD_RPI5))
static constexpr uintptr_t AppMin = 0x02000000, AppMax = 0x10000000, MapStart = 0x11000000,
                           MapEnd = 0x18000000, FsStart = 0x18000000, FsEnd = 0x1c000000,
                           StackTop = 0x10800000, Scratch = 0x1c000000;
static constexpr unsigned Machine = 183;
static constexpr const char *Platform = "aarch64";
static constexpr uint64_t Hwcap = 3;
#elif defined(BM_ARCH_AARCH64)
static constexpr uintptr_t AppMin = 0x41000000, AppMax = 0x5f000000, MapStart = 0x60000000,
                           MapEnd = 0x80000000, FsStart = 0x80000000, FsEnd = 0x90000000,
                           StackTop = 0x5f800000, Scratch = 0x92000000;
static constexpr unsigned Machine = 183;
static constexpr const char *Platform = "aarch64";
static constexpr uint64_t Hwcap = 3;
#elif defined(BM_ARCH_RISCV64)
static constexpr uintptr_t AppMin = 0x82000000, AppMax = 0x9f000000, MapStart = 0xa0000000,
                           MapEnd = 0xc0000000, FsStart = 0xc0000000, FsEnd = 0xd0000000,
                           StackTop = 0x9f800000, Scratch = 0xd2000000;
static constexpr unsigned Machine = 243;
static constexpr const char *Platform = "riscv64";
static constexpr uint64_t Hwcap = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 8) | (1 << 12);
#else
#error Select a supported firmware architecture
#endif
#if defined(BM_BOARD_RPI3) || defined(BM_BOARD_RPI4) || defined(BM_BOARD_RPI5)
static constexpr uint64_t RamBytes = 512ull * 1024 * 1024;
#else
static constexpr uint64_t RamBytes = 2ull * 1024 * 1024 * 1024;
#endif
extern "C" void *memset(void *p, int c, size_t n) {
    auto d = (unsigned char *)p;
    for (size_t i = 0; i < n; ++i)
        d[i] = (unsigned char)c;
    return p;
}
extern "C" void *memcpy(void *p, const void *q, size_t n) {
    auto d = (unsigned char *)p;
    auto s = (const unsigned char *)q;
    for (size_t i = 0; i < n; ++i)
        d[i] = s[i];
    return p;
}
extern "C" void *memmove(void *p, const void *q, size_t n) {
    auto d = (unsigned char *)p;
    auto s = (const unsigned char *)q;
    if (d < s)
        for (size_t i = 0; i < n; ++i)
            d[i] = s[i];
    else
        for (size_t i = n; i; --i)
            d[i - 1] = s[i - 1];
    return p;
}
extern "C" size_t strlen(const char *s) {
    size_t n = 0;
    while (s[n])
        ++n;
    return n;
}
extern "C" int memcmp(const void *p, const void *q, size_t n) {
    auto a = (const unsigned char *)p, b = (const unsigned char *)q;
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i])
            return a[i] - b[i];
    return 0;
}
static void console_write(void *, const char *data, size_t count) {
    bm_arch_write(data, count);
#if BM_ENABLE_NETWORK
    bm_net_write(data, count);
#endif
}
extern "C" void bm_print(const char *s) { console_write(nullptr, s, strlen(s)); }
#if BM_ENABLE_CONSOLE
static int console_read_char(void *) {
    int value = bm_arch_read_char();
    if (value >= 0)
        return value;
#if BM_ENABLE_NETWORK
    unsigned char byte;
    if (bm_net_read(&byte, 1) == 1)
        return byte;
#endif
    return -1;
}
static bm_console::Io console_io{console_read_char, console_write, nullptr};
static char canonical_bytes[4096];
static size_t canonical_size = 0, canonical_offset = 0;
static long console_read(void *destination, size_t count) {
    if (!count)
        return 0;
    if (canonical_offset == canonical_size) {
        size_t length = bm_console::readline(console_io, canonical_bytes, sizeof canonical_bytes);
        if (length == bm_console::cancelled)
            return 0;
        canonical_bytes[length] = '\n';
        canonical_size = length + 1;
        canonical_offset = 0;
    }
    size_t available = canonical_size - canonical_offset;
    if (count > available)
        count = available;
    memcpy(destination, canonical_bytes + canonical_offset, count);
    canonical_offset += count;
    return static_cast<long>(count);
}
#endif
static void hex(uint64_t n) {
    const char *h = "0123456789abcdef";
    char s[19] = {'0', 'x'};
    for (unsigned i = 0; i < 16; ++i)
        s[2 + i] = h[(n >> (60 - i * 4)) & 15];
    s[18] = 0;
    bm_print(s);
}
[[noreturn]] static void stop(int code) {
    long r = bm_fs_flush();
    if (r < 0 && r != -19) {
        bm_print("FIRMWARE_STORAGE_ERROR ");
        hex(-r);
        bm_print("\n");
        if (!code)
            code = 74;
    }
    bm_print("MIMIR_FIRMWARE_EXIT ");
    hex(code);
    bm_print("\n");
    bm_arch_exit(code);
}
static uintptr_t heap = FsStart, app_brk = AppMin;
extern "C" void *bm_alloc(size_t n) {
    n = (n + 15) & ~size_t(15);
    if (n > FsEnd - FsStart || heap > FsEnd - n)
        return nullptr;
    void *p = (void *)heap;
    heap += n;
    memset(p, 0, n);
    return p;
}
static constexpr size_t MapPages = (MapEnd - MapStart) / 4096;
static uint64_t bits[(MapPages + 63) / 64];
static void mark(size_t first, size_t pages, bool used) {
    for (size_t i = first; i < first + pages; ++i) {
        uint64_t b = 1ull << (i % 64);
        if (used)
            bits[i / 64] |= b;
        else
            bits[i / 64] &= ~b;
    }
}
static uintptr_t allocate(size_t n, uintptr_t hint, bool fixed) {
    size_t pages = (n + 4095) / 4096;
    if (!pages || pages > MapPages)
        return 0;
    if (fixed) {
        if (hint < MapStart || hint % 4096 || hint > MapEnd - pages * 4096)
            return 0;
        mark((hint - MapStart) / 4096, pages, true);
        return hint;
    }
    size_t run = 0;
    for (size_t i = 0; i < MapPages; ++i) {
        if ((bits[i / 64] >> (i % 64)) & 1)
            run = 0;
        else if (++run == pages) {
            size_t first = i + 1 - pages;
            mark(first, pages, true);
            return MapStart + first * 4096;
        }
    }
    return 0;
}
static long release(uintptr_t a, size_t n) {
    if (a % 4096 || a < MapStart || a > MapEnd || n > MapEnd - a)
        return -22;
    mark((a - MapStart) / 4096, (n + 4095) / 4096, false);
    return 0;
}
static uint64_t rng = 0x51f3458abc03291bull;
static uint64_t random_value() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    return rng ^= rng << 17;
}
struct Time {
    long sec, nsec;
};
// Architecture-independent service numbers use x86_64 numbering internally;
// only the boundary below accepts the target libc's asm-generic Linux ABI.
static long dispatch(long n, long a, long b, long c, long d, long e, long f) {
#if BM_ENABLE_NETWORK
    bm_net_poll();
#endif
    switch (n) {
    case 0:
        if (a == 0) {
            if (c < 0)
                return -22;
#if BM_ENABLE_CONSOLE
            return console_read((void *)b, c);
#else
            return 0;
#endif
        }
        break;
    case 1:
    case 20:
        if (a == 1 || a == 2) {
            if (c < 0 || (n == 20 && c > 1024))
                return -22;
            if (n == 1) {
                console_write(nullptr, (const char *)b, c);
                return c;
            }
            struct Io {
                const char *p;
                size_t n;
            };
            long total = 0;
            auto v = (const Io *)b;
            for (long i = 0; i < c; ++i) {
                console_write(nullptr, v[i].p, v[i].n);
                total += v[i].n;
            }
            return total;
        }
        break;
    case 9: {
        size_t len = (b + 4095) & ~size_t(4095);
        uintptr_t p = allocate(len, a, d & 0x10);
        if (!p)
            return -12;
        memset((void *)p, 0, len);
        if (e >= 0 && !(d & 0x20)) {
            long r = bm_fs_call(17, e, p, b, f, 0, 0);
            if (r < 0) {
                release(p, len);
                return r;
            }
        }
        return p;
    }
    case 10:
    case 28:
    case 149:
    case 150:
    case 221:
        return 0;
    case 11:
        return release(a, b);
    case 12:
        if (!a)
            return app_brk;
        if ((uintptr_t)a >= app_brk && (uintptr_t)a < AppMax) {
            memset((void *)app_brk, 0, a - app_brk);
            app_brk = a;
        }
        return app_brk;
    case 13:
    case 14:
    case 15:
    case 24:
    case 131:
    case 160:
    case 234:
    case 273:
    case 324:
        return 0;
    case 16:
        return -25;
    case 17:
    case 18:
        return bm_fs_call(n, a, b, c, d, e, f);
    case 25: {
        if (c <= b) {
            if (c < b)
                release(a + ((c + 4095) & ~4095L), b - ((c + 4095) & ~4095L));
            return a;
        }
        if (!(d & 1))
            return -12;
        uintptr_t p = allocate(c, e, d & 2);
        if (!p)
            return -12;
        memcpy((void *)p, (void *)a, b);
        memset((void *)(p + b), 0, c - b);
        release(a, b);
        return p;
    }
    case 35:
    case 230: {
        const auto t = (const Time *)(n == 35 ? a : c);
        uint64_t until = bm_arch_now_ns() + uint64_t(t->sec) * 1000000000 + t->nsec;
        if (n == 230 && (b & 1))
            until = uint64_t(t->sec) * 1000000000 + t->nsec;
        while (bm_arch_now_ns() < until) {
#if BM_ENABLE_NETWORK
            bm_net_poll();
#endif
            asm volatile("" ::: "memory");
        }
        return 0;
    }
    case 39:
    case 186:
    case 218:
        return 1;
    case 60:
    case 231:
        stop(a);
    case 63: {
        char *p = (char *)a;
        memset(p, 0, 390);
        const char *fields[] = {"MimirBareMetal",        "mimir",  "0.1",
                                "Mimir native firmware", Platform, "local"};
        for (unsigned i = 0; i < 6; ++i)
            memcpy(p + 65 * i, fields[i], strlen(fields[i]));
        return 0;
    }
    case 96: {
        auto tv = (long *)a;
        if (tv) {
            uint64_t ns = bm_arch_now_ns();
            tv[0] = 1797000000 + ns / 1000000000;
            tv[1] = ns % 1000000000 / 1000;
        }
        return 0;
    }
    case 97:
    case 302: {
        auto r = (long *)(n == 97 ? b : d);
        long resource = n == 97 ? a : b;
        if (r)
            r[0] = r[1] = resource == 3   ? 8 * 1024 * 1024
                          : resource == 7 ? 512
                          : resource == 9 ? RamBytes
                                          : 0x7fffffffffffffffL;
        return 0;
    }
    case 98:
        memset((void *)b, 0, 144);
        return 0;
    case 99: {
        auto p = (uint64_t *)a;
        memset(p, 0, 112);
        p[0] = bm_arch_now_ns() / 1000000000;
        p[4] = RamBytes;
        p[5] = RamBytes / 2;
        *(uint32_t *)((char *)p + 104) = 1;
        return 0;
    }
    case 100:
    case 102:
    case 104:
    case 107:
    case 108:
    case 110:
        return 0;
    case 158:
        bm_arch_set_tls(b);
        return 0;
    case 202:
        return (b & 127) == 0 ? -11 : 0;
    case 204:
        if (b < 8)
            return -22;
        memset((void *)c, 0, b);
        *(uint64_t *)c = 1;
        return 8;
    case 228: {
        auto t = (Time *)b;
        uint64_t ns = bm_arch_now_ns();
        t->sec = ns / 1000000000 + (a == 0 ? 1797000000 : 0);
        t->nsec = ns % 1000000000;
        return 0;
    }
    case 229:
        if (b) {
            auto t = (Time *)b;
            t->sec = 0;
            t->nsec = 1;
        }
        return 0;
    case 309:
        if (a)
            *(unsigned *)a = 0;
        if (b)
            *(unsigned *)b = 0;
        return 0;
    case 318: {
        auto p = (unsigned char *)a;
        for (long i = 0; i < b; ++i)
            p[i] = random_value();
        return b;
    }
    case 334:
        return -38;
    }
    long r = bm_fs_call(n, a, b, c, d, e, f);
    if (r != -38)
        return r;
    bm_print("[firmware] unsupported syscall ");
    hex(n);
    bm_print("\n");
    return -38;
}
// x86 stat144 -> asm-generic stat128 (AArch64 and RV64): mode/nlink move.
static long native_stat(long call, long a, long b, long c, long d) {
    alignas(8) unsigned char old[144], native[128];
    long r = call == 80 ? bm_fs_call(5, a, (long)old, 0, 0, 0, 0)
                        : bm_fs_call(262, a, b, (long)old, d, 0, 0);
    if (r < 0)
        return r;
    memset(native, 0, 128);
    memcpy(native, old, 16);
    memcpy(native + 16, old + 24, 4);
    uint32_t links = *(uint64_t *)(old + 16);
    memcpy(native + 20, &links, 4);
    memcpy(native + 24, old + 28, 8);
    memcpy(native + 32, old + 40, 8);
    memcpy(native + 48, old + 48, 8);
    uint32_t blksize = *(uint64_t *)(old + 56);
    memcpy(native + 56, &blksize, 4);
    memcpy(native + 64, old + 64, 56);
    memcpy((void *)(call == 80 ? b : c), native, 128);
    return 0;
}
extern "C" long bm_syscall_native(long n, long a, long b, long c, long d, long e, long f) {
    if (n == 79 || n == 80)
        return native_stat(n, a, b, c, d);
#if defined(BM_ARCH_AARCH64)
    if (n == 56) {
        long flags = c;
        c &= ~(0x4000L | 0x8000L | 0x10000L);
        if (flags & 0x4000)
            c |= 0x10000;
        if (flags & 0x8000)
            c |= 0x20000;
        if (flags & 0x10000)
            c |= 0x4000;
    }
#endif
    switch (n) {
    case 17:
        n = 79;
        break;
    case 23:
        n = 32;
        break;
    case 24:
        n = 292;
        break;
    case 25:
        n = 72;
        break;
    case 29:
        n = 16;
        break;
    case 32:
        n = 73;
        break;
    case 34:
        n = 258;
        break;
    case 35:
        n = 263;
        break;
    case 38:
        n = 264;
        break;
    case 43:
        n = 137;
        break;
    case 44:
        n = 138;
        break;
    case 45:
        n = 76;
        break;
    case 46:
        n = 77;
        break;
    case 48:
        n = 269;
        break;
    case 49:
        n = 80;
        break;
    case 50:
        n = 81;
        break;
    case 52:
        n = 91;
        break;
    case 53:
        n = 268;
        break;
    case 54:
        n = 260;
        break;
    case 55:
        n = 93;
        break;
    case 56:
        n = 257;
        break;
    case 57:
        n = 3;
        break;
    case 61:
        n = 217;
        break;
    case 62:
        n = 8;
        break;
    case 63:
        n = 0;
        break;
    case 64:
        n = 1;
        break;
    case 65:
        n = 19;
        break;
    case 66:
        n = 20;
        break;
    case 67:
        n = 17;
        break;
    case 68:
        n = 18;
        break;
    case 78:
        n = 267;
        break;
    case 81:
        n = 162;
        break;
    case 82:
        n = 74;
        break;
    case 83:
        n = 75;
        break;
    case 88:
        n = 280;
        break;
    case 93:
        n = 60;
        break;
    case 94:
        n = 231;
        break;
    case 96:
        n = 218;
        break;
    case 98:
        n = 202;
        break;
    case 99:
        n = 273;
        break;
    case 101:
        n = 35;
        break;
    case 113:
        n = 228;
        break;
    case 114:
        n = 229;
        break;
    case 115:
        n = 230;
        break;
    case 123:
        n = 204;
        break;
    case 124:
        n = 24;
        break;
    case 131:
        n = 234;
        break;
    case 132:
        n = 131;
        break;
    case 134:
        n = 13;
        break;
    case 135:
        n = 14;
        break;
    case 139:
        n = 15;
        break;
    case 160:
        n = 63;
        break;
    case 163:
        n = 97;
        break;
    case 164:
        n = 160;
        break;
    case 165:
        n = 98;
        break;
    case 166:
        n = 95;
        break;
    case 167:
        return 0;
    case 168:
        n = 309;
        break;
    case 169:
        n = 96;
        break;
    case 172:
        n = 39;
        break;
    case 173:
        n = 110;
        break;
    case 174:
        n = 102;
        break;
    case 175:
        n = 107;
        break;
    case 176:
        n = 104;
        break;
    case 177:
        n = 108;
        break;
    case 178:
        n = 186;
        break;
    case 179:
        n = 99;
        break;
    case 214:
        n = 12;
        break;
    case 215:
        n = 11;
        break;
    case 216:
        n = 25;
        break;
    case 222:
        n = 9;
        break;
    case 223:
        n = 221;
        break;
    case 226:
        n = 10;
        break;
    case 233:
        n = 28;
        break;
    case 261:
        n = 302;
        break;
    case 276:
        n = 264;
        break;
    case 278:
        n = 318;
        break;
    case 291:
        n = 332;
        break;
    case 293:
    case 435:
        return -38;
    case 439:
        n = 439;
        break;
#if defined(BM_ARCH_RISCV64)
    case 258:
        return -38;
    case 259:
        asm volatile("fence.i" ::: "memory");
        return 0;
#endif
    default:
        bm_print("[firmware] unsupported native syscall ");
        hex(n);
        bm_print("\n");
        return -38;
    }
    return dispatch(n, a, b, c, d, e, f);
}
extern "C" long bm_dispatch_native(long n, long a, long b, long c, long d, long e, long f) {
    return bm_syscall_native(n, a, b, c, d, e, f);
}
extern "C" __attribute__((weak)) void bm_arch_sync_code(uint64_t, uint64_t) {}
extern "C" __attribute__((weak)) uint64_t bm_arch_hwcap() { return Hwcap; }
struct Elf {
    unsigned char ident[16];
    uint16_t type, machine;
    uint32_t version;
    uint64_t entry, phoff, shoff;
    uint32_t flags;
    uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
};
struct Phdr {
    uint32_t type, flags;
    uint64_t offset, vaddr, paddr, filesz, memsz, align;
};
static char command[4096] = "--lua /firmware/smoke.lua";
static uint32_t little32(const unsigned char *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static void archive_seed(const unsigned char *p, size_t len) {
    while (len >= 8) {
        uint32_t pn = little32(p), dn = little32(p + 4);
        p += 8;
        len -= 8;
        if (!pn || pn >= 1024 || uint64_t(pn) + dn > len)
            break;
        char path[1024];
        memcpy(path, p, pn);
        path[pn] = 0;
        bm_fs_seed(path, p + pn, dn);
        if (!memcmp(path, "/firmware/cmdline", 18) && dn < sizeof(command)) {
            memcpy(command, p + pn, dn);
            command[dn] = 0;
        }
        p += pn + dn;
        len -= pn + dn;
    }
}
extern "C" [[noreturn]] void bm_boot(const void *bytes, size_t size, const void *archive,
                                     size_t archive_size) {
    bm_arch_init();
    bm_print("MIMIR_FIRMWARE ");
    bm_print(Platform);
    bm_print("\n");
    bm_fs_initialize();
    archive_seed((const unsigned char *)archive, archive_size);
    bm_fs_mount_disk();
#if BM_ENABLE_NETWORK
    bm_print(bm_net_init() ? "[network] static driver ready\n"
                           : "[network] static driver unavailable; UART remains available\n");
#endif
#if BM_ENABLE_CONSOLE && BM_ENABLE_TUI
    if (!bm_console::boot_menu(
            console_io, command, sizeof command,
            "Firmware natif sans noyau Linux.\r\n"
            "Console UART interactive; calcul CPU natif et API Lua du framework.\r\n"
            "Stockage limite aux pilotes du BSP selectionne.\r\n"))
        stop(0);
#endif
    if (size < sizeof(Elf) || size > 0x10000000)
        stop(125);
    memmove((void *)Scratch, bytes, size);
    auto image = (const unsigned char *)Scratch;
    auto eh = (const Elf *)image;
    if (memcmp(eh->ident, "\177ELF\2\1", 6) || eh->machine != Machine || eh->type != 2 ||
        eh->phoff + uint64_t(eh->phnum) * eh->phentsize > size)
        stop(125);
    uintptr_t high = 0;
    uint64_t phdr = 0;
    for (unsigned i = 0; i < eh->phnum; ++i) {
        auto ph = (const Phdr *)(image + eh->phoff + i * eh->phentsize);
        if (ph->type == 6)
            phdr = ph->vaddr;
        if (ph->type != 1)
            continue;
        if (ph->vaddr < AppMin || ph->vaddr > AppMax || ph->memsz > AppMax - ph->vaddr ||
            ph->offset > size || ph->filesz > size - ph->offset || ph->filesz > ph->memsz)
            stop(125);
        memcpy((void *)ph->vaddr, image + ph->offset, ph->filesz);
        memset((void *)(ph->vaddr + ph->filesz), 0, ph->memsz - ph->filesz);
        if (ph->flags & 1)
            bm_arch_sync_code(ph->vaddr, ph->memsz);
        if (ph->vaddr + ph->memsz > high)
            high = ph->vaddr + ph->memsz;
        if (ph->offset == 0 && !phdr)
            phdr = ph->vaddr + eh->phoff;
    }
    app_brk = (high + 4095) & ~uintptr_t(4095);
    uintptr_t sp = StackTop;
    auto string = [&](const char *s) {
        size_t n = strlen(s) + 1;
        sp -= n;
        memcpy((void *)sp, s, n);
        return uint64_t(sp);
    };
    uint64_t av[96];
    unsigned ac = 0;
    av[ac++] = string("/mimir/mimir");
    char *cursor = command;
    while (*cursor && ac < 95) {
        while (*cursor == ' ')
            ++cursor;
        if (!*cursor)
            break;
        char *start = cursor;
        while (*cursor && *cursor != ' ')
            ++cursor;
        if (*cursor)
            *cursor++ = 0;
        if (ac == 1 && start[0] != '-')
            continue;
        av[ac++] = string(start);
    }
    const char *env[] = {"HOME=/mimir",
                         "TMPDIR=/tmp",
                         "OMP_NUM_THREADS=1",
                         "MIMIR_RUNTIME_AUTOTUNE=0",
                         BM_DRIVER_VULKAN ? "MIMIR_DISABLE_VULKAN=0" : "MIMIR_DISABLE_VULKAN=1",
                         BM_DRIVER_OPENCL ? "MIMIR_DISABLE_OPENCL=0" : "MIMIR_DISABLE_OPENCL=1",
                         BM_DRIVER_CUDA ? "MIMIR_DISABLE_CUDA=0" : "MIMIR_DISABLE_CUDA=1",
                         BM_DRIVER_ROCM ? "MIMIR_DISABLE_ROCM=0" : "MIMIR_DISABLE_ROCM=1",
                         "LC_ALL=C",
                         "MIMIR_BAREMETAL=1",
                         nullptr};
    uint64_t ev[16];
    unsigned ec = 0;
    while (env[ec]) {
        ev[ec] = string(env[ec]);
        ++ec;
    }
    sp -= 16;
    uint64_t random = sp;
    *(uint64_t *)sp = random_value();
    *(uint64_t *)(sp + 8) = random_value();
    uint64_t platform = string(Platform);
    sp &= ~uintptr_t(15);
    struct Aux {
        uint64_t key, value;
    };
    Aux aux[] = {{3, phdr},      {4, eh->phentsize},
                 {5, eh->phnum}, {6, 4096},
                 {7, 0},         {9, eh->entry},
                 {11, 0},        {12, 0},
                 {13, 0},        {14, 0},
                 {15, platform}, {16, bm_arch_hwcap()},
                 {17, 100},      {23, 0},
                 {25, random},   {26, 0},
                 {31, av[0]},    {0, 0}};
    size_t words = 1 + ac + 1 + ec + 1 + sizeof(aux) / 8;
    sp = (sp - words * 8) & ~uintptr_t(15);
    auto stack = (uint64_t *)sp;
    *stack++ = ac;
    for (unsigned i = 0; i < ac; ++i)
        *stack++ = av[i];
    *stack++ = 0;
    for (unsigned i = 0; i < ec; ++i)
        *stack++ = ev[i];
    *stack++ = 0;
    for (auto q : aux) {
        *stack++ = q.key;
        *stack++ = q.value;
    }
    bm_print("MIMIR_FIRMWARE_PAYLOAD entry=");
    hex(eh->entry);
    bm_print("\n");
    bm_arch_enter(eh->entry, sp);
}
