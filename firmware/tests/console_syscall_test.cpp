// Run the actual architecture-neutral Linux read ABI with scripted transports.
// BM_ENABLE_NETWORK uses only an ABI fake, not hardware or packet validation.
#define BM_ARCH_AARCH64 1
#define BM_ENABLE_CONSOLE 1
#include "../runtime/common.cpp"

static const char *input = "abc\r\nxyz\n\4";
static size_t input_position = 0;
static char output[4096];
static size_t output_size = 0;
static uint64_t clock_ticks = 0;
#if BM_ENABLE_NETWORK
static const char *network_input = "";
static size_t network_position = 0;
static char network_output[4096];
static size_t network_output_size = 0;
static unsigned network_polls = 0, network_reads = 0;
extern "C" bool bm_net_init() { return true; }
extern "C" bool bm_net_ready() { return true; }
extern "C" void bm_net_poll() { ++network_polls; }
extern "C" long bm_net_read(void *bytes, size_t count) {
    ++network_reads;
    if (!count)
        return 0;
    if (!network_input[network_position])
        return -11;
    size_t read = 0;
    while (read < count && network_input[network_position])
        static_cast<unsigned char *>(bytes)[read++] = network_input[network_position++];
    return static_cast<long>(read);
}
extern "C" void bm_net_write(const char *data, size_t count) {
    for (size_t i = 0; i < count && network_output_size < sizeof network_output; ++i)
        network_output[network_output_size++] = data[i];
}
#endif
extern "C" int bm_arch_read_char() {
    // Real UART drivers use -1 for no byte; Ctrl-D is canonical console EOF.
    return input[input_position] ? static_cast<unsigned char>(input[input_position++]) : -1;
}
extern "C" void bm_arch_write(const char *data, size_t count) {
    for (size_t i = 0; i < count && output_size < sizeof output; ++i)
        output[output_size++] = data[i];
}
extern "C" void bm_arch_init() {}
extern "C" uint64_t bm_arch_now_ns() { return clock_ticks++; }
extern "C" void bm_arch_set_tls(uint64_t) {}
extern "C" [[noreturn]] void bm_arch_exit(int) { __builtin_trap(); }
extern "C" [[noreturn]] void bm_arch_enter(uint64_t, uint64_t) { __builtin_trap(); }
extern "C" void bm_fs_initialize() {}
extern "C" void bm_fs_seed(const char *, const void *, size_t) {}
extern "C" void bm_fs_mount_disk() {}
extern "C" long bm_fs_flush() { return 0; }
extern "C" long bm_fs_call(long, long, long, long, long, long, long) { return -38; }

int main() {
    char bytes[8]{};
    if (bm_syscall_native(63, 0, (long)bytes, 0, 0, 0, 0) != 0 || input_position != 0)
        return 1;
    if (bm_syscall_native(63, 0, (long)bytes, 2, 0, 0, 0) != 2 || bytes[0] != 'a' ||
        bytes[1] != 'b')
        return 2;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 2 || bytes[0] != 'c' ||
        bytes[1] != '\n')
        return 3;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 4 || memcmp(bytes, "xyz\n", 4))
        return 4;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 0)
        return 5;
    input = "\4";
    input_position = 0;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 0)
        return 6;
    size_t before = output_size;
    if (bm_syscall_native(64, 1, (long)"native", 6, 0, 0, 0) != 6 || output_size != before + 6 ||
        memcmp(output + before, "native", 6))
        return 7;
#if BM_ENABLE_NETWORK
    unsigned polled = network_polls;
    if (bm_syscall_native(178, 0, 0, 0, 0, 0, 0) != 1 || network_polls != polled + 1)
        return 8;
    input = "uart\n";
    input_position = 0;
    network_input = "net\r\nnext\n\4";
    network_position = 0;
    unsigned reads = network_reads;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 5 || memcmp(bytes, "uart\n", 5) ||
        network_position || network_reads != reads)
        return 9;
    if (bm_syscall_native(63, 0, (long)bytes, 2, 0, 0, 0) != 2 || memcmp(bytes, "ne", 2))
        return 10;
    size_t received = network_position;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 2 || memcmp(bytes, "t\n", 2) ||
        network_position != received)
        return 11;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 5 || memcmp(bytes, "next\n", 5))
        return 12;
    if (bm_syscall_native(63, 0, (long)bytes, 8, 0, 0, 0) != 0)
        return 13;
    struct Vector {
        const char *data;
        size_t length;
    } vectors[] = {{"write", 5}, {"v", 1}};
    if (bm_syscall_native(66, 2, (long)vectors, 2, 0, 0, 0) != 6)
        return 14;
    bm_print("runtime ABI mirror");
    if (network_output_size != output_size || memcmp(network_output, output, output_size))
        return 15;
    Time duration{0, 5};
    polled = network_polls;
    if (bm_syscall_native(101, (long)&duration, 0, 0, 0, 0, 0) || network_polls <= polled + 1)
        return 16;
#endif
    return 0;
}
