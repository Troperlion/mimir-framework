// Real libc/syscall checkpoint probe shared by the ARM and RISC-V firmware tests.
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

int main() {
    const char *directory = "/mimir/probe";
    const char *weights = "/mimir/probe/weights.bin";
    const char *temporary = "/mimir/probe/latest.writing";
    const char *latest = "/mimir/probe/latest.json";
    const char manifest[] = "{\"step\":7,\"optimizer\":\"adam\"}\n";
    constexpr unsigned size = 32768;
    unsigned char data[512];
    const bool restored = access(latest, F_OK) == 0;
    if (!restored) {
        if (mkdir("/mimir", 0755) && access("/mimir", F_OK))
            return 1;
        if (mkdir(directory, 0755) && access(directory, F_OK))
            return 2;
        int fd = open(weights, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0)
            return 3;
        for (unsigned offset = 0; offset < size; offset += sizeof data) {
            for (unsigned j = 0; j < sizeof data; ++j)
                data[j] = (offset + j) * 17 + 91;
            if (write(fd, data, sizeof data) != sizeof data)
                return 4;
        }
        if (fsync(fd) || close(fd))
            return 5;
        fd = open(temporary, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0)
            return 6;
        if (write(fd, manifest, sizeof manifest - 1) != sizeof manifest - 1 || close(fd))
            return 7;
        if (rename(temporary, latest))
            return 8;
        puts("MIMIR_FIRMWARE_STORAGE_FIRST_OK atomic_latest bytes=32768");
    } else {
        struct stat st{};
        if (stat(weights, &st) || st.st_size != size)
            return 9;
        int fd = open(weights, O_RDONLY);
        if (fd < 0)
            return 10;
        for (unsigned offset = 0; offset < size; offset += sizeof data) {
            if (read(fd, data, sizeof data) != sizeof data)
                return 11;
            for (unsigned j = 0; j < sizeof data; ++j)
                if (data[j] != (unsigned char)((offset + j) * 17 + 91))
                    return 12;
        }
        if (close(fd))
            return 13;
        fd = open(latest, O_RDONLY);
        if (fd < 0)
            return 14;
        char actual[sizeof manifest]{};
        if (read(fd, actual, sizeof manifest - 1) != sizeof manifest - 1 ||
            strcmp(actual, manifest) || close(fd))
            return 15;
        puts("MIMIR_FIRMWARE_STORAGE_RESTART_OK exact_data atomic_latest bytes=32768");
    }
    fflush(stdout);
    return 0;
}
