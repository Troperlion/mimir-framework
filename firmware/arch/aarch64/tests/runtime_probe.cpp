#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
thread_local unsigned localValue = 17;
int main() {
    namespace fs = std::filesystem;
    localValue = 31;
    fs::create_directories("/tmp/arm-probe/sub");
    std::vector<float> values(4096);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = std::fma(float(i), .25f, 1.5f);
    {
        std::ofstream f("/tmp/arm-probe/sub/data", std::ios::binary);
        f.write(reinterpret_cast<const char *>(values.data()), values.size() * 4);
        if (!f)
            return 1;
    }
    fs::rename("/tmp/arm-probe/sub/data", "/tmp/arm-probe/sub/checkpoint");
    if (fs::file_size("/tmp/arm-probe/sub/checkpoint") != values.size() * 4)
        return 2;
    std::vector<float> loaded(4096);
    {
        std::ifstream f("/tmp/arm-probe/sub/checkpoint", std::ios::binary);
        f.read(reinterpret_cast<char *>(loaded.data()), loaded.size() * 4);
        if (!f)
            return 3;
    }
    if (values != loaded)
        return 4;
    for (int i = 0; i < 100; ++i) {
        std::ofstream f("/tmp/arm-probe/sub/item" + std::to_string(i));
        f << i;
    }
    unsigned count = 0;
    for (auto &file : fs::directory_iterator("/tmp/arm-probe/sub")) {
        ++count;
        fs::remove(file.path());
    }
    if (count != 101 || !fs::remove("/tmp/arm-probe/sub"))
        return 5;
    for (unsigned i = 0; i < 1000; ++i) {
        void *p =
            mmap(nullptr, 1024 * 1024, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            return 6;
        ((uint64_t *)p)[7] = i;
        if (munmap(p, 1024 * 1024))
            return 7;
    }
    timespec a{}, b{};
    clock_gettime(CLOCK_MONOTONIC, &a);
    timespec delay{0, 100000};
    nanosleep(&delay, nullptr);
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (b.tv_sec < a.tv_sec || (b.tv_sec == a.tv_sec && b.tv_nsec < a.tv_nsec))
        return 8;
    if (localValue != 31)
        return 9;
    double actual;
    asm volatile("fmov d8,#2.0\nmov x8,#172\nsvc #0\nfmov %d0,d8"
                 : "=w"(actual)::"x0", "x8", "d8", "memory");
    if (actual != 2.0)
        return 10;
    printf(
        "AARCH64_NATIVE_CXX_RUNTIME_OK TLS FMA file_stat128 checkpoint_exact getdents_delete101 mmap_reuse1000 monotonic_clock SIMD_preserved\n");
    return 0;
}
