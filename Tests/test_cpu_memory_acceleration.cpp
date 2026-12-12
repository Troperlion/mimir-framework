#include "runtimes/cpu/CpuMemory.hpp"
#include <vector>
#include <iostream>
#include <stdexcept>
static void check(bool b, const char *why) {
    if (!b)
        throw std::runtime_error(why);
}
static void env(const char *key, const char *value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}
int main() {
    try {
        const bool clzero = Mimir::CpuHardware::capabilities().clzero &&
                            Mimir::CpuHardware::capabilities().cache_line_bytes == 64;
        for (const char *mode : {"auto", "libc", "clzero"}) {
            if (std::string(mode) == "clzero" && !clzero)
                continue;
            env("MIMIR_CPU_ZERO", mode);
            for (size_t offset : {size_t(0), size_t(1), size_t(3), size_t(63)})
                for (size_t n : {size_t(0), size_t(1), size_t(63), size_t(64), size_t(65),
                                 size_t(127), size_t(1024 * 1024 + 3)}) {
                    std::vector<unsigned char> data(n + offset + 128, 0x5a);
                    Mimir::CpuMemory::zero(data.data() + offset, n);
                    for (size_t i = 0; i < data.size(); ++i)
                        check(data[i] == (i >= offset && i < offset + n ? 0 : 0x5a),
                              "CPU zero modified neighboring bytes or missed tail");
                }
        }
        env("MIMIR_CPU_ZERO", "bad");
        bool rejected = false;
        try {
            Mimir::CpuMemory::zero(nullptr, 0);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "invalid zero mode accepted");
        env("MIMIR_CPU_ZERO", "auto");
        std::vector<unsigned char> big(8 * 1024 * 1024 + 128, 0x43);
        env("MIMIR_CPU_HUGEPAGES", "off");
        check(!Mimir::CpuMemory::advise(big.data(), big.size()), "off advice enabled");
        env("MIMIR_CPU_HUGEPAGES", "advise");
        Mimir::CpuMemory::advise(big.data() + 3, big.size() - 6);
        for (auto b : big)
            check(b == 0x43, "hugepage hint modified data");
        env("MIMIR_CPU_HUGEPAGES", "bad");
        rejected = false;
        try {
            Mimir::CpuMemory::validatePolicies();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "invalid THP mode accepted");
        env("MIMIR_CPU_HUGEPAGES", "auto");
        const auto &f = Mimir::CpuHardware::capabilities();
        if (!f.amx_tile)
            check(!Mimir::CpuHardware::requestAmxPermission(),
                  "AMX permission granted without hardware");
        std::cout << "CPU_MEMORY_ACCEL_OK clzero=" << clzero
                  << " hint_calls=" << Mimir::CpuMemory::advice_calls
                  << " accepted_bytes=" << Mimir::CpuMemory::advised_bytes << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
