// Native reference benchmark. It only hashes owned memory and changes its own
// MIMIR_CPU_SHA environment; no CPU frequency, MSR, or system tuning is applied.
#include "Sha256.hpp"
#include "Sha256Acceleration.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
static volatile unsigned char sink = 0;
static void backend(const char *value) {
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_SHA", value);
#else
    setenv("MIMIR_CPU_SHA", value, 1);
#endif
}
int main() {
    const bool available = Mimir::Sha256Acceleration::available();
    std::cout << "{\"sha_available\":" << (available ? "true" : "false")
              << ",\"trials\":7,\"rows\":[";
    bool comma = false;
    for (std::size_t bytes :
         {std::size_t(64), std::size_t(4096), std::size_t(1048576), std::size_t(16777216)}) {
        std::vector<unsigned char> input(bytes);
        for (std::size_t i = 0; i < bytes; ++i)
            input[i] = static_cast<unsigned char>((i * 31 + 7) % 251);
        const int repetitions = int(std::max(std::size_t(1), std::size_t(4 * 1024 * 1024) / bytes));
        backend("scalar");
        const auto expected = sha256(input.data(), input.size());
        std::vector<double> scalar, hardware;
        auto run = [&](const char *mode) {
            backend(mode);
            if (sha256(input.data(), input.size()) != expected)
                std::abort();
            auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repetitions; ++r) {
                auto h = sha256(input.data(), input.size());
                sink = static_cast<unsigned char>(h[0]);
            }
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                             start)
                       .count() /
                   repetitions;
        };
        for (int trial = 0; trial < 7; ++trial) {
            if (trial % 2 && available) {
                hardware.push_back(run("sha"));
                scalar.push_back(run("scalar"));
            } else {
                scalar.push_back(run("scalar"));
                if (available)
                    hardware.push_back(run("sha"));
            }
        }
        std::sort(scalar.begin(), scalar.end());
        std::sort(hardware.begin(), hardware.end());
        if (comma)
            std::cout << ',';
        comma = true;
        std::cout << "{\"bytes\":" << bytes << ",\"repetitions\":" << repetitions
                  << ",\"scalar_median_us\":" << scalar[3];
        if (available)
            std::cout << ",\"sha_median_us\":" << hardware[3]
                      << ",\"scalar_over_sha\":" << scalar[3] / hardware[3];
        std::cout << '}';
    }
    std::cout << "],\"verified_identical\":true}\n";
}
