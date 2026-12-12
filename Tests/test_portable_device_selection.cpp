#include "runtimes/portable/DeviceSelection.hpp"
#include <iostream>
#include <stdexcept>
using namespace PortableStaging;
static void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
int main() {
    try {
        // A CPU platform preceding two GPU platforms must not become default.
        const std::vector<DeviceCandidate> mixed{
            {false, true}, {true, true}, {true, true}, {false, true}};
        check(selectDevice(mixed, 0) == 1 && selectDevice(mixed, 1) == 2 &&
                  selectDevice(mixed, 2) == 0 && selectDevice(mixed, 3) == 3,
              "inconsistent stable GPU-first indices");
        check(!selectDevice(mixed, -1) && !selectDevice(mixed, 4),
              "invalid explicit index changed device");
        check(selectDevice(mixed, 1, true) == 2 && !selectDevice(mixed, 2, true),
              "optimizer remapped selected device");
        // Software-only tests still work at the Device API; Model owns opt-in.
        check(selectDevice({{false, true}}, 0) == 0 && !selectDevice({{false, true}}, 0, true),
              "software validation policy changed");
        // Vulkan devices without a compute queue do not consume an index.
        check(selectDevice({{true, false}, {false, true}, {true, true}}, 0) == 2 &&
                  selectDevice({{true, false}, {false, true}, {true, true}}, 1) == 1,
              "unusable device consumed an index");
        std::cout
            << "PORTABLE_DEVICE_SELECTION_OK stable GPU-first, explicit indices, optimizer and software policies\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
