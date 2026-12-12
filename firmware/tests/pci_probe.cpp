#include "../runtime/pci.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
namespace {
using Key = uint32_t;
struct Config {
    std::map<Key, uint32_t> words;
    std::vector<Key> reads;
};
Key key(unsigned bus, unsigned slot, unsigned function, unsigned offset) {
    return bus << 16 | slot << 11 | function << 8 | offset;
}
uint32_t read(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset, void *context) {
    auto &config = *static_cast<Config *>(context);
    Key address = key(bus, slot, function, offset);
    config.reads.push_back(address);
    auto found = config.words.find(address);
    return found == config.words.end() ? 0xffffffff : found->second;
}
void device(Config &config, unsigned bus, unsigned slot, unsigned function, uint16_t vendor,
            uint16_t identity, uint8_t class_code, uint8_t subclass, uint8_t header) {
    config.words[key(bus, slot, function, 0)] = uint32_t(identity) << 16 | vendor;
    config.words[key(bus, slot, function, 8)] =
        uint32_t(class_code) << 24 | uint32_t(subclass) << 16 | 0x0102;
    config.words[key(bus, slot, function, 0x0c)] = uint32_t(header) << 16;
    for (unsigned index = 0; index < 6; ++index)
        config.words[key(bus, slot, function, 0x10 + index * 4)] = 0xd0000000 + index * 0x1000;
}
bool collect(const bm_pci::Device &device, void *context) {
    static_cast<std::vector<bm_pci::Device> *>(context)->push_back(device);
    return true;
}
std::string report;
void write(const char *bytes, size_t count) { report.append(bytes, count); }
}
int main() {
    Config config;
    device(config, 0, 2, 0, 0x1002, 0x15dd, 3, 0, 0x80);
    device(config, 0, 2, 1, 0x1002, 0x15de, 4, 3, 0);
    device(config, 7, 3, 0, 0x8086, 0x100e, 2, 0, 0);
    device(config, 255, 31, 0, 0x1234, 0x5678, 1, 6, 0);
    device(config, 3, 0, 0, 0x8086, 0x244e, 6, 4, 1);
    config.words[key(1, 0, 0, 0)] = 0;
    config.words[key(1, 1, 0, 0)] = 0x1234ffff;
    // Ghost function in a slot whose function 0 is single-function.
    device(config, 7, 3, 1, 0x8086, 0x9999, 2, 0, 0);
    std::vector<bm_pci::Device> observed;
    auto inventory = bm_pci::enumerate(read, &config, collect, &observed);
    assert(inventory.devices == 5 && inventory.display == 1 && inventory.network == 1 &&
           inventory.storage == 1);
    assert(observed.size() == 5 && observed.front().vendor == 0x1002);
    const auto &gpu = observed.front();
    assert(gpu.bus == 0 && gpu.slot == 2 && gpu.function == 0);
    assert(gpu.revision == 2 && gpu.programming_interface == 1 && gpu.bars[5] == 0xd0005000);
    for (const auto &entry : observed)
        if (entry.class_code == 6) {
            assert(entry.bars[1] == 0xd0001000 && entry.bars[2] == 0 && entry.bars[5] == 0);
        }
    for (Key address : config.reads) {
        assert(address != key(7, 3, 1, 0));
        assert(address != key(1, 0, 0, 8) && address != key(1, 1, 0, 8));
        assert(address != key(3, 0, 0, 0x18));
    }
    bm_pci::Device found{};
    assert(bm_pci::find(0x8086, 0x100e, found, read, &config));
    assert(found.bus == 7 && found.slot == 3 && found.function == 0);
    assert(!bm_pci::find(0x10de, 0x1234, found, read, &config));
    assert(bm_pci::report(write, read, &config).devices == inventory.devices);
    assert(report.find("display 00:02.0 vendor=1002 device=15dd class=0300 interface=01\n") !=
           std::string::npos);
    assert(report.find("network 07:03.0 vendor=8086 device=100e class=0200") != std::string::npos);
    assert(report.find("total=5 display=1 network=1 storage=1\n") != std::string::npos);
    assert(bm_pci::enumerate(nullptr, nullptr).devices == 0);
    Config empty;
    assert(bm_pci::enumerate(read, &empty).devices == 0);
    unsigned calls = 0;
    auto stop = [](const bm_pci::Device &, void *context) {
        ++*static_cast<unsigned *>(context);
        return false;
    };
    assert(bm_pci::enumerate(read, &config, stop, &calls).devices == 1 && calls == 1);
    std::puts(
        "MIMIR_PCI_INVENTORY_OK multifunction buses255 raw_bars bridge_bound absent_vendor no_config_writes");
}
