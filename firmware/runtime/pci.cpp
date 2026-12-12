#include "pci.hpp"

namespace bm_pci {
namespace {
bool present(uint32_t identity) {
    const uint16_t vendor = static_cast<uint16_t>(identity);
    return vendor != 0xffff && vendor != 0;
}
Device read_device(ReadConfig reader, void *context, uint8_t bus, uint8_t slot, uint8_t function,
                   uint32_t identity) {
    Device result{};
    result.bus = bus;
    result.slot = slot;
    result.function = function;
    result.vendor = static_cast<uint16_t>(identity);
    result.device = static_cast<uint16_t>(identity >> 16);
    uint32_t value = reader(bus, slot, function, 0x08, context);
    result.revision = value;
    result.programming_interface = value >> 8;
    result.subclass = value >> 16;
    result.class_code = value >> 24;
    result.header_type = reader(bus, slot, function, 0x0c, context) >> 16;
    // Bridges have two BARs; their following registers are not device BARs.
    unsigned bars = (result.header_type & 0x7f) == 0 ? 6 : (result.header_type & 0x7f) == 1 ? 2 : 0;
    for (unsigned index = 0; index < bars; ++index)
        result.bars[index] = reader(bus, slot, function, 0x10 + index * 4, context);
    return result;
}
void count(Inventory &inventory, const Device &device) {
    ++inventory.devices;
    if (device.class_code == 3)
        ++inventory.display;
    if (device.class_code == 2)
        ++inventory.network;
    if (device.class_code == 1)
        ++inventory.storage;
}
struct Search {
    uint16_t vendor, device;
    Device *result;
    bool found;
};
bool search(const Device &device, void *context) {
    auto &request = *static_cast<Search *>(context);
    if (device.vendor != request.vendor || device.device != request.device)
        return true;
    *request.result = device;
    request.found = true;
    return false;
}
struct Line {
    char bytes[128]{};
    size_t size = 0;
    void text(const char *value) {
        while (*value && size < sizeof(bytes))
            bytes[size++] = *value++;
    }
    void hex(uint32_t value, unsigned digits) {
        const char alphabet[] = "0123456789abcdef";
        for (unsigned shift = digits * 4; shift; shift -= 4)
            if (size < sizeof(bytes))
                bytes[size++] = alphabet[(value >> (shift - 4)) & 15];
    }
    void decimal(uint32_t value) {
        char reverse[10];
        unsigned length = 0;
        do {
            reverse[length++] = '0' + value % 10;
            value /= 10;
        } while (value);
        while (length && size < sizeof(bytes))
            bytes[size++] = reverse[--length];
    }
};
bool describe(const Device &device, void *context) {
    Writer writer = *static_cast<Writer *>(context);
    Line line;
    line.text("[baremetal/pci] ");
    line.text(device.class_code == 3   ? "display "
              : device.class_code == 2 ? "network "
              : device.class_code == 1 ? "storage "
                                       : "device ");
    line.hex(device.bus, 2);
    line.text(":");
    line.hex(device.slot, 2);
    line.text(".");
    line.hex(device.function, 1);
    line.text(" vendor=");
    line.hex(device.vendor, 4);
    line.text(" device=");
    line.hex(device.device, 4);
    line.text(" class=");
    line.hex(device.class_code, 2);
    line.hex(device.subclass, 2);
    line.text(" interface=");
    line.hex(device.programming_interface, 2);
    line.text("\n");
    writer(line.bytes, line.size);
    return true;
}
}
uint32_t read32(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset, void *) {
#if defined(__x86_64__) || defined(__i386__)
    if (slot >= 32 || function >= 8 || (offset & 3))
        return 0xffffffff;
    const uint32_t address =
        0x80000000u | uint32_t(bus) << 16 | uint32_t(slot) << 11 | uint32_t(function) << 8 | offset;
    asm volatile("outl %0,%1" ::"a"(address), "Nd"(uint16_t(0xcf8)) : "memory");
    uint32_t result;
    asm volatile("inl %1,%0" : "=a"(result) : "Nd"(uint16_t(0xcfc)) : "memory");
    return result;
#else
    (void)bus;
    (void)slot;
    (void)function;
    (void)offset;
    return 0xffffffff;
#endif
}
bool write32(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset, uint32_t value) {
#if defined(__x86_64__) || defined(__i386__)
    if (slot >= 32 || function >= 8 || (offset & 3))
        return false;
    const uint32_t address =
        0x80000000u | uint32_t(bus) << 16 | uint32_t(slot) << 11 | uint32_t(function) << 8 | offset;
    asm volatile("outl %0,%1" ::"a"(address), "Nd"(uint16_t(0xcf8)) : "memory");
    asm volatile("outl %0,%1" ::"a"(value), "Nd"(uint16_t(0xcfc)) : "memory");
    return true;
#else
    (void)bus;
    (void)slot;
    (void)function;
    (void)offset;
    (void)value;
    return false;
#endif
}
Inventory enumerate(ReadConfig reader, void *reader_context, Visitor visitor,
                    void *visitor_context) {
    Inventory inventory{};
    if (!reader)
        return inventory;
    for (unsigned bus = 0; bus < 256; ++bus)
        for (unsigned slot = 0; slot < 32; ++slot) {
            uint32_t identity = reader(bus, slot, 0, 0, reader_context);
            if (!present(identity))
                continue;
            Device device = read_device(reader, reader_context, bus, slot, 0, identity);
            count(inventory, device);
            if (visitor && !visitor(device, visitor_context))
                return inventory;
            if (!(device.header_type & 0x80))
                continue;
            for (unsigned function = 1; function < 8; ++function) {
                identity = reader(bus, slot, function, 0, reader_context);
                if (!present(identity))
                    continue;
                device = read_device(reader, reader_context, bus, slot, function, identity);
                count(inventory, device);
                if (visitor && !visitor(device, visitor_context))
                    return inventory;
            }
        }
    return inventory;
}
bool find(uint16_t vendor, uint16_t device, Device &result, ReadConfig reader,
          void *reader_context) {
    Search request{vendor, device, &result, false};
    enumerate(reader, reader_context, search, &request);
    return request.found;
}
Inventory report(Writer writer, ReadConfig reader, void *reader_context) {
    if (!writer)
        return enumerate(reader, reader_context);
    Inventory inventory = enumerate(reader, reader_context, describe, &writer);
    Line line;
    line.text("[baremetal/pci] total=");
    line.decimal(inventory.devices);
    line.text(" display=");
    line.decimal(inventory.display);
    line.text(" network=");
    line.decimal(inventory.network);
    line.text(" storage=");
    line.decimal(inventory.storage);
    line.text("\n");
    writer(line.bytes, line.size);
    return inventory;
}
}
extern "C" void bm_pci_inventory(bm_pci::Writer writer) { bm_pci::report(writer); }
extern "C" bool bm_pci_find(uint16_t vendor, uint16_t device, bm_pci::Device *result) {
    return result && bm_pci::find(vendor, device, *result);
}
