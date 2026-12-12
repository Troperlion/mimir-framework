#pragma once
#include <stddef.h>
#include <stdint.h>

// Read-only enumeration: do not probe BAR sizes or reconfigure EFI devices.
namespace bm_pci {
struct Device {
    uint8_t bus, slot, function;
    uint16_t vendor, device;
    uint8_t class_code, subclass, programming_interface, revision;
    uint8_t header_type;
    uint32_t bars[6]; // Raw configuration values; a 64-bit BAR occupies two.
};
using ReadConfig = uint32_t (*)(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset,
                                void *context);
using Visitor = bool (*)(const Device &device, void *context);
using Writer = void (*)(const char *bytes, size_t count);
struct Inventory {
    uint32_t devices = 0, display = 0, network = 0, storage = 0;
};
// False from the visitor stops enumeration. Readers can be injected in tests.
Inventory enumerate(ReadConfig reader, void *reader_context, Visitor visitor = nullptr,
                    void *visitor_context = nullptr);
uint32_t read32(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset,
                void *context = nullptr);
// Privileged kernel helper; provider payloads use the validated syscall API.
bool write32(uint8_t bus, uint8_t slot, uint8_t function, uint8_t offset, uint32_t value);
bool find(uint16_t vendor, uint16_t device, Device &result, ReadConfig reader = read32,
          void *reader_context = nullptr);
Inventory report(Writer writer, ReadConfig reader = read32, void *reader_context = nullptr);
}
extern "C" void bm_pci_inventory(bm_pci::Writer writer);
extern "C" bool bm_pci_find(uint16_t vendor, uint16_t device, bm_pci::Device *result);
