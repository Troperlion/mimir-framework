// Test only: fake firmware handles, never physical I/O or a simulated NIC.
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>
#include "../../examples/arcade/baremetal/runtime/uefi_input.cpp"
extern "C" {
char __bss_end[1]{};
}
static std::string logs;
extern "C" void bm_print(const char *text) { logs += text; }
extern "C" void bm_input_key(uint32_t, bool) {}
extern "C" void bm_input_mouse(int, int, unsigned) {}
extern "C" void bm_input_absolute(unsigned, unsigned, unsigned, unsigned, unsigned) {}
extern "C" uint64_t bm_efi_invoke(uint64_t (*fn)(void *), void *context) { return fn(context); }
extern "C" bool bm_efi_reserve_arenas(uint32_t) { return false; }
namespace {
std::vector<std::vector<uint8_t>> paths;
std::vector<Handle> detached;
Status enumerate_status = 0, disconnect_status = 0;
unsigned freed = 0;
Status EFIAPI enumerate_handles(uint32_t search, const Guid *guid, void *, size_t *count,
                                Handle **result) {
    assert(search == 2 && guid == &DevicePathGuid);
    if (enumerate_status)
        return enumerate_status;
    *count = paths.size();
    *result = new Handle[*count];
    for (size_t i = 0; i < *count; ++i)
        (*result)[i] = reinterpret_cast<Handle>(i + 1);
    return 0;
}
Status EFIAPI handle_path(Handle handle, const Guid *guid, void **result) {
    assert(guid == &DevicePathGuid);
    *result = paths.at(reinterpret_cast<uintptr_t>(handle) - 1).data();
    return 0;
}
Status EFIAPI disconnect(Handle controller, Handle image, Handle child) {
    assert(!image && !child);
    detached.push_back(controller);
    return disconnect_status;
}
Status EFIAPI free_handles(void *pointer) {
    ++freed;
    delete[] static_cast<Handle *>(pointer);
    return 0;
}
std::vector<uint8_t> acpi(uint32_t hid, uint32_t uid, bool child = false) {
    std::vector<uint8_t> path{2, 1, 12, 0};
    for (uint32_t value : {hid, uid})
        for (unsigned shift = 0; shift < 32; shift += 8)
            path.push_back(value >> shift);
    if (child)
        path.insert(path.end(), {3, 14, 4, 0});
    path.insert(path.end(), {0x7f, 0xff, 4, 0});
    return path;
}
}
int main() {
    BootServices table{};
    services = &table;
    table.locate_handle_buffer = enumerate_handles;
    table.handle_protocol = handle_path;
    table.disconnect_controller = disconnect;
    table.free_pool = free_handles;
    const auto com1 = acpi(0x050141d0, 0);
    const auto com2 = acpi(0x050141d0, 1);
    const auto terminal = acpi(0x050141d0, 0, true);
    const auto keyboard = acpi(0x030341d0, 0);
    const std::vector<uint8_t> usb{3, 5, 6, 0, 0, 0, 0x7f, 0xff, 4, 0};
    assert(native_com1_path(com1.data()));
    assert(!native_com1_path(com2.data()));
    assert(!native_com1_path(terminal.data()));
    assert(!native_com1_path(keyboard.data()));
    assert(!native_com1_path(usb.data()));
    assert(!native_com1_path(nullptr));
    std::vector<uint8_t> malformed{2, 1, 3, 0};
    assert(!native_com1_path(malformed.data()));
    malformed = com1;
    malformed[14] = 5;
    assert(!native_com1_path(malformed.data()));
    paths = {com2, terminal, keyboard, usb, com1};
    assert(detach_native_uart());
    assert(detached.size() == 1 && detached[0] == reinterpret_cast<Handle>(5));
    assert(freed == 1 && logs.find("COM1_driver_detached") != std::string::npos);
    detached.clear();
    logs.clear();
    disconnect_status = Error | 14;
    assert(detach_native_uart());
    assert(detached.size() == 1);
    assert(freed == 2);
    detached.clear();
    disconnect_status = Error | 3;
    assert(!detach_native_uart());
    assert(detached.size() == 1);
    assert(freed == 3);
    assert(logs.find("COM1_detach_failed") != std::string::npos);
    detached.clear();
    enumerate_status = Error | 14;
    assert(detach_native_uart());
    assert(detached.empty() && freed == 3);
    enumerate_status = Error | 7;
    assert(!detach_native_uart());
    assert(detached.empty());
    std::puts(
        "MIMIR_UEFI_UART_OWNERSHIP_OK COM1_only keep_COM2_USB_terminal_children failures_bounded");
}
