#include "uefi_input.hpp"
#include "hid_pointer.hpp"
#ifndef BM_ENABLE_CONSOLE
#define BM_ENABLE_CONSOLE 0
#endif
#ifndef BM_INPUT_PS2
#define BM_INPUT_PS2 1
#endif
#ifndef BM_INPUT_UEFI
#define BM_INPUT_UEFI 1
#endif
#ifndef BM_VIDEO_MODE_PREFERENCE
#define BM_VIDEO_MODE_PREFERENCE "auto"
#endif

// Minimal x64 protocol ABI from the UEFI specification, chapters 7, 12 and 17.
// The firmware owns USB host-controller/HID transport. We keep boot services
// alive and consume real boot reports, rather than inventing key-up timeouts.
#define EFIAPI __attribute__((ms_abi))
extern "C" void bm_print(const char *);

namespace {
using Status = uint64_t;
using Handle = void *;
constexpr Status Error = 1ull << 63;
constexpr Status NotReady = Error | 6;
struct Guid {
    uint32_t first;
    uint16_t second, third;
    uint8_t last[8];
};
constexpr Guid UsbIoGuid{
    0x2b2f68d6, 0x0cd2, 0x44cf, {0x8e, 0x8b, 0xbb, 0xa2, 0x0b, 0x1b, 0x5b, 0x75}};
constexpr Guid PointerGuid{
    0x31878c87, 0x0b75, 0x11d5, {0x9a, 0x4f, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d}};
constexpr Guid AbsoluteGuid{
    0x8d59d32b, 0xc655, 0x4ae9, {0x9b, 0x15, 0xf2, 0x59, 0x04, 0x99, 0x2a, 0x43}};
constexpr Guid GraphicsGuid{
    0x9042a9de, 0x23dc, 0x4a38, {0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a}};
constexpr Guid EdidGuid{
    0xbd8c1056, 0x9f36, 0x44ec, {0x92, 0xa8, 0xa6, 0x33, 0x7f, 0x81, 0x79, 0x86}};
constexpr Guid DevicePathGuid{
    0x09576e91, 0x6d3f, 0x11d2, {0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b}};
struct TableHeader {
    uint64_t signature;
    uint32_t revision, size, crc, reserved;
};
struct BootServices {
    TableHeader header;
    void *raise_tpl, *restore_tpl;
    Status(EFIAPI *allocate_pages)(uint32_t, uint32_t, size_t, uint64_t *);
    Status(EFIAPI *free_pages)(uint64_t, size_t);
    Status(EFIAPI *get_memory_map)(size_t *, void *, size_t *, size_t *, uint32_t *);
    void *allocate_pool;
    Status(EFIAPI *free_pool)(void *);
    void *create_event, *set_timer, *wait_event, *signal_event, *close_event, *check_event;
    void *install_protocol, *reinstall_protocol, *uninstall_protocol;
    Status(EFIAPI *handle_protocol)(Handle, const Guid *, void **);
    void *reserved, *register_protocol_notify, *locate_handle, *locate_device_path;
    void *install_config, *load_image, *start_image, *exit_image, *unload_image;
    void *exit_boot_services, *next_monotonic_count;
    Status(EFIAPI *stall)(size_t);
    Status(EFIAPI *watchdog)(size_t, uint64_t, size_t, const uint16_t *);
    void *connect_controller;
    Status(EFIAPI *disconnect_controller)(Handle, Handle, Handle);
    void *open_protocol, *close_protocol, *open_protocol_information, *protocols_per_handle;
    Status(EFIAPI *locate_handle_buffer)(uint32_t, const Guid *, void *, size_t *, Handle **);
    Status(EFIAPI *locate_protocol)(const Guid *, void *, void **);
    void *install_multiple_protocols, *uninstall_multiple_protocols;
    void *calculate_crc, *copy_mem, *set_mem, *create_event_ex;
};
struct SystemTable {
    TableHeader header;
    void *vendor;
    uint32_t revision, padding;
    void *console_in_handle, *console_in, *console_out_handle, *console_out;
    void *error_handle, *error_console, *runtime_services;
    BootServices *boot_services;
    size_t table_count;
    void *config_tables;
};
static_assert(sizeof(Guid) == 16 && sizeof(TableHeader) == 24);
static_assert(offsetof(SystemTable, boot_services) == 96);
static_assert(offsetof(BootServices, allocate_pages) == 40);
static_assert(offsetof(BootServices, stall) == 248);
static_assert(offsetof(BootServices, locate_handle_buffer) == 312);
static_assert(sizeof(BootServices) == 376);

struct __attribute__((packed)) InterfaceDescriptor {
    uint8_t length, descriptor_type, number, alternate, endpoints;
    uint8_t device_class, subclass, protocol, string_index;
};
struct __attribute__((packed)) EndpointDescriptor {
    uint8_t length, descriptor_type, address, attributes;
    uint16_t max_packet;
    uint8_t interval;
};
struct __attribute__((packed)) DeviceRequest {
    uint8_t type, request;
    uint16_t value, index, length;
};
using UsbCallback = Status(EFIAPI *)(void *, size_t, void *, uint32_t);
struct UsbIo {
    Status(EFIAPI *control)(UsbIo *, DeviceRequest *, uint32_t, uint32_t, void *, size_t,
                            uint32_t *);
    void *bulk;
    Status(EFIAPI *interrupt)(UsbIo *, uint8_t, uint8_t, size_t, size_t, UsbCallback, void *);
    void *sync_interrupt, *isochronous, *async_isochronous, *device_descriptor;
    void *config_descriptor;
    Status(EFIAPI *interface_descriptor)(UsbIo *, InterfaceDescriptor *);
    Status(EFIAPI *endpoint_descriptor)(UsbIo *, uint8_t, EndpointDescriptor *);
    void *string_descriptor, *supported_languages, *port_reset;
};
static_assert(sizeof(InterfaceDescriptor) == 9 && sizeof(EndpointDescriptor) == 7);
static_assert(offsetof(UsbIo, interface_descriptor) == 64);
static_assert(offsetof(UsbIo, endpoint_descriptor) == 72);

struct GraphicsInfo {
    uint32_t version, width, height, format, red_mask, green_mask, blue_mask, reserved_mask;
    uint32_t pixels_per_line;
};
struct GraphicsMode {
    uint32_t max_mode, mode;
    GraphicsInfo *info;
    size_t info_size;
    uint64_t address;
    size_t size;
};
struct GraphicsOutput {
    Status(EFIAPI *query_mode)(GraphicsOutput *, uint32_t, size_t *, GraphicsInfo **);
    Status(EFIAPI *set_mode)(GraphicsOutput *, uint32_t);
    void *blt;
    GraphicsMode *mode;
};
struct EdidProtocol {
    uint32_t size;
    uint8_t *bytes;
};
struct FramebufferInfo {
    uint64_t address;
    uint32_t width, height, pitch, bpp;
    uint8_t red_position, green_position, blue_position, reserved;
    uint32_t abi_version;
};
static_assert(sizeof(FramebufferInfo) == 32 && offsetof(GraphicsMode, address) == 24);
static FramebufferInfo cached_framebuffer{};

struct PointerState {
    int32_t x, y, z;
    uint8_t left, right;
};
struct PointerMode {
    uint64_t resolution_x, resolution_y, resolution_z;
    uint8_t left, right;
};
struct SimplePointer {
    void *reset;
    Status(EFIAPI *get_state)(SimplePointer *, PointerState *);
    void *wait_event;
    PointerMode *mode;
};
struct AbsoluteState {
    uint64_t x, y, z;
    uint32_t buttons;
};
struct AbsoluteMode {
    uint64_t min_x, min_y, min_z, max_x, max_y, max_z;
    uint32_t attributes;
};
struct AbsolutePointer {
    void *reset;
    Status(EFIAPI *get_state)(AbsolutePointer *, AbsoluteState *);
    void *wait_event;
    AbsoluteMode *mode;
};
static_assert(sizeof(PointerState) == 16 && sizeof(AbsoluteState) == 32);
static_assert(offsetof(SimplePointer, mode) == 24 && offsetof(AbsolutePointer, mode) == 24);

constexpr unsigned MaxUsb = 16, MaxPointers = 16;
struct UsbDevice {
    UsbIo *io = nullptr;
    Handle handle = nullptr;
    bm_uefi::KeyboardState keyboard{};
    bm_hid::PointerLayout pointer{};
    uint8_t endpoint = 0, interval = 0, kind = 0, buttons = 0;
    bool active = false, faulted = false;
};
struct RelativeDevice {
    SimplePointer *pointer = nullptr;
    Handle handle = nullptr;
    int64_t remainder_x = 0, remainder_y = 0;
    uint8_t buttons = 0;
};
struct AbsoluteDevice {
    AbsolutePointer *pointer = nullptr;
    Handle handle = nullptr;
    uint8_t buttons = 0;
};
static BootServices *services = nullptr;
static bool prepared = false;
static bool ps2_owned = false;
static UsbDevice usb[MaxUsb];
static RelativeDevice relative[MaxPointers];
static AbsoluteDevice absolute[MaxPointers];
static unsigned relative_count = 0, absolute_count = 0, poll_count = 0;
static uint8_t key_users[512]{};

static bool failed(Status status) { return (status & Error) != 0; }
static void hex_log(uint64_t value) {
    char text[19]{'0', 'x'};
    const char *digits = "0123456789abcdef";
    for (unsigned i = 0; i < 16; ++i)
        text[i + 2] = digits[(value >> ((15 - i) * 4)) & 15];
    bm_print(text);
}
static void allocation_error(Status status, uint64_t address, size_t bytes) {
    bm_print("BAREMETAL_EFI allocation_failed status=");
    hex_log(status);
    bm_print(" address=");
    hex_log(address);
    bm_print(" bytes=");
    hex_log(bytes);
    bm_print("\n");
    if (!address || !services->get_memory_map)
        return;
    alignas(8) static uint8_t memory_map[16384];
    size_t size = sizeof memory_map, key = 0, descriptor_size = 0;
    uint32_t version = 0;
    if (failed(services->get_memory_map(&size, memory_map, &key, &descriptor_size, &version)) ||
        descriptor_size < 40 || descriptor_size > size)
        return;
    for (size_t off = 0; off + descriptor_size <= size; off += descriptor_size) {
        const auto *descriptor = memory_map + off;
        const auto start = *reinterpret_cast<const uint64_t *>(descriptor + 8);
        const auto pages = *reinterpret_cast<const uint64_t *>(descriptor + 24);
        const uint64_t end = start + pages * 4096;
        if (start < address + bytes && address < end) {
            bm_print("BAREMETAL_EFI overlapping_memory type=");
            hex_log(*reinterpret_cast<const uint32_t *>(descriptor));
            bm_print(" start=");
            hex_log(start);
            bm_print(" end=");
            hex_log(end);
            bm_print("\n");
        }
    }
}
static void count_log(const char *prefix, unsigned value) {
    char text[16];
    unsigned n = 0;
    do {
        text[n++] = char('0' + value % 10);
        value /= 10;
    } while (value && n < 15);
    bm_print(prefix);
    while (n) {
        char digit[2]{text[--n], 0};
        bm_print(digit);
    }
    bm_print("\n");
}
static bool mask_position(uint32_t mask, uint8_t &position) {
    position = 0;
    if (!mask)
        return false;
    while (!(mask & 1)) {
        ++position;
        mask >>= 1;
    }
    return mask == 0xff && position <= 24;
}
static bool framebuffer_format(const GraphicsInfo &info, unsigned &bytes, uint8_t &red,
                               uint8_t &green, uint8_t &blue) {
    bytes = 4;
    if (info.format == 0) {
        red = 0;
        green = 8;
        blue = 16;
        return true;
    }
    if (info.format == 1) {
        red = 16;
        green = 8;
        blue = 0;
        return true;
    }
    if (info.format != 2 || !mask_position(info.red_mask, red) ||
        !mask_position(info.green_mask, green) || !mask_position(info.blue_mask, blue) ||
        (info.red_mask & info.green_mask) || (info.red_mask & info.blue_mask) ||
        (info.green_mask & info.blue_mask))
        return false;
    uint32_t mask = info.red_mask | info.green_mask | info.blue_mask | info.reserved_mask;
    unsigned bits = 0;
    while (mask) {
        ++bits;
        mask >>= 1;
    }
    bytes = (bits + 7) / 8;
    return bytes == 3 || bytes == 4;
}
static bool edid_resolution(const EdidProtocol *protocol, unsigned &width, unsigned &height) {
    if (!protocol || protocol->size < 128 || !protocol->bytes)
        return false;
    const auto *edid = protocol->bytes;
    static constexpr uint8_t signature[]{0, 255, 255, 255, 255, 255, 255, 0};
    for (unsigned i = 0; i < 8; ++i)
        if (edid[i] != signature[i])
            return false;
    unsigned checksum = 0;
    for (unsigned i = 0; i < 128; ++i)
        checksum += edid[i];
    if ((checksum & 255) || (!edid[54] && !edid[55]))
        return false;
    // The first detailed timing is the monitor's preferred timing in EDID 1.x.
    width = unsigned(edid[56]) | (unsigned(edid[58] & 0xf0) << 4);
    height = unsigned(edid[59]) | (unsigned(edid[61] & 0xf0) << 4);
    return width >= 640 && width <= 16384 && height >= 400 && height <= 16384;
}
static const EdidProtocol *active_edid(GraphicsOutput *graphics) {
    EdidProtocol *edid = nullptr;
    Handle *handles = nullptr;
    size_t count = 0;
    if (!failed(services->locate_handle_buffer(2, &GraphicsGuid, nullptr, &count, &handles))) {
        for (size_t i = 0; i < count; ++i) {
            GraphicsOutput *candidate = nullptr;
            if (!failed(services->handle_protocol(handles[i], &GraphicsGuid,
                                                  reinterpret_cast<void **>(&candidate))) &&
                candidate == graphics) {
                services->handle_protocol(handles[i], &EdidGuid, reinterpret_cast<void **>(&edid));
                break;
            }
        }
        if (handles)
            services->free_pool(handles);
    }
    // Some firmware only publishes the active monitor protocol on a child
    // handle. Its active EDID remains preferable to an arbitrary video mode.
    if (!edid)
        services->locate_protocol(&EdidGuid, nullptr, reinterpret_cast<void **>(&edid));
    return edid;
}
static uint64_t requested_mode_score(unsigned width, unsigned height, unsigned bytes) {
    const char *cursor = BM_VIDEO_MODE_PREFERENCE;
    unsigned rank = 0;
    while (*cursor && rank < 512) {
        unsigned values[3]{}, count = 0;
        bool numeric = true;
        while (*cursor && *cursor != ',') {
            if (*cursor >= '0' && *cursor <= '9' && count < 3) {
                if (values[count] > 20000)
                    numeric = false;
                else
                    values[count] = values[count] * 10 + unsigned(*cursor - '0');
            } else if (*cursor == 'x' && count < 2) {
                ++count;
            } else {
                numeric = false;
            }
            ++cursor;
        }
        if (numeric && count >= 1 && values[0] == width && values[1] == height &&
            (count == 1 || values[2] == bytes * 8))
            return (1ull << 63) | (uint64_t(512 - rank) << 48);
        if (*cursor == ',')
            ++cursor;
        ++rank;
    }
    return 0;
}
static void select_framebuffer_mode(GraphicsOutput *graphics) {
    if (!graphics->query_mode || !graphics->set_mode || !graphics->mode)
        return;
    unsigned native_width = 0, native_height = 0;
    const bool native = edid_resolution(active_edid(graphics), native_width, native_height);
    struct Candidate {
        uint32_t mode;
        uint64_t score;
    } choices[512];
    unsigned count = 0;
    const unsigned maximum = graphics->mode->max_mode < 512 ? graphics->mode->max_mode : 512;
    for (unsigned i = 0; i < maximum; ++i) {
        GraphicsInfo *info = nullptr;
        size_t size = 0;
        const auto status = graphics->query_mode(graphics, i, &size, &info);
        if (!failed(status) && info && size >= sizeof(GraphicsInfo)) {
            unsigned bytes = 0;
            uint8_t red = 0, green = 0, blue = 0;
            const bool preferred =
                native && info->width == native_width && info->height == native_height;
            if (framebuffer_format(*info, bytes, red, green, blue) && info->width >= 640 &&
                info->height >= 400 && info->pixels_per_line >= info->width &&
                info->pixels_per_line <= 65536 &&
                (preferred || requested_mode_score(info->width, info->height, bytes) ||
                 (info->width <= 2560 && info->height <= 1600))) {
                choices[count++] = {i, requested_mode_score(info->width, info->height, bytes) |
                                           (preferred ? (1ull << 62) : 0) |
                                           (uint64_t(info->width) * info->height)};
            }
        }
        // QueryMode allocates its info buffer, including when a mode is skipped.
        if (info)
            services->free_pool(info);
    }
    while (count) {
        unsigned best = 0;
        for (unsigned i = 1; i < count; ++i)
            if (choices[i].score > choices[best].score)
                best = i;
        const uint32_t selected = choices[best].mode;
        choices[best] = choices[--count];
        // GRUB may have programmed the adapter through its own video driver;
        // always reapply GOP mode even when its cached index already matches.
        if (!failed(graphics->set_mode(graphics, selected)))
            return;
        bm_print("BAREMETAL_EFI GOP_set_mode_failed; trying next RGB mode\n");
    }
}
static void cache_framebuffer() {
    if (!services->locate_protocol)
        return;
    GraphicsOutput *graphics = nullptr;
    if (failed(services->locate_protocol(&GraphicsGuid, nullptr,
                                         reinterpret_cast<void **>(&graphics))) ||
        !graphics)
        return;
    select_framebuffer_mode(graphics);
    if (!graphics->mode || !graphics->mode->info ||
        graphics->mode->info_size < sizeof(GraphicsInfo))
        return;
    const auto &mode = *graphics->mode;
    const auto &info = *mode.info;
    if (!mode.address || !info.width || !info.height || info.width > 16384 || info.height > 16384 ||
        info.pixels_per_line < info.width || info.pixels_per_line > 65536 ||
        mode.address > 0xffffffffu || mode.size > 0x100000000ull - mode.address)
        return;
    unsigned bytes = 0;
    uint8_t red = 0, green = 0, blue = 0;
    if (!framebuffer_format(info, bytes, red, green, blue))
        return;
    if (bytes == 3 && mode.size >= uint64_t(info.pixels_per_line) * info.height * 4)
        bytes = 4; // RGB masks without a reserved mask can still use 32-bit storage.
    if (uint64_t(info.pixels_per_line) * info.height * bytes > mode.size)
        return;
    cached_framebuffer = {mode.address,
                          info.width,
                          info.height,
                          info.pixels_per_line * bytes,
                          bytes * 8,
                          red,
                          green,
                          blue,
                          0,
                          1};
    count_log("BAREMETAL_EFI GOP_width=", info.width);
    count_log("BAREMETAL_EFI GOP_height=", info.height);
}
#if BM_ENABLE_CONSOLE
// Only the physical ACPI COM1 controller may be detached. UART/terminal
// child paths, other UARTs and USB serial devices remain firmware-owned.
static bool native_com1_path(const uint8_t *path) {
    if (!path)
        return false;
    bool com1_leaf = false;
    for (unsigned offset = 0; offset + 4 <= 4096;) {
        const auto *node = path + offset;
        unsigned length = unsigned(node[2]) | (unsigned(node[3]) << 8);
        if (length < 4 || length > 4096 - offset)
            return false;
        if (node[0] == 0x7f)
            return node[1] == 0xff && length == 4 && com1_leaf;
        com1_leaf = false;
        if (node[0] == 2 && ((node[1] == 1 && length == 12) || (node[1] == 2 && length >= 16))) {
            const uint32_t hid = uint32_t(node[4]) | (uint32_t(node[5]) << 8) |
                                 (uint32_t(node[6]) << 16) | (uint32_t(node[7]) << 24);
            const uint32_t uid = uint32_t(node[8]) | (uint32_t(node[9]) << 8) |
                                 (uint32_t(node[10]) << 16) | (uint32_t(node[11]) << 24);
            // PNP0501 UID0 is the PC COM1 controller used by native port 0x3f8.
            com1_leaf = hid == 0x050141d0 && uid == 0;
        }
        offset += length;
    }
    return false;
}
static bool detach_native_uart() {
    size_t count = 0;
    Handle *handles = nullptr;
    const auto enumeration =
        services->locate_handle_buffer(2, &DevicePathGuid, nullptr, &count, &handles);
    if (failed(enumeration))
        return enumeration == (Error | 14);
    bool owned = true;
    for (size_t h = 0; h < count; ++h) {
        void *raw_path = nullptr;
        if (failed(services->handle_protocol(handles[h], &DevicePathGuid, &raw_path)) ||
            !native_com1_path(static_cast<const uint8_t *>(raw_path)))
            continue;
        // Stop TerminalDxe/SerialDxe's readers before native COM1 takes over.
        // Otherwise firmware timer callbacks can consume native console bytes
        // while the bridge services USB/pointer events with interrupts enabled.
        const auto status = services->disconnect_controller
                                ? services->disconnect_controller(handles[h], nullptr, nullptr)
                                : (Error | 3);
        const bool released = !failed(status) || status == (Error | 14);
        owned = owned && released;
        bm_print(released ? "BAREMETAL_EFI COM1_driver_detached\n"
                          : "BAREMETAL_EFI COM1_detach_failed; native_console_conflict\n");
    }
    services->free_pool(handles);
    return owned;
}
#endif
static bool detach_i8042() {
    size_t count = 0;
    Handle *handles = nullptr;
    const auto enumeration =
        services->locate_handle_buffer(2, &DevicePathGuid, nullptr, &count, &handles);
    if (failed(enumeration))
        return enumeration == (Error | 14); // No device paths means no firmware i8042 owner.
    bool owned = true;
    for (size_t h = 0; h < count; ++h) {
        void *raw_path = nullptr;
        if (failed(services->handle_protocol(handles[h], &DevicePathGuid, &raw_path)) || !raw_path)
            continue;
        const auto *path = static_cast<const uint8_t *>(raw_path);
        bool i8042_leaf = false, ended = false;
        for (unsigned offset = 0; offset + 4 <= 4096;) {
            const auto *node = path + offset;
            unsigned length = unsigned(node[2]) | (unsigned(node[3]) << 8);
            if (length < 4 || length > 4096 - offset)
                break;
            if (node[0] == 0x7f) {
                ended = node[1] == 0xff;
                break;
            }
            i8042_leaf = false;
            if (node[0] == 2 && (node[1] == 1 || node[1] == 2) && length >= 12) {
                const uint32_t hid = uint32_t(node[4]) | (uint32_t(node[5]) << 8) |
                                     (uint32_t(node[6]) << 16) | (uint32_t(node[7]) << 24);
                // Only i8042 leaf devices: never disconnect a USB controller
                // or an I2C touchpad's parent just because it has an ACPI path.
                i8042_leaf = hid == 0x030341d0 || hid == 0x0f0341d0 || hid == 0x0f1341d0;
            }
            offset += length;
        }
        if (ended && i8042_leaf) {
            const auto status = services->disconnect_controller
                                    ? services->disconnect_controller(handles[h], nullptr, nullptr)
                                    : (Error | 3);
            const bool released = !failed(status) || status == (Error | 14);
            owned = owned && released;
            bm_print(released ? "BAREMETAL_EFI i8042_driver_detached\n"
                              : "BAREMETAL_EFI i8042_detach_failed; native_polling_disabled\n");
        }
    }
    services->free_pool(handles);
    return owned;
}
static void key_change(uint32_t key, bool down) {
    if (!key || key >= sizeof key_users)
        return;
    if (down) {
        if (key_users[key]++ == 0)
            bm_input_key(key, true);
    } else if (key_users[key] && --key_users[key] == 0) {
        bm_input_key(key, false);
    }
}
static uint16_t hid_key(uint8_t usage) {
    static constexpr uint8_t letters[] = {0x1e, 0x30, 0x2e, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17,
                                          0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13,
                                          0x1f, 0x14, 0x16, 0x2f, 0x11, 0x2d, 0x15, 0x2c};
    if (usage >= 4 && usage <= 29)
        return letters[usage - 4];
    if (usage >= 30 && usage <= 39)
        return 2 + usage - 30;
    if (usage >= 58 && usage <= 67)
        return 0x3b + usage - 58;
    if (usage >= 89 && usage <= 97) {
        static constexpr uint8_t keypad[] = {0x4f, 0x50, 0x51, 0x4b, 0x4c, 0x4d, 0x47, 0x48, 0x49};
        return keypad[usage - 89];
    }
    switch (usage) {
    case 40:
        return 0x1c;
    case 41:
        return 1;
    case 42:
        return 0x0e;
    case 43:
        return 0x0f;
    case 44:
        return 0x39;
    case 45:
        return 0x0c;
    case 46:
        return 0x0d;
    case 47:
        return 0x1a;
    case 48:
        return 0x1b;
    case 49:
    case 50:
        return 0x2b;
    case 51:
        return 0x27;
    case 52:
        return 0x28;
    case 53:
        return 0x29;
    case 54:
        return 0x33;
    case 55:
        return 0x34;
    case 56:
        return 0x35;
    case 57:
        return 0x3a;
    case 68:
        return 0x57;
    case 69:
        return 0x58;
    case 70:
        return 0x137;
    case 71:
        return 0x46;
    case 73:
        return 0x152;
    case 74:
        return 0x147;
    case 75:
        return 0x149;
    case 76:
        return 0x153;
    case 77:
        return 0x14f;
    case 78:
        return 0x151;
    case 79:
        return 0x14d;
    case 80:
        return 0x14b;
    case 81:
        return 0x150;
    case 82:
        return 0x148;
    case 83:
        return 0x45;
    case 84:
        return 0x135;
    case 85:
        return 0x37;
    case 86:
        return 0x4a;
    case 87:
        return 0x4e;
    case 88:
        return 0x11c;
    case 98:
        return 0x52;
    case 99:
        return 0x53;
    case 100:
        return 0x56;
    case 101:
        return 0x15d;
    default:
        return 0;
    }
}
static bool contains(const uint8_t *usages, uint8_t value) {
    for (unsigned i = 0; i < 6; ++i)
        if (usages[i] == value)
            return true;
    return false;
}
static bool first_occurrence(const uint8_t *usages, unsigned index) {
    for (unsigned i = 0; i < index; ++i)
        if (usages[i] == usages[index])
            return false;
    return true;
}
static unsigned buttons() {
    unsigned result = 0;
    for (const auto &device : usb)
        result |= device.buttons;
    for (unsigned i = 0; i < relative_count; ++i)
        result |= relative[i].buttons;
    for (unsigned i = 0; i < absolute_count; ++i)
        result |= absolute[i].buttons;
    return result & 7;
}
static Status EFIAPI usb_report(void *data, size_t size, void *context, uint32_t result) {
    auto &device = *static_cast<UsbDevice *>(context);
    if (result) {
        if (!device.faulted) {
            bm_uefi::release_keyboard(device.keyboard);
            device.buttons = 0;
            bm_input_mouse(0, 0, buttons());
            bm_print("BAREMETAL_USB transfer_error; releasing device state\n");
        }
        device.faulted = true;
        return 0;
    }
    if (!data || device.faulted)
        return 0;
    if (device.kind == 1) {
        bm_uefi::keyboard_report(device.keyboard, static_cast<const uint8_t *>(data), size);
    } else if (device.kind == 2) {
        bm_uefi::MouseReport report;
        if (bm_uefi::mouse_report(static_cast<const uint8_t *>(data), size, report)) {
            device.buttons = uint8_t(report.buttons);
            bm_input_mouse(report.dx, report.dy, buttons());
        }
    } else if (device.kind == 3) {
        bm_hid::PointerReport report;
        if (bm_hid::decode_pointer_report(device.pointer, static_cast<const uint8_t *>(data), size,
                                          report)) {
            device.buttons = uint8_t(report.buttons);
            if (report.absolute)
                bm_input_absolute(report.x, report.y, report.max_x, report.max_y, buttons());
            else
                bm_input_mouse(report.dx, report.dy, buttons());
        }
    }
    return 0;
}
static bool read_pointer_layout(UsbIo *io, const InterfaceDescriptor &interface,
                                bm_hid::PointerLayout &layout) {
    uint8_t hid[9]{};
    DeviceRequest request{0x81, 6, 0x2100, interface.number, sizeof hid};
    uint32_t result = 0;
    if (failed(io->control(io, &request, 0, 500, hid, sizeof hid, &result)) || result) {
        // Some devices expose HID metadata only inside their configuration,
        // while still implementing the standard report-descriptor request.
        uint8_t header[9]{};
        DeviceRequest configuration{0x80, 6, 0x0200, 0, sizeof header};
        result = 0;
        if (failed(io->control(io, &configuration, 0, 500, header, sizeof header, &result)) ||
            result || header[0] < 9 || header[1] != 2)
            return false;
        const unsigned total = unsigned(header[2]) | (unsigned(header[3]) << 8);
        if (total < 9 || total > bm_hid::MaxDescriptorBytes)
            return false;
        uint8_t descriptors[bm_hid::MaxDescriptorBytes];
        configuration.length = uint16_t(total);
        result = 0;
        if (failed(io->control(io, &configuration, 0, 500, descriptors, total, &result)) || result)
            return false;
        bool selected = false, found = false;
        for (unsigned off = 0; off + 2 <= total;) {
            const unsigned length = descriptors[off], type = descriptors[off + 1];
            if (length < 2 || length > total - off)
                return false;
            if (type == 4 && length >= 9)
                selected = descriptors[off + 2] == interface.number &&
                           descriptors[off + 3] == interface.alternate;
            if (selected && type == 0x21 && length >= 9) {
                for (unsigned i = 0; i < 9; ++i)
                    hid[i] = descriptors[off + i];
                found = true;
                break;
            }
            off += length;
        }
        if (!found)
            return false;
    }
    if (hid[0] < 9 || hid[1] != 0x21 || !hid[5] || hid[6] != 0x22)
        return false;
    const unsigned size = unsigned(hid[7]) | (unsigned(hid[8]) << 8);
    if (!size || size > bm_hid::MaxDescriptorBytes)
        return false;
    uint8_t descriptor[bm_hid::MaxDescriptorBytes];
    request.value = 0x2200;
    request.length = uint16_t(size);
    result = 0;
    return !failed(io->control(io, &request, 0, 500, descriptor, size, &result)) && !result &&
           bm_hid::parse_pointer_descriptor(descriptor, size, layout);
}
static bool start_usb(UsbDevice &device, const InterfaceDescriptor &interface,
                      const EndpointDescriptor &endpoint) {
    device.endpoint = endpoint.address;
    device.interval = endpoint.interval ? endpoint.interval : 8;
    const bool boot =
        interface.subclass == 1 && (interface.protocol == 1 || interface.protocol == 2);
    device.kind = boot ? interface.protocol : 3;
    if (!boot && !read_pointer_layout(device.io, interface, device.pointer))
        return false;
    const unsigned bytes =
        device.kind == 1 ? 8 : (device.kind == 2 ? 3 : device.pointer.report_bytes);
    if (bytes > (endpoint.max_packet & 0x7ff))
        return false;
    // Cancel the endpoint's previous firmware HID subscription before replacing
    // it. Running two asynchronous consumers would duplicate or steal reports.
    device.io->interrupt(device.io, device.endpoint, 0, 0, 0, nullptr, nullptr);
    DeviceRequest protocol{0x21, 0x0b, 0, interface.number, 0};
    uint32_t result = 0;
    auto status = boot ? device.io->control(device.io, &protocol, 2, 500, nullptr, 0, &result) : 0;
    if (failed(status) || result) {
        bm_print("BAREMETAL_USB boot_protocol_failed\n");
        return false;
    }
    bm_uefi::release_keyboard(device.keyboard);
    device.buttons = 0;
    device.faulted = false;
    status = device.io->interrupt(device.io, device.endpoint, 1, device.interval, bytes, usb_report,
                                  &device);
    device.active = !failed(status);
    if (!device.active)
        bm_print("BAREMETAL_USB interrupt_subscription_failed\n");
    return device.active;
}
static void scan_usb() {
    size_t count = 0;
    Handle *handles = nullptr;
    const auto status = services->locate_handle_buffer(2, &UsbIoGuid, nullptr, &count, &handles);
    if (failed(status) && status != (Error | 14))
        return;
    if (failed(status))
        count = 0; // EFI_NOT_FOUND means all previously held devices were removed.
    bool seen[MaxUsb]{};
    for (size_t h = 0; h < count; ++h) {
        UsbIo *io = nullptr;
        if (failed(services->handle_protocol(handles[h], &UsbIoGuid,
                                             reinterpret_cast<void **>(&io))) ||
            !io)
            continue;
        InterfaceDescriptor interface{};
        if (failed(io->interface_descriptor(io, &interface)) || interface.length < 9 ||
            interface.device_class != 3)
            continue;
        unsigned index = MaxUsb;
        for (unsigned i = 0; i < MaxUsb; ++i)
            if (usb[i].io == io && usb[i].handle == handles[h]) {
                index = i;
                break;
            }
        if (index != MaxUsb && usb[index].active && !usb[index].faulted) {
            seen[index] = true;
            continue;
        }
        if (index == MaxUsb)
            for (unsigned i = 0; i < MaxUsb; ++i)
                if (!usb[i].io) {
                    index = i;
                    break;
                }
        if (index == MaxUsb)
            continue;
        auto &device = usb[index];
        device.io = io;
        device.handle = handles[h];
        seen[index] = true;
        for (unsigned ep = 0; ep < interface.endpoints; ++ep) {
            EndpointDescriptor endpoint{};
            if (!failed(io->endpoint_descriptor(io, uint8_t(ep), &endpoint)) &&
                endpoint.length >= 7 && (endpoint.address & 0x80) && (endpoint.address & 0x0f) &&
                !(endpoint.address & 0x70) && (endpoint.attributes & 3) == 3 &&
                (endpoint.max_packet & 0x7ff) >= 3) {
                if (start_usb(device, interface, endpoint))
                    bm_print(device.kind == 1   ? "BAREMETAL_USB keyboard_ready\n"
                             : device.kind == 2 ? "BAREMETAL_USB mouse_ready\n"
                                                : "BAREMETAL_USB generic_pointer_ready\n");
                break;
            }
        }
    }
    if (handles)
        services->free_pool(handles);
    for (unsigned i = 0; i < MaxUsb; ++i)
        if (usb[i].io && !seen[i]) {
            // A removed device's protocol may already have been freed by its
            // bus driver; never call that stale pointer during cleanup.
            bm_uefi::release_keyboard(usb[i].keyboard);
            usb[i] = UsbDevice{};
            bm_input_mouse(0, 0, buttons());
        }
}
static void scan_pointers() {
    size_t count = 0;
    Handle *handles = nullptr;
    if (!failed(services->locate_handle_buffer(2, &PointerGuid, nullptr, &count, &handles))) {
        for (size_t h = 0; h < count && relative_count < MaxPointers; ++h) {
            SimplePointer *pointer = nullptr;
            if (!failed(services->handle_protocol(handles[h], &PointerGuid,
                                                  reinterpret_cast<void **>(&pointer))) &&
                pointer && pointer->get_state && pointer->mode) {
                relative[relative_count].handle = handles[h];
                relative[relative_count++].pointer = pointer;
                // Drain stale firmware motion before taking any raw USB HID
                // subscription. Reset() could re-arm the old USB consumer.
                PointerState discard{};
                for (unsigned i = 0; i < 32 && !failed(pointer->get_state(pointer, &discard));
                     ++i) {
                }
            }
        }
        services->free_pool(handles);
    }
    count = 0;
    handles = nullptr;
    if (!failed(services->locate_handle_buffer(2, &AbsoluteGuid, nullptr, &count, &handles))) {
        for (size_t h = 0; h < count && absolute_count < MaxPointers; ++h) {
            AbsolutePointer *pointer = nullptr;
            if (!failed(services->handle_protocol(handles[h], &AbsoluteGuid,
                                                  reinterpret_cast<void **>(&pointer))) &&
                pointer && pointer->get_state && pointer->mode) {
                absolute[absolute_count].handle = handles[h];
                absolute[absolute_count++].pointer = pointer;
            }
        }
        services->free_pool(handles);
    }
}
static int relative_axis(int32_t value, uint64_t resolution, int64_t &remainder) {
    if (!resolution || resolution > 0x7fffffffffffffffull)
        return 0;
    // UEFI resolution is counts/mm. Approximately four pixels/mm keeps a
    // touchpad usable while retaining fractional motion across small reports.
    int64_t scaled = int64_t(value) * 4 + remainder;
    int64_t result = scaled / int64_t(resolution);
    remainder = scaled % int64_t(resolution);
    if (result > 32767)
        result = 32767;
    if (result < -32767)
        result = -32767;
    return int(result);
}
static bool absolute_axis(uint64_t current, uint64_t minimum, uint64_t maximum, unsigned &value,
                          unsigned &range) {
    if (maximum <= minimum)
        return false;
    if (current < minimum)
        current = minimum;
    if (current > maximum)
        current = maximum;
    current -= minimum;
    maximum -= minimum;
    while (maximum > 0xffffffffu) {
        maximum >>= 1;
        current >>= 1;
    }
    value = unsigned(current);
    range = unsigned(maximum);
    return range != 0;
}
static uint64_t poll_firmware(void *) {
    // EFI USB host controllers deliver asynchronous reports from firmware timer
    // events. The bridge restores IF/IDT/PIC before invoking this thunk.
    services->stall(1000);
    for (unsigned i = 0; i < relative_count; ++i) {
        auto &device = relative[i];
        void *current = nullptr;
        if (!device.pointer ||
            failed(services->handle_protocol(device.handle, &PointerGuid, &current)) ||
            current != device.pointer) {
            device.pointer = nullptr;
            device.buttons = 0;
            bm_input_mouse(0, 0, buttons());
            continue;
        }
        for (unsigned n = 0; n < 32; ++n) {
            PointerState state{};
            const auto status = device.pointer->get_state(device.pointer, &state);
            if (failed(status)) {
                if (status != NotReady && device.buttons) {
                    device.buttons = 0;
                    bm_input_mouse(0, 0, buttons());
                }
                break;
            }
            const auto *mode = device.pointer->mode;
            device.buttons =
                (mode->left && state.left ? 1 : 0) | (mode->right && state.right ? 2 : 0);
            bm_input_mouse(relative_axis(state.x, mode->resolution_x, device.remainder_x),
                           relative_axis(state.y, mode->resolution_y, device.remainder_y),
                           buttons());
        }
    }
    for (unsigned i = 0; i < absolute_count; ++i) {
        auto &device = absolute[i];
        void *current = nullptr;
        if (!device.pointer ||
            failed(services->handle_protocol(device.handle, &AbsoluteGuid, &current)) ||
            current != device.pointer) {
            device.pointer = nullptr;
            device.buttons = 0;
            bm_input_mouse(0, 0, buttons());
            continue;
        }
        for (unsigned n = 0; n < 32; ++n) {
            AbsoluteState state{};
            const auto status = device.pointer->get_state(device.pointer, &state);
            if (failed(status)) {
                if (status != NotReady && device.buttons) {
                    device.buttons = 0;
                    bm_input_mouse(0, 0, buttons());
                }
                break;
            }
            const auto *mode = device.pointer->mode;
            unsigned x, y, max_x, max_y;
            if (!absolute_axis(state.x, mode->min_x, mode->max_x, x, max_x) ||
                !absolute_axis(state.y, mode->min_y, mode->max_y, y, max_y))
                continue;
            device.buttons = uint8_t(state.buttons & 3);
            bm_input_absolute(x, y, max_x, max_y, buttons());
        }
    }
    if ((++poll_count & 127) == 0)
        scan_usb();
    return 0;
}
}

namespace bm_uefi {
void keyboard_report(KeyboardState &state, const uint8_t *report, size_t size) {
    if (!report || size < 8)
        return;
    // ErrorRollOver / POSTFail / ErrorUndefined are not a release report.
    bool valid = true;
    for (unsigned i = 2; i < 8; ++i)
        if (report[i] >= 1 && report[i] <= 3)
            valid = false;
    if (valid)
        for (unsigned i = 0; i < 6; ++i)
            if (state.usages[i] && first_occurrence(state.usages, i) &&
                !contains(report + 2, state.usages[i]))
                key_change(hid_key(state.usages[i]), false);
    static constexpr uint16_t modifiers[]{0x1d, 0x2a, 0x38, 0x15b, 0x11d, 0x36, 0x138, 0x15c};
    for (unsigned i = 0; i < 8; ++i)
        if ((report[0] ^ state.modifiers) & (1u << i))
            key_change(modifiers[i], (report[0] & (1u << i)) != 0);
    state.modifiers = report[0];
    if (!valid)
        return;
    for (unsigned i = 0; i < 6; ++i)
        if (report[i + 2] && first_occurrence(report + 2, i) &&
            !contains(state.usages, report[i + 2]))
            key_change(hid_key(report[i + 2]), true);
    for (unsigned i = 0; i < 6; ++i)
        state.usages[i] = report[i + 2];
}
void release_keyboard(KeyboardState &state) {
    uint8_t release[8]{};
    keyboard_report(state, release, sizeof release);
}
bool mouse_report(const uint8_t *report, size_t size, MouseReport &result) {
    if (!report || size < 3)
        return false;
    result.dx = int(int8_t(report[1]));
    result.dy = int(int8_t(report[2]));
    result.buttons = report[0] & 7;
    return true;
}
}

extern "C" uintptr_t bm_efi_allocate(size_t bytes, uintptr_t fixed) {
    if (!services || !bytes || bytes > size_t(-1) - 4095 || (fixed && (fixed & 4095)))
        return 0;
    uint64_t address = fixed ? fixed : 0xffefffffu;
    const auto status = services->allocate_pages(fixed ? 2 : 1, 2, (bytes + 4095) / 4096, &address);
    if (failed(status))
        allocation_error(status, fixed, bytes);
    return failed(status) ? 0 : uintptr_t(address);
}
extern "C" bool bm_efi_relocate_module(uint32_t *start, uint32_t *end) {
    if (!services || !start || !end || *end <= *start || (*start & 4095))
        return false;
    const uint64_t first = *start, last = (uint64_t(*end) + 4095) & ~uint64_t(4095);
    extern char __bss_end[];
    if (first < uintptr_t(__bss_end) && last > 0x100000)
        return false;
    alignas(8) static uint8_t map[16384];
    size_t size = sizeof map, key = 0, stride = 0;
    uint32_t version = 0, kind = 0;
    if (!services->get_memory_map ||
        failed(services->get_memory_map(&size, map, &key, &stride, &version)) || stride < 40)
        return false;
    for (size_t off = 0; off + stride <= size; off += stride) {
        const auto *descriptor = map + off;
        const uint64_t lo = *reinterpret_cast<const uint64_t *>(descriptor + 8);
        const uint64_t hi = lo + *reinterpret_cast<const uint64_t *>(descriptor + 24) * 4096;
        if (lo <= first && hi >= last) {
            kind = *reinterpret_cast<const uint32_t *>(descriptor);
            break;
        }
    }
    if (kind != 1 && kind != 2 && kind != 7)
        return false;
    const auto copy = bm_efi_allocate(*end - *start, 0);
    if (!copy || uint64_t(copy) + (*end - *start) > 0xffffffffu)
        return false;
    const size_t bytes = *end - *start;
    auto *dst = reinterpret_cast<uint8_t *>(copy);
    const auto *src = reinterpret_cast<const uint8_t *>(first);
    for (size_t i = 0; i < bytes; ++i)
        dst[i] = src[i];
    if (kind != 7 && failed(services->free_pages(first, (last - first) / 4096)))
        return false;
    *start = uint32_t(copy);
    *end = uint32_t(copy + bytes);
    return true;
}
extern "C" bool bm_efi_prepare(uint32_t magic, uint32_t mbi) {
    if (magic != 0x36d76289 || !mbi)
        return false;
    const auto *info = reinterpret_cast<const uint8_t *>(uintptr_t(mbi));
    const uint32_t total = *reinterpret_cast<const uint32_t *>(info);
    if (total < 16 || total > 16 * 1024 * 1024)
        return false;
    SystemTable *system = nullptr;
    bool boot_services = false;
    for (uint32_t off = 8; off + 8 <= total;) {
        const auto *tag = info + off;
        uint32_t type = *reinterpret_cast<const uint32_t *>(tag);
        uint32_t size = *reinterpret_cast<const uint32_t *>(tag + 4);
        if (size < 8 || size > total - off)
            return false;
        if (type == 12 && size >= 16)
            system = reinterpret_cast<SystemTable *>(*reinterpret_cast<const uint64_t *>(tag + 8));
        if (type == 18)
            boot_services = true;
        if (!type)
            break;
        off = (off + size + 7) & ~7u;
    }
    if (!boot_services || !system || system->header.signature != 0x5453595320494249ull ||
        system->header.size < sizeof(SystemTable) || !system->boot_services)
        return false;
    services = system->boot_services;
    if (services->header.signature != 0x56524553544f4f42ull ||
        services->header.size < sizeof(BootServices) || !services->allocate_pages ||
        !services->stall || !services->locate_handle_buffer || !services->handle_protocol ||
        !services->free_pool) {
        services = nullptr;
        return false;
    }
    if (!bm_efi_reserve_arenas(mbi)) {
        bm_print("BAREMETAL_EFI arena_reservation_failed; refusing to overwrite firmware\n");
        services = nullptr;
        return false;
    }
    cache_framebuffer();
    if (services->watchdog && failed(services->watchdog(0, 0, 0, nullptr)))
        bm_print("BAREMETAL_EFI watchdog_disable_failed\n");
#if BM_ENABLE_CONSOLE
    (void)detach_native_uart();
#endif
    // Native i8042 and raw USB keyboards coexist. Relinquish firmware's i8042
    // ownership independently of USB presence, before caching pointer handles.
    if (BM_INPUT_PS2)
        ps2_owned = detach_i8042();
    if (BM_INPUT_UEFI) {
        scan_pointers();
        scan_usb();
    }
    prepared = true;
    unsigned keyboards = 0, mice = 0;
    for (const auto &device : usb)
        if (device.active)
            device.kind == 1 ? ++keyboards : ++mice;
    count_log("BAREMETAL_EFI usb_keyboards=", keyboards);
    count_log("BAREMETAL_EFI usb_mice=", mice);
    count_log("BAREMETAL_EFI relative_pointers=", relative_count);
    count_log("BAREMETAL_EFI absolute_pointers=", absolute_count);
    if (BM_INPUT_PS2 && ps2_owned)
        bm_print("BAREMETAL_EFI keyboard=PS2_native_with_USB_coexistence\n");
    bm_print("EFI_INPUT_READY\n");
    return true;
}
extern "C" bool bm_efi_has_keyboard() {
    for (const auto &device : usb)
        if (device.active && device.kind == 1 && !device.faulted)
            return true;
    return false;
}
extern "C" bool bm_efi_ps2_owned() { return ps2_owned; }
extern "C" bool bm_efi_framebuffer(void *output) {
    if (!output || !cached_framebuffer.address)
        return false;
    *static_cast<FramebufferInfo *>(output) = cached_framebuffer;
    return true;
}
extern "C" void bm_efi_input_poll() {
    if (prepared)
        bm_efi_invoke(poll_firmware, nullptr);
}
