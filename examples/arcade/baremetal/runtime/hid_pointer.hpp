#pragma once
// SPDX-License-Identifier: GPL-2.0-only
// Bounded HID report-descriptor decoding for single-pointer USB devices.
// No allocation, libc, controller access or firmware calls are required.
#include <stddef.h>
#include <stdint.h>

namespace bm_hid {
inline constexpr size_t MaxDescriptorBytes = 4096;
inline constexpr size_t MaxReportBytes = 128;

struct PointerField {
    uint16_t bit_offset = 0;
    uint8_t bit_size = 0;
    bool present = false, relative = false;
    int64_t logical_min = 0, logical_max = 0;
};
struct PointerLayout {
    PointerField x{}, y{}, buttons[3]{};
    uint16_t report_bytes = 0;
    uint8_t report_id = 0;
    bool has_report_id = false, absolute = false;
};
struct PointerReport {
    int32_t dx = 0, dy = 0;
    uint32_t x = 0, y = 0, max_x = 0, max_y = 0;
    unsigned buttons = 0;
    bool absolute = false;
};

namespace detail {
struct Globals {
    uint32_t page = 0, report_size = 0, report_count = 0;
    int64_t logical_min = 0, logical_max = 0;
    uint8_t report_id = 0;
};
struct Locals {
    uint32_t usages[32]{};
    unsigned count = 0;
    uint32_t minimum = 0, maximum = 0;
    bool has_minimum = false, has_maximum = false;
    uint32_t usage(unsigned index) const {
        if (index < count)
            return usages[index];
        if (has_minimum && has_maximum && minimum <= maximum) {
            const uint32_t offset = index - count;
            return offset <= maximum - minimum ? minimum + offset : maximum;
        }
        return count ? usages[count - 1] : 0;
    }
};
struct Candidate {
    PointerLayout layout{};
    uint32_t bits = 0;
    uint8_t id = 0;
};
inline int64_t signed_item(uint32_t value, unsigned bytes) {
    const unsigned bits = bytes * 8;
    return bits && (uint64_t(value) & (uint64_t(1) << (bits - 1)))
               ? int64_t(value) - (int64_t(1) << bits)
               : int64_t(value);
}
inline bool field_value(const PointerField &field, const uint8_t *bytes, size_t size,
                        int64_t &value) {
    if (!field.present || !field.bit_size || field.bit_size > 32 ||
        uint32_t(field.bit_offset) + field.bit_size > size * 8)
        return false;
    uint32_t raw = 0;
    for (unsigned bit = 0; bit < field.bit_size; ++bit) {
        const unsigned position = field.bit_offset + bit;
        raw |= uint32_t((bytes[position / 8] >> (position % 8)) & 1) << bit;
    }
    value = raw;
    if (field.logical_min < 0 && (uint64_t(raw) & (uint64_t(1) << (field.bit_size - 1))))
        value -= int64_t(1) << field.bit_size;
    return value >= field.logical_min && value <= field.logical_max;
}
inline bool assign(PointerField &field, const Globals &global, uint32_t bit_offset, bool relative) {
    if (field.present || !global.report_size || global.report_size > 32 ||
        global.logical_max < global.logical_min)
        return false;
    field.bit_offset = uint16_t(bit_offset);
    field.bit_size = uint8_t(global.report_size);
    field.present = true;
    field.relative = relative;
    field.logical_min = global.logical_min;
    field.logical_max = global.logical_max;
    return true;
}
}

// One complete X/Y input report is selected. Other report IDs are ignored by
// decode_pointer_report; split-coordinate/button reports are unsupported.
// A rejected descriptor always clears the output layout.
inline bool parse_pointer_descriptor(const uint8_t *bytes, size_t size, PointerLayout &out) {
    out = PointerLayout{};
    if (!bytes || !size || size > MaxDescriptorBytes)
        return false;
    detail::Globals global{}, stack[4]{};
    unsigned stack_size = 0;
    detail::Locals local{};
    detail::Candidate reports[16]{};
    unsigned report_count = 1;
    bool collections[8]{};
    unsigned depth = 0;
    bool report_ids = false;
    for (size_t position = 0; position < size;) {
        const uint8_t prefix = bytes[position++];
        if (prefix == 0xfe)
            return false; // Long items are outside this parser's scope.
        const unsigned count = (prefix & 3) == 3 ? 4 : prefix & 3;
        const unsigned type = (prefix >> 2) & 3, tag = prefix >> 4;
        if (count > size - position)
            return false;
        uint32_t value = 0;
        for (unsigned i = 0; i < count; ++i)
            value |= uint32_t(bytes[position++]) << (8 * i);
        if (type == 1) {
            switch (tag) {
            case 0:
                if (!count || value > 0xffff)
                    return false;
                global.page = value;
                break;
            case 1:
                if (!count)
                    return false;
                global.logical_min = detail::signed_item(value, count);
                break;
            case 2:
                if (!count)
                    return false;
                global.logical_max =
                    global.logical_min < 0 ? detail::signed_item(value, count) : value;
                break;
            case 7:
                if (!count || value > MaxReportBytes * 8)
                    return false;
                global.report_size = value;
                break;
            case 8:
                if (count != 1 || !value || value > 255 || reports[0].bits)
                    return false;
                global.report_id = uint8_t(value);
                report_ids = true;
                break;
            case 9:
                if (!count || value > MaxReportBytes * 8)
                    return false;
                global.report_count = value;
                break;
            case 10:
                if (count || stack_size == 4)
                    return false;
                stack[stack_size++] = global;
                break;
            case 11:
                if (count || !stack_size)
                    return false;
                global = stack[--stack_size];
                break;
            default:
                break; // Physical units do not change report bit offsets.
            }
            continue;
        }
        if (type == 2) {
            const uint32_t usage = count == 4 ? value : (global.page << 16) | value;
            if (tag == 0) {
                if (!count || local.count == 32)
                    return false;
                local.usages[local.count++] = usage;
            } else if (tag == 1) {
                if (!count || local.has_minimum)
                    return false;
                local.minimum = usage;
                local.has_minimum = true;
            } else if (tag == 2) {
                if (!count || local.has_maximum)
                    return false;
                local.maximum = usage;
                local.has_maximum = true;
            } else if (tag == 10)
                return false; // Delimited alternatives need a larger parser.
            continue;
        }
        if (type != 0)
            return false;
        if (local.has_minimum != local.has_maximum ||
            (local.has_minimum &&
             (local.minimum > local.maximum || (local.minimum >> 16) != (local.maximum >> 16))))
            return false;
        if (tag == 10) {
            if (count != 1 || depth == 8)
                return false;
            const uint32_t usage = local.usage(0);
            collections[depth] =
                (depth && collections[depth - 1]) || usage == 0x10001 || usage == 0x10002;
            ++depth;
        } else if (tag == 12) {
            if (count || !depth)
                return false;
            --depth;
        } else if (tag == 8) {
            if (!count || !global.report_size || !global.report_count ||
                (report_ids && !global.report_id))
                return false;
            unsigned index = 0;
            while (index < report_count && reports[index].id != global.report_id)
                ++index;
            if (index == report_count) {
                if (report_count == 16)
                    return false;
                reports[report_count++].id = global.report_id;
            }
            auto &report = reports[index];
            const uint64_t bits = uint64_t(global.report_size) * global.report_count;
            if (bits > MaxReportBytes * 8 || report.bits + bits > MaxReportBytes * 8)
                return false;
            if (depth && collections[depth - 1] && !(value & 1) && !(value & 2)) {
                for (uint32_t item = 0; item < global.report_count; ++item) {
                    const uint32_t usage = local.usage(item);
                    if ((usage >> 16) == 9 || usage == 0x10030 || usage == 0x10031)
                        return false; // Pointer/button arrays need stateful usage decoding.
                }
            }
            if (depth && collections[depth - 1] && !(value & 1) && (value & 2)) {
                for (uint32_t item = 0; item < global.report_count; ++item) {
                    const uint32_t usage = local.usage(item);
                    const uint32_t bit = report.bits + item * global.report_size;
                    PointerField *field = usage == 0x10030   ? &report.layout.x
                                          : usage == 0x10031 ? &report.layout.y
                                                             : nullptr;
                    if ((usage >> 16) == 9 && (usage & 0xffff) >= 1 && (usage & 0xffff) <= 3)
                        field = &report.layout.buttons[(usage & 0xffff) - 1];
                    if (field && !detail::assign(*field, global, bit, value & 4))
                        return false;
                }
            }
            report.bits += uint32_t(bits);
        } else if (tag != 9 && tag != 11)
            return false;         // Output/Feature do not affect input offsets.
        local = detail::Locals{}; // Local items apply to one main item only.
    }
    if (depth || stack_size)
        return false;
    for (unsigned i = 0; i < report_count; ++i) {
        auto candidate = reports[i].layout;
        if (!candidate.x.present || !candidate.y.present)
            continue;
        if (candidate.x.relative != candidate.y.relative ||
            candidate.x.logical_max <= candidate.x.logical_min ||
            candidate.y.logical_max <= candidate.y.logical_min)
            return false;
        if (!candidate.buttons[0].present && !candidate.buttons[1].present &&
            !candidate.buttons[2].present)
            for (unsigned other = 0; other < report_count; ++other)
                for (const auto &button : reports[other].layout.buttons)
                    if (button.present)
                        return false; // Do not invent releases for a separate report.
        candidate.absolute = !candidate.x.relative;
        candidate.report_id = reports[i].id;
        candidate.has_report_id = report_ids;
        candidate.report_bytes = uint16_t((reports[i].bits + 7) / 8 + (report_ids ? 1 : 0));
        if (!candidate.report_bytes || candidate.report_bytes > MaxReportBytes)
            return false;
        if (candidate.absolute &&
            (candidate.x.logical_max - candidate.x.logical_min > 0xffffffffll ||
             candidate.y.logical_max - candidate.y.logical_min > 0xffffffffll))
            return false;
        out = candidate;
        return true;
    }
    return false;
}

// On failure, leave the caller's previous report intact. A short packet or a
// different report ID must never be treated as an all-buttons-released packet.
inline bool decode_pointer_report(const PointerLayout &layout, const uint8_t *bytes, size_t size,
                                  PointerReport &out) {
    if (!bytes || !layout.report_bytes || size < layout.report_bytes || size > MaxReportBytes)
        return false;
    if (layout.has_report_id) {
        if (bytes[0] != layout.report_id)
            return false;
        ++bytes;
        --size;
    }
    int64_t x = 0, y = 0;
    if (!detail::field_value(layout.x, bytes, size, x) ||
        !detail::field_value(layout.y, bytes, size, y))
        return false;
    PointerReport result{};
    result.absolute = layout.absolute;
    if (layout.absolute) {
        const int64_t max_x = layout.x.logical_max - layout.x.logical_min;
        const int64_t max_y = layout.y.logical_max - layout.y.logical_min;
        if (max_x <= 0 || max_y <= 0 || max_x > 0xffffffffll || max_y > 0xffffffffll)
            return false;
        result.x = uint32_t(x - layout.x.logical_min);
        result.y = uint32_t(y - layout.y.logical_min);
        result.max_x = uint32_t(max_x);
        result.max_y = uint32_t(max_y);
    } else {
        if (x < -0x80000000ll || x > 0x7fffffffll || y < -0x80000000ll || y > 0x7fffffffll)
            return false;
        result.dx = int32_t(x);
        result.dy = int32_t(y);
    }
    for (unsigned i = 0; i < 3; ++i) {
        if (!layout.buttons[i].present)
            continue;
        int64_t button = 0;
        if (!detail::field_value(layout.buttons[i], bytes, size, button))
            return false;
        if (button)
            result.buttons |= 1u << i;
    }
    out = result;
    return true;
}
}
