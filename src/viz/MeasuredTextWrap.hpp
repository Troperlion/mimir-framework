#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace MimirViz {
// Measure bounded line prefixes, never every growing prefix of a whole
// reference. Only the current line UTF-8 boundaries are stored; long paragraphs and
// tokens remain fully accessible without quadratic rescanning.
template <class Measure, class Emit>
size_t wrapMeasuredUtf8Page(const std::string &value, float width, Measure measure, Emit emit,
                            size_t start, size_t max_lines, size_t *paragraph_end = nullptr) {
    std::vector<size_t> offsets;
    size_t paragraph = std::min(start, value.size()), emitted = 0;
    if (!max_lines)
        return paragraph;
    while (paragraph < value.size()) {
        size_t end;
        if (paragraph_end && *paragraph_end >= paragraph && *paragraph_end <= value.size())
            end = *paragraph_end;
        else {
            const auto newline = value.find('\n', paragraph);
            end = newline == std::string::npos ? value.size() : newline;
            if (paragraph_end)
                *paragraph_end = end;
        }
        const auto newline = end < value.size() ? end : std::string::npos;
        if (end == paragraph) {
            emit(std::string{});
            if (++emitted >= max_lines)
                return newline == std::string::npos ? end : end + 1;
        }
        for (size_t begin = paragraph; begin < end;) {
            offsets.clear();
            offsets.push_back(begin);
            auto ensure = [&](size_t n) {
                while (offsets.size() <= n && offsets.back() < end) {
                    const auto i = offsets.back();
                    const auto lead = static_cast<unsigned char>(value[i]);
                    size_t bytes =
                        lead < 128
                            ? 1
                            : ((lead & 0xe0) == 0xc0
                                   ? 2
                                   : ((lead & 0xf0) == 0xe0 ? 3 : ((lead & 0xf8) == 0xf0 ? 4 : 1)));
                    if (i + bytes > end)
                        bytes = 1;
                    for (size_t j = 1; j < bytes; ++j)
                        if ((static_cast<unsigned char>(value[i + j]) & 0xc0) != 0x80) {
                            bytes = 1;
                            break;
                        }
                    offsets.push_back(i + bytes);
                }
                return std::min(n, offsets.size() - 1);
            };
            auto text = [&](size_t n) { return value.substr(begin, offsets[n] - begin); };
            size_t good = 0, bad = ensure(1);
            while (measure(text(bad)) <= width) {
                good = bad;
                if (offsets[bad] == end)
                    break;
                bad = ensure(bad * 2);
            }
            if (good < bad) {
                size_t low = good + 1, high = bad - 1;
                while (low <= high) {
                    const auto middle = low + (high - low) / 2;
                    if (measure(text(middle)) <= width) {
                        good = middle;
                        low = middle + 1;
                    } else
                        high = middle - 1;
                }
            }
            const auto n = std::max<size_t>(1, good);
            emit(text(n));
            begin = offsets[n];
            if (++emitted >= max_lines)
                return begin == end && newline != std::string::npos ? end + 1 : begin;
        }
        paragraph = newline == std::string::npos ? end : end + 1;
    }
    return value.size();
}
template <class Measure, class Emit>
void wrapMeasuredUtf8(const std::string &value, float width, Measure measure, Emit emit) {
    (void)wrapMeasuredUtf8Page(value, width, measure, emit, 0, size_t(-1));
}
}
