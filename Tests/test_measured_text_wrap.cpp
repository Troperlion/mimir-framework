#ifdef NDEBUG
#undef NDEBUG
#endif
#include "viz/MeasuredTextWrap.hpp"
#include <cassert>
#include <iostream>
int main() {
    std::string input;
    for (size_t i = 0; i < 20000; ++i)
        input += "culture française Ω été ";
    input += '\n';
    input += std::string(300000, 'x');
    size_t measured = 0, calls = 0, lines = 0;
    std::string joined;
    MimirViz::wrapMeasuredUtf8(
        input, 80.f,
        [&](const std::string &s) {
            measured += s.size();
            ++calls;
            size_t glyphs = 0;
            for (unsigned char c : s)
                if ((c & 0xc0) != 0x80)
                    ++glyphs;
            return float(glyphs);
        },
        [&](const std::string &s) {
            assert(s.empty() || (static_cast<unsigned char>(s.front()) & 0xc0) != 0x80);
            joined += s;
            ++lines;
        });
    auto expected = input;
    expected.erase(expected.find('\n'), 1);
    assert(joined == expected && lines > 5000);
    assert(measured < input.size() * 20); // No per-character growing-prefix scans.
    std::vector<std::string> empty;
    MimirViz::wrapMeasuredUtf8(
        "\nΩ\n", 0.f, [](const std::string &s) { return float(s.size()); },
        [&](std::string s) { empty.push_back(s); });
    assert((empty == std::vector<std::string>{"", "Ω"}));
    std::vector<std::string> complete, paged;
    auto measure = [](const std::string &value) { return float(value.size()); };
    const std::string cases = "\nΩ été\n\n" + std::string(10000, 'x') + "\nfin";
    MimirViz::wrapMeasuredUtf8(cases, 40.f, measure,
                               [&](std::string value) { complete.push_back(std::move(value)); });
    size_t cursor = 0, end = size_t(-1);
    while (cursor < cases.size()) {
        size_t emitted = 0;
        const size_t next = MimirViz::wrapMeasuredUtf8Page(
            cases, 40.f, measure,
            [&](std::string value) {
                paged.push_back(std::move(value));
                ++emitted;
            },
            cursor, 3, &end);
        assert(next > cursor && emitted <= 3);
        cursor = next;
    }
    assert(paged == complete);
    std::cout
        << "MEASURED_WRAP_OK UTF8, newlines, long unbroken text, bounded measurement work; calls="
        << calls << "\n";
}
