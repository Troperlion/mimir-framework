#include <ft2build.h>
#include FT_FREETYPE_H
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: generate FONT.ttf OUTPUT.hpp\n");
        return 1;
    }
    FT_Library library;
    FT_Face face;
    if (FT_Init_FreeType(&library) || FT_New_Face(library, argv[1], 0, &face) ||
        FT_Set_Pixel_Sizes(face, 0, 48))
        return 2;
    FILE *out = std::fopen(argv[2], "w");
    if (!out)
        return 3;
    std::set<unsigned> codepoints;
    for (unsigned c = 32; c < 256; ++c)
        codepoints.insert(c);
    for (unsigned c = 0x2654; c <= 0x265f; ++c)
        codepoints.insert(c);
    for (unsigned c : {0x152, 0x153, 0x2013, 0x2014, 0x2018, 0x2019, 0x2026, 0x2190, 0x2191, 0x2192,
                       0x2193, 0x2212, 0x25cf, 0x2713})
        codepoints.insert(c);
    std::fprintf(
        out,
        "// Generated from DejaVu Sans at 48 pixels; see LICENSE.txt and generate.cpp.\n#pragma once\n#include <cstdint>\nnamespace arcade_font {\nstruct Glyph {std::uint32_t codepoint,offset;std::uint8_t width,height;std::int8_t left,top;std::uint8_t advance;};\ninline constexpr int pixel_size=48,ascender=%ld,line_height=%ld;\ninline constexpr std::uint8_t pixels[]={\n",
        face->size->metrics.ascender / 64, face->size->metrics.height / 64);
    struct Record {
        unsigned codepoint, offset, width, height;
        int left, top;
        unsigned advance;
    };
    std::vector<Record> records;
    unsigned offset = 0;
    for (unsigned c : codepoints) {
        if (FT_Load_Char(face, c, FT_LOAD_RENDER))
            continue;
        auto &b = face->glyph->bitmap;
        records.push_back({c, offset, b.width, b.rows, face->glyph->bitmap_left,
                           face->glyph->bitmap_top, unsigned(face->glyph->advance.x / 64)});
        for (unsigned y = 0; y < b.rows; ++y)
            for (unsigned x = 0; x < b.width; ++x) {
                std::fprintf(out, "%u,", b.buffer[y * b.pitch + x]);
                if (++offset % 32 == 0)
                    std::fputc('\n', out);
            }
    }
    std::fprintf(out, "\n};\ninline constexpr Glyph glyphs[]={\n");
    for (auto g : records)
        std::fprintf(out, "{%u,%u,%u,%u,%d,%d,%u},\n", g.codepoint, g.offset, g.width, g.height,
                     g.left, g.top, g.advance);
    std::fprintf(
        out,
        "};\ninline const Glyph& lookup(std::uint32_t c){for(const auto& g:glyphs)if(g.codepoint==c)return g;return glyphs['?'-32];}\n}\n");
    std::fclose(out);
    FT_Done_Face(face);
    FT_Done_FreeType(library);
}
