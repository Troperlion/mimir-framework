#include "../runtime/console.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
struct Session {
    std::string input, output;
    size_t position = 0;
    unsigned empty_polls = 0;
};
int read(void *context) {
    auto &session = *static_cast<Session *>(context);
    if (session.empty_polls) {
        --session.empty_polls;
        return -1;
    }
    return session.position == session.input.size()
               ? -2
               : static_cast<unsigned char>(session.input[session.position++]);
}
void write(void *context, const char *data, size_t count) {
    static_cast<Session *>(context)->output.append(data, count);
}
void lines() {
    Session session{"abz\bcd\x1b[A\x1b[3~\r\nnext\n"};
    session.empty_polls = 7;
    bm_console::Io io{read, write, &session};
    char line[5];
    assert(bm_console::readline(io, line, sizeof line) == 4);
    assert(std::string(line) == "abcd");
    assert(bm_console::readline(io, line, sizeof line) == 4);
    assert(std::string(line) == "next");
    assert(bm_console::readline(io, line, sizeof line) == bm_console::cancelled);
    Session overflow{"123456789\n"};
    bm_console::Io limited{read, write, &overflow};
    char canary[6] = {'x', 'x', 'x', 'x', 'x', '!'};
    assert(bm_console::readline(limited, canary, 5) == 4);
    assert(std::string(canary) == "1234");
    assert(canary[5] == '!');
    assert(overflow.output.find('\a') != std::string::npos);
    Session cancel{std::string(1, char(3))};
    bm_console::Io cancelled{read, write, &cancel};
    assert(bm_console::readline(cancelled, line, sizeof line) == bm_console::cancelled);
    Session eof{std::string(1, char(4))};
    bm_console::Io ended{read, write, &eof};
    assert(bm_console::readline(ended, line, sizeof line) == bm_console::cancelled);
    assert(bm_console::readline(ended, line, 0) == bm_console::cancelled);
    std::cout << "MIMIR_CONSOLE_LINE_EDITOR_OK bounded CRLF arrows backspace EOF\n";
}
void menu() {
    Session session{"3\r\n\r\n2\r\n--lua /firmware/custom.lua\r\n1\r\n"};
    bm_console::Io io{read, write, &session};
    char command[128] = "mimir --help";
    assert(bm_console::boot_menu(io, command, sizeof command, "CPU: portable; network: e1000\r\n"));
    assert(std::string(command) == "--lua /firmware/custom.lua");
    assert(session.output.find("CPU: portable; network: e1000") != std::string::npos);
    Session lua{"l\n"};
    bm_console::Io native{read, write, &lua};
    assert(bm_console::boot_menu(native, command, sizeof command, nullptr));
    assert(std::string(command) == "mimir --lua /firmware/console.lua");
    Session quit{"q\n"};
    bm_console::Io stopped{read, write, &quit};
    assert(!bm_console::boot_menu(stopped, command, sizeof command, nullptr));
    Session small{"l\nq\n"};
    bm_console::Io tiny{read, write, &small};
    char short_command[6] = "mimir";
    assert(!bm_console::boot_menu(tiny, short_command, sizeof short_command, nullptr));
    assert(std::string(short_command) == "mimir");
    std::cout << "MIMIR_CONSOLE_BOOT_MENU_OK edits_real_command Lua_entry capabilities cancel\n";
}
void framebuffer() {
    for (unsigned bpp : {24u, 32u}) {
        constexpr unsigned width = 64, height = 60;
        const unsigned pitch = width * (bpp / 8) + 13;
        std::vector<unsigned char> pixels(32 + pitch * height + 32, 0xa5);
        bm_console::Framebuffer framebuffer{
            pixels.data() + 32,         width, height, pitch, bpp, uint8_t(bpp == 24 ? 0 : 16), 8,
            uint8_t(bpp == 24 ? 16 : 0)};
        bm_console::Terminal terminal;
        assert(terminal.attach(framebuffer));
        assert(terminal.columns() == 4 && terminal.rows() == 3);
        auto blank = pixels;
        terminal.write("ABCD\nEF\nGH", 10);
        assert(pixels != blank); // Actual atlas pixels have been rendered.
        terminal.write("\nIJ", 3);
        auto scrolled = pixels;
        terminal.clear();
        terminal.write("EF\nGH\nIJ", 8);
        assert(pixels == scrolled);
        terminal.write("\x1b[2J\x1b[H", 7);
        assert(pixels == blank);
        terminal.write("Mimir - \xc3\xa9", 10); // Latin-1 glyph through real UTF-8 decoding.
        for (size_t i = 0; i < 32; ++i) {
            assert(pixels[i] == 0xa5);
            assert(pixels[pixels.size() - i - 1] == 0xa5);
        }
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = width * (bpp / 8); x < pitch; ++x)
                assert(pixels[32 + y * pitch + x] == 0xa5);
        auto before = pixels;
        auto invalid = framebuffer;
        invalid.green_position = invalid.red_position;
        assert(!terminal.attach(invalid));
        terminal.write("ignored", 7);
        assert(pixels == before);
        invalid = framebuffer;
        invalid.pitch = width;
        assert(!terminal.attach(invalid));
        invalid = framebuffer;
        invalid.bpp = 16;
        assert(!terminal.attach(invalid));
    }
    std::cout << "MIMIR_FRAMEBUFFER_CONSOLE_OK 24bpp 32bpp RGB scroll ANSI UTF8 padding bounds\n";
}
}
int main() {
    lines();
    menu();
    framebuffer();
}
