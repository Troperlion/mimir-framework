#include "console.hpp"
#include "../../examples/arcade/baremetal/graphics/font/glyphs.hpp"

namespace bm_console {
namespace {
size_t length(const char *text) {
    size_t count = 0;
    while (text && text[count])
        ++count;
    return count;
}
void output(const Io &io, const char *text) {
    if (io.write)
        io.write(io.context, text, length(text));
}
constexpr uint32_t CellWidth = 16, CellHeight = 20;
constexpr unsigned FontScale =
    arcade_font::pixel_size > 16 ? (arcade_font::pixel_size + 15) / 16 : 1;
constexpr uint32_t Background = 0x101827, Foreground = 0xe7edf5;
}

size_t readline(const Io &io, char *buffer, size_t capacity, bool echo) {
    if (!buffer || !capacity || !io.read)
        return cancelled;
    size_t used = 0;
    buffer[0] = 0;
    unsigned escape = 0;
    for (;;) {
        int value = io.read(io.context);
        if (value == -1) {
            asm volatile("" ::: "memory");
            continue;
        }
        if (value < 0)
            return cancelled;
        unsigned char c = static_cast<unsigned char>(value);
        if (io.swallow_lf) {
            io.swallow_lf = false;
            if (c == '\n')
                continue;
        }
        if (c == 3 || (c == 4 && used == 0)) {
            if (echo)
                output(io, "^C\r\n");
            return cancelled;
        }
        if (escape) {
            if (escape == 1)
                escape = (c == '[' || c == 'O') ? 2 : 0;
            else if (c >= 0x40 && c <= 0x7e)
                escape = 0;
            continue;
        }
        if (c == 27) {
            escape = 1;
            continue;
        }
        if (c == '\r' || c == '\n') {
            io.swallow_lf = c == '\r';
            if (echo)
                output(io, "\r\n");
            return used;
        }
        if (c == 8 || c == 127) {
            if (used) {
                buffer[--used] = 0;
                if (echo)
                    output(io, "\b \b");
            }
            continue;
        }
        if (c < 32 || c == 127)
            continue;
        if (used + 1 == capacity) {
            if (echo)
                output(io, "\a");
            continue;
        }
        buffer[used++] = static_cast<char>(c);
        buffer[used] = 0;
        if (echo && io.write)
            io.write(io.context, reinterpret_cast<const char *>(&c), 1);
    }
}

bool boot_menu(const Io &io, char *command, size_t capacity, const char *summary) {
    if (!command || !capacity || !io.read || !io.write)
        return false;
    size_t current = 0;
    while (current < capacity && command[current])
        ++current;
    if (current == capacity)
        return false;
    char choice[16], edited[2048];
    for (;;) {
        output(io, "\x1b[2J\x1b[HMimir bare metal - console interactive\r\n\r\n");
        output(io, "1  Executer le programme\r\n2  Modifier la ligne de commande\r\n");
        output(
            io,
            "3  Afficher le materiel et les services\r\nl  Console Lua native\r\nq  Arreter\r\n\r\n");
        output(io, "Commande : ");
        output(io, command);
        output(io, "\r\nChoix [1] : ");
        size_t count = readline(io, choice, sizeof choice);
        if (count == cancelled)
            return false;
        if (count == 0 || (count == 1 && choice[0] == '1')) {
            output(io, "Lancement du programme natif...\r\n");
            return true;
        }
        if (count == 1 && (choice[0] == 'q' || choice[0] == 'Q'))
            return false;
        if (count == 1 && (choice[0] == 'l' || choice[0] == 'L')) {
            constexpr char lua[] = "mimir --lua /firmware/console.lua";
            if (sizeof lua > capacity) {
                output(io, "Tampon de commande insuffisant.\r\n");
                continue;
            }
            for (size_t i = 0; i < sizeof lua; ++i)
                command[i] = lua[i];
            output(io, "Lancement de la console Lua native...\r\n");
            return true;
        }
        if (count == 1 && choice[0] == '2') {
            output(io, "Commande complete ou arguments --lua... (vide = conserver) :\r\n> ");
            size_t maximum = capacity < sizeof edited ? capacity : sizeof edited;
            count = readline(io, edited, maximum);
            if (count == cancelled)
                continue;
            if (count)
                for (size_t i = 0; i <= count; ++i)
                    command[i] = edited[i];
            continue;
        }
        if (count == 1 && choice[0] == '3') {
            output(io, "\r\n");
            output(io, summary ? summary : "Aucun profil materiel fourni.\r\n");
            output(io, "\r\nEntree pour revenir au menu : ");
            if (readline(io, choice, sizeof choice) == cancelled)
                return false;
            continue;
        }
        output(io, "Choix inconnu.\r\n");
    }
}

bool Terminal::attach(const Framebuffer &buffer) {
    columns_ = rows_ = 0;
    if (!buffer.address || (buffer.bpp != 24 && buffer.bpp != 32) || buffer.width < CellWidth ||
        buffer.height < CellHeight || uint64_t(buffer.width) * (buffer.bpp / 8) > buffer.pitch ||
        uint64_t(buffer.pitch) * buffer.height > static_cast<size_t>(-1))
        return false;
    const uint8_t positions[] = {buffer.red_position, buffer.green_position, buffer.blue_position};
    for (unsigned i = 0; i < 3; ++i) {
        if (positions[i] > buffer.bpp - 8)
            return false;
        for (unsigned j = 0; j < i; ++j)
            if ((positions[i] > positions[j] ? positions[i] - positions[j]
                                             : positions[j] - positions[i]) < 8)
                return false;
    }
    buffer_ = buffer;
    columns_ = buffer.width / CellWidth;
    rows_ = buffer.height / CellHeight;
    clear();
    return true;
}

void Terminal::pixel(uint32_t x, uint32_t y, uint32_t color) {
    if (x >= buffer_.width || y >= buffer_.height)
        return;
    uint32_t packed = ((color >> 16) & 255) << buffer_.red_position |
                      ((color >> 8) & 255) << buffer_.green_position |
                      (color & 255) << buffer_.blue_position;
    auto address = static_cast<volatile uint8_t *>(buffer_.address) + size_t(y) * buffer_.pitch +
                   size_t(x) * (buffer_.bpp / 8);
    for (unsigned i = 0; i < buffer_.bpp / 8; ++i)
        address[i] = static_cast<uint8_t>(packed >> (8 * i));
}
void Terminal::rectangle(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color) {
    for (uint32_t yy = y; yy < y + h && yy < buffer_.height; ++yy)
        for (uint32_t xx = x; xx < x + w && xx < buffer_.width; ++xx)
            pixel(xx, yy, color);
}
void Terminal::clear() {
    if (!columns_ || !rows_)
        return;
    rectangle(0, 0, buffer_.width, buffer_.height, Background);
    column_ = row_ = 0;
    escape_ = parameter_ = continuation_ = 0;
    params_[0] = params_[1] = 0;
    utf8_ = 0;
}
void Terminal::advance_line() {
    column_ = 0;
    if (++row_ < rows_)
        return;
    auto pixels = static_cast<volatile uint8_t *>(buffer_.address);
    const size_t row_bytes = size_t(buffer_.width) * (buffer_.bpp / 8);
    const uint32_t visible_height = rows_ * CellHeight;
    for (uint32_t y = 0; y + CellHeight < visible_height; ++y)
        for (size_t x = 0; x < row_bytes; ++x)
            pixels[size_t(y) * buffer_.pitch + x] =
                pixels[size_t(y + CellHeight) * buffer_.pitch + x];
    row_ = rows_ - 1;
    rectangle(0, row_ * CellHeight, buffer_.width, CellHeight, Background);
}
void Terminal::erase_cell() {
    rectangle(column_ * CellWidth, row_ * CellHeight, CellWidth, CellHeight, Background);
}
void Terminal::character(uint32_t c) {
    if (c == '\r') {
        column_ = 0;
        return;
    }
    if (c == '\n') {
        advance_line();
        return;
    }
    if (c == '\b') {
        if (column_)
            --column_;
        return;
    }
    if (c == '\t') {
        unsigned spaces = 4 - column_ % 4;
        while (spaces--)
            character(' ');
        return;
    }
    if (c < 32)
        return;
    if (column_ == columns_)
        advance_line();
    erase_cell();
    const auto &glyph = arcade_font::lookup(c);
    const unsigned w = (glyph.width + FontScale - 1) / FontScale,
                   h = (glyph.height + FontScale - 1) / FontScale;
    const int left = (int(CellWidth) - int(w)) / 2;
    const int top = 15 - (int(glyph.top) + int(FontScale) - 1) / int(FontScale);
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            unsigned alpha =
                arcade_font::pixels[glyph.offset + (y * FontScale) * glyph.width + x * FontScale];
            int dx = left + int(x), dy = top + int(y);
            if (dx < 0 || dx >= int(CellWidth) || dy < 0 || dy >= int(CellHeight))
                continue;
            uint32_t color = 0;
            for (unsigned shift = 0; shift < 24; shift += 8) {
                unsigned bg = (Background >> shift) & 255, fg = (Foreground >> shift) & 255;
                color |= ((bg * (255 - alpha) + fg * alpha + 127) / 255) << shift;
            }
            pixel(column_ * CellWidth + unsigned(dx), row_ * CellHeight + unsigned(dy), color);
        }
    }
    ++column_;
}
void Terminal::byte(unsigned char c) {
    if (escape_ == 1) {
        escape_ = c == '[' ? 2 : 0;
        parameter_ = 0;
        params_[0] = params_[1] = 0;
        return;
    }
    if (escape_ == 2) {
        if (c >= '0' && c <= '9') {
            if (params_[parameter_] < 1000)
                params_[parameter_] = params_[parameter_] * 10 + c - '0';
            return;
        }
        if (c == ';') {
            parameter_ = 1;
            return;
        }
        if (c == 'J' && (params_[0] == 0 || params_[0] == 2))
            clear();
        else if (c == 'H' || c == 'f') {
            row_ = params_[0] > 0 ? params_[0] - 1 : 0;
            column_ = params_[1] > 0 ? params_[1] - 1 : 0;
            if (row_ >= rows_)
                row_ = rows_ - 1;
            if (column_ >= columns_)
                column_ = columns_ - 1;
        } else if (c == 'K') {
            rectangle(column_ * CellWidth, row_ * CellHeight, buffer_.width - column_ * CellWidth,
                      CellHeight, Background);
        }
        escape_ = 0;
        return;
    }
    if (c == 27) {
        continuation_ = 0;
        escape_ = 1;
        return;
    }
    if (continuation_) {
        if ((c & 0xc0) == 0x80) {
            utf8_ = (utf8_ << 6) | (c & 63);
            if (--continuation_ == 0)
                character(utf8_);
            return;
        }
        continuation_ = 0;
        character('?');
    }
    if (c >= 0xc2 && c <= 0xf4) {
        continuation_ = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        utf8_ = c & (c < 0xe0 ? 31 : c < 0xf0 ? 15 : 7);
        return;
    }
    character(c < 0x80 ? c : '?');
}
void Terminal::write(const char *data, size_t size) {
    if (!columns_ || !rows_ || !data)
        return;
    for (size_t i = 0; i < size; ++i)
        byte(static_cast<unsigned char>(data[i]));
}
}
