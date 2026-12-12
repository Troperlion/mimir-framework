#pragma once
#include <stddef.h>
#include <stdint.h>

namespace bm_console {
struct Io {
    // A byte, -1 if unavailable, or -2 on disconnection.
    int (*read)(void *);
    void (*write)(void *, const char *, size_t);
    void *context = nullptr;
    mutable bool swallow_lf = false;
};
constexpr size_t cancelled = static_cast<size_t>(-1);
size_t readline(const Io &, char *buffer, size_t capacity, bool echo = true);
// True launches the caller's actual payload; false asks the caller to halt.
bool boot_menu(const Io &, char *command, size_t capacity, const char *hardware_summary);

struct Framebuffer {
    void *address = nullptr;
    uint32_t width = 0, height = 0, pitch = 0, bpp = 0;
    uint8_t red_position = 16, green_position = 8, blue_position = 0;
};
// Software rendering on a real linear boot framebuffer, with Arcade's DejaVu
// font. No graphics API or GPU compute support is implied.
class Terminal {
  public:
    bool attach(const Framebuffer &);
    void clear();
    void write(const char *, size_t);
    uint32_t columns() const { return columns_; }
    uint32_t rows() const { return rows_; }

  private:
    Framebuffer buffer_{};
    uint32_t columns_ = 0, rows_ = 0, column_ = 0, row_ = 0;
    unsigned escape_ = 0, params_[2]{}, parameter_ = 0;
    uint32_t utf8_ = 0;
    unsigned continuation_ = 0;
    void byte(unsigned char);
    void character(uint32_t);
    void pixel(uint32_t x, uint32_t y, uint32_t color);
    void rectangle(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t color);
    void advance_line();
    void erase_cell();
};
}
