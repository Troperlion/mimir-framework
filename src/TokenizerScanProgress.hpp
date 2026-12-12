#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

// Reserve the terminal's bottom row while logs scroll above it. Restore the
// scroll region even if a document fails verification. Pipes receive plain logs.
class TokenizerScanProgress {
    using Clock = std::chrono::steady_clock;
    std::string label_, unit_, item_unit_;
    uintmax_t total_, done_ = 0;
    size_t files_, file_ = 0;
    bool terminal_ = false, finished_ = false;
    int rows_ = 0, columns_ = 80;
    Clock::time_point last_ = Clock::time_point::min();
    void emit(const std::string &text) {
        std::cout.flush();
        std::cerr.flush();
#if defined(__unix__) || defined(__APPLE__)
        if (terminal_) {
            size_t offset = 0;
            while (offset < text.size()) {
                const auto written =
                    ::write(STDERR_FILENO, text.data() + offset, text.size() - offset);
                if (written <= 0)
                    break;
                offset += static_cast<size_t>(written);
            }
            return;
        }
#endif
        std::cerr << text << std::flush;
    }
    void render(bool force) {
        const auto now = Clock::now();
        if (!force && last_ != Clock::time_point::min() &&
            now - last_ <
                (terminal_ ? std::chrono::milliseconds(100) : std::chrono::milliseconds(2000)))
            return;
        last_ = now;
        std::string prefix;
#if defined(__unix__) || defined(__APPLE__)
        if (terminal_) {
            winsize size{};
            if (ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_row >= 3) {
                if (rows_ != size.ws_row) {
                    rows_ = size.ws_row;
                    // Keep the log cursor inside the scrolling region; restoring
                    // a cursor on the reserved bottom row would overwrite the bar.
                    prefix = "\033[1;" + std::to_string(rows_ - 1) + "r\033[" +
                             std::to_string(rows_ - 1) + ";1H\n";
                }
                columns_ = std::max(20, int(size.ws_col));
            }
        }
#endif
        const double fraction = total_ ? std::min(1.0, double(done_) / double(total_)) : 1.0;
        const int width = std::clamp(columns_ - 64, 8, 36);
        const int filled = int(fraction * width);
        std::ostringstream line;
        line << "[" << label_ << "] [" << std::string(filled, '=')
             << std::string(width - filled, ' ') << "] " << std::fixed << std::setprecision(1)
             << fraction * 100 << "% " << done_ << "/" << total_ << " " << unit_ << " " << file_
             << "/" << files_ << " " << item_unit_;
        auto text = line.str();
        if (terminal_ && rows_ >= 3) {
            if (text.size() >= static_cast<size_t>(columns_))
                text.resize(columns_ - 1);
            emit(prefix + "\0337\033[" + std::to_string(rows_) + ";1H\033[2K" + text + "\0338");
        } else
            emit(text + "\n");
    }

  public:
    TokenizerScanProgress(uintmax_t bytes, size_t files,
                          std::string label = "tokenizer lecture/ensure",
                          std::string unit = "octets", std::string item_unit = "fichiers")
        : label_(std::move(label)), unit_(std::move(unit)), item_unit_(std::move(item_unit)),
          total_(bytes), files_(files) {
#if defined(__unix__) || defined(__APPLE__)
        terminal_ = isatty(STDERR_FILENO) && std::getenv("TERM") &&
                    std::string(std::getenv("TERM")) != "dumb";
#endif
        render(true);
    }
    void update(uintmax_t bytes, size_t files) {
        done_ = bytes;
        file_ = files;
        render(false);
    }
    void finish(bool complete = true) {
        if (complete) {
            done_ = total_;
            file_ = files_;
        }
        render(true);
        clear();
        finished_ = true;
    }
    void clear() {
        if (terminal_ && rows_ >= 3) {
            emit("\0337\033[r\033[" + std::to_string(rows_) + ";1H\033[2K\0338");
            rows_ = 0;
        }
    }
    ~TokenizerScanProgress() {
        if (!finished_)
            clear();
    }
};
