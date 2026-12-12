#include "AsyncMonitor.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#ifndef _WIN32
#include <pty.h>
#include <fcntl.h>
#include <termios.h>
#endif

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            throw std::runtime_error(#condition);                                                  \
    } while (0)

// Reuse the monitor's existing test boundary; no production-only accessors are
// needed to exercise real, fragmented terminal input and live-control isolation.
struct AsyncMonitorPreviewTestAccess {
#ifndef _WIN32
    static void attach(AsyncMonitor &monitor, int fd) {
        monitor.htop_ = std::make_shared<HtopDisplay>(fd);
        monitor.bindRuntimeConfiguration(std::make_shared<LiveModelConfig>());
        monitor.htop_input_fd_ = ::dup(fd);
        CHECK(::tcgetattr(fd, &monitor.htop_original_termios_) == 0);
        auto raw = monitor.htop_original_termios_;
        ::cfmakeraw(&raw);
        CHECK(::tcsetattr(fd, TCSANOW, &raw) == 0);
        CHECK(::fcntl(monitor.htop_input_fd_, F_SETFL, O_NONBLOCK) == 0);
        monitor.htop_input_ready_ = true;
        monitor.live_selected_parameter_ = 2;
        monitor.live_lr_ = .002f;
        monitor.live_kl_beta_ = .25f;
        monitor.live_kl_enabled_ = true;
    }
#endif
    static void input(AsyncMonitor &monitor) { monitor.processHtopInput(); }
    static HtopDisplay &display(AsyncMonitor &monitor) { return *monitor.htop_; }
    static auto controls(AsyncMonitor &monitor) {
        return std::make_tuple(
            monitor.live_selected_parameter_.load(), monitor.live_lr_.load(),
            monitor.live_kl_beta_.load(), monitor.live_kl_enabled_.load(),
            monitor.live_overrides_enabled_.load(), monitor.live_params_version_.load(),
            monitor.validation_enabled_.load(), monitor.htop_open_viz_requested_.load());
    }
};

int main() {
#ifdef _WIN32
    return 77;
#else
    try {
        int master = -1, slave = -1;
        winsize size{};
        size.ws_col = 80;
        size.ws_row = 24;
        CHECK(::openpty(&master, &slave, nullptr, nullptr, &size) == 0);
        struct Pty {
            int master, slave;
            ~Pty() {
                ::close(master);
                ::close(slave);
            }
        } pty{master, slave};
        CHECK(::fcntl(master, F_SETFL, O_NONBLOCK) == 0);
        std::atomic<bool> stop{false};
        std::mutex captured_mutex;
        std::string captured;
        std::thread reader([&] {
            char bytes[8192];
            do {
                ssize_t count;
                while ((count = ::read(master, bytes, sizeof(bytes))) > 0) {
                    std::lock_guard<std::mutex> lock(captured_mutex);
                    captured.append(bytes, size_t(count));
                }
                if (stop.load())
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (true);
        });
        struct ReaderCleanup {
            std::atomic<bool> &stop;
            std::thread &reader;
            ~ReaderCleanup() {
                stop = true;
                reader.join();
            }
        } cleanup{stop, reader};

        {
            AsyncMonitor monitor;
            AsyncMonitorPreviewTestAccess::attach(monitor, slave);
            auto &display = AsyncMonitorPreviewTestAccess::display(monitor);
            std::map<std::string, double> metrics;
            for (int i = 0; i < 300; ++i)
                metrics["component_usage_detail/Lumen DiT/block_" + std::to_string(i) +
                        "/forward_ms"] = i + .5;
            for (int i = 0; i < 100; ++i)
                metrics["custom_signal_" + std::to_string(i)] = i + .125;
            metrics["zz_final_metric"] = 42.875;
            display.updateStats(1, 100, 65, 118267, 2.f, 2.1f, 1e-5f, 512, 2278, 145.6, 0, 1.96f,
                                28548268, 419, .25f, .0625f, .5f, -.125f, .375f, .75f, -.5f, .125f,
                                "mse", .35f, .006f, 3, 65, .9f, .999f, 1e-8f, .01f, metrics);
            const auto controls = AsyncMonitorPreviewTestAccess::controls(monitor);

            const auto captured_size = [&] {
                std::lock_guard<std::mutex> lock(captured_mutex);
                return captured.size();
            };
            const auto settle = [&] {
                size_t last = captured_size();
                int stable = 0;
                for (int i = 0; i < 50 && stable < 3; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    const size_t current = captured_size();
                    stable = current == last ? stable + 1 : 0;
                    last = current;
                }
            };
            const auto send = [&](const std::string &bytes) {
                const size_t first = captured_size();
                CHECK(::write(master, bytes.data(), bytes.size()) ==
                      static_cast<ssize_t>(bytes.size()));
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                AsyncMonitorPreviewTestAccess::input(monitor);
                settle();
                std::lock_guard<std::mutex> lock(captured_mutex);
                return captured.substr(first);
            };
            const auto escape = [&] {
                send("\033");
                std::this_thread::sleep_for(std::chrono::milliseconds(170));
                AsyncMonitorPreviewTestAccess::input(monitor);
                settle();
            };

            send("M");
            CHECK(display.metricsVisible());
            CHECK(display.metricsScrollOffset() == 0);
            // Partial escape sequences must neither close the modal nor alter
            // its position until the complete navigation sequence arrives.
            send("\033");
            send("[");
            CHECK(display.metricsVisible() && display.metricsScrollOffset() == 0);
            send("B");
            CHECK(display.metricsScrollOffset() > 0);
            const auto after_down = display.metricsScrollOffset();
            send("\033[");
            send("6");
            send("~");
            CHECK(display.metricsScrollOffset() > after_down);
            send("\033[H");
            CHECK(display.metricsScrollOffset() == 0);
            auto final_page = send("\033[F");
            CHECK(display.metricsScrollOffset() > 0);
            CHECK(final_page.find("zz_final_metric") != std::string::npos);
            CHECK(final_page.find("42.875") != std::string::npos);
            send("\033[1~");
            CHECK(display.metricsScrollOffset() == 0);
            send("\033[4~");
            CHECK(display.metricsScrollOffset() > 0);
            const auto after_end = display.metricsScrollOffset();
            send("\033[5~");
            CHECK(display.metricsScrollOffset() < after_end);

            // Inspection is modal: these keys normally edit training parameters
            // or open another panel, and must remain harmless here.
            send("knvcrgd+\t");
            CHECK(display.metricsVisible());
            CHECK(!display.configVisible() && !display.modelGraphVisible() &&
                  !display.debugJsonVisible());
            CHECK(AsyncMonitorPreviewTestAccess::controls(monitor) == controls);
            send("m");
            CHECK(!display.metricsVisible());
            send("c");
            CHECK(display.configVisible());
            escape();
            CHECK(!display.configVisible());
            send("m");
            CHECK(display.metricsVisible());
            final_page = send("\033[F");
            CHECK(final_page.find("zz_final_metric") != std::string::npos);
            CHECK(final_page.find("42.875") != std::string::npos);
            escape();
            CHECK(!display.metricsVisible());
            CHECK(AsyncMonitorPreviewTestAccess::controls(monitor) == controls);
        }
        std::cout
            << "HTOP_METRICS_INPUT_OK M modal, fragmented paging/home/end, complete values and live-control isolation\n";
    } catch (const std::exception &failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
#endif
}
