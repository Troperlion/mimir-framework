#include "test_utils.hpp"
#include "HtopDisplay.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <climits>
#include <vector>
#include <map>
#include <stdexcept>
#include <thread>
#ifndef _WIN32
#include <pty.h>
#include <fcntl.h>
#include <termios.h>
#endif

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
#ifndef _WIN32
void checkTerminalBounds(int width, int height, const std::string &text) {
    int row = 1, column = 1;
    for (size_t i = 0; i < text.size();) {
        if (text[i] == '\033' && i + 1 < text.size() && text[i + 1] == '[') {
            const size_t start = i + 2;
            i = start;
            while (i < text.size() && !(text[i] >= '@' && text[i] <= '~'))
                ++i;
            require(i < text.size(), "incomplete terminal escape");
            const char final = text[i++];
            if (final == 'H') {
                const std::string arguments = text.substr(start, i - start - 1);
                row = column = 1;
                if (!arguments.empty()) {
                    const auto semicolon = arguments.find(';');
                    row = std::stoi(arguments);
                    if (semicolon != std::string::npos)
                        column = std::stoi(arguments.substr(semicolon + 1));
                }
                require(row >= 1 && row <= height, "cursor escaped terminal height");
                require(column >= 1 && column <= width, "cursor escaped terminal width");
            }
        } else {
            const unsigned char c = static_cast<unsigned char>(text[i++]);
            if (c == '\r')
                column = 1;
            else if (c == '\n')
                ++row;
            else if (c >= 32 && (c & 0xc0) != 0x80) {
                require(column <= width, "text would wrap beyond the terminal width");
                ++column;
            }
        }
    }
}

std::vector<std::string> terminalRows(int width, int height, const std::string &text) {
    std::vector<std::vector<std::string>> cells(size_t(height),
                                                std::vector<std::string>(size_t(width), " "));
    int row = 0, column = 0;
    for (size_t i = 0; i < text.size();) {
        if (text[i] == '\033' && i + 1 < text.size() && text[i + 1] == '[') {
            const size_t start = i + 2;
            i = start;
            while (i < text.size() && !(text[i] >= '@' && text[i] <= '~'))
                ++i;
            if (i == text.size())
                break;
            const char final = text[i++];
            const auto arguments = text.substr(start, i - start - 1);
            if (final == 'H') {
                row = column = 0;
                if (!arguments.empty()) {
                    const auto semicolon = arguments.find(';');
                    row = std::stoi(arguments) - 1;
                    if (semicolon != std::string::npos)
                        column = std::stoi(arguments.substr(semicolon + 1)) - 1;
                }
            } else if (final == 'K' && arguments == "2" && row >= 0 && row < height) {
                cells[size_t(row)].assign(size_t(width), " ");
            } else if (final == 'J' && arguments == "2") {
                for (auto &line : cells)
                    line.assign(size_t(width), " ");
            }
        } else {
            const unsigned char character = static_cast<unsigned char>(text[i]);
            if (character == '\r') {
                column = 0;
                ++i;
            } else if (character == '\n') {
                ++row;
                ++i;
            } else if (character >= 32) {
                const size_t bytes = character < 0x80   ? 1
                                     : character < 0xe0 ? 2
                                     : character < 0xf0 ? 3
                                                        : 4;
                if (row >= 0 && row < height && column >= 0 && column < width)
                    cells[size_t(row)][size_t(column)] = text.substr(i, bytes);
                ++column;
                i += bytes;
            } else
                ++i;
        }
    }
    std::vector<std::string> result;
    for (const auto &line : cells) {
        std::string joined;
        for (const auto &cell : line)
            joined += cell;
        while (!joined.empty() && joined.back() == ' ')
            joined.pop_back();
        result.push_back(std::move(joined));
    }
    return result;
}

void requireMetricWithBar(const std::vector<std::string> &rows, const std::string &label,
                          const std::string &value) {
    for (const auto &row : rows)
        if (row.find(label) != std::string::npos && row.find(value) != std::string::npos &&
            row.find('[') != std::string::npos)
            return;
    throw std::runtime_error("native metric/bar missing: " + label + "=" + value);
}

void checkFrame(int width, int height, const std::string &text) {
    checkTerminalBounds(width, height, text);
    require(text.find("component_usage/") == std::string::npos, "machine component metrics leaked");
    require(text.find("component_usage_detail/") == std::string::npos, "per-layer metrics leaked");
    require(text.find("LOSS METRICS") != std::string::npos, "loss hidden");
    require(text.find("eps.cos") != std::string::npos, "important noise signal hidden");
    require(text.find("COMPONENTS") != std::string::npos, "component summary hidden");
    require(text.find("Lumen DiT") != std::string::npos, "human component name hidden");
    require(text.find("RAM ") != std::string::npos, "resource summary hidden");
    require(text.find("TRAINING INFO") != std::string::npos, "training summary hidden");
    require(text.find("Ctrl+C: stop") != std::string::npos, "footer hidden");
    require(text.size() < 25000, "terminal output still scales with layer count");
    const auto rows = terminalRows(width, height, text);
    requireMetricWithBar(rows, "MSE", "0.125");
    requireMetricWithBar(rows, "KL", "0.25");
    requireMetricWithBar(rows, "KL beta", "0.0625");
    requireMetricWithBar(rows, "Wass.", "0.5");
    requireMetricWithBar(rows, "Entropy", "-0.125");
    requireMetricWithBar(rows, "Moments", "0.375");
    requireMetricWithBar(rows, "Spatial", "0.75");
    requireMetricWithBar(rows, "Temporal", "-0.5");
    requireMetricWithBar(rows, "Grad L2", "0.35");
    requireMetricWithBar(rows, "Grad Max", "0.006");
    requireMetricWithBar(rows, "RAM ", "2278");
    require(text.find("[M]") != std::string::npos, "complete metrics view is not discoverable");
}

std::string fixture(int width, int height,
                    const std::function<void(HtopDisplay &)> &before_render = {},
                    bool overview = true, const std::string &capture_tag = {}) {
    int master = -1, slave = -1;
    winsize size{};
    size.ws_col = width;
    size.ws_row = height;
    require(openpty(&master, &slave, nullptr, nullptr, &size) == 0, "openpty");
    struct Pty {
        int master, slave;
        ~Pty() {
            close(master);
            close(slave);
        }
    } pty{master, slave};
    require(fcntl(master, F_SETFL, O_NONBLOCK) == 0, "nonblocking PTY");
    std::atomic<bool> stop{false};
    std::string rendered;
    std::thread reader([&] {
        char buffer[8192];
        do {
            ssize_t count;
            while ((count = read(master, buffer, sizeof(buffer))) > 0)
                rendered.append(buffer, size_t(count));
            if (stop.load())
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (true);
    });
    try {
        HtopDisplay display(slave);
        std::map<std::string, double> metrics{
            {"epsilon_cosine", .75}, {"epsilon_rms", .8}, {"epsilon_zero_mse", 1.}};
        for (const char *name :
             {"Lumen DiT", "CausalLM", "Encodeur texte", "VAEConv decoder", "VAEConv encoder"}) {
            const std::string prefix = std::string("component_usage/") + name + "/";
            metrics[prefix + "forward_ms"] = name[0] == 'L' ? 304.5 : 20.25;
            metrics[prefix + "backward_ms"] = 100.5;
            metrics[prefix + "weights_bytes"] = 10485760;
            metrics[prefix + "buffers_bytes"] = 20971520;
        }
        for (int i = 0; i < 1000; ++i)
            metrics["component_usage_detail/Lumen DiT/very_long_layer/" + std::to_string(i) +
                    "/forward_ms"] = 1.;
        for (int i = 0; i < 100; ++i)
            metrics["other_signal_" + std::to_string(i)] = .5;
        metrics["zz_last_custom_metric/" + std::string(130, 'q') + "/UNCLIPPED_KEY_TAIL"] = 9876.5;
        display.updateStats(1, 100, 65, 118267, 2.164167f, 2.194337f, 1e-5f, 512, 2278, 145.6, 0,
                            1.96f, 28548268, 419, .25f, .0625f, .5f, -.125f, .375f, .75f, -.5f,
                            .125f, "mse", .35f, .006f, 3, 65, .9f, .999f, 1e-8f, .01f, metrics);
        if (before_render)
            before_render(display);
        display.render();
    } catch (...) {
        stop.store(true);
        reader.join();
        throw;
    }
    stop.store(true);
    reader.join();
    if (overview)
        checkFrame(width, height, rendered);
    else
        checkTerminalBounds(width, height, rendered);
    if (const char *prefix = std::getenv("MIMIR_HTOP_TEST_CAPTURE")) {
        std::ofstream capture(std::string(prefix) + "-" + std::to_string(width) + "x" +
                                  std::to_string(height) +
                                  (capture_tag.empty() ? "" : "-" + capture_tag) + ".ansi",
                              std::ios::binary);
        capture << rendered;
        require(bool(capture), "cannot write requested terminal capture");
    }
    std::cout << "HTOP_LAYOUT width=" << width << " height=" << height
              << " bytes=" << rendered.size() << '\n';
    return rendered;
}

void metricsOverlay() {
    const auto first = fixture(
        80, 24,
        [](HtopDisplay &display) {
            require(!display.metricsVisible(), "metrics view initially visible");
            display.metricsKey('M');
            require(display.metricsVisible(), "M did not open metrics view");
            display.render(); // Actual key routing renders the view before navigation.
            display.metricsArrow('6');
            require(display.metricsScrollOffset() > 0, "PageDown did not scroll metrics");
            display.metricsArrow('5');
            require(display.metricsScrollOffset() == 0,
                    "PageUp did not return to first metrics page");
            display.metricsArrow('B');
            require(display.metricsScrollOffset() == 1, "Down did not scroll one metrics line");
            display.metricsArrow('A');
            require(display.metricsScrollOffset() == 0, "Up did not return to first metrics line");
            display.metricsArrow('F');
            require(display.metricsScrollOffset() > 0, "End did not reach later metrics");
            display.metricsArrow('H');
            require(display.metricsScrollOffset() == 0, "Home did not reset metrics navigation");
        },
        false, "metrics-home");
    require(first.find("METRIQUES") != std::string::npos, "metrics view title missing");
    require(first.find("MSE") != std::string::npos, "native metrics missing from complete view");
    bool detail_seen = false;
    for (int back = 0; back <= 400; back += 10) {
        const auto page = fixture(
            80, 24,
            [back](HtopDisplay &display) {
                display.metricsKey('m');
                display.render();
                display.metricsMove(INT_MAX);
                display.metricsMove(-back);
            },
            false, "metrics-page-" + std::to_string(back));
        if (back == 0) {
            require(page.find("UNCLIPPED_KEY_TAIL") != std::string::npos,
                    "End cannot reach the last long custom key");
            require(page.find("9876.5") != std::string::npos,
                    "long metric key hides its numeric value");
            require(page.find("other_signal_99") != std::string::npos,
                    "last ordinary custom metric missing");
        }
        if (page.find("999/forward_ms") != std::string::npos) {
            detail_seen = true;
            break;
        }
    }
    require(detail_seen, "complete metrics view hides component detail measurements");
    const auto narrow = fixture(
        40, 16,
        [](HtopDisplay &display) {
            display.metricsKey('M');
            display.render();
            display.metricsMove(INT_MAX);
        },
        false, "metrics-narrow");
    require(narrow.find("UNCLIPPED_KEY_TAIL") != std::string::npos,
            "narrow metrics view lost long key tail");
    require(narrow.find("9876.5") != std::string::npos, "narrow metrics view lost numeric value");
    fixture(
        80, 24,
        [](HtopDisplay &display) {
            display.metricsKey('M');
            display.metricsKey('\033');
            require(!display.metricsVisible(), "Esc did not close metrics view");
            display.metricsKey('M');
            display.metricsKey('M');
            require(!display.metricsVisible(), "M did not close metrics view");
        },
        true, "metrics-closed");
    std::cout
        << "HTOP_ALL_METRICS_OK native bars, arbitrary custom metrics, long keys and component details remain reachable\n";
}
#endif
}

int main() {
#ifdef _WIN32
    return 77;
#else
    try {
        fixture(80, 24);
        fixture(100, 30);
        fixture(190, 55);
        metricsOverlay();
        std::cout << "HTOP_LAYOUT_OK bounded component summaries, signals, resources and footer\n";
    } catch (const std::exception &failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
#endif
}
