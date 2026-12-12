#pragma once
// Software implementation of the SFML subset used by Mimir Arcade.
// Shapes, Unicode text, line plots, input and PNG screenshots use a CPU surface;
// no X11, OpenGL, shared library or external font is used.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <stdexcept>
#include <time.h>
#include <variant>
#include <vector>
#include "arcade_platform_abi.hpp"
#include "../../font/glyphs.hpp"

namespace sf {
template <class T> struct Vector2 {
    T x{}, y{};
    constexpr Vector2() = default;
    constexpr Vector2(T a, T b) : x(a), y(b) {}
    template <class U> explicit constexpr Vector2(Vector2<U> p) : x(T(p.x)), y(T(p.y)) {}
    constexpr Vector2 operator+(Vector2 b) const { return {x + b.x, y + b.y}; }
    constexpr Vector2 operator-(Vector2 b) const { return {x - b.x, y - b.y}; }
    constexpr Vector2 operator*(T f) const { return {x * f, y * f}; }
};
using Vector2f = Vector2<float>;
using Vector2i = Vector2<int>;
using Vector2u = Vector2<unsigned>;
struct Color {
    std::uint8_t r = 0, g = 0, b = 0, a = 255;
    constexpr Color() = default;
    constexpr Color(std::uint8_t red, std::uint8_t green, std::uint8_t blue,
                    std::uint8_t alpha = 255)
        : r(red), g(green), b(blue), a(alpha) {}
    static const Color White, Black, Transparent;
};
inline constexpr Color Color::White{255, 255, 255};
inline constexpr Color Color::Black{0, 0, 0};
inline constexpr Color Color::Transparent{0, 0, 0, 0};
struct Angle {
    float value = 0;
};
inline Angle radians(float v) { return {v}; }
class String {
    std::u32string contents_;

  public:
    String() = default;
    explicit String(std::u32string text) : contents_(std::move(text)) {}
    template <class Iterator> static String fromUtf8(Iterator begin, Iterator end) {
        std::u32string text;
        while (begin != end) {
            unsigned c = std::uint8_t(*begin++), count = 0;
            char32_t code = c;
            if (c >= 0xc0 && c < 0xe0) {
                code = c & 31;
                count = 1;
            } else if (c >= 0xe0 && c < 0xf0) {
                code = c & 15;
                count = 2;
            } else if (c >= 0xf0 && c < 0xf8) {
                code = c & 7;
                count = 3;
            } else if (c >= 0x80) {
                code = '?';
            }
            while (count--) {
                if (begin == end) {
                    code = '?';
                    break;
                }
                unsigned d = std::uint8_t(*begin++);
                if ((d & 0xc0) != 0x80) {
                    code = '?';
                    break;
                }
                code = (code << 6) | (d & 63);
            }
            text.push_back(code);
        }
        return String(std::move(text));
    }
    const std::u32string &data() const { return contents_; }
};
class Font {
  public:
    // The font is embedded. The historical path argument remains accepted so
    // existing Arcade CLI/configuration does not depend on a host filesystem.
    bool openFromFile(const std::string &) { return true; }
};
class Shape {
  public:
    Vector2f position{}, origin{};
    Angle rotation{};
    Color fill = Color::White, outline = Color::White;
    float outlineThickness = 0;
    virtual ~Shape() = default;
    void setPosition(Vector2f p) { position = p; }
    void setOrigin(Vector2f p) { origin = p; }
    void setRotation(Angle a) { rotation = a; }
    void setFillColor(Color c) { fill = c; }
    void setOutlineColor(Color c) { outline = c; }
    void setOutlineThickness(float t) { outlineThickness = t; }
    Vector2f transformed(Vector2f p) const {
        p = p - origin;
        const float c = std::cos(rotation.value), s = std::sin(rotation.value);
        return {position.x + c * p.x - s * p.y, position.y + s * p.x + c * p.y};
    }
};
class RectangleShape : public Shape {
  public:
    Vector2f size;
    explicit RectangleShape(Vector2f p = {}) : size(p) {}
};
class CircleShape : public Shape {
  public:
    float radius;
    std::size_t points;
    explicit CircleShape(float r = 0, std::size_t count = 40)
        : radius(r), points(std::max(std::size_t(3), count)) {}
};
class ConvexShape : public Shape {
  public:
    std::vector<Vector2f> points;
    explicit ConvexShape(std::size_t count = 0) : points(count) {}
    void setPoint(std::size_t index, Vector2f p) {
        if (index < points.size())
            points[index] = p;
    }
};
class Text : public Shape {
  public:
    String string;
    unsigned size;
    Text(const Font &, String text, unsigned pixels = 30) : string(std::move(text)), size(pixels) {}
};
enum class PrimitiveType { Points, Lines, LineStrip, Triangles, TriangleStrip, TriangleFan };
struct Vertex {
    Vector2f position;
    Color color = Color::White;
};
class VertexArray {
  public:
    PrimitiveType type;
    std::vector<Vertex> vertices;
    VertexArray(PrimitiveType t = PrimitiveType::Points, std::size_t count = 0)
        : type(t), vertices(count) {}
    Vertex &operator[](std::size_t i) { return vertices[i]; }
    const Vertex &operator[](std::size_t i) const { return vertices[i]; }
};
namespace detail {
// The game keeps its logical coordinates, while shapes and glyphs are
// rasterized once at the physical display resolution. The inverse transform
// is also used for every pointer event, including clicks in letterbox margins.
struct CanvasViewport {
    Vector2u logical{}, physical{};
    double scale = 1, left = 0, top = 0;
    CanvasViewport() = default;
    CanvasViewport(Vector2u game, Vector2u display) : logical(game), physical(display) {
        if (!game.x || !game.y || !display.x || !display.y)
            throw std::runtime_error("Arcade requires a nonempty canvas and framebuffer");
        scale = std::min(double(display.x) / game.x, double(display.y) / game.y);
        left = (display.x - game.x * scale) * .5;
        top = (display.y - game.y * scale) * .5;
    }
    Vector2f raster(Vector2f position) const {
        return {float(left + position.x * scale), float(top + position.y * scale)};
    }
    Vector2i input(int x, int y) const {
        return {int(std::floor((x - left) / scale)), int(std::floor((y - top) / scale))};
    }
};
}
class RenderTarget {
  protected:
    Vector2u size_{};
    std::vector<Color> surface_;
    detail::CanvasViewport viewport_;
    std::vector<std::vector<std::uint32_t>> glyphIntegrals_;
    void allocate(Vector2u size) { allocateViewport(size, size); }
    void allocateViewport(Vector2u logical, Vector2u physical) {
        viewport_ = detail::CanvasViewport(logical, physical);
        size_ = physical;
        surface_.assign(std::size_t(physical.x) * physical.y, Color::Black);
    }
    void pixel(int x, int y, Color c) {
        if (x < 0 || y < 0 || unsigned(x) >= size_.x || unsigned(y) >= size_.y || !c.a)
            return;
        auto &dst = surface_[std::size_t(y) * size_.x + unsigned(x)];
        if (c.a == 255) {
            dst = c;
            return;
        }
        const unsigned a = c.a, ia = 255 - a;
        dst = {std::uint8_t((c.r * a + dst.r * ia + 127) / 255),
               std::uint8_t((c.g * a + dst.g * ia + 127) / 255),
               std::uint8_t((c.b * a + dst.b * ia + 127) / 255), 255};
    }
    void line(Vector2f a, Vector2f b, Color color, float width = 1) {
        const float dx = b.x - a.x, dy = b.y - a.y;
        const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        const int half = std::max(0, int(std::ceil(width * .5f)) - 1);
        for (int i = 0; i <= steps; ++i) {
            const int x = int(std::lround(a.x + dx * i / steps)),
                      y = int(std::lround(a.y + dy * i / steps));
            for (int oy = -half; oy <= half; ++oy)
                for (int ox = -half; ox <= half; ++ox)
                    pixel(x + ox, y + oy, color);
        }
    }
    void polygon(const std::vector<Vector2f> &points, Color color) {
        if (points.size() < 3 || !color.a)
            return;
        float minY = points[0].y, maxY = minY;
        for (auto p : points) {
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }
        const int first = std::max(0, int(std::floor(minY))),
                  last = std::min(int(size_.y) - 1, int(std::ceil(maxY)));
        std::vector<float> hits;
        hits.reserve(points.size());
        for (int y = first; y <= last; ++y) {
            hits.clear();
            const float sy = y + .5f;
            for (std::size_t i = 0, j = points.size() - 1; i < points.size(); j = i++) {
                auto a = points[j], b = points[i];
                if ((a.y > sy) != (b.y > sy))
                    hits.push_back(a.x + (sy - a.y) * (b.x - a.x) / (b.y - a.y));
            }
            std::sort(hits.begin(), hits.end());
            for (std::size_t i = 0; i + 1 < hits.size(); i += 2) {
                int start = std::max(0, int(std::ceil(hits[i] - .5f))),
                    end = std::min(int(size_.x) - 1, int(std::floor(hits[i + 1] - .5f)));
                for (int x = start; x <= end; ++x)
                    pixel(x, y, color);
            }
        }
    }
    void drawPoints(const Shape &shape, std::vector<Vector2f> points) {
        for (auto &p : points)
            p = viewport_.raster(shape.transformed(p));
        polygon(points, shape.fill);
        if (shape.outlineThickness > 0 && shape.outline.a && !points.empty())
            for (std::size_t i = 0; i < points.size(); ++i)
                line(points[i], points[(i + 1) % points.size()], shape.outline,
                     float(shape.outlineThickness * viewport_.scale));
    }
    const std::vector<std::uint32_t> &glyphIntegral(const arcade_font::Glyph &g) {
        if (glyphIntegrals_.empty())
            glyphIntegrals_.resize(sizeof(arcade_font::glyphs) / sizeof(arcade_font::glyphs[0]));
        auto &integral = glyphIntegrals_[std::size_t(&g - arcade_font::glyphs)];
        if (integral.empty()) {
            const unsigned stride = unsigned(g.width) + 1;
            integral.assign(std::size_t(stride) * (unsigned(g.height) + 1), 0);
            for (unsigned y = 0; y < g.height; ++y) {
                std::uint32_t row = 0;
                for (unsigned x = 0; x < g.width; ++x) {
                    row += arcade_font::pixels[g.offset + y * g.width + x];
                    integral[std::size_t(y + 1) * stride + x + 1] =
                        integral[std::size_t(y) * stride + x + 1] + row;
                }
            }
        }
        return integral;
    }
    static float integratedCoverage(const std::vector<std::uint32_t> &integral, unsigned width,
                                    unsigned height, float x, float y) {
        x = std::clamp(x, 0.f, float(width));
        y = std::clamp(y, 0.f, float(height));
        const unsigned ix = unsigned(x), iy = unsigned(y), stride = width + 1;
        const unsigned nx = std::min(ix + 1, width), ny = std::min(iy + 1, height);
        const float fx = x - ix, fy = y - iy;
        const float upper = integral[std::size_t(iy) * stride + ix] * (1 - fx) +
                            integral[std::size_t(iy) * stride + nx] * fx;
        const float lower = integral[std::size_t(ny) * stride + ix] * (1 - fx) +
                            integral[std::size_t(ny) * stride + nx] * fx;
        return upper * (1 - fy) + lower * fy;
    }
    void glyph(const arcade_font::Glyph &g, float x, float baseline, float scale, Color color,
               float ox = 0, float oy = 0) {
        if (!g.width || !g.height || !color.a)
            return;
        const float left = x + g.left * scale + ox, top = baseline - g.top * scale + oy;
        const int firstX = int(std::floor(left)), firstY = int(std::floor(top));
        const int lastX = int(std::ceil(left + g.width * scale)),
                  lastY = int(std::ceil(top + g.height * scale));
        const auto &integral = glyphIntegral(g);
        const float inverseScale = 1 / scale;
        for (int py = std::max(0, firstY); py < std::min(int(size_.y), lastY); ++py)
            for (int px = std::max(0, firstX); px < std::min(int(size_.x), lastX); ++px) {
                const float x0 = (px - left) * inverseScale, y0 = (py - top) * inverseScale;
                const float x1 = x0 + inverseScale, y1 = y0 + inverseScale;
                // Exact box-filter coverage of the high-resolution atlas. A
                // summed-area table keeps downsampling constant-time rather
                // than dropping thin strokes with nearest-neighbour sampling.
                const float coverage = (integratedCoverage(integral, g.width, g.height, x1, y1) -
                                        integratedCoverage(integral, g.width, g.height, x0, y1) -
                                        integratedCoverage(integral, g.width, g.height, x1, y0) +
                                        integratedCoverage(integral, g.width, g.height, x0, y0)) *
                                       scale * scale;
                Color c = color;
                c.a = std::uint8_t(std::clamp(int(std::lround(coverage * c.a / 255)), 0, 255));
                pixel(px, py, c);
            }
    }

  public:
    virtual ~RenderTarget() = default;
    Vector2u getSize() const { return size_; }
    const std::vector<Color> &pixels() const { return surface_; }
    void clear(Color color = Color::Black) { std::fill(surface_.begin(), surface_.end(), color); }
    void draw(const RectangleShape &s) {
        drawPoints(s, {{0, 0}, {s.size.x, 0}, s.size, {0, s.size.y}});
    }
    void draw(const CircleShape &s) {
        std::vector<Vector2f> points;
        points.reserve(s.points);
        for (std::size_t i = 0; i < s.points; ++i) {
            float a = float(i) * 6.28318530718f / float(s.points) - 1.57079632679f;
            points.push_back(
                {s.radius + s.radius * std::cos(a), s.radius + s.radius * std::sin(a)});
        }
        drawPoints(s, std::move(points));
    }
    void draw(const ConvexShape &s) { drawPoints(s, s.points); }
    void draw(const Text &t) {
        const auto position = viewport_.raster(t.position);
        float x = position.x;
        const float scale =
            std::max(1u, t.size) * float(viewport_.scale) / float(arcade_font::pixel_size);
        float baseline = position.y + arcade_font::ascender * scale;
        for (char32_t c : t.string.data()) {
            if (c == '\n') {
                x = position.x;
                baseline += arcade_font::line_height * scale;
                continue;
            }
            const auto &g = arcade_font::lookup(c);
            if (t.outlineThickness > 0) {
                const int radius =
                    std::max(1, int(std::ceil(t.outlineThickness * viewport_.scale)));
                for (int oy = -radius; oy <= radius; ++oy)
                    for (int ox = -radius; ox <= radius; ++ox)
                        if (ox || oy)
                            glyph(g, x, baseline, scale, t.outline, float(ox), float(oy));
            }
            glyph(g, x, baseline, scale, t.fill);
            x += g.advance * scale;
        }
    }
    void draw(const VertexArray &array) {
        const auto &v = array.vertices;
        if (array.type == PrimitiveType::LineStrip) {
            for (std::size_t i = 1; i < v.size(); ++i)
                line(viewport_.raster(v[i - 1].position), viewport_.raster(v[i].position),
                     v[i].color, float(viewport_.scale));
        } else if (array.type == PrimitiveType::Lines) {
            for (std::size_t i = 1; i < v.size(); i += 2)
                line(viewport_.raster(v[i - 1].position), viewport_.raster(v[i].position),
                     v[i].color, float(viewport_.scale));
        } else if (array.type == PrimitiveType::Points) {
            for (auto p : v)
                pixel(int(viewport_.raster(p.position).x), int(viewport_.raster(p.position).y),
                      p.color);
        } else if (array.type == PrimitiveType::Triangles) {
            for (std::size_t i = 2; i < v.size(); i += 3)
                polygon({viewport_.raster(v[i - 2].position), viewport_.raster(v[i - 1].position),
                         viewport_.raster(v[i].position)},
                        v[i].color);
        }
    }
};
namespace Keyboard {
enum class Key {
    Unknown = -1,
    A = 0x1e,
    D = 0x20,
    M = 0x32,
    N = 0x31,
    O = 0x18,
    P = 0x19,
    R = 0x13,
    S = 0x1f,
    Escape = 0x01,
    Tab = 0x0f,
    Space = 0x39,
    Equal = 0x0d,
    Hyphen = 0x0c,
    Add = 0x4e,
    Subtract = 0x4a,
    Left = 0x14b,
    Right = 0x14d,
    Up = 0x148,
    Down = 0x150,
    F1 = 0x3b,
    F2 = 0x3c,
    F3 = 0x3d,
    F4 = 0x3e,
    F5 = 0x3f,
    F6 = 0x40,
    F7 = 0x41,
    F8 = 0x42,
    F9 = 0x43,
    F10 = 0x44
};
inline std::array<bool, 512> pressed{};
inline bool isKeyPressed(Key key) {
    const int i = int(key);
    return i >= 0 && i < int(pressed.size()) && pressed[unsigned(i)];
}
}
namespace Mouse {
enum class Button { Left = 0, Right = 1, Middle = 2 };
}
class Event {
  public:
    struct Closed {};
    struct FocusLost {};
    struct KeyPressed {
        Keyboard::Key code = Keyboard::Key::Unknown;
    };
    struct KeyReleased {
        Keyboard::Key code = Keyboard::Key::Unknown;
    };
    struct MouseMoved {
        Vector2i position;
    };
    struct MouseButtonPressed {
        Mouse::Button button = Mouse::Button::Left;
        Vector2i position;
    };
    struct MouseButtonReleased {
        Mouse::Button button = Mouse::Button::Left;
        Vector2i position;
    };
    using Data = std::variant<Closed, FocusLost, KeyPressed, KeyReleased, MouseMoved,
                              MouseButtonPressed, MouseButtonReleased>;
    Data data;
    template <class T> Event(T value) : data(value) {}
    template <class T> bool is() const { return std::holds_alternative<T>(data); }
    template <class T> const T *getIf() const { return std::get_if<T>(&data); }
};
// Shared by runtime input transports and the host protocol regression test.
inline std::optional<Event> eventFromPlatform(const arcade_platform::InputEvent &input,
                                              Vector2i position) {
    switch (input.kind) {
    case 1:
    case 2: {
        if (input.code < Keyboard::pressed.size())
            Keyboard::pressed[input.code] = input.kind == 1;
        if (input.kind == 1)
            return Event(Event::KeyPressed{Keyboard::Key(input.code)});
        return Event(Event::KeyReleased{Keyboard::Key(input.code)});
    }
    case 3:
        return Event(Event::MouseMoved{position});
    case 4:
        return Event(Event::MouseButtonPressed{Mouse::Button(input.code), position});
    case 5:
        return Event(Event::MouseButtonReleased{Mouse::Button(input.code), position});
    case 6:
        return Event(Event::Closed{});
    default:
        return std::nullopt;
    }
}
class Time {
    std::int64_t nanoseconds_;

  public:
    explicit Time(std::int64_t value = 0) : nanoseconds_(value) {}
    float asSeconds() const { return float(nanoseconds_) * 1.e-9f; }
};
inline std::int64_t monotonicNanoseconds() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t) == 0)
        return std::int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
    return 0;
}
class Clock {
    std::int64_t previous_ = monotonicNanoseconds();

  public:
    Time restart() {
        const auto now = monotonicNanoseconds();
        auto result = Time(std::max(std::int64_t(0), now - previous_));
        previous_ = now;
        return result;
    }
};
struct VideoMode {
    Vector2u size;
    explicit VideoMode(Vector2u value) : size(value) {}
};
namespace Style {
inline constexpr unsigned Titlebar = 1, Close = 2;
}
class RenderWindow : public RenderTarget {
    bool open_ = true, hardware_ = false, keyRepeat_ = true;
    unsigned rate_ = 0;
    Vector2i pointer_{};
    std::int64_t lastPresent_ = monotonicNanoseconds();
    arcade_platform::FramebufferInfo framebuffer_{};
    Vector2i translatePosition(int x, int y) const {
        if (!hardware_)
            return {x, y};
        return viewport_.input(x, y);
    }

  public:
    RenderWindow(VideoMode mode, const std::string &, unsigned = Style::Titlebar | Style::Close) {
        pointer_ = {int(mode.size.x / 2), int(mode.size.y / 2)};
        hardware_ =
            arcade_platform::call(arcade_platform::framebuffer_syscall, &framebuffer_) == 0 &&
            framebuffer_.address && framebuffer_.width && framebuffer_.height &&
            (framebuffer_.bpp == 32 || framebuffer_.bpp == 24);
        if (!hardware_ && std::getenv("MIMIR_ARCADE_BAREMETAL"))
            throw std::runtime_error(
                "Arcade baremetal requires a writable linear RGB framebuffer (24 or 32 bpp); boot with a supported VBE/GOP video mode");
        allocateViewport(mode.size,
                         hardware_ ? Vector2u{framebuffer_.width, framebuffer_.height} : mode.size);
    }
    bool isOpen() const { return open_; }
    void close() { open_ = false; }
    void setFramerateLimit(unsigned rate) { rate_ = rate; }
    void setKeyRepeatEnabled(bool enabled) { keyRepeat_ = enabled; }
    std::optional<Event> pollEvent() {
        if (!hardware_)
            return std::nullopt;
        for (unsigned tries = 0; tries < 64; ++tries) {
            arcade_platform::InputEvent input{};
            if (arcade_platform::call(arcade_platform::event_syscall, &input) <= 0)
                return std::nullopt;
            const auto position = translatePosition(input.x, input.y);
            if (input.kind >= 3 && input.kind <= 5)
                pointer_ = position;
            if (input.kind == 1 && !keyRepeat_ && input.code < Keyboard::pressed.size() &&
                Keyboard::pressed[input.code])
                continue;
            return eventFromPlatform(input, position);
        }
        return std::nullopt;
    }
    void display() {
        if (hardware_) {
            // A software cursor keeps mouse-driven board games usable without
            // relying on firmware or a window-system hardware cursor.
            const Vector2f p{float(pointer_.x), float(pointer_.y)};
            auto cursor = [&](std::vector<Vector2f> points, Color color) {
                for (auto &point : points)
                    point = viewport_.raster(point);
                polygon(points, color);
            };
            cursor({p, p + Vector2f{0, 19}, p + Vector2f{5, 14}, p + Vector2f{9, 23},
                    p + Vector2f{13, 21}, p + Vector2f{9, 13}, p + Vector2f{16, 13}},
                   Color::Black);
            cursor({p + Vector2f{1, 2}, p + Vector2f{1, 16}, p + Vector2f{5, 11},
                    p + Vector2f{10, 20}, p + Vector2f{11, 20}, p + Vector2f{7, 11},
                    p + Vector2f{12, 11}},
                   Color::White);
            auto *address =
                reinterpret_cast<volatile std::uint8_t *>(std::uintptr_t(framebuffer_.address));
            const bool native32 = framebuffer_.bpp == 32 && (framebuffer_.address & 3) == 0 &&
                                  (framebuffer_.pitch & 3) == 0;
            for (unsigned y = 0; y < size_.y; ++y) {
                const auto *source = surface_.data() + std::size_t(y) * size_.x;
                auto *row = address + std::size_t(y) * framebuffer_.pitch;
                if (native32) {
                    auto *destination = reinterpret_cast<volatile std::uint32_t *>(row);
                    for (unsigned x = 0; x < size_.x; ++x) {
                        const auto c = source[x];
                        destination[x] = (std::uint32_t(c.r) << framebuffer_.red_position) |
                                         (std::uint32_t(c.g) << framebuffer_.green_position) |
                                         (std::uint32_t(c.b) << framebuffer_.blue_position);
                    }
                } else {
                    const unsigned bytes = framebuffer_.bpp / 8;
                    for (unsigned x = 0; x < size_.x; ++x) {
                        const auto c = source[x];
                        const std::uint32_t value =
                            (std::uint32_t(c.r) << framebuffer_.red_position) |
                            (std::uint32_t(c.g) << framebuffer_.green_position) |
                            (std::uint32_t(c.b) << framebuffer_.blue_position);
                        auto *destination = row + std::size_t(x) * bytes;
                        for (unsigned b = 0; b < bytes; ++b)
                            destination[b] = std::uint8_t(value >> (8 * b));
                    }
                }
            }
            arcade_platform::call(arcade_platform::present_syscall);
        }
        if (rate_) {
            const auto interval = 1000000000 / std::int64_t(rate_), now = monotonicNanoseconds();
            const auto remaining = interval - (now - lastPresent_);
            if (remaining > 0) {
                timespec delay{time_t(remaining / 1000000000), long(remaining % 1000000000)};
                nanosleep(&delay, nullptr);
            }
        }
        lastPresent_ = monotonicNanoseconds();
    }
};

// A self-contained PNG encoder: PNG chunks, zlib stored blocks, Adler32 and
// CRC32. This keeps --screenshot useful on the framebuffer and in host tests.
class Image {
    Vector2u size_;
    std::vector<Color> surface_;
    static void be32(std::vector<std::uint8_t> &out, std::uint32_t n) {
        for (int i = 3; i >= 0; --i)
            out.push_back(std::uint8_t(n >> (8 * i)));
    }
    static std::uint32_t crc32(const std::uint8_t *bytes, std::size_t size) {
        std::uint32_t crc = 0xffffffff;
        for (std::size_t i = 0; i < size; ++i) {
            crc ^= bytes[i];
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        return ~crc;
    }
    static void chunk(std::vector<std::uint8_t> &out, const char *type,
                      const std::vector<std::uint8_t> &bytes) {
        be32(out, std::uint32_t(bytes.size()));
        const auto start = out.size();
        for (int i = 0; i < 4; ++i)
            out.push_back(std::uint8_t(type[i]));
        out.insert(out.end(), bytes.begin(), bytes.end());
        be32(out, crc32(out.data() + start, bytes.size() + 4));
    }

  public:
    Image(Vector2u size = {}, std::vector<Color> surface = {})
        : size_(size), surface_(std::move(surface)) {}
    bool saveToFile(const std::string &path) const {
        if (!size_.x || !size_.y || surface_.size() != std::size_t(size_.x) * size_.y)
            return false;
        std::vector<std::uint8_t> raw;
        raw.reserve((std::size_t(size_.x) * 4 + 1) * size_.y);
        for (unsigned y = 0; y < size_.y; ++y) {
            raw.push_back(0);
            for (unsigned x = 0; x < size_.x; ++x) {
                auto c = surface_[std::size_t(y) * size_.x + x];
                raw.insert(raw.end(), {c.r, c.g, c.b, c.a});
            }
        }
        std::vector<std::uint8_t> compressed{0x78, 0x01};
        for (std::size_t offset = 0; offset < raw.size();) {
            const auto count = std::min(std::size_t(65535), raw.size() - offset);
            compressed.push_back(offset + count == raw.size() ? 1 : 0);
            compressed.push_back(std::uint8_t(count));
            compressed.push_back(std::uint8_t(count >> 8));
            const auto inverse = std::uint16_t(~std::uint16_t(count));
            compressed.push_back(std::uint8_t(inverse));
            compressed.push_back(std::uint8_t(inverse >> 8));
            compressed.insert(compressed.end(), raw.begin() + std::ptrdiff_t(offset),
                              raw.begin() + std::ptrdiff_t(offset + count));
            offset += count;
        }
        std::uint32_t a = 1, b = 0;
        for (auto v : raw) {
            a = (a + v) % 65521;
            b = (b + a) % 65521;
        }
        be32(compressed, (b << 16) | a);
        std::vector<std::uint8_t> png{137, 80, 78, 71, 13, 10, 26, 10}, ihdr;
        be32(ihdr, size_.x);
        be32(ihdr, size_.y);
        ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
        chunk(png, "IHDR", ihdr);
        chunk(png, "IDAT", compressed);
        chunk(png, "IEND", {});
        std::ofstream file(path, std::ios::binary);
        if (!file)
            return false;
        file.write(reinterpret_cast<const char *>(png.data()), std::streamsize(png.size()));
        return bool(file);
    }
};
class Texture {
    Vector2u size_;
    std::vector<Color> surface_;

  public:
    explicit Texture(Vector2u size = {}) : size_(size) {}
    void update(const RenderWindow &window) {
        size_ = window.getSize();
        surface_ = window.pixels();
    }
    Image copyToImage() const { return Image(size_, surface_); }
};
}
