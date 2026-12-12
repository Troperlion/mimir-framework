#include "test_utils.hpp"
#include "viz/BrandAssets.hpp"
#include "viz/LinuxDesktopIdentity.hpp"
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xatom.h>
#include <string>

int main() {
    Display *display = XOpenDisplay(nullptr);
    if (!display) {
        std::cout << "SKIP X11 display unavailable\n";
        return 77;
    }
    const Window window =
        XCreateSimpleWindow(display, DefaultRootWindow(display), -10000, -10000, 1, 1, 0, 0, 0);
    XSync(display, False); // The helper uses its own X11 connection.
    TASSERT_TRUE(mimir::viz::desktop::setLinuxDesktopIdentity(window));
    const auto &brand = Mimir::Viz::mimirIconRaster();
    TASSERT_TRUE(
        mimir::viz::desktop::setLinuxDesktopIcon(window, brand.width, brand.height, brand.rgba));
    XClassHint hint{};
    TASSERT_TRUE(XGetClassHint(display, window, &hint));
    TASSERT_TRUE(std::string(hint.res_name) == "mimir" && std::string(hint.res_class) == "Mimir");
    XFree(hint.res_name);
    XFree(hint.res_class);
    Atom type = None;
    int format = 0;
    unsigned long count = 0, after = 0;
    unsigned char *data = nullptr;
    TASSERT_TRUE(XGetWindowProperty(
                     display, window, XInternAtom(display, "_GTK_APPLICATION_ID", False), 0, 32,
                     False, AnyPropertyType, &type, &format, &count, &after, &data) == Success);
    TASSERT_TRUE(format == 8 && std::string(reinterpret_cast<char *>(data), count) == "mimir");
    XFree(data);
    data = nullptr;
    TASSERT_TRUE(XGetWindowProperty(display, window, XInternAtom(display, "_NET_WM_ICON", False), 0,
                                    262144, False, XA_CARDINAL, &type, &format, &count, &after,
                                    &data) == Success);
    TASSERT_TRUE(type == XA_CARDINAL && format == 32 && count == 2 + brand.width * brand.height &&
                 after == 0);
    const auto *icon = reinterpret_cast<unsigned long *>(data);
    TASSERT_TRUE(icon[0] == brand.width && icon[1] == brand.height);
    const size_t center = (size_t(128) * brand.width + 64) * 4;
    const unsigned long expected = (static_cast<unsigned long>(brand.rgba[center + 3]) << 24) |
                                   (static_cast<unsigned long>(brand.rgba[center]) << 16) |
                                   (static_cast<unsigned long>(brand.rgba[center + 1]) << 8) |
                                   brand.rgba[center + 2];
    const unsigned long actual = icon[2 + size_t(128) * brand.width + 64];
    // XGetWindowProperty may sign-extend format-32 values into an LP64 long.
    // Compare the CARDINAL protocol bits, not that host-only sign extension.
    std::cout << "X11_ICON_STORAGE raw=0x" << std::hex << actual << " expected=0x" << expected
              << std::dec << '\n';
    TASSERT_TRUE(static_cast<std::uint32_t>(actual) == static_cast<std::uint32_t>(expected));
    XFree(data);
    XDestroyWindow(display, window);
    XCloseDisplay(display);
    std::cout
        << "VIZ_DESKTOP_IDENTITY_OK WM_CLASS, desktop application ID and canonical SVG EWMH icon\n";
}
