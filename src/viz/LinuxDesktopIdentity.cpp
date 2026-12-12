#include "LinuxDesktopIdentity.hpp"
#include <vector>
#ifdef MIMIR_VIZ_X11_IDENTITY
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xatom.h>
#endif

namespace mimir::viz::desktop {
bool setLinuxDesktopIdentity(unsigned long window) {
#ifdef MIMIR_VIZ_X11_IDENTITY
    Display *display = XOpenDisplay(nullptr);
    if (!display || !window) {
        if (display)
            XCloseDisplay(display);
        return false;
    }
    XClassHint hint;
    hint.res_name = const_cast<char *>("mimir");
    hint.res_class = const_cast<char *>("Mimir");
    XSetClassHint(display, window, &hint);
    const Atom utf8 = XInternAtom(display, "UTF8_STRING", False);
    const Atom application = XInternAtom(display, "_GTK_APPLICATION_ID", False);
    const unsigned char id[] = "mimir";
    XChangeProperty(display, window, application, utf8, 8, PropModeReplace, id, sizeof(id) - 1);
    XSync(display, False);
    XCloseDisplay(display);
    return true;
#else
    (void)window;
    return false;
#endif
}

bool setLinuxDesktopIcon(unsigned long window, unsigned width, unsigned height,
                         const std::uint8_t *rgba) {
#ifdef MIMIR_VIZ_X11_IDENTITY
    if (!window || !width || !height || !rgba || width > 1024 || height > 1024)
        return false;
    Display *display = XOpenDisplay(nullptr);
    if (!display)
        return false;
    // Xlib's format=32 ABI takes native unsigned longs, including on LP64.
    std::vector<unsigned long> argb(2 + size_t(width) * height);
    argb[0] = width;
    argb[1] = height;
    for (size_t i = 0; i < size_t(width) * height; ++i)
        argb[i + 2] = (static_cast<unsigned long>(rgba[i * 4 + 3]) << 24) |
                      (static_cast<unsigned long>(rgba[i * 4]) << 16) |
                      (static_cast<unsigned long>(rgba[i * 4 + 1]) << 8) | rgba[i * 4 + 2];
    const Atom icon = XInternAtom(display, "_NET_WM_ICON", False);
    XChangeProperty(display, window, icon, XA_CARDINAL, 32, PropModeReplace,
                    reinterpret_cast<const unsigned char *>(argb.data()), int(argb.size()));
    XSync(display, False);
    XCloseDisplay(display);
    return true;
#else
    (void)window;
    (void)width;
    (void)height;
    (void)rgba;
    return false;
#endif
}
}
