#pragma once
#include <cstdint>

namespace mimir::viz::desktop {
// X11 / XWayland windows match the installed mimir.desktop launcher.
bool setLinuxDesktopIdentity(unsigned long window);
bool setLinuxDesktopIcon(unsigned long window, unsigned width, unsigned height,
                         const std::uint8_t *rgba);
}
