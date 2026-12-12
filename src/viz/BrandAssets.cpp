#include "BrandAssets.hpp"

#ifndef MIMIR_VIZ_BRAND_DATA_HEADER
#define MIMIR_VIZ_BRAND_DATA_HEADER "MimirIconData.hpp"
#endif
#include MIMIR_VIZ_BRAND_DATA_HEADER

#include <filesystem>
#include <sstream>
#include <system_error>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace Mimir::Viz {
namespace {
std::filesystem::path executablePath() {
#if defined(_WIN32)
    std::wstring name(32768, L'\0');
    const DWORD size = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
    if (size && size < name.size()) {
        name.resize(size);
        return std::filesystem::path(name);
    }
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string name(size, '\0');
    if (!_NSGetExecutablePath(name.data(), &size))
        return std::filesystem::path(name.c_str());
#elif defined(__linux__)
    std::error_code error;
    auto path = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error)
        return path;
#endif
    return {};
}

bool regularFile(const std::filesystem::path &path) {
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) && !error;
}
}

const BrandRaster &mimirIconRaster() {
    static const std::vector<unsigned char> pixels = [] {
        std::vector<unsigned char> result;
        result.reserve(size_t(BrandData::width) * BrandData::height * 4);
        for (size_t i = 0; i < sizeof(BrandData::runs) / sizeof(BrandData::runs[0]); i += 2) {
            const auto color = BrandData::runs[i + 1];
            for (std::uint32_t count = 0; count < BrandData::runs[i]; ++count) {
                result.push_back(static_cast<unsigned char>(color >> 24));
                result.push_back(static_cast<unsigned char>(color >> 16));
                result.push_back(static_cast<unsigned char>(color >> 8));
                result.push_back(static_cast<unsigned char>(color));
            }
        }
        return result;
    }();
    static const BrandRaster raster{BrandData::width, BrandData::height, pixels.data()};
    return raster;
}

const std::vector<std::string> &mimirTerminalIconRows() {
    static const std::vector<std::string> rows = [] {
        std::vector<std::string> result;
        auto channel = [](unsigned x, unsigned y, unsigned component) {
            const auto *pixel = BrandData::terminalPixels + (y * BrandData::terminalWidth + x) * 4;
            const unsigned background[] = {21, 25, 31};
            return (unsigned(pixel[component]) * pixel[3] +
                    background[component] * (255 - pixel[3]) + 127) /
                   255;
        };
        for (unsigned y = 0; y + 1 < BrandData::terminalHeight; y += 2) {
            std::ostringstream line;
            for (unsigned x = 0; x < BrandData::terminalWidth; ++x) {
                line << "\033[38;2;" << channel(x, y, 0) << ';' << channel(x, y, 1) << ';'
                     << channel(x, y, 2) << "m\033[48;2;" << channel(x, y + 1, 0) << ';'
                     << channel(x, y + 1, 1) << ';' << channel(x, y + 1, 2) << "m▀";
            }
            line << "\033[0m";
            result.push_back(line.str());
        }
        return result;
    }();
    return rows;
}

const char *mimirIconSourceHash() { return BrandData::sourceHash; }

std::string resolveVizAsset(const std::string &relative) {
    const std::filesystem::path requested(relative);
    if (requested.is_absolute())
        return regularFile(requested) ? requested.string() : std::string();
    const auto name = requested.filename();
    const auto workspace_relative =
        requested.has_parent_path() ? requested : std::filesystem::path("assets/viz") / name;
    std::error_code error;
    std::vector<std::filesystem::path> roots;
    const auto working = std::filesystem::current_path(error);
    if (!error)
        roots.push_back(working);
    const auto executable = executablePath();
    if (!executable.empty())
        roots.push_back(executable.parent_path());
    for (auto root : roots) {
        for (unsigned depth = 0; depth < 8 && !root.empty(); ++depth) {
            const auto candidate = root / workspace_relative;
            if (regularFile(candidate))
                return candidate.string();
            const auto installed = root / "share/mimir/viz" / name;
            if (regularFile(installed))
                return installed.string();
            const auto parent = root.parent_path();
            if (parent == root)
                break;
            root = parent;
        }
    }
#ifdef MIMIR_VIZ_SOURCE_ASSET_DIR
    const auto source = std::filesystem::path(MIMIR_VIZ_SOURCE_ASSET_DIR) / name;
    if (regularFile(source))
        return source.string();
#endif
    return {};
}
}
