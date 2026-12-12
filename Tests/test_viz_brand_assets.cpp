#include "test_utils.hpp"
#include "viz/BrandAssets.hpp"
#include "Sha256.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

int main() {
    const auto &icon = Mimir::Viz::mimirIconRaster();
    TASSERT_TRUE(icon.width == 256 && icon.height == 256 && icon.rgba);
    const auto pixel = [&](unsigned x, unsigned y, unsigned channel) {
        return icon.rgba[(y * icon.width + x) * 4 + channel];
    };
    TASSERT_TRUE(pixel(0, 0, 3) == 0); // SVG rounded corners remain transparent.
    TASSERT_TRUE(pixel(128, 16, 0) == 21 && pixel(128, 16, 1) == 25 && pixel(128, 16, 2) == 31);
    TASSERT_TRUE(pixel(64, 128, 0) == 98 && pixel(64, 128, 1) == 214 && pixel(64, 128, 2) == 168);
    const auto &rows = Mimir::Viz::mimirTerminalIconRows();
    TASSERT_TRUE(rows.size() == 6);
    for (const auto &row : rows) {
        TASSERT_TRUE(row.find("\033[38;2;") != std::string::npos);
        size_t count = 0, position = 0;
        while ((position = row.find("▀", position)) != std::string::npos) {
            ++count;
            position += 3;
        }
        TASSERT_TRUE(count == 12);
        TASSERT_TRUE(row.substr(row.size() - 4) == "\033[0m");
    }
    const auto previous = std::filesystem::current_path();
    std::filesystem::current_path(std::filesystem::temp_directory_path());
    const auto svg = Mimir::Viz::resolveVizAsset("assets/viz/mimir.svg");
    TASSERT_TRUE(!svg.empty());
    TASSERT_TRUE(!Mimir::Viz::resolveVizAsset("validation-reward.png").empty());
    TASSERT_TRUE(!Mimir::Viz::resolveVizAsset("validation-penalty.png").empty());
    TASSERT_TRUE(Mimir::Viz::resolveVizAsset("missing-viz-asset.png").empty());
    std::filesystem::current_path(previous);
    std::ifstream input(svg, std::ios::binary);
    const std::string source((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    TASSERT_TRUE(sha256(source) == Mimir::Viz::mimirIconSourceHash());
    std::cout
        << "VIZ_BRAND_ASSETS_OK canonical SVG pixels/hash, terminal icon, paths independent of cwd\n";
}
