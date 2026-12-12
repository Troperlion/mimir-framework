#pragma once

#include <string>
#include <vector>

namespace Mimir::Viz {

struct BrandRaster {
    unsigned width = 0;
    unsigned height = 0;
    const unsigned char* rgba = nullptr;
};

// Both forms are generated from assets/viz/mimir.svg; no runtime SVG renderer.
const BrandRaster& mimirIconRaster();
const std::vector<std::string>& mimirTerminalIconRows(); // Twelve columns, six rows.
const char* mimirIconSourceHash();

// Accepts "validation-reward.png" or "assets/viz/validation-reward.png".
// Search installed/workspace assets even if the caller changed working directory.
std::string resolveVizAsset(const std::string& relative);

}
