#pragma once
#include "include/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace LumenAnnotation {
// Alternatives describe the same image. Select one reproducibly per diffusion
// seed, without changing the source caption or the checkpointed sampler RNG.
inline std::string trainingCaption(const std::string &primary, const nlohmann::json *annotation,
                                   unsigned int seed) {
    if (!annotation || !annotation->is_object() || !annotation->contains("captions"))
        return primary;
    const auto &captions = annotation->at("captions");
    std::vector<std::string> candidates;
    if (primary.find_first_not_of(" \t\r\n") != std::string::npos)
        candidates.push_back(primary);
    if (captions.contains("alternatives"))
        for (const auto &value : captions.at("alternatives")) {
            const auto text = value.get<std::string>();
            if (text.find_first_not_of(" \t\r\n") != std::string::npos &&
                std::find(candidates.begin(), candidates.end(), text) == candidates.end())
                candidates.push_back(text);
        }
    return candidates.empty() ? primary : candidates[seed % candidates.size()];
}

// Same foreground/background contract as DatasetItem::makeMaskLossWeights,
// area-averaged on the latent grid so narrow annotated regions survive reduction.
inline std::vector<float> maskWeights(const std::vector<unsigned char> *mask, int image_w,
                                      int image_h, int latent_w, int latent_h, int channels) {
    if (!mask || mask->empty())
        return {};
    if (image_w <= 0 || image_h <= 0 || latent_w <= 0 || latent_h <= 0 || channels <= 0 ||
        mask->size() != size_t(image_w) * image_h)
        throw std::invalid_argument("Lumen: mask must contain image_w * image_h grayscale pixels");
    const size_t pixels = size_t(latent_w) * latent_h;
    std::vector<float> weights(pixels * channels);
    double sum = 0;
    for (int y = 0; y < latent_h; ++y)
        for (int x = 0; x < latent_w; ++x) {
            const double x0 = double(x) * image_w / latent_w,
                         x1 = double(x + 1) * image_w / latent_w;
            const double y0 = double(y) * image_h / latent_h,
                         y1 = double(y + 1) * image_h / latent_h;
            double foreground = 0;
            for (int iy = int(std::floor(y0)); iy < std::min(image_h, int(std::ceil(y1))); ++iy)
                for (int ix = int(std::floor(x0)); ix < std::min(image_w, int(std::ceil(x1))); ++ix)
                    if (mask->at(size_t(iy) * image_w + ix) != 0)
                        foreground +=
                            std::max(0., std::min(x1, ix + 1.) - std::max(x0, double(ix))) *
                            std::max(0., std::min(y1, iy + 1.) - std::max(y0, double(iy)));
            const float value = float(1. + 3. * foreground / ((x1 - x0) * (y1 - y0)));
            sum += value;
            for (int c = 0; c < channels; ++c)
                weights[size_t(c) * pixels + size_t(y) * latent_w + x] = value;
        }
    for (auto &value : weights)
        value *= float(pixels / sum);
    return weights;
}
} // namespace LumenAnnotation
