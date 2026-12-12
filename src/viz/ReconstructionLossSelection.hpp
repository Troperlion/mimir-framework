#pragma once

#include "LiveModelConfig.hpp"
#include "runtimes/ops_loss_and_grad.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <string>

namespace mimir::viz {

// Keep the existing pixel-loss indices stable for the monitoring interfaces.
inline constexpr std::array<const char *, 7> reconstructionLossNames{
    {"mse", "mae", "huber", "charbonnier", "gaussian_nll", "bce", "ce"}};

inline int reconstructionLossIndex(const std::string &raw) {
    const auto name = RuntimeLossGrad::canonical_reconstruction_loss_name(raw);
    if (name == "l1" || name == "mae")
        return 1;
    if (name == "huber" || name == "smooth_l1" || name == "smoothl1")
        return 2;
    if (name == "charbonnier")
        return 3;
    if (name == "gaussian_nll" || name == "nll_gaussian")
        return 4;
    if (name == "bce")
        return 5;
    if (name == "ce")
        return 6;
    return 0;
}

inline const char *reconstructionLossName(int index) {
    return reconstructionLossNames[size_t(
        std::clamp(index, 0, int(reconstructionLossNames.size()) - 1))];
}

inline int nextReconstructionLoss(int current, int direction,
                                  const std::shared_ptr<LiveModelConfig> &config) {
    std::vector<int> allowed;
    bool constrained = false;
    if (config)
        for (const auto &entry : config->snapshot()) {
            if (entry.key != "recon_loss")
                continue;
            if (entry.owner == LiveModelConfig::Owner::ReadOnly)
                return current;
            constrained = !entry.choices.empty();
            for (const auto &choice : entry.choices)
                allowed.push_back(reconstructionLossIndex(choice));
            break;
        }
    const int count = int(reconstructionLossNames.size());
    for (int distance = 1; distance <= count; ++distance) {
        const int candidate = (current + (direction < 0 ? -distance : distance) + count) % count;
        if (!constrained || std::find(allowed.begin(), allowed.end(), candidate) != allowed.end())
            return candidate;
    }
    return current;
}

} // namespace mimir::viz
