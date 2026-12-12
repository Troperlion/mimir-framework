#pragma once
#include "Diffusion.hpp"
#include "include/json.hpp"

namespace Mimir::Sampling {
// Single native discovery/selection interface; Lua/tools consume this catalog.
// A model owns cfg.sampler / cfg.scheduler. Per-call options override keys.
class Registry {
  public:
    static nlohmann::json catalog();
    static Options resolve(const nlohmann::json &model_config,
                           const nlohmann::json &overrides = nlohmann::json::object());
    static nlohmann::json configuration(const Options &);
};
// Algorithm dispatch is separate from the layer RuntimeRouter (CPU/GPU).
// The denoiser callback continues to use that router for its forward passes.
class Router {
  public:
    static Tensor generate(std::size_t count, const VPSchedule &, const Denoiser &,
                           const nlohmann::json &model_config,
                           const nlohmann::json &overrides = nlohmann::json::object(),
                           const Progress &progress = {}, const NoiseSampler &noise = {});
};
} // namespace Mimir::Sampling
