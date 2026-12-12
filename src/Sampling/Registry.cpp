#include "Registry.hpp"
#include <cmath>
#include <stdexcept>
namespace Mimir::Sampling {
using json = nlohmann::json;
json Registry::configuration(const Options &o) {
    return {{"sampler", name(o.sampler)},
            {"scheduler", name(o.scheduler)},
            {"steps", o.steps},
            {"order", o.order},
            {"seed", o.seed},
            {"eta", o.eta},
            {"noise_scale", o.noise_scale},
            {"rho", o.rho},
            {"beta_alpha", o.beta_alpha},
            {"beta_beta", o.beta_beta}};
}
Options Registry::resolve(const json &model, const json &overrides) {
    if (!model.is_object() || !overrides.is_object())
        throw std::invalid_argument("Sampling: configuration/overrides must be objects");
    json cfg = configuration(Options{});
    auto merge = [&](const json &incoming) {
        if (!incoming.is_object())
            throw std::invalid_argument("Sampling: model.sampling must be an object");
        for (auto it = incoming.begin(); it != incoming.end(); ++it) {
            if (!cfg.contains(it.key()))
                throw std::invalid_argument("Sampling: unknown option '" + it.key() + "'");
            cfg[it.key()] = it.value();
        }
    };
    if (model.contains("sampling") && model["sampling"].is_object())
        merge(model.at("sampling")); // Optional numerical settings / legacy grouping.
    const bool model_layout = model.contains("type") || model.contains("image_w") ||
                              model.contains("latent_w") || model.contains("architecture");
    for (auto it = model.begin(); it != model.end(); ++it) {
        if (it.key() == "sampler" || it.key() == "scheduler" ||
            (!model_layout && cfg.contains(it.key())))
            cfg[it.key()] = it.value();
    }
    merge(overrides);
    for (auto key : {"sampler", "scheduler"})
        if (!cfg[key].is_string())
            throw std::invalid_argument(std::string("Sampling: ") + key + " must be a string");
    for (auto key : {"steps", "order", "seed"}) {
        if (!cfg[key].is_number())
            throw std::invalid_argument(std::string("Sampling: ") + key + " must be an integer");
        const double value = cfg[key].get<double>();
        if (!std::isfinite(value) || value < 0 || std::floor(value) != value)
            throw std::invalid_argument(std::string("Sampling: ") + key +
                                        " must be a non-negative integer");
    }
    if (cfg["seed"].is_number_float() && cfg["seed"].get<double>() > 9007199254740991.)
        throw std::invalid_argument("Sampling: floating seed exceeds exact integer precision");
    if (cfg["steps"].get<double>() > 100000 || cfg["order"].get<double>() > 4)
        throw std::invalid_argument("Sampling: steps/order out of range");
    Options o;
    o.sampler = parseSampler(cfg["sampler"]);
    o.scheduler = parseScheduler(cfg["scheduler"]);
    o.steps = cfg["steps"].get<int>();
    o.order = cfg["order"].get<unsigned>();
    o.seed = cfg["seed"].get<std::uint64_t>();
    for (auto key : {"eta", "noise_scale", "rho", "beta_alpha", "beta_beta"})
        if (!cfg[key].is_number())
            throw std::invalid_argument(std::string("Sampling: ") + key + " must be numeric");
    o.eta = cfg["eta"];
    o.noise_scale = cfg["noise_scale"];
    o.rho = cfg["rho"];
    o.beta_alpha = cfg["beta_alpha"];
    o.beta_beta = cfg["beta_beta"];
    // Shared validation; no model, weights or RNG is required to select a method.
    if (o.steps < 1 || o.order < 1)
        throw std::invalid_argument("Sampling: steps/order must be positive");
    auto validation = o;
    validation.steps = 1;
    validation.scheduler = Scheduler::Normal;
    (void)Diffusion::schedule(VPSchedule(2), validation);
    return o;
}
json Registry::catalog() {
    json s = json::array(), schedules = json::array();
    for (const auto &n : samplers()) {
        auto algorithm = parseSampler(n);
        bool stochastic = algorithm == Sampler::EulerAncestral || algorithm == Sampler::DDPM ||
                          algorithm == Sampler::DPM2Ancestral || algorithm == Sampler::DPMpp2MSDE ||
                          algorithm == Sampler::DPMpp3MSDE ||
                          algorithm == Sampler::DPMpp2SAncestral || algorithm == Sampler::LCM;
        int order = 1;
        switch (algorithm) {
        case Sampler::Heun:
        case Sampler::DPM2:
        case Sampler::DPM2Ancestral:
        case Sampler::DPMpp2M:
        case Sampler::DPMpp2MSDE:
        case Sampler::DPMpp2SAncestral:
        case Sampler::RESMultistep:
            order = 2;
            break;
        case Sampler::DPMpp3MSDE:
        case Sampler::UniPC:
        case Sampler::DEIS:
            order = 3;
            break;
        case Sampler::LMS:
        case Sampler::IPNDM:
            order = 4;
            break;
        default:
            break;
        }
        s.push_back({{"name", n},
                     {"stochastic", stochastic},
                     {"max_order", order},
                     {"prediction", "x0"},
                     {"coordinates", "VE_sigma"},
                     {"requirement", algorithm == Sampler::LCM ? "consistency_distilled_denoiser"
                                                               : "diffusion_denoiser"}});
    }
    for (const auto &n : schedulers())
        schedules.push_back(
            {{"name", n},
             {"terminal_sigma", 0},
             {"parameters", n == "karras" ? json::array({"rho"})
                                          : (n == "beta" ? json::array({"beta_alpha", "beta_beta"})
                                                         : json::array())}});
    return {{"samplers", s},
            {"schedulers", schedules},
            {"defaults", configuration(Options{})},
            {"model_config_keys", json::array({"sampler", "scheduler"})}};
}
Tensor Router::generate(size_t count, const VPSchedule &vp, const Denoiser &model,
                        const json &config, const json &overrides, const Progress &progress,
                        const NoiseSampler &noise_source) {
    auto o = Registry::resolve(config, overrides);
    auto sigmas = Diffusion::schedule(vp, o);
    return Diffusion::sample(Diffusion::noise(count, sigmas.front(), o.seed), sigmas, model, o,
                             progress, noise_source);
}
} // namespace Mimir::Sampling
