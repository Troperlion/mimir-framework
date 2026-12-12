#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace Mimir::Sampling {
using Tensor = std::vector<float>;
enum class Sampler {
    Euler,
    EulerAncestral,
    Heun,
    LMS,
    DDIM,
    DDPM,
    DPM2,
    DPM2Ancestral,
    DPMpp2M,
    DPMpp2MSDE,
    DPMpp3MSDE,
    DPMpp2SAncestral,
    UniPC,
    LCM,
    DEIS,
    IPNDM,
    RESMultistep
};
enum class Scheduler { Karras, Exponential, Normal, Beta, SGMUniform, Simple, DDIMUniform };
Sampler parseSampler(const std::string &name);
Scheduler parseScheduler(const std::string &name);
const char *name(Sampler sampler);
const char *name(Scheduler scheduler);
std::vector<std::string> samplers();
std::vector<std::string> schedulers();

// Variance-preserving training schedule. sigma = sqrt((1-alpha_bar)/alpha_bar).
// Continuous times interpolate log(sigma), never nearest-neighbour roundings.
class VPSchedule {
  public:
    VPSchedule(int training_steps = 1000, double beta_start = .00085, double beta_end = .012);
    double sigma(double timestep) const;
    double timestep(double sigma) const;
    const std::vector<double> &sigmas() const { return sigmas_; }

  private:
    std::vector<double> sigmas_;
};
struct Options {
    Sampler sampler = Sampler::DDIM;
    Scheduler scheduler = Scheduler::Normal;
    int steps = 30;
    unsigned order = 4; // LMS/IPNDM <=4, DEIS/UniPC <=3.
    std::uint64_t seed = 1337;
    double eta = 1, noise_scale = 1, rho = 7, beta_alpha = .6, beta_beta = .6;
};
// VE coordinates: input is clean + sigma*noise; return a clean/x0 estimate.
// A VP epsilon model uses input/sqrt(1+sigma^2), then returns
// input-sigma*epsilon.
using Denoiser = std::function<Tensor(const Tensor &, double)>;
// Return unit-variance noise; SDE calls use disjoint log-sigma intervals.
// An optional custom source permits externally supplied Brownian increments.
using NoiseSampler = std::function<Tensor(double, double, std::size_t)>;
using Progress = std::function<void(int, int)>;
class Diffusion {
  public:
    static std::vector<double> schedule(const VPSchedule &, const Options &);
    // Input is already scaled to the first sigma. All history/RNG is call-local.
    static Tensor sample(Tensor initial, const std::vector<double> &sigmas, const Denoiser &,
                         const Options &, const Progress &progress = {},
                         const NoiseSampler &noise = {});
    static Tensor noise(std::size_t count, double sigma, std::uint64_t seed);
};
} // namespace Mimir::Sampling
