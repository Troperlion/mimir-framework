#include "Sampling/Diffusion.hpp"
#include "Sampling/Registry.hpp"
#include "diffusion_reference_values.hpp"
#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <set>
using namespace Mimir::Sampling;
int main() {
    VPSchedule vp;
    for (double t : {0., .5, 35.125, 499.5, 999.})
        TASSERT_NEAR(vp.timestep(vp.sigma(t)), t, 1e-8);
    TASSERT_TRUE(parseSampler("DPM++ 2M SDE") == Sampler::DPMpp2MSDE);
    TASSERT_TRUE(parseSampler("Euler a") == Sampler::EulerAncestral);
    TASSERT_TRUE(parseScheduler("SGM Uniform") == Scheduler::SGMUniform);
    TASSERT_TRUE(samplers().size() == 17 && schedulers().size() == 7);
    for (const auto &scheduler : schedulers()) {
        Options o;
        o.steps = 20;
        o.scheduler = parseScheduler(scheduler);
        auto s = Diffusion::schedule(vp, o);
        TASSERT_TRUE(s.size() >= 2 && s.size() <= 21 && s.back() == 0);
        for (size_t i = 0; i + 1 < s.size(); ++i)
            TASSERT_TRUE(std::isfinite(s[i]) && s[i] > s[i + 1]);
        o.steps = 1;
        s = Diffusion::schedule(vp, o);
        TASSERT_TRUE(s.size() == 2 && s[0] > 0 && s[1] == 0);
    }
    // All scheduler/sampler pairs must handle a clean-data oracle and replay RNG.
    for (const auto &sn : samplers())
        for (const auto &sc : schedulers()) {
            Options o;
            o.sampler = parseSampler(sn);
            o.scheduler = parseScheduler(sc);
            o.steps = 9;
            o.seed = 41;
            auto sigmas = Diffusion::schedule(vp, o);
            auto initial = Diffusion::noise(7, sigmas[0], 13);
            int done = 0;
            bool callback_ok = true;
            auto oracle = [](const Tensor &x, double) { return Tensor(x.size(), .25f); };
            auto result = Diffusion::sample(initial, sigmas, oracle, o, [&](int i, int n) {
                callback_ok = callback_ok && i == ++done && n == int(sigmas.size() - 1);
            });
            TASSERT_TRUE(callback_ok && done == int(sigmas.size() - 1));
            for (float v : result)
                TASSERT_NEAR(v, .25f, 2e-6f);
            auto denoise = [](const Tensor &x, double s) {
                Tensor y = x;
                for (auto &v : y)
                    v = float(.2 * v + .15 * std::sin(s));
                return y;
            };
            auto first = Diffusion::sample(initial, sigmas, denoise, o),
                 second = Diffusion::sample(initial, sigmas, denoise, o);
            TASSERT_TRUE(first == second);
            for (float v : first)
                TASSERT_TRUE(std::isfinite(v));
        }
    // Independent reference vectors, including intermediate model evaluations.
    for (const auto &ref : sampling_references) {
        Options o;
        o.sampler = parseSampler(ref.name);
        auto d = [](const Tensor &x, double sigma) {
            return Tensor{float(.3 * x[0] + .2 * std::sin(sigma))};
        };
        auto n = [](double, double, std::size_t count) { return Tensor(count, .125f); };
        auto x = Diffusion::sample({2}, {2, 1.3, .7, .2, 0}, d, o, {}, n);
        if (std::abs(x[0] - ref.output) > 3e-6)
            std::cerr << ref.name << " actual=" << x[0] << " expected=" << ref.output << "\n";
        TASSERT_NEAR(x[0], ref.output, 3e-6);
    }
    auto catalog = Registry::catalog();
    TASSERT_TRUE(catalog["samplers"].size() == 17 && catalog["schedulers"].size() == 7);
    nlohmann::json config = {
        {"sampling",
         {{"sampler", "DPM++ 2M SDE"}, {"scheduler", "Karras"}, {"steps", 11}, {"seed", 7}}}};
    auto configured = Registry::resolve(config, {{"steps", 3}});
    TASSERT_TRUE(configured.sampler == Sampler::DPMpp2MSDE &&
                 configured.scheduler == Scheduler::Karras && configured.steps == 3 &&
                 configured.seed == 7);
    bool bad_config = false;
    try {
        Registry::resolve({{"sampling", {{"sampler", "missing"}}}});
    } catch (const std::invalid_argument &) {
        bad_config = true;
    }
    TASSERT_TRUE(bad_config);
    // Analytic ODE x'=x/(1+sigma^2), x(2)=sqrt(5): exact x(0)=1.
    auto gaussian = [](const Tensor &x, double s) { return Tensor{x[0] / float(1 + s * s)}; };
    auto error = [&](Sampler sampler, int steps) {
        Options o;
        o.sampler = sampler;
        o.noise_scale = 0;
        o.order = 3;
        std::vector<double> s;
        for (int i = 0; i <= steps; ++i)
            s.push_back(2. * (steps - i) / steps);
        return std::abs(Diffusion::sample({float(std::sqrt(5.))}, s, gaussian, o)[0] - 1);
    };
    for (auto sampler :
         {Sampler::Euler, Sampler::Heun, Sampler::LMS, Sampler::DPM2, Sampler::DPMpp2M,
          Sampler::UniPC, Sampler::DEIS, Sampler::IPNDM, Sampler::RESMultistep}) {
        if (!(error(sampler, 64) < error(sampler, 8)))
            std::cerr << name(sampler) << " errors " << error(sampler, 8) << " "
                      << error(sampler, 64) << "\n";
        TASSERT_TRUE(error(sampler, 64) < error(sampler, 8));
    }
    // Known first step, affine denoiser: Euler = 1.5, Heun = 1.325.
    for (auto sampler : {Sampler::Euler, Sampler::Heun}) {
        Options o;
        o.sampler = sampler;
        int calls = 0;
        float at_one = 0;
        auto model = [&](const Tensor &x, double s) {
            if (s == 1 && ++calls > 0)
                at_one = x[0];
            return Tensor{float(.3 * x[0] + .2 * s)};
        };
        Diffusion::sample({2}, {2, 1, 0}, model, o);
        TASSERT_NEAR(at_one, sampler == Sampler::Euler ? 1.5 : 1.325, 1e-6);
    }
    // Noise must actually affect nonterminal SDE trajectories, reproducibly.
    for (auto sampler : {Sampler::EulerAncestral, Sampler::DPMpp2MSDE, Sampler::DPMpp3MSDE,
                         Sampler::DDPM, Sampler::LCM}) {
        Options o;
        o.sampler = sampler;
        auto d = [](const Tensor &x, double) { return Tensor{x[0] * .5f}; };
        auto a = Diffusion::sample({1}, {2, 1, .5, 0}, d, o);
        o.seed++;
        auto b = Diffusion::sample({1}, {2, 1, .5, 0}, d, o);
        TASSERT_TRUE(a != b);
    }
    bool rejected = false;
    try {
        Options o;
        Diffusion::sample({0}, {1, 1, 0}, [](const Tensor &x, double) { return x; }, o);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    TASSERT_TRUE(rejected);
    rejected = false;
    try {
        parseSampler("fake_solver");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    TASSERT_TRUE(rejected);
    rejected = false;
    try {
        Options o;
        Diffusion::sample(
            {0}, {1, 0},
            [](const Tensor &, double) { return Tensor{std::numeric_limits<float>::quiet_NaN()}; },
            o);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    TASSERT_TRUE(rejected);
    return 0;
}
