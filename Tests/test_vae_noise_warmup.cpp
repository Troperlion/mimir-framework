#include "test_utils.hpp"
#include "Layers.hpp"
#include "RngContext.hpp"
#include "runtimes/AbstractRuntime.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include "runtimes/opencl/OpenCLRuntime.hpp"
#include "runtimes/vulkan/VulkanRuntime.hpp"
#include <limits>
#include <memory>

class FixedNoiseRuntime final : public AbstractRuntime {
  public:
    int calls = 0, sampled = 0;
    const char *name() const override { return "FIXED_NOISE"; }
    bool initialize(const RuntimeConfig &cfg) override {
        config_ = cfg;
        return true;
    }
    void shutdown() override {}
    bool isInitialized() const override { return true; }
    bool linearForward(const float *, const float *, const float *, float *, int, int,
                       int) override {
        return false;
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &in,
                      std::vector<std::vector<float>> &out, const Layer &layer,
                      bool sample) override {
        ++calls;
        if (sample)
            ++sampled;
        if (layer.type_enum != LayerType::Reparameterize || in.size() < 2 || !in[0] || !in[1] ||
            in[0]->size() != in[1]->size())
            return false;
        constexpr float epsilon[]{2.f, -1.f, .5f, -3.f};
        out = {*in[0]};
        if (sample)
            for (size_t i = 0; i < out[0].size(); ++i)
                out[0][i] += std::exp(.5f * (*in[1])[i]) * epsilon[i % 4];
        return true;
    }
};

int main(int argc, char **argv) {
    FixedNoiseRuntime fake;
    RuntimeConfig config;
    fake.initialize(config);
    CpuRuntime cpu;
    TASSERT_TRUE(cpu.initialize(config));
    Layer layer("posterior", "Reparameterize", 0);
    std::vector<float> mu{1.f, -2.f, .5f, 3.f}, logvar{0.f, std::log(4.f), -.4f, .8f},
        gradient{1.f, 2.f, -3.f, .5f};
    const std::vector<const std::vector<float> *> in{&mu, &logvar};
    for (float alpha : {0.f, .25f, .5f, 1.f}) {
        RuntimeForwardContext context;
        context.latent_noise_scale = alpha;
        std::vector<std::vector<float>> out;
        const auto sampled_before = fake.sampled;
        TASSERT_TRUE(fake.forwardLayerWithContext(in, out, layer, true, context));
        TASSERT_TRUE(fake.sampled == sampled_before + (alpha > 0.f ? 1 : 0));
        constexpr float epsilon[]{2.f, -1.f, .5f, -3.f};
        for (size_t i = 0; i < mu.size(); ++i)
            TASSERT_NEAR(out[0][i], mu[i] + alpha * std::exp(.5f * logvar[i]) * epsilon[i], 1e-6f);

        const auto saved = out[0];
        RuntimeBackwardContext backward;
        backward.output = &saved;
        std::vector<std::vector<float>> derivatives;
        TASSERT_TRUE(
            cpu.backwardLayerWithContext(in, {&gradient}, derivatives, layer, true, backward));
        for (size_t i = 0; i < mu.size(); ++i) {
            TASSERT_NEAR(derivatives[0][i], gradient[i], 1e-6f);
            TASSERT_NEAR(derivatives[1][i], .5f * gradient[i] * (saved[i] - mu[i]), 1e-6f);
        }
        // Numeric derivatives use the same fixed epsilon for every evaluation.
        auto objective = [&]() {
            std::vector<std::vector<float>> value;
            if (!fake.forwardLayerWithContext(in, value, layer, true, context))
                throw std::runtime_error("fixed posterior failed");
            double total = 0;
            for (size_t i = 0; i < gradient.size(); ++i)
                total += double(gradient[i]) * value[0][i];
            return total;
        };
        for (size_t i = 0; i < mu.size(); ++i) {
            constexpr float h = 1e-3f;
            const float previous_mu = mu[i];
            mu[i] = previous_mu + h;
            const double plus_mu = objective();
            mu[i] = previous_mu - h;
            const double minus_mu = objective();
            mu[i] = previous_mu;
            TASSERT_NEAR(derivatives[0][i], (plus_mu - minus_mu) / (2 * h), 2e-3f);
            const float previous_logvar = logvar[i];
            logvar[i] = previous_logvar + h;
            const double plus = objective();
            logvar[i] = previous_logvar - h;
            const double minus = objective();
            logvar[i] = previous_logvar;
            TASSERT_NEAR(derivatives[1][i], (plus - minus) / (2 * h), 2e-3f);
        }
    }
    RuntimeForwardContext context;
    context.latent_noise_scale = .5f;
    std::vector<std::vector<float>> out;
    auto sampled_before = fake.sampled;
    TASSERT_TRUE(fake.forwardLayerWithContext(in, out, layer, false, context));
    TASSERT_TRUE(out[0] == mu && fake.sampled == sampled_before);
    context.stochastic_latent = false;
    TASSERT_TRUE(fake.forwardLayerWithContext(in, out, layer, true, context));
    TASSERT_TRUE(out[0] == mu && fake.sampled == sampled_before);
    context.stochastic_latent = true;
    for (float invalid : {-.1f, 1.1f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        context.latent_noise_scale = invalid;
        const auto calls = fake.calls;
        const auto previous = out;
        TASSERT_TRUE(!fake.forwardLayerWithContext(in, out, layer, true, context));
        TASSERT_TRUE(fake.calls == calls && out == previous);
    }
    // The real CPU backend must not consume noise at alpha=0, and alpha is
    // applied after its seeded sampler rather than changing the RNG sequence.
    context.latent_noise_scale = 0.f;
    {
        MimirRng::ScopedSeed seeded(42);
        const auto random_before = MimirRng::generator();
        TASSERT_TRUE(cpu.forwardLayerWithContext(in, out, layer, true, context));
        TASSERT_TRUE(out[0] == mu && MimirRng::generator() == random_before);
    }
    std::vector<float> full, scaled;
    for (float alpha : {1.f, .25f}) {
        MimirRng::ScopedSeed seeded(42);
        context.latent_noise_scale = alpha;
        TASSERT_TRUE(cpu.forwardLayerWithContext(in, out, layer, true, context));
        (alpha == 1.f ? full : scaled) = out[0];
    }
    for (size_t i = 0; i < mu.size(); ++i)
        TASSERT_NEAR(scaled[i], mu[i] + .25f * (full[i] - mu[i]), 1e-6f);
    const std::string backend = argc > 1 ? argv[1] : "CPU";
    std::unique_ptr<AbstractRuntime> native;
    if (backend == "CPU")
        native = std::make_unique<CpuRuntime>();
#ifdef ENABLE_OPENCL
    if (backend == "OPENCL")
        native = std::make_unique<OpenCLRuntime>();
#endif
#ifdef ENABLE_VULKAN
    if (backend == "VULKAN")
        native = std::make_unique<VulkanRuntime>();
#endif
    RuntimeConfig native_config;
    native_config.backend = backend;
    if (!native || !native->initialize(native_config) ||
        !runtimeCapabilityIsNative(native->queryForwardOperationCapability(layer, in, true))) {
        std::cout << "SKIP: posterior backend unavailable " << backend << '\n';
        return 77;
    }
    context.stochastic_latent = true;
    context.latent_noise_scale = 0.f;
    TASSERT_TRUE(native->forwardLayerWithContext(in, out, layer, true, context));
    TASSERT_TRUE(out[0] == mu);
    context.latent_noise_scale = .5f;
    TASSERT_TRUE(native->forwardLayerWithContext(in, out, layer, true, context));
    const auto native_sample = out[0];
    TASSERT_TRUE(native_sample != mu);
    RuntimeBackwardContext backward;
    backward.output = &native_sample;
    std::vector<std::vector<float>> derivatives;
    TASSERT_TRUE(
        native->backwardLayerWithContext(in, {&gradient}, derivatives, layer, true, backward));
    for (size_t i = 0; i < mu.size(); ++i) {
        TASSERT_NEAR(derivatives[0][i], gradient[i], 3e-5f);
        TASSERT_NEAR(derivatives[1][i], .5f * gradient[i] * (native_sample[i] - mu[i]), 3e-5f);
    }
    TASSERT_TRUE(native->forwardLayerWithContext(in, out, layer, false, context));
    TASSERT_TRUE(out[0] == mu);
    std::cout
        << "VAE_NOISE_WARMUP_OK backend=" << backend
        << " scaled posterior, exact saved-sample gradients, zero-noise RNG, inference and validation\n";
}
