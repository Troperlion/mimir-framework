#include "test_utils.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#ifdef ENABLE_VULKAN
#include "runtimes/vulkan/VulkanRuntime.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
void compare(const std::vector<float> &cpu, const std::vector<float> &gpu, const std::string &name,
             float absolute = 2e-5f, float relative = .004f) {
    require(cpu.size() == gpu.size(), name + " size mismatch");
    for (size_t i = 0; i < cpu.size(); ++i) {
        const float delta = std::abs(cpu[i] - gpu[i]);
        if (!std::isfinite(gpu[i]) ||
            delta > absolute + relative * std::max(std::abs(cpu[i]), std::abs(gpu[i])))
            throw std::runtime_error(name + " mismatch at " + std::to_string(i) + " CPU=" +
                                     std::to_string(cpu[i]) + " Vulkan=" + std::to_string(gpu[i]));
    }
}
#ifdef ENABLE_VULKAN
// Record only successful native operations. A CPU fallback cannot satisfy the
// temporal-op assertions below, even when its numbers happen to match.
class RecordedVulkan final : public AbstractRuntime {
  public:
    explicit RecordedVulkan(VulkanRuntime &native) : native_(native) { config_ = native.config(); }
    std::unordered_set<std::string> forward, backward;
    size_t loss_calls = 0;
    const char *name() const override { return "VULKAN"; }
    bool initialize(const RuntimeConfig &cfg) override {
        config_ = cfg;
        return native_.initialize(cfg);
    }
    void shutdown() override {}
    bool isInitialized() const override { return native_.isInitialized(); }
    bool supportsReconstructionLoss() const override {
        return native_.supportsReconstructionLoss();
    }
    bool reconstructionLoss(const RuntimeLossGrad::Request &request,
                            RuntimeLossGrad::LossWithGrad &result) override {
        const bool ok = native_.reconstructionLoss(request, result);
        if (ok)
            ++loss_calls;
        return ok;
    }
    bool linearForward(const float *x, const float *w, const float *b, float *y, int batch, int in,
                       int out) override {
        return native_.linearForward(x, w, b, y, batch, in, out);
    }
    bool supportsForwardLayerType(LayerType type) const override {
        return native_.supportsForwardLayerType(type);
    }
    bool supportsBackwardLayerType(LayerType type) const override {
        return native_.supportsBackwardLayerType(type);
    }
    RuntimeCapabilityLevel queryForwardCapability(LayerType type) const override {
        return native_.queryForwardCapability(type);
    }
    RuntimeCapabilityLevel queryBackwardCapability(LayerType type) const override {
        return native_.queryBackwardCapability(type);
    }
    RuntimeCapabilityLevel
    queryForwardOperationCapability(const Layer &layer,
                                    const std::vector<const std::vector<float> *> &inputs,
                                    bool training) const override {
        return native_.queryForwardOperationCapability(layer, inputs, training);
    }
    RuntimeCapabilityLevel queryBackwardOperationCapability(
        const Layer &layer, const std::vector<const std::vector<float> *> &inputs,
        const std::vector<const std::vector<float> *> &gradients, bool training) const override {
        return native_.queryBackwardOperationCapability(layer, inputs, gradients, training);
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &inputs,
                      std::vector<std::vector<float>> &outputs, const Layer &layer,
                      bool training) override {
        return forwardLayerWithContext(inputs, outputs, layer, training, {});
    }
    bool forwardLayerWithContext(const std::vector<const std::vector<float> *> &inputs,
                                 std::vector<std::vector<float>> &outputs, const Layer &layer,
                                 bool training, const RuntimeForwardContext &context) override {
        const bool ok = native_.forwardLayerWithContext(inputs, outputs, layer, training, context);
        if (ok)
            forward.insert(layer.name);
        return ok;
    }
    bool backwardLayer(const std::vector<const std::vector<float> *> &inputs,
                       const std::vector<const std::vector<float> *> &gradients,
                       std::vector<std::vector<float>> &result, Layer &layer,
                       bool training) override {
        return backwardLayerWithContext(inputs, gradients, result, layer, training, {});
    }
    bool backwardLayerWithContext(const std::vector<const std::vector<float> *> &inputs,
                                  const std::vector<const std::vector<float> *> &gradients,
                                  std::vector<std::vector<float>> &result, Layer &layer,
                                  bool training, const RuntimeBackwardContext &context) override {
        const bool ok =
            native_.backwardLayerWithContext(inputs, gradients, result, layer, training, context);
        if (ok)
            backward.insert(layer.name);
        return ok;
    }

  private:
    VulkanRuntime &native_;
};
#endif
}

int main() {
#ifndef ENABLE_VULKAN
    std::cout << "SKIP Lumen Vulkan parity: backend not compiled\n";
    return 77;
#else
    try {
        configureNativeRuntimeTest();
        setTestEnvironment("MIMIR_RUNTIME", "auto");
        setTestEnvironment("MIMIR_PLANNER_FUSION", "0");
        setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "0");
        setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
        setTestEnvironment("MIMIR_DISABLE_CUDA", "1");
        setTestEnvironment("MIMIR_DISABLE_OPENCL", "1");
        unsetTestEnvironment("MIMIR_DISABLE_VULKAN");
        LumenLatentDiffusionModel::Config cfg;
        cfg.image_w = cfg.latent_w = 4;
        cfg.image_h = cfg.latent_h = 4;
        cfg.image_c = cfg.latent_c = 3;
        cfg.patch_size = 2;
        cfg.hidden_size = 16;
        cfg.depth = 2;
        cfg.mlp_ratio = 2;
        cfg.vocab_size = 32;
        cfg.text_seq_len = 3;
        cfg.text_layers = 1;
        cfg.num_heads = 2;
        LumenLatentDiffusionModel cpu_model, gpu_model;
        for (auto *model : {&cpu_model, &gpu_model}) {
            model->buildFromConfig(cfg);
            model->allocateParams();
            model->initializeWeights("xavier", 41);
            model->modelConfig["inference_output_tensor"] = "x";
        }
        RuntimeConfig runtime_cfg;
        runtime_cfg.conv_enabled = runtime_cfg.linear_enabled = true;
        runtime_cfg.norm_enabled = runtime_cfg.attention_enabled = true;
        runtime_cfg.conv_min_ops = runtime_cfg.linear_min_ops = 0;
        runtime_cfg.norm_min_elements = runtime_cfg.attention_min_ops = 0;
        CpuRuntime cpu;
        require(cpu.initialize(runtime_cfg), "CPU runtime initialization");
        VulkanRuntime native;
        if (!native.initialize(runtime_cfg) || !native.usesPhysicalGpu()) {
            std::cout << "SKIP Lumen Vulkan parity: physical GPU unavailable\n";
            return 77;
        }
        RecordedVulkan gpu(native);
        auto &router = RuntimeRouter::instance();
        router.setActivators({}, {}, {}, {}, {});
        Optimizer unused_optimizer;
        std::mt19937 random(43);
        std::normal_distribution<float> gaussian;
        std::vector<float> sample(48), target(48), time(16), signal{.2f}, noise{.9797959f};
        for (auto *values : {&sample, &target})
            for (auto &value : *values)
                value = gaussian(random);
        for (int length : {3, 7}) {
            const int timestep = length == 3 ? 999 : 123;
            for (int i = 0; i < 8; ++i) {
                const float angle = timestep * std::exp(-std::log(10000.f) * i / 7);
                time[i] = std::sin(angle);
                time[i + 8] = std::cos(angle);
            }
            std::vector<int> ids(length);
            for (int i = 0; i < length; ++i)
                ids[i] = 3 + i;
            Model::TrainStepRequest request;
            request.float_inputs = {{"__input__", &sample},
                                    {"timestep", &time},
                                    {"diffusion_signal_scale", &signal},
                                    {"diffusion_noise_scale", &noise}};
            request.int_inputs = {{"text_ids", &ids}};
            request.target = &target;
            request.optimizer = &unused_optimizer;
            request.mode = Model::TrainStepMode::Accumulate;
            cpu_model.zeroGradients();
            router.setRuntimes(nullptr, nullptr, nullptr, nullptr, &cpu);
            const auto expected = cpu_model.trainStep(request);
            require(expected.has_value(), "CPU trainStep rejected");
            gpu_model.zeroGradients();
            router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &cpu);
            const auto actual = gpu_model.trainStep(request);
            require(actual.has_value(), "Vulkan trainStep rejected");
            require(std::abs(expected->loss - actual->loss) < 3e-4f, "loss mismatch");
            for (const char *tensor :
                 {"lumen/time/blocks_normalized", "lumen/dit/block1/time_scaled",
                  "lumen/dit/block1/conditioned", "lumen/dit/block2/out", "x"})
                compare(cpu_model.getTensor(tensor), gpu_model.getTensor(tensor), tensor, 3e-4f,
                        .003f);
            const auto &reference_layers = cpu_model.getLayers();
            const auto &actual_layers = gpu_model.getLayers();
            require(reference_layers.size() == actual_layers.size(), "layer count mismatch");
            for (size_t i = 0; i < reference_layers.size(); ++i)
                compare(reference_layers[i].grad_weights, actual_layers[i].grad_weights,
                        "gradient/" + reference_layers[i].name);
            compare(cpu_model.getLastInputGradient(), gpu_model.getLastInputGradient(),
                    "gradient/input");
            std::cout << "LUMEN_BACKEND_PARITY context_tokens=" << length
                      << " CPU_loss=" << expected->loss << " Vulkan_loss=" << actual->loss << '\n';
        }
        for (const char *name : {"lumen/time/block_norm", "lumen/dit/block1/time_gate",
                                 "lumen/dit/block1/scale_time"}) {
            require(gpu.forward.count(name) != 0,
                    std::string("forward silently fell back: ") + name);
            require(gpu.backward.count(name) != 0,
                    std::string("backward silently fell back: ") + name);
        }
        // The current portable Add forward deliberately falls back for a
        // broadcast channel vector. Its tensor result and all adjoints were
        // compared above; do not mislabel that route as a native GPU kernel.
        std::cout << "LUMEN_BROADCAST_ADD_ROUTE forward="
                  << (gpu.forward.count("lumen/dit/block1/add_time") ? "VULKAN" : "CPU fallback")
                  << " backward="
                  << (gpu.backward.count("lumen/dit/block1/add_time") ? "VULKAN" : "CPU fallback")
                  << '\n';
        require(unused_optimizer.step == 0, "parity test changed optimizer state");
        require(gpu.loss_calls > 0, "epsilon loss silently used CPU only");
        router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
        router.setActivators({}, {}, {}, {}, {});
        std::cout
            << "LUMEN_VULKAN_PARITY_OK native temporal normalization and gates; full epsilon loss, broadcast results and parameter gradients match CPU\n";
        return 0;
    } catch (const std::exception &failure) {
        std::cerr << "LUMEN_VULKAN_PARITY_FAILED: " << failure.what() << '\n';
        return 1;
    }
#endif
}
