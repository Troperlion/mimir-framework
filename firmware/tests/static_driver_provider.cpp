// A test provider only: intentionally runs host arithmetic to verify the ABI
// and router. It is never advertised as a GPU implementation or firmware SDK.
#include "runtimes/baremetal/StaticDrivers.hpp"
#include "Layers.hpp"
#include <cstdlib>

namespace {
class FixtureRuntime final : public AbstractRuntime {
    bool ready = false;

  public:
    unsigned initializations = 0, shutdowns = 0, calls = 0;
    const char *name() const override { return "STATIC_PROVIDER_FIXTURE"; }
    bool initialize(const RuntimeConfig &configuration) override {
        ++initializations;
        config_ = configuration;
        ready = !configuration.disabled && !std::getenv("MIMIR_STATIC_FIXTURE_FAIL");
        return ready;
    }
    void shutdown() override {
        ++shutdowns;
        ready = false;
    }
    bool isInitialized() const override { return ready; }
    bool linearForward(const float *, const float *, const float *, float *, int, int,
                       int) override {
        return false;
    }
    bool supportsForwardLayerType(LayerType type) const override {
        return type == LayerType::Identity;
    }
    bool supportsBackwardLayerType(LayerType type) const override {
        return type == LayerType::Identity;
    }
    RuntimeCapabilityLevel queryForwardCapability(LayerType type) const override {
        return supportsForwardLayerType(type) ? RuntimeCapabilityLevel::Native
                                              : RuntimeCapabilityLevel::Unsupported;
    }
    RuntimeCapabilityLevel queryBackwardCapability(LayerType type) const override {
        return queryForwardCapability(type);
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &inputs,
                      std::vector<std::vector<float>> &outputs, const Layer &, bool) override {
        if (!ready || inputs.size() != 1 || !inputs[0])
            return false;
        ++calls;
        outputs = {*inputs[0]};
        for (auto &value : outputs[0])
            value *= 3;
        return true;
    }
    bool backwardLayer(const std::vector<const std::vector<float> *> &,
                       const std::vector<const std::vector<float> *> &gradients,
                       std::vector<std::vector<float>> &outputs, Layer &, bool) override {
        if (!ready || gradients.size() != 1 || !gradients[0])
            return false;
        outputs = {*gradients[0]};
        for (auto &value : outputs[0])
            value *= 3;
        return true;
    }
};
FixtureRuntime vulkan, opencl, cuda, rocm;
}
extern "C" AbstractRuntime *mimir_baremetal_vulkan_runtime_v1() { return &vulkan; }
extern "C" AbstractRuntime *mimir_baremetal_opencl_runtime_v1() { return &opencl; }
extern "C" AbstractRuntime *mimir_baremetal_cuda_runtime_v1() { return &cuda; }
extern "C" AbstractRuntime *mimir_baremetal_rocm_runtime_v1() { return &rocm; }
extern "C" unsigned static_fixture_initializations() { return vulkan.initializations; }
extern "C" unsigned static_fixture_shutdowns() { return vulkan.shutdowns; }
