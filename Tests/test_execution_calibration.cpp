#include "test_utils.hpp"
#include "Layers.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "Planning/ExecutionCalibration.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include <thread>
#include <iostream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Mimir::Planning;
static void check(bool b, const char *why) {
    if (!b)
        throw std::runtime_error(why);
}
class Timed final : public AbstractRuntime {
  public:
    const char *label;
    int delay = 0, forward_calls = 0, backward_calls = 0;
    bool fail = false, bad = false, ready = true;
    float shift = 0;
    explicit Timed(const char *s) : label(s) {}
    const char *name() const override { return label; }
    bool initialize(const RuntimeConfig &c) override {
        config_ = c;
        return true;
    }
    void shutdown() override { ready = false; }
    bool isInitialized() const override { return ready; }
    bool linearForward(const float *, const float *, const float *, float *, int, int,
                       int) override {
        return false;
    }
    RuntimeCapabilityLevel queryForwardCapability(LayerType) const override {
        return RuntimeCapabilityLevel::Native;
    }
    RuntimeCapabilityLevel queryBackwardCapability(LayerType) const override {
        return RuntimeCapabilityLevel::Native;
    }
    RuntimeCapabilityLevel
    queryForwardOperationCapability(const Layer &, const std::vector<const std::vector<float> *> &,
                                    bool) const override {
        return RuntimeCapabilityLevel::Native;
    }
    RuntimeCapabilityLevel
    queryBackwardOperationCapability(const Layer &, const std::vector<const std::vector<float> *> &,
                                     const std::vector<const std::vector<float> *> &,
                                     bool) const override {
        return RuntimeCapabilityLevel::Native;
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &x,
                      std::vector<std::vector<float>> &y, const Layer &, bool) override {
        ++forward_calls;
        if (delay)
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
        if (fail)
            return false;
        y = {*x[0]};
        for (auto &v : y[0]) {
            v *= bad ? 3 : 2;
            v += shift;
        }
        return true;
    }
    bool backwardLayer(const std::vector<const std::vector<float> *> &inputs,
                       const std::vector<const std::vector<float> *> &g,
                       std::vector<std::vector<float>> &dx, Layer &l, bool) override {
        ++backward_calls;
        if (delay)
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
        if (l.type_enum == LayerType::NMS) {
            dx.clear();
            for (const auto *input : inputs)
                dx.emplace_back(input->size(), 0.f);
            return !fail;
        }
        if (fail) {
            l.grad_weights[0] = 900;
            return false;
        }
        dx = {*g[0]};
        for (auto &v : dx[0])
            v *= 2;
        l.grad_weights[0] += .5f;
        l.grad_bias[0] += .25f;
        return true;
    }
};
int main() {
    try {
        unsetTestEnvironment("MIMIR_RUNTIME_AUTOTUNE");
        setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
        setTestEnvironment("MIMIR_PLANNER_AUTOTUNE", "1");
        Timed gpu("VULKAN"), cpu("CPU");
        gpu.delay = 2000;
        auto &router = RuntimeRouter::instance();
        router.setActivators({}, {}, {}, {}, {});
        router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &cpu);
        Layer layer;
        layer.name = "dense";
        layer.type_enum = LayerType::Linear;
        layer.in_features = layer.out_features = 1;
        layer.weights = {2};
        layer.grad_weights = {.125f};
        layer.grad_bias = {.25f};
        std::vector<float> x{1, -2}, dy{.1f, -.2f};
        std::vector<std::vector<float>> out;
        AbstractRuntime *selected = nullptr;
        check(router.dispatchForwardLayerPlanned(&gpu, {&x}, out, layer, true, &selected) &&
                  selected == &cpu,
              "planner ignored measured CPU winner");
        check(out[0] == std::vector<float>({2, -4}) && layer.grad_weights[0] == .125f,
              "forward calibration mutated state");
        // Graph planner switches must not force slow host/device round trips.
        setTestEnvironment("MIMIR_ENABLE_PLANNER", "0");
        setTestEnvironment("MIMIR_PLANNER_COST_MODEL", "0");
        setTestEnvironment("MIMIR_PLANNER_MODE", "legacy");
        check(Calibration::enabled(), "graph planner disabled runtime calibration");
        check(router.dispatchForwardLayer({&x}, out, layer, true, &selected) && selected == &cpu,
              "planner-off forward ignored measured CPU winner");
        unsetTestEnvironment("MIMIR_ENABLE_PLANNER");
        unsetTestEnvironment("MIMIR_PLANNER_COST_MODEL");
        setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
        const int probes = gpu.forward_calls;
        check(router.dispatchForwardLayer({&x}, out, layer, true, &selected) && selected == &cpu &&
                  gpu.forward_calls == probes,
              "cached placement reprobed losing runtime");
        check(router.dispatchBackwardLayer({&x}, {&dy}, out, layer, true, &selected) &&
                  selected == &cpu,
              "backward cost selection failed");
        check(layer.grad_weights[0] == .625f && layer.grad_bias[0] == .5f,
              "backward calibration accumulated real gradients");
        check(router.dispatchBackwardLayer({&x}, {&dy}, out, layer, true, &selected) &&
                  layer.grad_weights[0] == 1.125f,
              "cached backward did not accumulate once");
        for (int i = 0; i < 1021; ++i)
            check(router.dispatchForwardLayer({&x}, out, layer, true, &selected) &&
                      selected == &cpu,
                  "cached forward failed");
        gpu.delay = 0;
        cpu.delay = 2000;
        check(router.dispatchForwardLayer({&x}, out, layer, true, &selected) && selected == &gpu,
              "periodic calibration never adapted to changed performance");
        RuntimeConfig config;
        config.device_index = 1;
        gpu.initialize(config);
        check(router.dispatchForwardLayerPlanned(&cpu, {&x}, out, layer, true, &selected) &&
                  selected == &gpu,
              "device/configuration change reused stale costs");
        check(router.dispatchBackwardLayer({&x}, {&dy}, out, layer, true, &selected) &&
                  selected == &gpu,
              "backward configuration not refreshed");
        gpu.fail = true;
        check(router.dispatchBackwardLayer({&x}, {&dy}, out, layer, true, &selected) &&
                  selected == &cpu,
              "failed measured runtime did not fall back");
        check(layer.grad_weights[0] == 2.125f, "failed runtime leaked gradient writes");
        gpu.fail = false;
        gpu.bad = true;
        router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &cpu);
        check(router.dispatchForwardLayer({&x}, out, layer, true, &selected) && selected == &cpu,
              "numerically invalid fastest candidate accepted");
        gpu.bad = false;
        cpu.delay = 0;
        setTestEnvironment("MIMIR_PLANNER_CALIBRATION_MAX_BYTES", "0");
        std::vector<float> larger(7, 1);
        const int before = gpu.forward_calls;
        check(router.dispatchForwardLayer({&larger}, out, layer, true, &selected) &&
                  selected == &cpu && gpu.forward_calls == before,
              "unmeasured execution did not retain the CPU reference");
        Layer single_vector = layer;
        single_vector.in_features = 7;
        single_vector.weights.resize(7, 2.f);
        single_vector.grad_weights.resize(7, 0.f);
        const int forward_before = gpu.forward_calls;
        check(router.dispatchForwardLayerPlanned(&gpu, {&larger}, out, single_vector, true,
                                                 &selected) &&
                  selected == &cpu && gpu.forward_calls == forward_before,
              "memory-limited vector placement chose an unmeasured GPU");
        const int backward_before = gpu.backward_calls;
        check(router.dispatchBackwardLayer({&larger}, {&dy}, out, single_vector, true, &selected) &&
                  selected == &cpu && gpu.backward_calls == backward_before,
              "memory-limited backward chose an unmeasured GPU");
        check(single_vector.grad_weights[0] == 2.625f && layer.grad_weights[0] == 2.125f,
              "memory-limited backward did not accumulate once in its own layer");
        setTestEnvironment("MIMIR_ENABLE_PLANNER", "0");
        setTestEnvironment("MIMIR_PLANNER_MODE", "static");
        check(router.dispatchBackwardLayer({&larger}, {&dy}, out, single_vector, true, &selected) &&
                  selected == &cpu,
              "planner-off large vector backward chose an unmeasured GPU");
        unsetTestEnvironment("MIMIR_ENABLE_PLANNER");
        setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
        unsetTestEnvironment("MIMIR_PLANNER_CALIBRATION_MAX_BYTES");
        // Newly parallel families must use measured host-to-host costs too.
        gpu.delay = 2000;
        for (auto type :
             {LayerType::ConvTranspose2d, LayerType::Embedding, LayerType::MaxPool2d,
              LayerType::GlobalAvgPool2d, LayerType::Permute, LayerType::UpsampleBilinear,
              LayerType::ZeroPad2d, LayerType::Constant, LayerType::NMS}) {
            layer.type_enum = type;
            check(
                router.dispatchForwardLayerPlanned(&gpu, {&larger}, out, layer, true, &selected) &&
                    selected == &cpu,
                "generalized operation ignored measured CPU winner");
        }
        gpu.delay = 0;
        cpu.delay = 2000;
        layer.nms_max_detections = 1;
        check(router.dispatchForwardLayer({&larger}, out, layer, true, &selected) &&
                  selected == &gpu,
              "NMS controls reused stale calibration");
        std::vector<float> high_indices(8, 10000.f);
        gpu.shift = 1.f;
        check(router.dispatchForwardLayer({&high_indices}, out, layer, true, &selected) &&
                  selected == &cpu,
              "NMS calibration accepted different detection indices");
        gpu.shift = 0.f;
        gpu.delay = 2000;
        cpu.delay = 0;
        layer.type_enum = LayerType::Dropout;
        const int stateful_before = gpu.forward_calls;
        check(router.dispatchForwardLayer({&larger}, out, layer, true, &selected) &&
                  gpu.forward_calls == stateful_before + 1,
              "stateful operation was replayed");
        setTestEnvironment("MIMIR_PLANNER_AUTOTUNE", "0");
        check(!Calibration::enabled(), "legacy explicit tuning switch ignored");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
        check(Calibration::enabled(), "runtime tuning override ignored");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
        check(!Calibration::enabled(), "runtime tuning disable ignored");
        // Reproduce CUDA native parity's NMS routing assertion without requiring a
        // GPU: the measured production winner and forced native validation differ.
        Timed cuda("CUDA"), nms_cpu("CPU");
        cuda.delay = 2000;
        router.setRuntimes(nullptr, &cuda, nullptr, nullptr, &nms_cpu);
        Layer nms("native_nms", "NMS", 0);
        std::vector<float> boxes{0, 0, 1, 1, 2, 2, 3, 3}, scores{.9f, .8f}, nms_grad{1, 1};
        setTestEnvironment("MIMIR_PLANNER_MODE", "static");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
        check(router.dispatchBackwardLayer({&boxes, &scores}, {&nms_grad}, out, nms, true,
                                           &selected) &&
                  selected == &nms_cpu,
              "NMS placement did not select the measured CPU winner");
        const auto expected = out;
        const int cpu_calls = nms_cpu.backward_calls, cuda_calls = cuda.backward_calls;
        configureNativeRuntimeTest();
        check(!Calibration::enabled(), "native test inherited runtime autotuning");
        check(router.dispatchBackwardLayer({&boxes, &scores}, {&nms_grad}, out, nms, true,
                                           &selected) &&
                  selected == &cuda,
              "native NMS validation did not select CUDA");
        check(out == expected &&
                  out == std::vector<std::vector<float>>(
                             {std::vector<float>(8, 0.f), std::vector<float>(2, 0.f)}),
              "native NMS validation changed the stop-gradient result");
        check(nms_cpu.backward_calls == cpu_calls && cuda.backward_calls == cuda_calls + 1,
              "native NMS validation replayed or executed the CPU path");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE_PER_PASS", "1");
        Timed budget_cpu("CPU"), budget_gpu("VULKAN");
        budget_gpu.delay = 2000;
        router.setRuntimes(nullptr, nullptr, &budget_gpu, nullptr, &budget_cpu);
        layer.type_enum = LayerType::Linear;
        std::vector<float> cold_a(13, 1.f), cold_b(17, 1.f);
        {
            Calibration::PassBudgetScope first(true);
            check(router.dispatchForwardLayer({&cold_a}, out, layer, true, &selected) &&
                      selected == &budget_gpu,
                  "deferred first pass lost configured GPU priority");
            check(budget_gpu.forward_calls == 1 && budget_cpu.forward_calls == 0,
                  "first training pass performed timing replays");
            check(!Calibration::forward_profiles.count(&layer),
                  "deferred route published measured profile");
        }
        {
            Calibration::PassBudgetScope warm(false);
            check(router.dispatchForwardLayer({&cold_a}, out, layer, true, &selected) &&
                      selected == &budget_cpu,
                  "warm pass failed to calibrate deferred shape");
            check(Calibration::forward_profiles.count(&layer),
                  "deferred shape was cached as permanently unmeasured");
            const int measured_calls = budget_gpu.forward_calls;
            check(measured_calls >= 6, "warm pass never measured device");
            {
                Calibration::PassBudgetScope nested(false);
                check(router.dispatchForwardLayer({&cold_b}, out, layer, true, &selected) &&
                          selected == &budget_gpu,
                      "nested deferred shape lost configured GPU priority");
                check(budget_gpu.forward_calls == measured_calls + 1,
                      "nested model reset parent calibration budget");
            }
            check(router.dispatchForwardLayer({&cold_a}, out, layer, true, &selected) &&
                      budget_gpu.forward_calls == measured_calls + 1 &&
                      Calibration::forward_profiles.count(&layer),
                  "exhausted pass failed to reuse measured route");
        }
        {
            Calibration::PassBudgetScope deferred(true);
            check(router.dispatchBackwardLayer({&cold_b}, {&cold_b}, out, layer, true, &selected) &&
                      selected == &budget_gpu,
                  "deferred backward lost configured GPU priority");
            check(budget_gpu.backward_calls == 1 && budget_cpu.backward_calls == 0,
                  "deferred backward performed timing replays");
            budget_gpu.fail = true;
            check(router.dispatchForwardLayer({&cold_b}, out, layer, true, &selected) &&
                      selected == &budget_cpu,
                  "failed deferred GPU did not fall back to CPU");
            budget_gpu.fail = false;
        }
        // The failed execution evicted the GPU from the layer route. Restore it
        // before independently checking unrestricted direct-call calibration.
        router.setRuntimes(nullptr, nullptr, &budget_gpu, nullptr, &budget_cpu);
        const int before_direct = budget_gpu.forward_calls;
        check(router.dispatchForwardLayer({&cold_b}, out, layer, true, &selected) &&
                  budget_gpu.forward_calls >= before_direct + 6,
              "direct runtime benchmark inherited exhausted model budget");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE_PER_PASS", "0");
        {
            Calibration::PassBudgetScope zero(false);
            check(!Calibration::consumeMeasurement(), "zero budget allowed measurement");
        }
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE_PER_PASS", "full");
        {
            Calibration::PassBudgetScope full(true);
            for (int i = 0; i < 3; ++i)
                check(Calibration::consumeMeasurement(), "explicit full calibration was throttled");
        }
        unsetTestEnvironment("MIMIR_RUNTIME_AUTOTUNE_PER_PASS");
#ifdef _OPENMP
        omp_set_num_threads(2);
        // Exercise scope installation on the actual Model forward/backward paths.
        for (const char *runtime : {"MIMIR_DISABLE_CUDA", "MIMIR_DISABLE_ROCM",
                                    "MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_OPENCL"})
            setTestEnvironment(runtime, "1");
        auto model = ModelArchitectures::create(
            "basic_mlp",
            {{"input_dim", 16}, {"hidden_dim", 32}, {"output_dim", 8}, {"hidden_layers", 2}});
        model->allocateParams();
        model->initializeWeights("xavier", 42);
        CpuRuntime real_cpu;
        check(real_cpu.initialize(RuntimeConfig{}), "CPU initialization failed");
        router.setActivators({}, {}, {}, {}, {});
        router.setRuntimes(nullptr, nullptr, nullptr, nullptr, &real_cpu);
        const std::vector<float> model_input(16, .25f), model_gradient(8, .1f);
        (void)model->forwardPass(model_input, true);
        check(Calibration::forward_profiles.empty(), "Model first forward replayed calibration");
        model->backwardPass(model_gradient);
        check(Calibration::backward_profiles.empty(), "Model first backward replayed calibration");
        Optimizer optimizer;
        model->optimizerStep(optimizer, .001f);
        model->zeroGradients();
        (void)model->forwardPass(model_input, true);
        check(Calibration::forward_profiles.size() == 1,
              "Model warm forward did not bound cold signatures");
        model->backwardPass(model_gradient);
        check(Calibration::backward_profiles.size() == 1,
              "Model warm backward did not bound cold signatures");
        model->allocateParams();
        router.setRuntimes(nullptr, nullptr, nullptr, nullptr, &real_cpu);
        (void)model->forwardPass(model_input, true);
        check(Calibration::forward_profiles.empty(),
              "allocation did not reset Model cold-start budget");
#endif
        unsetTestEnvironment("MIMIR_RUNTIME_AUTOTUNE");
        unsetTestEnvironment("MIMIR_PLANNER_AUTOTUNE");
        router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
        std::cout
            << "EXECUTION_CALIBRATION_OK measured routes, gradient isolation, invalidation, parity, memory, stateful exclusion\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
