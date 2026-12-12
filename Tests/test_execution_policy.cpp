#include "Planning/ExecutionPolicy.hpp"
#include "Model.hpp"
#include "Planning/ExecutionCalibration.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "runtimes/cpu/Parallel.hpp"
#include "viz/ModelGraph.hpp"
#include <thread>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <set>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace Policy = Mimir::Planning::ExecutionPolicy;
namespace Calibration = Mimir::Planning::Calibration;
static void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
static void env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
struct ProbeCpu : AbstractRuntime {
    std::set<int> measured;
    int last_workers = 0;
    const char *name() const override { return "CPU"; }
    bool initialize(const RuntimeConfig &) override { return true; }
    void shutdown() override {}
    bool isInitialized() const override { return true; }
    bool linearForward(const float *, const float *, const float *, float *, int, int,
                       int) override {
        return false;
    }
    bool supportsForwardLayerType(LayerType) const override { return true; }
    bool supportsBackwardLayerType(LayerType) const override { return true; }
    RuntimeCapabilityLevel queryForwardCapability(LayerType) const override {
        return RuntimeCapabilityLevel::Native;
    }
    RuntimeCapabilityLevel queryBackwardCapability(LayerType) const override {
        return RuntimeCapabilityLevel::Native;
    }
    bool evaluate(const std::vector<float> &x, std::vector<std::vector<float>> &result) {
        last_workers = Policy::cpuChoice().workers;
        measured.insert(last_workers);
        if (last_workers == 1)
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        result = {x};
        // A faster but numerically wrong worker configuration must be refused.
        if (last_workers > 2 && !x.empty())
            result[0][0] = std::nextafter(x[0], 100.f);
        return true;
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &input,
                      std::vector<std::vector<float>> &output, const Layer &, bool) override {
        return evaluate(*input[0], output);
    }
    bool backwardLayer(const std::vector<const std::vector<float> *> &,
                       const std::vector<const std::vector<float> *> &grad,
                       std::vector<std::vector<float>> &output, Layer &, bool) override {
        return evaluate(*grad[0], output);
    }
};
int main() {
    try {
        env("MIMIR_RUNTIME_AUTOTUNE", "1");
        env("MIMIR_PLANNER_CALIBRATION_MAX_BYTES", "67108864");
        // This exercises the synthetic CPU policy only, including when invoked
        // from a GPU-enabled build or the Colab reference preflight.
        for (const char *backend : {"MIMIR_DISABLE_CUDA", "MIMIR_DISABLE_ROCM",
                                    "MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_OPENCL"})
            env(backend, "1");
        for (size_t work : {size_t(1), size_t(63), size_t(131073), size_t(1000000000)})
            check(RuntimeParallel::workers(work) == 1, "unmeasured work guessed a CPU threshold");
        check(RuntimeConfig{}.linear_min_ops == 0 && RuntimeConfig{}.conv_min_ops == 0 &&
                  RuntimeConfig{}.norm_min_elements == 0 && RuntimeConfig{}.attention_min_ops == 0,
              "hidden default runtime threshold");
        env("MIMIR_CUDA_LINEAR_MIN_OPS", "37");
        const auto configured = RuntimeConfig::fromEnv("CUDA");
        check(configured.linear_min_ops == 37 &&
                  !Policy::runtimeWorkAllowed(36, configured.linear_min_ops) &&
                  Policy::runtimeWorkAllowed(37, configured.linear_min_ops),
              "explicit minimum is not centralized");
        env("MIMIR_CUDA_LINEAR_MIN_OPS", "0");
        ProbeCpu cpu;
        auto &router = RuntimeRouter::instance();
        router.setActivators({}, {}, {}, {}, {});
        router.setRuntimes(nullptr, nullptr, nullptr, nullptr, &cpu);
        std::vector<Layer> layers;
        layers.emplace_back("policy", "Identity", 0);
        auto &layer = layers[0];
        layer.inputs = {"x"};
        layer.output = "x";
        std::vector<float> input{1, 2, 3};
        std::vector<std::vector<float>> output;
        int worker_budget = 1, exact_workers = 1;
        std::vector<int> candidates{1};
#ifdef _OPENMP
        // Keep every assertion inside the process/Colab thread and affinity
        // budget. A one-CPU job cannot exercise a two- or four-worker choice.
        const int full_budget =
            std::max(1, std::min({12, omp_get_max_threads(), omp_get_thread_limit()}));
        omp_set_num_threads(std::min(4, full_budget));
        candidates = Policy::cpuCandidates();
        worker_budget = candidates.back();
        omp_set_num_threads(worker_budget);
        exact_workers =
            std::find(candidates.begin(), candidates.end(), 2) != candidates.end() ? 2 : 1;
        const bool has_choices =
            candidates.size() > 1 || RuntimeSimd::calibrationCandidates().size() > 1;
#endif
        check(router.dispatchForwardLayer({&input}, output, layer, true),
              "CPU policy forward failed");
        check(output == std::vector<std::vector<float>>{input}, "worker probes changed output");
#ifdef _OPENMP
        check(cpu.measured == std::set<int>(candidates.begin(), candidates.end()) &&
                  cpu.last_workers == exact_workers,
              "planner did not choose exact fastest worker count");
        if (has_choices)
            check(Calibration::forward_profiles.at(&layer)[0].cpu_workers == exact_workers,
                  "forward worker decision missing");
        else
            check(Calibration::forward_profiles.count(&layer) == 0,
                  "singleton CPU route was unnecessarily calibrated");
#endif
        check(RuntimeParallel::workers(1000000000) == 1, "CPU scope leaked after dispatch");
        check(router.dispatchBackwardLayer({&input}, {&input}, output, layer, true),
              "CPU policy backward failed");
#ifdef _OPENMP
        check(cpu.last_workers == exact_workers, "backward did not use planner worker decision");
        if (has_choices)
            check(Calibration::backward_profiles.at(&layer)[0].cpu_workers == exact_workers,
                  "backward worker decision missing");
        else
            check(Calibration::backward_profiles.count(&layer) == 0,
                  "singleton backward route was unnecessarily calibrated");
        {
            Policy::CpuScope outer(worker_budget);
            check(RuntimeParallel::workers(1) == 1 &&
                      RuntimeParallel::workers(1000000) == worker_budget,
                  "graph geometry cap failed");
            std::vector<int> nested(16);
            RuntimeParallel::forEach(
                nested.size(), RuntimeParallel::workers(nested.size()),
                [&](size_t i) { nested[i] = RuntimeParallel::workers(1000000); });
            for (int value : nested)
                check(value == 1, "nested OpenMP team was permitted");
        }
#endif
        const auto plan = Mimir::Planning::build_execution_plan_global(layers, true);
        const auto graph = Mimir::Viz::modelGraphSnapshot(layers, &plan, "cost", true, true, true);
        check(graph["execution_policy"]["selection"] == "measured_latency",
              "GraphSet lacks central execution policy");
#ifdef _OPENMP
        if (has_choices)
            check(graph["nodes"][0]["forward_execution_choices"][0]["cpu_workers"] == exact_workers,
                  "GraphSet shows a different worker policy");
        else
            check(!graph["nodes"][0].contains("forward_execution_choices"),
                  "GraphSet invented a singleton measurement");
#endif
#ifdef _OPENMP
        // A cached hot team can win an isolated microbenchmark while repeatedly
        // resizing it between layers loses to serial execution. Model that pool
        // explicitly: serial calls leave its persistent team untouched.
        {
            Layer transition("transition-cost", "Identity", 0);
            int persistent_team = 0, cold_two = 0, hot_two = 0, other_teams = 0;
            const bool can_resize = std::any_of(candidates.begin(), candidates.end(),
                                                [](int workers) { return workers > 2; });
            const auto measured = Calibration::rank(
                std::vector<AbstractRuntime *>{&cpu}, transition, {&input}, {&input}, true, true,
                987654322,
                [&](AbstractRuntime &, Layer &, std::vector<std::vector<float>> &values) {
                    const int workers = Policy::cpuChoice().workers;
                    int microseconds = 100;
                    if (workers > 1) {
                        microseconds = workers == 2 ? (persistent_team == 2 ? 10 : 700) : 1000;
                        if (workers == 2) {
                            if (persistent_team == 2)
                                ++hot_two;
                            else
                                ++cold_two;
                        } else
                            ++other_teams;
                        persistent_team = workers;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
                    values = {input};
                    return true;
                });
            // With only {1,2}, serial calls preserve the same hot team: there is
            // no recurring transition to penalize, so the exact two-worker path
            // should win. Keep the original serial-wins regression whenever a
            // competing parallel team exists (including the four-worker case).
            const int transition_workers = can_resize ? 1 : exact_workers;
            check(measured.ordered && measured.calibrated == has_choices &&
                      measured.cpu_workers == transition_workers,
                  "worker calibration ignored recurring OpenMP team transitions");
            if (can_resize)
                check(other_teams > 0 && cold_two >= 5,
                      "transition fixture did not exercise recurring team resizing");
            else if (exact_workers == 2)
                check(hot_two >= 5 && other_teams == 0,
                      "hot-team fixture unexpectedly resized a team");
        }
#endif
        env("MIMIR_RUNTIME_AUTOTUNE", "0");
        check(router.dispatchForwardLayer({&input}, output, layer, true) && cpu.last_workers == 1,
              "unmeasured fallback is not serial reference");
        check(Calibration::forward_profiles.count(&layer) == 0,
              "GraphSet retained a stale measured worker decision");
        check(Policy::cpuCandidates(true) == std::vector<int>{1},
              "ordered reduction can change arithmetic order");
        // The VAE fallback is scoped and cannot change ordinary/causal dispatch.
        check(Policy::vaeMatmulWorkers(1024, 1024, 1024) == 1,
              "VAE fallback leaked into ordinary matmul");
        {
            Policy::VaeCpuMatmulScope vae(true);
            check(Policy::vaeMatmulWorkers(1, 1, 1) == 1, "small VAE matmul created a team");
            check(Policy::vaeConvolutionWorkers(1, 1) == 1, "small VAE convolution created a team");
#ifdef _OPENMP
            check(Policy::vaeMatmulWorkers(1024, 1024, 1024) == worker_budget,
                  "large VAE matmul ignored worker budget");
            check(Policy::vaeConvolutionWorkers(128, 64 * 1024 * 1024) == worker_budget,
                  "large VAE ND convolution ignored worker budget");
            check(Policy::vaeConvolutionWorkers(2, 64 * 1024 * 1024) == std::min(2, worker_budget),
                  "ND convolution exceeded independent tasks");
            check(Policy::vaeMatmulWorkers(2, 4096, 4096) == std::min(2, worker_budget),
                  "VAE worker count exceeded independent rows");
            // Exercise budgets above four: the old fallback silently capped these.
            omp_set_num_threads(full_budget);
            check(Policy::vaeMatmulWorkers(4096, 4096, 4096) == full_budget,
                  "VAE matmul capped below available threads");
            check(Policy::vaeConvolutionWorkers(4096, size_t(4096) * 1024 * 1024) == full_budget,
                  "VAE convolution capped below available threads");
            omp_set_num_threads(worker_budget);
            std::vector<int> nested(4);
            RuntimeParallel::forEach(4, worker_budget, [&](size_t i) {
                nested[i] = Policy::vaeMatmulWorkers(1024, 1024, 1024);
            });
            for (int value : nested)
                check(value == 1, "VAE fallback created nested teams");
#endif
            {
                Policy::VaeCpuMatmulScope disabled(false);
                check(Policy::vaeMatmulWorkers(1024, 1024, 1024) == 1,
                      "disabled VAE fallback remained active");
            }
        }
        check(Policy::vaeMatmulWorkers(1024, 1024, 1024) == 1, "VAE scope changed the next model");
        // Large seeded initialization must not pick another RNG stream at a size cutoff.
        Model initialized;
        initialized.push("seeded", "Linear", 256 * 257);
        auto &seeded = initialized.getMutableLayers()[0];
        seeded.in_features = 256;
        seeded.out_features = 257;
        seeded.use_bias = false;
        initialized.allocateParams();
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        initialized.initializeWeights("xavier", 123);
        const std::vector<float> first(seeded.getWeights(), seeded.getWeights() + 256 * 257);
#ifdef _OPENMP
        omp_set_num_threads(worker_budget);
#endif
        initialized.initializeWeights("xavier", 123);
        check(std::equal(first.begin(), first.end(), seeded.getWeights()),
              "initialization RNG depends on worker count");
        std::cout << "EXECUTION_POLICY_OK: worker_budget=" << worker_budget
                  << " exact_workers=" << exact_workers << " candidates=";
        for (int workers : candidates)
            std::cout << workers << ',';
        std::cout << " one policy, measured CPU threads, exact parity, geometry and GraphSet\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
