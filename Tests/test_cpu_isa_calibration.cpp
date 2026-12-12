#include "Planning/ExecutionCalibration.hpp"
#include "Layers.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace C = Mimir::Planning::Calibration;
using RuntimeSimd::Isa;
static void check(bool b, const char *message) {
    if (!b)
        throw std::runtime_error(message);
}
struct CpuProbe : AbstractRuntime {
    const char *name() const override { return "CPU"; }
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
    bool forwardLayer(const std::vector<const std::vector<float> *> &,
                      std::vector<std::vector<float>> &, const Layer &, bool) override {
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
};
int main() {
    try {
#ifdef _WIN32
        _putenv_s("MIMIR_RUNTIME_AUTOTUNE", "1");
        _putenv_s("MIMIR_PLANNER_CALIBRATION_MAX_BYTES", "67108864");
#else
        setenv("MIMIR_RUNTIME_AUTOTUNE", "1", 1);
        setenv("MIMIR_PLANNER_CALIBRATION_MAX_BYTES", "67108864", 1);
#endif
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        RuntimeSimd::clearIsaRequest();
        auto choices = RuntimeSimd::calibrationCandidates();
        if (choices.size() < 2) {
            std::cout << "CPU_ISA_CALIBRATION_OK singleton ISA\n";
            return 0;
        }
        const auto native = RuntimeSimd::selectedIsa(), fast = choices.back();
        check(fast != native, "candidate ordering");
        CpuProbe runtime;
        RuntimeConfig config;
        runtime.initialize(config);
        Layer layer("isa-policy", "Identity", 0);
        std::vector<float> input{1, 2, 3};
        std::set<Isa> seen;
        int calls = 0;
        bool wrong = false;
        auto execute = [&](AbstractRuntime &, Layer &, std::vector<std::vector<float>> &result) {
            ++calls;
            const auto isa = RuntimeSimd::selectedIsa();
            seen.insert(isa);
            std::this_thread::sleep_for(std::chrono::microseconds(isa == fast ? 30 : 700));
            result = {input};
            if (wrong && isa == fast)
                result[0][0] = std::nextafter(input[0], 2.f);
            return true;
        };
        auto chosen = C::rank(std::vector<AbstractRuntime *>{&runtime}, layer, {&input}, {}, false,
                              true, 71001, execute);
        check(chosen.calibrated && chosen.cpu_isa == fast,
              "ISA with lowest measured exact latency was not selected");
        check(seen.size() == choices.size(), "not all supported ISA candidates were sampled");
        check(RuntimeSimd::selectedIsa() == native, "calibration changed calling thread ISA");
        const auto key = chosen.key;
        const int previous_calls = calls;
        auto cached = C::rank(std::vector<AbstractRuntime *>{&runtime}, layer, {&input}, {}, false,
                              true, 71001, execute);
        check(cached.calibrated && cached.cpu_isa == fast && calls == previous_calls,
              "chosen ISA was not restored from cache");
        check(C::forward_profiles.at(&layer).at(0).cpu_isa == fast,
              "measured profile lost selected ISA");
        check(RuntimeSimd::requestIsa(native), "lock native ISA");
        seen.clear();
        auto fixed = C::rank(std::vector<AbstractRuntime *>{&runtime}, layer, {&input}, {}, false,
                             true, 71001, execute);
        check(fixed.key != key || !fixed.calibrated, "explicit ISA request reused auto-choice key");
        check(RuntimeSimd::selectedIsa() == native &&
                  RuntimeSimd::calibrationCandidates() == std::vector<Isa>{native},
              "explicit request was retuned");
        RuntimeSimd::clearIsaRequest();
        wrong = true;
        seen.clear();
        auto exact = C::rank(std::vector<AbstractRuntime *>{&runtime}, layer, {&input}, {}, false,
                             true, 71002, execute);
        check(exact.calibrated && exact.cpu_isa != fast, "fast but inexact ISA candidate accepted");
        Layer attention("signature", "GatedQueryAttention", 0);
        attention.num_heads = 2;
        attention.num_kv_heads = 1;
        attention.head_dim = 4;
        const auto one = C::signature(attention, false, true, 0, {&input}, {});
        attention.partial_rotary_factor = .5f;
        check(one != C::signature(attention, false, true, 0, {&input}, {}),
              "hybrid RoPE geometry missing from cache key");
        std::cout << "CPU_ISA_CALIBRATION_OK winner=" << RuntimeSimd::isaName(chosen.cpu_isa)
                  << " samples=" << previous_calls << " exact_rejection/cache/explicit_lock\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
