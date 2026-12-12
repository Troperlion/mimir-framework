#include "runtimes/cpu/HybridAttentionKernels.hpp"
#include "runtimes/HybridAttentionGpu.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include "runtimes/cuda/CudaRuntime.hpp"
#include "runtimes/rocm/RocmRuntime.hpp"
#include "runtimes/opencl/OpenCLRuntime.hpp"
#include "runtimes/vulkan/VulkanRuntime.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include <iostream>
#include <memory>
#include <random>
using Vec = std::vector<float>;
static void check(bool b, const std::string &message) {
    if (!b)
        throw std::runtime_error(message);
}
static double worst = 0.;
static void compare(const Vec &a, const Vec &b, const std::string &label, float tolerance = 8e-5f) {
    check(a.size() == b.size(), label + " shape");
    for (size_t i = 0; i < a.size(); ++i) {
        double error = std::abs(double(a[i]) - b[i]);
        worst = std::max(worst, error);
        check(std::isfinite(a[i]) && error < tolerance * (1. + std::abs(b[i])),
              label + " mismatch at " + std::to_string(i) + " gpu=" + std::to_string(a[i]) +
                  " cpu=" + std::to_string(b[i]));
    }
}
static void parity(AbstractRuntime &gpu, LayerType type, int steps, int model, int heads, int kv,
                   int kd, int vd, int kernel) {
    Layer l("hybrid", LayerRegistry::type_to_string(type), 0);
    l.embed_dim = model;
    l.num_heads = heads;
    l.num_kv_heads = kv;
    l.head_dim = kd;
    l.out_features = vd;
    l.kernel_size = kernel;
    l.seq_len = steps;
    l.causal = true;
    l.use_bias = false;
    l.eps = 1e-5f;
    l.rope_theta = 10000.f;
    l.partial_rotary_factor = .5f;
    auto g = RuntimeHybridAttention::geometry(l);
    std::mt19937 rng(111 + steps);
    std::uniform_real_distribution<float> value(-.2f, .2f);
    l.weights.resize(g.parameters);
    for (auto &w : l.weights)
        w = value(rng);
    const int norms = type == LayerType::GatedDeltaNet ? vd : 2 * kd;
    for (int i = 0; i < norms; ++i)
        l.weights[g.norm + i] = .8f + .03f * i;
    Vec x(size_t(steps) * model), dy(x.size());
    for (auto &v : x)
        v = value(rng);
    for (auto &v : dy)
        v = value(rng);
    Vec y, dx, dw;
    CpuHybridAttention::run(l, x, &dy, y, &dx, &dw);
    check(runtimeCapabilityIsNative(gpu.queryForwardOperationCapability(l, {&x}, true)),
          "forward capability");
    check(runtimeCapabilityIsNative(gpu.queryBackwardOperationCapability(l, {&x}, {&dy}, true)),
          "backward capability");
    auto &router = RuntimeRouter::instance();
    const std::string backend = gpu.name();
    // No CPU runtime registered: a successful dispatch is necessarily this device.
    router.setRuntimes(backend == "ROCM" ? &gpu : nullptr, backend == "CUDA" ? &gpu : nullptr,
                       backend == "VULKAN" ? &gpu : nullptr, backend == "OPENCL" ? &gpu : nullptr,
                       nullptr);
    std::vector<Vec> output, grads;
    AbstractRuntime *selected = nullptr;
    check(router.dispatchForwardLayer({&x}, output, l, true, &selected) && selected == &gpu,
          "GPU routed forward");
    compare(output.at(0), y, "forward");
    check(router.dispatchBackwardLayer({&x}, {&dy}, grads, l, true, &selected) && selected == &gpu,
          "GPU routed backward");
    compare(grads.at(0), dx, "dX");
    compare(l.grad_weights, dw, "dW");
    check(gpu.backwardLayer({&x}, {&dy}, grads, l, true), "accumulated backward");
    Vec twice = dw;
    for (auto &v : twice)
        v *= 2.f;
    compare(l.grad_weights, twice, "accumulation");
    if (steps > 1) {
        Vec changed = x;
        for (size_t i = model; i < x.size(); ++i)
            changed[i] += 1.f;
        check(gpu.forwardLayer({&changed}, output, l, false), "causal forward");
        compare(Vec(output[0].begin(), output[0].begin() + model),
                Vec(y.begin(), y.begin() + model), "causal prefix");
    }
    if (model == 8) {
        // Independent finite differences, spanning projections, convolution, gates,
        // recurrence rates, normalizers and output packing.
        std::vector<size_t> sample = {g.qkv, g.z, g.beta, g.alpha, g.norm, g.out, g.parameters - 1};
        if (type == LayerType::GatedDeltaNet) {
            sample.push_back(g.conv);
            sample.push_back(g.decay);
            sample.push_back(g.dt);
        }
        auto loss = [&]() {
            check(gpu.forwardLayer({&x}, output, l, false), "finite difference forward");
            double sum = 0.;
            for (size_t i = 0; i < x.size(); ++i)
                sum += double(output[0][i]) * dy[i];
            return sum;
        };
        for (size_t i : sample) {
            float old = l.weights[i], eps = .001f;
            l.weights[i] = old + eps;
            double plus = loss();
            l.weights[i] = old - eps;
            double minus = loss();
            l.weights[i] = old;
            check(std::abs((plus - minus) / (2 * eps) - dw[i]) < .002 * (1. + std::abs(dw[i])),
                  "finite difference dW");
        }
    }
    auto saved = l.grad_weights;
    Vec invalid = x;
    invalid[0] = std::numeric_limits<float>::quiet_NaN();
    output = {{19}};
    grads = {{23}};
    check(!gpu.forwardLayer({&invalid}, output, l, true) && output == std::vector<Vec>{{19}},
          "failed forward replaced output");
    check(!gpu.backwardLayer({&invalid}, {&dy}, grads, l, true) &&
              grads == std::vector<Vec>{{23}} && l.grad_weights == saved,
          "failed backward changed gradients");
    Layer bad = l;
    bad.seq_len = steps + 1;
    check(!runtimeCapabilityIsNative(gpu.queryForwardOperationCapability(bad, {&x}, true)),
          "bad sequence accepted");
    Vec empty;
    check(!runtimeCapabilityIsNative(gpu.queryBackwardOperationCapability(l, {&x}, {&empty}, true)),
          "bad gradient accepted");
    Vec badgrad = dy;
    badgrad[0] = std::numeric_limits<float>::infinity();
    grads = {{23}};
    check(!gpu.backwardLayer({&x}, {&badgrad}, grads, l, true) && grads == std::vector<Vec>{{23}} &&
              l.grad_weights == saved,
          "nonfinite upstream changed gradients");
    Layer huge = l;
    huge.seq_len = 8192;
    Vec large(size_t(huge.seq_len) * model);
    if (type == LayerType::GatedQueryAttention)
        check(!runtimeCapabilityIsNative(gpu.queryForwardOperationCapability(huge, {&large}, true)),
              "oversized probability arena accepted");
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    std::cout << gpu.name() << ' ' << l.type << " steps=" << steps << " model=" << model
              << " heads=" << heads << '/' << kv << " OK\n";
}
int main(int argc, char **argv) {
    try {
        std::string backend = argc > 1 ? argv[1] : "VULKAN";
        std::unique_ptr<AbstractRuntime> gpu;
#ifdef ENABLE_VULKAN
        if (backend == "VULKAN")
            gpu = std::make_unique<VulkanRuntime>();
#endif
#ifdef ENABLE_OPENCL
        if (backend == "OPENCL")
            gpu = std::make_unique<OpenCLRuntime>();
#endif
#ifdef ENABLE_CUDA
        if (backend == "CUDA")
            gpu = std::make_unique<CudaRuntime>();
#endif
#ifdef ENABLE_ROCM
        if (backend == "ROCM")
            gpu = std::make_unique<RocmRuntime>();
#endif
        if (!gpu) {
            std::cout << "SKIP " << backend << " not compiled\n";
            return 77;
        }
        RuntimeConfig cfg;
        cfg.attention_enabled = true;
        cfg.attention_min_ops = 0;
        cfg.linear_enabled = true;
        cfg.linear_min_ops = 0;
        if (!gpu->initialize(cfg)) {
            std::cout << "SKIP " << backend << " unavailable\n";
            return 77;
        }
        Mimir::Planning::ExecutionPolicy::CpuScope serial(1);
        for (auto type : {LayerType::GatedDeltaNet, LayerType::GatedQueryAttention}) {
            parity(*gpu, type, 1, 4, 1, 1, 4, 3, 4);
            parity(*gpu, type, 5, 8, 4, 2, 4, 3, 3);
            parity(*gpu, type, 3, 7, 4, 1, 4, 5,
                   4); // Non-square projections, unequal K/V dimensions.
            parity(*gpu, type, 256, 256, 8, 2, 32, 32, 4);
        }
        // Regression for lazy OpenCL compilation of the legacy serial entry.
        if (backend == "OPENCL") {
            Layer nms("legacy_serial", "NMS", 0);
            nms.nms_iou_threshold = .3f;
            nms.nms_score_threshold = 0.f;
            nms.nms_class_agnostic = true;
            Vec boxes = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3}, scores = {.9f, .8f, .7f};
            std::vector<Vec> selected;
            check(gpu->forwardLayer({&boxes, &scores}, selected, nms, false),
                  "legacy serial NMS entry");
            compare(selected.at(0), Vec{0, 2}, "legacy serial NMS result");
        }
        std::cout
            << "HYBRID_GPU_OK backend=" << backend
            << " forward/backward, finite differences, causality, accumulation, atomic failure; max_error="
            << worst << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
