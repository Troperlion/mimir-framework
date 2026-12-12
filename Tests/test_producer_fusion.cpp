#include "test_utils.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include "runtimes/cuda/CudaRuntime.hpp"
#include "runtimes/rocm/RocmRuntime.hpp"
#include "runtimes/vulkan/VulkanRuntime.hpp"
#include "runtimes/opencl/OpenCLRuntime.hpp"
#include "runtimes/GpuPointwiseFusion.hpp"
#include "runtimes/tpu/TpuRuntime.hpp"
#include "Model.hpp"
#include "runtimes/cpu/ReusableScratch.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <limits>

// Host execution of the shared scalar kernels validates program packing and
// dependencies independently of shader compilation; GPU tests remain separate.
namespace ProducerKernelReference {
using std::isfinite;
struct Index {
    int x = 0;
};
inline Index blockIdx, threadIdx, blockDim;
#define __device__
#define __global__ [[maybe_unused]]
#include "runtimes/PointwiseFusionKernels.cuh"
#undef __device__
#undef __global__
static bool run(const std::vector<const Layer *> &chain,
                const std::vector<const std::vector<float> *> &inputs,
                std::vector<std::vector<float>> &output, bool retain, bool training) {
    Mimir::GpuFusion::Program p;
    if (!p.prepare(chain, *inputs[0], retain, nullptr, inputs.size() == 2 ? inputs[1] : nullptr,
                   training))
        return false;
    blockDim.x = 1;
    threadIdx.x = 0;
    auto *data = p.memory.data();
    for (size_t stage = 0; stage < p.preparations.size(); ++stage) {
        const int count = p.preparations[stage].first, work = p.preparations[stage].second;
        for (blockIdx.x = 0; blockIdx.x < count; ++blockIdx.x) {
            if (p.producer_kind == 22)
                fusion_norm_statistics(data + p.input, data + p.operations, p.stages, count, work);
            else if (stage == 0)
                fusion_attention_project(data + p.input, data + p.operations, p.stages, count,
                                         work);
            else if (stage == 1)
                fusion_attention_probabilities(data + p.input, data + p.operations, p.stages, count,
                                               work);
            else
                fusion_attention_context(data + p.input, data + p.operations, p.stages, count,
                                         work);
        }
    }
    for (blockIdx.x = 0; blockIdx.x < p.n; ++blockIdx.x)
        pointwise_fusion_forward(data + p.input, data + p.operations, data + p.output, p.n,
                                 p.stages, p.retain);
    p.forwardResult(output);
    return true;
}
}

static void check(bool valid, const std::string &message) {
    if (!valid)
        throw std::runtime_error(message);
}
static void compare(const std::vector<float> &a, const std::vector<float> &b, bool exact) {
    check(a.size() == b.size(), "shape mismatch");
    if (exact)
        check(a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)),
              "CPU bit parity");
    for (size_t i = 0; i < a.size(); ++i)
        check(std::isfinite(a[i]) && std::abs(a[i] - b[i]) <= 5e-5f * (1.f + std::abs(b[i])),
              "numeric mismatch at " + std::to_string(i) + " actual=" + std::to_string(a[i]) +
                  " expected=" + std::to_string(b[i]));
}
struct Fixture {
    std::vector<Layer> layers;
    std::vector<std::vector<float>> inputs;
};
static Fixture fixture(const std::string &type, bool affine, bool bias, bool causal) {
    Fixture f;
    f.layers.emplace_back("producer", type, 0);
    auto &l = f.layers[0];
    l.inputs = {"input"};
    l.output = "p";
    l.use_bias = bias;
    l.affine = affine;
    l.eps = 1e-5f;
    size_t input = 0, parameters = 0;
    if (type == "Conv2d" || type == "Conv1d" || type == "DepthwiseConv2d" ||
        type == "ConvTranspose2d") {
        l.in_channels = 2;
        l.out_channels = 3;
        l.input_height = 5;
        l.input_width = 7;
        l.kernel_size = 3;
        l.stride = 2;
        l.padding = 1;
        input = type == "Conv1d" ? 14 : 70;
        const int oc = type == "DepthwiseConv2d" ? 2 : 3;
        parameters =
            size_t(oc) * (type == "DepthwiseConv2d" ? 1 : 2) * 3 * (type == "Conv1d" ? 1 : 3) +
            (bias ? oc : 0);
    } else if (Mimir::FusionOperations::attention(l.type_enum)) {
        l.embed_dim = 6;
        l.num_heads = 2;
        l.seq_len = 5;
        l.causal = causal;
        l.in_features = type == "CrossAttention" ? 4 : 6;
        input = 30;
        l.inputs = type == "CrossAttention" ? std::vector<std::string>{"input", "kv"}
                                            : std::vector<std::string>{"input"};
        parameters = type == "CrossAttention" ? 2 * 6 * 6 + 2 * 4 * 6 + (bias ? 6 : 0)
                                              : 4 * 6 * 6 + (bias ? 4 * 6 : 0);
    } else {
        l.in_features = 7;
        l.in_channels = 4;
        l.input_height = 3;
        l.input_width = 5;
        l.num_groups = 2;
        const bool row = type == "LayerNorm" || type == "RMSNorm";
        input = row ? 35 : type == "InstanceNorm2d" ? 60 : 120;
        parameters = affine
                         ? (row ? 7 : 4) *
                               (type == "RMSNorm" ? 1 : (type == "InstanceNorm2d" || bias ? 2 : 1))
                         : 0;
        l.running_mean = {.1f, -.2f, .3f, -.4f};
        l.running_var = {.7f, .9f, 1.1f, 1.3f};
        l.track_running_stats = true;
    }
    l.weights.resize(parameters);
    for (size_t i = 0; i < parameters; ++i)
        l.weights[i] = float(int(i % 17) - 8) * .031f;
    f.inputs.emplace_back(input);
    for (size_t i = 0; i < input; ++i)
        f.inputs[0][i] = float(int(i % 29) - 14) * .047f;
    if (type == "CrossAttention") {
        f.inputs.emplace_back(12);
        for (size_t i = 0; i < 12; ++i)
            f.inputs[1][i] = float(int(i) - 6) * .071f;
    }
    for (const char *type : {"SiLU", "Tanh"}) {
        const auto name = f.layers.back().output;
        f.layers.emplace_back(type, type, 0);
        f.layers.back().inputs = {name};
        f.layers.back().output = std::string(type);
    }
    return f;
}
static std::vector<std::vector<float>> ordinary(CpuRuntime &cpu, Fixture &f, bool training,
                                                std::vector<float> *dx = nullptr,
                                                std::vector<float> *gw = nullptr) {
    std::vector<const std::vector<float> *> inputs;
    for (auto &input : f.inputs)
        inputs.push_back(&input);
    std::vector<std::vector<float>> output, temp;
    for (auto &layer : f.layers) {
        check(cpu.forwardLayer(inputs, temp, layer, training), "ordinary forward " + layer.type);
        output.push_back(std::move(temp[0]));
        inputs = {&output.back()};
    }
    if (dx) {
        auto gradient = std::vector<float>(output.back().size(), .13f);
        for (size_t i = f.layers.size(); i-- > 0;) {
            inputs.clear();
            if (i)
                inputs.push_back(&output[i - 1]);
            else
                for (auto &input : f.inputs)
                    inputs.push_back(&input);
            f.layers[i].grad_weights.clear();
            f.layers[i].grad_bias.clear();
            check(cpu.backwardLayer(inputs, {&gradient}, temp, f.layers[i], training),
                  "ordinary backward " + f.layers[i].type);
            gradient = std::move(temp[0]);
        }
        *dx = std::move(gradient);
        if (gw)
            *gw = f.layers[0].grad_weights;
    }
    return output;
}
static void poisonedAttentionScratch(CpuRuntime &cpu) {
    const bool previous = RuntimeLayerOps::hardwareAccelerationEnabled();
    for (bool accelerated : {false, true}) {
        RuntimeLayerOps::setHardwareAcceleration(accelerated);
        auto f = fixture("CrossAttention", true, true, true);
        auto &layer = f.layers[0];
        layer.in_features = 6;
        layer.weights.resize(150);
        for (size_t i = 0; i < layer.weights.size(); ++i)
            layer.weights[i] = float(int(i % 17) - 8) * .031f;
        f.inputs[1].resize(18, .17f);
        std::vector<float> gradient(30, .13f);
        std::vector<const std::vector<float> *> inputs{&f.inputs[0], &f.inputs[1]};
        std::vector<std::vector<float>> reference, actual;
        check(cpu.backwardLayer(inputs, {&gradient}, reference, layer, true),
              "attention reference backward");
        const auto weights = layer.grad_weights, bias = layer.grad_bias;
        layer.grad_weights.clear();
        layer.grad_bias.clear();
        RuntimeScratch::Pool::local().clear();
        {
            RuntimeScratch::FloatBuffer poison;
            poison.resizeUninitialized(65536);
            std::fill_n(poison.data(), poison.size(), std::numeric_limits<float>::quiet_NaN());
        }
        check(cpu.backwardLayer(inputs, {&gradient}, actual, layer, true),
              "attention read stale scratch values");
        check(actual.size() == reference.size(), "attention gradient count");
        for (size_t i = 0; i < actual.size(); ++i)
            compare(actual[i], reference[i], true);
        compare(layer.grad_weights, weights, true);
        compare(layer.grad_bias, bias, true);
    }
    RuntimeLayerOps::setHardwareAcceleration(previous);
    std::cout << "ATTENTION_SCRATCH_OVERWRITE_OK scalar/SIMD parameter/input gradients bit exact\n";
}
static void modelParity() {
    setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
    setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
    setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "1");
    for (const std::string type : {"Conv2d", "LayerNorm", "RMSNorm", "GroupNorm", "SelfAttention",
                                   "CrossAttention", "NestedCrossAttention"}) {
        const bool nested = type == "NestedCrossAttention";
        auto f = fixture(nested ? "CrossAttention" : type, true, true, true);
        if (nested) {
            f.layers[0].inputs[0] = "query";
            Layer prefix("query", "Identity", 0);
            prefix.inputs = {"input"};
            prefix.output = "query";
            f.layers.insert(f.layers.begin(), std::move(prefix));
        }
        const size_t producer = nested ? 1 : 0;
        if (f.inputs.size() == 2) {
            auto &layer = f.layers[producer];
            layer.in_features = layer.embed_dim;
            layer.weights.resize(4 * 6 * 6 + 6);
            for (size_t i = 0; i < layer.weights.size(); ++i)
                layer.weights[i] = float(int(i % 17) - 8) * .031f;
            f.inputs[1].resize(18);
            for (size_t i = 0; i < 18; ++i)
                f.inputs[1][i] = float(int(i) - 9) * .071f;
        }
        Model model;
        model.modelConfig = nlohmann::json::object();
        model.getMutableLayers() = f.layers;
        auto &layers = model.getMutableLayers();
        layers[0].inputs[0] = "__input__";
        layers.back().output = "x";
        for (auto &layer : layers)
            layer.params_count = layer.weights.size();
        model.allocateParams();
        model.runtimeConfiguration()->requestModelGraph(true);
        for (size_t i = 0; i < layers.size(); ++i)
            if (!f.layers[i].weights.empty())
                std::copy(f.layers[i].weights.begin(), f.layers[i].weights.end(),
                          layers[i].getWeights());
        std::vector<float> expected, input_gradient, weight_gradient;
        size_t kernels = 0;
        for (bool fused : {false, true}) {
            setTestEnvironment("MIMIR_PLANNER_FUSION", fused ? "1" : "0");
            model.zeroGradients();
            const auto output =
                f.inputs.size() == 2
                    ? model.forwardPassNamed({{"__input__", f.inputs[0]}, {"kv", f.inputs[1]}}, {},
                                             true)
                    : model.forwardPass(f.inputs[0], true);
            model.backwardPass(std::vector<float>(output.size(), .13f));
            if (!fused) {
                expected = output;
                input_gradient = model.getLastInputGradient();
                weight_gradient = layers[producer].grad_weights;
            } else {
                compare(output, expected, true);
                compare(model.getLastInputGradient(), input_gradient, true);
                compare(layers[producer].grad_weights, weight_gradient, true);
                const auto graph = model.runtimeConfiguration()->modelGraph();
                check(bool(graph), "model graph missing");
                kernels = graph->value("kernel_fusion_count", size_t(0));
                // Native availability does not force a slower kernel. Routing
                // and all gradients must be exact for either measured choice.
                if ((*graph)["nodes"][producer].value("kernel_fused", false))
                    check(kernels > 0, "missing actual native count");
            }
        }
        std::cout << "PRODUCER_MODEL_PARITY_OK " << type << " kernels=" << kernels
                  << " parameter/input gradients bit exact\n";
    }
}
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "CPU";
        RuntimeConfig config;
        config.linear_enabled = true;
        config.linear_min_ops = 0;
        CpuRuntime cpu;
        check(cpu.initialize(config), "CPU init");
        std::unique_ptr<AbstractRuntime> device;
#ifdef ENABLE_VULKAN
        if (backend == "VULKAN")
            device = std::make_unique<VulkanRuntime>();
#endif
#ifdef ENABLE_OPENCL
        if (backend == "OPENCL")
            device = std::make_unique<OpenCLRuntime>();
#endif
#ifdef ENABLE_CUDA
        if (backend == "CUDA")
            device = std::make_unique<CudaRuntime>();
#endif
#ifdef ENABLE_ROCM
        if (backend == "ROCM")
            device = std::make_unique<RocmRuntime>();
#endif
        const bool dump = backend == "--fixtures", reference = backend == "--reference-kernels";
        if (backend != "CPU" && !dump && !reference && (!device || !device->initialize(config)))
            return 77;
        AbstractRuntime &runtime = device ? *device : cpu;
        size_t cases = 0;
        nlohmann::json fixtures = nlohmann::json::array();
        for (const std::string type :
             {"Conv2d", "Conv1d", "DepthwiseConv2d", "ConvTranspose2d", "LayerNorm", "RMSNorm",
              "GroupNorm", "InstanceNorm2d", "BatchNorm1d", "BatchNorm2d", "SelfAttention",
              "MultiHeadAttention", "CrossAttention"})
            for (bool affine : {false, true})
                for (bool bias : {false, true})
                    for (bool training : {false, true}) {
                        auto f = fixture(type, affine, bias, affine);
                        auto expected = ordinary(cpu, f, training);
                        std::vector<const Layer *> chain;
                        for (auto &l : f.layers)
                            chain.push_back(&l);
                        std::vector<const std::vector<float> *> inputs;
                        for (auto &x : f.inputs)
                            inputs.push_back(&x);
                        check(runtimeCapabilityIsNative(
                                  runtime.queryPointwiseFusionCapability(chain, false, training)),
                              "producer capability " + type);
                        for (bool retain : {false, true}) {
                            std::vector<std::vector<float>> actual;
                            check(reference ? ProducerKernelReference::run(chain, inputs, actual,
                                                                           retain, training)
                                            : runtime.producerFusionForward(chain, inputs, actual,
                                                                            retain, training),
                                  "fused producer " + type);
                            check(actual.size() == (retain ? chain.size() : 1), "retention count");
                            for (size_t i = 0; i < actual.size(); ++i)
                                try {
                                    compare(actual[i], expected[retain ? i : expected.size() - 1],
                                            backend == "CPU");
                                } catch (const std::exception &e) {
                                    throw std::runtime_error(
                                        type + " affine=" + std::to_string(affine) +
                                        " bias=" + std::to_string(bias) +
                                        " training=" + std::to_string(training) +
                                        " retain=" + std::to_string(retain) +
                                        " stage=" + std::to_string(i) + ": " + e.what());
                                }
                        }
                        check(!runtimeCapabilityIsNative(
                                  runtime.queryPointwiseFusionCapability(chain, true, true)),
                              "producer parameter backward falsely fused");
                        if (dump && affine && bias) {
                            nlohmann::json layers = nlohmann::json::array(),
                                           weights = nlohmann::json::array();
                            for (const auto &l : f.layers) {
                                layers.push_back(Mimir::tpuLayerDescriptor(l));
                                weights.push_back(l.weights);
                            }
                            fixtures.push_back({{"layers", layers},
                                                {"weights", weights},
                                                {"inputs", f.inputs},
                                                {"outputs", expected},
                                                {"training", training}});
                        }
                        ++cases;
                    }
        if (backend == "CPU") {
            poisonedAttentionScratch(cpu);
            modelParity();
        }
        if (dump) {
            check(argc == 3, "fixture output path");
            std::ofstream(argv[2]) << fixtures.dump();
        }
        std::cout << "PRODUCER_FUSION_OK " << backend << " cases=" << cases
                  << " retained/final-only conv/norm/attention\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
