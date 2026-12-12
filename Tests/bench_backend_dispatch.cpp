#include "Model.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include "runtimes/opencl/OpenCLRuntime.hpp"
#include "runtimes/vulkan/VulkanRuntime.hpp"
#include "runtimes/cuda/CudaRuntime.hpp"
#include "runtimes/rocm/RocmRuntime.hpp"
#include "runtimes/tpu/TpuRuntime.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <algorithm>

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "CPU";
        std::unique_ptr<AbstractRuntime> runtime;
        if (backend == "CPU")
            runtime = std::make_unique<CpuRuntime>();
        else if (backend == "OPENCL")
            runtime = std::make_unique<OpenCLRuntime>();
        else if (backend == "VULKAN")
            runtime = std::make_unique<VulkanRuntime>();
        else if (backend == "CUDA") {
#ifdef ENABLE_CUDA
            runtime = std::make_unique<CudaRuntime>();
#else
            std::cerr << "CUDA not compiled\n";
            return 77;
#endif
        } else if (backend == "TPU")
            runtime = std::make_unique<TpuRuntime>();
        else if (backend == "ROCM") {
            std::cerr << "ROCm execution disabled for this benchmark\n";
            return 77;
        } else
            throw std::runtime_error("unknown backend");
        auto cfg = RuntimeConfig::fromEnv(backend.c_str());
        if (!runtime->initialize(cfg)) {
            std::cerr << backend << " unavailable\n";
            return 77;
        }
        std::ofstream values(argc > 2 ? argv[2] : "/tmp/mimir-backend-values.bin",
                             std::ios::binary);
        auto dump = [&](const std::vector<float> &v) {
            const uint64_t n = v.size();
            values.write(reinterpret_cast<const char *>(&n), sizeof(n));
            values.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
        };
        json results = json::array();
        for (const std::string type : {"SiLU", "LayerNorm", "Conv2d"})
            for (int size : {256, 4096, 16384, 256}) {
                Layer layer("probe", type, 0);
                layer.in_features = 64;
                layer.eps = 1e-5f;
                layer.affine = type == "LayerNorm";
                layer.use_bias = type != "SiLU";
                if (type == "LayerNorm")
                    layer.weights.resize(128);
                if (type == "Conv2d") {
                    layer.in_channels = layer.out_channels = 4;
                    const int side = int(std::sqrt(size / 4));
                    layer.input_height = layer.input_width = side;
                    layer.output_height = layer.output_width = side;
                    layer.kernel_h = layer.kernel_w = layer.kernel_size = 3;
                    layer.pad_h = layer.pad_w = layer.padding = 1;
                    layer.weights.resize(4 * 4 * 9 + 4);
                }
                for (size_t i = 0; i < layer.weights.size(); ++i)
                    layer.weights[i] = float(int(i % 13) - 6) * .01f;
                std::vector<float> x(size);
                for (size_t i = 0; i < x.size(); ++i)
                    x[i] = float(int(i % 29) - 14) * .03f;
                std::vector<const std::vector<float> *> inputs{&x};
                std::vector<std::vector<float>> y, dx;
                if (!runtimeCapabilityIsNative(
                        runtime->queryForwardOperationCapability(layer, inputs, true)))
                    throw std::runtime_error(type + " forward not native");
                auto forward = [&] {
                    if (!runtime->forwardLayer(inputs, y, layer, true))
                        throw std::runtime_error(type + " forward failed");
                };
                forward();
                std::vector<float> dy(y.at(0).size());
                for (size_t i = 0; i < dy.size(); ++i)
                    dy[i] = float(int(i % 11) - 5) * .02f;
                std::vector<const std::vector<float> *> upstream{&dy};
                if (!runtimeCapabilityIsNative(
                        runtime->queryBackwardOperationCapability(layer, inputs, upstream, true)))
                    throw std::runtime_error(type + " backward not native");
                auto prepare = [&] {
                    layer.grad_weights.assign(layer.getWeightsSize(), .125f);
                    layer.grad_bias.assign(type == "LayerNorm" ? 64
                                           : type == "Conv2d"  ? 4
                                                               : 0,
                                           .25f);
                };
                auto backward = [&] {
                    if (!runtime->backwardLayer(inputs, upstream, dx, layer, true))
                        throw std::runtime_error(type + " backward failed");
                };
                auto measure = [&](auto operation, auto before) {
                    std::vector<double> samples;
                    for (int i = 0; i < 33; ++i) {
                        before();
                        const auto t = std::chrono::steady_clock::now();
                        operation();
                        if (i >= 3)
                            samples.push_back(std::chrono::duration<double, std::micro>(
                                                  std::chrono::steady_clock::now() - t)
                                                  .count());
                    }
                    std::sort(samples.begin(), samples.end());
                    return samples[samples.size() / 2];
                };
                const double f = measure(forward, [] {}), b = measure(backward, prepare);
                for (const auto &v : y)
                    dump(v);
                for (const auto &v : dx)
                    dump(v);
                dump(layer.grad_weights);
                dump(layer.grad_bias);
                results.push_back(
                    {{"type", type}, {"elements", size}, {"forward_us", f}, {"backward_us", b}});
            }
        if (!values)
            throw std::runtime_error("dump failed");
        std::cout << json{{"backend", backend}, {"native", true}, {"cases", results}}.dump()
                  << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
