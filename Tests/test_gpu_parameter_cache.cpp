#include "runtimes/cuda/CudaRuntime.hpp"
#include "runtimes/rocm/RocmRuntime.hpp"
#include "runtimes/vulkan/VulkanRuntime.hpp"
#include "runtimes/opencl/OpenCLRuntime.hpp"
#include "Layers.hpp"
#include "MemoryGuard.hpp"
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

static void check(bool valid, const char *why) {
    if (!valid)
        throw std::runtime_error(why);
}
static bool exact(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "VULKAN";
        std::unique_ptr<AbstractRuntime> runtime;
#ifdef ENABLE_VULKAN
        if (backend == "VULKAN")
            runtime = std::make_unique<VulkanRuntime>();
#endif
#ifdef ENABLE_OPENCL
        if (backend == "OPENCL")
            runtime = std::make_unique<OpenCLRuntime>();
#endif
#ifdef ENABLE_CUDA
        if (backend == "CUDA")
            runtime = std::make_unique<CudaRuntime>();
#endif
#ifdef ENABLE_ROCM
        if (backend == "ROCM")
            runtime = std::make_unique<RocmRuntime>();
#endif
        if (!runtime)
            return 77;
        RuntimeConfig config;
        config.linear_enabled = true;
        config.linear_min_ops = 0;
        if (!runtime->initialize(config))
            return 77;
        auto statistics = [&]() {
#ifdef ENABLE_VULKAN
            if (auto *r = dynamic_cast<VulkanRuntime *>(runtime.get()))
                return r->parameterTransferStatistics();
#endif
#ifdef ENABLE_OPENCL
            if (auto *r = dynamic_cast<OpenCLRuntime *>(runtime.get()))
                return r->parameterTransferStatistics();
#endif
#ifdef ENABLE_CUDA
            if (auto *r = dynamic_cast<CudaRuntime *>(runtime.get()))
                return r->parameterTransferStatistics();
#endif
#ifdef ENABLE_ROCM
            if (auto *r = dynamic_cast<RocmRuntime *>(runtime.get()))
                return r->parameterTransferStatistics();
#endif
            return Mimir::GpuMemory::ParameterTransferStatistics{};
        };
        auto &guard = MemoryGuard::instance();
        const auto limit = guard.getLimit();
        guard.setLimit(512ULL * 1024 * 1024);
        Layer layer("resident", "Linear", 0);
        layer.in_features = 7;
        layer.out_features = 11;
        layer.seq_len = 5;
        layer.use_bias = true;
        layer.weights.resize(7 * 11 + 11);
        for (size_t i = 0; i < layer.weights.size(); ++i)
            layer.weights[i] = float(int(i % 17) - 8) * .031f;
        std::vector<float> input(35);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = float(int(i % 23) - 11) * .047f;
        auto run = [&](Layer &l, bool training) {
            std::vector<std::vector<float>> outputs;
            check(runtime->forwardLayer({&input}, outputs, l, training),
                  "native forwardLayer declined Linear");
            check(outputs.size() == 1, "output arity");
            return outputs[0];
        };
        const auto first = run(layer, false);
        const auto cold = statistics();
        const auto again = run(layer, false);
        const auto warm = statistics();
        check(exact(first, again), "resident bytes changed output");
        check(warm.hits >= cold.hits + 2 && warm.uploaded_bytes == cold.uploaded_bytes,
              "forwardLayer did not reuse resident matrix and bias");
        check(warm.avoided_upload_bytes >= layer.weights.size() * sizeof(float),
              "no transfer savings recorded");
        auto other = layer;
        other.weights[0] += .2f;
        run(other, false);
        const auto interleaved = statistics();
        run(layer, true);
        check(statistics().hits >= interleaved.hits + 2,
              "layer switch evicted stable weights or training reuploaded frozen values");
        input[0] += .125f;
        const auto changed_input = run(layer, true);
        check(!exact(first, changed_input), "changing activations reused stale input");
        const auto before_mutation = statistics();
        layer.weights[0] += .5f;
        layer.weights.back() -= .25f;
        const auto updated = run(layer, true);
        const auto mutation = statistics();
        check(mutation.uploaded_bytes >=
                  before_mutation.uploaded_bytes + layer.weights.size() * sizeof(float),
              "in-place optimizer update was not uploaded");
        check(!exact(updated, changed_input), "updated weights returned stale output");
        // Same native kernel, ordinary uploads: exact reference excludes CPU/GPU
        // rounding differences and verifies bypass under a zero cache budget.
        guard.setLimit(0);
        const auto uncached = run(layer, true);
        check(exact(updated, uncached), "cache changed native arithmetic after mutation");
        check(statistics().resident_bytes == 0, "budget shrink retained parameter resources");
        guard.setLimit(512ULL * 1024 * 1024);
        auto shaped = layer;
        run(shaped, false);
        const auto shape_before = statistics();
        shaped.seq_len = 3;
        input.resize(21);
        const auto resized = run(shaped, false);
        check(statistics().hits >= shape_before.hits + 2,
              "batch shape unnecessarily reuploaded unchanged parameters");
        guard.setLimit(0);
        check(exact(resized, run(shaped, false)), "shape transition changed native result");
        guard.setLimit(512ULL * 1024 * 1024);
        shaped.use_bias = false;
        const auto no_bias = run(shaped, false);
        guard.setLimit(0);
        check(exact(no_bias, run(shaped, false)), "optional bias transition changed native result");
        guard.setLimit(512ULL * 1024 * 1024);
        run(shaped, false);
        check(statistics().resident_bytes > 0, "cleanup fixture did not establish residency");
        runtime->shutdown();
        check(statistics().resident_bytes == 0, "shutdown retained resident parameters");
        guard.setLimit(limit);
        std::cout << "GPU_PARAMETER_CACHE_OK " << backend
                  << " forwardLayer bytes_avoided=" << warm.avoided_upload_bytes
                  << " native_bit_exact mutation shape training budget\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
