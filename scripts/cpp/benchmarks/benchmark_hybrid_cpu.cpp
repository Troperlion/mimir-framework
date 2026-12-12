// Native hybrid mixer benchmark. Run through run_mimir.sh using
// MIMIR_EXECUTABLE=<this binary> to preserve launcher thread/affinity controls.
#include "runtimes/cpu/HybridAttentionKernels.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;
template <class F> double median(F operation, int repeats) {
    for (int i = 0; i < 2; ++i)
        operation();
    std::vector<double> samples;
    for (int i = 0; i < repeats; ++i) {
        const auto begin = Clock::now();
        operation();
        samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
int main(int argc, char **argv) {
    try {
        auto arg = [&](int at, int fallback) { return argc > at ? std::stoi(argv[at]) : fallback; };
        const int steps = arg(1, 256), model = arg(2, 256), heads = arg(3, 8), kv = arg(4, 2),
                  repeats = arg(5, 7), threads = arg(6, 1);
        if (steps < 1 || model < 1 || heads < 1 || kv < 1 || model % heads || heads % kv ||
            repeats < 1 || threads < 1 || model / heads < 2)
            throw std::invalid_argument(
                "Usage: steps model heads kv_heads repetitions workers; model/heads must be >=2");
        Mimir::Planning::ExecutionPolicy::CpuScope scope(threads);
        std::mt19937 random(391);
        std::uniform_real_distribution<float> sample(-.05f, .05f);
        std::cout << "{\"steps\":" << steps << ",\"d_model\":" << model << ",\"heads\":" << heads
                  << ",\"kv_heads\":" << kv << ",\"workers\":" << threads
                  << ",\"samples\":" << repeats << ",\"warmups\":2,\"isa\":\""
                  << RuntimeSimd::isaName(RuntimeSimd::selectedIsa()) << "\",\"rows\":[";
        bool comma = false;
        for (const auto type : {LayerType::GatedDeltaNet, LayerType::GatedQueryAttention}) {
            Layer layer("hybrid_bench", LayerRegistry::type_to_string(type), 0);
            layer.embed_dim = model;
            layer.num_heads = heads;
            layer.num_kv_heads = kv;
            layer.head_dim = layer.out_features = model / heads;
            layer.kernel_size = 4;
            layer.seq_len = steps;
            layer.causal = true;
            layer.use_bias = false;
            layer.eps = 1e-6f;
            layer.rope_theta = 1e7f;
            const int rotated = std::max(2, ((layer.head_dim / 4) / 2) * 2);
            layer.partial_rotary_factor = float(rotated) / layer.head_dim;
            const auto geometry = RuntimeHybridAttention::geometry(layer);
            layer.weights.resize(geometry.parameters);
            for (auto &value : layer.weights)
                value = sample(random);
            std::fill_n(layer.weights.data() + geometry.norm,
                        type == LayerType::GatedDeltaNet ? layer.head_dim : 2 * layer.head_dim,
                        1.f);
            Vec x(size_t(steps) * model), dy(x.size()), y, dx, dw;
            for (auto &value : x)
                value = sample(random);
            for (auto &value : dy)
                value = sample(random);
            const double forward = median(
                [&] { CpuHybridAttention::run(layer, x, nullptr, y, nullptr, nullptr); }, repeats);
            const double backward =
                median([&] { CpuHybridAttention::run(layer, x, &dy, y, &dx, &dw); }, repeats);
            if (comma)
                std::cout << ',';
            comma = true;
            std::cout << "{\"type\":\"" << layer.type << "\",\"parameters\":" << geometry.parameters
                      << ",\"forward_ms\":" << forward << ",\"backward_api_ms\":" << backward
                      << '}';
        }
        std::cout << "],\"backward_recomputes_forward_state\":true,\"optimizer_included\":false}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
