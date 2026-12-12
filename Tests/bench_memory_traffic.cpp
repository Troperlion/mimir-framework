// Isolates legacy branch-cache traffic. These timings are not whole-model or
// trainStep latency: numerical kernels outside branch merges are intentionally
// excluded from both paths.
#define main memory_traffic_test_main
#include "test_memory_traffic.cpp"
#undef main
#include "Planning/LegacyBranchSnapshots.hpp"
#include <chrono>
#include <algorithm>

namespace {
struct Traffic {
    std::vector<float> output;
    size_t copied = 0, peak = 0;
};
Traffic originalCache(const std::vector<Layer> &layers, const std::vector<float> &base,
                      CpuRuntime &cpu) {
    Traffic result;
    std::vector<std::vector<float>> values(layers.size());
    for (size_t index = 0; index < layers.size(); ++index) {
        values[index] = base;
        result.copied += base.size() * sizeof(float);
        if (layers[index].requiresBranchComputation()) {
            if (layers[index].branch_type == BranchType::RESIDUAL &&
                !layers[index].branch_sources.empty()) {
                const int source = layers[index].branch_sources.front();
                if (source >= 0 && size_t(source) < values.size()) {
                    std::vector<float> merged;
                    require(cpu.mergeBranches(values[index], values[size_t(source)], merged,
                                              layers[index]),
                            "original cache merge");
                    values[index] = std::move(merged);
                }
            }
            result.output = values[index];
            result.copied += result.output.size() * sizeof(float);
        }
        result.peak = std::max(result.peak, (index + 1) * base.size() * sizeof(float));
    }
    return result;
}
Traffic plannedCache(const std::vector<Layer> &layers, const std::vector<float> &base,
                     CpuRuntime &cpu) {
    Mimir::Planning::LegacyBranchSnapshots cache(layers, true);
    Traffic result;
    for (size_t index = 0; index < layers.size(); ++index) {
        cache.capture(index, base);
        if (cache.merges(index)) {
            const size_t source = size_t(layers[index].branch_sources.front());
            std::vector<float> merged;
            require(cpu.mergeBranches(cache.buffers()[index], cache.buffers()[source], merged,
                                      layers[index]),
                    "planned cache merge");
            cache.buffers()[index] = std::move(merged);
            cache.merged(index);
            if (cache.keep(index))
                result.output = cache.copyForPublic(index);
            else
                result.output = cache.take(index);
        } else if (!cache.keep(index)) {
            (void)cache.take(index);
        }
        cache.consumed(index, layers[index]);
    }
    result.copied = cache.copied_bytes;
    result.peak = cache.peak_live_bytes;
    return result;
}
}
int main() {
    try {
        Model::setFrameworkLogsSuppressed(true);
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
        CpuRuntime cpu;
        RuntimeConfig config;
        require(cpu.initialize(config), "CPU init");
        auto f = fixture(true);
        nlohmann::json rows = nlohmann::json::array();
        for (size_t count : {4097u, 262147u}) {
            std::vector<float> base(count);
            for (size_t i = 0; i < count; ++i)
                base[i] = float(int(i % 17) - 8) * .03125f;
            const auto expected = originalCache(f.layers, base, cpu);
            const auto actual = plannedCache(f.layers, base, cpu);
            exact(actual.output, expected.output, "legacy cache result");
            auto median = [&](auto operation) {
                std::vector<double> samples;
                for (int i = 0; i < 9; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    auto result = operation();
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - start)
                                          .count();
                    exact(result.output, expected.output, "timed legacy cache result");
                    if (i >= 2)
                        samples.push_back(us);
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };
            const double before = median([&] { return originalCache(f.layers, base, cpu); });
            const double after = median([&] { return plannedCache(f.layers, base, cpu); });
            rows.push_back({{"scope", "legacy_cache_only"},
                            {"layers", f.layers.size()},
                            {"elements", count},
                            {"reference_us", before},
                            {"optimized_us", after},
                            {"reference_copied_bytes", expected.copied},
                            {"optimized_copied_bytes", actual.copied},
                            {"reference_peak_bytes", expected.peak},
                            {"optimized_peak_bytes", actual.peak},
                            {"bit_exact", true}});
        }
        std::cout << rows.dump() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
