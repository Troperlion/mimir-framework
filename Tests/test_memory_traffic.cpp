#include "test_utils.hpp"
#include "Model.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool valid, const std::string &reason) {
    if (!valid)
        throw std::runtime_error(reason);
}
void exact(const std::vector<float> &actual, const std::vector<float> &expected,
           const std::string &reason) {
    require(actual.size() == expected.size(),
            reason + ": shape actual=" + std::to_string(actual.size()) +
                " expected=" + std::to_string(expected.size()));
    require(actual.empty() ||
                !std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)),
            reason + ": bits");
}
struct Fixture {
    std::vector<Layer> layers;
    std::vector<float> input;
};
Fixture fixture(bool branches) {
    constexpr int features = 17, rows = 241;
    Fixture f;
    f.input.resize(features * rows);
    for (size_t i = 0; i < f.input.size(); ++i)
        f.input[i] = float(int(i % 29) - 14) * .03125f;
    for (size_t index = 0; index < 96; ++index) {
        const std::string type = index == 1        ? "Linear"
                                 : index % 11 == 0 ? "Tanh"
                                 : index % 7 == 0  ? "LeakyReLU"
                                                   : "Identity";
        f.layers.emplace_back("traffic_" + std::to_string(index), type,
                              index == 1 ? features * features + features : 0);
        auto &layer = f.layers.back();
        layer.inputs = {index ? "x" : "__input__"};
        layer.output = "x";
        layer.leaky_relu_alpha = .5f;
        if (index == 1) {
            layer.in_features = layer.out_features = features;
            layer.seq_len = rows;
            layer.use_bias = true;
            layer.weights.resize(features * features + features);
            for (size_t i = 0; i < layer.weights.size(); ++i)
                layer.weights[i] = float(int(i % 19) - 9) * .00390625f;
        }
    }
    if (branches) {
        f.layers[10].is_branch_point = true;
        f.layers[12].branch_type =
            BranchType::SPLIT; // Historical branch metadata, no tensor split.
        for (const auto pair :
             {std::pair<size_t, int>{17, -1}, {24, 0}, {48, 24}, {72, 0}, {95, 48}}) {
            auto &layer = f.layers[pair.first];
            layer.branch_type = BranchType::RESIDUAL;
            layer.branch_sources = {pair.second};
            layer.merge_op = MergeOperation::ADD;
        }
        // Source 0 is intentionally not marked as a branch endpoint. Sources
        // 24 and 48 are themselves merged values and must outlive their merge.
    }
    return f;
}
struct Reference {
    std::vector<float> output, dx;
    std::vector<std::vector<float>> weights, bias;
    size_t copied_bytes = 0;
};
Reference oldReference(Fixture f, CpuRuntime &cpu, bool training) {
    // Independent historical algorithm: own every physical layer output, merge
    // against its indexed copy, then copy current branch results to TensorStore.
    Reference result;
    std::vector<std::vector<float>> outputs(f.layers.size()), inputs(f.layers.size());
    auto value = f.input;
    for (size_t index = 0; index < f.layers.size(); ++index) {
        inputs[index] = value;
        auto &layer = f.layers[index];
        std::vector<std::vector<float>> temporary;
        require(cpu.forwardLayer({&value}, temporary, layer, training), "reference forward");
        value = std::move(temporary[0]);
        if (training) {
            outputs[index] = value;
            result.copied_bytes += value.size() * sizeof(float);
            if (layer.requiresBranchComputation()) {
                if (layer.branch_type == BranchType::RESIDUAL && !layer.branch_sources.empty()) {
                    const int source = layer.branch_sources.front();
                    if (source >= 0 && size_t(source) < outputs.size()) {
                        std::vector<float> merged;
                        require(cpu.mergeBranches(outputs[index], outputs[size_t(source)], merged,
                                                  layer),
                                "reference merge");
                        outputs[index] = std::move(merged);
                    }
                }
                value = outputs[index];
                result.copied_bytes += value.size() * sizeof(float);
            }
        }
    }
    result.output = value;
    if (!training)
        return result;
    auto gradient = std::vector<float>(value.size(), .125f);
    for (size_t index = f.layers.size(); index-- > 0;) {
        std::vector<std::vector<float>> next;
        require(cpu.backwardLayer({&inputs[index]}, {&gradient}, next, f.layers[index], true),
                "reference backward");
        gradient = std::move(next[0]);
    }
    result.dx = std::move(gradient);
    // Model canonicalizes parameter gradients into the packed weight block
    // and clears the runtime's compatibility grad_bias view after each layer.
    for (const auto &layer : f.layers) {
        result.weights.push_back(layer.grad_weights);
        result.bias.emplace_back();
    }
    return result;
}
}
int main(int argc, char **argv) {
    try {
        const bool oracle_only = argc == 2 && std::string(argv[1]) == "--oracle-only";
        Model::setFrameworkLogsSuppressed(true);
        setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
        setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
        setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "1");
        CpuRuntime cpu;
        RuntimeConfig config;
        require(cpu.initialize(config), "CPU initialize");
        for (bool branches : {false, true})
            for (bool training : {false, true})
                for (bool fusion : {false, true}) {
                    auto f = fixture(branches);
                    const auto expected = oldReference(f, cpu, training);
                    setTestEnvironment("MIMIR_PLANNER_FUSION", fusion ? "1" : "0");
                    Model model;
                    model.modelConfig = nlohmann::json::object();
                    model.getMutableLayers() = f.layers;
                    model.allocateParams();
                    auto &layers = model.getMutableLayers();
                    for (size_t index = 0; index < layers.size(); ++index)
                        if (!f.layers[index].weights.empty())
                            std::copy(f.layers[index].weights.begin(),
                                      f.layers[index].weights.end(), layers[index].getWeights());
                    model.runtimeConfiguration()->requestModelGraph(true);
                    for (int repeat = 0; repeat < 2; ++repeat) {
                        model.zeroGradients();
                        const auto output = model.forwardPass(f.input, training);
                        exact(output, expected.output, "legacy branch forward");
                        if (training) {
                            model.backwardPass(std::vector<float>(output.size(), .125f));
                            exact(model.getLastInputGradient(), expected.dx,
                                  "legacy branch input gradients");
                            for (size_t index = 0; index < layers.size(); ++index) {
                                exact(layers[index].grad_weights, expected.weights[index],
                                      "legacy branch weight gradients");
                                exact(layers[index].grad_bias, expected.bias[index],
                                      "legacy branch bias gradients layer " +
                                          std::to_string(index));
                            }
                        }
                    }
                    const auto graph = model.runtimeConfiguration()->modelGraph();
                    require(bool(graph), "missing model graph");
                    if (oracle_only)
                        continue;
                    require(graph->contains("legacy_branch_snapshots"),
                            "missing actual legacy traffic counters");
                    const auto &traffic = graph->at("legacy_branch_snapshots");
                    const size_t copied = traffic.at("copied_bytes"),
                                 peak = traffic.at("peak_live_bytes"),
                                 snapshots = traffic.at("snapshots");
                    if (!training || !branches)
                        require(copied == 0 && peak == 0 && snapshots == 0,
                                "ordinary graph retained legacy snapshots");
                    else {
                        require(snapshots > 0 && copied > 0 && peak > 0,
                                "legacy traffic counters are estimates or missing");
                        require(copied < expected.copied_bytes / 3,
                                "unused physical layer outputs still copied");
                        require(peak < expected.copied_bytes / 3,
                                "branch snapshots retained after final use");
                        require(traffic.at("released").get<size_t>() > 0,
                                "branch lifetimes not released");
                        std::cout << "LEGACY_MEMORY_TRAFFIC fusion=" << fusion
                                  << " reference_bytes=" << expected.copied_bytes
                                  << " copied_bytes=" << copied << " peak_live_bytes=" << peak
                                  << " snapshots=" << snapshots << '\n';
                    }
                }
        std::cout
            << "MEMORY_TRAFFIC_PARITY_OK legacy full-copy oracle, fusion on/off, inference/training, input/parameter gradients bit exact\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
