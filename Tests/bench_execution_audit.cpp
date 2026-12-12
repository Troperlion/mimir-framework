// Reuse the native fixture setup and independent parity helpers.
#define main producer_fixture_test_main
#include "test_producer_fusion.cpp"
#undef main
#include <chrono>
#include "Planning/FusionCalibration.hpp"

static nlohmann::json audit(const std::string &type, bool training) {
    auto f = fixture(type, true, true, false);
    if (type == "LayerNorm" || type == "RMSNorm") {
        f.layers[0].in_features = 256;
        f.layers[0].weights.assign(type == "RMSNorm" ? 256 : 512, .03f);
        f.inputs[0].resize(256 * 512);
        for (size_t i = 0; i < f.inputs[0].size(); ++i)
            f.inputs[0][i] = float(int(i % 29) - 14) * .047f;
    }
    if (type == "SelfAttention") {
        auto &l = f.layers[0];
        l.embed_dim = 128;
        l.num_heads = 4;
        l.seq_len = 64;
        l.weights.resize(4 * 128 * 128 + 4 * 128);
        for (size_t i = 0; i < l.weights.size(); ++i)
            l.weights[i] = float(int(i % 17) - 8) * .0031f;
        f.inputs[0].resize(64 * 128);
        for (size_t i = 0; i < f.inputs[0].size(); ++i)
            f.inputs[0][i] = float(int(i % 29) - 14) * .047f;
    }
    if (type == "Conv2d") {
        auto &l = f.layers[0];
        l.in_channels = 16;
        l.out_channels = 32;
        l.input_height = 32;
        l.input_width = 32;
        l.stride = 1;
        l.weights.resize(32 * 16 * 3 * 3 + 32);
        for (size_t i = 0; i < l.weights.size(); ++i)
            l.weights[i] = float(int(i % 17) - 8) * .0031f;
        f.inputs[0].resize(16 * 32 * 32);
        for (size_t i = 0; i < f.inputs[0].size(); ++i)
            f.inputs[0][i] = float(int(i % 29) - 14) * .047f;
    }
    Model model;
    model.modelConfig = nlohmann::json::object();
    model.getMutableLayers() = f.layers;
    auto &layers = model.getMutableLayers();
    layers[0].inputs[0] = "__input__";
    layers.back().output = "x";
    for (auto &l : layers)
        l.params_count = l.weights.size();
    model.allocateParams();
    for (size_t i = 0; i < layers.size(); ++i)
        if (!f.layers[i].weights.empty())
            std::copy(f.layers[i].weights.begin(), f.layers[i].weights.end(),
                      layers[i].getWeights());
    std::vector<float> reference, reference_dx, reference_gw;
    double medians[2];
    for (int fused = 0; fused < 2; ++fused) {
        setTestEnvironment("MIMIR_PLANNER_FUSION", fused ? "1" : "0");
        std::vector<double> samples;
        for (int repeat = 0; repeat < 28; ++repeat) {
            model.zeroGradients();
            const auto start = std::chrono::steady_clock::now();
            const auto &output = model.forwardPassView(f.inputs[0], training);
            if (training)
                model.backwardPass(std::vector<float>(output.size(), .13f));
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count();
            if (repeat >= 4)
                samples.push_back(us);
            if (!fused && repeat == 27) {
                reference = output;
                if (training) {
                    reference_dx = model.getLastInputGradient();
                    reference_gw = layers[0].grad_weights;
                }
            }
            if (fused && repeat == 27) {
                compare(output, reference, true);
                if (training) {
                    compare(model.getLastInputGradient(), reference_dx, true);
                    compare(layers[0].grad_weights, reference_gw, true);
                }
            }
        }
        std::sort(samples.begin(), samples.end());
        medians[fused] = samples[samples.size() / 2];
    }
    const auto *selection = Mimir::Planning::FusionCalibration::profile(&layers.front(), false);
    return {{"producer", type},
            {"phase", training ? "forward_backward" : "inference"},
            {"input_elements", f.inputs[0].size()},
            {"baseline_us", medians[0]},
            {"fused_us", medians[1]},
            {"speedup", medians[0] / medians[1]},
            {"bit_exact", true},
            {"native_forward_selected", selection && selection->fused}};
}
int main(int argc, char **argv) {
    try {
        setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
        setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
        setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
        setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "1");
        nlohmann::json results = nlohmann::json::array();
        for (const std::string type : {"Conv2d", "LayerNorm", "RMSNorm", "SelfAttention"})
            for (bool training : {false, true})
                results.push_back(audit(type, training));
        if (argc == 2)
            std::ofstream(argv[1]) << results.dump(2) << '\n';
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
