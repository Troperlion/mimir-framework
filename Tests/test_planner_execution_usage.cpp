#include "test_utils.hpp"
#include "Model.hpp"
#include "viz/ModelGraphLanes.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include <algorithm>
#include <fstream>
#include "Models/Registry/ModelArchitectures.hpp"
struct UsageModel : Model {
    size_t kernelCount() const {
        return std::count_if(static_plan_.execution.fusion_groups.begin(),
                             static_plan_.execution.fusion_groups.end(),
                             [](const auto &group) { return group.kernel_fused; });
    }
    size_t reuseBytes() const { return static_plan_.execution.stats.buffer_reuse_bytes; }
    const float *inputSnapshot() const {
        return forward_state.layer_inputs_multi.at(0).at(0).data();
    }
    void refreshGraph() { graph_snapshot_time_ = {}; }
};
struct UsageLumen : LumenLatentDiffusionModel {
    void refreshGraph() { graph_snapshot_time_ = {}; }
};
int main(int argc, char **argv) {
    {
        json graph = {{"nodes", json::array()},
                      {"edges", json::array()},
                      {"kernel_fusion_count", 0},
                      {"compiled_program_fusion_count", 3}};
        const auto summary = Mimir::Viz::modelGraphSummary(graph);
        TASSERT_TRUE(summary.find("0 kernel, 3 programmes XLA") != std::string::npos);
    }
    if (argc == 3) {
        std::ifstream config_file(argv[1]);
        json config;
        config_file >> config;
        auto model = ModelArchitectures::create("lumen_diffusion", config);
        auto *lumen = dynamic_cast<LumenLatentDiffusionModel *>(model.get());
        TASSERT_TRUE(lumen);
        lumen->allocateParams();
        lumen->initializeWeights("xavier", 43);
        lumen->runtimeConfiguration()->requestModelGraph(true);
        const auto &cfg = lumen->getConfig();
        Optimizer optimizer;
        optimizer.type = OptimizerType::LION;
        std::vector<unsigned char> image(size_t(cfg.image_w) * cfg.image_h * cfg.image_c, 127);
        for (int pass = 0; pass < 3; ++pass) {
            const auto stats = lumen->trainDiffusionStep(image, "sky", 42 + pass, optimizer, 1e-6);
            TASSERT_TRUE(std::isfinite(stats.loss));
        }
        const auto graph = lumen->runtimeConfiguration()->modelGraph();
        TASSERT_TRUE(graph);
        const auto kernels = graph->value("kernel_fusion_count", size_t(0));
        const auto bytes = (*graph)["plan"]["stats"]["buffer_reuse_bytes"].get<size_t>();
        std::ofstream(argv[2]) << graph->dump(2) << '\n';
        std::cout << "PLANNER_FULL_USAGE layers=" << (*graph)["nodes"].size()
                  << " kernels=" << kernels << " reused=" << bytes << '\n';
        TASSERT_TRUE(kernels > 0 && bytes > 0);
        TASSERT_TRUE(Mimir::Viz::modelGraphSummary(*graph).find(std::to_string(kernels) +
                                                                " kernel") != std::string::npos);
        return 0;
    }

    setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
    setTestEnvironment("MIMIR_PLANNER_MODE", "static");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
    setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "1");
    setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "0");
    setTestEnvironment("MIMIR_PLANNER_FUSION", "0");
    for (const char *activation : {"SiLU", "GELU", "Tanh", "ReLU"}) {
        setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "0");
        setTestEnvironment("MIMIR_PLANNER_FUSION", "0");
        UsageModel model;
        model.modelConfig = json::object();
        model.push("projection", "Linear", 7 * 37 + 37);
        model.push("activation", activation, 0);
        model.push("head", "Linear", 37 * 5 + 5);
        auto &ls = model.getMutableLayers();
        ls[0].inputs = {"__input__"};
        ls[0].output = "p";
        ls[0].in_features = 7;
        ls[0].out_features = 37;
        ls[0].use_bias = true;
        ls[1].inputs = {"p"};
        ls[1].output = "a";
        ls[2].inputs = {"a"};
        ls[2].output = "x";
        ls[2].in_features = 37;
        ls[2].out_features = 5;
        ls[2].use_bias = true;
        model.allocateParams();
        model.initializeWeights("xavier", 43);
        std::vector<float> input(11 * 7);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = float(int(i % 17) - 8) * .03f;
        const auto reference = model.forwardPass(input, true);
        model.backwardPass(std::vector<float>(reference.size(), .1f));
        const auto reference_input = model.getLastInputGradient(), grad0 = ls[0].grad_weights,
                   grad2 = ls[2].grad_weights;
        for (bool training : {false, true}) {
            setTestEnvironment("MIMIR_PLANNER_FUSION", "1");
            setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "1");
            model.zeroGradients();
            model.refreshGraph();
            const auto output = model.forwardPass(input, training);
            TASSERT_TRUE(output == reference && model.kernelCount() > 0);
            const auto published = model.runtimeConfiguration()->modelGraph();
            TASSERT_TRUE(published);
            TASSERT_TRUE(std::any_of(
                (*published)["nodes"].begin(), (*published)["nodes"].end(),
                [](const auto &node) { return node.at("kernel_fused").template get<bool>(); }));
            if (training) {
                model.backwardPass(std::vector<float>(reference.size(), .1f));
                TASSERT_TRUE(ls[0].grad_weights == grad0 && ls[2].grad_weights == grad2 &&
                             model.getLastInputGradient() == reference_input);
                const float *allocation = model.inputSnapshot();
                model.zeroGradients();
                model.refreshGraph();
                TASSERT_TRUE(model.forwardPass(input, true) == reference);
                TASSERT_TRUE(model.inputSnapshot() == allocation &&
                             model.reuseBytes() >= input.size() * sizeof(float));
                const auto reused = model.runtimeConfiguration()->modelGraph();
                TASSERT_TRUE(
                    (*reused)["plan"]["stats"]["buffer_reuse_bytes"].template get<size_t>() ==
                    model.reuseBytes());
                model.backwardPass(std::vector<float>(reference.size(), .1f));
                TASSERT_TRUE(ls[0].grad_weights == grad0 && ls[2].grad_weights == grad2);
            }
        }
        setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "0");
        model.zeroGradients();
        TASSERT_TRUE(model.forwardPass(input, true) == reference && model.reuseBytes() == 0);
        std::fill_n(ls[0].getWeights(), ls[0].getWeightsSize(), std::numeric_limits<float>::max());
        bool rejected = false;
        try {
            model.forwardPass(std::vector<float>(input.size(), std::numeric_limits<float>::max()),
                              false);
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected); // Saturating activations cannot hide an overflowing Linear edge.
    }
    // The real Lumen training path must report both mechanisms, not just a synthetic chain.
    setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "1");
    UsageLumen lumen;
    LumenLatentDiffusionModel::Config cfg;
    cfg.image_w = cfg.image_h = cfg.latent_w = cfg.latent_h = 4;
    cfg.image_c = cfg.latent_c = 3;
    cfg.hidden_size = 8;
    cfg.depth = 1;
    cfg.mlp_ratio = 2;
    cfg.num_heads = 2;
    cfg.patch_size = 2;
    cfg.vocab_size = 32;
    cfg.text_seq_len = 4;
    cfg.text_layers = 1;
    cfg.diffusion_steps = 4;
    lumen.buildFromConfig(cfg);
    lumen.allocateParams();
    lumen.initializeWeights("xavier", 47);
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    for (int pass = 0; pass < 2; ++pass) {
        lumen.refreshGraph();
        auto stats = lumen.trainDiffusionStep(std::vector<unsigned char>(48, 127), "sky", 42,
                                              optimizer, 1e-4);
        TASSERT_TRUE(std::isfinite(stats.loss));
    }
    const auto graph = lumen.runtimeConfiguration()->modelGraph();
    TASSERT_TRUE(graph);
    TASSERT_TRUE((*graph)["plan"]["stats"]["buffer_reuse_bytes"].template get<size_t>() > 0);
    const auto kernels = graph->value("kernel_fusion_count", size_t(0));
    TASSERT_TRUE(kernels > 0 && Mimir::Viz::modelGraphSummary(*graph).find(
                                    std::to_string(kernels) + " kernel") != std::string::npos);
    TASSERT_TRUE(
        std::any_of((*graph)["nodes"].begin(), (*graph)["nodes"].end(),
                    [](const auto &node) { return node.at("kernel_fused").template get<bool>(); }));
    std::cout << "PLANNER_EXECUTION_USAGE_OK reused="
              << (*graph)["plan"]["stats"]["buffer_reuse_bytes"] << '\n';
}
