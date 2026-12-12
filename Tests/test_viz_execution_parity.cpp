#include "test_utils.hpp"
#include "Model.hpp"
#include "viz/ModelGraph.hpp"
#include <algorithm>
struct ObservedModel : Model {
    json graph() const {
        return Mimir::Viz::modelGraphSnapshot(
            layers, &static_plan_.execution, "static", static_plan_.built_for_training,
            static_plan_.built_with_fusion, static_plan_.built_with_buffer_reuse);
    }
    bool fused() const {
        return std::any_of(static_plan_.execution.skip_layer.begin(),
                           static_plan_.execution.skip_layer.end(), [](auto n) { return n != 0; });
    }
};
int main() {
    setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
    setTestEnvironment("MIMIR_PLANNER_MODE", "static");
    setTestEnvironment("MIMIR_PLANNER_FUSION", "1");
    setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "1");
    for (bool alias : {false, true})
        for (bool training : {false, true}) {
            ObservedModel model;
            model.push("projection", "Linear", 6);
            model.push("activation", "SiLU", 0);
            model.push("output", "Tanh", 0);
            auto &ls = model.getMutableLayers();
            ls[0].inputs = {"__input__"};
            ls[0].output = alias ? "x" : "projected";
            ls[0].in_features = 2;
            ls[0].out_features = 2;
            ls[0].use_bias = true;
            ls[1].inputs = {ls[0].output};
            ls[1].output = alias ? "x" : "activated";
            ls[2].inputs = {ls[1].output};
            ls[2].output = "x";
            model.allocateParams();
            model.initializeWeights("xavier", 43);
            const std::vector<float> input{.3f, -.2f};
            const auto plain = model.forwardPass(input, training);
            TASSERT_TRUE(model.fused());
            std::vector<float> gradient, input_gradient;
            if (training) {
                model.backwardPass({.2f, .4f});
                gradient = ls[0].grad_weights;
                input_gradient = model.getLastInputGradient();
            }
            const auto graph = model.graph();
            model.zeroGradients();
            model.setVizTapsEnabled(true);
            model.setVizTapsLimits(32, 16);
            const auto observed = model.forwardPass(input, training);
            TASSERT_TRUE(observed == plain);
            if (model.graph() != graph)
                std::cerr << "PARITY_DIFF " << json::diff(graph, model.graph()).dump() << '\n';
            TASSERT_TRUE(model.graph() == graph);
            TASSERT_TRUE(!model.consumeVizTaps().empty());
            if (training) {
                model.backwardPass({.2f, .4f});
                TASSERT_TRUE(ls[0].grad_weights == gradient);
                TASSERT_TRUE(model.getLastInputGradient() == input_gradient);
            }
            model.setVizTapsEnabled(false);
            TASSERT_TRUE(model.forwardPass(input, training) == plain && model.graph() == graph);
        }
    std::cout << "VIZ_EXECUTION_PARITY_OK\n";
}
