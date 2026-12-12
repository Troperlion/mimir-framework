#include "test_utils.hpp"
#include "Models/ScriptedGraphModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"

#include <algorithm>

int main() {
    configureNativeRuntimeTest();
    setTestEnvironment("MIMIR_ENABLE_FUSION_TRAIN", "0");
    LuaScripting lua;
    auto &context = LuaContext::getInstance();
    context.resetRuntimeState();
    struct Reset {
        ~Reset() { LuaContext::getInstance().resetRuntimeState(); }
    } reset;
    TASSERT_TRUE(lua.executeScript(R"lua(
        graph = {
            name = "Scripted residual", input_shape = {2}, outputs = {"prediction"},
            config = {js_module_id = "test-module"},
            layers = {
                {name="dense", type="Linear", params={in_features=2,out_features=2,use_bias=false},inputs={"x"},output="hidden"},
                {name="relu", type="ReLU", inputs={"hidden"},output="activated"},
                {name="skip", type="Add", inputs={"activated","__input__"},output="merged"},
                {name="head", type="Linear", params={in_features=2,out_features=1,use_bias=false},inputs={"merged"},output="prediction"},
            },
        }
        local ok, err = Mimir.Model.create_from_graph(graph)
        assert(ok,err)
    )lua"));
    auto model = context.currentModel;
    TASSERT_TRUE(model && model->getLayers().size() == 4 && model->totalParamCount() == 6);
    TASSERT_TRUE(model->modelConfig["input_shape"] == json::array({2}));
    TASSERT_TRUE(model->modelConfig["output_shape"] == json::array({1}));
    TASSERT_TRUE(model->modelConfig["forward_output_tensor"] == "prediction");
    for (const auto &layer : model->getLayers())
        TASSERT_TRUE(layer.weight_block == nullptr && layer.weights.empty() &&
                     layer.grad_weights.empty());
    model->allocateParams();
    auto *dense = model->getLayerByName("dense");
    auto *head = model->getLayerByName("head");
    const std::vector<float> dense_weights{1, 0, 0, 2}, head_weights{3, 4};
    std::copy(dense_weights.begin(), dense_weights.end(), dense->getWeights());
    std::copy(head_weights.begin(), head_weights.end(), head->getWeights());
    model->zeroGradients();
    auto output = model->forwardPass(std::vector<float>{1, 2}, true);
    TASSERT_TRUE(output.size() == 1);
    TASSERT_NEAR(output[0], 30, 1e-6f);
    model->backwardPass({1});
    TASSERT_TRUE(dense->grad_weights.size() == 4 && head->grad_weights.size() == 2);
    for (size_t i = 0; i < 4; ++i)
        TASSERT_NEAR(dense->grad_weights[i], (std::vector<float>{3, 6, 4, 8})[i], 1e-6f);
    TASSERT_NEAR(head->grad_weights[0], 2, 1e-6f);
    TASSERT_NEAR(head->grad_weights[1], 6, 1e-6f);
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    model->optimizerStep(optimizer, 0.01f);
    TASSERT_NEAR(head->getWeights()[0], 2.98f, 1e-5f);
    const auto configuration = context.modelConfig;
    const auto before = model->getLayers()[0].getWeights()[0];
    TASSERT_TRUE(lua.executeScript(R"lua(
        for _, invalid in ipairs({
            function() graph.layers[1].params.in_features = 3 end,
            function() graph.layers[1].type = "NotARealLayer" end,
            function() graph.layers[1].inputs = {"prediction"} end,
            function() graph.layers[1].output = "x" end,
            function() graph.layers[1].params.out_features = 1.5 end,
            function() graph.input_shape = {4294967298} end,
            function() graph.outputs = {"missing"} end,
        }) do
            graph.layers[1] = {name="dense",type="Linear",params={in_features=2,out_features=2,use_bias=false},inputs={"x"},output="hidden"}
            graph.input_shape = {2}; graph.outputs = {"prediction"}
            invalid()
            local ok, err = Mimir.Model.create_from_graph(graph)
            assert(ok == false and type(err) == "string" and #err > 0)
        end
    )lua"));
    TASSERT_TRUE(context.currentModel == model && context.modelConfig == configuration);
    TASSERT_NEAR(model->getLayers()[0].getWeights()[0], before, 0);

    // Both canonical base configuration and legacy MPK graph nodes use the
    // same native validator, without requiring the originating script.
    auto restored = ModelArchitectures::create("custom_graph", model->modelConfig);
    TASSERT_TRUE(restored->getLayers().size() == 4 && restored->totalParamCount() == 6);
    auto packed = model->modelConfig;
    const auto nodes = packed["layers"];
    packed.erase("layers");
    packed["mpk"] = {{"model_structure", {{"graph", {{"nodes", nodes}}}}}};
    restored = ModelArchitectures::create("custom_graph", packed);
    TASSERT_TRUE(restored->modelConfig["output_shape"] == json::array({1}));
    TASSERT_TRUE(restored->getLayers()[2].inputs[1] == "__input__");
    auto placeholder = ModelArchitectures::create("custom_graph", json::object());
    TASSERT_TRUE(placeholder->getLayers().empty());

    // CHW convolution followed by flatten and dense stays native as well.
    const json convolution = {
        {"input_shape", {1, 3, 3}},
        {"outputs", {"y"}},
        {"layers",
         json::array({
             {{"name", "conv"},
              {"type", "Conv2d"},
              {"params",
               {{"in_channels", 1}, {"out_channels", 1}, {"kernel_size", 2}, {"use_bias", false}}},
              {"inputs", {"x"}},
              {"output", "image"}},
             {{"name", "flatten"}, {"type", "Flatten"}, {"inputs", {"image"}}, {"output", "flat"}},
             {{"name", "readout"},
              {"type", "Linear"},
              {"params", {{"in_features", 4}, {"out_features", 1}, {"use_bias", false}}},
              {"inputs", {"flat"}},
              {"output", "y"}},
         })},
    };
    ScriptedGraphModel vision(convolution);
    vision.allocateParams();
    for (auto &layer : vision.getMutableLayers())
        if (layer.getWeightsSize())
            std::fill(layer.getWeights(), layer.getWeights() + layer.getWeightsSize(), 1.0f);
    output = vision.forwardPass(std::vector<float>(9, 1), true);
    TASSERT_TRUE(output.size() == 1);
    TASSERT_NEAR(output[0], 16, 1e-6f);
    vision.backwardPass({1});
    TASSERT_TRUE(vision.getLayers()[0].grad_weights.size() == 4);
    for (float gradient : vision.getLayers()[0].grad_weights)
        TASSERT_NEAR(gradient, 4, 1e-6f);
    ScriptedGraphModel logarithmic({
        {"input_shape", {2}},
        {"outputs", {"log_probabilities"}},
        {"layers", json::array({{{"name", "log_softmax"},
                                 {"type", "LogSoftmax"},
                                 {"inputs", {"__input__"}},
                                 {"output", "log_probabilities"}}})},
    });
    logarithmic.allocateParams();
    output = logarithmic.forwardPass(std::vector<float>{0, 0}, true);
    TASSERT_TRUE(output.size() == 2);
    TASSERT_NEAR(output[0], -std::log(2.0f), 1e-6f);
    logarithmic.backwardPass({1, 0});
    TASSERT_TRUE(logarithmic.hasLastInputGradient());
    TASSERT_NEAR(logarithmic.getLastInputGradient()[0], 0.5f, 1e-6f);
    TASSERT_NEAR(logarithmic.getLastInputGradient()[1], -0.5f, 1e-6f);
    std::cout << "SCRIPTED_ARCHITECTURE_NATIVE_GRAPH_OK\n";
}
