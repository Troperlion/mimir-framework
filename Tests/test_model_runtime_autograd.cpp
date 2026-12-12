#include "test_utils.hpp"
#include "Model.hpp"
#include <stdexcept>
#include <vector>

int main() {
    // Frozen integer-token encoders stop backward at the encoder boundary.
    // Their complete outputs still produce exactly the same projection gradient.
    {
        Model encoder;
        encoder.push("frozen/embedding", "Embedding", 12);
        encoder.push("frozen/activation", "SiLU", 0);
        encoder.push("projection", "Linear", 4);
        auto &ls = encoder.getMutableLayers();
        ls[0].inputs = {"text_ids"};
        ls[0].output = "tokens";
        ls[0].vocab_size = 6;
        ls[0].embed_dim = 2;
        ls[0].padding_idx = 0;
        ls[1].inputs = {"tokens"};
        ls[1].output = "context";
        ls[2].inputs = {"context"};
        ls[2].output = "x";
        ls[2].in_features = 2;
        ls[2].out_features = 2;
        ls[2].use_bias = false;
        encoder.allocateParams();
        encoder.initializeWeights("xavier", 43);
        const std::unordered_map<std::string, std::vector<int>> ids{{"text_ids", {1, 2, 3}}};
        const auto reference = encoder.forwardPassNamed({}, ids, true);
        encoder.backwardPass(std::vector<float>(reference.size(), 1.f));
        const auto projection_gradient = ls[2].grad_weights;
        TASSERT_TRUE(!ls[0].grad_weights.empty());
        encoder.zeroGradients();
        encoder.modelConfig["frozen_layer_prefixes"] = {"frozen/"};
        TASSERT_TRUE(encoder.forwardPassNamed({}, ids, true) == reference);
        encoder.backwardPass(std::vector<float>(reference.size(), 1.f));
        TASSERT_TRUE(ls[2].grad_weights == projection_gradient);
        TASSERT_TRUE(ls[0].grad_weights.empty() && ls[1].grad_weights.empty());
    }
    // Freezing an intermediate weight must not cut gradients to floating inputs
    // or to trainable layers before it (a frozen layer is not always a boundary).
    {
        Model bridge;
        bridge.push("trainable", "Linear", 4);
        bridge.push("frozen/bridge", "Linear", 4);
        auto &ls = bridge.getMutableLayers();
        for (size_t i = 0; i < ls.size(); ++i) {
            ls[i].inputs = {i == 0 ? "__input__" : "middle"};
            ls[i].output = i == 0 ? "middle" : "x";
            ls[i].in_features = 2;
            ls[i].out_features = 2;
            ls[i].use_bias = false;
        }
        bridge.allocateParams();
        bridge.initializeWeights("xavier", 47);
        bridge.forwardPass(std::vector<float>{1, 2}, true);
        bridge.backwardPass({1, 1});
        const auto upstream = ls[0].grad_weights, input = bridge.getLastInputGradient();
        bridge.zeroGradients();
        bridge.modelConfig["frozen_layer_prefixes"] = {"frozen/"};
        bridge.forwardPass(std::vector<float>{1, 2}, true);
        bridge.backwardPass({1, 1});
        TASSERT_TRUE(ls[0].grad_weights == upstream && bridge.getLastInputGradient() == input);
        bridge.modelConfig["frozen_layer_prefixes"] = {"trainable", "frozen/"};
        bridge.forwardPass(std::vector<float>{1, 2}, true);
        bridge.backwardPass({1, 1});
        TASSERT_TRUE(bridge.getLastInputGradient() == input);
    }
    // Tensor names identify versions: x -> x must consume, not retain, dy.
    Model model;
    model.push("input", "Identity", 0);
    model.push("relu", "ReLU", 0);
    model.push("linear", "Linear", 6);
    auto &layers = model.getMutableLayers();
    layers[0].inputs = {"__input__"};
    layers[0].output = "x";
    layers[1].inputs = {"x"};
    layers[1].output = "x";
    layers[2].inputs = {"x"};
    layers[2].output = "x";
    layers[2].in_features = 2;
    layers[2].out_features = 2;
    layers[2].use_bias = true;
    model.allocateParams();
    auto *weights = layers[2].getWeights();
    const std::vector<float> w = {2, 0, 0, 3, 0, 0};
    std::copy(w.begin(), w.end(), weights);
    auto output = model.forwardPass(std::vector<float>{-1, 2}, true);
    TASSERT_TRUE(output == std::vector<float>({0, 6}));
    model.backwardPass({1, 1});
    TASSERT_TRUE(model.hasLastInputGradient());
    TASSERT_TRUE(model.getLastInputGradient() == std::vector<float>({0, 3}));
    TASSERT_TRUE(layers[2].grad_weights == std::vector<float>({0, 2, 0, 2, 1, 1}));
    TASSERT_TRUE(model.getGradients().param_grads.size() == 6);

    // A diffusion loss differentiates its latent head, while a decoded image
    // with a different shape remains the public output of the same forward.
    {
        Model heads;
        heads.push("noise_head", "Linear", 6);
        heads.push("decoder", "Linear", 9);
        auto &ls = heads.getMutableLayers();
        ls[0].inputs = {"__input__"};
        ls[0].output = "epsilon";
        ls[0].in_features = 2;
        ls[0].out_features = 2;
        ls[0].use_bias = true;
        ls[1].inputs = {"epsilon"};
        ls[1].output = "z";
        ls[1].in_features = 2;
        ls[1].out_features = 3;
        ls[1].use_bias = true;
        heads.modelConfig["forward_output_tensor"] = "z";
        heads.allocateParams();
        const std::vector<float> noise_weights = {2, 0, 0, 3, 0, 0};
        const std::vector<float> decoder_weights = {1, 1, 2, 1, 1, -1, 0, 0, 0};
        std::copy(noise_weights.begin(), noise_weights.end(), ls[0].getWeights());
        std::copy(decoder_weights.begin(), decoder_weights.end(), ls[1].getWeights());
        const auto image = heads.forwardPass(std::vector<float>{-1, 2}, true);
        TASSERT_TRUE(image == std::vector<float>({4, 2, -8}));
        heads.backwardPassFromTensor({1, 2}, "epsilon");
        TASSERT_TRUE(heads.getLastInputGradient() == std::vector<float>({2, 6}));
        TASSERT_TRUE(ls[0].grad_weights == std::vector<float>({-1, 2, -2, 4, 1, 2}));
        for (float gradient : ls[1].grad_weights)
            TASSERT_TRUE(gradient == 0.f);
        TASSERT_TRUE(heads.modelConfig["forward_output_tensor"] == "z");
        TASSERT_TRUE(heads.getTensor("z") == image);
        // Existing callers still differentiate the public output by default.
        heads.zeroGradients();
        heads.forwardPass(std::vector<float>{-1, 2}, true);
        heads.backwardPass({1, 1, 1});
        TASSERT_TRUE(heads.getLastInputGradient() == std::vector<float>({8, 3}));
        TASSERT_TRUE(ls[1].grad_weights == std::vector<float>({-2, 6, -2, 6, -2, 6, 1, 1, 1}));
        bool bad_root = false, bad_shape = false;
        try {
            heads.backwardPassFromTensor({1, 2}, "missing");
        } catch (const std::invalid_argument &) {
            bad_root = true;
        }
        try {
            heads.backwardPassFromTensor({1}, "epsilon");
        } catch (const std::invalid_argument &) {
            bad_shape = true;
        }
        TASSERT_TRUE(bad_root && bad_shape);
    }

    // A Split may receive gradients only through a secondary named output.
    for (int variant : {0, 1, 2}) {
        const bool chunk = variant == 1;
        Model split;
        split.push("split", chunk ? "Chunk" : "Split", 0);
        split.push("out", "Identity", 0);
        auto &ls = split.getMutableLayers();
        ls[0].inputs = {"__input__"};
        ls[0].output = "parts";
        ls[0].split_sizes = {2, 2};
        ls[0].num_chunks = 2;
        if (variant == 2) {
            ls[0].split_sizes.clear();
            ls[0].num_splits = 2;
        }
        ls[1].inputs = {"parts_1"};
        ls[1].output = "x";
        split.allocateParams();
        auto y = split.forwardPass(std::vector<float>{1, 2, 3, 4}, true);
        TASSERT_TRUE(y == std::vector<float>({3, 4}));
        split.backwardPass({5, 7});
        TASSERT_TRUE(split.getLastInputGradient() == std::vector<float>({0, 0, 5, 7}));
    }
    // Shape-only inputs can borrow dy, including branches and repeated backward.
    {
        Model branches;
        for (int i = 0; i < 2; ++i) {
            branches.push("identity" + std::to_string(i), "Identity", 0);
            auto &l = branches.getMutableLayers().back();
            l.inputs = {"__input__"};
            l.output = "t" + std::to_string(i);
        }
        branches.push("add", "Add", 0);
        auto &add = branches.getMutableLayers().back();
        add.inputs = {"t0", "t1"};
        add.output = "x";
        branches.allocateParams();
        branches.forwardPass(std::vector<float>{1, 2, 3, 4}, true);
        for (int repeat = 0; repeat < 3; ++repeat) {
            branches.backwardPass({2, 3, 5, 7});
            TASSERT_TRUE(branches.getLastInputGradient() == std::vector<float>({4, 6, 10, 14}));
        }
    }
    // Broadcast input sizes differ from dy: the size-only fallback is still required.
    {
        Model broadcast;
        broadcast.push("split", "Split", 0);
        broadcast.push("add", "Add", 0);
        auto &ls = broadcast.getMutableLayers();
        ls[0].inputs = {"__input__"};
        ls[0].output = "parts";
        ls[0].split_sizes = {2, 2};
        ls[1].inputs = {"__input__", "parts_0"};
        ls[1].output = "x";
        broadcast.allocateParams();
        broadcast.forwardPass(std::vector<float>{1, 2, 3, 4}, true);
        broadcast.backwardPass({1, 2, 3, 4});
        TASSERT_TRUE(broadcast.getLastInputGradient() == std::vector<float>({5, 8, 3, 4}));
    }
    return 0;
}
