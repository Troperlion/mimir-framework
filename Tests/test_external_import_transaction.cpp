#include "test_utils.hpp"
#include "Model.hpp"
#include "Serialization/Serialization.hpp"
#include "Serialization/CheckpointLoadTransaction.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace Mimir::Serialization;

namespace {
std::vector<Layer> importedLayers() {
    std::vector<Layer> result;
    Layer first("external/first", "Linear", 15);
    first.in_features = 4;
    first.out_features = 3;
    first.use_bias = true;
    result.push_back(std::move(first));
    result.emplace_back("external/activation", "Tanh", 0);
    result.emplace_back("external/output", "Sigmoid", 0);
    return result;
}
}

int main() {
    setTestEnvironment("MIMIR_DISABLE_VULKAN", "1");
    setTestEnvironment("MIMIR_DISABLE_OPENCL", "1");
    setTestEnvironment("MIMIR_DISABLE_CUDA", "1");
    setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
    Model model;
    model.setHasTokenizer(false);
    model.setHasEncoder(false);
    model.setModelName("existing-native-model");
    model.modelConfig = {{"type", "existing"}, {"sentinel", 42}};
    model.push("existing/linear", "Linear", 8);
    auto &linear = model.getMutableLayers()[0];
    linear.in_features = 3;
    linear.out_features = 2;
    linear.use_bias = true;
    model.push("existing/relu", "ReLU", 0);
    model.allocateParams();
    auto &original = model.getMutableLayers()[0];
    for (size_t i = 0; i < original.getWeightsSize(); ++i)
        original.getWeights()[i] = static_cast<float>(i + 1) * .125f;
    original.grad_weights.assign(8, .37f);
    original.grad_bias.assign(2, -.19f);
    const std::vector<float> input{1, 2, 3};
    const auto expected = model.forwardPass(input, true);
    const auto old_config = model.modelConfig;
    const auto old_name = model.getModelName();
    const auto *old_layers = model.getLayers().data();
    const auto *old_block = model.getLayers()[0].weight_block;
    const auto *old_values = model.getLayers()[0].getWeights();
    const auto *old_block_vector = model.layer_weight_blocks.data();
    const auto old_gradients = model.getLayers()[0].grad_weights;
    const auto old_bias_gradients = model.getLayers()[0].grad_bias;
    const std::vector<float> old_weights(old_values, old_values + 8);
    const auto old_forward = model.forward_state.final_output;
    const bool old_forward_valid = model.forward_state.is_valid;

    LoadOptions options;
    options.load_tokenizer = false;
    options.load_encoder = false;
    std::string error = "simulated external payload failure";
    {
        CheckpointLoadTransaction outer(model, options);
        {
            // High-level dispatch and concrete readers nest transactions. Only
            // the outer owner may release the original topology on success.
            CheckpointLoadTransaction inner(model, options);
            CheckpointLoadTransaction::replaceTopology(model, importedLayers());
            model.allocateParams();
            model.setModelName("imported");
            model.modelConfig = {{"type", "external"}, {"sentinel", 99}};
            std::fill_n(model.getMutableLayers()[0].getWeights(), 15, -1.f);
            TASSERT_TRUE(model.getLayers().size() == 3);
            inner.commit();
        }
        TASSERT_TRUE(outer.rollback(&error));
    }
    TASSERT_TRUE(error == "simulated external payload failure");
    TASSERT_TRUE(model.getLayers().size() == 2);
    TASSERT_TRUE(model.getLayers().data() == old_layers);
    TASSERT_TRUE(model.layer_weight_blocks.data() == old_block_vector);
    TASSERT_TRUE(model.getLayers()[0].weight_block == old_block);
    TASSERT_TRUE(model.getLayers()[0].getWeights() == old_values);
    TASSERT_TRUE(model.getLayers()[0].grad_weights == old_gradients);
    TASSERT_TRUE(model.getLayers()[0].grad_bias == old_bias_gradients);
    TASSERT_TRUE(std::vector<float>(old_values, old_values + 8) == old_weights);
    TASSERT_TRUE(model.getModelName() == old_name);
    TASSERT_TRUE(model.modelConfig == old_config);
    TASSERT_TRUE(model.forward_state.is_valid == old_forward_valid);
    TASSERT_TRUE(model.forward_state.final_output == old_forward);
    TASSERT_TRUE(model.forwardPass(input, false) == expected);

    {
        // An exception leaving the scope must trigger the same restoration.
        try {
            CheckpointLoadTransaction transaction(model, options);
            CheckpointLoadTransaction::replaceTopology(model, importedLayers());
            model.allocateParams();
            throw std::runtime_error("late tensor failure");
        } catch (const std::runtime_error &) {
        }
    }
    TASSERT_TRUE(model.getLayers().data() == old_layers);
    TASSERT_TRUE(model.layer_weight_blocks.data() == old_block_vector);
    TASSERT_TRUE(model.getLayers()[0].getWeights() == old_values);
    TASSERT_TRUE(model.forwardPass(input, false) == expected);

    // Successful imports release the replaced model only after outer commit.
    {
        CheckpointLoadTransaction transaction(model, options);
        CheckpointLoadTransaction::replaceTopology(model, importedLayers());
        model.allocateParams();
        std::fill_n(model.getMutableLayers()[0].getWeights(), 15, .1f);
        model.modelConfig = {{"type", "external"}};
        transaction.commit();
    }
    TASSERT_TRUE(model.getLayers().size() == 3);
    const auto result = model.forwardPass(std::vector<float>{1, 2, 3, 4}, false);
    TASSERT_TRUE(result.size() == 3);
    for (const float value : result)
        TASSERT_TRUE(std::isfinite(value));
    std::cout
        << "EXTERNAL_IMPORT_TRANSACTION_OK topology blocks gradients cached-forward nested rollback commit\n";
}
