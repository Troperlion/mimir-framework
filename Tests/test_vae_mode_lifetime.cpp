#include "Models/Registry/ModelArchitectures.hpp"
#include "test_utils.hpp"
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

static void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}

static std::shared_ptr<Model> makeModel(int side = 4) {
    auto model = ModelArchitectures::create("vae_conv", {{"conv_mode", "3d"},
                                                         {"image_w", side},
                                                         {"image_h", side},
                                                         {"image_c", 1},
                                                         {"latent_w", side / 2},
                                                         {"latent_h", side / 2},
                                                         {"latent_c", 2},
                                                         {"base_channels", 4},
                                                         {"resnet", false},
                                                         {"attention", false},
                                                         {"stochastic_latent", false},
                                                         {"enc_norm", "none"},
                                                         {"dec_norm", "none"},
                                                         {"decoder_upsample", "bilinear_conv"}});
    model->allocateParams();
    model->initializeWeights("xavier", 42);
    return model;
}

int main() try {
    for (const char *key : {"MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_OPENCL", "MIMIR_DISABLE_CUDA",
                            "MIMIR_DISABLE_ROCM"})
        setTestEnvironment(key, "1");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
    Model::setFrameworkLogsSuppressed(true);
    std::vector<float> input(16, .125f);
    auto model = makeModel();
    if (const char *threshold = std::getenv("MIMIR_TENSOR_STREAM_THRESHOLD_BYTES")) {
        if (std::string(threshold) == "1") {
            size_t streamed = 0;
            for (const auto &layer : model->getLayers())
                if (layer.weight_block && layer.weight_block->isStreamed())
                    ++streamed;
            require(streamed > 0, "forced streaming lifetime test did not map weights");
        }
    }

    // Borrowed input views remain readable when a new forward replaces the store.
    const auto &borrowed = model->forwardPassView(input, true);
    const auto owned = borrowed;
    const auto expected = model->forwardPass(owned, false);
    const auto &next_borrowed = model->forwardPassView(input, true);
    const auto actual = model->forwardPass(next_borrowed, false);
    require(actual.size() == expected.size() &&
                std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
            "borrowed forward input differs from owned input");
    require(!model->forward_state.is_valid, "inference kept stale backward state");
    require(model->forward_state.layer_inputs_multi.empty(),
            "inference retained training snapshots");

    // Exceptions invalidate the partial training graph and release capture ownership.
    model->setVizTapsEnabled(true);
    model->forwardPass(input, true);
    Layer *first = model->getLayerByName(model->getLayers().front().name);
    const std::string previous = first->inputs.front();
    first->inputs.front() = "missing_lifetime_test_input";
    bool failed = false;
    try {
        (void)model->forwardPass(input, true);
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed && !model->forward_state.is_valid, "failed forward left backward valid");
    first->inputs.front() = previous;
    model.reset(); // No consumeVizTaps: destruction must clear the borrowed root.
    model = makeModel();
    model->setVizTapsEnabled(true);
    require(model->forwardPass(input, false).size() == input.size(),
            "capture owner did not recover");
    model.reset(); // Successful capture without consume must also be safe.
    model = makeModel();

    // This small CPU run checks lifecycle across step 1000, not the reported crash.
    Optimizer optimizer;
    optimizer.type = OptimizerType::LION;
    Model::TrainStepRequest request;
    request.float_inputs["__input__"] = &input;
    request.target = &input;
    request.optimizer = &optimizer;
    request.learning_rate = 1e-5f;
    for (int step = 1; step <= 1002; ++step) {
        const auto result = model->trainStep(request);
        require(result && std::isfinite(result->loss), "invalid long-run training result");
        if (step == 1000 || step == 1001) {
            const auto prediction = model->forwardPass(input, false);
            require(prediction.size() == input.size(),
                    "mode transition changed reconstruction shape");
            require(!model->forward_state.is_valid, "validation kept old training graph");
            for (float value : prediction)
                require(std::isfinite(value), "nonfinite validation output");
        }
    }
    // Exercise tiled ConvND and inference buffer recycling as a distinct path.
    setTestEnvironment("MIMIR_ENABLE_PLANNER", "1");
    setTestEnvironment("MIMIR_PLANNER_MODE", "cost");
    setTestEnvironment("MIMIR_PLANNER_FUSION", "0");
    setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "0");
    model = makeModel(32);
    input.assign(32 * 32, .125f);
    const auto wide_step = model->trainStep(request);
    require(wide_step && std::isfinite(wide_step->loss), "invalid tiled training result");
    const auto unrecycled = model->forwardPass(input, false);
    setTestEnvironment("MIMIR_PLANNER_BUFFER_REUSE", "1");
    setTestEnvironment("MIMIR_PLANNER_BUFFER_POISON", "1");
    const auto recycled = model->forwardPass(input, false);
    require(unrecycled.size() == recycled.size() &&
                std::memcmp(unrecycled.data(), recycled.data(), recycled.size() * sizeof(float)) ==
                    0,
            "inference recycling changed output");
    require(!model->forward_state.is_valid, "recycling revived backward state");
    std::cout << "VAE_MODE_LIFETIME_OK steps=1002 CPU\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
