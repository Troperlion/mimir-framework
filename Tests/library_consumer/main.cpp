#include <mimir/Model.hpp>
#include <mimir/FrameworkLog.hpp>
#include <mimir/Serialization/Serialization.hpp>
#include <mimir/scriptings/Lua/luaScripting/LuaScripting.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
void close(float actual, float expected) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-5f)
        throw std::runtime_error("External Mimir model differs from its scalar reference");
}

void build(Model &model) {
    model.setModelName("external-library-consumer");
    model.setHasTokenizer(false);
    model.setHasEncoder(false);
    model.modelConfig = {{"type", "library-test"}, {"input_dim", 2}, {"output_dim", 1}};
    model.push("projection", "Linear", 3);
    auto &layer = model.getMutableLayers().back();
    layer.inputs = {"__input__"};
    layer.output = "x";
    layer.in_features = 2;
    layer.out_features = 1;
    layer.use_bias = true;
    model.allocateParams();
    const float weights[] = {2.f, -1.f, .5f};
    std::copy(std::begin(weights), std::end(weights), layer.getWeights());
}

struct TemporaryDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("mimir-library-model-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
} // namespace

int main() {
    try {
        {
            std::ostringstream sink;
            struct DetachLog {
                ~DetachLog() { framework_log_set_stream(nullptr); }
            } detach;
            framework_log_set_stream(&sink, false);
            framework_log_write("visible", 7);
            framework_log_write_file_only("details", 7);
            if (sink.str() != "visible")
                throw std::runtime_error("External logger did not respect file-only filtering");
            framework_log_set_stream(nullptr);
            framework_log_write("detached", 8);
            if (sink.str() != "visible")
                throw std::runtime_error("External logger kept its detached stream");
        }
        Model model;
        build(model);
        const std::vector<float> input = {3.f, 4.f};
        model.zeroGradients();
        const auto output = model.forwardPass(input, true);
        if (output.size() != 1)
            throw std::runtime_error("Wrong external model output shape");
        close(output[0], 2.5f); // 2*3 - 1*4 + .5

        model.backwardPass(std::vector<float>{output[0] - 1.f});
        const auto &layer = model.getLayers().front();
        if (layer.grad_weights.size() != 3)
            throw std::runtime_error("Wrong external model gradient shape");
        close(layer.grad_weights[0], 4.5f);
        close(layer.grad_weights[1], 6.f);
        close(layer.grad_weights[2], 1.5f);

        Optimizer optimizer;
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
        model.optimizerStep(optimizer, .01f);
        if (optimizer.step != 1)
            throw std::runtime_error("External optimizer did not advance exactly once");
        close(layer.getWeights()[0], 1.99f);
        close(layer.getWeights()[1], -1.01f);
        close(layer.getWeights()[2], .49f);
        const float trained = model.forwardPass(input, false).at(0);
        close(trained, 2.42f);

        TemporaryDirectory directory;
        const auto checkpoint = directory.path / "model.safetensors";
        namespace serialization = Mimir::Serialization;
        serialization::SaveOptions save;
        save.save_tokenizer = save.save_encoder = save.include_git_info = false;
        std::string error;
        if (!serialization::save_checkpoint(model, checkpoint.string(), save, &error))
            throw std::runtime_error("External checkpoint save failed: " + error);
        Model restored;
        build(restored);
        serialization::LoadOptions load;
        load.load_tokenizer = load.load_encoder = false;
        if (!serialization::load_checkpoint(restored, checkpoint.string(), load, &error))
            throw std::runtime_error("External checkpoint load failed: " + error);
        close(restored.forwardPass(input, false).at(0), trained);
        std::cout << "MIMIR_LIBRARY_CONSUMER_OK forward gradients Adam safetensors logger\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
