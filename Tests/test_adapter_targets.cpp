#include "test_utils.hpp"
#include "Model.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "runtimes/HybridAttentionGeometry.hpp"
#include "Serialization/DebugJsonDump.hpp"
#include "Serialization/Onnx.hpp"
#include "Serialization/RawCheckpointReader.hpp"
#include "Serialization/RawCheckpointWriter.hpp"
#include "Serialization/SafeTensorsReader.hpp"
#include "Serialization/SafeTensorsWriter.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
void check(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
void same(const std::vector<float> &left, const std::vector<float> &right,
          const std::string &message, float tolerance = 0.f) {
    check(left.size() == right.size(), message + ": size");
    for (size_t i = 0; i < left.size(); ++i)
        check(std::isfinite(left[i]) && std::isfinite(right[i]) &&
                  std::abs(left[i] - right[i]) <= tolerance,
              message + ": element " + std::to_string(i));
}
std::vector<float> weights(const Model &model) {
    const auto &layer = model.getLayers().front();
    return {layer.getWeights(), layer.getWeights() + layer.getWeightsSize()};
}
std::vector<float> values(size_t count) {
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i)
        result[i] = .05f + .035f * float(int(i % 11) - 5);
    return result;
}

// Every operation uses its actual runtime metadata and parameter layout. In
// particular Conv1d has kernel_h != kernel_size; depthwise rows are input
// channels; GQA has fewer KV heads; CrossAttention has a distinct KV width.
void fixture(Model &model, const std::string &type) {
    model.setHasEncoder(false);
    model.setHasTokenizer(false);
    size_t count = 0;
    if (type == "Linear")
        count = 10;
    if (type == "Conv1d")
        count = 10;
    if (type == "Conv2d")
        count = 18;
    if (type == "DepthwiseConv2d")
        count = 10;
    if (type == "SelfAttention")
        count = 80;
    if (type == "MultiHeadAttention")
        count = 48;
    if (type == "CrossAttention")
        count = 60;
    model.push("fixture/projection", type, count);
    auto &layer = model.getMutableLayers().front();
    layer.inputs = {"__input__"};
    layer.output = "x";
    layer.use_bias = true;
    if (type == "Linear") {
        layer.in_features = 4;
        layer.out_features = 2;
    }
    if (type == "Conv1d") {
        layer.in_channels = layer.out_channels = 2;
        layer.kernel_size = 3;
        layer.kernel_h = 2;
        layer.kernel_w = 1;
        layer.input_height = 4;
        layer.input_width = 1;
    }
    if (type == "Conv2d" || type == "DepthwiseConv2d") {
        layer.in_channels = layer.out_channels = 2;
        layer.input_height = layer.input_width = 3;
        layer.kernel_size = 2;
        if (type == "DepthwiseConv2d")
            layer.out_channels = 5; // Legacy kernel ignores this field.
    }
    if (type == "Conv3d") {
        layer.in_channels = 2;
        layer.out_channels = 3;
        layer.input_spatial_shape = {2, 2, 2};
        layer.kernel_shape = {2, 1, 1};
    }
    if (type == "SelfAttention" || type == "MultiHeadAttention" || type == "CrossAttention") {
        layer.embed_dim = 4;
        layer.num_heads = 2;
        layer.head_dim = 2;
        layer.seq_len = 2;
        layer.causal = true;
        if (type == "MultiHeadAttention") {
            layer.num_kv_heads = 1;
            layer.rope_theta = 10000.f;
            layer.use_bias = false;
        }
        if (type == "CrossAttention") {
            layer.in_features = 3;
            layer.inputs = {"__input__", "context"};
        }
    }
    if (type == "GatedQueryAttention" || type == "GatedDeltaNet") {
        layer.embed_dim = 4;
        layer.num_heads = 2;
        layer.num_kv_heads = 1;
        layer.head_dim = 2;
        layer.out_features = 2;
        layer.seq_len = 2;
        layer.kernel_size = 2;
        layer.causal = true;
        layer.use_bias = false;
        layer.rope_theta = 10000.f;
        layer.partial_rotary_factor = 1.f;
        layer.params_count = RuntimeHybridAttention::geometry(layer).parameters;
    }
    model.allocateParams();
    const auto initial = values(layer.getWeightsSize());
    std::copy(initial.begin(), initial.end(), layer.getWeights());
}

std::vector<float> forward(Model &model, const std::string &type, bool training = false) {
    size_t count = 8;
    if (type == "Conv2d" || type == "DepthwiseConv2d")
        count = 18;
    if (type == "Conv3d")
        count = 16;
    if (type == "CrossAttention")
        return model.forwardPassNamed({{"__input__", values(count)}, {"context", values(6)}}, {},
                                      training);
    return model.forwardPass(values(count), training);
}

void geometryAndRoundtrip(const std::string &type, const std::string &variant,
                          const fs::path &folder) {
    Model model;
    fixture(model, type);
    const auto base = weights(model);
    const auto output = forward(model, type);
    model.createAdapters({{"type", variant}, {"rank", 2}, {"alpha", 1.5f}, {"seed", 92}});
    check(model.hasAdapters(), type + " did not create adapters");
    same(forward(model, type), output, type + " " + variant + " initial no-op", 5e-7f);
    if (type == "Conv1d")
        check(model.getAdapters()[0].cols == 4, "Conv1d ignored kernel_h");
    if (type == "DepthwiseConv2d")
        check(model.getAdapters()[0].rows == 2 && model.getAdapters()[0].cols == 4,
              "depthwise adapter geometry");
    if (type == "Conv3d")
        check(model.getAdapters()[0].rows == 3 && model.getAdapters()[0].cols == 4,
              "Conv3d adapter geometry");
    auto states = model.getAdapters();
    for (auto &adapter : states) {
        adapter.b = values(adapter.b.size());
        if (adapter.dora)
            for (auto &magnitude : adapter.magnitude)
                magnitude *= 1.1f;
    }
    model.clearAdapters();
    model.installAdapters(std::move(states));
    const auto adapted_output = forward(model, type);
    const auto adapted_weights = weights(model);
    check(adapted_weights != base, type + " edited adapter factors had no effect");
    std::vector<bool> changed(base.size(), false);
    for (const auto &adapter : model.getAdapters())
        for (size_t i = 0; i < adapter.base.size(); ++i) {
            changed[adapter.offset + i] = true;
            check(adapter.base[i] == base[adapter.offset + i], type + " base matrix changed");
        }
    for (size_t i = 0; i < base.size(); ++i)
        if (!changed[i])
            check(adapted_weights[i] == base[i], type + " changed bias or nonmatrix parameter");
    std::string error;
    const auto file = folder / (type + "-" + variant + ".safetensors");
    check(model.saveAdapter(file.string(), false, &error), type + " save: " + error);
    Model loaded;
    fixture(loaded, type);
    check(loaded.loadAdapter(file.string(), false, &error), type + " load: " + error);
    same(weights(loaded), adapted_weights, type + " loaded effective weights");
    same(forward(loaded, type), adapted_output, type + " loaded outputs");
    loaded.clearAdapters();
    same(weights(loaded), base, type + " unload base");
    same(forward(loaded, type), output, type + " unload output");

    if (type == "SelfAttention" || type == "MultiHeadAttention" || type == "GatedQueryAttention") {
        Model query;
        fixture(query, type);
        query.createAdapters(
            {{"type", variant}, {"rank", 1}, {"alpha", 1.f}, {"target_modules", {"q_proj"}}});
        check(query.getAdapters().size() == 1 && query.getAdapters()[0].component == "q_proj",
              type + " q_proj suffix did not target precisely one projection");
    }
}

void nativeLearning(const std::string &type, const std::string &variant) {
    Model model;
    fixture(model, type);
    const auto base = weights(model), baseline = forward(model, type);
    model.createAdapters({{"type", variant}, {"rank", 2}, {"alpha", 2.f}, {"seed", 18}});
    std::vector<float> target(baseline.size());
    for (size_t i = 0; i < target.size(); ++i)
        target[i] = .3f + .02f * float(i % 5);
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    optimizer.decay_strategy = LRDecayStrategy::NONE;
    for (int step = 0; step < 6; ++step) {
        model.zeroGradients();
        const auto output = forward(model, type, true);
        const float loss = model.computeLoss(output, target, "mse");
        check(std::isfinite(loss), type + " non-finite adapted native loss");
        model.backwardPass(model.computeLossGradient(output, target, "mse"));
        model.optimizerStep(optimizer, .05f);
    }
    const auto learned = forward(model, type);
    check(learned != baseline, type + " " + variant + " failed to learn through native backward");
    std::vector<bool> trained(base.size(), false);
    for (const auto &adapter : model.getAdapters())
        for (size_t i = 0; i < adapter.base.size(); ++i) {
            trained[adapter.offset + i] = true;
            check(adapter.base[i] == base[adapter.offset + i],
                  type + " training changed base matrix");
        }
    const auto final_weights = weights(model);
    for (size_t i = 0; i < base.size(); ++i)
        if (!trained[i])
            check(final_weights[i] == base[i],
                  type + " training changed bias/nonadapted parameter");
    model.clearAdapters();
    same(weights(model), base, type + " training/unload base");
}

void tiedCausalOwner(const std::string &variant, const fs::path &folder) {
    auto create = [] {
        json config{{"causal_arch_version", 2},
                    {"vocab_size", 512},
                    {"seq_len", 3},
                    {"d_model", 4},
                    {"num_heads", 1},
                    {"num_kv_heads", 1},
                    {"num_layers", 1},
                    {"mlp_hidden", 8},
                    {"latent_dim", 0},
                    {"reflection_steps", 0},
                    {"local_conv_kernel", 0},
                    {"tie_word_embeddings", true},
                    {"dtype", "float32"}};
        auto model = ModelArchitectures::create("causal_lm", config);
        model->allocateParams();
        model->initializeWeights("xavier", 109);
        return model;
    };
    auto model = create();
    const std::vector<int> ids{1, 2, 3}, targets{2, 3, 4}, mask{1, 1, 1};
    const auto original = model->forwardPass(ids, false);
    model->createAdapters({{"type", variant}});
    const auto &adapters = model->getAdapters();
    check(std::any_of(adapters.begin(), adapters.end(),
                      [](const auto &adapter) {
                          return adapter.layer_name == "causal_lm/token_embedding";
                      }),
          "tied default selection omitted embedding owner");
    check(
        std::none_of(adapters.begin(), adapters.end(),
                     [](const auto &adapter) { return adapter.layer_name == "causal_lm/lm_head"; }),
        "tied default selection adapted lm_head alias");
    same(model->forwardPass(ids, false), original, "tied " + variant + " initial no-op", 2e-6f);
    const auto initial_adapters = adapters;
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    optimizer.decay_strategy = LRDecayStrategy::NONE;
    Model::TrainStepRequest request;
    request.int_inputs = {{"__input__", &ids}, {"target_ids", &targets}, {"target_mask", &mask}};
    request.optimizer = &optimizer;
    request.learning_rate = .025f;
    request.mode = Model::TrainStepMode::Optimize;
    for (int step = 0; step < 3; ++step) {
        const auto result = model->trainStep(request);
        check(result && std::isfinite(result->loss), "tied native CE step failed");
    }
    bool updated = false;
    for (size_t i = 0; i < adapters.size(); ++i)
        updated = updated || adapters[i].b != initial_adapters[i].b ||
                  adapters[i].magnitude != initial_adapters[i].magnitude;
    check(updated, "tied native CE did not update factors");
    const auto trained = model->forwardPass(ids, false);
    check(trained != original, "tied adaptation did not change logits");
    const auto file = folder / ("tied-causal-" + variant + ".safetensors");
    std::string error;
    check(model->saveAdapter(file.string(), false, &error), "tied save: " + error);
    auto loaded = create();
    check(!loaded->getLayerByName("causal_lm/lm_head")->weight_block,
          "tied reload fixture unexpectedly established alias before its first forward");
    check(loaded->loadAdapter(file.string(), false, &error),
          "tied load before first forward: " + error);
    same(loaded->forwardPass(ids, false), trained, "tied adapter load logits");

    auto rejected = create();
    bool refused = false;
    try {
        rejected->createAdapters({{"type", variant}, {"target_modules", {"lm_head"}}});
    } catch (const std::exception &failure) {
        const std::string message = failure.what();
        refused = message.find("owner") != std::string::npos &&
                  message.find("causal_lm/token_embedding") != std::string::npos;
    }
    check(refused && !rejected->hasAdapters(), "explicit tied alias lacks owner guidance");
}

void throws(const std::function<void()> &operation, const std::string &message) {
    bool failed = false;
    try {
        operation();
    } catch (const std::exception &) {
        failed = true;
    }
    check(failed, message);
}
void invalidOptionsAndCheckpointGuards(const fs::path &folder) {
    for (const json &options : std::vector<json>{{{"rank", 0}},
                                                 {{"rank", -1}},
                                                 {{"rank", 1.5}},
                                                 {{"alpha", 0}},
                                                 {{"type", "other"}},
                                                 {{"target_modules", {"missing/projection"}}}}) {
        Model model;
        fixture(model, "Linear");
        const auto base = weights(model);
        throws([&] { model.createAdapters(options); }, "invalid adapter options were accepted");
        check(!model.hasAdapters(), "invalid creation attached adapter");
        same(weights(model), base, "invalid creation mutated base");
    }
    Model frozen;
    fixture(frozen, "Linear");
    frozen.modelConfig["frozen_layer_prefixes"] = {"fixture/"};
    throws([&] { frozen.createAdapters({{"target_modules", {"projection"}}}); },
           "frozen prefix accepted adapter");

    Model active;
    fixture(active, "Linear");
    active.createAdapters();
    const auto before = weights(active);
    throws([&] { active.allocateParams(); }, "allocate_params accepted active adapter");
    throws([&] { active.initializeWeights("xavier", 7); }, "init_weights accepted active adapter");
    using namespace Mimir::Serialization;
    SaveOptions save;
    LoadOptions load;
    DebugJsonOptions debug;
    std::string error;
    const auto file = (folder / "must-not-be-created").string();
    auto refused = [&](bool result, const std::string &label) {
        check(!result && error.find("adapter") != std::string::npos,
              label + " bypassed active adapter guard");
        check(!fs::exists(file), label + " created a checkpoint despite active adapter");
        same(weights(active), before, label + " changed active weights");
        check(active.hasAdapters(), label + " detached active adapters");
        error.clear();
    };
    refused(SafeTensorsWriter{}.save(active, file, save, &error), "direct SafeTensors save");
    refused(RawCheckpointWriter{}.save(active, file, save, &error), "direct RawFolder save");
    refused(DebugJsonDump{}.save(active, file, save, &error), "direct DebugJson save");
    refused(DebugJsonDump{}.save_enhanced(file, active, debug, &error),
            "direct enhanced DebugJson save");
    refused(save_onnx(active, file, save, &error), "direct ONNX save");
    refused(SafeTensorsReader{}.load(active, file, load, &error), "direct SafeTensors load");
    refused(RawCheckpointReader{}.load(active, file, load, &error), "direct RawFolder load");
    refused(load_onnx(active, file, load, &error), "direct ONNX load");
}
} // namespace

int main() {
    for (const char *runtime : {"MIMIR_DISABLE_CUDA", "MIMIR_DISABLE_ROCM", "MIMIR_DISABLE_OPENCL",
                                "MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_TPU"})
        setTestEnvironment(runtime, "1");
    setTestEnvironment("OMP_NUM_THREADS", "1");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
    const auto folder =
        fs::temp_directory_path() /
        ("mimir-adapter-targets-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{folder};
    try {
        fs::create_directories(folder);
        for (const std::string variant : {"lora", "dora"}) {
            for (const std::string type :
                 {"Conv1d", "Conv2d", "DepthwiseConv2d", "Conv3d", "SelfAttention",
                  "MultiHeadAttention", "CrossAttention", "GatedQueryAttention", "GatedDeltaNet"})
                geometryAndRoundtrip(type, variant, folder);
            nativeLearning("Conv2d", variant);
            nativeLearning("MultiHeadAttention", variant);
            tiedCausalOwner(variant, folder);
        }
        invalidOptionsAndCheckpointGuards(folder);
        std::cout
            << "ADAPTER_TARGETS_OK: convolution, attention/GQA/hybrid geometry, native learning, "
               "frozen parameters, SafeTensors and direct checkpoint guards\n";
        return 0;
    } catch (const std::exception &failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
