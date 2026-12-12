#include "test_utils.hpp"
#include "Model.hpp"
#include "Adapters/LowRankAdapter.hpp"
#include "Models/Registry/ModelArchitectures.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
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
std::vector<float> weights(const Layer &layer) {
    return {layer.getWeights(), layer.getWeights() + layer.getWeightsSize()};
}
void fixture(Model &model, bool zero_projection = false) {
    model.setHasEncoder(false);
    model.setHasTokenizer(false);
    model.push("fixture/projection", "Linear", 6);
    model.push("fixture/head", "Linear", 6);
    auto &layers = model.getMutableLayers();
    for (size_t i = 0; i < layers.size(); ++i) {
        layers[i].inputs = {i == 0 ? "__input__" : "hidden"};
        layers[i].output = i == 0 ? "hidden" : "x";
        layers[i].in_features = layers[i].out_features = 2;
        layers[i].use_bias = true;
    }
    model.allocateParams();
    const std::vector<float> projection = zero_projection
                                              ? std::vector<float>{0, 0, 0, 0, .1f, -.05f}
                                              : std::vector<float>{.5f, -.2f, .3f, .4f, .1f, -.05f};
    const std::vector<float> head{1, 0, 0, 1, .2f, -.1f};
    std::copy(projection.begin(), projection.end(), layers[0].getWeights());
    std::copy(head.begin(), head.end(), layers[1].getWeights());
}
json options(const std::string &type) {
    return {{"type", type},
            {"rank", 2},
            {"alpha", 2.f},
            {"seed", 73},
            {"target_modules", {"fixture/projection"}}};
}
const std::vector<float> input{1, 0, 0, 1, -1, 0, 0, -1};
const std::vector<float> target{1.5f, -.35f, -.1f, .75f, -.9f, .05f, .7f, -1.05f};
Optimizer adam() {
    Optimizer opt;
    opt.type = OptimizerType::ADAMW;
    opt.decay_strategy = LRDecayStrategy::NONE;
    opt.weight_decay = .01f;
    return opt;
}
float step(Model &model, Optimizer &optimizer) {
    model.zeroGradients();
    const auto prediction = model.forwardPass(input, true);
    const float loss = model.computeLoss(prediction, target, "mse");
    model.backwardPass(model.computeLossGradient(prediction, target, "mse"));
    model.optimizerStep(optimizer, .025f);
    return loss;
}

// Numerical derivatives exercise the adapter equations independently of the
// model graph, including both factors after B has become nonzero.
void finiteDifferences(bool dora, bool transposed = false) {
    Mimir::Adapters::LowRankAdapter adapter;
    adapter.layer_name = "finite_difference";
    adapter.component = "weight";
    adapter.offset = 1;
    adapter.rows = 2;
    adapter.cols = 3;
    adapter.rank = 2;
    adapter.alpha = 1.3f;
    adapter.dora = dora;
    adapter.transposed = transposed;
    adapter.base = {.7f, -.2f, .4f, -.3f, .8f, .2f};
    adapter.a = {.2f, -.5f, .3f, .4f, .1f, -.2f};
    adapter.b = {.3f, -.1f, -.2f, .5f};
    if (dora)
        adapter.magnitude = {.9f, 1.1f};
    const std::vector<float> dense_gradient{91, .2f, -.3f, .7f, -.1f, .8f, .4f, 92};
    adapter.differentiate(dense_gradient.data());
    const auto grad_a = adapter.grad_a, grad_b = adapter.grad_b;
    const auto grad_magnitude = adapter.grad_magnitude;
    auto objective = [&]() {
        std::vector<float> packed(8, -17.f);
        adapter.compose(packed.data());
        check(packed.front() == -17.f && packed.back() == -17.f,
              "adapter composition overwrote adjacent parameters");
        double result = 0;
        for (size_t i = 1; i < 7; ++i)
            result += double(packed[i]) * dense_gradient[i];
        return result;
    };
    auto differentiate = [&](std::vector<float> &values, const std::vector<float> &gradients,
                             const std::string &name) {
        check(values.size() == gradients.size(), name + " gradient shape");
        constexpr float epsilon = .001f;
        for (size_t i = 0; i < values.size(); ++i) {
            const float original = values[i];
            values[i] = original + epsilon;
            const double plus = objective();
            values[i] = original - epsilon;
            const double minus = objective();
            values[i] = original;
            const double numerical = (plus - minus) / (2 * epsilon);
            check(std::isfinite(gradients[i]) && std::abs(numerical - gradients[i]) < .00025,
                  std::string(dora ? "DoRA " : "LoRA ") + name + " derivative at " +
                      std::to_string(i));
        }
    };
    differentiate(adapter.a, grad_a, "A");
    differentiate(adapter.b, grad_b, "B");
    if (dora)
        differentiate(adapter.magnitude, grad_magnitude, "magnitude");
}

void creationTrainingAndUnload(const std::string &type) {
    // Both ordinary weights and all-zero DoRA direction rows start as no-ops.
    for (bool zero : {false, true}) {
        Model model;
        fixture(model, zero);
        const auto expected = model.forwardPass(input, false);
        const auto original = weights(model.getLayers()[0]);
        model.createAdapters(options(type));
        check(model.hasAdapters() && model.getAdapters().size() == 1, "adapter creation count");
        same(model.forwardPass(input, false), expected, type + " initial no-op", 2e-7f);
        same(weights(model.getLayers()[0]), original, type + " initial weight no-op", 2e-7f);
        model.clearAdapters();
        check(!model.hasAdapters(), "unload did not detach adapter");
        same(weights(model.getLayers()[0]), original, type + " unload restores base");
    }
    Model model;
    fixture(model);
    const auto projection = weights(model.getLayers()[0]);
    const auto head = weights(model.getLayers()[1]);
    const auto before = model.forwardPass(input, false);
    model.createAdapters(options(type));
    auto optimizer = adam();
    const float initial = step(model, optimizer);
    float loss = initial;
    for (int i = 0; i < 159; ++i)
        loss = step(model, optimizer);
    check(loss < initial * .05f, type + " did not learn the regression objective");
    same(weights(model.getLayers()[1]), head, type + " mutated unselected base layer");
    const auto &adapted = model.getAdapters()[0];
    same(adapted.base, {projection.begin(), projection.begin() + 4}, type + " mutated base copy");
    check(model.getLayers()[0].getWeights()[4] == projection[4] &&
              model.getLayers()[0].getWeights()[5] == projection[5],
          type + " mutated frozen bias");
    const auto learned = model.forwardPass(input, false);
    check(learned != before, type + " did not change model output");
    model.clearAdapters(true);
    check(!model.hasAdapters(), "merge did not detach adapter");
    same(model.forwardPass(input, false), learned, type + " merge changed output");
    check(weights(model.getLayers()[0]) != projection, "merge failed to retain effective weights");

    Model restore;
    fixture(restore);
    restore.createAdapters(options(type));
    auto restore_optimizer = adam();
    for (int i = 0; i < 4; ++i)
        step(restore, restore_optimizer);
    restore.clearAdapters(false);
    same(restore.forwardPass(input, false), before, type + " unload after training changed base");
}

void corruptHeader(const fs::path &source, const fs::path &destination) {
    std::ifstream in(source, std::ios::binary);
    uint64_t header_size = 0;
    in.read(reinterpret_cast<char *>(&header_size), 8);
    check(in && header_size < 1024 * 1024, "invalid test adapter header");
    std::string text(header_size, ' ');
    in.read(text.data(), text.size());
    json header = json::parse(text);
    bool changed = false;
    for (auto &item : header.items())
        if (item.key() != "__metadata__") {
            item.value()["shape"] = {1234567};
            changed = true;
            break;
        }
    check(changed, "adapter has no SafeTensors payload");
    std::vector<char> payload((std::istreambuf_iterator<char>(in)), {});
    text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');
    header_size = text.size();
    std::ofstream out(destination, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header_size), 8);
    out.write(text.data(), text.size());
    out.write(payload.data(), payload.size());
}
std::vector<fs::path> additionalCorruptions(const fs::path &source, const fs::path &folder,
                                            const std::string &type) {
    std::ifstream in(source, std::ios::binary);
    uint64_t header_size = 0;
    in.read(reinterpret_cast<char *>(&header_size), 8);
    std::string text(header_size, ' ');
    in.read(text.data(), text.size());
    const json header = json::parse(text);
    const std::vector<char> payload((std::istreambuf_iterator<char>(in)), {});
    std::vector<std::string> tensors;
    for (const auto &item : header.items())
        if (item.key() != "__metadata__")
            tensors.push_back(item.key());
    check(tensors.size() >= 2 && !payload.empty(), "adapter corruption fixture lacks tensors");
    auto write = [&](const std::string &name, std::string encoded, const std::vector<char> &data) {
        const auto path = folder / (type + "-" + name + ".safetensors");
        encoded.resize((encoded.size() + 7) / 8 * 8, ' ');
        const uint64_t size = encoded.size();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&size), 8);
        out.write(encoded.data(), encoded.size());
        out.write(data.data(), data.size());
        return path;
    };
    std::vector<fs::path> result;
    auto flipped = payload;
    bool changed = false;
    for (const auto &name : tensors)
        if (header[name]["dtype"] == "F32") {
            const auto offset = header[name]["data_offsets"][0].get<size_t>();
            check(offset < flipped.size(), "invalid bit flip offset");
            // Change only a mantissa bit in canonical little-endian F32. The
            // resulting value stays finite, so this specifically tests SHA-256.
            flipped[offset] = static_cast<char>(static_cast<unsigned char>(flipped[offset]) ^ 1u);
            changed = true;
            break;
        }
    check(changed, "adapter has no F32 tensor for checksum corruption");
    result.push_back(write("checksum", header.dump(), flipped));
    auto trailing = payload;
    trailing.push_back('\0');
    result.push_back(write("trailing", header.dump(), trailing));
    auto overlap = header;
    overlap[tensors[1]]["data_offsets"] = overlap[tensors[0]]["data_offsets"];
    result.push_back(write("overlap", overlap.dump(), payload));
    auto duplicate = header.dump();
    duplicate.pop_back();
    duplicate += "," + json(tensors[0]).dump() + ":" + header[tensors[0]].dump() + "}";
    result.push_back(write("duplicate", duplicate, payload));
    return result;
}
void serializationAndResume(const std::string &type, const fs::path &folder) {
    Model model;
    fixture(model);
    model.createAdapters(options(type));
    model.setSerializedOptimizer(adam());
    for (int i = 0; i < 5; ++i)
        step(model, *model.getMutableSerializedOptimizer());
    const auto expected = model.forwardPass(input, false);
    const auto snapshot = model.optimizerSnapshot(*model.getSerializedOptimizer());
    check(!snapshot.m.empty() && snapshot.m.size() == snapshot.v.size(),
          "adapter AdamW moments absent");
    const auto file = folder / (type + ".safetensors");
    std::string error;
    check(model.saveAdapter(file.string(), true, &error), "save adapter: " + error);
    Model loaded;
    fixture(loaded);
    check(loaded.loadAdapter(file.string(), true, &error), "load adapter: " + error);
    check(loaded.hasAdapters(), "load did not attach adapters");
    same(loaded.forwardPass(input, false), expected, type + " load changed output");
    check(loaded.getSerializedOptimizer(), "load lost serialized AdamW");
    const auto resumed = loaded.optimizerSnapshot(*loaded.getSerializedOptimizer());
    check(resumed.step == snapshot.step && resumed.m == snapshot.m && resumed.v == snapshot.v,
          "load changed adapter optimizer moments");
    for (int i = 0; i < 3; ++i) {
        step(model, *model.getMutableSerializedOptimizer());
        step(loaded, *loaded.getMutableSerializedOptimizer());
        same(loaded.forwardPass(input, false), model.forwardPass(input, false),
             type + " AdamW continuation differs");
    }
    const auto continuation = model.optimizerSnapshot(*model.getSerializedOptimizer());
    const auto loaded_continuation = loaded.optimizerSnapshot(*loaded.getSerializedOptimizer());
    check(continuation.m == loaded_continuation.m && continuation.v == loaded_continuation.v,
          "resumed adapter moments diverged");

    // Standalone inference adapters should not depend on optimizer state.
    const auto inference = folder / (type + "-inference.safetensors");
    check(model.saveAdapter(inference.string(), false, &error), "save inference adapter: " + error);
    Model inference_model;
    fixture(inference_model);
    check(inference_model.loadAdapter(inference.string(), false, &error),
          "load inference adapter: " + error);
    same(inference_model.forwardPass(input, false), model.forwardPass(input, false),
         "inference adapter roundtrip");

    Model mismatched;
    fixture(mismatched);
    mismatched.getMutableLayers()[0].getWeights()[0] += .125f;
    const auto wrong_output = mismatched.forwardPass(input, false);
    const auto wrong_weights = weights(mismatched.getLayers()[0]);
    check(!mismatched.loadAdapter(file.string(), true, &error),
          "adapter accepted incompatible base weights");
    check(!mismatched.hasAdapters(), "failed load left an active adapter");
    same(weights(mismatched.getLayers()[0]), wrong_weights, "failed base check mutated model");
    same(mismatched.forwardPass(input, false), wrong_output, "failed base check changed output");

    const auto truncated = folder / (type + "-truncated.safetensors");
    fs::copy_file(file, truncated);
    fs::resize_file(truncated, fs::file_size(truncated) - 1);
    const auto invalid = folder / (type + "-invalid.safetensors");
    corruptHeader(file, invalid);
    auto corruptions = additionalCorruptions(file, folder, type);
    corruptions.push_back(truncated);
    corruptions.push_back(invalid);
    for (const auto &bad : corruptions) {
        Model untouched;
        fixture(untouched);
        const auto base = weights(untouched.getLayers()[0]);
        const auto baseline = untouched.forwardPass(input, false);
        check(!untouched.loadAdapter(bad.string(), true, &error),
              "adapter accepted malformed SafeTensors: " + bad.filename().string());
        check(!untouched.hasAdapters() && !untouched.getSerializedOptimizer(),
              "failed load installed adapter state");
        same(weights(untouched.getLayers()[0]), base, "malformed adapter mutated base");
        same(untouched.forwardPass(input, false), baseline, "malformed adapter changed output");
    }
}

void registeredCausalModel() {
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
                {"tie_word_embeddings", false},
                {"dtype", "float32"}};
    auto model = ModelArchitectures::create("causal_lm", config);
    model->allocateParams();
    model->initializeWeights("xavier", 109);
    const auto embedding = weights(*model->getLayerByName("causal_lm/token_embedding"));
    const std::vector<int> ids{1, 2, 3}, targets{2, 3, 4}, mask{1, 1, 1};
    const auto original = model->forwardPass(ids, false);
    model->createAdapters({{"type", "lora"},
                           {"rank", 2},
                           {"alpha", 2},
                           {"target_modules", {"lm_head"}},
                           {"seed", 79}});
    same(model->forwardPass(ids, false), original, "registered causal initial LoRA no-op");
    auto optimizer = adam();
    Model::TrainStepRequest request;
    request.int_inputs = {{"__input__", &ids}, {"target_ids", &targets}, {"target_mask", &mask}};
    request.optimizer = &optimizer;
    request.learning_rate = .04f;
    request.mode = Model::TrainStepMode::Optimize;
    float first = 0, last = 0;
    for (int i = 0; i < 35; ++i) {
        const auto result = model->trainStep(request);
        check(result && std::isfinite(result->loss), "registered causal LoRA native training");
        if (i == 0)
            first = result->loss;
        last = result->loss;
    }
    check(last < first * .8f, "registered causal LoRA did not lower cross entropy");
    same(weights(*model->getLayerByName("causal_lm/token_embedding")), embedding,
         "registered causal LoRA mutated frozen token embeddings");
    model->clearAdapters();
    same(model->forwardPass(ids, false), original,
         "registered causal adapter unload changed base logits");
}
}

int main() {
    setTestEnvironment("MIMIR_DISABLE_CUDA", "1");
    setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
    setTestEnvironment("MIMIR_DISABLE_OPENCL", "1");
    setTestEnvironment("MIMIR_DISABLE_VULKAN", "1");
    setTestEnvironment("MIMIR_DISABLE_TPU", "1");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
    const auto folder =
        fs::temp_directory_path() /
        ("mimir-adapters-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{folder};
    try {
        fs::create_directories(folder);
        for (bool transposed : {false, true}) {
            finiteDifferences(false, transposed);
            finiteDifferences(true, transposed);
        }
        for (const std::string type : {"lora", "dora"}) {
            creationTrainingAndUnload(type);
            serializationAndResume(type, folder);
        }
        registeredCausalModel();
        std::cout
            << "LOW_RANK_ADAPTERS_OK: LoRA/DoRA finite differences, native learning, "
               "frozen bases, merge/unload, SafeTensors, atomic failures and exact AdamW resume\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
