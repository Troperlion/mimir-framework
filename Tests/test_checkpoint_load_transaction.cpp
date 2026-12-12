#include "test_utils.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"
#include "Serialization/RawCheckpointReader.hpp"
#include "Serialization/SafeTensorsReader.hpp"
#include "Serialization/CheckpointState.hpp"
#include <chrono>
#include <fstream>
#include <iterator>
#include <limits>

using namespace Mimir::Serialization;
namespace {
json readJson(const fs::path &path) {
    std::ifstream file(path);
    json value;
    file >> value;
    return value;
}
void putJson(const fs::path &path, const json &value) {
    std::ofstream file(path);
    file << value;
}
std::string bytes(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}
void putBytes(const fs::path &path, const std::string &value) {
    std::ofstream file(path, std::ios::binary);
    file.write(value.data(), value.size());
}
std::shared_ptr<Model> build(unsigned seed) {
    auto model = ModelArchitectures::create("basic_mlp", {{"input_dim", 3},
                                                          {"hidden_dim", 5},
                                                          {"output_dim", 2},
                                                          {"hidden_layers", 2},
                                                          {"dropout", 0.}});
    model->allocateParams();
    model->initializeWeights("xavier", seed);
    Tokenizer tokenizer(128);
    tokenizer.ensureVocabFromText(seed == 101 ? "source tokens" : "destination tokens");
    model->setTokenizer(tokenizer);
    ConditioningEncoder encoder(4, 0);
    encoder.ensureVocabSize(8, seed);
    encoder.ensureSpecialEmbeddings(seed);
    model->setEncoder(encoder);
    Optimizer opt;
    opt.beta1 = .83f;
    opt.initial_lr = .02f;
    model->setSerializedOptimizer(opt);
    for (auto &layer : model->getMutableLayers())
        if (layer.weight_block)
            layer.grad_weights.assign(layer.weight_block->getSize(), .1f);
    model->optimizerStep(*model->getMutableSerializedOptimizer(), .02f);
    model->modelConfig["sentinel"] = seed;
    model->modelConfig["training_state"] = {{"global_step", 1}, {"cursor", seed}};
    model->setModelName("model_" + std::to_string(seed));
    return model;
}
struct Snapshot {
    json config, tokenizer, encoder;
    std::string name, dtype;
    bool has_tokenizer, has_encoder;
    std::vector<std::vector<float>> weights, gradients;
    std::vector<const float *> pointers;
    std::optional<Optimizer> optimizer;
    explicit Snapshot(const Model &model)
        : config(model.modelConfig), tokenizer(model.getTokenizer().to_json()),
          encoder(model.getEncoder().to_json()), name(model.getModelName()),
          dtype(model.getDefaultDType()), has_tokenizer(model.getHasTokenizer()),
          has_encoder(model.getHasEncoder()) {
        encoder["token_embeddings"] = model.getEncoder().token_embeddings;
        if (model.getSerializedOptimizer())
            optimizer = *model.getSerializedOptimizer();
        for (const auto &layer : model.getLayers()) {
            gradients.push_back(layer.grad_weights);
            if (layer.weight_block) {
                const auto *values = layer.weight_block->getData();
                weights.emplace_back(values, values + layer.weight_block->getSize());
                pointers.push_back(values);
            } else {
                weights.emplace_back();
                pointers.push_back(nullptr);
            }
        }
    }
    bool unchanged(const Model &model) const {
        if (config != model.modelConfig || tokenizer != model.getTokenizer().to_json() ||
            name != model.getModelName() || dtype != model.getDefaultDType() ||
            has_tokenizer != model.getHasTokenizer() || has_encoder != model.getHasEncoder() ||
            weights.size() != model.getLayers().size())
            return false;
        auto current = model.getEncoder().to_json();
        current["token_embeddings"] = model.getEncoder().token_embeddings;
        if (current != encoder)
            return false;
        if (bool(optimizer) != (model.getSerializedOptimizer() != nullptr))
            return false;
        if (optimizer) {
            const auto &actual = *model.getSerializedOptimizer();
            if (optimizer_metadata(*optimizer) != optimizer_metadata(actual) ||
                optimizer->m != actual.m || optimizer->v != actual.v ||
                optimizer->mv_by_param_ptr.size() != actual.mv_by_param_ptr.size())
                return false;
            for (const auto &entry : optimizer->mv_by_param_ptr) {
                const auto found = actual.mv_by_param_ptr.find(entry.first);
                if (found == actual.mv_by_param_ptr.end() || found->second.m != entry.second.m ||
                    found->second.v != entry.second.v)
                    return false;
            }
        }
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto &layer = model.getLayers()[i];
            if (layer.grad_weights != gradients[i])
                return false;
            const auto *data = layer.weight_block ? layer.weight_block->getData() : nullptr;
            if (data != pointers[i] ||
                (data &&
                 std::vector<float>(data, data + layer.weight_block->getSize()) != weights[i]))
                return false;
        }
        return true;
    }
};
void removeSafeTensor(const fs::path &source, const fs::path &target, const std::string &name) {
    std::ifstream in(source, std::ios::binary);
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&count), 8);
    std::string encoded(count, ' ');
    in.read(encoded.data(), count);
    auto header = json::parse(encoded);
    const std::string payload{std::istreambuf_iterator<char>(in), {}};
    header.erase(name);
    std::string replacement;
    for (auto &entry : header.items()) {
        if (entry.key() == "__metadata__")
            continue;
        auto &tensor = entry.value();
        const size_t start = tensor["data_offsets"][0], end = tensor["data_offsets"][1];
        const size_t begin = replacement.size();
        replacement.append(payload, start, end - start);
        tensor["data_offsets"] = {begin, replacement.size()};
    }
    encoded = header.dump();
    encoded.resize((encoded.size() + 7) / 8 * 8, ' ');
    count = encoded.size();
    std::ofstream out(target, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&count), 8);
    out.write(encoded.data(), encoded.size());
    out.write(replacement.data(), replacement.size());
}
}
int main() {
    setTestEnvironment("MIMIR_DISABLE_VULKAN", "1");
    setTestEnvironment("MIMIR_DISABLE_OPENCL", "1");
    setTestEnvironment("MIMIR_DISABLE_CUDA", "1");
    setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
    const auto root = fs::temp_directory_path() /
                      ("mimir-load-transaction-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{root};
    auto source = build(101);
    SaveOptions save;
    save.format = CheckpointFormat::RawFolder;
    save.save_optimizer = true;
    save.include_git_info = false;
    std::string error;
    const auto raw = root / "raw";
    TASSERT_TRUE(save_checkpoint(*source, raw.string(), save, &error));
    LoadOptions load;
    load.format = CheckpointFormat::RawFolder;
    load.load_optimizer = true;
    auto manifest = readJson(raw / "manifest.json");
    const auto original_manifest = manifest;
    const auto first = manifest["tensor_index"][0], last = manifest["tensor_index"][3];
    auto verifyFailure = [&]() {
        auto target = build(202);
        target->setDefaultDType("float16");
        const std::vector<float> input{.1f, .2f, .3f};
        const auto expected = target->forwardPass(input, false);
        Snapshot before(*target);
        RawCheckpointReader reader;
        error.clear();
        const bool result = reader.load(*target, raw.string(), load, &error);
        if (result || !before.unchanged(*target) || error.empty()) {
            std::cerr << "Failure transaction: result=" << result
                      << " unchanged=" << before.unchanged(*target) << " error=" << error << '\n';
            return false;
        }
        return target->forwardPass(input, false) == expected;
    };
    // Manifest completeness is independent of the integrity of remaining tensors.
    manifest["tensor_index"].erase(manifest["tensor_index"].begin());
    putJson(raw / "manifest.json", manifest);
    TASSERT_TRUE(verifyFailure());
    putJson(raw / "manifest.json", original_manifest);
    // Reject duplicate names and metadata whose name differs from the index.
    manifest = original_manifest;
    manifest["tensor_index"].push_back(first);
    putJson(raw / "manifest.json", manifest);
    TASSERT_TRUE(verifyFailure());
    putJson(raw / "manifest.json", original_manifest);
    const fs::path tensor_metadata = raw / first["json_file"].get<std::string>();
    const auto metadata = readJson(tensor_metadata);
    auto bad = metadata;
    bad["name"] = "wrong";
    putJson(tensor_metadata, bad);
    TASSERT_TRUE(verifyFailure());
    bad = metadata;
    bad["byte_size"] = 0;
    putJson(tensor_metadata, bad);
    TASSERT_TRUE(verifyFailure());
    bad = metadata;
    bad["shape"] = {std::numeric_limits<size_t>::max(), size_t{2}};
    putJson(tensor_metadata, bad);
    TASSERT_TRUE(verifyFailure());
    putJson(tensor_metadata, metadata);
    const fs::path first_binary = raw / first["bin_file"].get<std::string>();
    const auto original_bytes = bytes(first_binary);
    putBytes(first_binary, original_bytes.substr(1));
    TASSERT_TRUE(verifyFailure());
    putBytes(first_binary, original_bytes);
    const fs::path late_binary = raw / last["bin_file"].get<std::string>();
    const auto late_bytes = bytes(late_binary);
    auto damaged = late_bytes;
    damaged[0] ^= 1;
    putBytes(late_binary, damaged);
    TASSERT_TRUE(verifyFailure());
    putBytes(late_binary, late_bytes);
    // A late optimizer error must restore assets/config/moments as well as weights.
    const auto training = readJson(raw / "model/training.json");
    bad = training;
    bad["state_dtype"] = "F16";
    putJson(raw / "model/training.json", bad);
    TASSERT_TRUE(verifyFailure());
    putJson(raw / "model/training.json", training);
    // Constructing an empty graph during a failed load must also be rolled back.
    Model empty;
    empty.setHasTokenizer(false);
    empty.setHasEncoder(false);
    const Snapshot empty_before(empty);
    putBytes(late_binary, damaged);
    TASSERT_TRUE(!load_checkpoint(empty, raw.string(), load, &error));
    TASSERT_TRUE(empty_before.unchanged(empty));
    TASSERT_TRUE(empty.layer_weight_blocks.empty());
    putBytes(late_binary, late_bytes);
    auto target = build(202);
    TASSERT_TRUE(load_checkpoint(*target, raw.string(), load, &error));
    TASSERT_TRUE(target->modelConfig["sentinel"] == 101 &&
                 target->getTokenizer().to_json() == source->getTokenizer().to_json());
    // Metadata-only imports must retain the caller's numerical and auxiliary state.
    target = build(202);
    const Snapshot metadata_before(*target);
    const auto architecture = readJson(raw / "model/architecture.json");
    bad = architecture;
    bad["model_config"]["dtype"] = "invalid";
    putJson(raw / "model/architecture.json", bad);
    auto metadata_options = load;
    metadata_options.metadata_only = true;
    TASSERT_TRUE(!load_checkpoint(*target, raw.string(), metadata_options, &error));
    TASSERT_TRUE(metadata_before.unchanged(*target));
    putJson(raw / "model/architecture.json", architecture);
    TASSERT_TRUE(load_checkpoint(*target, raw.string(), metadata_options, &error));
    TASSERT_TRUE(target->modelConfig["sentinel"] == 101 &&
                 target->getTokenizer().to_json() == metadata_before.tokenizer);
    for (size_t i = 0; i < target->getLayers().size(); ++i)
        if (target->getLayers()[i].weight_block) {
            const auto *p = target->getLayers()[i].weight_block->getData();
            TASSERT_TRUE(p == metadata_before.pointers[i]);
            TASSERT_TRUE(
                std::vector<float>(p, p + target->getLayers()[i].weight_block->getSize()) ==
                metadata_before.weights[i]);
        }
#if defined(__linux__)
    // The journal traverses mapped weights in bounded windows without changing
    // borrowed parameter addresses or their next deterministic forward result.
    setTestEnvironment("MIMIR_TENSOR_STREAMING", "1");
    setTestEnvironment("MIMIR_TENSOR_STREAM_THRESHOLD_BYTES", "1");
    setTestEnvironment("MIMIR_TENSOR_STREAM_WINDOW_BYTES", "4096");
    setTestEnvironment("MIMIR_TENSOR_STREAM_DIR", root.c_str());
    target = build(202);
    bool mapped = false;
    for (const auto &layer : target->getLayers())
        mapped |= layer.weight_block && layer.weight_block->isStreamed();
    TASSERT_TRUE(mapped);
    const std::vector<float> streamed_input{.1f, .2f, .3f};
    const auto streamed_forward = target->forwardPass(streamed_input, false);
    const Snapshot streamed_before(*target);
    putBytes(late_binary, damaged);
    TASSERT_TRUE(!load_checkpoint(*target, raw.string(), load, &error));
    TASSERT_TRUE(streamed_before.unchanged(*target));
    TASSERT_TRUE(target->forwardPass(streamed_input, false) == streamed_forward);
    putBytes(late_binary, late_bytes);
    unsetTestEnvironment("MIMIR_TENSOR_STREAM_THRESHOLD_BYTES");
    unsetTestEnvironment("MIMIR_TENSOR_STREAM_WINDOW_BYTES");
    unsetTestEnvironment("MIMIR_TENSOR_STREAM_DIR");
#endif
    // Canonical shared weights are intentionally stored only once.
    Model shared;
    shared.setHasEncoder(false);
    shared.setHasTokenizer(false);
    shared.push("base", "Constant", 3);
    shared.push("alias", "Constant", 3);
    shared.getMutableLayers()[1].shared_weights_from = "base";
    shared.allocateParams();
    for (auto &layer : shared.getMutableLayers())
        if (layer.weight_block)
            std::fill_n(layer.weight_block->getData(), 3, .25f);
    SaveOptions shared_save;
    shared_save.format = CheckpointFormat::RawFolder;
    shared_save.include_git_info = false;
    TASSERT_TRUE(save_checkpoint(shared, (root / "shared").string(), shared_save, &error));
    auto shared_load = load;
    shared_load.load_optimizer = false;
    TASSERT_TRUE(load_checkpoint(shared, (root / "shared").string(), shared_load, &error));
    // SafeTensors validates auxiliary assets after weights; exercise that exact failure.
    save.format = CheckpointFormat::SafeTensors;
    const auto safe = root / "source.safetensors",
               incomplete = root / "missing-tokenizer.safetensors";
    TASSERT_TRUE(save_checkpoint(*source, safe.string(), save, &error));
    removeSafeTensor(safe, incomplete, "tokenizer/json");
    target = build(202);
    target->setDefaultDType("float16");
    const Snapshot safe_before(*target);
    load.format = CheckpointFormat::SafeTensors;
    SafeTensorsReader safe_reader;
    TASSERT_TRUE(!safe_reader.load(*target, incomplete.string(), load, &error));
    TASSERT_TRUE(safe_before.unchanged(*target));
    TASSERT_TRUE(load_checkpoint(*target, safe.string(), load, &error));
    TASSERT_TRUE(target->modelConfig["sentinel"] == 101);
    std::cout
        << "CHECKPOINT_LOAD_TRANSACTION_OK strict completeness sizes checksums optimizer assets raw safe rollback pointer identity successful commits\n";
}
