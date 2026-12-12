#include "Models/NLP/CausalLMModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"
#include "Serialization/LayerMetadata.hpp"
#include "viz/TipDetails.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <stdexcept>

static void check(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}
static std::vector<float> forward(Model &model, const std::vector<int> &ids) {
    return model.forwardPassNamedView({}, {{"__input__", ids}}, false);
}
static void prefix(Model &model) {
    const auto before = forward(model, {1, 2, 3, 4, 5, 6}),
               after = forward(model, {1, 2, 3, 14, 15, 16});
    check(before.size() == 6 * 512, "hybrid vocabulary logits shape");
    for (size_t i = 0; i < 3 * 512; ++i)
        check(before[i] == after[i], "hybrid model leaked future tokens");
}
static void same(const std::vector<float> &a, const std::vector<float> &b) {
    check(a.size() == b.size(), "roundtrip shape");
    for (size_t i = 0; i < a.size(); ++i)
        check(a[i] == b[i], "roundtrip changed logits");
}
int main() {
    const auto folder =
        std::filesystem::temp_directory_path() /
        ("mimir-hybrid-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{folder};
    try {
        json cfg = {{"vocab_size", 512},
                    {"seq_len", 6},
                    {"d_model", 8},
                    {"num_heads", 2},
                    {"num_kv_heads", 1},
                    {"num_layers", 4},
                    {"mlp_hidden", 16},
                    {"latent_dim", 0},
                    {"reflection_steps", 0},
                    {"local_conv_kernel", 0},
                    {"causal_arch_version", 3},
                    {"full_attention_interval", 4},
                    {"attention_head_dim", 4},
                    {"linear_key_head_dim", 2},
                    {"linear_value_head_dim", 3},
                    {"partial_rotary_factor", .5f},
                    {"dtype", "float32"}};
        auto model = ModelArchitectures::create("causal_lm", cfg);
        auto *causal = dynamic_cast<CausalLMModel *>(model.get());
        check(causal, "native causal class");
        check(model->modelConfig["layer_types"] ==
                  json::array({"linear_attention", "linear_attention", "linear_attention",
                               "full_attention"}),
              "hybrid 3:1 schedule");
        for (int i = 1; i <= 4; ++i) {
            const auto *layer =
                model->getLayerByName("causal_lm/block" + std::to_string(i) + "/attention");
            check(layer && layer->type == (i == 4 ? "GatedQueryAttention" : "GatedDeltaNet"),
                  "hybrid operator type");
        }
        model->allocateParams();
        model->initializeWeights("xavier", 137);
        prefix(*model);
        model->zeroGradients();
        std::vector<int> ids = {1, 2, 3, 4, 5, 6}, targets = {2, 3, 4, 5, 6, 7}, mask(6, 1);
        Optimizer opt;
        opt.type = OptimizerType::SGD;
        opt.decay_strategy = LRDecayStrategy::NONE;
        opt.weight_decay = 0.f;
        Model::TrainStepRequest request;
        request.int_inputs = {
            {"__input__", &ids}, {"target_ids", &targets}, {"target_mask", &mask}};
        request.optimizer = &opt;
        request.learning_rate = .05f;
        request.mode = Model::TrainStepMode::Accumulate;
        auto first = model->trainStep(request);
        check(first && std::isfinite(first->loss), "hybrid CE training step");
        for (int i = 1; i <= 4; ++i) {
            const auto *layer =
                model->getLayerByName("causal_lm/block" + std::to_string(i) + "/attention");
            double norm = 0.;
            for (float grad : layer->grad_weights) {
                check(std::isfinite(grad), "finite hybrid gradient");
                norm += double(grad) * grad;
            }
            check(norm > 1e-15, "mixer is not trained by the content objective");
        }
        request.mode = Model::TrainStepMode::Optimize;
        float loss = first->loss;
        for (int step = 0; step < 40; ++step) {
            auto result = model->trainStep(request);
            check(bool(result), "native SGD step");
            loss = result->loss;
        }
        check(loss < first->loss * .95f, "hybrid model did not learn the supervised sequence");
        prefix(*model);
        check(causal->InitVizTips(), "hybrid Viz registration");
        Model::VizFrame frame;
        frame.label = "hybrid";
        frame.tensor_info = "shape=6 x 8";
        check(causal->UpdateVizTips(*model->getLayerByName("causal_lm/block1/attention"), frame),
              "hybrid Viz payload");
        check(frame.tensor_info.find("DeltaNet") != std::string::npos,
              "Viz does not explain the recurrent mixer");
        const auto expected = forward(*model, ids);
        using namespace Mimir::Serialization;
        for (const auto format : {CheckpointFormat::RawFolder, CheckpointFormat::SafeTensors}) {
            const auto path =
                folder / (format == CheckpointFormat::RawFolder ? "raw" : "model.safetensors");
            SaveOptions save;
            save.format = format;
            save.save_encoder = save.save_tokenizer = false;
            save.include_git_info = false;
            std::string error;
            check(save_checkpoint(*model, path.string(), save, &error), "save hybrid: " + error);
            auto restored = ModelArchitectures::create("causal_lm", model->modelConfig);
            restored->allocateParams();
            LoadOptions load;
            load.format = format;
            load.load_encoder = load.load_tokenizer = false;
            load.strict_mode = true;
            check(load_checkpoint(*restored, path.string(), load, &error), "load hybrid: " + error);
            same(forward(*restored, ids), expected);
            const auto *attention = restored->getLayerByName("causal_lm/block4/attention");
            check(attention->head_dim == 4 && attention->partial_rotary_factor == .5f,
                  "checkpoint lost partial RoPE geometry");
        }
        // Generation accepts contexts longer than the training window and must
        // restore training geometry without retaining recurrence across requests.
        Tokenizer tokenizer(512);
        tokenizer.learnBPEFromCorpus({"alpha beta gamma delta alpha beta"}, 0);
        for (const auto *token : {"<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<REFLECT>",
                                  "<ASSISTANT>", "<FINAL>"})
            tokenizer.addSpecialToken(token);
        causal->setTokenizer(tokenizer);
        CausalLMModel::GenerationOptions options;
        options.max_new_tokens = 2;
        options.top_k = 1;
        options.temperature = 0.f;
        options.raw_prompt = true;
        options.use_system_prompt = false;
        options.use_memory = false;
        const auto generated =
            causal->generateTokenIds("alpha beta alpha beta alpha beta alpha beta", options);
        check(generated ==
                  causal->generateTokenIds("alpha beta alpha beta alpha beta alpha beta", options),
              "inference retained stale hybrid state");
        for (const auto &layer : causal->getLayers())
            if (layer.seq_len > 0)
                check(layer.seq_len == 6, "generation did not restore training geometry");
        // An old serialized topology must never silently upgrade on load.
        for (int version : {1, 2}) {
            auto legacy = cfg;
            legacy["causal_arch_version"] = version;
            legacy["type"] = "causal_lm";
            auto old = ModelArchitectures::create("causal_lm", legacy);
            for (const auto &layer : old->getLayers())
                check(layer.type != "GatedDeltaNet" && layer.type != "GatedQueryAttention",
                      "legacy topology silently upgraded");
        }
        auto pre_version = cfg;
        pre_version.erase("causal_arch_version");
        pre_version["type"] = "causal_lm";
        check(ModelArchitectures::create("causal_lm", pre_version)
                      ->modelConfig["causal_arch_version"] == 1,
              "pre-version checkpoint migrated");
        std::cout << "CAUSAL_HYBRID_OK: native gradients, learned CE " << first->loss << " -> "
                  << loss
                  << ", causality, Viz, dynamic generation, raw/safetensors and legacy topology\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
