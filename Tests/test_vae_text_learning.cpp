#include "test_utils.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

struct Sample {
    std::string text;
    std::vector<int> ids;
};
struct Assessment {
    double accuracy = 0, ce = 0;
    json examples = json::array();
};

static Assessment assess(VAETextModel &model, const std::vector<Sample> &samples) {
    Assessment result;
    size_t correct = 0, tokens = 0;
    const auto &tokenizer = model.getTokenizer();
    for (const auto &sample : samples) {
        const auto logits = model.promptLogits(sample.text);
        std::vector<int> expected, predicted;
        const auto validation = model.evaluateReconstruction(sample.ids);
        result.ce += validation.cross_entropy;
        for (size_t i = 0; i < sample.ids.size(); ++i) {
            const int target = sample.ids[i];
            if (target == tokenizer.getPadId() || target == tokenizer.getBosId() ||
                target == tokenizer.getEosId())
                continue;
            const auto begin = logits.begin() + i * model.getConfig().vocab_size;
            const int token =
                int(std::max_element(begin, begin + model.getConfig().vocab_size) - begin);
            ++tokens;
            correct += token == target;
            expected.push_back(target);
            predicted.push_back(token);
        }
        result.examples.push_back(
            {{"prompt", sample.text}, {"reconstruction", tokenizer.decode(predicted)}});
    }
    result.accuracy = 100. * correct / std::max<size_t>(1, tokens);
    result.ce /= std::max<size_t>(1, samples.size());
    return result;
}

int main() {
    Tokenizer tokenizer(64);
    const char *external_tokenizer = std::getenv("MIMIR_VAE_TEXT_LEARNING_TOKENIZER");
    if (external_tokenizer) {
        std::ifstream input(external_tokenizer);
        json specification;
        input >> specification;
        tokenizer.from_json(specification);
    } else
        tokenizer.ensureVocabFromText("le chat chien renard lapin regarde suit aide .");
    const bool bpe = tokenizer.isBPEEnabled();
    const bool variational = std::getenv("MIMIR_VAE_TEXT_LEARNING_VARIATIONAL") != nullptr;
    const int sequence = external_tokenizer ? 32 : 12, dimension = external_tokenizer ? 64 : 48;
    const int vocabulary = external_tokenizer ? int(tokenizer.getVocabSize()) : 64;
    const std::vector<std::string> nouns{"chat", "chien", "renard", "lapin"},
        verbs{"regarde", "suit", "aide"};
    std::vector<Sample> train, heldout;
    for (size_t a = 0; a < nouns.size(); ++a)
        for (size_t b = 0; b < nouns.size(); ++b)
            if (a != b)
                for (size_t verb = 0; verb < verbs.size(); ++verb) {
                    const auto text =
                        "le " + nouns[a] + " " + verbs[verb] + " le " + nouns[b] + ".";
                    auto ids = bpe ? tokenizer.tokenizeBPE(text) : tokenizer.tokenize(text);
                    TASSERT_TRUE(ids.size() <= size_t(sequence));
                    TASSERT_TRUE(std::find(ids.begin(), ids.end(), tokenizer.getUnkId()) ==
                                 ids.end());
                    ids.resize(sequence, tokenizer.getPadId());
                    (((a * 3 + b + verb) % 5) == 0 ? heldout : train)
                        .push_back({text, std::move(ids)});
                }
    TASSERT_TRUE(!train.empty() && !heldout.empty());
    auto cfg = ModelArchitectures::defaultConfig("vae_text");
    cfg.update({{"vocab_size", vocabulary},
                {"seq_len", sequence},
                {"d_model", dimension},
                {"num_layers", 1},
                {"num_heads", 4},
                {"mlp_hidden", dimension * 2},
                {"latent_tokens", external_tokenizer ? 8 : 4},
                {"proj_dim", 8},
                {"enable_context_heads", false},
                {"enable_conditional_encoder", false},
                {"stochastic_latent", false},
                {"text_mask_ratio", 0.},
                {"content_weight", 0.},
                {"text_mask_warmup_steps", 0},
                {"posterior_warmup_steps", 0},
                {"kl_beta", 0.},
                {"grad_clip_norm", 5.},
                {"seed", 42},
                {"tokenizer_frozen", true},
                {"text_tokenization", bpe ? "bpe" : "words"}});
    if (variational)
        cfg.update({{"stochastic_latent", true},
                    {"posterior_warmup_steps", 3000},
                    {"posterior_noise_warmup_steps", 1000},
                    {"text_mask_ratio", 0.1},
                    {"text_mask_warmup_steps", 1000},
                    {"content_weight", 0.1},
                    {"kl_beta", 0.001},
                    {"kl_warmup_steps", 1000}});
    auto model = ModelArchitectures::create("vae_text", cfg);
    model->setTokenizer(tokenizer);
    model->allocateParams();
    model->initializeWeights("xavier", 42);
    auto *vae = dynamic_cast<VAETextModel *>(model.get());
    TASSERT_TRUE(vae);
    Optimizer optimizer;
    optimizer.type = OptimizerType::ADAMW;
    optimizer.weight_decay = 0;
    const char *resume = std::getenv("MIMIR_VAE_TEXT_LEARNING_RESUME");
    if (resume) {
        Mimir::Serialization::LoadOptions load;
        load.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        load.load_encoder = false;
        load.load_optimizer = true;
        std::string error;
        TASSERT_TRUE(Mimir::Serialization::load_checkpoint(*model, resume, load, &error));
        TASSERT_TRUE(model->getSerializedOptimizer());
        optimizer = *model->getSerializedOptimizer();
    }
    // The probe passes a constant LR directly to trainStep, so persist that
    // actual schedule as well as its moments when exporting the demonstration.
    optimizer.initial_lr = .001f;
    optimizer.decay_strategy = LRDecayStrategy::NONE;
    const auto initial = assess(*vae, heldout);
    double initial_reference_ce = initial.ce;
    if (resume) {
        std::ifstream previous(std::filesystem::path(resume).parent_path() / "learning.json");
        if (previous) {
            json metadata;
            previous >> metadata;
            initial_reference_ce = metadata.value("initial_heldout_ce", initial.ce);
        }
    }
    Model::TrainStepRequest request;
    request.optimizer = &optimizer;
    request.learning_rate = 0.001f;
    std::mt19937 order(42);
    std::uniform_int_distribution<size_t> pick(0, train.size() - 1);
    for (size_t step = 0; step < optimizer.step; ++step)
        (void)pick(order);
    const bool exact = std::getenv("MIMIR_VAE_TEXT_LEARNING_EXACT") != nullptr;
    Assessment learned_train, learned_heldout;
    size_t updates = optimizer.step;
    for (; updates < (exact ? 8000u : variational ? 6000u : 3000u); ++updates) {
        request.int_inputs["text_ids"] = &train[pick(order)].ids;
        const auto result = model->trainStep(request);
        TASSERT_TRUE(result && std::isfinite(result->loss));
        if ((updates + 1) % 200 == 0) {
            learned_train = assess(*vae, train);
            learned_heldout = assess(*vae, heldout);
            std::cout << "VAE_TEXT_LEARNING step=" << updates + 1
                      << " train_content_accuracy=" << learned_train.accuracy
                      << " heldout_content_accuracy=" << learned_heldout.accuracy
                      << " heldout_ce=" << learned_heldout.ce
                      << " noise_scale=" << result->metrics.at("posterior_noise_scale_effective")
                      << std::endl;
            if (learned_train.accuracy >= (exact ? 100 : 98) &&
                learned_heldout.accuracy >= (exact ? 100 : 90) &&
                (!variational || updates >= 4999)) {
                ++updates;
                break;
            }
        }
    }
    const json report = {{"architecture", model->modelConfig.value("text_context_version", 0)},
                         {"vocab_size", vocabulary},
                         {"seq_len", sequence},
                         {"d_model", dimension},
                         {"text_tokenization", bpe ? "bpe" : "words"},
                         {"variational", variational},
                         {"posterior_noise_scale_effective",
                          model->modelConfig.value("posterior_noise_scale_effective", 0.f)},
                         {"updates", updates},
                         {"train_items", train.size()},
                         {"heldout_items", heldout.size()},
                         {"initial_heldout_ce", initial_reference_ce},
                         {"train_content_accuracy", learned_train.accuracy},
                         {"heldout_content_accuracy", learned_heldout.accuracy},
                         {"heldout_ce", learned_heldout.ce},
                         {"heldout_examples", learned_heldout.examples}};
    if (const char *directory = std::getenv("MIMIR_VAE_TEXT_LEARNING_REPORT_DIR")) {
        std::filesystem::create_directories(directory);
        std::ofstream(std::filesystem::path(directory) / "learning.json") << report.dump(2);
        model->modelConfig["training_state"] = {{"completed_epochs", 0},
                                                {"global_step", optimizer.step}};
        model->modelConfig["training_corpus_scope"] = "controlled_reconstruction_probe";
        model->setSerializedOptimizer(optimizer);
        Mimir::Serialization::SaveOptions save;
        save.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        save.save_encoder = false;
        save.save_optimizer = true;
        save.include_git_info = false;
        std::string error;
        TASSERT_TRUE(Mimir::Serialization::save_checkpoint(
            *model, (std::filesystem::path(directory) / "checkpoint").string(), save, &error));
    }
    TASSERT_TRUE(learned_train.accuracy >= 98);
    TASSERT_TRUE(learned_heldout.accuracy >= 90);
    TASSERT_TRUE(learned_heldout.ce < initial_reference_ce * .35);
    if (exact)
        TASSERT_TRUE(learned_train.accuracy == 100 && learned_heldout.accuracy == 100);
    if (variational)
        TASSERT_TRUE(model->modelConfig.value("posterior_noise_scale_effective", 0.f) == 1.f);
    std::cout << "VAE_TEXT_LEARNING_OK " << report.dump() << std::endl;
}
