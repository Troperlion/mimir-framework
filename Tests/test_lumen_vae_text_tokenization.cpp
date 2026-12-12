#include "test_utils.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Serialization/Serialization.hpp"
#include "training/BBoxSupervision.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>

class CapturingLumen : public LumenLatentDiffusionModel {
  public:
    std::vector<std::vector<int>> captured;
    const std::vector<float> &
    forwardPassNamedView(const std::unordered_map<std::string, std::vector<float>> &,
                         const std::unordered_map<std::string, std::vector<int>> &integers,
                         bool) override {
        captured.push_back(integers.at("text_ids"));
        return epsilon;
    }

  private:
    const std::vector<float> epsilon = std::vector<float>(4 * 4 * 3, 0.f);
};

int main() {
    setTestEnvironment("MIMIR_RUNTIME", "cpu");
    setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
    configureNativeRuntimeTest();
    const auto root = std::filesystem::temp_directory_path() /
                      ("mimir_lumen_tokenization_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } cleanup{root};

    Tokenizer tokenizer(128);
    for (const char *piece : {"▁l", "##e", "▁c", "##h", "##a", "##t"})
        tokenizer.addToken(piece);
    auto vocabulary = tokenizer.to_json();
    vocabulary["bpe_enabled"] = true;
    tokenizer.from_json(vocabulary);
    const std::string prompt = "le chat";
    const auto words = tokenizer.tokenize(prompt);
    const auto bpe = tokenizer.tokenizeBPE(prompt);
    TASSERT_TRUE(words != bpe && words.size() == 4 && bpe.size() == 8);
    TASSERT_TRUE(std::count(words.begin(), words.end(), tokenizer.getUnkId()) == 2);
    TASSERT_TRUE(std::count(bpe.begin(), bpe.end(), tokenizer.getUnkId()) == 0);

    VAETextModel source;
    VAETextModel::Config text;
    text.vocab_size = 128;
    text.seq_len = 16;
    text.d_model = 8;
    text.num_layers = 1;
    text.num_heads = 2;
    text.mlp_hidden = 16;
    text.latent_tokens = 1;
    text.proj_dim = 4;
    text.enable_context_heads = text.enable_conditional_encoder = false;
    source.buildFromConfig(text);
    source.setTokenizer(tokenizer);
    source.allocateParams();
    source.initializeWeights("xavier", 42);
    Mimir::Serialization::SaveOptions save;
    save.format = Mimir::Serialization::CheckpointFormat::RawFolder;
    save.save_encoder = false;
    save.include_git_info = false;
    std::string error;

    LumenLatentDiffusionModel::Config config;
    config.image_w = config.image_h = config.latent_w = config.latent_h = 4;
    config.image_c = config.latent_c = 3;
    config.patch_size = 2;
    config.hidden_size = 8;
    config.depth = 1;
    config.mlp_ratio = 2.f;
    config.vocab_size = 128;
    config.text_seq_len = 16;
    config.num_heads = 2;
    config.diffusion_steps = 2;

    for (bool use_bpe : {false, true}) {
        if (use_bpe)
            source.modelConfig["text_tokenization"] = "bpe";
        else
            source.modelConfig.erase(
                "text_tokenization"); // Checkpoints predating this field use words.
        const auto path = root / (use_bpe ? "bpe" : "legacy");
        TASSERT_TRUE(Mimir::Serialization::save_checkpoint(source, path.string(), save, &error));
        config.text_vae_checkpoint = path.string();
        CapturingLumen model;
        model.buildFromConfig(config);
        model.setTokenizer(tokenizer);
        TASSERT_TRUE(model.modelConfig.at("text_vae_tokenization") == (use_bpe ? "bpe" : "words"));
        auto expected = use_bpe ? bpe : words;
        expected.resize(text.seq_len, tokenizer.getPadId());
        const auto image = model.generate(prompt, 7, 1, 1.f);
        TASSERT_TRUE(image.pixels.size() == 48 && model.captured.size() == 1);
        TASSERT_TRUE(model.captured.front() == expected);

        if (!use_bpe) {
            model.modelConfig.erase(
                "text_vae_tokenization"); // Old Lumen metadata also defaults to words.
            model.generate(prompt, 7, 1, 1.f);
            TASSERT_TRUE(model.captured.back() == expected);
            continue;
        }

        // Annotation limits must count the same subwords passed to the imported encoder.
        const json annotation = {
            {"entities", json::array({{{"id", "a"}, {"phrase", std::string(64, 'a')}}})}};
        const auto grounded = BBoxSupervision::groundedPrompt(prompt, &annotation);
        const auto count = tokenizer.tokenizeBPE(grounded).size();
        TASSERT_TRUE(tokenizer.tokenize(grounded).size() <= size_t(text.seq_len));
        TASSERT_TRUE(count > size_t(text.seq_len));
        bool rejected = false;
        try {
            model.validateDiffusionStep(std::vector<unsigned char>(48, 128), prompt, 7,
                                        &annotation);
        } catch (const std::invalid_argument &exception) {
            rejected = std::string(exception.what())
                           .find("annotation context requires " + std::to_string(count) +
                                 " tokens") != std::string::npos;
        }
        TASSERT_TRUE(rejected && model.captured.size() == 1);

        model.allocateParams();
        const auto lumen_path = root / "lumen";
        TASSERT_TRUE(
            Mimir::Serialization::save_checkpoint(model, lumen_path.string(), save, &error));
        Model restored;
        Mimir::Serialization::LoadOptions load;
        load.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        load.metadata_only = true;
        load.load_tokenizer = load.load_encoder = false;
        TASSERT_TRUE(
            Mimir::Serialization::load_checkpoint(restored, lumen_path.string(), load, &error));
        TASSERT_TRUE(restored.modelConfig.at("text_vae_tokenization") == "bpe");
    }

    source.modelConfig["text_tokenization"] = "invalid";
    const auto invalid_path = root / "invalid";
    TASSERT_TRUE(
        Mimir::Serialization::save_checkpoint(source, invalid_path.string(), save, &error));
    config.text_vae_checkpoint = invalid_path.string();
    bool rejected = false;
    try {
        CapturingLumen model;
        model.buildFromConfig(config);
    } catch (const std::invalid_argument &exception) {
        rejected = std::string(exception.what()).find("text_tokenization must be words or bpe") !=
                   std::string::npos;
    }
    TASSERT_TRUE(rejected);
    std::cout << "LUMEN_VAE_TEXT_TOKENIZATION_OK\n";
    return 0;
}
