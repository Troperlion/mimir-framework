#pragma once

#include "../Model.hpp"
#include "../VAETraining.hpp"

#include <string>
#include <list>
#include <cstdint>

// VAETextModel (text-only variational autoencoder)
// - Input: text_ids (int[seq_len])
// - Output packs: [logits(seq_len*vocab), mu(latent_dim), logvar(latent_dim), img_proj(proj_dim), text_proj(proj_dim)]
//   followed by optional context heads and content logits(vocab_size).
//   where latent_dim = latent_tokens * d_model
// - trainStep accepts text_ids with an optional float input/target; reconstruction is typically token CE.

class VAETextModel : public Model {
  public:
    struct Config {
        int vocab_size = 32000;
        int padding_idx = 0;

        int seq_len = 256;
        int d_model = 256;

        int num_layers = 4;
        int num_heads = 8;
        int mlp_hidden = 1024;

        int latent_tokens = 32; // latent_dim = latent_tokens * d_model
        int proj_dim = 256;
        // Serialized topology: 1 historical, 2 contextual global bottleneck,
        // 3 structured latent tokens and latent cross-attention decoding.
        int text_context_version = 3;

        // Dialogue/LLM-oriented controls
        bool decoder_causal = false;
        bool contextual_encoding = true;
        bool encoder_causal = false;
        bool tokenizer_integrated = true;
        bool enable_conditional_encoder = false;
        bool enable_context_heads = false;

        // Internal semantic/thematic/dialog context vectors emitted in output pack.
        int context_semantic_dim = 64;
        int context_thematic_dim = 32;
        int context_dialog_dim = 64;

        // Si true, Reparameterize est stochastique pendant l'entraînement.
        bool stochastic_latent = true;

        float dropout = 0.0f;
    };

    VAETextModel();
    void buildFromConfig(const Config &cfg);
    const Config &getConfig() const { return cfg_; }

    struct ValidationResult {
        double cross_entropy = 0., perplexity = 0., token_accuracy_pct = 0., kl = 0.,
               content_ce = 0.;
        bool has_content = false;
        size_t tokens = 0, correct_tokens = 0;
        std::string reference, reconstruction;
        json reward;
    };
    ValidationResult evaluateReconstruction(const std::vector<int> &ids);

    // Public text contract: frozen tokenizer, fixed window, reconstruction logits only.
    std::vector<int> encodePrompt(const std::string &prompt) const;
    struct PromptLogitsView {
        const float *data = nullptr;
        size_t size = 0;
    };
    // Borrowed logits remain valid until the next forward on this model.
    PromptLogitsView promptLogitsView(const std::string &prompt);
    std::vector<float> promptLogits(const std::string &prompt);
    json promptTopK(const std::string &prompt, size_t top_k);
    struct PromptCacheStats {
        size_t hits = 0, misses = 0, entries = 0, bytes = 0;
    };
    PromptCacheStats promptCacheStats() const;
    // Annotated triplets supervise mu; validation never updates weights.
    json correlationPass(const json &probes, bool training = false, float weight = 1.f);

    bool InitVizTips() override;
    bool UpdateVizTips(const Layer &layer, VizFrame &frame) override;
    const std::vector<float> &
    forwardPassNamedView(const std::unordered_map<std::string, std::vector<float>> &float_inputs,
                         const std::unordered_map<std::string, std::vector<int>> &int_inputs,
                         bool training = true) override;

    static void buildInto(Model &model, const Config &cfg);
    static void buildDecoderInto(Model &model, const Config &cfg);
    std::optional<TrainStepResult> trainStep(const TrainStepRequest &request) override;

  private:
    // IDs only: inference must always recompute logits from the current weights.
    struct PromptCacheEntry {
        std::string prompt;
        std::vector<int> ids;
    };
    mutable std::list<PromptCacheEntry> prompt_cache_;
    mutable uint64_t prompt_cache_tokenizer_revision_ = 0;
    mutable std::string prompt_cache_tokenization_;
    mutable size_t prompt_cache_bytes_ = 0;
    mutable size_t prompt_cache_hits_ = 0, prompt_cache_misses_ = 0;
    static constexpr size_t prompt_cache_max_entries_ = 32;
    static constexpr size_t prompt_cache_max_bytes_ = 256 * 1024;
    void clearPromptCache() const;
    bool usesBpeTokenization() const;
    std::vector<int> clean_training_ids_;
    Config cfg_;
    VAETraining vae_training_;
};
