#pragma once

#include "../../Model.hpp"
#include "../../viz/LatentSpaceProjection.hpp"

#include <functional>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Decoder-only language model implemented entirely with native Mimir layers.
// Inputs: token ids in "__input__". Training uses configured windows; inference
// expands the sequence dimension to fit the complete prompt and output budget.
class CausalLMModel : public Model {
  public:
    struct GenerationStepTrace {
        size_t prompt_length = 0;
        size_t logits_position = 0; // Zero-based sequence row, before vocab flattening.
        float first_step_logits_min = 0;
        float first_step_logits_max = 0;
        std::vector<int> first_step_top10_ids;
        std::vector<double> first_step_top10_probabilities;
        int selected_token_id = -1;
        std::string control_phase;
        bool forced_control = false;
    };

    struct GenerationOptions {
        int max_new_tokens = 128;
        int top_k = 40;
        int seed = 1337;
        float temperature = 0.8f;
        float top_p = 0.95f;
        int stop_id = -1;
        bool use_memory = true;
        bool use_system_prompt = true;
        bool raw_prompt = false;
        bool thinking = true;
        int max_thinking_tokens = 32;
        std::string system_prompt;
        // Called with the complete input context, then each sampled token.
        std::function<void(bool, const std::vector<int> &)> token_trace;
        std::function<void(const GenerationStepTrace &)> step_trace;
    };

    struct TextPreview {
        std::string prompt, generation, reference, details;
        bool validation = false;
    };
    std::vector<TextPreview> consumeTextPreviews() {
        auto previews = std::move(text_previews_);
        text_previews_.clear();
        return previews;
    }
    const std::string &lastPassPrompt() const { return last_pass_prompt_; }
    const std::string &lastPassTop1() const { return last_pass_top1_; }

    using TrainingCallback = std::function<void(int, const TrainStepResult &, const Optimizer &)>;
    using TrainingControl = std::function<bool(int)>;

    struct Config {
        int vocab_size = 4096;
        int seq_len = 128; // Training window; inference sequence length is runtime-sized.
        int d_model = 256;
        int num_layers = 6;
        int num_heads = 8;
        int num_kv_heads = 2;
        int mlp_hidden = 704;
        int causal_arch_version = 3;
        // Version 3: native reduced text-only hybrid (Gated DeltaNet / gated GQA).
        int full_attention_interval = 4;
        int attention_head_dim = 0; // 0 derives d_model / num_heads.
        float partial_rotary_factor = 0.25f;
        int linear_num_key_heads = 0;   // 0 derives num_kv_heads.
        int linear_num_value_heads = 0; // 0 derives num_heads.
        int linear_key_head_dim = 0;
        int linear_value_head_dim = 0;
        int linear_conv_kernel = 4;
        // Token-wise learned refinement with a context-dependent decision gate.
        // Zero preserves existing checkpoints without these parameters.
        int reflection_steps = 0;
        // Learned token-major local mixing, using current and previous tokens
        // only. Zero disables this branch for legacy/checkpoint compatibility.
        int local_conv_kernel = 0;
        int local_conv_dilation = 1;
        // Native two-input SiLU(gate)*value, mathematically the existing FFN.
        bool fused_swiglu = true;
        bool tie_word_embeddings = true;
        // Negative selects the default contextual bottleneck; zero disables it.
        int latent_dim = 0;
        int padding_idx = 0;
        float norm_eps = 1e-6f;
        float rope_theta = 10000000.0f;
    };

    CausalLMModel();
    void buildFromConfig(const Config &cfg);
    static void buildInto(Model &model, const Config &cfg);
    const Config &getConfig() const { return cfg_; }

    // The model owns its tokenizer, prepared corpus, training sampler, generator,
    // and conversation history. Call prepareTrainingCorpus before allocating params.
    void prepareTrainingCorpus(const std::string &corpus, size_t vocab_capacity, int bpe_merges,
                               const std::string &tokenizer_path, int seed = 1337,
                               bool persist_tokenizer = true);
    void prepareIndexedTrainingCorpus(const std::string &path, const std::string &profile,
                                      size_t vocab_capacity, int bpe_merges,
                                      const std::string &tokenizer_path, int seed);
    void setExternalValidationCorpus(const std::string &corpus, bool dialogue, size_t max_items);
    void savePreparedTokenizer(const std::string &tokenizer_path);
    bool hasPreparedTrainingCorpus() const { return !training_spans_.empty(); }
    int trainCorpus(int steps, Optimizer &optimizer, float learning_rate, int seed,
                    const TrainingCallback &callback = {},
                    const TrainingControl &continue_training = {});
    std::optional<TrainStepResult> trainStep(const TrainStepRequest &request) override;
    mimir::viz::LatentSpaceRawSnapshot
    captureLatentSpaceSnapshot(size_t optimizer_step, size_t max_token_vectors = 48,
                               size_t max_sequence_positions = 64,
                               size_t max_vectors_per_matrix = 3) const override;

    std::vector<int> generateTokenIds(const std::string &prompt, const GenerationOptions &options);
    std::string generateText(const std::string &prompt, const GenerationOptions &options);
    std::string chat(const std::string &user_message, const std::string &memory_path,
                     const GenerationOptions &options);
    void resetConversationMemory(const std::string &memory_path);
    size_t conversationMemorySize(const std::string &memory_path = {});

    bool InitVizTips() override;
    bool UpdateVizTips(const Layer &layer, VizFrame &frame) override;
    const std::vector<float> &
    forwardPassNamedView(const std::unordered_map<std::string, std::vector<float>> &float_inputs,
                         const std::unordered_map<std::string, std::vector<int>> &int_inputs,
                         bool training = true) override;

  private:
    std::optional<TrainStepResult> trainStepImpl(const TrainStepRequest &request,
                                                 bool collect_gradient_statistics);
    struct ReinforcementExample {
        std::string id, prompt;
        std::vector<std::string> choices;
        size_t answer = 0;
        std::vector<int> prompt_tokens;
        std::vector<std::vector<int>> answers;
    };
    std::vector<ReinforcementExample> prepareReinforcementExamples() const;
    TrainStepResult freeReinforcementStep(const ReinforcementExample &example, Optimizer &optimizer,
                                          float learning_rate, int seed);
    TrainStepResult reinforcementStep(const ReinforcementExample &example, Optimizer &optimizer,
                                      float learning_rate, int seed);
    std::vector<TextPreview> text_previews_;
    std::string last_pass_prompt_, last_pass_top1_;
    std::string tokenizer_scan_index_;
    bool generating_ = false;
    bool validating_ = false;
    struct ValidationSequence {
        std::vector<int> tokens;
        size_t target_begin = 0;
    };

    struct ValidationResult {
        double cross_entropy = 0.0;
        double perplexity = 0.0;
        double next_token_accuracy_pct = 0.0;
        size_t active_tokens = 0;
        size_t items = 0;
        std::map<std::string, float> learning_metrics;
    };

    struct ConversationTurn {
        std::string user;
        std::string assistant;
    };

    std::string decorateContext(const std::string &prompt) const;
    std::string formatTrainingPrompt(const std::string &prompt) const;
    std::vector<int> tokenizeContent(const std::string &text) const;
    ValidationResult evaluateValidation(size_t max_items);
    std::vector<int> generateFromTokenContext(std::vector<int> context,
                                              const GenerationOptions &options);
    void loadConversationMemory(const std::string &memory_path);
    void saveConversationMemory() const;

    struct TrainingSpan {
        size_t begin, end, target_begin, target_end, cumulative;
    };
    struct IndexedCorpusState;
    std::shared_ptr<IndexedCorpusState> indexed_corpus_;
    void rebuildTrainingSpans(const std::vector<std::pair<size_t, size_t>> &boundaries);
    void loadIndexedBlock(const std::string &text);
    void advanceIndexedBlock(size_t optimizer_step);
    std::vector<int> tokenizeCorpusContent(const std::string &text);
    size_t corpus_unknown_tokens_ = 0;
    Config cfg_;
    bool training_corpus_prepared_ = false;
    std::vector<int> training_tokens_;
    std::vector<uint8_t> training_target_mask_;
    std::vector<TrainingSpan> training_spans_;
    std::vector<ValidationSequence> validation_sequences_;
    std::mt19937 training_rng_{1337};
    std::string conversation_memory_path_;
    std::vector<ConversationTurn> conversation_memory_;
};
