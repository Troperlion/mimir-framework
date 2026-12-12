#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Models/NLP/CausalLMModel.hpp"
#include "Models/NLP/CausalTokenPolicy.hpp"
#include "Models/NLP/CausalControlTemplate.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>

int main() {
    Tokenizer tokenizer(512);
    for (const auto &pair : Mimir::CausalControlTemplate::canonical())
        tokenizer.addSpecialToken(pair.second);
    for (const auto *token : {"<THINK>", "<ANSWER>", "<OTHER>"})
        tokenizer.addSpecialToken(token);
    tokenizer.learnBPEFromCorpus({"alpha beta gamma delta"}, 1, 1);
    const auto original = tokenizer.to_json();
    const std::vector<std::string> text = {".", ",", "!", "?",  ";",  ":",   "-",  "'", "\"",
                                           "(", ")", "[", "]",  "{",  "}",   "+",  "*", "/",
                                           "=", "<", ">", "l'", "d'", "qu'", "\n", "\t"};
    auto id = [&](const std::string &token) { return original.at("vocab").at(token).get<int>(); };
    for (const auto &token : text) {
        assert(tokenizer.isSpecialToken(token));
        assert(!Mimir::isCausalControlToken(tokenizer, token));
        assert(!Mimir::isCausalControlToken(tokenizer, id(token)));
    }
    for (const auto *token :
         {"<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEQ>", "<MOD>", "<MAG>", "<SYSTEM>", "<USER>",
          "<ASSISTANT>", "<FINAL>", "<THINK>", "<ANSWER>", "<OTHER>"})
        assert(Mimir::isCausalControlToken(tokenizer, token));
    CausalLMModel::Config cfg;
    cfg.vocab_size = int(tokenizer.getVocabSize());
    cfg.seq_len = 8;
    cfg.d_model = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.mlp_hidden = 16;
    cfg.latent_dim = 0;
    cfg.local_conv_kernel = 0;
    cfg.tie_word_embeddings = false;
    CausalLMModel model;
    model.buildFromConfig(cfg);
    model.setTokenizer(tokenizer);
    model.allocateParams();
    for (auto &layer : model.getMutableLayers()) {
        if (layer.getWeightsSize())
            std::fill_n(layer.getWeights(), layer.getWeightsSize(),
                        layer.type == "Embedding" || layer.type == "RMSNorm" ? 1.f : 0.f);
    }
    auto *head = model.getLayerByName("causal_lm/lm_head");
    assert(head);
    const std::vector<json> templates = {
        {{"name", "plain"}, {"tokens", json::array()}},
        {{"name", "dialogue"},
         {"tokens",
          {"<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<REFLECT>", "<ASSISTANT>",
           "<FINAL>"}}},
        {{"name", "custom"},
         {"mode", "reflection"},
         {"tokens", {"<THINK>", "<ANSWER>"}},
         {"roles", {{"reflect", "<THINK>"}, {"final", "<ANSWER>"}}}}};
    for (const auto &control : templates) {
        model.modelConfig["control_template"] = control;
        for (const auto &token : text) {
            std::fill_n(head->getWeights(), head->getWeightsSize(), 0.f);
            // Forbidden controls have larger unmasked logits than the desired
            // punctuation token. Their rejection and text acceptance are both required.
            for (const auto *forbidden : {"<USER>", "<SYSTEM>", "<PAD>", "<BOS>", "<UNK>", "<SEQ>",
                                          "<MOD>", "<MAG>", "<OTHER>"})
                std::fill_n(head->getWeights() + size_t(id(forbidden)) * cfg.d_model, cfg.d_model,
                            20.f);
            std::fill_n(head->getWeights() + size_t(id(token)) * cfg.d_model, cfg.d_model, 10.f);
            CausalLMModel::GenerationOptions options;
            options.max_new_tokens = 3;
            options.temperature = 0;
            options.thinking = false;
            options.max_thinking_tokens = 0;
            options.use_system_prompt = false;
            options.use_memory = false;
            size_t ordinary = 0;
            options.step_trace = [&](const CausalLMModel::GenerationStepTrace &trace) {
                if (!trace.forced_control) {
                    assert(trace.selected_token_id == id(token));
                    ++ordinary;
                }
            };
            const auto generated = model.generateTokenIds("alpha", options);
            assert(ordinary > 0 &&
                   std::find(generated.begin(), generated.end(), id(token)) != generated.end());
        }
    }
    assert(model.getTokenizer().to_json() == original);
    std::cout
        << "CAUSAL_TOKEN_POLICY_OK punctuation contractions whitespace generated controls_blocked checkpoint_ids_unchanged\n";
}
