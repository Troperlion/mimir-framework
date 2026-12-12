#include "test_utils.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include <algorithm>
#include <numeric>

int main() {
    auto config = ModelArchitectures::defaultConfig("vae_text");
    config.update({{"vocab_size", 128},
                   {"seq_len", 8},
                   {"d_model", 8},
                   {"num_layers", 0},
                   {"num_heads", 2},
                   {"mlp_hidden", 16},
                   {"latent_tokens", 1},
                   {"proj_dim", 4},
                   {"enable_context_heads", false},
                   {"enable_conditional_encoder", false},
                   {"stochastic_latent", false}});
    auto model = ModelArchitectures::create("vae_text", config);
    Tokenizer tokenizer(128);
    tokenizer.ensureVocabFromText("le chat dort un chien court éclair forêt");
    model->setTokenizer(tokenizer);
    model->allocateParams();
    model->initializeWeights("xavier", 42);
    auto *vae = dynamic_cast<VAETextModel *>(model.get());
    TASSERT_TRUE(vae);
    const std::string prompt = "le chat dort";
    auto expected_ids = tokenizer.tokenize(prompt);
    expected_ids.resize(8, 0);
    TASSERT_TRUE(vae->encodePrompt(prompt) == expected_ids);
    const auto first = vae->promptCacheStats();
    TASSERT_TRUE(first.misses == 1 && first.hits == 0 && first.entries == 1);
    TASSERT_TRUE(vae->encodePrompt(prompt) == expected_ids);
    TASSERT_TRUE(vae->promptCacheStats().hits == 1);

    const auto flat = vae->promptLogits(prompt);
    const auto view = vae->promptLogitsView(prompt);
    TASSERT_TRUE(view.size == 8 * 128 && std::equal(flat.begin(), flat.end(), view.data));
    const auto named = model->forwardPassNamedView({}, {{"text_ids", expected_ids}}, false);
    TASSERT_TRUE(std::equal(flat.begin(), flat.end(), named.begin()));
    const auto compact = vae->promptTopK(prompt, 3);
    TASSERT_TRUE(compact.at("layout") == "position_major_top_k");
    TASSERT_TRUE(compact.at("positions").size() == 8);
    std::vector<size_t> order(128);
    for (size_t row = 0; row < 8; ++row) {
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const float left = flat[row * 128 + a], right = flat[row * 128 + b];
            return left == right ? a < b : left > right;
        });
        for (size_t item = 0; item < 3; ++item) {
            TASSERT_TRUE(compact.at("positions")[row].at("token_ids")[item] == order[item]);
            TASSERT_TRUE(compact.at("positions")[row].at("logits")[item].get<float>() ==
                         flat[row * 128 + order[item]]);
        }
        TASSERT_TRUE(compact.at("reconstruction_ids")[row] == order.front());
    }
    const auto compact_ids = compact.at("reconstruction_ids").get<std::vector<int>>();
    TASSERT_TRUE(compact.at("reconstruction") == tokenizer.decode(compact_ids));
    bool bad_k = false;
    try {
        (void)vae->promptTopK(prompt, 129);
    } catch (const std::invalid_argument &) {
        bad_k = true;
    }
    TASSERT_TRUE(bad_k);

    // Cache contains IDs only: current weights are used even for an identical prompt.
    auto *head = model->getLayerByName("vae_text/dec/lm_head");
    TASSERT_TRUE(head && head->use_bias);
    head->getWeights()[head->getWeightsSize() - 128] += 0.5f;
    const auto changed = vae->promptLogits(prompt);
    TASSERT_TRUE(changed != flat);

    // Replacing the tokenizer with equally-sized but differently assigned IDs
    // must invalidate the prompt cache, including direct mutable-tokenizer access.
    auto serialized = tokenizer.to_json();
    std::swap(serialized["vocab"]["chat"], serialized["vocab"]["chien"]);
    Tokenizer remapped(128);
    remapped.from_json(serialized);
    const auto revision = tokenizer.revision();
    TASSERT_TRUE(remapped.revision() != revision);
    model->setTokenizer(remapped);
    auto remapped_ids = remapped.tokenize(prompt);
    remapped_ids.resize(8, 0);
    TASSERT_TRUE(remapped_ids != expected_ids);
    TASSERT_TRUE(vae->encodePrompt(prompt) == remapped_ids);
    TASSERT_TRUE(vae->promptCacheStats().entries == 1);
    const auto previous_misses = vae->promptCacheStats().misses;
    model->getMutableTokenizer().addToken("nouveau");
    TASSERT_TRUE(vae->encodePrompt(prompt) == remapped_ids);
    TASSERT_TRUE(vae->promptCacheStats().misses == previous_misses + 1);

    // LRU retains neither unbounded prompt strings nor oversized ID arrays.
    for (size_t item = 1; item <= 40; ++item)
        (void)vae->encodePrompt(prompt + std::string(item, ' '));
    const auto bounded = vae->promptCacheStats();
    TASSERT_TRUE(bounded.entries <= 32 && bounded.bytes <= 256 * 1024);
    const std::string spaces(300 * 1024, ' ');
    const auto before_large = vae->promptCacheStats();
    (void)vae->encodePrompt(prompt + spaces);
    const auto after_large = vae->promptCacheStats();
    TASSERT_TRUE(before_large.entries == after_large.entries &&
                 before_large.bytes == after_large.bytes);
    bool too_long = false;
    std::string long_prompt;
    for (size_t i = 0; i < 100000; ++i)
        long_prompt += "le chat dort ";
    try {
        (void)vae->encodePrompt(long_prompt);
    } catch (const std::invalid_argument &) {
        too_long = true;
    }
    TASSERT_TRUE(too_long && vae->promptCacheStats().bytes <= 256 * 1024);
    // A BPE-only vocabulary must not be encoded as whole-word lookups.
    Tokenizer subwords(128);
    subwords.learnBPEFromCorpus({"chat chien"}, 0);
    TASSERT_TRUE(subwords.isBPEEnabled() && !subwords.hasToken("chat"));
    model->setTokenizer(subwords);
    model->modelConfig["text_tokenization"] = "words";
    const auto legacy_ids = vae->encodePrompt("chat");
    TASSERT_TRUE(legacy_ids[1] == subwords.getUnkId());
    model->modelConfig["text_tokenization"] = "bpe";
    auto bpe_ids = subwords.tokenizeBPE("chat");
    bpe_ids.resize(8, 0);
    const auto prompt_bpe = vae->encodePrompt("chat");
    TASSERT_TRUE(prompt_bpe == bpe_ids && prompt_bpe != legacy_ids);
    TASSERT_TRUE(std::find(prompt_bpe.begin(), prompt_bpe.end(), subwords.getUnkId()) ==
                 prompt_bpe.end());
    const auto bpe_logits = vae->promptLogits("chat");
    const auto bpe_named = model->forwardPassNamedView({}, {{"text_ids", bpe_ids}}, false);
    TASSERT_TRUE(std::equal(bpe_logits.begin(), bpe_logits.end(), bpe_named.begin()));
    Optimizer optimizer;
    Model::TrainStepRequest request;
    request.int_inputs["text_ids"] = &bpe_ids;
    request.optimizer = &optimizer;
    request.learning_rate = 0;
    const auto trained = model->trainStep(request);
    TASSERT_TRUE(trained && trained->metrics.at("input_unk_ratio") == 0.f &&
                 trained->metrics.at("input_tokens") > 0);
    request.int_inputs["text_ids"] = &legacy_ids;
    const auto unknown_training = model->trainStep(request);
    TASSERT_TRUE(unknown_training && unknown_training->metrics.at("input_unk_ratio") == 1.f);
    model->setTokenizer(tokenizer);
    bool invalid_bpe = false;
    try {
        (void)vae->encodePrompt("le chat dort");
    } catch (const std::invalid_argument &) {
        invalid_bpe = true;
    }
    TASSERT_TRUE(invalid_bpe);
    std::cout
        << "VAE_TEXT_INFERENCE_CACHE_OK exact IDs/logits/top-k, bounded LRU, tokenizer invalidation, fresh weights\n";
}
