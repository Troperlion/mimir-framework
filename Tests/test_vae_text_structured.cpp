#include "test_utils.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include <algorithm>
#include <functional>
#include <map>
#include <set>

int main() {
    auto cfg = ModelArchitectures::defaultConfig("vae_text");
    cfg.update({{"vocab_size", 32},
                {"seq_len", 16},
                {"d_model", 16},
                {"num_layers", 1},
                {"num_heads", 4},
                {"mlp_hidden", 32},
                {"latent_tokens", 3},
                {"proj_dim", 8},
                {"enable_context_heads", false},
                {"enable_conditional_encoder", false},
                {"stochastic_latent", false},
                {"text_context_version", 3}});
    auto model = ModelArchitectures::create("vae_text", cfg);
    TASSERT_TRUE(model->modelConfig.at("text_context_version") == 3);
    const auto *mu = model->getLayerByName("vae_text/mu");
    const auto *resampler = model->getLayerByName("vae_text/enc/resampler/cross_attention");
    const auto *initializer = model->getLayerByName("vae_text/dec/init");
    TASSERT_TRUE(mu && mu->in_features == 16 && mu->out_features == 16 && mu->seq_len == 3);
    TASSERT_TRUE(mu->inputs == std::vector<std::string>{"vae_text/enc/resampler/states"});
    TASSERT_TRUE(resampler && resampler->type_enum == LayerType::CrossAttention);
    TASSERT_TRUE(initializer && initializer->type_enum == LayerType::CrossAttention);
    TASSERT_TRUE(model->getLayerByName("vae_text/enc/resampler/queries")->trainable_parameter);
    TASSERT_TRUE(model->getLayerByName("vae_text/dec/position")->trainable_parameter);
    TASSERT_TRUE(model->getLayerByName("vae_text/dec/block1/cross_attention"));

    // All source-dependent decoder information must cross the VAE posterior.
    std::map<std::string, const Layer *> producers;
    for (const auto &layer : model->getLayers())
        producers[layer.output] = &layer;
    std::set<std::string> visited;
    std::function<void(const std::string &)> check_decoder = [&](const std::string &name) {
        if (name == "vae_text/z")
            return;
        if (name == "text_ids")
            throw std::runtime_error("decoder bypasses posterior through text_ids");
        if (!visited.insert(name).second)
            return;
        const auto found = producers.find(name);
        if (found == producers.end())
            throw std::runtime_error("decoder input has no producer: " + name);
        const auto &layer = *found->second;
        if (layer.name.rfind("vae_text/enc/", 0) == 0 || layer.name == "vae_text/tok_emb")
            throw std::runtime_error("decoder bypasses posterior through encoder activations");
        for (const auto &input : layer.inputs)
            check_decoder(input);
    };
    check_decoder("vae_text/logits");

    model->allocateParams();
    model->initializeWeights("xavier", 42);
    TASSERT_TRUE(initializer->getWeightsSize() < size_t(3 * 16) * 16 * 16);
    const std::vector<int> ids{2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const auto packed = model->forwardPassNamedView({}, {{"text_ids", ids}}, false);
    TASSERT_TRUE(packed.size() == size_t(model->modelConfig.at("output_dim").get<int>()));
    TASSERT_TRUE(model->getTensor("vae_text/mu").size() == 48);
    TASSERT_TRUE(model->getTensor("vae_text/logvar").size() == 48);
    const auto z = model->getTensor("vae_text/z");

    // Decoder-only export must implement exactly the same z -> logits map.
    auto decoder = ModelArchitectures::create("vae_text_decode", cfg);
    decoder->allocateParams();
    for (auto &layer : decoder->getMutableLayers())
        if (layer.getWeightsSize()) {
            const auto *source = model->getLayerByName(layer.name);
            TASSERT_TRUE(source && source->getWeightsSize() == layer.getWeightsSize());
            std::copy_n(source->getWeights(), source->getWeightsSize(), layer.getWeights());
        }
    const auto decoded = decoder->forwardPass(z, false);
    TASSERT_TRUE(decoded.size() == 16 * 32);
    for (size_t i = 0; i < decoded.size(); ++i)
        TASSERT_NEAR(decoded[i], packed[i], 1e-6);

    // Serialized older graphs keep their original dense posterior and decoder.
    auto old = cfg;
    old["type"] = "vae_text";
    old["text_context_version"] = 2;
    old.erase("posterior_warmup_steps");
    old.erase("text_mask_warmup_steps");
    old.erase("kl_warmup_steps");
    auto version2 = ModelArchitectures::create("vae_text", old);
    TASSERT_TRUE(version2->getLayerByName("vae_text/dec/init")->type_enum == LayerType::Linear);
    TASSERT_TRUE(version2->getLayerByName("vae_text/mu")->out_features == 48);
    TASSERT_TRUE(!version2->getLayerByName("vae_text/enc/resampler/cross_attention"));
    TASSERT_TRUE(version2->modelConfig.at("posterior_warmup_steps") == 0);
    old.erase("text_context_version");
    old.erase("contextual_encoding");
    auto version1 = ModelArchitectures::create("vae_text", old);
    TASSERT_TRUE(version1->modelConfig.at("text_context_version") == 1);
    TASSERT_TRUE(!version1->getLayerByName("vae_text/enc/position"));
    old["type"] = "vae_text_decode";
    auto legacy_decoder = ModelArchitectures::create("vae_text_decode", old);
    TASSERT_TRUE(legacy_decoder->getLayerByName("vae_text/dec/init")->type_enum ==
                 LayerType::Linear);
    std::cout
        << "VAE_TEXT_STRUCTURED_OK latent token topology, posterior bottleneck, decoder parity, legacy compatibility\n";
}
