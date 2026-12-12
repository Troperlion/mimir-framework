#include "test_utils.hpp"
#include "Model.hpp"
#include <algorithm>
#include <string>
#include <vector>

static void build(Model &model) {
    auto add = [&](const char *name, const char *type, size_t count) -> Layer & {
        model.push(name, type, count);
        return model.getMutableLayers().back();
    };
    auto &norm = add("norm", "LayerNorm", 8);
    norm.in_features = 4;
    norm.affine = true;
    norm.use_bias = true;
    auto &rms = add("rms", "RMSNorm", 4);
    rms.in_features = 4;
    rms.affine = true;
    rms.use_bias = false;
    auto &queries = add("queries", "Constant", 24);
    queries.trainable_parameter = true;
    queries.seq_len = 6;
    queries.embed_dim = 4;
    auto &embedding = add("embedding", "Embedding", 24);
    embedding.vocab_size = 6;
    embedding.embed_dim = 4;
    embedding.padding_idx = 0;
    auto &attention = add("attention", "MultiHeadAttention", 64);
    attention.embed_dim = 4;
    attention.num_heads = 2;
    auto &biased_attention = add("biased_attention", "SelfAttention", 80);
    biased_attention.embed_dim = 4;
    biased_attention.num_heads = 2;
    auto &cross = add("cross", "CrossAttention", 68);
    cross.embed_dim = 4;
    cross.in_features = 4;
    cross.num_heads = 2;
    auto &gqa = add("gqa", "MultiHeadAttention", 192);
    gqa.embed_dim = 8;
    gqa.num_heads = 4;
    gqa.num_kv_heads = 2;
    gqa.rope_theta = 10000;
    auto &linear = add("linear", "Linear", 12);
    linear.in_features = 4;
    linear.out_features = 3;
    linear.use_bias = false;
    auto &biased_linear = add("biased_linear", "Linear", 15);
    biased_linear.in_features = 4;
    biased_linear.out_features = 3;
    biased_linear.use_bias = true;
    model.allocateParams();
}

int main() {
    for (const auto *method : {"xavier", "he", "normal"}) {
        Model first, second;
        build(first);
        build(second);
        first.initializeWeights(method, 42);
        second.initializeWeights(method, 42);
        for (size_t index = 0; index < first.getLayers().size(); ++index) {
            const auto &a = first.getLayers()[index];
            const auto &b = second.getLayers()[index];
            TASSERT_TRUE(
                std::equal(a.getWeights(), a.getWeights() + a.getWeightsSize(), b.getWeights()));
            for (size_t i = 0; i < a.getWeightsSize(); ++i)
                TASSERT_TRUE(std::isfinite(a.getWeights()[i]));
        }
        const auto *norm = first.getLayerByName("norm");
        const auto *rms = first.getLayerByName("rms");
        for (size_t i = 0; i < 4; ++i) {
            TASSERT_TRUE(norm->getWeights()[i] == 1.f && norm->getWeights()[4 + i] == 0.f);
            TASSERT_TRUE(rms->getWeights()[i] == 1.f);
        }
        for (const auto *name : {"queries", "attention", "gqa", "linear"}) {
            const auto *layer = first.getLayerByName(name);
            // These layouts have no biases, including the end of each tensor.
            for (size_t i = 0; i < layer->getWeightsSize(); ++i)
                TASSERT_TRUE(layer->getWeights()[i] != 0.f);
        }
        const auto *embedding = first.getLayerByName("embedding");
        for (size_t i = 0; i < 4; ++i)
            TASSERT_TRUE(embedding->getWeights()[i] == 0.f);
        for (size_t i = 4; i < 24; ++i)
            TASSERT_TRUE(embedding->getWeights()[i] != 0.f);
        for (const auto &entry : std::vector<std::pair<std::string, size_t>>{
                 {"biased_attention", 64}, {"cross", 64}, {"biased_linear", 12}}) {
            const auto *layer = first.getLayerByName(entry.first);
            for (size_t i = 0; i < entry.second; ++i)
                TASSERT_TRUE(layer->getWeights()[i] != 0.f);
            for (size_t i = entry.second; i < layer->getWeightsSize(); ++i)
                TASSERT_TRUE(layer->getWeights()[i] == 0.f);
        }
        first.modelConfig["frozen_layer_prefixes"] = json::array({"norm", "queries"});
        first.getLayerByName("norm")->getWeights()[0] = 7.25f;
        std::vector<float> saved(first.getLayerByName("queries")->getWeights(),
                                 first.getLayerByName("queries")->getWeights() + 24);
        first.initializeWeights(method, 43);
        TASSERT_TRUE(
            std::equal(saved.begin(), saved.end(), first.getLayerByName("queries")->getWeights()));
        TASSERT_TRUE(first.getLayerByName("norm")->getWeights()[0] == 7.25f);
        for (size_t i = 1; i < 4; ++i)
            TASSERT_TRUE(first.getLayerByName("norm")->getWeights()[i] == 1.f);
    }
    std::cout
        << "MODEL_INITIALIZATION_OK affine norms, learned queries, embeddings, exact attention bias layouts, determinism and frozen prefixes\n";
}
