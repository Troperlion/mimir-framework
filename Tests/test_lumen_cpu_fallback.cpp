#include "test_utils.hpp"
#include "Model.hpp"
#include "Planning/ExecutionPolicy.hpp"
#include <random>
int main() {
    constexpr int dim = 256, queries = 8, tokens = 513;
    Model model;
    model.modelConfig = json::object();
    model.push("cross", "CrossAttention", 4 * dim * dim + dim);
    auto &l = model.getMutableLayers()[0];
    l.inputs = {"__input__", "context"};
    l.output = "x";
    l.embed_dim = l.in_features = dim;
    l.num_heads = 8;
    l.causal = false;
    model.allocateParams();
    model.initializeWeights("xavier", 41);
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> random(-.2f, .2f);
    std::vector<float> q(queries * dim), context(tokens * dim), gradient(q.size());
    for (auto *values : {&q, &context, &gradient})
        for (auto &x : *values)
            x = random(rng);
    std::vector<float> reference, weights, input;
    {
        Mimir::Planning::ExecutionPolicy::VaeCpuMatmulScope bounded(false);
        reference = model.forwardPassNamed({{"__input__", q}, {"context", context}}, {}, true);
        model.backwardPass(gradient);
        weights = l.grad_weights;
        input = model.getLastInputGradient();
    }
    model.zeroGradients();
    {
        Mimir::Planning::ExecutionPolicy::VaeCpuMatmulScope bounded(true);
        const auto output =
            model.forwardPassNamed({{"__input__", q}, {"context", context}}, {}, true);
        model.backwardPass(gradient);
        TASSERT_TRUE(output == reference);
        TASSERT_TRUE(l.grad_weights == weights);
        TASSERT_TRUE(model.getLastInputGradient() == input);
    }
    TASSERT_TRUE(!Mimir::Planning::ExecutionPolicy::vaeCpuOptimizations());
    std::cout << "LUMEN_CPU_FALLBACK_OK\n";
}
