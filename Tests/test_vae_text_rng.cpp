#include "test_utils.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Models/NLP/VAETextModel.hpp"

int main() {
    auto config = ModelArchitectures::defaultConfig("vae_text");
    config.update({{"vocab_size", 128},
                   {"seq_len", 8},
                   {"d_model", 8},
                   {"num_layers", 1},
                   {"num_heads", 2},
                   {"mlp_hidden", 16},
                   {"latent_tokens", 2},
                   {"proj_dim", 8},
                   {"enable_context_heads", false},
                   {"enable_conditional_encoder", false},
                   {"stochastic_latent", true},
                   {"text_mask_ratio", 0.15},
                   {"seed", 31337},
                   {"text_mask_warmup_steps", 0},
                   {"posterior_warmup_steps", 0},
                   {"posterior_noise_warmup_steps", 0}});
    auto first = ModelArchitectures::create("vae_text", config);
    auto second = ModelArchitectures::create("vae_text", config);
    first->allocateParams();
    first->initializeWeights("xavier", 42);
    second->allocateParams();
    second->initializeWeights("xavier", 42);
    const std::vector<int> text{2, 3, 4, 5, 6, 7, 8, 9};
    Optimizer first_optimizer, second_optimizer;
    Model::TrainStepRequest request;
    request.learning_rate = 0.001f;
    request.int_inputs["text_ids"] = &text;
    for (int step = 0; step < 4; ++step) {
        request.optimizer = &first_optimizer;
        const auto a = first->trainStep(request);
        TASSERT_TRUE(first->getTensor("vae_text/z") != first->getTensor("vae_text/mu"));
        // Unrelated stochastic work in the same process must not perturb a
        // fresh/reloaded model that has the same seed and optimizer step.
        first->forwardPassNamedView({}, {{"text_ids", text}}, true);
        request.optimizer = &second_optimizer;
        const auto b = second->trainStep(request);
        TASSERT_TRUE(a && b && std::isfinite(a->loss) && a->loss == b->loss);
        for (size_t i = 0; i < first->getLayers().size(); ++i) {
            const auto &left = first->getLayers()[i];
            const auto &right = second->getLayers()[i];
            TASSERT_TRUE(left.getWeightsSize() == right.getWeightsSize());
            for (size_t j = 0; j < left.getWeightsSize(); ++j)
                TASSERT_TRUE(left.getWeights()[j] == right.getWeights()[j]);
        }
    }
    std::cout << "VAE_TEXT_STEP_RNG_OK independent stochastic streams and matching updates\n";
}
