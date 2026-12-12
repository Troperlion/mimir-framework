#include "test_utils.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "runtimes/ops_loss_and_grad.hpp"
#include <algorithm>
#include <stdexcept>

int main() {
    auto config = ModelArchitectures::defaultConfig("vae_text");
    config.update({{"vocab_size", 16},
                   {"seq_len", 4},
                   {"d_model", 8},
                   {"num_layers", 1},
                   {"num_heads", 2},
                   {"mlp_hidden", 16},
                   {"latent_tokens", 1},
                   {"proj_dim", 4},
                   {"enable_context_heads", false},
                   {"enable_conditional_encoder", false},
                   {"stochastic_latent", false},
                   {"text_mask_ratio", 0.99},
                   {"content_weight", 0.},
                   {"kl_beta", 0.},
                   {"recon_loss", "cross_entropy"},
                   {"text_mask_warmup_steps", 0},
                   {"posterior_warmup_steps", 0}});
    auto model = ModelArchitectures::create("vae_text", config);
    model->allocateParams();
    model->initializeWeights("xavier", 42);
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    model->publishRuntimeConfiguration(&optimizer);
    auto live = model->runtimeConfiguration();
    const auto rows = live->snapshot();
    const auto selected = std::find_if(rows.begin(), rows.end(),
                                       [](const auto &row) { return row.key == "recon_loss"; });
    TASSERT_TRUE(selected != rows.end() && selected->value == "ce");
    TASSERT_TRUE(selected->choices == std::vector<std::string>{"ce"});
    std::string error;
    for (const auto *loss : {"bce", "mse", "huber"})
        TASSERT_TRUE(!live->request("recon_loss", loss, error));
    for (const auto *alias : {"ce", "CE", "cross_entropy", "cross-entropy", "xent", " CE "}) {
        TASSERT_TRUE(live->request("recon_loss", alias, error));
        model->applyRuntimeConfiguration();
        TASSERT_TRUE(model->modelConfig.at("recon_loss") == "ce");
    }

    const std::vector<int> ids{2, 3, 4, 5};
    Model::TrainStepRequest request;
    request.optimizer = &optimizer;
    request.learning_rate = 0;
    request.int_inputs["text_ids"] = &ids;
    // Reject an incompatible objective before forward, gradients or optimizer
    // changes, including direct native edits bypassing interface selection.
    std::vector<std::vector<float>> weights, gradients;
    for (const auto &layer : model->getLayers()) {
        weights.emplace_back();
        if (layer.getWeightsSize())
            weights.back().assign(layer.getWeights(), layer.getWeights() + layer.getWeightsSize());
        gradients.push_back(layer.grad_weights);
    }
    model->modelConfig["recon_loss"] = "bce";
    bool rejected = false;
    try {
        (void)model->trainStep(request);
    } catch (const std::invalid_argument &e) {
        rejected = std::string(e.what()).find("require recon_loss=ce") != std::string::npos;
    }
    TASSERT_TRUE(rejected && optimizer.step == 0);
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto &layer = model->getLayers()[i];
        TASSERT_TRUE(std::equal(weights[i].begin(), weights[i].end(), layer.getWeights()));
        TASSERT_TRUE(layer.grad_weights == gradients[i]);
    }
    // CE aliases and a missing native default all reach token cross-entropy,
    // restore masking and retain the real posterior offsets.
    for (const auto *alias : {"ce", "cross_entropy", "xent", "CE"}) {
        model->modelConfig["recon_loss"] = alias;
        const auto result = model->trainStep(request);
        TASSERT_TRUE(result && std::isfinite(result->loss));
        TASSERT_TRUE(model->modelConfig.at("recon_loss") == "ce");
        TASSERT_TRUE(result->metrics.at("masked_tokens") > 0);
        const auto &packed = model->getTensor("x");
        const auto expected =
            RuntimeLossGrad::text_cross_entropy(packed.data(), packed.size(), ids, 4, 16, 0);
        TASSERT_NEAR(result->metrics.at("mse"), expected.loss, 1e-6);
        double posterior_kl = 0;
        for (size_t i = 0; i < 8; ++i) {
            const double mu = packed[64 + i], lv = std::clamp(packed[72 + i], -6.f, 2.f);
            posterior_kl += 0.5 * (mu * mu + std::expm1(lv) - lv) / 8.;
        }
        TASSERT_NEAR(result->metrics.at("kl"), posterior_kl, 1e-6);
    }
    model->modelConfig.erase("recon_loss");
    TASSERT_TRUE(model->trainStep(request).has_value());
    TASSERT_TRUE(model->modelConfig.at("recon_loss") == "ce");

    // Warmup learns the clean deterministic map before posterior sampling and
    // denoising. Requested controls remain intact and effective metrics agree
    // with the latent actually used by the runtime.
    model->modelConfig["stochastic_latent"] = true;
    model->modelConfig["posterior_warmup_steps"] = 2;
    model->modelConfig["text_mask_warmup_steps"] = 4;
    Optimizer warm_optimizer;
    request.optimizer = &warm_optimizer;
    for (int step = 0; step < 3; ++step) {
        const auto result = model->trainStep(request);
        TASSERT_TRUE(result && model->modelConfig.at("stochastic_latent") == true);
        TASSERT_NEAR(result->metrics.at("text_mask_ratio_effective"), .99f * step / 4, 1e-6);
        TASSERT_TRUE(result->metrics.at("posterior_sampling_effective") == float(step >= 2));
        const auto &mu = model->getTensor("vae_text/mu");
        const auto &z = model->getTensor("vae_text/z");
        if (step < 2)
            TASSERT_TRUE(mu == z);
        else
            TASSERT_TRUE(mu != z);
    }

    Model pixels;
    pixels.modelConfig = {{"type", "vae_conv"}, {"recon_loss", "huber"}};
    pixels.publishRuntimeConfiguration();
    auto pixel_live = pixels.runtimeConfiguration();
    TASSERT_TRUE(!pixel_live->request("recon_loss", "ce", error));
    TASSERT_TRUE(pixel_live->request("recon_loss", "bce", error));
    std::cout
        << "VAE_TEXT_RECON_LOSS_OK CE selection, aliases, masking, posterior layout, incompatible objectives rejected\n";
}
