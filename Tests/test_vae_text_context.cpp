#include "test_utils.hpp"
#include "Models/NLP/VAETextModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"
#include "runtimes/losses/LossDispatch.hpp"
#include <filesystem>
#include <numeric>

int main() {
    auto cfg = ModelArchitectures::defaultConfig("vae_text");
    cfg.update({{"vocab_size", 16},
                {"seq_len", 4},
                {"d_model", 8},
                {"num_layers", 1},
                {"num_heads", 2},
                {"mlp_hidden", 16},
                {"latent_tokens", 2},
                {"proj_dim", 8},
                {"enable_context_heads", false},
                {"enable_conditional_encoder", false},
                {"stochastic_latent", false},
                {"kl_beta", 0},
                {"text_mask_ratio", 0.99},
                {"content_weight", 0.2},
                {"text_mask_warmup_steps", 0},
                {"posterior_warmup_steps", 0}});
    auto model = ModelArchitectures::create("vae_text", cfg);
    model->allocateParams();
    model->initializeWeights("xavier", 42);
    TASSERT_TRUE(model->getLayerByName("vae_text/enc/position"));
    TASSERT_TRUE(!model->getLayerByName("vae_text/enc/block1/self_attn")->causal);
    const std::vector<int> text{2, 3, 4, 5}, reversed{5, 4, 3, 2};
    model->forwardPassNamedView({}, {{"text_ids", text}}, false);
    const auto first_mu = model->getTensor("vae_text/mu");
    model->forwardPassNamedView({}, {{"text_ids", reversed}}, false);
    const auto second_mu = model->getTensor("vae_text/mu");
    float difference = 0;
    for (size_t i = 0; i < first_mu.size(); ++i)
        difference += std::abs(first_mu[i] - second_mu[i]);
    TASSERT_TRUE(difference > 1e-5f); // Same tokens, changed roles/order, bidirectional encoder.

    Optimizer optimizer;
    model->setVizTapsEnabled(true);
    model->setVizTapsLimits(64, 16);
    Model::TrainStepRequest request;
    request.optimizer = &optimizer;
    request.learning_rate = 0;
    request.int_inputs["text_ids"] = &text;
    request.mode = Model::TrainStepMode::Accumulate;
    auto stats = model->trainStep(request);
    TASSERT_TRUE(stats && std::isfinite(stats->loss));
    TASSERT_TRUE(stats->metrics.at("masked_tokens") > 0 && stats->metrics.at("masked_tokens") < 4);
    TASSERT_TRUE(stats->metrics.at("content_ce") > 0);
    const auto &packed = model->getTensor("x");
    const auto expected_ce =
        RuntimeLossGrad::text_cross_entropy(packed.data(), packed.size(), text, 4, 16, 0);
    TASSERT_NEAR(stats->metrics.at("mse"), expected_ce.loss, 1e-6f); // Targets remain clean.
    for (const auto &name : {"vae_text/enc/position", "vae_text/mu", "vae_text/content/head"}) {
        const auto &gradient = model->getLayerByName(name)->grad_weights;
        float norm = 0;
        for (float value : gradient) {
            TASSERT_TRUE(std::isfinite(value));
            norm += std::abs(value);
        }
        TASSERT_TRUE(norm > 0);
    }
    bool reconstruction_tip = false, latent_tip = false;
    for (const auto &frame : model->consumeVizTaps()) {
        if (frame.label == "Texte / entrée et reconstruction") {
            reconstruction_tip = true;
            TASSERT_TRUE(frame.tensor_info.find("Texte reçu:") != std::string::npos);
            TASSERT_TRUE(frame.tensor_info.find("Reconstruction:") != std::string::npos);
            TASSERT_TRUE(frame.tensor_values.size() == frame.tensor_indices.size());
        }
        if (frame.label.find("moyenne utilisée par Lumen") != std::string::npos)
            latent_tip = true;
    }
    TASSERT_TRUE(reconstruction_tip && latent_tip);

    // The content CE has its own correct gradient, independently of reconstruction.
    const auto *head = model->getLayerByName("vae_text/content/head");
    const size_t bias_index = head->getWeightsSize() - 16 + 2;
    const float analytic = head->grad_weights[bias_index];
    auto *mutable_head = model->getLayerByName("vae_text/content/head");
    const float initial = mutable_head->getWeights()[bias_index], epsilon = 1e-3f;
    auto loss = [&](float weight) {
        mutable_head->getWeights()[bias_index] = weight;
        model->zeroGradients();
        return model->trainStep(request)->loss;
    };
    const float numeric = (loss(initial + epsilon) - loss(initial - epsilon)) / (2 * epsilon);
    mutable_head->getWeights()[bias_index] = initial;
    TASSERT_NEAR(analytic, numeric, 1e-3f);

    // A bounded learning probe must improve reconstruction of both word orders.
    model->setVizTapsEnabled(false);
    model->modelConfig["text_mask_ratio"] = 0;
    request.mode = Model::TrainStepMode::Optimize;
    request.learning_rate = 0.003f;
    const float initial_loss = model->trainStep(request)->loss;
    for (int step = 0; step < 160; ++step) {
        request.int_inputs["text_ids"] = step % 2 ? &text : &reversed;
        const auto learned = model->trainStep(request);
        TASSERT_TRUE(learned && std::isfinite(learned->loss));
    }
    request.mode = Model::TrainStepMode::Accumulate;
    request.int_inputs["text_ids"] = &text;
    model->zeroGradients();
    const float final_loss = model->trainStep(request)->loss;
    TASSERT_TRUE(final_loss < initial_loss * 0.7f);
    request.int_inputs["text_ids"] = &reversed;
    model->zeroGradients();
    const float reversed_loss = model->trainStep(request)->loss;
    TASSERT_TRUE(reversed_loss < initial_loss * 0.7f);

    // Validation must be repeatable and must not touch weights or gradients.
    auto *vae = dynamic_cast<VAETextModel *>(model.get());
    std::vector<std::vector<float>> saved_weights, saved_gradients;
    for (const auto &layer : model->getLayers()) {
        saved_weights.emplace_back();
        if (layer.getWeightsSize())
            saved_weights.back().assign(layer.getWeights(),
                                        layer.getWeights() + layer.getWeightsSize());
        saved_gradients.push_back(layer.grad_weights);
    }
    model->modelConfig["text_mask_ratio"] = 0.99;
    const auto validation = vae->evaluateReconstruction(text);
    const auto repeated_validation = vae->evaluateReconstruction(text);
    TASSERT_TRUE(validation.tokens == 4 && std::isfinite(validation.cross_entropy) &&
                 std::isfinite(validation.kl));
    TASSERT_TRUE(validation.cross_entropy == repeated_validation.cross_entropy);
    TASSERT_TRUE(validation.reconstruction == repeated_validation.reconstruction);
    TASSERT_TRUE(validation.reward.at("evaluation_only") == true);
    TASSERT_TRUE(validation.has_content && std::isfinite(validation.content_ce));
    for (size_t i = 0; i < model->getLayers().size(); ++i) {
        const auto &layer = model->getLayers()[i];
        TASSERT_TRUE(layer.grad_weights == saved_gradients[i]);
        TASSERT_TRUE(
            std::equal(saved_weights[i].begin(), saved_weights[i].end(), layer.getWeights()));
    }
    model->modelConfig["text_mask_ratio"] = 0;
    auto stochastic_cfg = cfg;
    stochastic_cfg["stochastic_latent"] = true;
    auto stochastic = ModelArchitectures::create("vae_text", stochastic_cfg);
    stochastic->allocateParams();
    stochastic->initializeWeights("xavier", 17);
    auto *stochastic_vae = dynamic_cast<VAETextModel *>(stochastic.get());
    const auto stable_first = stochastic_vae->evaluateReconstruction(text);
    const auto stable_second = stochastic_vae->evaluateReconstruction(text);
    TASSERT_TRUE(stable_first.cross_entropy == stable_second.cross_entropy);
    bool rejected_padding = false;
    try {
        (void)vae->evaluateReconstruction(std::vector<int>(4, 0));
    } catch (const std::invalid_argument &) {
        rejected_padding = true;
    }
    TASSERT_TRUE(rejected_padding);

    // Full-model and standalone decoder must use identical attention contracts.
    const auto checkpoint = std::filesystem::temp_directory_path() / "mimir_vae_text_context_test";
    std::filesystem::remove_all(checkpoint);
    Mimir::Serialization::SaveOptions save;
    save.format = Mimir::Serialization::CheckpointFormat::RawFolder;
    save.save_encoder = save.save_tokenizer = false;
    std::string error;
    TASSERT_TRUE(Mimir::Serialization::save_checkpoint(*model, checkpoint.string(), save, &error));
    const auto full = model->forwardPassNamedView({}, {{"text_ids", text}}, false);
    const auto latent = model->getTensor("vae_text/mu");
    auto decoder = ModelArchitectures::create("vae_text_decode", cfg);
    decoder->allocateParams();
    Mimir::Serialization::LoadOptions load;
    load.format = save.format;
    load.load_encoder = load.load_tokenizer = false;
    load.apply_model_config = false;
    load.strict_mode = false;
    TASSERT_TRUE(
        Mimir::Serialization::load_checkpoint(*decoder, checkpoint.string(), load, &error));
    const auto decoded = decoder->forwardPassNamedView({{"__input__", latent}}, {}, false);
    TASSERT_TRUE(decoded.size() == 64);
    for (size_t i = 0; i < decoded.size(); ++i)
        TASSERT_NEAR(decoded[i], full[i], 1e-5f);
    std::filesystem::remove_all(checkpoint);
    std::cout << "learning_loss=" << initial_loss << " -> " << final_loss
              << " reversed=" << reversed_loss << "\n";

    // Natural prompts -> logits; human annotated concept/theme triplets -> mu gradients.
    auto correlation_cfg = cfg;
    correlation_cfg.update({{"vocab_size", 128},
                            {"seq_len", 8},
                            {"text_mask_ratio", 0.},
                            {"correlation_margin", 0.4},
                            {"content_weight", 0.}});
    auto correlated = ModelArchitectures::create("vae_text", correlation_cfg);
    Tokenizer tokenizer(128);
    tokenizer.ensureVocabFromText("le chat dort le chien court la pluie tombe le soleil brille");
    correlated->setTokenizer(tokenizer);
    correlated->allocateParams();
    correlated->initializeWeights("xavier", 73);
    auto *text_api = dynamic_cast<VAETextModel *>(correlated.get());
    const auto logits = text_api->promptLogits("le chat dort");
    TASSERT_TRUE(logits.size() == 8 * 128);
    const auto direct = correlated->forwardPassNamedView(
        {}, {{"text_ids", text_api->encodePrompt("le chat dort")}}, false);
    TASSERT_TRUE(std::equal(logits.begin(), logits.end(), direct.begin()));
    TASSERT_TRUE(text_api->promptLogits("le chat dort") == logits);
    bool rejected_empty = false, rejected_long = false;
    try {
        text_api->promptLogits("  ");
    } catch (const std::invalid_argument &) {
        rejected_empty = true;
    }
    try {
        text_api->promptLogits("le chat dort le chat dort le chat dort le chat dort");
    } catch (const std::invalid_argument &) {
        rejected_long = true;
    }
    TASSERT_TRUE(rejected_empty && rejected_long);
    const json probes = json::array({{{"kind", "concept"},
                                      {"anchor", "le chat dort"},
                                      {"positive", "le chien dort"},
                                      {"negative", "la pluie tombe"}},
                                     {{"kind", "theme"},
                                      {"anchor", "la pluie tombe"},
                                      {"positive", "le soleil brille"},
                                      {"negative", "le chien court"}}});
    correlated->zeroGradients();
    const auto before = text_api->correlationPass(probes);
    TASSERT_TRUE(before.at("evaluation_only") == true);
    const auto training_report = text_api->correlationPass(probes, true);
    TASSERT_TRUE(training_report.at("evaluation_only") == false);
    auto *mu_layer = correlated->getLayerByName("vae_text/mu");
    // Check a nonzero encoder derivative against finite differences.
    size_t parameter = 0;
    for (size_t i = 1; i < mu_layer->grad_weights.size(); ++i)
        if (std::abs(mu_layer->grad_weights[i]) > std::abs(mu_layer->grad_weights[parameter]))
            parameter = i;
    const float triplet_analytic = mu_layer->grad_weights[parameter];
    TASSERT_TRUE(std::isfinite(triplet_analytic) && std::abs(triplet_analytic) > 1e-7f);
    const float original_parameter = mu_layer->getWeights()[parameter];
    mu_layer->getWeights()[parameter] = original_parameter + epsilon;
    const double plus = text_api->correlationPass(probes).at("loss").get<double>();
    mu_layer->getWeights()[parameter] = original_parameter - epsilon;
    const double minus = text_api->correlationPass(probes).at("loss").get<double>();
    mu_layer->getWeights()[parameter] = original_parameter;
    TASSERT_NEAR(triplet_analytic, (plus - minus) / (2 * epsilon), 2e-3);
    const auto correlation_gradients = mu_layer->grad_weights;
    (void)text_api->correlationPass(probes);
    TASSERT_TRUE(correlation_gradients == mu_layer->grad_weights);
    Optimizer correlation_optimizer;
    for (int step = 0; step < 60; ++step) {
        correlated->zeroGradients();
        text_api->correlationPass(probes, true);
        correlated->optimizerStep(correlation_optimizer, 0.001f);
    }
    const auto after = text_api->correlationPass(probes);
    TASSERT_TRUE(after.at("loss").get<double>() < before.at("loss").get<double>() * 0.5);
    correlated->modelConfig["correlation_train"] = probes;
    correlated->modelConfig["reinforce_weight"] = 0.05;
    Model::TrainStepRequest correlated_request;
    const auto natural_ids = text_api->encodePrompt("le chat dort");
    correlated_request.int_inputs["text_ids"] = &natural_ids;
    correlated_request.optimizer = &correlation_optimizer;
    correlated_request.learning_rate = 0.001f;
    const auto joint = correlated->trainStep(correlated_request);
    TASSERT_TRUE(joint && std::isfinite(joint->loss) && joint->metrics.count("correlation_loss"));
    TASSERT_TRUE(std::isfinite(joint->metrics.at("reinforce_policy_loss")));
    TASSERT_TRUE(joint->metrics.at("reinforce_reward") >= -1 &&
                 joint->metrics.at("reinforce_reward") <= 1);
    // Policy refinement must contribute an actual finite encoder/decoder gradient.
    correlated->modelConfig["correlation_train"] = json::array();
    correlated_request.mode = Model::TrainStepMode::Accumulate;
    correlated->modelConfig["reinforce_weight"] = 0.;
    correlated->zeroGradients();
    correlated->trainStep(correlated_request);
    std::vector<std::vector<float>> without_policy;
    for (const auto &layer : correlated->getLayers())
        without_policy.push_back(layer.grad_weights);
    correlated->modelConfig["reinforce_weight"] = 0.5;
    correlated->zeroGradients();
    const auto with_policy = correlated->trainStep(correlated_request);
    double policy_difference = 0;
    for (size_t i = 0; i < without_policy.size(); ++i) {
        const auto &gradient = correlated->getLayers()[i].grad_weights;
        for (size_t j = 0; j < gradient.size(); ++j) {
            TASSERT_TRUE(std::isfinite(gradient[j]));
            policy_difference += std::abs(gradient[j] - without_policy[i][j]);
        }
    }
    TASSERT_TRUE(policy_difference > 1e-6);
    TASSERT_TRUE(with_policy && std::isfinite(with_policy->loss));
    std::cout << "VAE_TEXT_CORRELATION_OK loss=" << before.at("loss") << " -> " << after.at("loss")
              << "\n";

    // Serialized old topology remains rebuildable without new parameters.
    auto legacy = cfg;
    legacy["type"] = "vae_text";
    legacy.erase("text_context_version");
    legacy.erase("contextual_encoding");
    auto old = ModelArchitectures::create("vae_text", legacy);
    TASSERT_TRUE(!old->getLayerByName("vae_text/enc/position"));
    TASSERT_TRUE(!old->getLayerByName("vae_text/content/head"));
    std::cout << "VAE_TEXT_CONTEXT_OK\n";
    return 0;
}
