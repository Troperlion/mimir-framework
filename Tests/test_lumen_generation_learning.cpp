#include "test_utils.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include "Sampling/Registry.hpp"
#include <random>
#include <array>

namespace {
std::vector<float> embedding(int t, int dim) {
    std::vector<float> result(dim);
    for (int i = 0; i < dim / 2; ++i) {
        float angle = t * std::exp(-std::log(10000.f) * i / std::max(1, dim / 2 - 1));
        result[i] = std::sin(angle);
        result[i + dim / 2] = std::cos(angle);
    }
    return result;
}
double mse(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size())
        throw std::runtime_error("shape mismatch");
    double sum = 0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += std::pow(double(a[i]) - b[i], 2);
    return sum / a.size();
}
}
int main() {
    configureNativeRuntimeTest();
    Model::setFrameworkLogsSuppressed(true);
    Tokenizer tokenizer(7);
    tokenizer.setMaxVocab(32);
    tokenizer.ensureVocabFromText("red blue");
    LumenLatentDiffusionModel::Config cfg;
    cfg.image_w = cfg.image_h = cfg.latent_w = cfg.latent_h = 4;
    cfg.image_c = cfg.latent_c = 3;
    cfg.patch_size = 2;
    cfg.hidden_size = 32;
    cfg.depth = 2;
    cfg.num_heads = 4;
    cfg.mlp_ratio = 2;
    cfg.text_layers = 1;
    cfg.vocab_size = 32;
    cfg.text_seq_len = 3;
    cfg.prediction_type =
        std::getenv("MIMIR_TEST_PREDICTION") ? std::getenv("MIMIR_TEST_PREDICTION") : "sample";
    LumenLatentDiffusionModel model;
    model.buildFromConfig(cfg);
    model.setTokenizer(tokenizer);
    model.allocateParams();
    model.initializeWeights("xavier", 42);
    model.modelConfig["inference_output_tensor"] = "x";
    model.modelConfig["grad_clip_norm"] = 5.f;
    std::array<std::string, 2> prompts{"red", "blue"};
    std::array<std::vector<float>, 2> clean, hwc;
    std::array<std::vector<int>, 2> ids;
    for (int p = 0; p < 2; ++p) {
        ids[p] = tokenizer.tokenize(prompts[p]);
        clean[p].resize(48);
        hwc[p].resize(48);
        std::cout << "TRAIN_IDS " << prompts[p];
        for (int id : ids[p])
            std::cout << ' ' << id;
        std::cout << std::endl;
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 16; ++i) {
                float value = (c == (p ? 2 : 0) ? .6f : -.6f) + .08f * std::sin(float(i));
                clean[p][c * 16 + i] = value;
                hwc[p][i * 3 + c] = value;
            }
    }
    TASSERT_TRUE(ids[0] != ids[1]);
    std::vector<float> alpha(cfg.diffusion_steps);
    double cumulative = 1;
    for (int t = 0; t < cfg.diffusion_steps; ++t) {
        cumulative *= 1 - cfg.beta_start -
                      double(t) / (cfg.diffusion_steps - 1) * (cfg.beta_end - cfg.beta_start);
        alpha[t] = cumulative;
    }
    const bool lion = std::getenv("MIMIR_TEST_OPTIMIZER") &&
                      std::string(std::getenv("MIMIR_TEST_OPTIMIZER")) == "lion";
    Optimizer opt;
    opt.type = lion ? OptimizerType::LION : OptimizerType::ADAM;
    opt.weight_decay = 0;
    const float learning_rate = lion ? .0005f : .001f;
    if (lion) {
        opt.initial_lr = learning_rate;
        opt.warmup_steps = 20;
        opt.decay_strategy = LRDecayStrategy::NONE;
    }
    std::mt19937 rng(123);
    std::normal_distribution<float> gaussian;
    double accumulated_loss = 0;
    for (int step = 0; step < 4000; ++step) {
        const int p = step % 2, t = rng() % cfg.diffusion_steps;
        std::vector<float> noise(48), sample(48), time = embedding(t, 32);
        std::vector<float> signal{std::sqrt(alpha[t])}, sigma{std::sqrt(1 - alpha[t])};
        for (size_t i = 0; i < 48; ++i) {
            noise[i] = gaussian(rng);
            sample[i] = signal[0] * clean[p][i] + sigma[0] * noise[i];
        }
        Model::TrainStepRequest request;
        request.optimizer = &opt;
        request.learning_rate = learning_rate;
        request.target = &noise;
        request.float_inputs = {{"__input__", &sample},
                                {"timestep", &time},
                                {"diffusion_signal_scale", &signal},
                                {"diffusion_noise_scale", &sigma},
                                {"clean_latent_target", &clean[p]}};
        request.int_inputs = {{"text_ids", &ids[p]}};
        auto result = model.trainStep(request);
        TASSERT_TRUE(result && std::isfinite(result->loss));
        accumulated_loss += result->loss;
        if ((step + 1) % 1000 == 0) {
            std::cout << "TRAIN step=" << step + 1 << " mean_loss=" << accumulated_loss / 1000
                      << std::endl;
            accumulated_loss = 0;
        }
    }
    TASSERT_TRUE(!model.hasTensor("clean_latent_target"));
    for (int seed : {9001, 9002, 9003})
        for (int p = 0; p < 2; ++p) {
            model.generate(prompts[p], seed, 32, 1.f);
            TASSERT_TRUE(model.getTensorInt("text_ids") == ids[p]);
            const auto generated = model.getTensor("z");
            double correct = mse(generated, hwc[p]), wrong = mse(generated, hwc[1 - p]);
            std::cout << "GENERATED seed=" << seed << " prompt=" << prompts[p] << " mse=" << correct
                      << " wrong_mse=" << wrong << '\n';
            TASSERT_TRUE(correct < .10 && correct < wrong * .25);
        }
    for (const auto *sampler : {"euler", "heun", "dpmpp_2m", "dpmpp_2m_sde"}) {
        auto options =
            Mimir::Sampling::Registry::resolve({{"sampler", sampler}, {"scheduler", "karras"}});
        model.generate("blue", 9004, 32, 1.f, {}, &options);
        const double error = mse(model.getTensor("z"), hwc[1]);
        std::cout << "GENERATED sampler=" << sampler << " mse=" << error << '\n';
        TASSERT_TRUE(error < .10);
    }
    std::cout << "LUMEN_GENERATION_LEARNING_OK\n";
}
