#include "test_utils.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include "Serialization/Serialization.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace {
struct Example {
    std::vector<float> sample, epsilon, embedding, signal, noise;
    std::vector<int> ids;
    int timestep = 0;
};

std::vector<float> timeEmbedding(int timestep, int dimension) {
    std::vector<float> result(dimension);
    for (int i = 0; i < dimension / 2; ++i) {
        const float angle = timestep * std::exp(-std::log(10000.f) * i / (dimension / 2 - 1));
        result[i] = std::sin(angle);
        result[i + dimension / 2] = std::cos(angle);
    }
    return result;
}

double rms(const std::vector<float> &values) {
    double sum = 0;
    for (float value : values)
        sum += double(value) * value;
    return values.empty() ? 0 : std::sqrt(sum / values.size());
}

double mse(const std::vector<float> &actual, const std::vector<float> &target) {
    double sum = 0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double difference = double(actual[i]) - target[i];
        sum += difference * difference;
    }
    return sum / target.size();
}

std::vector<float> predict(LumenLatentDiffusionModel &model, const Example &example,
                           bool wrong_prompt = false) {
    auto ids = example.ids;
    if (wrong_prompt)
        ids[0] = ids[0] == 3 ? 5 : 3;
    return model.forwardPassNamed({{"__input__", example.sample},
                                   {"timestep", example.embedding},
                                   {"diffusion_signal_scale", example.signal},
                                   {"diffusion_noise_scale", example.noise}},
                                  {{"text_ids", ids}}, false);
}

Model::TrainStepRequest request(const Example &example, Optimizer &optimizer) {
    Model::TrainStepRequest result;
    result.float_inputs = {{"__input__", &example.sample},
                           {"timestep", &example.embedding},
                           {"diffusion_signal_scale", &example.signal},
                           {"diffusion_noise_scale", &example.noise}};
    result.int_inputs = {{"text_ids", &example.ids}};
    result.target = &example.epsilon;
    result.optimizer = &optimizer;
    result.learning_rate = .002f;
    return result;
}
}

int main() {
    configureNativeRuntimeTest();
    Model::setFrameworkLogsSuppressed(true);
    LumenLatentDiffusionModel::Config cfg;
    cfg.image_w = cfg.latent_w = 4;
    cfg.image_h = cfg.latent_h = 4;
    cfg.image_c = cfg.latent_c = 3;
    cfg.patch_size = 1;
    cfg.hidden_size = 16;
    cfg.depth = 2;
    cfg.mlp_ratio = 2;
    cfg.vocab_size = 16;
    cfg.text_seq_len = 1;
    cfg.text_layers = 1;
    cfg.num_heads = 2;
    LumenLatentDiffusionModel model;
    model.buildFromConfig(cfg);
    model.allocateParams();
    TASSERT_TRUE(model.modelConfig["architecture_version"] == 7);
    // Legacy weight-only imports skip global initialization. Added parameters
    // must already have usable values immediately after allocation.
    for (const char *name : {"lumen/text/context_norm", "lumen/time/block_norm"}) {
        const auto *allocated_norm = model.getLayerByName(name);
        TASSERT_TRUE(allocated_norm != nullptr);
        for (int i = 0; i < cfg.hidden_size; ++i) {
            TASSERT_NEAR(allocated_norm->getWeights()[i], 1.f, 1e-7f);
            TASSERT_NEAR(allocated_norm->getWeights()[i + cfg.hidden_size], 0.f, 1e-7f);
        }
    }
    for (const char *name : {"lumen/dit/block1/self_gate", "lumen/dit/block1/cross_gate",
                             "lumen/dit/block1/mlp_gate", "lumen/dit/block1/time_gate"}) {
        const auto *gate = model.getLayerByName(name);
        TASSERT_TRUE(gate != nullptr);
        for (size_t i = 0; i < gate->getWeightsSize(); ++i)
            TASSERT_NEAR(gate->getWeights()[i], .1f, 1e-7f);
    }
    model.initializeWeights("xavier", 42);
    model.modelConfig["inference_output_tensor"] = "x";
    model.modelConfig["grad_clip_norm"] = 5.f;

    // Two fixed image/token associations, three noise levels and several Gaussian
    // draws. This deliberately tests bounded overfitting, not image generation quality.
    std::vector<Example> examples;
    constexpr std::array<int, 3> timesteps{100, 500, 950};
    for (unsigned seed = 0; seed < 4; ++seed) {
        std::mt19937 random(1000 + seed);
        std::normal_distribution<float> gaussian;
        std::vector<float> epsilon(4 * 4 * 3);
        for (auto &value : epsilon)
            value = gaussian(random);
        for (int timestep : timesteps) {
            double alpha = 1.;
            for (int t = 0; t <= timestep; ++t)
                alpha *= 1. - cfg.beta_start -
                         double(t) / (cfg.diffusion_steps - 1) * (cfg.beta_end - cfg.beta_start);
            for (int image = 0; image < 2; ++image) {
                Example example;
                example.timestep = timestep;
                example.epsilon = epsilon;
                example.embedding = timeEmbedding(timestep, cfg.hidden_size);
                example.signal = {float(std::sqrt(alpha))};
                example.noise = {float(std::sqrt(1. - alpha))};
                example.ids = {image ? 5 : 3};
                example.sample.resize(epsilon.size());
                for (size_t i = 0; i < epsilon.size(); ++i) {
                    const float clean =
                        (image ? 1.f : -1.f) * (.35f + .2f * std::sin(float(i) * .5f));
                    example.sample[i] = example.signal[0] * clean + example.noise[0] * epsilon[i];
                }
                examples.push_back(std::move(example));
            }
        }
    }
    // Keep these Gaussian draws out of optimization entirely. At high noise,
    // epsilon prediction should learn the input-dependent map, not memorize the
    // four training noise tensors or converge to a zero prediction.
    std::vector<Example> held_out;
    for (unsigned seed = 0; seed < 3; ++seed) {
        std::mt19937 random(9000 + seed);
        std::normal_distribution<float> gaussian;
        std::vector<float> epsilon(4 * 4 * 3);
        for (auto &value : epsilon)
            value = gaussian(random);
        for (int image = 0; image < 2; ++image) {
            Example example = examples[size_t(4 + image)]; // t950, matching clean image.
            example.epsilon = epsilon;
            for (size_t i = 0; i < epsilon.size(); ++i) {
                const float clean = (image ? 1.f : -1.f) * (.35f + .2f * std::sin(float(i) * .5f));
                example.sample[i] = example.signal[0] * clean + example.noise[0] * epsilon[i];
            }
            held_out.push_back(std::move(example));
        }
    }
    double held_out_baseline = 0;
    for (const auto &example : held_out)
        held_out_baseline += rms(example.epsilon) * rms(example.epsilon);
    held_out_baseline /= held_out.size();
    // Check the production depth independently from the tiny learning fixture.
    // Temporal projections may grow during learning; normalization plus gates
    // must keep their content injection bounded before it reaches the residual.
    {
        auto deep_cfg = cfg;
        deep_cfg.depth = 8;
        LumenLatentDiffusionModel deep;
        deep.buildFromConfig(deep_cfg);
        deep.allocateParams();
        deep.initializeWeights("xavier", 42);
        deep.modelConfig["inference_output_tensor"] = "x";
        const auto before_growth = predict(deep, examples.back());
        std::vector<float> summed_time(size_t(cfg.hidden_size), 0.f);
        for (int block = 1; block <= deep_cfg.depth; ++block) {
            const auto &scaled =
                deep.getTensor("lumen/dit/block" + std::to_string(block) + "/time_scaled");
            TASSERT_TRUE(scaled.size() == size_t(cfg.hidden_size));
            TASSERT_TRUE(rms(scaled) <= .10001);
            for (size_t i = 0; i < scaled.size(); ++i)
                summed_time[i] += scaled[i];
        }
        TASSERT_TRUE(rms(summed_time) <= .8001);
        TASSERT_TRUE(rms(deep.getTensor("lumen/dit/block8/out")) < 5.);
        auto *packed_time = deep.getLayerByName("lumen/time/block_projection");
        const double packed_rms_before = rms(deep.getTensor("lumen/time/blocks_packed"));
        for (size_t i = 0; i < packed_time->getWeightsSize(); ++i)
            packed_time->getWeights()[i] *= 100.f;
        const auto after_growth = predict(deep, examples.back());
        TASSERT_TRUE(rms(deep.getTensor("lumen/time/blocks_packed")) > 99. * packed_rms_before);
        TASSERT_TRUE(rms(deep.getTensor("lumen/time/blocks_normalized")) < 1.001);
        TASSERT_TRUE(mse(before_growth, after_growth) < 1e-6);
        std::cout << "TEMPORAL_CONDITIONING_BOUND sum_rms=" << rms(summed_time)
                  << " projection_growth_mse=" << mse(before_growth, after_growth) << '\n';
    }
    double baseline = 0, initial = 0;
    for (const auto &example : examples) {
        initial += mse(predict(model, example), example.epsilon);
        baseline += rms(example.epsilon) * rms(example.epsilon);
    }
    initial /= examples.size();
    baseline /= examples.size();
    TASSERT_TRUE(rms(model.getTensor("lumen/text/context_normalized")) < 1.1);
    TASSERT_TRUE(rms(model.getTensor("lumen/dit/block2/out")) < 4.);
    auto *positions = model.getLayerByName("lumen/dit/position");
    TASSERT_TRUE(positions && positions->trainable_parameter);
    for (const char *name : {"lumen/dit/block1/self_gate", "lumen/dit/block1/cross_gate",
                             "lumen/dit/block1/mlp_gate", "lumen/dit/block1/time_gate"}) {
        const auto *gate = model.getLayerByName(name);
        TASSERT_TRUE(gate && gate->trainable_parameter);
        for (size_t i = 0; i < gate->getWeightsSize(); ++i)
            TASSERT_NEAR(gate->getWeights()[i], .1f, 1e-7f);
    }
    Optimizer optimizer;
    optimizer.type = OptimizerType::ADAM;
    optimizer.decay_strategy = LRDecayStrategy::NONE;
    optimizer.weight_decay = 0;
    auto gradient_request = request(examples.front(), optimizer);
    gradient_request.mode = Model::TrainStepMode::Accumulate;
    model.zeroGradients();
    const auto first = model.trainStep(gradient_request);
    TASSERT_TRUE(first && std::isfinite(first->loss));
    TASSERT_TRUE(rms(positions->grad_weights) > 1e-8);
    TASSERT_TRUE(rms(model.getLayerByName("lumen/text/context_norm")->grad_weights) > 1e-8);
    TASSERT_TRUE(rms(model.getLayerByName("lumen/time/block_norm")->grad_weights) > 1e-8);
    for (const char *name : {"lumen/dit/block1/self_gate", "lumen/dit/block1/cross_gate",
                             "lumen/dit/block1/mlp_gate", "lumen/dit/block1/time_gate"})
        TASSERT_TRUE(rms(model.getLayerByName(name)->grad_weights) > 1e-8);

    // Cross gates repeat across patches; temporal gates broadcast through Add.
    // Both must sum the exact adjoint over the spatial token dimension.
    for (const char *name : {"lumen/dit/block1/cross_gate", "lumen/dit/block1/time_gate"}) {
        auto *differentiated_gate = model.getLayerByName(name);
        size_t coefficient = 0;
        for (size_t i = 1; i < differentiated_gate->grad_weights.size(); ++i)
            if (std::abs(differentiated_gate->grad_weights[i]) >
                std::abs(differentiated_gate->grad_weights[coefficient]))
                coefficient = i;
        const float analytical = differentiated_gate->grad_weights[coefficient];
        const float original = differentiated_gate->getWeights()[coefficient];
        constexpr float perturbation = .001f;
        differentiated_gate->getWeights()[coefficient] = original + perturbation;
        const double plus = mse(predict(model, examples.front()), examples.front().epsilon);
        differentiated_gate->getWeights()[coefficient] = original - perturbation;
        const double minus = mse(predict(model, examples.front()), examples.front().epsilon);
        differentiated_gate->getWeights()[coefficient] = original;
        const double numeric = (plus - minus) / (2 * perturbation);
        std::cout << "GATE_GRADIENT name=" << name << " analytical=" << analytical
                  << " numeric=" << numeric << '\n';
        TASSERT_TRUE(std::abs(analytical - numeric) < 5e-5 + .02 * std::abs(analytical));
    }
    TASSERT_TRUE(optimizer.step == 0);

    // Alternate associations and noise levels; keep the fixture deterministic.
    for (int epoch = 0; epoch < 40; ++epoch) {
        for (size_t offset = 0; offset < examples.size(); ++offset) {
            const size_t index = (offset + size_t(epoch) * 7) % examples.size();
            const auto result = model.trainStep(request(examples[index], optimizer));
            TASSERT_TRUE(result && std::isfinite(result->loss) && std::isfinite(result->grad_norm));
        }
    }
    std::array<double, 3> final{}, wrong{};
    std::array<int, 3> counts{};
    for (const auto &example : examples) {
        const size_t level = size_t(
            std::find(timesteps.begin(), timesteps.end(), example.timestep) - timesteps.begin());
        final[level] += mse(predict(model, example), example.epsilon);
        wrong[level] += mse(predict(model, example, true), example.epsilon);
        ++counts[level];
    }
    double final_average = 0;
    for (size_t level = 0; level < final.size(); ++level) {
        final[level] /= counts[level];
        wrong[level] /= counts[level];
        final_average += final[level] / final.size();
        std::cout << "DENOISER_LEARNING timestep=" << timesteps[level] << " mse=" << final[level]
                  << " wrong_prompt_mse=" << wrong[level] << '\n';
        TASSERT_TRUE(final[level] < .4 * baseline);
    }
    std::cout << "DENOISER_LEARNING initial=" << initial << " zero_baseline=" << baseline
              << " final=" << final_average << '\n';
    TASSERT_TRUE(final_average < .2 * baseline);
    TASSERT_TRUE(final_average < .2 * initial);
    TASSERT_TRUE(wrong[0] > final[0] + .1);

    double held_out_mse = 0;
    for (const auto &example : held_out)
        held_out_mse += mse(predict(model, example), example.epsilon);
    held_out_mse /= held_out.size();
    std::cout << "HELD_OUT_NOISE optimizer=adam timestep=950 mse=" << held_out_mse
              << " zero_baseline=" << held_out_baseline << '\n';
    TASSERT_TRUE(held_out_mse < .5 * held_out_baseline);

    // Also cover the optimizer used by the real run. Its native warmup is the
    // only schedule here; the Lua/Viz ownership contract has a separate test.
    {
        LumenLatentDiffusionModel lion_model;
        lion_model.buildFromConfig(cfg);
        lion_model.allocateParams();
        lion_model.initializeWeights("xavier", 42);
        lion_model.modelConfig["inference_output_tensor"] = "x";
        lion_model.modelConfig["grad_clip_norm"] = 5.f;
        Optimizer lion;
        lion.type = OptimizerType::LION;
        lion.decay_strategy = LRDecayStrategy::NONE;
        lion.warmup_steps = 20;
        lion.initial_lr = .0005f;
        lion.weight_decay = 0;
        for (int epoch = 0; epoch < 80; ++epoch) {
            for (size_t offset = 0; offset < examples.size(); ++offset) {
                const auto &example = examples[(offset + size_t(epoch) * 7) % examples.size()];
                auto lion_request = request(example, lion);
                lion_request.learning_rate = lion.initial_lr;
                const auto update = lion.step;
                const auto result = lion_model.trainStep(lion_request);
                TASSERT_TRUE(result && std::isfinite(result->loss));
                const float expected_lr =
                    lion.initial_lr * std::min(1.f, float(update + 1) / lion.warmup_steps);
                TASSERT_NEAR(lion_model.getLastAppliedLearningRate(), expected_lr, 1e-10f);
            }
        }
        double lion_mse = 0, lion_wrong = 0;
        for (const auto &example : examples) {
            lion_mse += mse(predict(lion_model, example), example.epsilon);
            lion_wrong += mse(predict(lion_model, example, true), example.epsilon);
        }
        lion_mse /= examples.size();
        lion_wrong /= examples.size();
        std::cout << "LION_DENOISER_LEARNING final=" << lion_mse << " wrong_prompt=" << lion_wrong
                  << '\n';
        TASSERT_TRUE(lion_mse < .2 * baseline);
        TASSERT_TRUE(lion_wrong > 1.5 * lion_mse);
        double lion_held_out = 0;
        for (const auto &example : held_out)
            lion_held_out += mse(predict(lion_model, example), example.epsilon);
        lion_held_out /= held_out.size();
        std::cout << "HELD_OUT_NOISE optimizer=lion timestep=950 mse=" << lion_held_out
                  << " zero_baseline=" << held_out_baseline << '\n';
        TASSERT_TRUE(lion_held_out < .5 * held_out_baseline);
    }

    // Corrected graph, learned positions and gates must survive a strict reload.
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("mimir-lumen-learning-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto before = predict(model, examples.front());
    Mimir::Serialization::SaveOptions save;
    save.format = Mimir::Serialization::CheckpointFormat::RawFolder;
    save.save_encoder = false;
    save.save_tokenizer = false;
    std::string error;
    TASSERT_TRUE(Mimir::Serialization::save_checkpoint(model, directory.string(), save, &error));
    LumenLatentDiffusionModel restored;
    restored.buildFromConfig(cfg);
    restored.allocateParams();
    Mimir::Serialization::LoadOptions load;
    load.format = Mimir::Serialization::CheckpointFormat::RawFolder;
    load.load_encoder = false;
    load.load_tokenizer = false;
    TASSERT_TRUE(Mimir::Serialization::load_checkpoint(restored, directory.string(), load, &error));
    TASSERT_TRUE(restored.getLayerByName("lumen/dit/position")->trainable_parameter);
    TASSERT_TRUE(restored.getLayerByName("lumen/dit/block1/cross_gate")->trainable_parameter);
    const auto after = predict(restored, examples.front());
    TASSERT_TRUE(before.size() == after.size());
    for (size_t i = 0; i < before.size(); ++i)
        TASSERT_NEAR(before[i], after[i], 1e-6f);
    // Native permissive imports can restore old metadata onto the caller-built
    // graph. Repair both generations without resetting the existing learned values.
    for (int legacy_version : {5, 6}) {
        restored.modelConfig["architecture_version"] = legacy_version;
        restored.modelConfig.erase("constant_initializers");
        if (legacy_version == 5)
            restored.getLayerByName("lumen/dit/position")->trainable_parameter = false;
        restored.getLayerByName("lumen/time/split_blocks")->inputs = {"lumen/time/blocks_packed"};
        for (int block = 1; block <= cfg.depth; ++block) {
            const std::string prefix = "lumen/dit/block" + std::to_string(block);
            restored.getLayerByName(prefix + "/add_time")->inputs.back() =
                "lumen/time/blocks_" + std::to_string(block - 1);
            if (legacy_version == 5) {
                restored.getLayerByName(prefix + "/cross_attention")->inputs[1] =
                    "lumen/text/context";
                for (const std::string branch : {"self", "cross", "mlp"})
                    restored.getLayerByName(prefix + "/add_" + branch)->inputs.back() =
                        prefix + "/" + branch + "_out";
            }
        }
        const auto repaired = predict(restored, examples.front());
        TASSERT_TRUE(restored.modelConfig["architecture_version"] == 7);
        TASSERT_TRUE(restored.getLayerByName("lumen/dit/position")->trainable_parameter);
        for (size_t i = 0; i < before.size(); ++i)
            TASSERT_NEAR(before[i], repaired[i], 1e-6f);
    }
    std::filesystem::remove_all(directory);
    std::cout << "LUMEN_DENOISER_LEARNING_OK\n";
    return 0;
}
