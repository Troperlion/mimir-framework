// Read-only ablations of a trained Lumen checkpoint. No dataset or optimizer.
#include "test_utils.hpp"
#include "Models/Diffusion/LumenLatentDiffusionModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"
#include "stb_image.h"
#include <fstream>
#include <random>
#include <numeric>

using json = nlohmann::json;
namespace {
class ConditioningProbe : public LumenLatentDiffusionModel {
  public:
    using LumenLatentDiffusionModel::encodeImage;
    using LumenLatentDiffusionModel::decodeImage;
};
double rms(const std::vector<float> &x) {
    double sum = 0;
    for (float v : x) {
        if (!std::isfinite(v))
            throw std::runtime_error("nonfinite activation");
        sum += double(v) * v;
    }
    return x.empty() ? 0 : std::sqrt(sum / x.size());
}
double distance(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty())
        throw std::runtime_error("incompatible comparison");
    double sum = 0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += std::pow(double(a[i]) - b[i], 2);
    return std::sqrt(sum / a.size());
}
json stats(const std::vector<float> &x) {
    if (x.empty())
        throw std::runtime_error("missing activation (disable fusion/buffer reuse)");
    return {{"count", x.size()},
            {"rms", rms(x)},
            {"mean", std::accumulate(x.begin(), x.end(), 0.) / x.size()},
            {"min", *std::min_element(x.begin(), x.end())},
            {"max", *std::max_element(x.begin(), x.end())}};
}
struct Snapshot {
    std::vector<float> epsilon, context, hidden;
    json reflection;
    size_t tokens;
};
std::vector<float> pool(const std::vector<float> &x, size_t tokens) {
    if (!tokens || x.size() % tokens)
        throw std::runtime_error("invalid token geometry");
    std::vector<float> result(x.size() / tokens, 0);
    for (size_t i = 0; i < x.size(); ++i)
        result[i % result.size()] += x[i] / tokens;
    return result;
}
}
int main(int argc, char **argv) try {
    if (argc != 3 && argc != 4)
        throw std::runtime_error(
            "usage: Bench.LumenConditioning CHECKPOINT REPORT.json [IMAGE_CASES.json]");
    configureNativeRuntimeTest();
    for (auto key : {"MIMIR_DISABLE_CUDA", "MIMIR_DISABLE_ROCM", "MIMIR_DISABLE_OPENCL",
                     "MIMIR_DISABLE_VULKAN"})
        setTestEnvironment(key, "1");
    for (auto key : {"MIMIR_ENABLE_PLANNER", "MIMIR_PLANNER_FUSION", "MIMIR_ENABLE_FUSION_TRAIN",
                     "MIMIR_PLANNER_BUFFER_REUSE"})
        setTestEnvironment(key, "0");
    setTestEnvironment("MIMIR_RUNTIME", "cpu");
    Model::setFrameworkLogsSuppressed(true);
    const std::string path = argv[1];
    std::ifstream input(path + "/model/architecture.json");
    json arch;
    input >> arch;
    auto config = arch.at("model_config");
    if (config.value("dtype", std::string()) == "F32")
        config["dtype"] = "float32";
    auto model = ModelArchitectures::create("lumen_diffusion", config);
    std::shared_ptr<ConditioningProbe> probe;
    if (argc == 4) {
        auto native_cfg = dynamic_cast<LumenLatentDiffusionModel &>(*model).getConfig();
        model.reset();
        probe = std::make_shared<ConditioningProbe>();
        probe->buildFromConfig(native_cfg);
        model = probe;
    }
    model->allocateParams();
    Mimir::Serialization::LoadOptions options;
    options.format = Mimir::Serialization::CheckpointFormat::RawFolder;
    options.load_optimizer = false;
    options.load_encoder = false;
    options.apply_model_config = false;
    std::string error;
    if (!Mimir::Serialization::load_checkpoint(*model, path, options, &error))
        throw std::runtime_error(error);
    model->modelConfig["inference_output_tensor"] = "x";
    auto cfg = model->modelConfig;
    const std::string prefix = "lumen/text/causal/causal_lm/";
    std::unordered_map<std::string, std::vector<float>> original;
    for (auto &layer : model->getMutableLayers())
        if (layer.getWeightsSize() && (layer.name.find(prefix + "reflection") == 0 ||
                                       layer.name == "lumen/text/causal_projection"))
            original[layer.name] = {layer.getWeights(),
                                    layer.getWeights() + layer.getWeightsSize()};
    auto ablate = [&](const std::string &mode) {
        for (auto &pair : original) {
            auto *layer = model->getLayerByName(pair.first);
            auto *weights = layer->getWeights();
            std::copy(pair.second.begin(), pair.second.end(), weights);
            bool zero = mode == "zero_context" && pair.first == "lumen/text/causal_projection";
            for (int step = 1; step <= cfg.value("text_causal_reflection_steps", 0); ++step)
                if ((mode == "no_reflection" || mode == "no_reflection" + std::to_string(step)) &&
                    pair.first == prefix + "reflection" + std::to_string(step) + "/proposal_out")
                    zero = true;
            if (zero)
                std::fill_n(weights, pair.second.size(), 0.f);
        }
    };
    auto forward = [&](const std::string &prompt, const std::vector<float> &noise, int timestep) {
        auto ids = model->getTokenizer().tokenizeBPE(prompt);
        if (ids.empty())
            ids.push_back(std::max(0, model->getTokenizer().getPadId()));
        int dim = cfg.at("hidden_size");
        std::vector<float> time(dim, 0);
        for (int i = 0; i < dim / 2; ++i) {
            double angle = timestep * std::exp(-std::log(10000.) * i / std::max(1, dim / 2 - 1));
            time[i] = std::sin(angle);
            time[i + dim / 2] = std::cos(angle);
        }
        Snapshot s;
        double cumulative = 1.;
        for (int t = 0; t <= timestep; ++t)
            cumulative *=
                1. - cfg.at("beta_start").get<double>() -
                double(t) / (cfg.at("diffusion_steps").get<int>() - 1) *
                    (cfg.at("beta_end").get<double>() - cfg.at("beta_start").get<double>());
        s.epsilon = model->forwardPassNamed(
            {{"__input__", noise},
             {"timestep", time},
             {"diffusion_signal_scale", {float(std::sqrt(cumulative))}},
             {"diffusion_noise_scale", {float(std::sqrt(1. - cumulative))}}},
            {{"text_ids", ids}}, false);
        s.context = model->getTensor("lumen/text/context");
        s.hidden = model->getTensor(prefix + "final_hidden");
        s.tokens = ids.size();
        (void)rms(s.epsilon);
        (void)rms(s.context);
        (void)rms(s.hidden);
        for (int step = 1; step <= cfg.value("text_causal_reflection_steps", 0); ++step) {
            auto p = prefix + "reflection" + std::to_string(step);
            auto *norm = model->getLayerByName(p + "/norm");
            const auto &base = model->getTensor(norm->inputs.at(0));
            s.reflection.push_back({{"step", step},
                                    {"gate", stats(model->getTensor(p + "/gate"))},
                                    {"update_relative_rms", rms(model->getTensor(p + "/update")) /
                                                                std::max(1e-12, rms(base))}});
        }
        return s;
    };
    json report = {{"checkpoint", path},
                   {"backend", "cpu"},
                   {"synthetic_latents", true},
                   {"quality_evaluation", false},
                   {"reflection", cfg.value("reflection", false)},
                   {"complete", false},
                   {"architecture_version", cfg.value("architecture_version", 0)},
                   {"results", json::array()}};
    std::vector<std::string> reflection_modes;
    for (int step = 1; step <= cfg.value("text_causal_reflection_steps", 0); ++step)
        reflection_modes.push_back("no_reflection" + std::to_string(step));
    reflection_modes.push_back("no_reflection");
    reflection_modes.push_back("zero_context");
    const std::vector<std::string> prompts = {"a red car on a road", "a blue car on a road",
                                              "a dog sleeping on grass", "a road on a red car", ""};
    for (int seed : {42, 1337}) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> gaussian;
        std::vector<float> noise(size_t(cfg.at("latent_w").get<int>()) *
                                 cfg.at("latent_h").get<int>() * cfg.at("latent_c").get<int>());
        for (auto &v : noise)
            v = gaussian(rng);
        for (int timestep : {100, 500, 950}) {
            std::vector<Snapshot> base;
            ablate("baseline");
            for (const auto &prompt : prompts)
                base.push_back(forward(prompt, noise, timestep));
            auto repeated = forward(prompts[0], noise, timestep);
            const double repeat_error = distance(base[0].epsilon, repeated.epsilon);
            if (repeat_error != 0.)
                throw std::runtime_error("nondeterministic baseline");
            for (size_t i = 0; i < prompts.size(); ++i) {
                const auto &s = base[i];
                json row = {
                    {"seed", seed},
                    {"timestep", timestep},
                    {"prompt", prompts[i]},
                    {"tokens", s.tokens},
                    {"hidden", stats(s.hidden)},
                    {"context", stats(s.context)},
                    {"epsilon", stats(s.epsilon)},
                    {"reflection", s.reflection},
                    {"repeat_baseline_absolute_epsilon_rms", repeat_error},
                    {"prompt_vs_empty_relative_epsilon_rms",
                     distance(s.epsilon, base.back().epsilon) / std::max(1e-12, rms(s.epsilon))}};
                row["prompt_vs_reference_relative_epsilon_rms"] =
                    distance(s.epsilon, base[0].epsilon) / std::max(1e-12, rms(base[0].epsilon));
                row["prompt_vs_reference_relative_pooled_context_rms"] =
                    distance(pool(s.context, s.tokens), pool(base[0].context, base[0].tokens)) /
                    std::max(1e-12, rms(pool(base[0].context, base[0].tokens)));
                for (const auto &mode : reflection_modes) {
                    ablate(mode);
                    auto changed = forward(prompts[i], noise, timestep);
                    row["ablations"][mode] = {
                        {"relative_epsilon_rms",
                         distance(s.epsilon, changed.epsilon) / std::max(1e-12, rms(s.epsilon))},
                        {"relative_context_rms",
                         distance(s.context, changed.context) / std::max(1e-12, rms(s.context))}};
                }
                report["results"].push_back(row);
                std::ofstream(argv[2]) << report.dump(2) << '\n';
                std::cerr << "probe seed=" << seed << " t=" << timestep << " prompt=" << i
                          << " complete\n";
            }
        }
    }
    ablate("baseline");
    if (argc == 4) {
        std::ifstream cases_input(argv[3]);
        json cases;
        cases_input >> cases;
        if (!cases.is_array() || cases.empty())
            throw std::runtime_error("image cases must be a nonempty array of {image, caption}");
        report["image_results"] = json::array();
        for (size_t index = 0; index < cases.size(); ++index) {
            const auto &item = cases[index];
            const std::string image_path = item.at("image");
            int width, height, channels;
            auto *pixels = stbi_load(image_path.c_str(), &width, &height, &channels, 3);
            if (!pixels)
                throw std::runtime_error("cannot decode " + image_path);
            const int w = cfg.at("image_w"), h = cfg.at("image_h");
            if (cfg.at("image_c").get<int>() != 3) {
                stbi_image_free(pixels);
                throw std::runtime_error("image probe requires RGB model");
            }
            std::vector<float> image(size_t(w) * h * 3);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    for (int c = 0; c < 3; ++c)
                        image[(size_t(y) * w + x) * 3 + c] =
                            pixels[(size_t(y * height / h) * width + x * width / w) * 3 + c] /
                                127.5f -
                            1.f;
            stbi_image_free(pixels);
            auto clean = probe->encodeImage(image);
            const auto oracle = probe->decodeImage(clean);
            report["codec_results"].push_back(
                {{"image", image_path},
                 {"calibrated_latent", stats(clean)},
                 {"decoded", stats(oracle)},
                 {"pixel_mse", std::pow(distance(oracle, image), 2)}});
            const std::string caption = item.at("caption");
            const std::string wrong = cases[(index + 1) % cases.size()].at("caption");
            for (int seed : {42, 1337}) {
                std::mt19937 rng(seed);
                std::normal_distribution<float> gaussian;
                std::vector<float> noise(clean.size());
                for (auto &v : noise)
                    v = gaussian(rng);
                for (int timestep : {100, 500, 950}) {
                    double alpha = 1.;
                    for (int t = 0; t <= timestep; ++t)
                        alpha *= 1. - cfg.at("beta_start").get<double>() -
                                 double(t) / (cfg.at("diffusion_steps").get<int>() - 1) *
                                     (cfg.at("beta_end").get<double>() -
                                      cfg.at("beta_start").get<double>());
                    std::vector<float> noisy(clean.size());
                    for (size_t i = 0; i < clean.size(); ++i)
                        noisy[i] = std::sqrt(alpha) * clean[i] + std::sqrt(1. - alpha) * noise[i];
                    ablate("baseline");
                    auto matched = forward(caption, noisy, timestep);
                    json row = {
                        {"image", image_path},
                        {"caption", caption},
                        {"wrong_caption", wrong},
                        {"seed", seed},
                        {"timestep", timestep},
                        {"matched_epsilon_mse", std::pow(distance(matched.epsilon, noise), 2)}};
                    auto modes = reflection_modes;
                    modes.push_back("wrong_caption");
                    modes.push_back("empty_caption");
                    for (const auto &mode : modes) {
                        ablate(mode);
                        auto changed = forward(mode == "wrong_caption"   ? wrong
                                               : mode == "empty_caption" ? ""
                                                                         : caption,
                                               noisy, timestep);
                        row["ablations"][mode] = {
                            {"epsilon_mse", std::pow(distance(changed.epsilon, noise), 2)},
                            {"relative_epsilon_rms", distance(matched.epsilon, changed.epsilon) /
                                                         std::max(1e-12, rms(matched.epsilon))}};
                    }
                    report["image_results"].push_back(row);
                    std::ofstream(argv[2]) << report.dump(2) << '\n';
                    std::cerr << "image=" << index << " seed=" << seed << " t=" << timestep
                              << " complete\n";
                }
            }
            ablate("baseline");
        }
    }
    if (report.contains("image_results")) {
        const auto &rows = report["image_results"];
        double baseline = 0.;
        for (const auto &row : rows)
            baseline += row.at("matched_epsilon_mse").get<double>() / rows.size();
        report["image_summary"]["matched_epsilon_mse"] = baseline;
        report["image_summary"]["paired_cases"] = rows.size();
        for (auto it = rows[0]["ablations"].begin(); it != rows[0]["ablations"].end(); ++it) {
            double mse = 0., relative = 0.;
            size_t matched_wins = 0;
            for (const auto &row : rows) {
                const double value = row["ablations"][it.key()]["epsilon_mse"];
                mse += value / rows.size();
                relative +=
                    row["ablations"][it.key()]["relative_epsilon_rms"].get<double>() / rows.size();
                if (row.at("matched_epsilon_mse").get<double>() < value)
                    ++matched_wins;
            }
            report["image_summary"]["ablations"][it.key()] = {
                {"epsilon_mse", mse},
                {"mean_mse_change_percent", 100. * (mse / baseline - 1.)},
                {"matched_wins", matched_wins},
                {"mean_relative_epsilon_rms", relative}};
        }
    }
    report["complete"] = true;
    std::ofstream(argv[2]) << report.dump(2) << '\n';
    std::cout << "LUMEN_CONDITIONING_REPORT " << argv[2] << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
