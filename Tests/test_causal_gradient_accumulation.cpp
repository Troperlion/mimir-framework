#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Models/NLP/CausalLMModel.hpp"
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <chrono>
#include <fstream>
#include "Models/Registry/ModelArchitectures.hpp"
#include "Serialization/Serialization.hpp"

struct RecordingCausalModel : CausalLMModel {
    struct Pass {
        std::vector<int> input, targets, mask;
    };
    std::vector<Pass> passes;
    const std::vector<float> &
    forwardPassNamedView(const std::unordered_map<std::string, std::vector<float>> &floats,
                         const std::unordered_map<std::string, std::vector<int>> &ints,
                         bool training = true) override {
        if (training && ints.count("target_ids"))
            passes.push_back({ints.at("__input__"), ints.at("target_ids"), ints.at("target_mask")});
        return CausalLMModel::forwardPassNamedView(floats, ints, training);
    }
};
void compare(const Model &a, const Model &b) {
    assert(a.getLayers().size() == b.getLayers().size());
    for (size_t i = 0; i < a.getLayers().size(); ++i) {
        const auto &x = a.getLayers()[i];
        const auto &y = b.getLayers()[i];
        assert(x.getWeightsSize() == y.getWeightsSize());
        for (size_t j = 0; j < x.getWeightsSize(); ++j)
            assert(std::abs(x.getWeights()[j] - y.getWeights()[j]) < 2e-6f);
    }
}
int benchmark(const std::string &checkpoint) {
    using namespace Mimir::Serialization;
    const auto root =
        std::filesystem::temp_directory_path() / "mimir-causal-accumulation-benchmark";
    std::filesystem::create_directories(root);
    std::ifstream architecture(std::filesystem::path(checkpoint) / "model/architecture.json");
    json saved;
    architecture >> saved;
    const auto tokenizer_path = root / "tokenizer.json";
    std::filesystem::copy_file(std::filesystem::path(checkpoint) / "tokenizer/tokenizer.json",
                               tokenizer_path, std::filesystem::copy_options::overwrite_existing);
    std::string corpus;
    for (int i = 0; i < 500; ++i)
        corpus +=
            "je voudrais comprendre pourquoi le ciel est bleu et comment apprendre une langue. ";
    for (int accumulation : {1, 4}) {
        json config = saved.at("model_config");
        if (config.value("dtype", std::string{}) == "F16")
            config["dtype"] = "float16";
        if (config.value("dtype", std::string{}) == "F32")
            config["dtype"] = "float32";
        config["resume"] = false;
        config["training_state"] = json::object();
        config["control_template"] = {{"name", "plain"}, {"tokens", json::array()}};
        config["corpus_format"] = "plain_utf8";
        config["tokenizer_cache_enabled"] = false;
        config["gradient_accumulation_steps"] = accumulation;
        config["validate_every_steps"] = 0;
        config["validate_holdout"] = false;
        config["rl_enabled"] = false;
        config["steps_per_epoch"] = 10000;
        auto model = ModelArchitectures::create("causal_lm", config);
        auto *causal = dynamic_cast<CausalLMModel *>(model.get());
        assert(causal);
        causal->prepareTrainingCorpus(corpus, config.at("vocab_size").get<size_t>(), 5000,
                                      tokenizer_path.string(), 42, false);
        model->allocateParams();
        LoadOptions load;
        load.format = CheckpointFormat::RawFolder;
        load.load_optimizer = load.load_tokenizer = load.load_encoder = false;
        load.apply_model_config = load.load_layer_metadata = false;
        load.strict_mode = true;
        std::string error;
        assert(load_checkpoint(*model, checkpoint, load, &error));
        model->modelConfig["training_state"] = json::object();
        Optimizer opt;
        opt.type = OptimizerType::ADAMW;
        opt.decay_strategy = LRDecayStrategy::NONE;
        opt.weight_decay = .1f;
        opt.beta1 = .9f;
        opt.beta2 = .95f;
        causal->trainCorpus(1, opt, .00002f, 42);
        size_t tokens = 0;
        double norm = 0.;
        const int updates = 16 / accumulation;
        const auto start = std::chrono::steady_clock::now();
        causal->trainCorpus(updates, opt, .00002f, 42, [&](int, const auto &result, const auto &) {
            tokens += size_t(result.metrics.at("active_tokens"));
            norm += result.grad_norm;
        });
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "ACCUMULATION_BENCH "
                  << json{{"accumulation", accumulation},
                          {"updates", updates},
                          {"windows", 16},
                          {"tokens", tokens},
                          {"seconds", seconds},
                          {"tokens_per_second", tokens / seconds},
                          {"mean_gradient_norm", norm / updates},
                          {"parameters", model->totalParamCount()},
                          {"seq_len", config.at("seq_len")},
                          {"backend", "CPU"}}
                         .dump()
                  << '\n';
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    return 0;
}
int main(int argc, char **argv) {
    if (argc > 1)
        return benchmark(argv[1]);
    const auto root = std::filesystem::temp_directory_path() / "mimir-causal-accumulation";
    std::filesystem::create_directories(root);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{root};
    const std::string corpus =
        "<USER>alpha beta gamma delta alpha beta\n<ASSISTANT>gamma delta\n\n"
        "<USER>alpha beta\n<ASSISTANT>delta alpha beta gamma alpha delta beta gamma\n\n";
    CausalLMModel::Config cfg;
    cfg.vocab_size = 256;
    cfg.seq_len = 8;
    cfg.d_model = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.mlp_hidden = 16;
    cfg.latent_dim = 4;
    const auto path = (root / "tokenizer.json").string();
    auto prepare = [&](CausalLMModel &model, int accumulation) {
        model.buildFromConfig(cfg);
        model.modelConfig["gradient_accumulation_steps"] = accumulation;
        model.modelConfig["validate_every_steps"] = 0;
        model.modelConfig["steps_per_epoch"] = 8;
        model.modelConfig["grad_clip_norm"] = 0.;
        model.prepareTrainingCorpus(corpus, 256, 1, path, 42, false);
        if (!std::filesystem::exists(path))
            model.savePreparedTokenizer(path);
        model.allocateParams();
        model.initializeWeights("xavier", 77);
    };
    auto optimizer = []() {
        Optimizer opt;
        opt.type = OptimizerType::SGD;
        opt.decay_strategy = LRDecayStrategy::NONE;
        opt.weight_decay = 0.;
        return opt;
    };
    RecordingCausalModel actual;
    CausalLMModel reference;
    prepare(actual, 4);
    prepare(reference, 1);
    auto opt = optimizer(), reference_opt = optimizer();
    Model::TrainStepResult update;
    actual.trainCorpus(1, opt, .001f, 42,
                       [&](int, const auto &result, const auto &) { update = result; });
    assert(opt.step == 1 && actual.passes.size() == 4);
    size_t total = 0;
    std::vector<size_t> counts;
    for (const auto &pass : actual.passes) {
        counts.push_back(std::count(pass.mask.begin(), pass.mask.end(), 1));
        total += counts.back();
    }
    assert(*std::min_element(counts.begin(), counts.end()) !=
           *std::max_element(counts.begin(), counts.end()));
    std::vector<std::vector<float>> sums(reference.getLayers().size());
    double expected_loss = 0.;
    for (size_t pass = 0; pass < actual.passes.size(); ++pass) {
        reference.zeroGradients();
        auto &data = actual.passes[pass];
        Model::TrainStepRequest request;
        request.optimizer = &reference_opt;
        request.mode = Model::TrainStepMode::Accumulate;
        request.int_inputs = {
            {"__input__", &data.input}, {"target_ids", &data.targets}, {"target_mask", &data.mask}};
        auto result = reference.trainStep(request);
        assert(result);
        const double weight = double(counts[pass]) / total;
        expected_loss += weight * result->loss;
        for (size_t layer = 0; layer < sums.size(); ++layer) {
            const auto &gradient = reference.getLayers()[layer].grad_weights;
            if (sums[layer].empty())
                sums[layer].resize(gradient.size());
            for (size_t j = 0; j < gradient.size(); ++j)
                sums[layer][j] += float(weight) * gradient[j];
        }
    }
    for (size_t layer = 0; layer < sums.size(); ++layer)
        reference.getMutableLayers()[layer].grad_weights = sums[layer];
    reference.optimizerStep(reference_opt, .001f);
    assert(std::abs(update.loss - expected_loss) < 1e-6);
    assert(update.metrics.at("active_tokens") == float(total));
    assert(update.metrics.at("supervised_microbatches") == 4.f);
    compare(actual, reference);
    // Counter-based sampling resumes identically without replaying earlier draws.
    RecordingCausalModel continuous;
    prepare(continuous, 4);
    auto full_opt = optimizer();
    continuous.trainCorpus(3, full_opt, .001f, 42);
    RecordingCausalModel resumed;
    prepare(resumed, 4);
    resumed.modelConfig = actual.modelConfig;
    resumed.modelConfig["resume"] = true;
    for (size_t layer = 0; layer < actual.getLayers().size(); ++layer) {
        const auto &source = actual.getLayers()[layer];
        auto &target = resumed.getMutableLayers()[layer];
        if (target.weight_block)
            std::copy_n(source.getWeights(), source.getWeightsSize(), target.getWeights());
    }
    resumed.trainCorpus(2, opt, .001f, 42);
    assert(opt.step == 3);
    compare(resumed, continuous);
    assert(resumed.passes.size() == 8);
    for (size_t i = 0; i < resumed.passes.size(); ++i)
        assert(resumed.passes[i].input == continuous.passes[i + 4].input);
    resumed.modelConfig["gradient_accumulation_steps"] = 2;
    bool refused = false;
    try {
        resumed.trainCorpus(1, opt, .001f, 42);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    assert(refused);
    std::cout
        << "CAUSAL_GRADIENT_ACCUMULATION_OK independent_gradient_sum token_weighted_loss tied_embeddings exact_resume strict_transition\n";
}
