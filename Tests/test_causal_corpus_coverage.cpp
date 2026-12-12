#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Models/NLP/CausalLMModel.hpp"
#include "DatasetIndex.hpp"
#include "Models/NLP/CausalCorpusSampling.hpp"
#include "Models/NLP/CausalSequenceReward.hpp"
#include <set>
#include <cassert>
#include <chrono>
#include <cmath>

namespace fs = std::filesystem;
using json = nlohmann::json;
int main() {
    const auto wrong_repeated = Mimir::causalSequenceReward({9, 9, 9, 9}, {1, 2}, {});
    const auto wrong_diverse = Mimir::causalSequenceReward({8, 9, 10, 11}, {1, 2}, {});
    const auto exact = Mimir::causalSequenceReward({1, 2}, {1, 2}, {});
    const auto partial_answer = Mimir::causalSequenceReward({1}, {1, 2}, {});
    assert(wrong_diverse["reward"].get<double>() > wrong_repeated["reward"].get<double>());
    assert(Mimir::causalAccuracyFirstAdvantage(wrong_diverse, wrong_repeated) == 0.);
    assert(Mimir::causalAccuracyFirstAdvantage(exact, wrong_repeated) > 0.);
    assert(Mimir::causalAccuracyFirstAdvantage(partial_answer, wrong_diverse) > 0.);
    assert(Mimir::causalAccuracyFirstAdvantage(wrong_diverse, exact) < 0.);
    std::vector<uint64_t> sizes(341, 256000000);
    std::set<size_t> shards;
    for (size_t block = 0; block < sizes.size(); ++block) {
        const auto sampled = Mimir::CausalCorpusSampling::select(sizes, block, 3113, 262144);
        shards.insert(sampled.file);
        assert(sampled.offset + 262144 <= sizes[sampled.file]);
        const auto replay = Mimir::CausalCorpusSampling::select(sizes, block, 3113, 262144);
        assert(sampled.file == replay.file && sampled.offset == replay.offset);
    }
    assert(shards.size() == sizes.size());
    assert(Mimir::CausalCorpusSampling::select(sizes, 0, 3113, 262144).offset !=
           Mimir::CausalCorpusSampling::select(sizes, 341, 3113, 262144).offset);

    const auto root = fs::temp_directory_path() /
                      ("mimir-causal-stream-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{root};
    const std::string a =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>alpha beta\n<ASSISTANT>gamma delta alpha beta gamma delta\n\n";
    const std::string b =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>gamma beta\n<ASSISTANT>alpha delta beta gamma alpha delta\n\n";
    const std::string val =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>delta beta\n<ASSISTANT>beta alpha\n\n";
    auto put = [&](std::string name, std::string text) {
        std::ofstream out(root / name, std::ios::binary);
        out << text;
    };
    put("a.txt", a);
    put("b.txt", b);
    put("val.txt", val);
    auto entry = [&](std::string path, std::string text) {
        return json{{"path", path}, {"bytes", text.size()}, {"sha256", sha256(text)}};
    };
    json profile = {{"format", "causal_dialogue_v1"},
                    {"splits",
                     {{"train", json::array({entry("a.txt", a), entry("b.txt", b)})},
                      {"validation", json::array({entry("val.txt", val)})},
                      {"test", json::array()}}}};
    json document = {{"schema", "mimir.dataset_index"},
                     {"version", 1},
                     {"default_profile", "discussion"},
                     {"profiles", {{"discussion", profile}}}};
    document["control_templates"]["dialogue"] = {
        {"name", "dialogue"}, {"tokens", {"<SYSTEM>", "<USER>", "<ASSISTANT>", "<FINAL>"}}};
    document["profiles"]["discussion"]["control_template"] = "dialogue";
    std::string dominant;
    for (int i = 0; i < 40000; ++i)
        dominant += "ΩΩΩΩ ";
    const std::string outside = "OUTSIDEONLY 漢 a漢 alpha beta\n" + dominant;

    const std::string outside_val = "VALIDONLY Ω aΩ alpha beta\n";
    const std::string outside_test = "TESTONLY 𐍈 a𐍈 alpha beta\n";
    put("outside.txt", outside);
    put("outside-val.txt", outside_val);
    put("outside-test.txt", outside_test);
    document["profiles"]["other"] = {
        {"format", "plain_utf8"},
        {"splits",
         {{"train", json::array({entry("outside.txt", outside), entry("a.txt", a)})},
          {"validation", json::array({entry("outside-val.txt", outside_val)})},
          {"test", json::array({entry("outside-test.txt", outside_test)})}}}};
    put("dataset.index.json", document.dump());
    CausalLMModel::Config cfg;
    cfg.vocab_size = 512;
    cfg.seq_len = 16;
    cfg.d_model = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.mlp_hidden = 16;
    cfg.latent_dim = 4;
    auto configure = [&](CausalLMModel &m) {
        m.buildFromConfig(cfg);
        m.modelConfig["dataset_sampling"] = "sequential";
        m.modelConfig["dataset_block_bytes"] = 1024;
        m.modelConfig["tokenizer_threads"] = 3;
        m.modelConfig["dataset_steps_per_block"] = 2;
        m.modelConfig["validate_every_steps"] = 0;
        m.modelConfig["steps_per_epoch"] = 10;
    };
    CausalLMModel reference, partial;
    configure(reference);
    configure(partial);
    const auto tokenizer = (root / "tokenizer.json").string();
    reference.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, "", 7);
    const auto global_merges = reference.getTokenizer().to_json().at("bpe_merges");
    assert(!global_merges.empty());
    assert(global_merges[0]["left"] == "##Ω" && global_merges[0]["right"] == "##Ω");
    assert(reference.modelConfig.at("tokenizer_bpe_scope") == "all_profiles_all_splits");
    assert(reference.modelConfig.at("tokenizer_scan_documents") == 6);
    assert(reference.modelConfig.at("tokenizer_scan_scope") == "all_profiles_all_splits");
    assert(reference.modelConfig.at("dataset_train_shards") == 2);
    assert(reference.modelConfig.at("dataset_total_bytes") == a.size() + b.size());
    for (const auto &glyph : {"漢", "Ω", "𐍈"}) {
        const auto ids = reference.getTokenizer().tokenizeBPE(std::string(glyph) + " a" + glyph);
        assert(std::find(ids.begin(), ids.end(), reference.getTokenizer().getUnkId()) == ids.end());
    }
    CausalLMModel serial;
    configure(serial);
    serial.modelConfig["tokenizer_threads"] = 1;
    serial.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, "", 7);
    assert(reference.modelConfig["tokenizer_scan_threads"] == 3 &&
           serial.modelConfig["tokenizer_scan_threads"] == 1);
    assert(reference.getTokenizer().to_json() == serial.getTokenizer().to_json());
    reference.savePreparedTokenizer(tokenizer);
    partial.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    assert(reference.modelConfig.at("dataset_streaming") == true);
    assert(reference.modelConfig.at("training_samples") == 1);
    assert(reference.modelConfig.at("resident_corpus_bytes").get<size_t>() < 65536);
    assert(reference.modelConfig.at("training_target_index_bytes").get<size_t>() <
           reference.modelConfig.at("training_target_tokens").get<size_t>() * sizeof(size_t));
    reference.allocateParams();
    partial.allocateParams();
    reference.initializeWeights("xavier", 77);
    partial.initializeWeights("xavier", 77);
    auto optimizer = []() {
        Optimizer opt;
        opt.type = OptimizerType::SGD;
        opt.decay_strategy = LRDecayStrategy::NONE;
        opt.weight_decay = 0.f;
        return opt;
    };
    auto full_opt = optimizer(), part_opt = optimizer();
    reference.trainCorpus(
        5, full_opt, .0001f, 7, [&](int, const Model::TrainStepResult &, const Optimizer &) {
            const auto text = reference.getTokenizer().decode(reference.getTensorInt("__input__"));
            for (const auto &forbidden : {"OUTSIDEONLY", "VALIDONLY", "TESTONLY", "漢", "Ω", "𐍈"})
                assert(text.find(forbidden) == std::string::npos);
        });
    partial.trainCorpus(3, part_opt, .0001f, 7);
    assert(partial.modelConfig.at("dataset_stream").at("file") == 1);
    CausalLMModel resumed;
    configure(resumed);
    resumed.modelConfig = partial.modelConfig;
    resumed.modelConfig["resume"] = true;
    resumed.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    resumed.allocateParams();
    const auto &saved = partial.getLayers();
    auto &restored = resumed.getMutableLayers();
    assert(saved.size() == restored.size());
    for (size_t i = 0; i < saved.size(); ++i) {
        // lm_head aliases the embedding at runtime; only copy owned parameter blocks.
        if (restored[i].weight_block) {
            assert(saved[i].weight_block);
            assert(saved[i].getWeightsSize() == restored[i].getWeightsSize());
            std::copy_n(saved[i].getWeights(), saved[i].getWeightsSize(), restored[i].getWeights());
        }
        restored[i].bias = saved[i].bias;
    }
    resumed.trainCorpus(2, part_opt, .0001f, 7);
    assert(part_opt.step == full_opt.step);
    for (size_t i = 0; i < saved.size(); ++i) {
        const auto &expected = reference.getLayers()[i];
        const auto &actual = resumed.getLayers()[i];
        for (size_t k = 0; k < expected.getWeightsSize(); ++k)
            assert(std::abs(expected.getWeights()[k] - actual.getWeights()[k]) < 1e-6f);
        assert(expected.bias.size() == actual.bias.size());
        for (size_t k = 0; k < expected.bias.size(); ++k)
            assert(std::abs(expected.bias[k] - actual.bias[k]) < 1e-6f);
    }
    assert(resumed.modelConfig.at("dataset_stream") == reference.modelConfig.at("dataset_stream"));
    // Validation remains independent for loss/weights; vocabulary coverage includes every split.
    CausalLMModel validated;
    configure(validated);
    validated.modelConfig["validate_every_steps"] = 1;
    validated.modelConfig["validate_items"] = 1;
    validated.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    assert(validated.modelConfig.at("validation_source") == "dataset_index");
    assert(validated.modelConfig.at("validation_samples") == 1);
    // Native stratified routing has the same exact continuation as an uninterrupted run.
    CausalLMModel spread, spread_partial;
    configure(spread);
    configure(spread_partial);
    for (auto *model : {&spread, &spread_partial}) {
        model->modelConfig["dataset_sampling"] = "stratified";
        model->prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
        model->allocateParams();
        model->initializeWeights("xavier", 77);
    }
    auto spread_opt = optimizer(), spread_part_opt = optimizer();
    std::set<size_t> visited_shards;
    spread.trainCorpus(
        5, spread_opt, .0001f, 7, [&](int, const Model::TrainStepResult &, const Optimizer &) {
            visited_shards.insert(spread.modelConfig["dataset_stream"]["file"].get<size_t>());
        });
    assert(visited_shards.size() == 2);
    spread_partial.trainCorpus(3, spread_part_opt, .0001f, 7);
    CausalLMModel spread_resume;
    configure(spread_resume);
    spread_resume.modelConfig = spread_partial.modelConfig;
    spread_resume.modelConfig["resume"] = true;
    spread_resume.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    spread_resume.allocateParams();
    for (size_t i = 0; i < spread_partial.getLayers().size(); ++i) {
        const auto &source = spread_partial.getLayers()[i];
        auto &dest = spread_resume.getMutableLayers()[i];
        if (dest.weight_block)
            std::copy_n(source.getWeights(), source.getWeightsSize(), dest.getWeights());
        dest.bias = source.bias;
    }
    spread_resume.trainCorpus(2, spread_part_opt, .0001f, 7);
    assert(spread_resume.modelConfig["dataset_stream"] == spread.modelConfig["dataset_stream"]);
    for (size_t i = 0; i < spread.getLayers().size(); ++i) {
        const auto &expected = spread.getLayers()[i];
        const auto &actual = spread_resume.getLayers()[i];
        for (size_t k = 0; k < expected.getWeightsSize(); ++k)
            assert(expected.getWeights()[k] == actual.getWeights()[k]);
    }
    // Moving an existing sequential run requires an explicit migration request.
    CausalLMModel migrated;
    configure(migrated);
    migrated.modelConfig = partial.modelConfig;
    migrated.modelConfig["resume"] = true;
    migrated.modelConfig["dataset_sampling"] = "stratified";
    bool refused = false;
    try {
        migrated.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    } catch (const std::exception &error) {
        refused = std::string(error.what()).find("sampling changed") != std::string::npos;
    }
    assert(refused);
    migrated.modelConfig["dataset_sampling_transition_requested"] = true;
    migrated.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    assert(migrated.modelConfig["dataset_stream"]["sampler_version"] == 2);
    // Two held-out files produce separate sequences, never one concatenated prefix.
    const std::string val_two =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>alpha alpha\n<ASSISTANT>delta gamma\n\n";
    put("val2.txt", val_two);
    auto coverage_profile = profile;
    coverage_profile["splits"]["validation"] =
        json::array({entry("val.txt", val), entry("val2.txt", val_two)});
    document["profiles"]["coverage"] = coverage_profile;
    put("dataset.index.json", document.dump());
    CausalLMModel wide;
    configure(wide);
    wide.modelConfig["validate_every_steps"] = 1;
    wide.modelConfig["validate_items"] = 4;
    wide.modelConfig["validation_sampling"] = "stratified";
    wide.prepareIndexedTrainingCorpus(root.string(), "coverage", 512, 8, tokenizer, 7);
    assert(wide.modelConfig["validation_samples"] == 2);
    assert(wide.modelConfig["validation_sample_cursors"].size() == 2);
    const auto heldout = wide.modelConfig["validation_sample_cursors"];
    CausalLMModel wide_resume;
    configure(wide_resume);
    wide_resume.modelConfig = wide.modelConfig;
    wide_resume.modelConfig["resume"] = true;
    wide_resume.prepareIndexedTrainingCorpus(root.string(), "coverage", 512, 8, tokenizer, 7);
    assert(wide_resume.modelConfig["validation_sample_cursors"] == heldout);
    std::string plain_a, plain_b;
    for (int i = 0; i < 1000; ++i) {
        plain_a += "alpha beta gamma Ω ";
        plain_b += "delta gamma alpha Ω ";
    }
    put("plain-a.txt", plain_a);
    put("plain-b.txt", plain_b);
    coverage_profile["format"] = "plain_utf8";
    coverage_profile["splits"]["validation"] =
        json::array({entry("plain-a.txt", plain_a), entry("plain-b.txt", plain_b)});
    document["profiles"]["plain-coverage"] = coverage_profile;
    put("dataset.index.json", document.dump());
    CausalLMModel plain;
    configure(plain);
    plain.modelConfig["validate_every_steps"] = 1;
    plain.modelConfig["validate_items"] = 8;
    plain.modelConfig["validation_sampling"] = "stratified";
    plain.prepareIndexedTrainingCorpus(root.string(), "plain-coverage", 512, 8, tokenizer, 7);
    assert(plain.modelConfig["validation_samples"] == 8);
    std::set<size_t> validation_files;
    std::set<uintmax_t> validation_offsets;
    for (const auto &cursor : plain.modelConfig["validation_sample_cursors"]) {
        validation_files.insert(cursor["file"].get<size_t>());
        validation_offsets.insert(cursor["offset"].get<uintmax_t>());
    }
    assert(validation_files.size() == 2 && validation_offsets.size() > 2);
    assert(plain.modelConfig["validation_unknown_tokens"] == 0);
    document["profiles"].erase("plain-coverage");
    document["profiles"].erase("coverage");
    fs::remove(root / "val2.txt");
    put("dataset.index.json", document.dump());
    std::cout
        << "CAUSAL_CORPUS_COVERAGE_OK all_shards bounded_offsets deterministic_resume explicit_migration heldout_diversity\n";
}
