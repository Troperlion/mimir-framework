#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Models/NLP/CausalLMModel.hpp"
#include "DatasetIndex.hpp"
#include <cassert>
#include <chrono>
#include <cmath>

namespace fs = std::filesystem;
using json = nlohmann::json;
int main() {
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
    // A changed shard is rejected on its next visit.
    put("b.txt", b + "changed");
    bool failed = false;
    try {
        partial.trainCorpus(5, part_opt, .0001f, 7);
    } catch (const std::exception &error) {
        failed = std::string(error.what()).find("shard") != std::string::npos;
    }
    // Integrity is checked when the next shard is visited, never by rescanning the whole corpus.
    assert(failed);
    put("b.txt", b);
    const std::string rare = b + "<SYSTEM>alphabet\n<USER>alpha\n<ASSISTANT>🧬\n\n";
    put("b.txt", rare);
    document["profiles"]["discussion"]["splits"]["train"][1] = entry("b.txt", rare);
    put("dataset.index.json", document.dump());
    CausalLMModel unknown;
    configure(unknown);
    unknown.modelConfig["dataset_steps_per_block"] = 1;
    unknown.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    CausalLMModel serial_append;
    configure(serial_append);
    serial_append.modelConfig["tokenizer_threads"] = 1;
    serial_append.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, tokenizer, 7);
    assert(unknown.getTokenizer().to_json() == serial_append.getTokenizer().to_json());
    const auto before_vocab = unknown.getTokenizer().getVocabSize();
    unknown.allocateParams();
    unknown.initializeWeights("xavier", 77);
    auto unknown_opt = optimizer();
    unknown.trainCorpus(2, unknown_opt, .0001f, 7);
    assert(unknown.getTokenizer().getVocabSize() == before_vocab);
    // Reusing a frozen tokenizer does not silently append a newly introduced
    // glyph. Streaming must expose its unknown-token count instead.
    assert(unknown.modelConfig.at("tokenizer_scan_skipped") == true);
    assert(unknown.modelConfig.at("dataset_unknown_tokens").get<size_t>() > 0);
    assert(unknown.modelConfig.at("dataset_unknown_ratio").get<double>() > 0.);
    put("b.txt", b);
    // Non-streaming preparation also scans other profiles, independently of routing.
    document["profiles"]["discussion"]["splits"]["train"][1] = entry("b.txt", b);
    put("dataset.index.json", document.dump());
    CausalLMModel indexed_eager;
    configure(indexed_eager);
    indexed_eager.modelConfig["dataset_streaming"] = false;
    indexed_eager.prepareIndexedTrainingCorpus(root.string(), "discussion", 512, 8, tokenizer, 7);
    assert(indexed_eager.modelConfig.at("tokenizer_scan_documents") == 6);
    assert(indexed_eager.modelConfig.at("dataset_train_shards") == 2);
    // Reused tokenizers skip the global vocabulary scan. Integrity is checked
    // on each visited shard; a fresh tokenizer scans all profiles and rejects
    // corruption there before learning BPE.
    auto corrupted = outside;
    corrupted.replace(0, 7, "CHANGED");
    put("outside.txt", corrupted);
    CausalLMModel reused;
    configure(reused);
    reused.prepareIndexedTrainingCorpus(root.string(), "discussion", 512, 8, tokenizer, 7);
    assert(reused.modelConfig.at("tokenizer_scan_skipped") == true);
    CausalLMModel fresh_invalid;
    configure(fresh_invalid);
    bool rejected = false;
    try {
        fresh_invalid.prepareIndexedTrainingCorpus(root.string(), "discussion", 512, 8, "", 7);
    } catch (const std::exception &error) {
        rejected = std::string(error.what()).find("checksum/size changed") != std::string::npos;
    }
    assert(rejected && fresh_invalid.getTokenizer().getBPEMergeCount() == 0);
    put("outside.txt", outside);
    // An eager run also keeps independent dialogues isolated at BOS/EOS boundaries.
    CausalLMModel eager;
    cfg.seq_len = static_cast<int>(reference.modelConfig.at("training_tokens").get<size_t>() + 8);
    eager.buildFromConfig(cfg);
    eager.modelConfig["validate_every_steps"] = 0;
    eager.prepareTrainingCorpus(a + b, 512, 8, "", 7, false);
    eager.allocateParams();
    eager.initializeWeights("xavier", 77);
    auto opt = optimizer();
    eager.trainCorpus(8, opt, .0001f, 7,
                      [&](int, const Model::TrainStepResult &, const Optimizer &) {
                          const auto &input = eager.getTensorInt("__input__");
                          bool ended = false;
                          for (int token : input) {
                              if (ended)
                                  assert(token == eager.getTokenizer().getPadId());
                              if (token == eager.getTokenizer().getEosId())
                                  ended = true;
                          }
                      });
    std::cout
        << "CAUSAL_DATASET_STREAM_OK bounded buffers compact spans deterministic resume independent validation dialogue boundaries\n";
}
