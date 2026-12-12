#ifdef NDEBUG
#undef NDEBUG
#endif
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "Models/NLP/CausalLMModel.hpp"
#include "Models/NLP/CausalValidationReward.hpp"
#include "Models/NLP/CausalSequenceReward.hpp"
#include <limits>
#include "AsyncMonitor.hpp"
#include "viz/TipDetails.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>

struct AsyncMonitorPreviewTestAccess {
    static void attach(AsyncMonitor &monitor) {
        std::atomic_store(&monitor.viz_, std::make_shared<Visualizer>(
                                             json{{"visualization", {{"enabled", false}}}}));
    }
    static void verify(AsyncMonitor &monitor) {
        auto snapshot = monitor.takeVizUpdate();
        assert(snapshot.context_dirty_ && snapshot.pending_dataset_text_);
        assert(!snapshot.pending_dataset_text_->raw.empty());
        assert(!snapshot.pending_dataset_text_->encoded.empty());
        assert(snapshot.layer_blocks_dirty_ && snapshot.pending_layer_blocks_);
        bool top1 = false;
        for (const auto &frame : *snapshot.pending_layer_blocks_)
            for (const auto &section : mimir::viz::decodeTipSections(frame.tensor_info))
                top1 |= section.first == "TOP-1 / rendu obtenu" && !section.second.empty();
        assert(top1);
        bool validation = false;
        for (const auto &item : snapshot.pending_images_) {
            if (!item.text || !item.validation)
                continue;
            assert(!item.prompt.empty() && !item.generation.empty() && !item.reference.empty());
            assert(item.prompt.find("gamma delta") == std::string::npos);
            if (item.prompt == "Bilan fixe du pré-entraînement")
                continue;
            assert(item.details.find("autorégressive") != std::string::npos);
            validation = true;
        }
        assert(validation && snapshot.pending_validation_images_reset_);
    }
};
static void verifyRewardPolicy() {
    using Reward = Mimir::CausalValidationReward;
    Reward unmeasured(Reward::Weights{});
    unmeasured.recordIgnored();
    assert(unmeasured.report().at("score").is_null());
    assert(unmeasured.report().at("available") == false);
    Reward policy({2., 3., 4., 5.});
    policy.recordProbe(true);
    policy.recordProbe(false);
    policy.recordIgnored();
    assert(policy.report().at("score") == -0.5); // Ignored cases do not dilute the denominator.
    auto repeated = policy.recordGeneration({3, 4, 3, 4, 3});
    assert(repeated.at("repeated_bigram_rate") == 0.5);
    assert(repeated.at("repetition_penalty") == 2.);
    assert(policy.report().at("score") == -2.5);
    auto empty = policy.recordGeneration({});
    assert(empty.at("empty_penalty") == 5.);
    assert(policy.report().at("score") ==
           -4.); // Generation penalties are averaged over two samples.
    const auto exact = Mimir::causalSequenceReward({1, 2}, {1, 2}, {});
    const auto reversed = Mimir::causalSequenceReward({2, 1}, {1, 2}, {});
    const auto partial = Mimir::causalSequenceReward({1}, {1, 2}, {});
    const auto silent = Mimir::causalSequenceReward({}, {1, 2}, {});
    assert(exact.at("reward") == 1. && exact.at("exact_match") == true);
    assert(reversed.at("ordered_token_f1") == 0.5 && reversed.at("reward") == -0.5);
    assert(partial.at("reward").get<double>() > -1. && partial.at("reward").get<double>() < 1.);
    assert(silent.at("reward") == -2. && silent["generation"]["empty_or_special_only"] == true);
    Reward disabled({0., 0., 0., 0.});
    disabled.recordProbe(false);
    disabled.recordGeneration({});
    assert(disabled.report().at("score") == 0. && disabled.report().at("available") == true);
    for (double invalid :
         {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try {
            Reward invalid_policy({1., invalid, 1., 1.});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    }
}
int main() {
    verifyRewardPolicy();
    const auto directory = std::filesystem::temp_directory_path() / "mimir-causal-viz-test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::string corpus = "alpha beta\n<thincking>beta alpha\n</thincking>gamma delta\n\n";
    {
        std::ofstream file(directory / "corpus.txt");
        for (int i = 0; i < 16; ++i)
            file << corpus;
    }
    LuaScripting lua;
    auto &ctx = LuaContext::getInstance();
    ctx.resetRuntimeState();
    lua.setString("TEST_DIR", directory.string());
    assert(lua.executeScript(R"(
        assert(Mimir.Model.create("causal_lm",{
            vocab_size=128,seq_len=8,d_model=8,num_layers=1,num_heads=2,num_kv_heads=1,
            mlp_hidden=16,latent_dim=4,steps_per_epoch=1,epochs=1,save_every=0,
            checkpoint_dir=TEST_DIR .. "/checkpoints",validate_every_steps=1,validate_items=1,
            validation_preview_items=1,validation_preview_tokens=4,
            validation_reward_correct=2,validation_penalty_incorrect=3,
            validation_penalty_repetition=4,validation_penalty_empty=5,
            validation_probes=assert(read_json(ROOTWORK .. "/configs/causal_validation_probes_fr.json")),
            bridge_types={text="007",number=7,flag=true,array={" 7."," 14.","1e3",14},keys={["007"]=" 7."}},
            control_template={name="thinking",mode="reflection",tokens={"<thincking>","</thincking>"},
                roles={reflect="<thincking>",final="</thincking>"}}
        }))
        assert(Mimir.Model.causal_lm_prepare_corpus(TEST_DIR .. "/corpus.txt",TEST_DIR .. "/tokenizer.json",1,42))
        assert(Mimir.Model.allocate_params())
        assert(Mimir.Model.init_weights("xavier",42))
    )"));
    auto &model = dynamic_cast<CausalLMModel &>(*ctx.currentModel);
    const auto &bridge = model.modelConfig.at("bridge_types");
    assert(bridge.at("text").is_string() && bridge.at("text") == "007");
    assert(bridge.at("number").is_number() && bridge.at("number") == 7);
    assert(bridge.at("flag").is_boolean() && bridge.at("flag") == true);
    assert(bridge.at("array")[0] == " 7." && bridge.at("array")[1] == " 14." &&
           bridge.at("array")[2] == "1e3");
    assert(bridge.at("array")[3].is_number() && bridge.at("array")[3] == 14);
    assert(bridge.at("keys").is_object() && bridge.at("keys").at("007") == " 7.");
    const auto &battery = model.modelConfig.at("validation_probes");
    assert(battery.is_array() && battery.size() == 40);
    bool numeric_text = false;
    for (const auto &probe : battery)
        for (const auto &choice : probe.at("choices")) {
            assert(choice.is_string());
            numeric_text |= choice == " 7.";
        }
    assert(numeric_text);
    model.setExternalValidationCorpus(corpus, true, 1);
    model.modelConfig["validation_probes"] = json::array({{{"id", "known"},
                                                           {"category", "knowledge"},
                                                           {"prompt", "a"},
                                                           {"choices", {" b", " b"}},
                                                           {"answer", 0}},
                                                          {{"id", "reworded"},
                                                           {"category", "reformulation"},
                                                           {"prompt", "b"},
                                                           {"choices", {" a", " a"}},
                                                           {"answer", 1}},
                                                          {{"id", "unknown"},
                                                           {"category", "concept"},
                                                           {"prompt", "unknownxyz"},
                                                           {"choices", {" beta", " gamma"}},
                                                           {"answer", 0}},
                                                          {{"id", "too_long"},
                                                           {"category", "generalization"},
                                                           {"prompt", std::string(100, 'a')},
                                                           {"choices", {" b", " g"}},
                                                           {"answer", 0}}});
    ctx.asyncMonitor = std::make_shared<AsyncMonitor>();
    AsyncMonitorPreviewTestAccess::attach(*ctx.asyncMonitor);
    assert(lua.executeScript("assert(Mimir.Model.causal_lm_train(1,0.0001,42))"));
    AsyncMonitorPreviewTestAccess::verify(*ctx.asyncMonitor);
    const auto report = model.modelConfig.at("validation_learning_report");
    assert(report.at("step") == 1 && report.at("probes").size() == 4);
    assert(report["probes"][0]["status"] == "scored");
    assert(report["probes"][1]["status"] == "scored");
    assert(report["probes"][2]["status"] == "skipped_window_or_unknown_tokens");
    assert(report["probes"][3]["status"] == "skipped_window_or_unknown_tokens");
    assert(report["learning_metrics"]["validation_probe_skipped_items"] == 2);
    assert(report["learning_metrics"]["validation_probe_knowledge_items"] == 1);
    assert(report["learning_metrics"]["validation_probe_knowledge_chance_pct"] == 50);
    const auto &reward = report.at("reward_assessment");
    assert(reward.at("evaluation_only") == true && reward.at("available") == true);
    assert(reward.at("correct_items") == 1 && reward.at("incorrect_items") == 1);
    assert(reward.at("ignored_items") == 2 && reward.at("scored_items") == 2);
    assert(reward.at("reward_mean") == 1. && reward.at("incorrect_penalty_mean") == 1.5);
    assert(report["probes"][0]["net_reward"] == 2. && report["probes"][1]["net_reward"] == -3.);
    assert(report["probes"][2]["net_reward"] == 0. && report["probes"][3]["net_reward"] == 0.);
    assert(report["learning_metrics"]["validation_reward_score"] ==
           reward.at("score").get<float>());
    assert(report["generations"][0].contains("reward_assessment"));
    assert(std::filesystem::exists(directory / "checkpoints" / "validation_metrics.jsonl"));
    // Top-1 text must decode the argmaxes of the actual returned pass.
    auto input = model.getTokenizer().tokenize("alpha beta");
    input.resize(8, model.getTokenizer().getPadId());
    const auto &logits = model.forwardPassNamedView({}, {{"__input__", input}}, false);
    size_t count = input.size();
    while (count && input[count - 1] == model.getTokenizer().getPadId())
        --count;
    std::vector<int> top1;
    const size_t vocab = model.getTokenizer().getVocabSize();
    for (size_t i = 0; i < count; ++i) {
        auto begin = logits.begin() + i * vocab;
        top1.push_back(static_cast<int>(std::max_element(begin, begin + vocab) - begin));
    }
    assert(model.lastPassTop1() == model.getTokenizer().decode(top1));
    // A zero reflection budget must force its closing boundary and then run final.
    CausalLMModel::GenerationOptions options;
    options.temperature = 0;
    options.max_new_tokens = 4;
    options.max_thinking_tokens = 0;
    options.use_system_prompt = false;
    std::vector<CausalLMModel::GenerationStepTrace> trace;
    options.step_trace = [&](const auto &step) { trace.push_back(step); };
    (void)model.generateText("alpha beta", options);
    assert(trace.size() > 1 && trace[0].control_phase == "reflect" && trace[0].forced_control);
    assert(model.getTokenizer().getTokenById(trace[0].selected_token_id) == "</thincking>");
    assert(trace[1].control_phase == "final" && !trace[1].forced_control);
    assert(trace[1].logits_position == trace[0].logits_position + 1);
    assert(model.modelConfig["seq_len"] == 8);
    options.temperature = 0.8f;
    options.top_k = 0;
    options.top_p = 1;
    options.seed = 17;
    options.max_new_tokens = 7;
    options.max_thinking_tokens = 2;
    trace.clear();
    (void)model.generateText("alpha beta", options);
    assert(trace.size() >= 4 && trace[0].control_phase == "reflect" && !trace[0].forced_control);
    assert(trace[1].control_phase == "reflect" && !trace[1].forced_control);
    assert(trace[2].control_phase == "reflect" && trace[2].forced_control);
    assert(trace[3].control_phase == "final");
    for (size_t i = 1; i < trace.size(); ++i)
        assert(trace[i].logits_position == trace[i - 1].logits_position + 1);

    const auto previews = model.consumeTextPreviews();
    assert(!previews.empty());
    assert(previews.back().prompt.find("<thincking>") != std::string::npos);
    assert(mimir::viz::decodeTipSections("mean=1 | std=2").size() == 1);
    ctx.resetRuntimeState();
    std::filesystem::remove_all(directory);
    std::cout
        << "CAUSAL_VIZ_OK actual-pass-top1, validation-generation mailbox, thinking budget and phase transition\n";
}
