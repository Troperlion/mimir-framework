#ifdef NDEBUG
#undef NDEBUG
#endif
#include "viz/ModelMetricsTable.hpp"
#include "AsyncMonitor.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>

struct AsyncMonitorPreviewTestAccess {
    static void verify(AsyncMonitor &monitor) {
        const auto &text = monitor.metrics_.model_metric_text;
        assert(text.at("Template dataset") == "plain");
        assert(text.at("Mode du template") == "plain");
        assert(text.at("Balises du template") == "Aucune (texte brut)");
        assert(!monitor.metrics_.model_metrics.empty());
        assert(std::stoull(text.at("Tokens traités / entraînement")) > 0);
    }
};
int main() {
    const auto width = [](const std::string &text) {
        size_t count = 0;
        for (unsigned char c : text)
            if ((c & 0xc0) != 0x80)
                ++count;
        return float(count) * 7.f;
    };
    const std::string key = "validation_probe_generalization_accuracy_pct";
    const std::string value = "réflexion : <thincking>\nréponse finale : </thincking>";
    for (float available : {180.f, 492.f, 900.f}) {
        const auto row =
            MimirViz::layoutMetricsTableRow(key, value, available, width(key), width, width);
        assert(row.value_x >= 8.f + row.key_width + 12.f);
        assert(row.value_x + row.value_width <= available - 7.9f);
        std::string joined;
        for (const auto &line : row.keys) {
            assert(width(line) <= row.key_width);
            joined += line;
        }
        assert(joined == key);
        joined.clear();
        for (const auto &line : row.values) {
            assert(width(line) <= row.value_width);
            joined += line;
        }
        auto flattened = value;
        flattened.erase(std::remove(flattened.begin(), flattened.end(), '\n'), flattened.end());
        assert(joined == flattened);
        assert(row.height >= 8.f + 15.f * std::max(row.keys.size(), row.values.size()));
    }
    const auto lumen =
        MimirViz::modelMetricText(json{{"type", "lumen_diffusion"},
                                       {"text_causal_checkpoint", "checkpoint/causal"},
                                       {"dynamic_text_seq_len", true},
                                       {"reflection", false},
                                       {"token_usage", {{"training_processed_tokens", 123}}}});
    assert(lumen.at("Conditionnement texte") == "CausalLM");
    assert(lumen.at("Contexte texte") == "Dynamique");
    assert(lumen.at("Réflexion") == "Désactivée");
    assert(lumen.at("Tokens traités / entraînement") == "123");
    json config = {
        {"type", "causal_lm"},
        {"dataset_profile", "prétraining"},
        {"corpus_format", "plain_utf8"},
        {"control_template", {{"name", "plain"}, {"mode", "plain"}, {"tokens", json::array()}}}};
    const auto plain = MimirViz::modelMetricText(config);
    assert(plain.at("Template dataset") == "plain" && plain.at("Profil dataset") == "prétraining");
    config["control_template"] = {
        {"name", "thinking"},
        {"mode", "reflection"},
        {"tokens", {"<thincking>", "</thincking>"}},
        {"roles", {{"reflect", "<thincking>"}, {"final", "</thincking>"}}}};
    const auto reflection = MimirViz::modelMetricText(config);
    assert(reflection.at("Balises du template") == "<thincking>  </thincking>");
    assert(reflection.at("Rôles du template").find("reflect : <thincking>") != std::string::npos);
    assert(MimirViz::modelMetricText(json{{"type", "vae_conv"}}).empty());
    config.erase("control_template");
    assert(MimirViz::modelMetricText(config).at("Template dataset") == "legacy (non déclaré)");
    const auto root = std::filesystem::temp_directory_path() / "mimir-metrics-template-test";
    std::filesystem::create_directories(root);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{root};
    {
        std::ofstream file(root / "corpus.txt");
        file << "alpha beta gamma alpha beta gamma alpha beta gamma";
    }
    LuaScripting lua;
    auto &ctx = LuaContext::getInstance();
    ctx.resetRuntimeState();
    lua.setString("TEST_DIR", root.string());
    assert(lua.executeScript(R"(
        assert(Mimir.Model.create("causal_lm",{
            vocab_size=128,seq_len=8,d_model=8,num_layers=1,num_heads=2,num_kv_heads=1,
            mlp_hidden=16,latent_dim=4,steps_per_epoch=1,epochs=1,
            checkpoint_dir=TEST_DIR .. "/checkpoints",validate_every_steps=0,
            control_template={name="plain",mode="plain",tokens={}}
        }))
        assert(Mimir.Model.causal_lm_prepare_corpus(TEST_DIR .. "/corpus.txt",TEST_DIR .. "/tokenizer.json",1,42))
        assert(Mimir.Model.allocate_params())
        assert(Mimir.Model.init_weights("xavier",42))
    )"));
    ctx.asyncMonitor = std::make_shared<AsyncMonitor>();
    assert(lua.executeScript("assert(Mimir.Model.causal_lm_train(1,0.0001,42))"));
    AsyncMonitorPreviewTestAccess::verify(*ctx.asyncMonitor);
    const auto before = ctx.currentModel->modelConfig.at("token_usage")
                            .at("training_processed_tokens")
                            .get<uint64_t>();
    assert(lua.executeScript(R"(
        local response, err, trace = Mimir.Model.causal_lm_generate("alpha", {
            raw_prompt=true, max_new_tokens=1, temperature=0, trace_tokens=true
        })
        assert(response, err)
        assert(trace.usage.prompt_tokens == #trace.prompt)
        assert(trace.usage.completion_tokens == #trace.generated)
        assert(trace.usage.total_tokens == #trace.prompt + #trace.generated)
        assert(trace.usage.reasoning_tokens == 0)
        local empty, empty_err, zero = Mimir.Model.causal_lm_generate("alpha", {
            raw_prompt=true, max_new_tokens=0, trace_tokens=true
        })
        assert(empty, empty_err)
        assert(zero.usage.completion_tokens == 0) -- synthetic EOS is not a model draw
        assert(zero.usage.total_tokens == #zero.prompt)
    )"));
    const auto &usage = ctx.currentModel->modelConfig.at("token_usage");
    assert(usage.at("training_processed_tokens").get<uint64_t>() == before);
    assert(usage.at("requests") == 2);
    assert(usage.at("completion_tokens") == 1);
    // One generated draw reads the prompt once; zero-budget generation does no
    // forward. Reserved future positions were padded and must not count.
    assert(usage.at("evaluation_processed_tokens").get<uint64_t>() ==
           usage.at("last_request").at("prompt_tokens").get<uint64_t>());
    const auto generic = MimirViz::modelMetricText(
        json{{"type", "t5"}, {"token_usage", {{"training_processed_tokens", 123456789012ULL}}}});
    assert(generic.at("Tokens traités / entraînement") == "123456789012");
    ctx.resetRuntimeState();
    std::cout
        << "MODEL_METRICS_TEMPLATE_OK utf8 wrapping nonoverlap effective_template native_lua_monitor_transport\n";
}
