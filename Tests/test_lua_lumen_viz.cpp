#include "test_utils.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "AsyncMonitor.hpp"
#include "viz/LumenOutputRole.hpp"
#include <filesystem>
#include <iostream>
#include <set>

struct AsyncMonitorPreviewTestAccess {
    static void attach(AsyncMonitor &monitor) {
        std::atomic_store(&monitor.viz_, std::make_shared<Visualizer>(
                                             json{{"visualization", {{"enabled", false}}}}));
    }
    static AsyncMonitor::Metrics metrics(AsyncMonitor &monitor) {
        std::lock_guard<std::mutex> lock(monitor.mutex_);
        return monitor.metrics_;
    }
    static uint64_t version(AsyncMonitor &monitor) {
        return monitor.metrics_version_.load(std::memory_order_relaxed);
    }
    static int verify(AsyncMonitor &monitor, bool validation) {
        const auto snapshot = monitor.takeVizUpdate();
        TASSERT_TRUE(snapshot.context_dirty_ && snapshot.pending_dataset_sample_);
        const auto &text = snapshot.pending_dataset_sample_->text;
        TASSERT_TRUE(text.raw.empty()); // Annotation-only caption remains empty.
        TASSERT_TRUE(text.tokens.find("count=") != std::string::npos);
        TASSERT_TRUE(text.encoded.find("Tensor: lumen/text/context") != std::string::npos);
        TASSERT_TRUE(snapshot.layer_blocks_dirty_ && snapshot.pending_layer_blocks_);
        bool output = false, tokens = false, context = false, features = false, time = false,
             dit = false;
        std::set<std::string> validation_tips;
        for (const auto &frame : *snapshot.pending_layer_blocks_) {
            TASSERT_TRUE(frame.w > 0 && frame.h > 0 && !frame.pixels.empty());
            output |= Mimir::Viz::isLumenModelOutput(frame.label);
            tokens |= frame.label.find("lumen/text/causal/causal_lm/token_embedding/") !=
                      std::string::npos;
            context |= frame.label.find("lumen/text/causal_projection/") != std::string::npos;
            features |=
                frame.label.find("lumen/text/causal/causal_lm/final_norm/") != std::string::npos;
            time |= frame.label.find("lumen/time/block_projection/") != std::string::npos;
            dit |= frame.label.find("lumen/dit/block1/cross_attention/") != std::string::npos;
            if (Mimir::Viz::lumenTipSection(frame.label) == "Validation")
                validation_tips.insert(frame.label.substr(0, frame.label.find(" |")));
        }
        TASSERT_TRUE(output && tokens && context && features && time && dit);
        if (validation) {
            for (const auto *name :
                 {"resdiff_abs", "resdiff_norm", "resdiff_max", "resdiff_min", "diffusion_out",
                  "diffusion/reference", "diffusion/compare/A_oracle_decode_z0",
                  "diffusion/compare/B_noisy_baseline", "diffusion/compare/C_model_decode_z0_pred"})
                TASSERT_TRUE(validation_tips.count(name) == 1);
            size_t images = 0;
            for (const auto &image : snapshot.pending_images_)
                if (image.validation && !image.text)
                    ++images;
            TASSERT_TRUE(images ==
                         2); // Gallery keeps target/reconstruction, Blocks keep intermediates.
        }
        return 0;
    }
};

int main() {
#if defined(MIMIR_VIZ_BACKEND_SFML) && defined(__linux__)
    const auto *display = std::getenv("DISPLAY");
    if (!display || !*display)
        return 77;
#endif
    const auto directory = std::filesystem::temp_directory_path() / "mimir_lumen_viz_bridge";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    LuaScripting lua;
    auto &context = LuaContext::getInstance();
    struct ContextCleanup {
        ScriptingContext &context;
        ~ContextCleanup() { context.resetRuntimeState(); }
    } cleanup{context};
    context.resetRuntimeState();
    lua.setString("TEST_OUT", directory.string());
    TASSERT_TRUE(lua.executeScript(R"(
        assert(Mimir.Tokenizer.create(128))
        assert(Mimir.Tokenizer.ensure_vocab_from_text("a blue sky entity role primary_subject bbox"))
        local causal=assert(Mimir.Architectures.default_config("causal_lm"))
        for k,v in pairs({vocab_size=Mimir.Tokenizer.vocab_size(),seq_len=8,d_model=8,num_layers=2,
          num_heads=2,num_kv_heads=1,mlp_hidden=16,latent_dim=0,reflection_steps=0,
          causal_arch_version=3,full_attention_interval=2,attention_head_dim=4,
          linear_num_key_heads=1,linear_num_value_heads=2,linear_key_head_dim=4,linear_value_head_dim=4}) do causal[k]=v end
        assert(Mimir.Model.create("causal_lm",causal))
        assert(Mimir.Model.allocate_params())
        assert(Mimir.Model.init_weights("xavier",42))
        assert(Mimir.Serialization.save(TEST_OUT.."/causal","raw_folder",{save_optimizer=false,save_encoder=false}))
        local cfg=assert(Mimir.Architectures.default_config("lumen_diffusion"))
        for k,v in pairs({image_w=4,image_h=4,image_c=3,latent_w=4,latent_h=4,latent_c=3,
          hidden_size=8,depth=1,num_heads=2,patch_size=2,vocab_size=causal.vocab_size,
          text_seq_len=8,dynamic_text_seq_len=true,text_causal_checkpoint=TEST_OUT.."/causal",reflection=false}) do cfg[k]=v end
        assert(Mimir.Model.create("lumen_diffusion",cfg))
        assert(Mimir.Model.allocate_params())
        assert(Mimir.Model.init_weights("xavier",43))
        image={}; for i=1,48 do image[i]=127 end
        mask={}; for i=1,16 do mask[i]=255 end
        annotation={captions={primary="",alternatives={"a blue sky"}},entities={
          {id="sky",phrase="sky",role="primary_subject",bbox={0,0,1,1}}}}
    )"));
    context.asyncMonitor = std::make_shared<AsyncMonitor>();
    context.asyncMonitor->configureMetricsCsv((directory / "metrics.csv").string(), false);
    AsyncMonitorPreviewTestAccess::attach(*context.asyncMonitor);
    for (const auto &feedback : {" REWARD ", "PENALTY", "WATCH", "BASELINE"}) {
        lua.setString("TEST_FEEDBACK", feedback);
        TASSERT_TRUE(lua.executeScript(R"(
            assert(Mimir.Viz.set_validation({in_progress=false,has=true,ok=true,step=0,
              done=1,total=1,feedback=TEST_FEEDBACK}))
        )"));
        const auto result = AsyncMonitorPreviewTestAccess::metrics(*context.asyncMonitor);
        TASSERT_TRUE(result.val_feedback == Mimir::Viz::normalizeValidationFeedback(feedback));
    }
    TASSERT_TRUE(lua.executeScript(R"(
        assert(Mimir.Viz.set_validation({in_progress=true,has=true,ok=true,step=0,
          done=0,total=1,feedback="penalty"}))
    )"));
    TASSERT_TRUE(
        AsyncMonitorPreviewTestAccess::metrics(*context.asyncMonitor).val_feedback.empty());
    TASSERT_TRUE(lua.executeScript(R"(
        assert(Mimir.Viz.set_validation({in_progress=false,has=true,ok=true,step=0,
          done=1,total=1,feedback="BASELINE"}))
    )"));
    TASSERT_TRUE(lua.executeScript(R"(
        stats=assert(Mimir.Model.lumen_train_step(image,"",42,0.0001,"sgd",{
          annotation=annotation,mask=mask,epoch=1,total_epochs=2,batch=1,total_batches=3}))
        expected_context=stats.context_tokens
    )"));
    const auto train = AsyncMonitorPreviewTestAccess::metrics(*context.asyncMonitor);
    TASSERT_TRUE(train.val_feedback == "baseline" && !train.val_in_progress);
    TASSERT_TRUE(train.model_metrics.at("context_tokens") == lua.getNumber("expected_context"));
    TASSERT_TRUE(train.model_metrics.at("context_tokens") > 2);
    TASSERT_TRUE(train.model_metrics.at("mask_pixels") == 16 &&
                 train.model_metrics.at("bbox_count") == 1);
    TASSERT_TRUE(train.model_metrics.at("conditioning_dropped") == 0 && train.epoch == 1 &&
                 train.batch == 1);
    TASSERT_TRUE(train.model_metric_text.at("Conditionnement texte") == "CausalLM");
    const auto components = MimirViz::componentUsages(train.model_metrics);
    TASSERT_TRUE(components.count("CausalLM") && components.count("Lumen DiT"));
    TASSERT_TRUE(components.at("CausalLM").weights_bytes > 0 &&
                 components.at("Lumen DiT").buffers_bytes > 0);
    TASSERT_TRUE(components.at("CausalLM").forward_ms > 0 &&
                 components.at("CausalLM").backward_ms == 0);
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::verify(*context.asyncMonitor, false) == 0);
    TASSERT_TRUE(lua.executeScript(R"(
        assert(Mimir.Viz.set_validation({in_progress=true,step=1,done=0,total=1}))
    )"));
    const auto before_validation = AsyncMonitorPreviewTestAccess::version(*context.asyncMonitor);
    TASSERT_TRUE(lua.executeScript(R"(
        validation=assert(Mimir.Model.lumen_validate_step(image,"",43,{annotation=annotation,mask=mask}))
        expected_validation_mse=validation.reconstruction_mse
    )"));
    const auto validation = AsyncMonitorPreviewTestAccess::metrics(*context.asyncMonitor);
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::version(*context.asyncMonitor) > before_validation);
    TASSERT_TRUE(validation.loss == train.loss && validation.epoch == train.epoch &&
                 validation.batch == train.batch);
    TASSERT_TRUE(validation.model_metrics.at("last_validation_reconstruction_mse") ==
                 lua.getNumber("expected_validation_mse"));
    TASSERT_TRUE(validation.model_metrics.at("context_tokens") ==
                 train.model_metrics.at("context_tokens"));
    for (const auto &[key, value] : train.model_metrics)
        if (key.rfind("component_usage/", 0) == 0)
            TASSERT_TRUE(validation.model_metrics.at(key) == value);
    TASSERT_TRUE(validation.batch_time_ms == train.batch_time_ms);
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::verify(*context.asyncMonitor, true) == 0);
    TASSERT_TRUE(lua.executeScript(R"(
        assert(Mimir.Model.lumen_train_step(image,"",44,0.0001,"sgd",{
          annotation=annotation,drop_conditioning=true,epoch=1,total_epochs=2,batch=2,total_batches=3}))
    )"));
    const auto resumed = AsyncMonitorPreviewTestAccess::metrics(*context.asyncMonitor);
    TASSERT_TRUE(resumed.model_metrics.at("conditioning_dropped") == 1);
    TASSERT_TRUE(resumed.model_metrics.at("last_validation_reconstruction_mse") ==
                 validation.model_metrics.at("last_validation_reconstruction_mse"));
    context.resetRuntimeState();
    std::filesystem::remove_all(directory);
    std::cout << "LUMEN_VIZ_BRIDGE_OK\n";
}
