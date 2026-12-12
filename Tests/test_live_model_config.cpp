#include "test_utils.hpp"
#include "Model.hpp"
#include "AsyncMonitor.hpp"
#include <thread>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>

struct AsyncMonitorPreviewTestAccess {
    static void open(AsyncMonitor &monitor) {
        monitor.htop_ = std::make_shared<HtopDisplay>(-1);
        monitor.htop_->setRuntimeConfiguration(std::atomic_load(&monitor.runtime_config_));
        monitor.processHtopKey('D');
    }
    static void key(AsyncMonitor &monitor, char key) { monitor.processHtopKey(key); }
    static void liveReport() {
        const auto directory =
            std::filesystem::temp_directory_path() /
            ("mimir-live-report-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Model model;
        model.modelConfig = {{"type", "basic_mlp"},
                             {"checkpoint_dir", directory.string()},
                             {"training_state", {{"global_step", 7}}},
                             {"optimizer", "sgd"},
                             {"recon_loss", "mse"}};
        model.push("linear", "Linear", 1);
        auto &layer = model.getMutableLayers().back();
        layer.in_features = layer.out_features = 1;
        layer.use_bias = false;
        layer.inputs = {"__input__"};
        layer.output = "x";
        model.allocateParams();
        layer.getWeights()[0] = 1.f;
        Optimizer optimizer;
        optimizer.type = OptimizerType::SGD;
        optimizer.step = 7;
        model.publishRuntimeConfiguration(&optimizer);
        AsyncMonitor monitor;
        monitor.bindRuntimeConfiguration(model.runtimeConfiguration());
        monitor.configureLatentSpace(model.modelConfig);
        model.bindLatentSpaceControl(monitor.latentSpaceControl());
        monitor.configureMetricsCsv("", false);
        AsyncMonitor::Metrics metrics;
        metrics.epoch = 1;
        metrics.batch = 7;
        metrics.loss = 0.5f;
        metrics.lr = 0.001f;
        monitor.updateMetrics(metrics);
        monitor.configureGraphReport(model.modelConfig);
        const auto control = monitor.graph_report_control_;
        if (control->state.load() != GraphReportControl::State::Ready)
            throw std::runtime_error(control->messageSnapshot());
        control->requested.store(true);
        monitor.graph_report_worker_cv_.notify_one();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (std::chrono::steady_clock::now() < deadline) {
            // Only this owner thread may capture weights and optimizer moments.
            model.applyRuntimeOptimizerConfiguration(optimizer);
            const auto state = control->state.load(std::memory_order_acquire);
            if (state == GraphReportControl::State::Complete ||
                state == GraphReportControl::State::Failed)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        monitor.stop();
        if (control->state.load() != GraphReportControl::State::Complete)
            throw std::runtime_error(control->messageSnapshot());
        std::ifstream input(directory / "basic_mlp_graph_report.html");
        const std::string html((std::istreambuf_iterator<char>(input)), {});
        const std::string marker = "<script type=\"application/json\" id=\"model-debug-data\">";
        const auto start = html.find(marker);
        if (start == std::string::npos)
            throw std::runtime_error("live HTML report missing model snapshot");
        const auto data_start = start + marker.size();
        const auto dump =
            json::parse(html.substr(data_start, html.find("</script>", data_start) - data_start));
        if (dump.at("visualizations_3d").size() != 6 ||
            dump.at("model_config").at("training_state").at("global_step") != 7)
            throw std::runtime_error("live report lost current step or 3D views");
        if (layer.getWeights()[0] != 1.f || optimizer.step != 7)
            throw std::runtime_error("live report changed training state");
        std::filesystem::remove_all(directory);
        std::cout << "LIVE_GRAPH_REPORT_OK step=7 views=6 owner_thread_snapshot=1" << std::endl;
    }
    static bool independentKlControls() {
        AsyncMonitor monitor;
        auto config = std::make_shared<LiveModelConfig>();
        config->publish(
            {{"kl_mu_weight", 1.0, LiveModelConfig::Owner::Model, 0, 1e6, {}, "", std::nullopt},
             {"kl_logvar_weight",
              1.0,
              LiveModelConfig::Owner::Model,
              0,
              1e6,
              {},
              "",
              std::nullopt}});
        monitor.bindRuntimeConfiguration(config);
        if (monitor.htopLiveParameterCount() != 7)
            return false;
        monitor.live_selected_parameter_ = 5;
        monitor.adjustHtopSelectedParameter(-1);
        for (const auto &e : config->snapshot()) {
            if (e.key == "kl_mu_weight" &&
                (!e.pending || std::abs(e.pending->get<double>() - .9) > 1e-6))
                return false;
            if (e.key == "kl_logvar_weight" && e.pending)
                return false;
        }
        monitor.live_selected_parameter_ = 6;
        monitor.adjustHtopSelectedParameter(1);
        for (const auto &e : config->snapshot())
            if (e.key == "kl_logvar_weight" &&
                (!e.pending || std::abs(e.pending->get<double>() - 1.1) > 1e-6))
                return false;
        return !monitor.live_overrides_enabled_.load();
    }
    static bool crossEntropyControls() {
        AsyncMonitor monitor;
        auto config = std::make_shared<LiveModelConfig>();
        config->publish({{"recon_loss",
                          "ce",
                          LiveModelConfig::Owner::Model,
                          0,
                          0,
                          {"ce"},
                          "token logits",
                          std::nullopt}});
        monitor.bindRuntimeConfiguration(config);
        monitor.updateRuntimeTrainParams(0.001f, 0, 0.001f, 1000, "CROSS_ENTROPY");
        // With overrides disabled the manual slots are intentionally inactive;
        // the runtime value is what the interfaces display and training uses.
        const auto effective_loss = [&]() -> std::string {
            const auto live = monitor.liveTrainParamsSnapshot();
            return live.overrides_enabled
                       ? live.recon_loss
                       : AsyncMonitor::reconLossName(monitor.runtime_recon_loss_index_.load());
        };
        if (effective_loss() != "ce")
            return false;
        monitor.live_selected_parameter_ = 4;
        monitor.adjustHtopSelectedParameter(1);
        monitor.adjustHtopSelectedParameter(-1);
        if (monitor.live_overrides_enabled_.load() || effective_loss() != "ce")
            return false;
        std::string error;
        if (!config->request("recon_loss", "XENT", error) ||
            config->request("recon_loss", "bce", error))
            return false;
        const auto requested = monitor.liveTrainParamsSnapshot();
        if (!requested.overrides_enabled || requested.recon_loss != "ce")
            return false;
        // Editing an unrelated live value must preserve CE rather than turn it
        // into MSE through a monitor/Viz conversion with an incomplete enum.
        monitor.live_selected_parameter_ = 0;
        monitor.adjustHtopSelectedParameter(1);
        if (monitor.liveTrainParamsSnapshot().recon_loss != "ce")
            return false;
        monitor.adjustHtopSelectedParameter(-1);
        return monitor.liveTrainParamsSnapshot().recon_loss == "ce";
    }
    static bool visible(AsyncMonitor &monitor) { return monitor.htop_->debugJsonVisible(); }
};

static size_t index_of(const std::shared_ptr<LiveModelConfig> &config, const std::string &key) {
    const auto rows = config->snapshot();
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].key == key)
            return i;
    throw std::runtime_error("missing row " + key);
}
static void reportExportAndDirectory() {
    Model model;
    model.modelConfig = {{"type", "basic_mlp"},
                         {"checkpoint_dir", "/tmp/mimir-model-output/checkpoints"}};
    model.push("linear", "Linear", 1);
    auto &layer = model.getMutableLayers().back();
    layer.in_features = layer.out_features = 1;
    layer.use_bias = false;
    layer.inputs = {"__input__"};
    layer.output = "x";
    model.allocateParams();
    layer.getWeights()[0] = 1.f;
    model.publishRuntimeConfiguration();
    auto config = model.runtimeConfiguration();
    if (config->debugJsonDirectory() != "/tmp/mimir-model-output/checkpoints")
        throw std::runtime_error("checkpoint default directory not published");
    DebugJsonExportDialog dialog;
    dialog.open(config->debugJsonDirectory());
    if (dialog.directory != "/tmp/mimir-model-output/checkpoints")
        throw std::runtime_error("modal default directory");
    dialog.directory = "/tmp/user-chosen-directory";
    dialog.open(config->debugJsonDirectory());
    if (dialog.directory != "/tmp/user-chosen-directory")
        throw std::runtime_error("modal lost user directory");
    config->setDebugJsonDirectory("/tmp/another-model");
    dialog.open(config->debugJsonDirectory());
    if (dialog.directory != "/tmp/another-model")
        throw std::runtime_error("modal did not follow model change");
    const auto path =
        std::filesystem::temp_directory_path() /
        ("mimir-report-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    auto request = config->requestReportExport(path.string());
    if (!request || request->done.load() || config->requestReportExport(path.string()))
        throw std::runtime_error("report request queue");
    Optimizer optimizer;
    optimizer.type = OptimizerType::SGD;
    optimizer.step = 7;
    model.modelConfig["training_state"] = {{"global_step", 7}};
    model.applyRuntimeConfiguration(&optimizer);
    if (!request->done.load(std::memory_order_acquire) || !request->error.empty())
        throw std::runtime_error("report export not serviced at model boundary");
    std::ifstream input(path);
    json report;
    input >> report;
    if (report.at("format") != "mimir_debug_dump" || report.at("visualizations_3d").size() != 6)
        throw std::runtime_error("rich report snapshot incomplete");
    if (report.at("visualizations_3d").at(0).at("document").at("model").at("optimizer_step") != 7)
        throw std::runtime_error("report step mismatch");
    if (layer.getWeights()[0] != 1.f || optimizer.step != 7)
        throw std::runtime_error("report changed training state");
    std::filesystem::remove(path);
}
int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--report") {
        AsyncMonitorPreviewTestAccess::liveReport();
        return 0;
    }
    reportExportAndDirectory();
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::independentKlControls());
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::crossEntropyControls());
    for (const auto *alias : {"ce", "CE", "cross_entropy", "cross-entropy", "XENT"}) {
        const int index = mimir::viz::reconstructionLossIndex(alias);
        TASSERT_TRUE(index == 6 && std::string(mimir::viz::reconstructionLossName(index)) == "ce");
    }
    auto loss_choices = std::make_shared<LiveModelConfig>();
    loss_choices->publish({{"recon_loss",
                            "mse",
                            LiveModelConfig::Owner::Model,
                            0,
                            0,
                            {"mse", "mae", "huber", "charbonnier", "gaussian_nll", "bce"},
                            "pixels",
                            std::nullopt}});
    TASSERT_TRUE(mimir::viz::nextReconstructionLoss(5, 1, loss_choices) == 0);
    TASSERT_TRUE(mimir::viz::nextReconstructionLoss(0, -1, loss_choices) == 5);
    TASSERT_TRUE(mimir::viz::nextReconstructionLoss(5, 1, {}) == 6);
    TASSERT_TRUE(mimir::viz::nextReconstructionLoss(6, 1, {}) == 0);
    Model model;
    model.modelConfig = {{"type", "basic_mlp"},
                         {"bbox_loss_weight", 1.0},
                         {"hidden_dim", 16},
                         {"training", {{"epochs", 10}}}};
    model.push("linear", "Linear", 1);
    auto &layer = model.getMutableLayers()[0];
    layer.inputs = {"__input__"};
    layer.output = "x";
    layer.in_features = layer.out_features = 1;
    layer.use_bias = false;
    model.allocateParams();
    layer.getWeights()[0] = 1;
    // UI requests do not touch model data; the next forward services the export.
    auto export_control = model.runtimeConfiguration();
    AsyncMonitor export_monitor;
    export_monitor.bindRuntimeConfiguration(export_control);
    AsyncMonitorPreviewTestAccess::open(export_monitor);
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::visible(export_monitor));
    TASSERT_TRUE(export_control->debugJsonStatus().empty());
    model.forwardPass(std::vector<float>{2}, true); // Training continues during input.
    for (char c : std::string("checkpoints/debug/custom folder"))
        AsyncMonitorPreviewTestAccess::key(export_monitor, c);
    AsyncMonitorPreviewTestAccess::key(export_monitor, '\t');
    for (char c : std::string("live_test.json"))
        AsyncMonitorPreviewTestAccess::key(export_monitor, c);
    AsyncMonitorPreviewTestAccess::key(export_monitor, '\n');
    TASSERT_TRUE(!AsyncMonitorPreviewTestAccess::visible(export_monitor));
    TASSERT_TRUE(!export_control->requestDebugJson());
    TASSERT_TRUE(export_control->debugJsonStatus() == "DebugJSON en attente");
    model.forwardPass(std::vector<float>{2}, true);
    const auto export_status = export_control->debugJsonStatus();
    TASSERT_TRUE(export_status.find("DebugJSON : ") == 0);
    const auto export_path = export_status.substr(std::string("DebugJSON : ").size());
    TASSERT_TRUE(export_path == "checkpoints/debug/custom folder/live_test.json");
    std::ifstream debug_file(export_path);
    nlohmann::json debug_dump;
    debug_file >> debug_dump;
    TASSERT_TRUE(debug_dump["format"] == "mimir_debug_dump");
    debug_file.close();
    TASSERT_TRUE(layer.getWeights()[0] == 1);
    model.forwardPass(std::vector<float>{3}, true);
    TASSERT_TRUE(export_control->debugJsonStatus() == export_status);
    std::filesystem::remove(export_path);

    Optimizer opt;
    opt.type = OptimizerType::ADAMW;
    opt.decay_strategy = LRDecayStrategy::NONE;
    opt.initial_lr = 0.1f;
    opt.weight_decay = 0;
    model.publishRuntimeConfiguration(&opt);
    auto config = model.runtimeConfiguration();
    // Repeated publication may reuse unchanged metadata, but direct edits to
    // public model/optimizer state must be visible on the very next publication.
    model.publishRuntimeConfiguration(&opt);
    model.modelConfig["training"]["epochs"] = 12;
    opt.beta1 = 0.8f;
    model.publishRuntimeConfiguration(&opt);
    bool saw_epochs = false, saw_beta = false;
    for (const auto &entry : config->snapshot()) {
        if (entry.key == "training/epochs")
            saw_epochs = entry.value == 12;
        if (entry.key == "beta1")
            saw_beta = std::abs(entry.value.get<float>() - 0.8f) < 1e-6f;
    }
    TASSERT_TRUE(saw_epochs && saw_beta);

    TASSERT_TRUE(config->modelGraph() != nullptr);
    config->requestModelGraph(true);
    model.forwardPass(std::vector<float>{3}, true);
    const auto graph_snapshot = config->modelGraph();
    TASSERT_TRUE(graph_snapshot->at("nodes").size() == model.getLayers().size());
    TASSERT_TRUE(graph_snapshot->at("mode") != "en attente");
    config->requestModelGraph(false);

    std::string error;
    TASSERT_TRUE(!config->request("hidden_dim", "32", error));
    TASSERT_TRUE(!config->request("training/epochs", "2", error));
    TASSERT_TRUE(!config->request("unknown", "2", error));
    TASSERT_TRUE(config->snapshot()[index_of(config, "bbox_loss_weight")].owner ==
                 LiveModelConfig::Owner::Model);
    TASSERT_TRUE(!config->request("bbox_loss_weight", "-1", error));
    TASSERT_TRUE(!config->request("bbox_loss_weight", "nan", error));
    TASSERT_TRUE(!config->request("bbox_loss_weight", "true", error));
    TASSERT_TRUE(config->request("bbox_loss_weight", "0", error));
    for (const auto &key :
         {"relation_primary_weight", "relation_secondary_weight", "relation_other_weight"}) {
        TASSERT_TRUE(config->snapshot()[index_of(config, key)].owner ==
                     LiveModelConfig::Owner::Model);
        TASSERT_TRUE(!config->request(key, "-1", error));
        TASSERT_TRUE(!config->request(key, "nan", error));
        TASSERT_TRUE(config->request(key, "4", error));
    }
    TASSERT_TRUE(model.modelConfig["bbox_loss_weight"] == 1.0);

    TASSERT_TRUE(!config->request("grad_clip_norm", "nan", error));
    TASSERT_TRUE(!config->request("grad_clip_norm", "-1", error));
    TASSERT_TRUE(!config->request("beta1", "1", error));
    TASSERT_TRUE(!config->request("epsilon", "0", error));
    TASSERT_TRUE(config->request("weight_decay", "0.5", error));
    TASSERT_TRUE(config->request("grad_clip_norm", "1", error));
    TASSERT_TRUE(!model.modelConfig.contains("grad_clip_norm"));
    // Forward consumes model changes; optimizer changes wait for its boundary.
    model.forwardPass(std::vector<float>{100}, true);
    TASSERT_TRUE(model.modelConfig["grad_clip_norm"] == 1);
    TASSERT_TRUE(model.modelConfig["bbox_loss_weight"] == 0);
    TASSERT_TRUE(model.modelConfig["relation_primary_weight"] == 4);
    TASSERT_TRUE(model.modelConfig["relation_secondary_weight"] == 4);
    TASSERT_TRUE(model.modelConfig["relation_other_weight"] == 4);
    TASSERT_TRUE(opt.weight_decay == 0);
    model.backwardPass({1});
    model.optimizerStep(opt, 0.1f, nullptr);
    TASSERT_NEAR(opt.weight_decay, 0.5f, 1e-6f);
    TASSERT_NEAR(layer.getWeights()[0], 0.85f, 1e-5f);
    TASSERT_TRUE(model.modelConfig["hidden_dim"] == 16);

    AsyncMonitor monitor;
    monitor.bindRuntimeConfiguration(config);
    monitor.updateRuntimeTrainParams(0.001f, 0, 0, 0, "mse");
#ifdef ENABLE_VIZ
    if (argc > 1 && std::string(argv[1]) == "--viz") {
        Visualizer viz(json{{"visualization",
                             {{"enabled", true},
                              {"window_width", 1000},
                              {"window_height", 720},
                              {"window_title", "Mimir configuration test"},
                              {"fps_limit", 30}}}});
        viz.setLossLogEnabled(false);
        viz.setRuntimeConfiguration(config);
        TASSERT_TRUE(viz.initialize());
        bool applied = false;
        std::cout << "CONFIG_READY " << index_of(config, "learning_rate") << std::endl;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (viz.isOpen() && std::chrono::steady_clock::now() < deadline) {
            viz.processEvents();
            viz.update();
            const auto live = monitor.liveTrainParamsSnapshot();
            if (live.overrides_enabled && std::abs(live.lr - 0.02f) < 1e-6f) {
                applied = true;
                break;
            }
        }
        viz.shutdown();
        TASSERT_TRUE(applied);
        std::cout << "CONFIG_VIZ_APPLIED" << std::endl;
        return 0;
    }
#endif
    if (argc > 1 && std::string(argv[1]) == "--htop") {
        // PTY integration: C opens, arrows choose learning_rate, Enter edits,
        // typing 0.02 + Enter submits, and the training thread acknowledges.
        monitor.configureMetricsCsv("", false);
        monitor.start(true, false);
        bool applied = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            const auto live = monitor.liveTrainParamsSnapshot();
            if (live.overrides_enabled && std::abs(live.lr - 0.02f) < 1e-6f) {
                applied = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        monitor.stop();
        TASSERT_TRUE(applied);
        return 0;
    }
    RuntimeConfigEditor editor;
    TASSERT_TRUE(!editor.visible);
    editor.toggle();
    editor.selected = index_of(config, "learning_rate");
    editor.enter(*config);
    TASSERT_TRUE(editor.editing);
    for (char c : std::string("0.02"))
        editor.text(c);
    editor.enter(*config);
    TASSERT_TRUE(!editor.editing);
    TASSERT_TRUE(config->snapshot()[index_of(config, "learning_rate")].pending.has_value());
    const auto live = monitor.liveTrainParamsSnapshot();
    TASSERT_TRUE(live.overrides_enabled);
    TASSERT_NEAR(live.lr, 0.02f, 1e-7f);
    monitor.updateRuntimeTrainParams(0.0001f, 0, 0, 0, "mse");
    TASSERT_NEAR(monitor.liveTrainParamsSnapshot().lr, 0.02f, 1e-7f);
    TASSERT_TRUE(!config->snapshot()[index_of(config, "learning_rate")].pending.has_value());
    TASSERT_TRUE(!config->request("lr_warmup_steps", "2.5", error));
    TASSERT_TRUE(!config->request("validation_enabled", "1", error));
    TASSERT_TRUE(config->request("validation_enabled", "true", error));
    TASSERT_TRUE(monitor.validationEnabledSnapshot());
    editor.enter(*config);
    editor.text('7');
    editor.cancel();
    TASSERT_NEAR(monitor.liveTrainParamsSnapshot().lr, 0.02f, 1e-7f);
    editor.cancel();
    TASSERT_TRUE(!editor.visible);

    // Publishing a runtime snapshot cannot discard an unconsumed user edit.
    TASSERT_TRUE(config->request("beta2", "0.95", error));
    model.publishRuntimeConfiguration(&opt);
    model.applyRuntimeOptimizerConfiguration(opt);
    TASSERT_NEAR(opt.beta2, 0.95f, 1e-7f);
    TASSERT_TRUE(!config->snapshot()[index_of(config, "beta2")].pending.has_value());
    Model dropout;
    dropout.push("dropout", "Dropout", 0);
    dropout.getMutableLayers()[0].inputs = {"__input__"};
    dropout.allocateParams();
    dropout.publishRuntimeConfiguration();
    TASSERT_TRUE(dropout.runtimeConfiguration()->request("dropout", "0", error));
    TASSERT_TRUE(dropout.forwardPass(std::vector<float>{1, 2, 3}, true) ==
                 std::vector<float>({1, 2, 3}));
    TASSERT_TRUE(dropout.getLayers()[0].dropout_p == 0);
    return 0;
}
