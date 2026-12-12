#include "test_utils.hpp"
#include "AsyncMonitor.hpp"
#include <filesystem>
#include <future>
#include <fstream>
#include <iterator>
#include <numeric>

struct AsyncMonitorPreviewTestAccess {
    static int failedVizWorkerRetry() {
        AsyncMonitor monitor;
        // Model a completed initializer that has not yet been joined. The
        // preflight rejects the retry in this test's display-less environment.
        monitor.viz_thread_ = std::thread(
            [&] { monitor.viz_thread_finished_.store(true, std::memory_order_release); });
        while (!monitor.viz_thread_finished_.load(std::memory_order_acquire))
            std::this_thread::yield();
        monitor.start(false, true);
        TASSERT_TRUE(!monitor.viz_thread_.joinable());
        TASSERT_TRUE(!monitor.vizInitOk() && !monitor.vizInitError().empty());
        monitor.stop();
        return 0;
    }
    static int run() {
        AsyncMonitor monitor;
        Visualizer::BlockFrame frame;
        frame.w = frame.h = 1;
        frame.channels = 1;
        frame.pixels = {37};
        frame.label = "layer/first";
        monitor.setDatasetSample({11}, 1, 1, 1, "completed 0", "caption 0", "", "", "");
        monitor.setLayerBlockImages({frame});
        TASSERT_TRUE(monitor.layer_blocks_dirty_ && monitor.pending_layer_blocks_->size() == 1);
        TASSERT_TRUE(monitor.context_dirty_ &&
                     monitor.pending_dataset_sample_->frame.pixels.front() == 11);
        monitor.layer_blocks_dirty_ = false; // The Viz has displayed this capture.
        monitor.context_dirty_ = false;
        for (int step = 0; step < 4; ++step) {
            monitor.setDatasetSample({static_cast<uint8_t>(128 + step)}, 1, 1, 1,
                                     "sample " + std::to_string(step), "prompt", "", "", "");
            monitor.setDatasetText("next prompt", "", "", "");
            monitor.setLayerBlockImages({}); // Capture may be disabled/skipped during this step.
            TASSERT_TRUE(!monitor.layer_blocks_dirty_ && !monitor.context_dirty_);
            TASSERT_TRUE(monitor.pending_dataset_sample_->frame.pixels.front() == 11);
            TASSERT_TRUE(monitor.pending_dataset_sample_->text.raw == "caption 0");
            TASSERT_TRUE(monitor.pending_layer_blocks_->size() == 1);
            TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels.front() == 37);
        }
        frame.label = "layer/next";
        frame.pixels = {91};
        monitor.setLayerBlockImages({frame});
        TASSERT_TRUE(monitor.layer_blocks_dirty_);
        TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels.front() == 91);
        TASSERT_TRUE(monitor.context_dirty_ &&
                     monitor.pending_dataset_sample_->frame.pixels.front() == 131);
        TASSERT_TRUE(monitor.pending_dataset_sample_->text.raw == "next prompt");
        TASSERT_TRUE(!monitor.staged_dataset_sample_);
        // N+1 can begin before the UI consumes N without changing the ready snapshot.
        monitor.setDatasetSample({255}, 1, 1, 1, "computing N+1", "caption N+1", "", "", "");
        TASSERT_TRUE(monitor.pending_dataset_sample_->frame.pixels.front() == 131);
        TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels.front() == 91);
        TASSERT_TRUE(monitor.staged_dataset_sample_->frame.pixels.front() == 255);
        // Derived images and output are held with their input until the capture is complete.
        std::atomic_store(&monitor.viz_, std::make_shared<Visualizer>(
                                             json{{"visualization", {{"enabled", false}}}}));
        monitor.layer_blocks_dirty_ = monitor.context_dirty_ = false;
        monitor.stageDatasetImage({66}, 1, 1, 1, "next image");
        monitor.setUnderstandingImage({67}, 1, 1, 1, "next understanding");
        monitor.addImage({68}, 1, 1, 1, "next output");
        TASSERT_TRUE(!monitor.context_dirty_ && monitor.pending_images_.empty());
        TASSERT_TRUE(monitor.pending_dataset_sample_->frame.pixels.front() == 131);
        TASSERT_TRUE(monitor.staged_understanding_image_->pixels.front() == 67 &&
                     monitor.staged_images_.size() == 1);
        frame.pixels = {69};
        monitor.setLayerBlockImages({frame});
        TASSERT_TRUE(monitor.pending_dataset_sample_->frame.pixels.front() == 66);
        TASSERT_TRUE(monitor.pending_understanding_image_->pixels.front() == 67);
        TASSERT_TRUE(monitor.pending_images_.front().pixels.front() == 68);
        TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels.front() == 69);
        TASSERT_TRUE(monitor.context_dirty_ && monitor.layer_blocks_dirty_);
        // Annotation geometry and genuine spatial feature matches belong to the
        // same immutable input/output snapshot, and preserve the raw samples.
        json annotation = {
            {"entities", json::array({{{"id", "left"},
                                       {"phrase", "left object"},
                                       {"role", "primary_subject"},
                                       {"bbox", {0., 0., .5, 1.}},
                                       {"skeleton",
                                        {{"name", "custom"},
                                         {"points", json::array({{{"name", "hand"},
                                                                  {"position", {.2, .5}},
                                                                  {"parent", nullptr},
                                                                  {"entities", {"right"}}}})}}}},
                                      {{"id", "right"},
                                       {"phrase", "right object"},
                                       {"role", "object"},
                                       {"bbox", {.5, 0., 1., 1.}}}})},
            {"relations",
             json::array({{{"subject", "left"}, {"predicate", "near"}, {"object", "right"}}})}};
        json config = {{"bbox_loss_weight", 2.f}};
        Visualizer::BlockFrame features;
        features.w = 8;
        features.h = 4;
        features.channels = 1;
        features.label = "vae_conv/blocks/vae_conv/dec/features/Conv2d";
        features.pixels.assign(32, 30);
        features.tensor_sample_channels = 2;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 8; ++x) {
                features.tensor_values.push_back(x < 4 ? 1.f : 0.f);
                features.tensor_values.push_back(x < 4 ? 0.f : 1.f);
            }
        const auto raw = features.tensor_values;
        Visualizer::BlockFrame diff = features;
        diff.label = "vae_conv/err/resdiff_abs";
        diff.tensor_values.clear();
        diff.tensor_sample_channels = 0;
        monitor.setDatasetSample(std::vector<uint8_t>(96, 80), 8, 4, 3, "annotated", "caption", "",
                                 "", "", true, DatasetBBoxOverlay::fromAnnotation(&annotation),
                                 &annotation, &config);
        annotation["entities"][0]["id"] = "changed after staging";
        monitor.setLayerBlockImages({features, diff});
        // Producer keeps untouched tensors; decoration happens only on consumption.
        TASSERT_TRUE(monitor.pending_layer_blocks_->size() == 2);
        TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels == features.pixels);
        const auto decorated = monitor.takeVizUpdate();
        TASSERT_TRUE(decorated.pending_layer_blocks_->size() == 4);
        TASSERT_TRUE(decorated.pending_dataset_sample_->frame.channels == 3);
        TASSERT_TRUE(decorated.pending_dataset_sample_->frame.pixels !=
                     std::vector<uint8_t>(96, 80));
        const auto &blocks = *decorated.pending_layer_blocks_;
        TASSERT_TRUE(blocks[0].tensor_values == raw && blocks[0].channels == 3);
        TASSERT_TRUE(blocks[0].pixels != features.pixels);
        TASSERT_TRUE(blocks[1].label.find("resdiff_abs") != std::string::npos);
        TASSERT_TRUE(blocks[2].label.find("annotation_features") != std::string::npos);
        TASSERT_TRUE(blocks[2].tensor_values.size() == 32);
        TASSERT_NEAR(blocks[2].tensor_values[9], 1.f, 1e-6f);
        TASSERT_TRUE(blocks[2].tensor_info.find("region_cos(left,right)=0.000") !=
                     std::string::npos);
        TASSERT_TRUE(blocks[2].tensor_info.find("point_cos(hand->right)=0.000") !=
                     std::string::npos);
        TASSERT_TRUE(blocks[2].tensor_info.find("changed after staging") == std::string::npos);
        TASSERT_TRUE(blocks[3].label.find("annotation_impact") != std::string::npos);
        TASSERT_NEAR(
            std::accumulate(blocks[3].tensor_values.begin(), blocks[3].tensor_values.end(), 0.f),
            32.f, 1e-4f);
        // No available raw features must be stated, rather than fabricated.
        annotation["entities"][0]["id"] = "left";
        monitor.setDatasetSample(std::vector<uint8_t>(96, 80), 8, 4, 3, "annotated", "caption", "",
                                 "", "", true, DatasetBBoxOverlay::fromAnnotation(&annotation),
                                 &annotation, &config);
        monitor.setLayerBlockImages({diff});
        TASSERT_TRUE(monitor.pending_layer_blocks_->size() == 1);
        const auto geometry_only = monitor.takeVizUpdate();
        TASSERT_TRUE(geometry_only.pending_layer_blocks_->size() == 3);
        TASSERT_TRUE((*geometry_only.pending_layer_blocks_)[1].tensor_info.find(
                         "No aligned raw spatial features") != std::string::npos);
        // A newer input must never recolor the completed previous capture.
        monitor.setDatasetSample(std::vector<uint8_t>(96, 80), 8, 4, 3, "previous", "caption", "",
                                 "", "", true, {}, &annotation, &config);
        monitor.setLayerBlockImages({features, diff});
        auto changed = annotation;
        changed["entities"][0]["id"] = "future";
        monitor.setDatasetSample(std::vector<uint8_t>(96, 90), 8, 4, 3, "future", "caption", "", "",
                                 "", true, {}, &changed, &config);
        const auto previous = monitor.takeVizUpdate();
        TASSERT_TRUE(previous.pending_dataset_sample_->frame.label == "previous");
        TASSERT_TRUE((*previous.pending_layer_blocks_)[2].tensor_info.find("future") ==
                     std::string::npos);
        TASSERT_TRUE(monitor.pending_layer_blocks_->size() == 2);
        // Continue the existing mailbox test with its original unannotated input.
        monitor.setDatasetSample({66}, 1, 1, 1, "next image", "", "", "", "");
        frame.pixels = {69};
        monitor.setLayerBlockImages({frame});
        // A slow consumer keeps its immutable snapshot without blocking training.
        auto displayed = monitor.takeVizUpdate();
        TASSERT_TRUE(displayed.pending_dataset_sample_->frame.pixels.front() == 66);
        TASSERT_TRUE(displayed.pending_layer_blocks_->front().pixels.front() == 69);
        std::promise<void> consuming, release;
        auto release_future = release.get_future();
        auto slow_consumer = std::async(std::launch::async, [&] {
            auto capture = std::move(displayed);
            consuming.set_value();
            release_future.wait();
            return capture.pending_layer_blocks_->front().pixels.front() == 69 &&
                   capture.pending_dataset_sample_->frame.pixels.front() == 66;
        });
        consuming.get_future().wait();
        auto producer = std::async(std::launch::async, [&] {
            for (int i = 0; i < 32; ++i) {
                monitor.setDatasetSample({static_cast<uint8_t>(i)}, 1, 1, 1, "input", "", "", "",
                                         "");
                auto next = frame;
                next.pixels = {static_cast<uint8_t>(i)};
                monitor.setLayerBlockImages({std::move(next)});
            }
        });
        const bool progressed =
            producer.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
        release.set_value();
        producer.get();
        TASSERT_TRUE(slow_consumer.get() && progressed);
        auto newest = monitor.takeVizUpdate();
        TASSERT_TRUE(newest.pending_dataset_sample_->frame.pixels.front() == 31);
        TASSERT_TRUE(newest.pending_layer_blocks_->front().pixels.front() == 31);
        TASSERT_TRUE(!monitor.takeVizUpdate().layer_blocks_dirty_);
        // Realistic dense traced mask: publication must not run rasterization,
        // and intermediate packets must be replaced even with no UI consumer.
        json polygon = json::array();
        for (int i = 0; i < 96; ++i) {
            const double a = i * 6.283185307179586 / 96;
            polygon.push_back({.5 + .4 * std::cos(a), .5 + .4 * std::sin(a)});
        }
        json dense = {
            {"entities", json::array({{{"id", "person"},
                                       {"phrase", "person"},
                                       {"role", "primary_subject"},
                                       {"bbox", {.1, .1, .9, .9}},
                                       {"mask", {{"type", "polygon"}, {"points", polygon}}}}})}};
        Visualizer::BlockFrame large;
        large.w = large.h = 256;
        large.channels = 3;
        large.pixels.assign(256 * 256 * 3, 80);
        large.pixels_real = large.pixels;
        large.label = "vae_conv/dec/recon";
        const auto publish_ms = [&](const json *a) {
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < 12; ++i) {
                monitor.setDatasetSample(large.pixels, 256, 256, 3, std::to_string(i), "", "", "",
                                         "", a != nullptr, {}, a, &config);
                auto frames = std::vector<Visualizer::BlockFrame>(6, large);
                auto diff = large;
                diff.label = "vae_conv/err/resdiff_abs";
                frames.push_back(std::move(diff));
                monitor.setLayerBlockImages(std::move(frames));
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             begin)
                       .count() /
                   12;
        };
        publish_ms(nullptr);
        publish_ms(&dense); // Warm allocation caches.
        const double plain_ms = publish_ms(nullptr), annotated_ms = publish_ms(&dense);
        TASSERT_TRUE(monitor.pending_layer_blocks_->size() == 7);
        TASSERT_TRUE(monitor.pending_layer_blocks_->front().pixels == large.pixels);
        const auto ready = monitor.takeVizUpdate();
        TASSERT_TRUE(ready.pending_layer_blocks_->size() == 9);
        TASSERT_TRUE(ready.pending_dataset_sample_->frame.label == "11");
        std::cout << "ANNOTATION_PUBLICATION_MS plain=" << plain_ms << " annotated=" << annotated_ms
                  << "\n";
        return 0;
    }
};

int main() {
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::run() == 0);
#if !defined(_WIN32)
    // A missing backend/display must stay an ordinary initialization failure,
    // even when Args.parse and Viz.create request startup repeatedly.
    const char *display_env = std::getenv("DISPLAY");
    const char *wayland_env = std::getenv("WAYLAND_DISPLAY");
    const std::string display = display_env ? display_env : "",
                      wayland = wayland_env ? wayland_env : "";
    unsetTestEnvironment("DISPLAY");
    unsetTestEnvironment("WAYLAND_DISPLAY");
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::failedVizWorkerRetry() == 0);
    {
        AsyncMonitor monitor;
        for (int attempt = 0; attempt < 5; ++attempt) {
            monitor.start(false, true);
            TASSERT_TRUE(!monitor.vizInitOk());
            TASSERT_TRUE(!monitor.vizInitError().empty());
        }
        monitor.stop();
        monitor.start(false, true); // Restart after a failed launch and stop.
        TASSERT_TRUE(!monitor.vizInitOk());
        monitor.stop();
    }
    if (display_env)
        setTestEnvironment("DISPLAY", display.c_str());
    if (wayland_env)
        setTestEnvironment("WAYLAND_DISPLAY", wayland.c_str());
#endif
    const auto path =
        std::filesystem::temp_directory_path() /
        ("mimir_monitor_owned_history_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".csv");
    std::filesystem::remove(path);
    {
        AsyncMonitor monitor;
        monitor.configureMetricsCsv(path.string());
        monitor.start(false, false);
        AsyncMonitor::Metrics m;
        m.epoch = 2;
        m.batch = 3;
        m.loss = 0.375f;
        m.lr = 0.001f;
        monitor.updateMetrics(m);
        m.batch = 4;
        m.loss = 0.25f;
        monitor.updateMetrics(m);
        monitor.updateValidation(true, 4, 1, 2, false, false, 0.5f, 0.2f, 0.f);
        monitor.updateValidation(false, 4, 2, 2, true, true, 0.125f, 0.25f, 0.f, "reward");
        monitor.updateValidation(false, 4, 2, 2, true, true, 0.125f, 0.25f, 0.f, "reward");
        TASSERT_TRUE(monitor.metricsHistorySnapshot().size() == 3);
        monitor.setTrainingPaused(true);
        std::promise<void> entered;
        auto blocked = std::async(std::launch::async, [&] {
            entered.set_value();
            monitor.waitWhileTrainingPaused();
        });
        entered.get_future().wait();
        TASSERT_TRUE(blocked.wait_for(std::chrono::milliseconds(60)) ==
                     std::future_status::timeout);
        monitor.setTrainingPaused(false);
        TASSERT_TRUE(blocked.wait_for(std::chrono::seconds(1)) == std::future_status::ready);
        blocked.get();
        monitor.setTrainingPaused(true);
        auto stopping = std::async(std::launch::async, [&] { monitor.waitWhileTrainingPaused(); });
        monitor.stop();
        TASSERT_TRUE(stopping.wait_for(std::chrono::seconds(1)) == std::future_status::ready);
        stopping.get();
    }
    {
        AsyncMonitor resumed;
        resumed.configureMetricsCsv(path.string());
        auto history = resumed.metricsHistorySnapshot();
        TASSERT_TRUE(history.size() == 3 && history.back().is_val);
        TASSERT_TRUE(resumed.metricsHistorySnapshot(2).size() == 1);
        TASSERT_TRUE(resumed.metricsHistorySnapshot(3).empty());
        TASSERT_NEAR(history.front().loss, 0.375f, 1e-7f);
        TASSERT_TRUE(history.back().val_feedback == "reward");
        AsyncMonitor::Metrics m;
        m.epoch = 3;
        m.batch = 1;
        m.loss = 0.0625f;
        resumed.updateMetrics(m);
        resumed.flushMetricsCsv();
        history = MetricsCsv::read(path.string());
        TASSERT_TRUE(history.size() == 4 && history.back().step == 3);
        TASSERT_NEAR(history.back().loss, 0.0625f, 1e-7f);
    }
    // A checkpoint directory is a CSV destination directory, never the CSV file itself.
    const auto directory =
        std::filesystem::temp_directory_path() / "mimir_metrics_checkpoint_directory";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto directory_csv = directory / "loss_history.csv";
    {
        AsyncMonitor directory_monitor;
        directory_monitor.configureMetricsCsv(directory.string());
        AsyncMonitor::Metrics metrics;
        metrics.epoch = 1;
        metrics.batch = 1;
        metrics.loss = 0.75f;
        directory_monitor.updateMetrics(metrics);
        directory_monitor.flushMetricsCsv();
        TASSERT_TRUE(std::filesystem::is_regular_file(directory_csv));
        const auto records = MetricsCsv::read(directory_csv.string());
        TASSERT_TRUE(records.size() == 1);
        TASSERT_NEAR(records.front().loss, 0.75f, 1e-7f);
    }
    {
        AsyncMonitor directory_resume;
        directory_resume.configureMetricsCsv(directory.string());
        TASSERT_TRUE(directory_resume.metricsHistorySnapshot().size() == 1);
        AsyncMonitor::Metrics metrics;
        metrics.epoch = 2;
        metrics.batch = 1;
        metrics.loss = 0.25f;
        directory_resume.updateMetrics(metrics);
        directory_resume.flushMetricsCsv();
        TASSERT_TRUE(MetricsCsv::read(directory_csv.string()).size() == 2);
    }
    {
        AsyncMonitor future_directory;
        const auto future = directory / "new_subdirectory";
        future_directory.configureMetricsCsv(future.string() + "/");
        AsyncMonitor::Metrics metrics;
        metrics.epoch = 1;
        metrics.batch = 1;
        metrics.loss = 0.5f;
        future_directory.updateMetrics(metrics);
        future_directory.flushMetricsCsv();
        TASSERT_TRUE(MetricsCsv::read((future / "loss_history.csv").string()).size() == 1);
    }
    std::filesystem::remove_all(directory);

    // Legacy htop header remains appendable without introducing mismatched columns.
    const auto legacy = path.string() + ".legacy";
    {
        std::ofstream file(legacy);
        file << MetricsCsv::header.substr(0, MetricsCsv::header.find(",val_feedback")) << '\n';
    }
    MetricsRecord r{};
    r.loss = 0.5f;
    r.is_val = true;
    r.val_step_id = 7;
    TASSERT_TRUE(MetricsCsv::append(legacy, r));
    TASSERT_TRUE(MetricsCsv::read(legacy).size() == 1);
    {
        std::ofstream file(legacy, std::ios::app);
        file << "partial,row";
    }
    r.val_feedback = "reward, quoted \"text\"";
    TASSERT_TRUE(MetricsCsv::append(legacy, r));
    TASSERT_TRUE(MetricsCsv::read(legacy).size() == 2);
    const auto exported = path.string() + ".export";
    TASSERT_TRUE(MetricsCsv::write(exported, {r}));
    TASSERT_TRUE(MetricsCsv::read(exported).front().val_feedback == r.val_feedback);
    std::filesystem::remove(exported);
    std::filesystem::remove(path);
    std::filesystem::remove(legacy);
    return 0;
}
