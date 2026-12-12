#ifdef NDEBUG
#undef NDEBUG
#endif
#include "Helpers.hpp"
#include "DatasetPrefetcher.hpp"
#include "Models/NLP/CausalLMModel.hpp"
#include <cassert>
#include <chrono>
#include <functional>

int main() {
    const auto root = fs::temp_directory_path() /
                      ("mimir-index-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "data");
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{root};
    auto put = [&](const std::string &name, const std::string &text) {
        std::ofstream out(root / name, std::ios::binary);
        out << text;
    };
    const std::string one =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>alpha beta\n<ASSISTANT>gamma delta\n\n";
    const std::string two =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>gamma beta\n<ASSISTANT>alpha delta\n\n";
    const std::string val =
        "<SYSTEM>abcdefghijklmnopqrstuvwxyz\n<USER>delta beta\n<ASSISTANT>beta alpha\n\n";
    put("data/a.txt", one);
    put("data/b.txt", two);
    put("data/val.txt", val);
    put("README.md", "This must never become training text.");
    put("metadata.json", "{\"private_metadata\":true}");
    auto entry = [&](const std::string &path, const std::string &text) {
        return json{{"path", path}, {"bytes", text.size()}, {"sha256", sha256(text)}};
    };
    json profile = {{"format", "causal_dialogue_v1"},
                    {"splits",
                     {{"train", json::array({entry("data/a.txt", one), entry("data/b.txt", two)})},
                      {"validation", json::array({entry("data/val.txt", val)})},
                      {"test", json::array()}}}};
    json document = {{"schema", "mimir.dataset_index"},
                     {"version", 1},
                     {"default_profile", "discussion"},
                     {"profiles", {{"discussion", profile}}}};
    auto save = [&]() { put("dataset.index.json", document.dump()); };
    auto fails = [&](const std::function<void()> &fn) {
        bool failed = false;
        try {
            fn();
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    };
    save();
    auto index = Mimir::DatasetIndex::load(root);
    assert(index && index->profile == "discussion");
    assert(Mimir::DatasetIndex::readSplit(*index, "train", 4096) == one + two);
    assert(Mimir::DatasetIndex::readSplit(*index, "test", 4096).empty());
    fails([&] { Mimir::DatasetIndex::readSplit(*index, "train", 4); });
    fails([&] { Mimir::DatasetIndex::load(root, "unknown"); });
    auto items = loadDataset(root.string());
    assert(items.size() == 2 && !items[0].text.has_value());
    assert(items[0].dataset_metadata->at("split") == "train");
    assert(items[0].loadText() && *items[0].text == one);
    {
        DatasetPrefetcher::Options options;
        options.ahead = 1;
        options.max_bytes = 1024 * 1024;
        DatasetPrefetcher queue(items, options);
        auto lease = queue.acquire(0, DatasetPrefetcher::Format::Text);
        assert(lease && lease->error.empty() && lease->item.dataset_metadata);
        assert(lease->item.dataset_metadata->at("profile") == "discussion");
        assert(lease->item.text && *lease->item.text == one);
    }
    auto heldout = loadDataset(root.string(), 64, 64, 1, "", "discussion", "validation");
    assert(heldout.size() == 1 && heldout[0].text_file == (root / "data/val.txt").string());
    put("stale-cache.json", "{}");
    auto cached = loadDatasetCached(root.string(), 64, 64, 1, (root / "stale-cache.json").string(),
                                    1024, true, "discussion", "validation");
    assert(cached.size() == 1 && cached[0].dataset_metadata->at("split") == "validation");
    assert(loadDataset(root.string(), 64, 64, 2).empty());
    document["profiles"]["discussion"]["splits"]["validation"][0] = entry("data/a.txt", one);
    save();
    fails([&] { Mimir::DatasetIndex::load(root); });
    fs::create_symlink(root / "data/a.txt", root / "alias.txt");
    document["profiles"]["discussion"]["splits"]["validation"][0] = entry("alias.txt", one);
    save();
    fails([&] { Mimir::DatasetIndex::load(root); });
    document["profiles"]["discussion"] = profile;
    document["profiles"]["discussion"]["splits"]["train"][0]["path"] = "../escape.txt";
    save();
    fails([&] { Mimir::DatasetIndex::load(root); });
    document["profiles"]["discussion"] = profile;
    document["profiles"]["discussion"]["max_corpus_bytes"] = -1;
    save();
    fails([&] { Mimir::DatasetIndex::load(root); });
    document["profiles"]["discussion"] = profile;
    put("data/test.txt", val);
    document["profiles"]["discussion"]["splits"]["test"] =
        json::array({entry("data/test.txt", val)});
    document["profiles"]["discussion"]["splits"]["test"][0]["sha256"] = std::string(64, '0');
    save();
    index = Mimir::DatasetIndex::load(root);
    assert(Mimir::DatasetIndex::readSplit(*index, "train", 4096) == one + two);
    fails([&] { Mimir::DatasetIndex::readSplit(*index, "test", 4096); });
    document["profiles"]["discussion"] = profile;
    save();
    put("data/a.txt", std::string(one.size(), 'x'));
    index = Mimir::DatasetIndex::load(root);
    fails([&] { Mimir::DatasetIndex::readSplit(*index, "train", 4096); });
    items = loadDataset(root.string());
    assert(!items[0].loadText());
    assert(items[0].annotation_error.find("SHA-256") != std::string::npos);
    put("data/a.txt", one + "changed");
    fails([&] { Mimir::DatasetIndex::load(root); });
    put("data/a.txt", one);

    CausalLMModel model;
    CausalLMModel::Config cfg;
    cfg.vocab_size = 512;
    cfg.seq_len = 8;
    cfg.d_model = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.mlp_hidden = 16;
    cfg.latent_dim = 4;
    model.buildFromConfig(cfg);
    model.modelConfig["validate_holdout"] = false;
    model.prepareTrainingCorpus(one + two, 512, 8, "", 1337, false);
    const auto training_tokens = model.modelConfig.at("training_tokens");
    const auto vocabulary = model.getTokenizer().getVocabSize();
    model.setExternalValidationCorpus(val, true, 8);
    assert(model.modelConfig.at("training_samples") == 2);
    assert(model.modelConfig.at("training_tokens") == training_tokens);
    assert(model.getTokenizer().getVocabSize() == vocabulary);
    assert(model.modelConfig.at("validation_samples") == 1);
    assert(model.modelConfig.at("validation_source") == "dataset_index");
    CausalLMModel plain;
    plain.buildFromConfig(cfg);
    plain.modelConfig["corpus_format"] = "plain_utf8";
    plain.prepareTrainingCorpus(one + two, 512, 8, "", 1337, false);
    assert(plain.modelConfig.at("dataset_samples") == 1);
    const std::string pixels =
        std::string("P6\n2 1\n255\n") +
        std::string{char(255), char(0), char(0), char(0), char(255), char(0)};
    const std::string mask = std::string("P5\n2 1\n255\n") + std::string{char(0), char(255)};
    const std::string annotation =
        json{{"image", "image.ppm"}, {"captions", {{"primary", "caption"}}}}.dump();
    put("image.ppm", pixels);
    put("mask.pgm", mask);
    put("image.json", annotation);
    auto image_entry = entry("image.ppm", pixels);
    image_entry["annotation"] = entry("image.json", annotation);
    image_entry["annotation"]["format"] = "mimir_annotation";
    image_entry["mask"] = entry("mask.pgm", mask);
    document["default_profile"] = "annotations";
    document["profiles"]["annotations"] = {{"format", "annotated_images_v1"},
                                           {"splits",
                                            {{"train", json::array({image_entry})},
                                             {"validation", json::array()},
                                             {"test", json::array()}}}};
    save();
    auto images = loadDataset(root.string(), 2, 1, 2);
    assert(images.size() == 1 && !images[0].text && !images[0].img_loaded);
    assert(images[0].image_file == (root / "image.ppm").string());
    assert(images[0].annotation_file == (root / "image.json").string());
    assert(images[0].loadText() && *images[0].text == "caption");
    assert(images[0].annotation && images[0].annotation->at("image") == "image.ppm");
    assert(images[0].loadImageRGB(2, 1) && images[0].img.size() == 6 && images[0].img[0] == 255);
    assert(images[0].loadMask(2, 1) && images[0].mask.size() == 2 && images[0].mask[1] == 255);
    fails([&] { plain.prepareIndexedTrainingCorpus(root.string(), "", 512, 8, "", 1337); });
    index = Mimir::DatasetIndex::load(root);
    fails([&] { Mimir::DatasetIndex::readSplit(*index, "train", 4096); });
    images[0].unload();
    put("image.json", std::string(annotation.size(), 'x'));
    assert(!images[0].loadText() &&
           images[0].annotation_error.find("SHA-256") != std::string::npos);
    put("image.json", annotation);
    put("image.ppm", std::string(pixels.size(), 'x'));
    assert(!images[0].loadImageRGB(2, 1));
    put("image.ppm", pixels);
    const std::string legacy = json{{"normalized", true}, {"boxes", json::array()}}.dump();
    put("image.json", legacy);
    image_entry["annotation"] = entry("image.json", legacy);
    image_entry["annotation"]["format"] = "composer_detection";
    document["profiles"]["annotations"]["splits"]["train"] = json::array({image_entry});
    save();
    auto legacy_images = loadDataset(root.string(), 2, 1, 2);
    assert(legacy_images.size() == 1 && legacy_images[0].annotation_file.empty());
    assert(legacy_images[0].loadText() && *legacy_images[0].text == legacy);
    document["profiles"]["annotations"]["splits"]["train"] = json::array();
    save();
    assert(loadDataset(root.string()).empty());
    std::cout
        << "DATASET_INDEX_OK lazy routing image annotation mask integrity composer format empty datasets split isolation external validation plain mode\n";
}
