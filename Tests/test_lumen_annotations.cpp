#include "DatasetAnnotation.hpp"
#include "training/BBoxSupervision.hpp"
#include "training/LumenAnnotation.hpp"
#include "viz/AnnotationFeatureOverlay.hpp"
#include "test_utils.hpp"
#include <cmath>
#include <iostream>

int main() {
    using nlohmann::json;
    json a = {
        {"image", "scene.png"},
        {"captions",
         {{"primary", ""}, {"alternatives", {"a red bird", "a flying bird", "a red bird", ""}}}},
        {"identity", {{"name", "Asha"}, {"work", "Chapter one"}}},
        {"character",
         {{"species", "bird"}, {"locomotion_category", "biped"}, {"anatomy", "two wings"}}},
        {"lighting", {{"description", "soft"}, {"source", "left"}, {"target", "bird"}}},
        {"composition", {{"description", "centered"}}},
        {"quality", {{"caption_verified", true}, {"relations_verified", false}}}};
    TASSERT_TRUE(datasetAnnotationCaption(a, "scene.png").empty());
    auto work_only = a;
    work_only["identity"]["name"] = "";
    TASSERT_TRUE(datasetAnnotationCaption(work_only, "scene.png").empty());
    TASSERT_TRUE(
        BBoxSupervision::groundedPrompt("", &work_only).find("identity work Chapter one") !=
        std::string::npos);
    const auto context = BBoxSupervision::groundedPrompt("", &a);
    for (const auto *text :
         {"identity name Asha", "identity work Chapter one", "character species bird",
          "character locomotion_category biped", "character anatomy two wings",
          "lighting source left", "composition description centered"})
        TASSERT_TRUE(context.find(text) != std::string::npos);
    TASSERT_TRUE(context.find("verified") == std::string::npos);
    TASSERT_TRUE(LumenAnnotation::trainingCaption("", &a, 0) == "a red bird");
    TASSERT_TRUE(LumenAnnotation::trainingCaption("", &a, 1) == "a flying bird");
    TASSERT_TRUE(LumenAnnotation::trainingCaption("primary", &a, 0) == "primary");
    TASSERT_TRUE(LumenAnnotation::trainingCaption("primary", &a, 1) == "a red bird");
    TASSERT_TRUE(LumenAnnotation::trainingCaption("primary", nullptr, 0) == "primary");
    // Deliberately sparse metadata must survive loading and conditioning.
    for (const json &sparse : std::vector<json>{
             json::object(),
             {{"captions", json::object()}},
             {{"captions", {{"alternatives", {"bird"}}}}},
             {{"identity", {{"work", "Chapter one"}}}, {"quality", {{"caption_verified", true}}}},
             {{"lighting", {{"source", "left"}}}, {"composition", json::object()}},
             {{"entities",
               json::array({{{"bbox", {0., 0., 1., 1.}}},
                            {{"id", "bird"}, {"ocr", {{"text", "hello"}}}},
                            {{"track", {{"name", "Asha"}}}},
                            {{"mask", {{"type", "polygon"}}}},
                            {{"skeleton", json::object()}},
                            {{"skeleton",
                              {{"points", json::array({{{"name", "head"},
                                                        {"parent", "omitted"},
                                                        {"entities", {"omitted"}},
                                                        {"direction", {{"from", {.2, .3}}}}},
                                                       {{"position", {.2, .3}}}})},
                               {"edges", json::array({{{"from", "head"}}})}}}}})},
              {"attributes", json::array({{{"property", "color"}}})},
              {"relations", json::array({{{"subject", "bird"}}})}}}) {
        TASSERT_TRUE(datasetAnnotationCaption(sparse, "scene.png").empty());
        const auto parsed = parseDatasetAnnotation(sparse, "scene.png");
        TASSERT_TRUE(parsed == sparse); // No invented captions or semantic defaults.
        (void)BBoxSupervision::groundedPrompt("", &parsed);
        (void)BBoxSupervision::makeWeights(&parsed, 4, 4, 1, BBoxSupervision::Layout::CHW);
        std::vector<uint8_t> pixels(4 * 4 * 3);
        AnnotationFeatureOverlay::geometry(pixels, 4, 4, parsed);
        if (parsed.contains("entities"))
            (void)AnnotationFeatureOverlay::legend(parsed);
    }
    auto sparse = a;
    sparse.erase("image");
    sparse["captions"].erase("primary");
    TASSERT_TRUE(datasetAnnotationCaption(sparse, "scene.png").empty());
    TASSERT_TRUE(LumenAnnotation::trainingCaption("", &sparse, 0) == "a red bird");
    auto bad = a;
    bad["character"]["anatomy"] = 42;
    bool rejected = false;
    try {
        datasetAnnotationCaption(bad, "scene.png");
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    TASSERT_TRUE(rejected);
    a["entities"] = json::array(
        {{{"id", "bird"},
          {"phrase", "bird"},
          {"role", "primary_subject"},
          {"mask", {{"type", "polygon"}, {"points", {{0., 0.}, {1., 0.}, {0., 1.}}}}}}});
    const auto first = BBoxSupervision::groundedPrompt("", &a);
    a["entities"][0]["mask"]["points"] = {{0., 0.}, {1., 0.}, {1., 1.}};
    TASSERT_TRUE(first != BBoxSupervision::groundedPrompt(
                              "", &a)); // Same bounds/vertex count, different actual contour.
    std::vector<unsigned char> mask(16, 0);
    mask[0] = 255;
    auto weights = LumenAnnotation::maskWeights(&mask, 4, 4, 2, 2, 3);
    TASSERT_TRUE(weights.size() == 12 && weights[0] > weights[1]);
    double sum = 0;
    for (float v : weights)
        sum += v;
    TASSERT_TRUE(std::abs(sum - 12) < 1e-5);
    TASSERT_TRUE(weights[0] == weights[4] && weights[4] == weights[8]); // CHW.
    mask.assign(16, 255);
    weights = LumenAnnotation::maskWeights(&mask, 4, 4, 2, 2, 1);
    for (float v : weights)
        TASSERT_TRUE(v == 1);
    rejected = false;
    try {
        LumenAnnotation::maskWeights(&mask, 3, 4, 2, 2, 1);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    TASSERT_TRUE(rejected);
    std::cout << "LUMEN_ANNOTATIONS_OK\n";
}
