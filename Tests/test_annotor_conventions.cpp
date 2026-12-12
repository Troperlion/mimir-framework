#include "test_utils.hpp"
#include "DatasetAnnotation.hpp"
#include "training/BBoxSupervision.hpp"
#include <fstream>
#include <numeric>
#include <limits>

int main(int argc, char **argv) {
    using nlohmann::json;
    using namespace SkeletonAnnotation;
    json hand = {{"name", "main gauche"},
                 {"role", "saisie"},
                 {"marker", "hand"},
                 {"position", {.2, .3}},
                 {"direction", {{"from", {.15, .3}}, {"to", {.85, .3}}, {"custom", "keep"}}}};
    json foot = {{"name", "pied droit"},
                 {"role", "support"},
                 {"marker", "foot"},
                 {"position", {.2, .7}},
                 {"direction", {{"from", {.15, .7}}, {"to", {.85, .7}}}}};
    json face = {{"name", "repère renommé"},
                 {"role", "détail facial"},
                 {"position", {.65, .2}},
                 {"parent", "tête"},
                 {"facial_feature", "eye_left"}};
    json a = {
        {"image", "scene.png"},
        {"captions", {{"primary", ""}}},
        {"entities",
         json::array({{{"id", "person"},
                       {"phrase", "Personnage"},
                       {"role", "primary_subject"},
                       {"skeleton",
                        {{"name", "humain"},
                         {"points",
                          json::array({{{"name", "tête"}, {"role", "tête"}, {"position", {.5, .2}}},
                                       hand,
                                       foot,
                                       face,
                                       {{"name", "coude gauche"}, {"position", nullptr}}})}}}}})}};
    const auto before = a.dump();
    const auto parsed = parseDatasetAnnotation(a, "scene.png");
    TASSERT_TRUE(parsed == a && datasetAnnotationCaption(a, "scene.png").empty());
    TASSERT_TRUE(markerKind(hand) == "hand" && markerKind(foot) == "foot");
    TASSERT_TRUE(role(hand) == "saisie" && role(foot) == "support" &&
                 facialFeature(face) == "eye_left");
    TASSERT_TRUE(role(json{{"name", "TÊTE"}}) == "tête");
    TASSERT_TRUE(role(json{{"name", "Épaule droite"}}) == "articulation majeure");
    TASSERT_TRUE(role(json{{"name", "custom"}, {"role", "point"}}) == "point");
    TASSERT_TRUE(markerKind(json{{"name", "main gauche"}, {"marker", "point"}}) == "point");
    TASSERT_TRUE(markerKind(json{{"name", "hand_left"}}) ==
                 "point"); // same word boundary as Annotor
    TASSERT_TRUE(markerKind(json{{"name", u8"main\u00a0gauche"}}) == "hand");
    TASSERT_TRUE(role(json{{"name", u8"main\u00a0gauche"}}) == "saisie");
    TASSERT_TRUE(markerKind(json{{"name", u8"pied\u202fdroit"}}) == "foot");
    TASSERT_TRUE(role(json{{"name", u8"pied\u202fdroit"}}) == "support");
    TASSERT_TRUE(markerKind(json{{"name", "Appui"}, {"role", "support"}}) == "foot");
    TASSERT_TRUE(facialFeature(json{{"name", "tête · œil gauche"}, {"parent", "tête"}}) ==
                 "eye_left");
    TASSERT_TRUE(facialFeature(json{{"name", "tête · œil gauche"},
                                    {"parent", "tête"},
                                    {"facial_feature", "eye_right"}}) == "eye_right");

    const auto prompt = BBoxSupervision::groundedPrompt("", &a);
    TASSERT_TRUE(
        prompt.find(
            "pose2d normalized_image x_right y_down anatomical_sides character_left_right") !=
        std::string::npos);
    TASSERT_TRUE(
        prompt.find(
            "role saisie marker hand direction2d from [0.15,0.3] to [0.85,0.3] wrist_to_fingers") !=
        std::string::npos);
    TASSERT_TRUE(prompt.find("heel_to_toes") != std::string::npos);
    TASSERT_TRUE(
        prompt.find(
            "repère renommé at 0.650,0.200 connected to tête role détail facial facial_feature eye_left") !=
        std::string::npos);
    TASSERT_TRUE(prompt.find("coude gauche at") == std::string::npos);
    auto reversed = a;
    auto &direction = reversed["entities"][0]["skeleton"]["points"][1]["direction"];
    std::swap(direction["from"], direction["to"]);
    TASSERT_TRUE(BBoxSupervision::groundedPrompt("", &reversed) != prompt);
    auto tiny = a;
    tiny["entities"][0]["skeleton"]["points"][1]["direction"] = {{"from", {.50001, .3}},
                                                                 {"to", {.50002, .3}}};
    const auto tiny_prompt = BBoxSupervision::groundedPrompt("", &tiny);
    TASSERT_TRUE(tiny_prompt.find("from [0.50001,0.3] to [0.50002,0.3]") != std::string::npos);

    const auto weights = BBoxSupervision::makeWeights(&a, 32, 16, 1, BBoxSupervision::Layout::HWC);
    auto without = a;
    for (auto &p : without["entities"][0]["skeleton"]["points"])
        p.erase("direction");
    const auto baseline =
        BBoxSupervision::makeWeights(&without, 32, 16, 1, BBoxSupervision::Layout::HWC);
    TASSERT_TRUE(weights.skeleton_region_count > baseline.skeleton_region_count);
    TASSERT_TRUE(weights.values != baseline.values);
    TASSERT_NEAR(std::accumulate(weights.values.begin(), weights.values.end(), 0.f), 512.f, 1e-3f);
    for (float value : weights.values)
        TASSERT_TRUE(std::isfinite(value));
    TASSERT_TRUE(BBoxSupervision::makeWeights(&a, 32, 16, 1, BBoxSupervision::Layout::HWC, 0)
                     .values.empty());
    auto disabled = a;
    for (auto &p : disabled["entities"][0]["skeleton"]["points"])
        if (p.contains("direction"))
            p["marker"] = "point";
    TASSERT_TRUE(
        BBoxSupervision::makeWeights(&disabled, 32, 16, 1, BBoxSupervision::Layout::HWC).values ==
        baseline.values);
    TASSERT_TRUE(BBoxSupervision::groundedPrompt("", &disabled).find("direction2d") ==
                 std::string::npos);
    auto legacy = without;
    for (auto &p : legacy["entities"][0]["skeleton"]["points"]) {
        p.erase("marker");
        p.erase("role");
        p.erase("facial_feature");
    }
    TASSERT_TRUE(
        BBoxSupervision::makeWeights(&legacy, 32, 16, 1, BBoxSupervision::Layout::HWC).values ==
        baseline.values);
    TASSERT_TRUE(a.dump() == before);

    // Stance is an explicit anatomical annotation, independent of position,
    // marker appearance, direction and all spatial-loss weights.
    TASSERT_TRUE(prompt.find(" stance ") == std::string::npos);
    for (size_t point_index : {size_t(1), size_t(2)})
        for (const char *stance : {"digitigrade", "plantigrade", "unguligrade"}) {
            auto typed = a;
            auto &point = typed["entities"][0]["skeleton"]["points"][point_index];
            point["stance"] = stance;
            const auto source = typed.dump();
            TASSERT_TRUE(parseDatasetAnnotation(typed, "scene.png") == typed);
            const auto context = BBoxSupervision::groundedPrompt("", &typed);
            TASSERT_TRUE(context != prompt &&
                         context.find(std::string(" stance ") + stance) != std::string::npos);
            const auto typed_weights =
                BBoxSupervision::makeWeights(&typed, 32, 16, 1, BBoxSupervision::Layout::HWC);
            TASSERT_TRUE(typed_weights.values == weights.values &&
                         typed_weights.skeleton_region_count == weights.skeleton_region_count);
            TASSERT_TRUE(typed.dump() == source && a.dump() == before);
        }
    auto unplaced_stance = a;
    auto &unplaced_point = unplaced_stance["entities"][0]["skeleton"]["points"][1];
    unplaced_point["stance"] = "digitigrade";
    unplaced_point["position"] = nullptr;
    unplaced_point.erase("direction");
    TASSERT_TRUE(parseDatasetAnnotation(unplaced_stance, "scene.png") == unplaced_stance);
    TASSERT_TRUE(
        BBoxSupervision::groundedPrompt("", &unplaced_stance).find(" stance digitigrade") !=
        std::string::npos);
    TASSERT_TRUE(unplaced_point["position"].is_null());
    auto classic_stance = disabled;
    classic_stance["entities"][0]["skeleton"]["points"][1]["stance"] = "plantigrade";
    TASSERT_TRUE(parseDatasetAnnotation(classic_stance, "scene.png") == classic_stance);
    TASSERT_TRUE(BBoxSupervision::groundedPrompt("", &classic_stance)
                     .find("marker point stance plantigrade") != std::string::npos);
    TASSERT_TRUE(
        BBoxSupervision::makeWeights(&classic_stance, 32, 16, 1, BBoxSupervision::Layout::HWC)
            .values == baseline.values);
    for (const auto &invalid : json::array({nullptr, true, 2, "", "onguligrade", "Digitigrade",
                                            "invalid", json::object(), json::array()})) {
        auto bad = a;
        bad["entities"][0]["skeleton"]["points"][1]["stance"] = invalid;
        bool rejected = false;
        try {
            (void)parseDatasetAnnotation(bad, "scene.png");
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected);
        rejected = false;
        try {
            (void)BBoxSupervision::groundedPrompt("", &bad);
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected);
    }

    // The public Lua conditioning API also accepts in-memory annotations,
    // which have not passed the stricter sidecar loader first.
    for (int kind = 0; kind < 3; ++kind) {
        auto bad = a;
        if (kind == 0)
            bad["entities"][0].erase("id");
        if (kind == 1)
            bad["entities"][0]["id"] = 17;
        if (kind == 2)
            bad["entities"][0]["id"] = "  ";
        bool rejected = false;
        try {
            (void)BBoxSupervision::groundedPrompt("", &bad);
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected);
    }

    for (int kind = 0; kind < 15; ++kind) {
        auto bad = a;
        auto &p = bad["entities"][0]["skeleton"]["points"][1];
        if (kind == 0)
            p["marker"] = "wing";
        if (kind == 1)
            p["marker"] = 2;
        if (kind == 2)
            p["role"] = "invalid";
        if (kind == 3)
            p["role"] = false;
        if (kind == 4)
            p["facial_feature"] = "eyebrow";
        if (kind == 5)
            p["facial_feature"] = nullptr;
        if (kind == 6)
            p["position"] = nullptr;
        if (kind == 7)
            p["direction"] = json::array();
        if (kind == 8)
            p["direction"].erase("from");
        if (kind == 9)
            p["direction"]["to"] = {.4};
        if (kind == 10)
            p["direction"]["to"] = {"bad", .3};
        if (kind == 11)
            p["direction"]["from"] = {-.1, .3};
        if (kind == 12)
            p["direction"]["to"] = {1.01, .3};
        if (kind == 13)
            p["direction"]["to"] = p["direction"]["from"];
        if (kind == 14)
            p["direction"]["from"] = {std::numeric_limits<double>::infinity(), .3};
        bool rejected = false;
        try {
            (void)parseDatasetAnnotation(bad, "scene.png");
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected);
        rejected = false;
        try {
            (void)BBoxSupervision::groundedPrompt("", &bad);
        } catch (const std::exception &) {
            rejected = true;
        }
        TASSERT_TRUE(rejected);
    }
    if (argc > 1) {
        std::ifstream in(argv[1]);
        TASSERT_TRUE(in.good());
        json example;
        in >> example;
        const auto source = example.dump();
        const auto loaded = parseDatasetAnnotation(example, "personnage_exemple.jpg");
        const auto context = BBoxSupervision::groundedPrompt(
            loaded["captions"]["primary"].get<std::string>(), &loaded);
        TASSERT_TRUE(context.find("wrist_to_fingers") != std::string::npos &&
                     context.find("heel_to_toes") != std::string::npos);
        TASSERT_TRUE(context.find("facial_feature nose") != std::string::npos);
        TASSERT_TRUE(example.dump() == source);
    }
    std::cout
        << "ANNOTOR_CONVENTIONS_OK validation roles markers face anatomical coordinates ordered directions stance precision native weights legacy parity source immutability\n";
}
