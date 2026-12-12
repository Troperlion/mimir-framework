#include "test_utils.hpp"
#include "viz/AnnotationFeatureOverlay.hpp"
#include <algorithm>

using json = nlohmann::json;
using Pixels = std::vector<uint8_t>;

static Pixels render(const json &document, int w = 101, int h = 101) {
    SkeletonAnnotation::validate(document);
    Pixels pixels(size_t(w) * h * 3, 0);
    AnnotationFeatureOverlay::geometry(pixels, w, h, document);
    return pixels;
}
static bool painted(const Pixels &pixels, int w, int x, int y) {
    const size_t offset = (size_t(y) * w + x) * 3;
    return pixels[offset] || pixels[offset + 1] || pixels[offset + 2];
}
static json document(json points) {
    return {
        {"entities",
         json::array({{{"id", "person"},
                       {"phrase", "personnage"},
                       {"role", "primary_subject"},
                       {"skeleton", {{"name", "personnalisé"}, {"points", std::move(points)}}}}})}};
}

struct Frame {
    int w = 101, h = 51, channels = 3, tensor_sample_channels = 0;
    std::string label = "[ST] recon", tensor_info;
    std::vector<uint8_t> pixels, pixels_real;
    std::vector<float> tensor_values;
};

int main() {
    const json hand = {{"name", "repère renommé"},
                       {"role", "saisie"},
                       {"marker", "hand"},
                       {"position", {.5, .75}},
                       {"direction", {{"from", {.2, .2}}, {"to", {.8, .2}}, {"custom", true}}}};
    auto oriented = document(json::array({hand}));
    const auto original = oriented.dump();
    const auto arrow = render(oriented, 101, 51);
    TASSERT_TRUE(painted(arrow, 101, 20, 8)); // Square above the independent origin.
    TASSERT_TRUE(painted(arrow, 101, 80, 10));
    TASSERT_TRUE(painted(arrow, 101, 74, 7)); // Arrival arrowhead, not a symmetric line.
    auto unconfigured = oriented;
    unconfigured["entities"][0]["skeleton"]["points"][0].erase("direction");
    const auto marker = render(unconfigured, 101, 51);
    TASSERT_TRUE(!painted(marker, 101, 20, 8) && !painted(marker, 101, 80, 10));
    TASSERT_TRUE(arrow != marker);
    const auto info = AnnotationFeatureOverlay::legend(oriented);
    TASSERT_TRUE(info.find("role=saisie marker=hand") != std::string::npos);
    TASSERT_TRUE(info.find("direction2d from(0.200,0.200) to(0.800,0.200) wrist->fingers") !=
                 std::string::npos);
    TASSERT_TRUE(info.find("coordinates=normalized_full_image_2d") != std::string::npos);
    TASSERT_TRUE(info.find("left/right=character_anatomical") != std::string::npos);
    TASSERT_TRUE(info.find(" stance=") == std::string::npos);
    for (const char *stance : {"digitigrade", "plantigrade", "unguligrade"}) {
        auto typed = oriented;
        typed["entities"][0]["skeleton"]["points"][0]["stance"] = stance;
        const auto source = typed.dump();
        TASSERT_TRUE(AnnotationFeatureOverlay::legend(typed).find(std::string(" stance=") +
                                                                  stance) != std::string::npos);
        TASSERT_TRUE(render(typed, 101, 51) == arrow);
        TASSERT_TRUE(typed.dump() == source);
    }
    auto foot = oriented;
    auto &foot_point = foot["entities"][0]["skeleton"]["points"][0];
    foot_point.erase("marker");
    foot_point["role"] = "support";
    TASSERT_TRUE(render(foot, 101, 51) != arrow);
    TASSERT_TRUE(AnnotationFeatureOverlay::legend(foot).find("marker=foot") != std::string::npos);
    TASSERT_TRUE(AnnotationFeatureOverlay::legend(foot).find("heel->toes") != std::string::npos);
    auto classic = oriented;
    classic["entities"][0]["skeleton"]["points"][0]["marker"] = "point";
    const auto overridden = render(classic, 101, 51);
    TASSERT_TRUE(AnnotationFeatureOverlay::legend(classic).find("direction2d") ==
                 std::string::npos);
    classic["entities"][0]["skeleton"]["points"][0].erase("direction");
    TASSERT_TRUE(overridden ==
                 render(classic, 101, 51)); // Explicit point never invents a hand arrow.
    TASSERT_TRUE(!painted(overridden, 101, 80, 10));
    auto edge = oriented;
    edge["entities"][0]["skeleton"]["points"][0]["direction"] = {{"from", {0., 0.}},
                                                                 {"to", {1., 1.}}};
    for (const auto &size : std::vector<std::array<int, 2>>{{1, 1}, {1, 5}, {5, 1}, {17, 31}})
        TASSERT_TRUE(render(edge, size[0], size[1]).size() == size_t(size[0]) * size[1] * 3);
    Pixels invalid(3, 1);
    AnnotationFeatureOverlay::geometry(invalid, -1, -1, oriented);
    TASSERT_TRUE(invalid == Pixels(3, 1));

    json face = document(json::array(
        {{{"name", "tête"}, {"position", nullptr}},
         {{"name", "œil gauche"},
          {"parent", "tête"},
          {"facial_feature", "eye_left"},
          {"position", {.7, .3}}},
         {{"name", "œil droit"},
          {"parent", "tête"},
          {"facial_feature", "eye_right"},
          {"position", {.3, .3}}},
         {{"name", "oreille gauche"},
          {"parent", "tête"},
          {"facial_feature", "ear_left"},
          {"position", {.9, .35}}},
         {{"name", "oreille droite"},
          {"parent", "tête"},
          {"facial_feature", "ear_right"},
          {"position", {.1, .35}}},
         {{"name", "nez"}, {"parent", "tête"}, {"facial_feature", "nose"}, {"position", {.5, .5}}},
         {{"name", "bouche"},
          {"parent", "tête"},
          {"facial_feature", "mouth"},
          {"position", {.5, .75}}}}));
    const auto face_before = face.dump();
    const auto mesh = render(face);
    TASSERT_TRUE(painted(mesh, 101, 50, 30)); // The eye-eye edge exists with an unplaced head.
    TASSERT_TRUE(painted(mesh, 101, 70, 55)); // Ear-mouth edge of Annotor's lower triangle.
    TASSERT_TRUE(AnnotationFeatureOverlay::legend(face).find("facial_feature=eye_left") !=
                 std::string::npos);
    auto legacy = face;
    for (auto &p : legacy["entities"][0]["skeleton"]["points"])
        if (p.contains("facial_feature")) {
            p["name"] = "tête · " + p["name"].get<std::string>();
            p.erase("facial_feature");
        }
    TASSERT_TRUE(render(legacy) == mesh); // Existing named face layers remain usable.
    auto missing = face;
    missing["entities"][0]["skeleton"]["points"][3]["position"] = nullptr;
    const auto partial = render(missing);
    TASSERT_TRUE(painted(partial, 101, 50, 30) && !painted(partial, 101, 70, 55));
    auto duplicate = face;
    duplicate["entities"][0]["skeleton"]["points"].push_back({{"name", "second eye"},
                                                              {"parent", "tête"},
                                                              {"facial_feature", "eye_left"},
                                                              {"position", {.75, .2}}});
    TASSERT_TRUE(!painted(render(duplicate), 101, 50, 30));
    auto degenerate = face;
    auto &degenerate_points = degenerate["entities"][0]["skeleton"]["points"];
    degenerate_points[3]["position"] = nullptr;
    degenerate_points[4]["position"] = nullptr;
    degenerate_points[5]["position"] = {.5, .3};
    TASSERT_TRUE(!painted(render(degenerate), 101, 40, 30));

    Frame frame;
    frame.pixels.assign(101 * 51 * 3, 0);
    frame.pixels_real = frame.pixels;
    frame.tensor_values = {.25f, -.5f};
    std::vector<Frame> frames{frame};
    AnnotationFeatureOverlay::decorate(frames, oriented, json::object(), 736, 1276);
    TASSERT_TRUE(frames.size() == 1 && frames[0].tensor_values == frame.tensor_values);
    TASSERT_TRUE(painted(frames[0].pixels, 101, 80, 10));
    TASSERT_TRUE(painted(frames[0].pixels_real, 101, 80, 10));
    TASSERT_TRUE(frames[0].tensor_info.find("wrist->fingers") != std::string::npos);
    TASSERT_TRUE(oriented.dump() == original && face.dump() == face_before);
    std::cout << "ANNOTATION_CONVENTIONS_OVERLAY_OK\n";
}
