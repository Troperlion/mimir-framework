#pragma once
#include "locomotion.hpp"
namespace arcade {
inline void annotorSkeletonTests() {
    const auto file = fs::path(MIMIR_ARCADE_DIR) / "assets/biped.json";
    const auto original = readJson(file);
    auto source = readAnnotorSkeleton(file, "personnage_1");
    ArticulatedWorld w(Morphology::Biped, source);
    w.reset(42);
    require(w.fromAnnotor() && w.position.size() == 20 && w.bones.size() == 19 &&
                w.joints.size() == 18 && w.motorJoints.size() == 15,
            "Structure humaine Annotor non respectee");
    require(w.pointNames[w.rootIndex] == "bassin" && w.pointNames[w.trunkIndex] == "torse" &&
                w.pointNames[w.headIndex] == "tête" && w.feet.size() == 2,
            "Roles et references Annotor perdus");
    auto schema = w.skeleton();
    require(schema.at("points") == source.at("skeleton").at("points"),
            "Les points ou positions nulles ont ete reecrits");
    int nulls = 0, directions = 0;
    for (const auto &p : schema.at("points")) {
        nulls += p.at("position").is_null();
        directions += p.contains("direction");
    }
    require(nulls == 2 && directions == 4, "Reperes non places ou directions perdus");
    const auto &points = source.at("skeleton").at("points");
    double scale =
        1.7 /
        ((points[11]["position"][1].get<double>() - points[3]["position"][1].get<double>()) * 1276);
    double expected =
        std::hypot(
            (points[1]["position"][0].get<double>() - points[0]["position"][0].get<double>()) * 736,
            (points[1]["position"][1].get<double>() - points[0]["position"][1].get<double>()) *
                1276) *
        scale;
    require(std::abs(w.bones.front().length - expected) < 1e-5,
            "Conversion des coordonnees ignore le ratio largeur/hauteur");
    std::mt19937 rng(44);
    for (int i = 0; i < 80; ++i) {
        if (w.done)
            w.reset(rng());
        w.step(rng() % w.validActions());
        require(w.boneError() <= w.lengthTolerance && w.limitError() <= w.angleTolerance,
                "Contraintes du squelette Annotor violees");
    }
    auto legacy = source;
    for (auto &p : legacy["skeleton"]["points"])
        p.erase("role");
    ArticulatedWorld legacyWorld(Morphology::Biped, legacy);
    require(legacyWorld.motorJoints.size() == 15 && legacyWorld.feet.size() == 2,
            "Roles implicites Annotor non reconnus");
    auto overrideRole = source;
    overrideRole["skeleton"]["points"][9]["role"] = "point";
    ArticulatedWorld passiveKnee(Morphology::Biped, overrideRole);
    require(passiveKnee.motorJoints.size() == 14, "Le role explicite Annotor est ignore");
    auto reversed = source;
    std::reverse(reversed["skeleton"]["points"].begin(), reversed["skeleton"]["points"].end());
    ArticulatedWorld reordered(Morphology::Biped, reversed);
    reordered.reset(42);
    require(reordered.rootIndex != 0 && reordered.pointNames[reordered.rootIndex] == "bassin",
            "Import dependant de l'ordre des points");
    auto rejected = [&](json bad) {
        bool refused = false;
        try {
            ArticulatedWorld invalid(Morphology::Biped, bad);
        } catch (const std::exception &) {
            refused = true;
        }
        require(refused, "Structure Annotor invalide acceptee");
    };
    auto bad = source;
    bad["skeleton"]["points"][0]["parent"] = "genou gauche";
    rejected(bad);
    bad = source;
    bad["skeleton"]["points"][1]["position"] = nullptr;
    rejected(bad);
    bad = source;
    bad["skeleton"]["points"][1]["name"] = "bassin";
    rejected(bad);
    bad = source;
    bad["skeleton"]["points"][1]["position"][0] = 2;
    rejected(bad);
    auto multi = original;
    multi["entities"].push_back(original["entities"][0]);
    multi["entities"][1]["id"] = "autre";
    bool ambiguous = false;
    try {
        selectAnnotorSkeleton(multi);
    } catch (const std::exception &) {
        ambiguous = true;
    }
    require(ambiguous && selectAnnotorSkeleton(multi, "personnage_1") == source,
            "Selection d'entite ambigue silencieuse");
    const auto root = fs::temp_directory_path() /
                      ("mimir-annotor-skeleton-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    LocomotionSession trial(Morphology::Biped, 1201, source);
    for (int i = 0; i < 40; ++i) {
        if (trial.world.done)
            trial.retry();
        trial.step();
    }
    require(trial.updates > 0 && trial.online.fingerprint() != trial.initialFingerprint,
            "Pas de gradients sur le personnage Annotor");
    trial.save(root);
    LocomotionSession resumed(Morphology::Biped, 1202, source);
    resumed.load(root);
    require(resumed.world.state() == trial.world.state(), "Reprise du squelette Annotor perdue");
    for (int i = 0; i < 8; ++i) {
        if (trial.world.done) {
            trial.retry();
            resumed.retry();
        }
        trial.step();
        resumed.step();
    }
    require(trial.world.state() == resumed.world.state() &&
                trial.online.fingerprint() == resumed.online.fingerprint() &&
                trial.rng == resumed.rng,
            "Reprise Annotor Adam/replay/RNG non exacte");
    require(readJson(file) == original, "Le fichier Annotor utilisateur a ete modifie");
    std::cout
        << "ANNOTOR_SKELETON_OK named_parent_tree_roles_full_arms_hands_feet nulls_and_directions_preserved aspect_ratio entity_selection native_gradients exact_resume source_unchanged\n";
}
} // namespace arcade
