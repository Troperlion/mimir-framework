#pragma once
#include "locomotion.hpp"
namespace arcade {
inline void articulatedWorldChecks(Morphology kind) {
    ArticulatedWorld w(kind);
    w.reset(42);
    auto geometry = w.skeleton();
    require(w.legCount() == morphLegs(kind) &&
                w.joints.size() == size_t(w.apodal() ? 7 : 2 * w.legCount()),
            "Articulations manquantes");
    auto center = [&]() {
        float total = 0, mass = 0;
        for (size_t i = 0; i < w.position.size(); ++i)
            if (w.inverseMass[i] > 0) {
                total += w.position[i].x / w.inverseMass[i];
                mass += 1 / w.inverseMass[i];
            }
        return total / mass;
    };
    for (auto &p : w.position)
        p.y += 3;
    w.sync();
    float before = center();
    w.step(3);
    require(std::abs(center() - before) < .002f && w.motors[0] == 1,
            "Couple articulaire applique une translation externe");
    require(w.skeleton() == geometry && w.boneError() <= w.lengthTolerance &&
                w.attachmentError() <= w.lengthTolerance && w.limitError() <= w.angleTolerance,
            "Le moteur modifie les longueurs ou butees");
    w.step(0);
    for (int m : w.motors)
        require(m == 0, "Relachement des moteurs incorrect");
    std::mt19937 rng(43);
    for (int i = 0; i < 100; ++i) {
        if (w.done)
            w.reset(rng());
        w.step(rng() % w.validActions());
        require(w.boneError() <= w.lengthTolerance && w.attachmentError() <= w.lengthTolerance &&
                    w.limitError() <= w.angleTolerance,
                "Les articulations ne respectent pas le squelette");
    }
    w.reset(42);
    auto state = w.state();
    ArticulatedWorld restored(kind);
    restored.restore(state);
    for (int i = 0; i < 10 && !w.done; ++i) {
        int action = rng() % w.validActions();
        require(w.step(action) == restored.step(action) && w.state() == restored.state(),
                "Physique articulaire non deterministe");
    }
    w.reset(42);
    bool refused = false;
    try {
        w.step(w.validActions());
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused && w.steps == 0, "Moteur hors squelette accepte");
    if (w.apodal()) {
        w.reset(42);
        w.step(0);
        for (auto &p : w.position)
            p.x += w.target;
        w.sync();
        for (int i = 0; i < 8 && !w.done; ++i)
            w.step(0);
        require(w.won, "Case rouge articulaire impossible a valider");
        w.reset(42);
        for (int i = 0; i < 450 && !w.done; ++i)
            w.step(0);
        require(w.done && w.time == 45 && !w.won, "Chronometre autonome incorrect");
    }
}
inline void locomotionTests() {
    const auto root = fs::temp_directory_path() /
                      ("mimir-articulated-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(path, e);
        }
    } cleanup{root};
    for (int m = 0; m < 7; ++m) {
        auto kind = Morphology(m);
        articulatedWorldChecks(kind);
        LocomotionSession trial(kind, 940 + unsigned(m));
        auto initial = trial.online.fingerprint();
        auto state = trial.world.state();
        trial.preview();
        require(trial.world.state() == state && trial.online.fingerprint() == initial,
                "La politique modifie le monde sans decision");
        trial.advance(1);
        require(trial.totalSteps == 0 && trial.world.time == 0, "Apprentissage actif en pause");
        for (int i = 0; i < 40; ++i) {
            if (trial.world.done)
                trial.retry();
            trial.step();
            require(trial.lastAction < trial.world.validActions(),
                    "Politique utilise une articulation absente");
        }
        require(trial.updates > 0 && trial.online.fingerprint() != initial,
                "Pas de vrai gradient articulaire");
        const auto path = root / morphSlug(kind);
        trial.save(path);
        LocomotionSession resumed(kind, 993);
        resumed.load(path);
        require(resumed.world.state() == trial.world.state() &&
                    resumed.online.fingerprint() == trial.online.fingerprint(),
                "Reprise articulaire perdue");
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
                "Reprise Adam/replay/RNG articulaire non exacte");
        auto metadataPath = path / "snapshots" /
                            readJson(path / "latest.json").at("snapshot").get<std::string>() /
                            "locomotion.json";
        auto meta = readJson(metadataPath);
        meta["skeleton"]["simulation"]["joints"][0]["half_range"] = .01;
        writeJson(metadataPath, meta);
        auto untouched = resumed.online.fingerprint();
        bool refused = false;
        try {
            resumed.load(path);
        } catch (const std::exception &) {
            refused = true;
        }
        require(refused && resumed.online.fingerprint() == untouched,
                "Reprise accepte un squelette different");
    }
    std::cout
        << "ARTICULATED_TEST_OK seven_morphologies rigid_bones_joint_limits internal_torques_only autonomous_native_gradients valid_action_masks exact_Adam_replay_RNG_resume skeleton_contract\n";
}
} // namespace arcade
