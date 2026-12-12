#pragma once
#include "articulated.hpp"
namespace arcade {
struct LocomotionPolicy {
    std::shared_ptr<Model> model;
    Optimizer localOptimizer;
    Optimizer &optimizer;
    explicit LocomotionPolicy(unsigned seed)
        : optimizer(sharedArcade ? sharedArcade->optimizer : localOptimizer) {
        if (sharedArcade) {
            model = sharedArcade->model;
            return;
        }
        model = std::make_unique<Model>();
        model->setName("annotor_locomotion_dqn_v3");
        model->modelConfig = {{"type", "articulated_locomotion_dqn"},
                              {"input_dim", LocomotionWorld::inputs},
                              {"output_dim", LocomotionWorld::actions},
                              {"locomotion_contract", "annotor448_actions121_v3"},
                              {"grad_clip_norm", 5.f}};
        int widths[] = {LocomotionWorld::inputs, 64, 32, LocomotionWorld::actions};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            std::string stem = "locomotion/fc" + std::to_string(i);
            model->push(stem, "Linear", widths[i - 1] * widths[i] + widths[i]);
            auto &l = model->getMutableLayers().back();
            l.inputs = {previous};
            l.output = i == 3 ? "x" : stem + "/linear";
            l.in_features = widths[i - 1];
            l.out_features = widths[i];
            l.use_bias = true;
            previous = l.output;
            if (i < 3) {
                model->push(stem + "/relu", "ReLU", 0);
                auto &a = model->getMutableLayers().back();
                a.inputs = {previous};
                a.output = stem + "/hidden";
                previous = a.output;
            }
        }
        model->allocateParams();
        model->initializeWeights("xavier", seed);
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
    }
    std::vector<float> forward(const std::vector<float> &x, bool training = false) {
        require(!x.empty() && x.size() % LocomotionWorld::inputs == 0,
                "Observation Locomotion invalide");
        auto y = arcadeForward(*model, Game::Biped, SharedTask::Action, x, LocomotionWorld::inputs,
                               LocomotionWorld::actions, training);
        require(y.size() == x.size() / LocomotionWorld::inputs * LocomotionWorld::actions,
                "Sortie Locomotion invalide");
        for (float v : y)
            require(std::isfinite(v), "Q Locomotion non fini");
        return y;
    }
    uint64_t fingerprint() const { return boardFingerprint(*model); }
    void copyFrom(const LocomotionPolicy &other) {
        if (isSharedModel(*model))
            return;
        auto &dst = model->getMutableLayers();
        const auto &src = other.model->getLayers();
        for (size_t i = 0; i < dst.size(); ++i)
            if (dst[i].getWeightsSize())
                std::copy_n(src[i].getWeights(), src[i].getWeightsSize(), dst[i].getWeights());
    }
};
struct LocomotionExperience {
    std::vector<float> before, after;
    int action = 0;
    float reward = 0;
    bool done = false;
};
inline void to_json(json &j, const LocomotionExperience &e) {
    j = json::array({e.before, e.after, e.action, e.reward, e.done});
}
inline void from_json(const json &j, LocomotionExperience &e) {
    e.before = j.at(0).get<std::vector<float>>();
    e.after = j.at(1).get<std::vector<float>>();
    e.action = j.at(2);
    e.reward = j.at(3);
    e.done = j.at(4);
    require(e.before.size() == LocomotionWorld::inputs &&
                e.after.size() == LocomotionWorld::inputs && e.action >= 0 &&
                e.action < LocomotionWorld::actions && std::isfinite(e.reward),
            "Replay Locomotion invalide");
    for (const auto *x : {&e.before, &e.after})
        for (float v : *x)
            require(std::isfinite(v), "Replay Locomotion non fini");
}
struct LocomotionSession {
    LocomotionWorld world;
    LocomotionPolicy online, target;
    std::mt19937 rng;
    std::vector<LocomotionExperience> replay;
    size_t cursor = 0, totalSteps = 0, updates = 0, attempts = 0, completed = 0, wins = 0;
    int lastAction = 0, nodes = 0;
    bool paused = true, loaded = false, exploring = false, hasDecision = false;
    float rate = 10, accumulator = 0, retryWait = 0, loss = 0, lastReward = 0, bestDistance = 100;
    std::vector<float> q = std::vector<float>(LocomotionWorld::actions, 0), scores = q;
    std::deque<float> losses;
    uint64_t initialFingerprint = 0;
    explicit LocomotionSession(Morphology kind, unsigned seed, json source = json())
        : world(kind, std::move(source)), online(seed), target(seed + 1), rng(seed) {
        target.copyFrom(online);
        initialFingerprint = online.fingerprint();
        retry();
    }
    float epsilon() const { return .05f + .6f * std::max(0.f, 1 - totalSteps / 25000.f); }
    void preview() {
        q = online.forward(world.observe());
        scores = q;
        nodes = 0;
        for (int a = world.validActions(); a < LocomotionWorld::actions; ++a)
            scores[a] = -1e30f;
    }
    void retry() {
        world.reset(rng());
        ++attempts;
        hasDecision = false;
        exploring = false;
        retryWait = accumulator = 0;
        preview();
    }
    void learn() {
        constexpr size_t batch = 32;
        constexpr int n = LocomotionWorld::actions;
        std::vector<const LocomotionExperience *> samples;
        std::vector<float> x, next;
        for (size_t i = 0; i < batch; ++i) {
            const auto &e = replay[rng() % replay.size()];
            samples.push_back(&e);
            x.insert(x.end(), e.before.begin(), e.before.end());
            next.insert(next.end(), e.after.begin(), e.after.end());
        }
        const auto choose = online.forward(next), expected = target.forward(next);
        online.model->zeroGradients();
        const auto predicted = online.forward(x, true);
        std::vector<float> gradient(predicted.size(), 0);
        loss = 0;
        for (size_t i = 0; i < batch; ++i) {
            auto start = choose.begin() + i * n;
            int a = int(std::max_element(start, start + world.validActions()) - start);
            const auto &e = *samples[i];
            float value = e.reward + (e.done ? 0 : .97f * expected[i * n + a]);
            size_t p = i * n + e.action;
            float d = predicted[p] - value;
            gradient[p] = std::clamp(d, -1.f, 1.f) / batch;
            loss += (std::abs(d) < 1 ? .5f * d * d : std::abs(d) - .5f) / batch;
        }
        require(std::isfinite(loss), "Perte locomotion non finie");
        arcadeBackward(*online.model, SharedTask::Action, gradient);
        arcadeStep(*online.model, online.optimizer, Game::Biped, SharedTask::Action, .0007f);
        if (++updates % 50 == 0)
            target.copyFrom(online);
        losses.push_back(loss);
        if (losses.size() > 100)
            losses.pop_front();
    }
    void step() {
        if (world.done)
            return;
        preview();
        lastAction = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        exploring = false;
        if (double(rng()) / std::mt19937::max() < epsilon()) {
            lastAction = int(rng() % world.validActions());
            exploring = true;
        }
        hasDecision = true;
        auto before = world.observe();
        lastReward = world.step(lastAction);
        bestDistance = std::min(bestDistance, std::abs(world.target - world.x));
        LocomotionExperience e{std::move(before), world.observe(), lastAction, lastReward,
                               world.done};
        if (replay.size() < 8192)
            replay.push_back(std::move(e));
        else
            replay[cursor] = std::move(e);
        cursor = (cursor + 1) % 8192;
        ++totalSteps;
        if (replay.size() >= 32 && totalSteps % 2 == 0)
            learn();
        if (world.done) {
            ++completed;
            wins += world.won;
            retryWait = 0;
        }
    }
    void advance(float dt) {
        if (paused)
            return;
        if (world.done) {
            retryWait += dt;
            if (retryWait > .8f * std::min(1.f, 10.f / rate))
                retry();
            return;
        }
        accumulator += dt;
        int budget = 0;
        while (accumulator >= 1 / rate && !world.done && budget++ < 8) {
            accumulator -= 1 / rate;
            step();
        }
    }
    json report() const {
        return {{"game", "LOCOMOTION"},
                {"morphology", morphSlug(world.kind)},
                {"legs", world.legCount()},
                {"joints", world.joints.size()},
                {"motor_count", world.motorJoints.size()},
                {"physical_nodes", world.position.size()},
                {"source_annotor", world.fromAnnotor()},
                {"skeleton_signature", world.skeletonFingerprint()},
                {"bone_error", world.boneError()},
                {"joint_limit_error", world.limitError()},
                {"steps", totalSteps},
                {"updates", updates},
                {"attempts", attempts},
                {"completed", completed},
                {"wins", wins},
                {"world", world.state()},
                {"paused", paused},
                {"loaded", loaded},
                {"loss", loss},
                {"epsilon", epsilon()},
                {"best_distance", bestDistance},
                {"initial_fingerprint", initialFingerprint},
                {"fingerprint", online.fingerprint()},
                {"agent_only", true},
                {"policy", sharedArcade ? "shared_multigame_joint_torques"
                                        : "native_DoubleDQN_joint_torques"},
                {"reflection_depth", 0},
                {"reflection_nodes", nodes},
                {"last_action", lastAction}};
    }
    void save(const fs::path &root) {
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto path = root / "snapshots" / name;
        savePersonalNetwork(*online.model, online.optimizer, path / "online");
        savePersonalNetwork(*target.model, target.optimizer, path / "target");
        std::ostringstream random;
        random << rng;
        writeJson(path / "locomotion.json", {{"contract", "annotor_locomotion_v3"},
                                             {"morphology", morphSlug(world.kind)},
                                             {"online_fingerprint", online.fingerprint()},
                                             {"target_fingerprint", target.fingerprint()},
                                             {"skeleton", world.skeleton()},
                                             {"world", world.state()},
                                             {"rng", random.str()},
                                             {"replay", replay},
                                             {"cursor", cursor},
                                             {"steps", totalSteps},
                                             {"updates", updates},
                                             {"attempts", attempts},
                                             {"completed", completed},
                                             {"wins", wins},
                                             {"best_distance", bestDistance},
                                             {"loss", loss},
                                             {"initial_fingerprint", initialFingerprint}});
        writeJson(root / "latest.json", {{"snapshot", name}});
        std::vector<fs::path> snapshots;
        for (const auto &e : fs::directory_iterator(root / "snapshots"))
            if (e.is_directory() && e.path().filename().string().rfind("generation_", 0) == 0)
                snapshots.push_back(e.path());
        std::sort(snapshots.begin(), snapshots.end());
        while (snapshots.size() > 2) {
            fs::remove_all(snapshots.front());
            snapshots.erase(snapshots.begin());
        }
    }
    void load(const fs::path &root) {
        const auto name = readJson(root / "latest.json").at("snapshot").get<std::string>();
        require(name.rfind("generation_", 0) == 0 && name.find_first_of("/\\") == std::string::npos,
                "Snapshot locomotion invalide");
        const auto path = root / "snapshots" / name;
        const auto j = readJson(path / "locomotion.json");
        require(j.at("contract") == "annotor_locomotion_v3" &&
                    j.at("morphology") == morphSlug(world.kind) &&
                    j.at("skeleton") == world.skeleton(),
                "Contrat ou morphologie locomotion invalide");
        loadPersonalNetwork(*online.model, online.optimizer, path / "online",
                            j.at("online_fingerprint"), "locomotion_contract",
                            "annotor448_actions121_v3");
        loadPersonalNetwork(*target.model, target.optimizer, path / "target",
                            j.at("target_fingerprint"), "locomotion_contract",
                            "annotor448_actions121_v3");
        world.restore(j.at("world"));
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG locomotion invalide");
        replay = j.at("replay").get<decltype(replay)>();
        cursor = j.at("cursor");
        require(replay.size() <= 8192 && cursor < 8192, "Replay locomotion trop grand");
        for (const auto &e : replay)
            require(e.action < world.validActions(), "Replay : moteur absent du squelette");
        totalSteps = j.at("steps");
        updates = j.at("updates");
        attempts = j.at("attempts");
        completed = j.at("completed");
        wins = j.at("wins");
        bestDistance = j.at("best_distance");
        loss = j.at("loss");
        require(std::isfinite(loss) && std::isfinite(bestDistance), "Session locomotion non finie");
        initialFingerprint = j.at("initial_fingerprint");
        paused = true;
        loaded = true;
        hasDecision = false;
        preview();
    }
};
} // namespace arcade
