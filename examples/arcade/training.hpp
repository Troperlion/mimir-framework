#pragma once
#include "agent.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

namespace arcade {
struct Transition {
    std::vector<float> observation, next;
    int action = 1;
    float reward = 0;
    bool terminal = false;
};
inline void to_json(json &j, const Transition &t) {
    j = json::array({t.observation, t.action, t.reward, t.next, t.terminal});
}
inline void from_json(const json &j, Transition &t) {
    t.observation = j.at(0).get<std::vector<float>>();
    t.action = j.at(1);
    t.reward = j.at(2);
    t.next = j.at(3).get<std::vector<float>>();
    t.terminal = j.at(4);
    require(t.observation.size() == observationSize && t.next.size() == observationSize &&
                t.action >= 0 && t.action < actionCount && std::isfinite(t.reward),
            "Transition incompatible");
    for (float f : t.observation)
        require(std::isfinite(f), "Observation non finie");
    for (float f : t.next)
        require(std::isfinite(f), "Observation suivante non finie");
}

struct Trainer {
    static constexpr size_t capacity = 40000, batch = 64, targetPeriod = 500;
    Agent online, target;
    Environment env;
    std::mt19937 rng;
    std::vector<Transition> replay;
    size_t step = 0, updates = 0, cursor = 0, episodes = 0;
    unsigned seed;
    double bestValidation = -1e30;
    float lastLoss = 0;
    explicit Trainer(unsigned trainingSeed, Game selected = Game::Catch)
        : online(trainingSeed, selected), target(trainingSeed + 1, selected), rng(trainingSeed),
          seed(trainingSeed) {
        target.copyFrom(online);
        env.game = selected;
        env.reset(unsigned(rng() % 900000));
        replay.reserve(capacity);
    }
    float epsilon() const { return .08f + .92f * std::max(0.f, 1.f - float(step) / 120000.f); }
    void learn() {
        std::vector<const Transition *> samples;
        std::vector<float> inputs, next;
        for (size_t i = 0; i < batch; ++i) {
            const auto &t = replay[rng() % replay.size()];
            samples.push_back(&t);
            inputs.insert(inputs.end(), t.observation.begin(), t.observation.end());
            next.insert(next.end(), t.next.begin(), t.next.end());
        }
        const auto nextOnline = online.forward(next), nextTarget = target.forward(next);
        online.model->zeroGradients();
        const auto predictions = online.forward(inputs, true);
        std::vector<float> gradient(predictions.size(), 0.f);
        lastLoss = 0;
        for (size_t i = 0; i < batch; ++i) {
            const auto &t = *samples[i];
            const auto first = nextOnline.begin() + i * actionCount;
            const int greedy = int(std::max_element(first, first + actionCount) - first);
            const float expected =
                t.reward + (t.terminal ? 0.f : .97f * nextTarget[i * actionCount + greedy]);
            const size_t selected = i * actionCount + size_t(t.action);
            const float error = predictions[selected] - expected;
            // Huber loss on the chosen action only, averaged over the replay batch.
            gradient[selected] = std::clamp(error, -1.f, 1.f) / batch;
            lastLoss += (std::abs(error) < 1 ? .5f * error * error : std::abs(error) - .5f) / batch;
        }
        require(std::isfinite(lastLoss), "Perte DQN non finie");
        arcadeBackward(*online.model, SharedTask::Action, gradient);
        for (const auto &layer : online.model->getLayers())
            for (float g : layer.grad_weights)
                require(std::isfinite(g), "Gradient DQN non fini");
        arcadeStep(*online.model, online.optimizer, online.game, SharedTask::Action, .0007f);
        if (++updates % targetPeriod == 0)
            target.copyFrom(online);
    }
    void advance() {
        auto observation = env.observe();
        const bool explore = double(rng()) / std::mt19937::max() < epsilon();
        const int action = explore ? int(rng() % actionCount) : online.act(observation);
        const float reward = env.step(action);
        Transition t{std::move(observation), env.observe(), action, reward, env.done};
        if (replay.size() < capacity)
            replay.push_back(std::move(t));
        else
            replay[cursor] = std::move(t);
        cursor = (cursor + 1) % capacity;
        ++step;
        if (replay.size() >= 512 && step % 4 == 0)
            learn();
        if (env.done) {
            ++episodes;
            env.reset(unsigned(rng() % 900000));
        }
    }
    void save(const fs::path &root) {
        std::ostringstream name;
        name << "step_" << std::setw(8) << std::setfill('0') << step;
        const auto checkpoint = root / "resume" / name.str();
        require(!fs::exists(checkpoint / "trainer.json"),
                "Checkpoint deja present : " + checkpoint.string());
        online.save(checkpoint / "online", true);
        target.save(checkpoint / "target");
        std::ostringstream state;
        state << rng;
        writeJson(checkpoint / "trainer.json", {{"contract", contractFor(online.game)},
                                                {"seed", seed},
                                                {"step", step},
                                                {"updates", updates},
                                                {"episodes", episodes},
                                                {"cursor", cursor},
                                                {"rng", state.str()},
                                                {"environment", env.save()},
                                                {"replay", replay},
                                                {"best_validation", bestValidation}});
        // Publish the pointer only after all model, optimizer, replay and RNG files exist.
        writeJson(root / "latest.json",
                  {{"checkpoint", fs::relative(checkpoint, root).string()}, {"step", step}});
    }
    void load(const fs::path &root) {
        const auto checkpoint =
            root / readJson(root / "latest.json").at("checkpoint").get<std::string>();
        const auto j = readJson(checkpoint / "trainer.json");
        require(j.at("contract") == contractFor(online.game) && j.at("seed") == seed,
                "Contrat ou graine de reprise incompatible");
        online.load(checkpoint / "online", true);
        target.load(checkpoint / "target");
        step = j.at("step");
        updates = j.at("updates");
        episodes = j.at("episodes");
        cursor = j.at("cursor");
        replay = j.at("replay").get<std::vector<Transition>>();
        bestValidation = j.at("best_validation");
        require(replay.size() <= capacity && cursor < capacity, "Replay incompatible");
        std::istringstream state(j.at("rng").get<std::string>());
        require(bool(state >> rng), "RNG d'entrainement invalide");
        env.load(j.at("environment"));
    }
};

inline json train(const fs::path &root, size_t totalSteps, unsigned seed, bool resume,
                  Game selectedGame = Game::Catch) {
    require(totalSteps >= 512, "Il faut au moins 512 pas d'entrainement");
    require(resume || !fs::exists(root / "latest.json"),
            "Run existant : utiliser --resume ou un autre --out");
    Trainer trainer(seed, selectedGame);
    if (resume)
        trainer.load(root);
    require(totalSteps > trainer.step, "--steps doit depasser le pas du checkpoint");
    const auto initialFingerprint = trainer.online.fingerprint();
    fs::create_directories(root);
    const bool newMetrics = !fs::exists(root / "training.csv");
    std::ofstream metrics(root / "training.csv", std::ios::app);
    require(bool(metrics), "Journal d'entrainement inaccessible");
    const char *catchKey = selectedGame == Game::Rally ? "return_rate" : "catch_rate";
    const char *damageKey = selectedGame == Game::Rally ? "miss_rate" : "meteor_hit_rate";
    if (newMetrics)
        metrics << "environment_steps,updates,episodes,epsilon,td_huber_loss,validation_score,"
                << catchKey << ',' << damageKey << '\n';
    const auto started = std::chrono::steady_clock::now();
    while (trainer.step < totalSteps) {
        trainer.advance();
        if (trainer.step % 10000 == 0 || trainer.step == totalSteps) {
            const auto validation = evaluate(&trainer.online, 40, 1000000).toJson();
            const double score = validation.at("mean_score");
            if (score > trainer.bestValidation) {
                trainer.bestValidation = score;
                trainer.online.save(root / "policy");
                writeJson(root / "selection.json", {{"selection_split", "validation"},
                                                    {"seed_base", 1000000},
                                                    {"step", trainer.step},
                                                    {"validation", validation}});
            }
            metrics << trainer.step << ',' << trainer.updates << ',' << trainer.episodes << ','
                    << trainer.epsilon() << ',' << trainer.lastLoss << ',' << score << ','
                    << validation.at(catchKey) << ',' << validation.at(damageKey) << '\n';
            metrics.flush();
            require(bool(metrics), "Ecriture des metriques impossible");
            std::cout << "[DQN] step=" << trainer.step << " updates=" << trainer.updates
                      << " epsilon=" << trainer.epsilon() << " score=" << score << " " << catchKey
                      << "=" << validation.at(catchKey) << " " << damageKey << "="
                      << validation.at(damageKey) << std::endl;
            trainer.save(root);
        }
    }
    require(initialFingerprint != trainer.online.fingerprint(),
            "Aucun changement de poids apres entrainement");
    Agent selected(seed, selectedGame), untrained(seed, selectedGame);
    selected.load(root / "policy");
    const auto frozenFingerprint = selected.fingerprint();
    const auto raw = evaluate(&selected, 200, 2000000).toJson();
    const auto trained = evaluate(&selected, 200, 2000000, true).toJson();
    const auto random = evaluate(nullptr, 200, 2000000, false, selectedGame).toJson();
    const auto before = evaluate(&untrained, 200, 2000000).toJson();
    require(frozenFingerprint == selected.fingerprint(), "L'evaluation a modifie les poids");
    const json report = {
        {"framework", "Mimir native C++17"},
        {"algorithm", "Double DQN / replay / Huber"},
        {"contract", contractFor(selectedGame)},
        {"game", gameTitle(selectedGame)},
        {"observation",
         selectedGame == Game::Catch
             ? "37 visible features: ship, lives, shields, combo, cooldown, progress, 3 drifting objects; no pixels or future spawns"
             : "37 inputs, 13 active: paddle, ball position/velocity, lives, time, returns, relative offsets and visible-physics landing projection; no future serves"},
        {"train_seed", seed},
        {"environment_steps", trainer.step},
        {"optimizer_updates", trainer.updates},
        {"selection", readJson(root / "selection.json")},
        {"test_seed_base", 2000000},
        {"test_episodes", 200},
        {"trained", trained},
        {"raw_dqn", raw},
        {"planning_horizon", 3},
        {"random", random},
        {"untrained", before},
        {"policy_fingerprint", frozenFingerprint},
        {"parameters", trainer.online.model->totalParamCount()},
        {"wall_seconds",
         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};
    writeJson(root / "evaluation.json", report);
    std::cout << "ARCADE_TRAINING_COMPLETE " << report.dump() << std::endl;
    return report;
}
// Offline Catch/Rally updates use the same persistent model as every live game.
inline void trainShared(const fs::path &output, const fs::path &commonRoot, size_t totalSteps,
                        unsigned seed, bool resume, Game game) {
    require(sharedArcade != nullptr && totalSteps >= 512,
            "Entrainement commun : au moins 512 pas requis");
    const auto root = output / "shared-training";
    require(resume || !fs::exists(root / "latest.json"), "Run commun existant : utiliser --resume");
    Trainer trainer(seed, game);
    if (resume)
        trainer.load(root);
    require(totalSteps > trainer.step, "--steps doit depasser le checkpoint commun");
    while (trainer.step < totalSteps) {
        trainer.advance();
        if (trainer.step % 10000 == 0 || trainer.step == totalSteps) {
            trainer.save(root);
            sharedArcade->save(commonRoot);
        }
    }
    std::cout << "ARCADE_TRAINING_COMPLETE "
              << json{{"game", gameTitle(game)},
                      {"environment_steps", trainer.step},
                      {"optimizer_updates", trainer.updates},
                      {"loss", trainer.lastLoss},
                      {"shared_model", sharedArcade->report()}}
                     .dump()
              << std::endl;
}
} // namespace arcade
