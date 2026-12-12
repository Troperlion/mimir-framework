#pragma once
#include "training.hpp"
#include "player_style.hpp"
namespace arcade {
struct ArcadeRival {
    Trainer learner;
    PlayerStyle style;
    size_t humanSteps = 0, aiSteps = 0;
    int humanWins = 0, aiWins = 0, draws = 0, humanScore = 0, aiScore = 0, rounds = 0;
    unsigned roundSeed = 0;
    enum Phase { Demo, Human, AI, Result };
    Phase phase = Demo;
    float wait = 0;
    bool loaded = false;
    uint64_t initialFingerprint = 0;
    explicit ArcadeRival(Game game, unsigned seed)
        : learner(seed + 3000, game), style(seed + 4000, game) {
        initialFingerprint = learner.online.fingerprint();
    }
    void record(const Environment &before, int action, float reward, const Environment &after,
                bool fromHuman) {
        if (fromHuman) {
            style.observeChoices({PlayerStyle::packArcade(before), size_t(action)});
            ++humanSteps;
        } else
            ++aiSteps;
        if (!fromHuman && after.done)
            reward += after.score > humanScore ? 2.f : after.score < humanScore ? -2.f : 0.f;
        Transition t{before.observe(), after.observe(), action, reward, after.done};
        constexpr size_t limit = 4096;
        if (learner.replay.size() < limit)
            learner.replay.push_back(std::move(t));
        else
            learner.replay[learner.cursor] = std::move(t);
        learner.cursor = (learner.cursor + 1) % limit;
        ++learner.step;
        if (learner.replay.size() >= 8 && learner.step % 4 == 0) {
            learner.learn();
            if (learner.updates % 25 == 0)
                learner.target.copyFrom(learner.online);
        }
    }
    Reflection reflectPersonal(const Environment &env) {
        auto r = reflect(learner.online, env, 4);
        if (style.observations) {
            const auto p = style.probabilities(PlayerStyle::packArcade(env));
            for (int a = 0; a < 3; ++a) {
                r.candidates[a].personalBias = .2f * style.weight() * style.confidence(p) * p[a];
                r.candidates[a].score += r.candidates[a].personalBias;
            }
        }
        r.chosen = 0;
        for (int a = 1; a < 3; ++a)
            if (r.candidates[a].score > r.candidates[r.chosen].score)
                r.chosen = a;
        float second = -1e30f;
        for (int a = 0; a < 3; ++a)
            if (a != r.chosen)
                second = std::max(second, r.candidates[a].score);
        r.margin = r.candidates[r.chosen].score - second;
        return r;
    }
    void start(unsigned seed) {
        phase = Human;
        roundSeed = seed;
        humanScore = aiScore = 0;
        wait = 0;
    }
    void humanFinished(int score) {
        require(phase == Human, "Ordre du defi invalide");
        humanScore = score;
        wait = 0;
    }
    void aiFinished(int score) {
        require(phase == AI, "Ordre du defi invalide");
        aiScore = score;
        ++rounds;
        if (aiScore > humanScore)
            ++aiWins;
        else if (aiScore < humanScore)
            ++humanWins;
        else
            ++draws;
        phase = Result;
    }
    std::string outcome() const {
        return aiScore > humanScore   ? "L’IA A GAGNÉ"
               : aiScore < humanScore ? "VOUS AVEZ GAGNÉ"
                                      : "ÉGALITÉ";
    }
    json report() const {
        return {{"phase", int(phase)},
                {"human_steps", humanSteps},
                {"ai_steps", aiSteps},
                {"updates", learner.updates},
                {"style_observations", style.observations},
                {"human_score", humanScore},
                {"ai_score", aiScore},
                {"round_seed", roundSeed},
                {"rounds", rounds},
                {"human_wins", humanWins},
                {"ai_wins", aiWins},
                {"draws", draws},
                {"loaded", loaded},
                {"fingerprint", learner.online.fingerprint()},
                {"initial_fingerprint", initialFingerprint}};
    }
    void save(const fs::path &root) {
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto folder = root / "snapshots" / name;
        learner.online.save(folder / "online", true);
        learner.target.save(folder / "target");
        savePersonalNetwork(*style.model, style.optimizer, folder / "style");
        std::ostringstream random;
        random << learner.rng;
        writeJson(folder / "profile.json",
                  {{"contract", std::string(gameSlug(style.game)) + "_personal_rival_v1"},
                   {"style", style.state()},
                   {"style_fingerprint", boardFingerprint(*style.model)},
                   {"initial_fingerprint", initialFingerprint},
                   {"human_steps", humanSteps},
                   {"ai_steps", aiSteps},
                   {"updates", learner.updates},
                   {"step", learner.step},
                   {"cursor", learner.cursor},
                   {"rng", random.str()},
                   {"replay", learner.replay},
                   {"human_wins", humanWins},
                   {"ai_wins", aiWins},
                   {"draws", draws},
                   {"rounds", rounds}});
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
                "Snapshot rival invalide");
        const auto folder = root / "snapshots" / name;
        const auto meta = readJson(folder / "profile.json");
        require(meta.at("contract") == std::string(gameSlug(style.game)) + "_personal_rival_v1",
                "Profil d'un autre jeu");
        learner.online.load(folder / "online", true);
        learner.target.load(folder / "target");
        loadPersonalNetwork(*style.model, style.optimizer, folder / "style",
                            meta.at("style_fingerprint"), "style_contract", style.contractName());
        style.restore(meta.at("style"));
        initialFingerprint = meta.value("initial_fingerprint", learner.online.fingerprint());
        humanSteps = meta.at("human_steps");
        aiSteps = meta.at("ai_steps");
        learner.updates = meta.at("updates");
        learner.step = meta.at("step");
        learner.cursor = meta.at("cursor");
        learner.replay = meta.at("replay").get<std::vector<Transition>>();
        require(learner.replay.size() <= 4096 && learner.cursor < 4096, "Memoire rival invalide");
        std::istringstream random(meta.at("rng").get<std::string>());
        require(bool(random >> learner.rng), "RNG rival invalide");
        humanWins = meta.at("human_wins");
        aiWins = meta.at("ai_wins");
        draws = meta.at("draws");
        rounds = meta.at("rounds");
        loaded = true;
    }
};
} // namespace arcade
