#pragma once
#include "environment.hpp"
#include "shared_model.hpp"
#include "Model.hpp"
#include "Serialization/Serialization.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>

namespace arcade {
namespace fs = std::filesystem;
inline json readJson(const fs::path &p) {
    std::ifstream f(p);
    if (!f)
        throw std::runtime_error("Fichier manquant : " + p.string());
    json j;
    f >> j;
    return j;
}
inline void writeJson(const fs::path &p, const json &j) {
    fs::create_directories(p.parent_path());
    const auto temporary = fs::path(p.string() + ".writing");
    {
        std::ofstream f(temporary);
        f << j.dump(2) << '\n';
        if (!f)
            throw std::runtime_error("Ecriture impossible : " + p.string());
    }
    fs::rename(temporary, p);
}
inline void require(bool condition, const std::string &reason) {
    if (!condition)
        throw std::runtime_error(reason);
}

struct Agent {
    Game game;
    std::shared_ptr<Model> model;
    Optimizer localOptimizer;
    Optimizer &optimizer;
    explicit Agent(unsigned seed = 42, Game selected = Game::Catch)
        : game(selected), optimizer(sharedArcade ? sharedArcade->optimizer : localOptimizer) {
        if (sharedArcade) {
            model = sharedArcade->model;
            return;
        }
        model = std::make_unique<Model>();
        model->setName(game == Game::Catch   ? "neon_catch_dqn_v2"
                       : game == Game::Rally ? "neon_rally_dqn_v1"
                                             : "snake_trials_dqn_v1");
        model->modelConfig = {{"type", "arcade_dqn"},
                              {"arcade_contract", contractFor(game)},
                              {"input_dim", observationSize},
                              {"output_dim", actionCount},
                              {"grad_clip_norm", 5.f}};
        const int widths[] = {observationSize, 96, 64, actionCount};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            const std::string stem = "arcade/fc" + std::to_string(i);
            model->push(stem, "Linear", widths[i - 1] * widths[i] + widths[i]);
            auto &layer = model->getMutableLayers().back();
            layer.inputs = {previous};
            layer.output = i == 3 ? "x" : stem + "_linear";
            layer.in_features = widths[i - 1];
            layer.out_features = widths[i];
            layer.use_bias = true;
            previous = layer.output;
            if (i < 3) {
                model->push(stem + "/relu", "ReLU", 0);
                auto &activation = model->getMutableLayers().back();
                activation.inputs = {previous};
                activation.output = stem + "_hidden";
                previous = activation.output;
            }
        }
        model->allocateParams();
        model->initializeWeights("xavier", seed);
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
    }
    std::vector<float> forward(const std::vector<float> &x, bool training = false) {
        require(!x.empty() && x.size() % observationSize == 0, "Observation arcade invalide");
        auto out = arcadeForward(*model, game, SharedTask::Action, x, observationSize, actionCount,
                                 training);
        require(out.size() == x.size() / observationSize * actionCount, "Sortie DQN invalide");
        for (float v : out)
            require(std::isfinite(v), "Q non fini");
        return out;
    }
    int act(const std::vector<float> &x) {
        const auto q = forward(x);
        return int(std::max_element(q.begin(), q.end()) - q.begin());
    }
    void copyFrom(const Agent &other) {
        if (isSharedModel(*model))
            return;
        require(game == other.game, "Reseaux de jeux differents");
        auto &dst = model->getMutableLayers();
        const auto &src = other.model->getLayers();
        require(dst.size() == src.size(), "Topologie cible invalide");
        for (size_t i = 0; i < dst.size(); ++i) {
            require(dst[i].getWeightsSize() == src[i].getWeightsSize(),
                    "Poids cible incompatibles");
            if (dst[i].getWeightsSize())
                std::copy_n(src[i].getWeights(), src[i].getWeightsSize(), dst[i].getWeights());
        }
    }
    uint64_t fingerprint() const {
        uint64_t h = 1469598103934665603ULL;
        for (const auto &layer : model->getLayers())
            for (size_t i = 0; i < layer.getWeightsSize(); ++i) {
                uint32_t bits;
                std::memcpy(&bits, layer.getWeights() + i, sizeof(bits));
                h ^= bits;
                h *= 1099511628211ULL;
            }
        return h;
    }
    void save(const fs::path &p, bool optimizerState = false) {
        if (isSharedModel(*model)) {
            writeJson(p / "shared_ref.json", {{"contract", "arcade_shared_v1"}});
            return;
        }
        Mimir::Serialization::SaveOptions o;
        o.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        o.save_tokenizer = o.save_encoder = false;
        o.save_optimizer = optimizerState;
        o.include_git_info = false;
        if (optimizerState)
            model->setSerializedOptimizer(optimizer);
        std::string error;
        require(Mimir::Serialization::save_checkpoint(*model, p.string(), o, &error),
                "Checkpoint : " + error);
        writeJson(p / "arcade.json",
                  {{"contract", contractFor(game)}, {"fingerprint", fingerprint()}});
    }
    void load(const fs::path &p, bool optimizerState = false) {
        if (isSharedModel(*model)) {
            require(readJson(p / "shared_ref.json").at("contract") == "arcade_shared_v1",
                    "Ancien modele individuel incompatible avec le modele commun");
            return;
        }
        const auto meta = readJson(p / "arcade.json");
        require(meta.at("contract") == contractFor(game), "Checkpoint d'un autre jeu ou format");
        Mimir::Serialization::LoadOptions o;
        o.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        o.load_tokenizer = o.load_encoder = false;
        o.load_optimizer = optimizerState;
        std::string error;
        require(Mimir::Serialization::load_checkpoint(*model, p.string(), o, &error),
                "Chargement : " + error);
        require(model->modelConfig.value("arcade_contract", std::string{}) == contractFor(game),
                "Architecture arcade incompatible");
        require(fingerprint() == meta.at("fingerprint").get<uint64_t>(), "Poids arcade alteres");
        if (optimizerState) {
            require(model->getSerializedOptimizer() != nullptr, "Optimiseur absent");
            optimizer = *model->getSerializedOptimizer();
        }
        for (const auto &layer : model->getLayers())
            for (size_t i = 0; i < layer.getWeightsSize(); ++i)
                require(std::isfinite(layer.getWeights()[i]), "Poids non fini");
    }
};

struct Candidate {
    float score = -1e30f, visibleReturn = 0, neuralTail = 0;
    int finalLane = 0, stars = 0, impacts = 0, blocks = 0;
    std::vector<int> path;
    float personalBias = 0;
    json toJson() const {
        return {{"score", score},
                {"personal_bias", personalBias},
                {"visible_return", visibleReturn},
                {"neural_tail", neuralTail},
                {"final_lane", finalLane},
                {"stars", stars},
                {"impacts", impacts},
                {"shield_blocks", blocks},
                {"path", path}};
    }
};
struct Reflection {
    std::array<Candidate, actionCount> candidates;
    std::vector<float> rawQ;
    int chosen = 1, nodes = 0, depth = 3, startLane = 2;
    float margin = 0;
    json toJson() const {
        json rows = json::array();
        for (const auto &c : candidates)
            rows.push_back(c.toJson());
        return {{"method", "visible_physics_tree_plus_native_learned_Q_tail"},
                {"depth", depth},
                {"nodes", nodes},
                {"start_lane", startLane},
                {"chosen", chosen},
                {"margin", margin},
                {"raw_q", rawQ},
                {"candidates", rows},
                {"future_spawns_visible", false}};
    }
};
// Actual receding-horizon planning, not a generated verbal explanation. All
// three first actions compete; the native network evaluates every leaf in one
// batch. Counterfactual physics never samples a future spawn or advances the
// real game. Scores are returns, never probabilities or calibrated confidence.
inline Reflection reflect(Agent &agent, const Environment &env, int depth = 3) {
    require(!env.done, "Reflexion demandee apres la fin du jeu");
    require(depth >= 1 && depth <= 4, "Horizon arcade invalide");
    Reflection result;
    result.depth = depth;
    result.startLane = env.player;
    result.rawQ = agent.forward(env.observe());
    struct Leaf {
        Environment state;
        std::vector<int> path;
        float reward, discount;
    };
    std::vector<Leaf> leaves;
    auto search = [&](auto &&self, const Environment &state, std::vector<int> path, float reward,
                      float discount) -> void {
        if (int(path.size()) == result.depth || state.done) {
            leaves.push_back({state, std::move(path), reward, discount});
            return;
        }
        for (int action = 0; action < actionCount; ++action) {
            auto next = state;
            const float r = next.step(action, false);
            auto moves = path;
            moves.push_back(action);
            ++result.nodes;
            self(self, next, std::move(moves), reward + discount * r, discount * .97f);
        }
    };
    search(search, env, {}, 0, 1);
    std::vector<float> inputs;
    for (const auto &leaf : leaves) {
        auto x = leaf.state.observe();
        inputs.insert(inputs.end(), x.begin(), x.end());
    }
    const auto predictions = agent.forward(inputs);
    for (size_t i = 0; i < leaves.size(); ++i) {
        const auto &leaf = leaves[i];
        const float tail = leaf.state.done
                               ? 0.f
                               : *std::max_element(predictions.begin() + i * actionCount,
                                                   predictions.begin() + (i + 1) * actionCount);
        const float score = leaf.reward + leaf.discount * tail;
        auto &candidate = result.candidates[size_t(leaf.path.front())];
        if (score > candidate.score)
            candidate = {score,
                         leaf.reward,
                         leaf.discount * tail,
                         leaf.state.player,
                         leaf.state.stars - env.stars,
                         leaf.state.hits - env.hits,
                         leaf.state.shieldBlocks - env.shieldBlocks,
                         leaf.path,
                         0};
    }
    result.chosen = 0;
    for (int a = 1; a < actionCount; ++a)
        if (result.candidates[a].score > result.candidates[result.chosen].score)
            result.chosen = a;
    float second = -1e30f;
    for (int a = 0; a < actionCount; ++a)
        if (a != result.chosen)
            second = std::max(second, result.candidates[a].score);
    result.margin = result.candidates[result.chosen].score - second;
    return result;
}
struct Results {
    Game game = Game::Catch;
    int episodes = 0, stars = 0, missed = 0, hits = 0, avoided = 0, blocks = 0, shields = 0,
        completed = 0, resolved = 0;
    double reward = 0, score = 0;
    json toJson() const {
        if (game == Game::Rally)
            return {{"episodes", episodes},
                    {"mean_score", score / episodes},
                    {"mean_reward", reward / episodes},
                    {"returns", stars},
                    {"balls_lost", missed},
                    {"return_rate", double(stars) / std::max(1, stars + missed)},
                    {"miss_rate", double(missed) / std::max(1, stars + missed)},
                    {"completion_rate", double(completed) / episodes},
                    {"mean_exchanges", double(resolved) / episodes}};
        return {{"episodes", episodes},
                {"mean_score", score / episodes},
                {"mean_reward", reward / episodes},
                {"stars_caught", stars},
                {"stars_missed", missed},
                {"meteor_hits", hits},
                {"meteors_avoided", avoided},
                {"shield_blocks", blocks},
                {"shields_caught", shields},
                {"completion_rate", double(completed) / episodes},
                {"mean_objects_resolved", double(resolved) / episodes},
                {"catch_rate", double(stars) / std::max(1, stars + missed)},
                {"meteor_hit_rate", double(hits) / std::max(1, hits + avoided + blocks)}};
    }
};
inline Results evaluate(Agent *agent, int episodes, unsigned seedBase, bool planning = false,
                        Game selected = Game::Catch) {
    require(episodes > 0, "Evaluation vide");
    Results results;
    results.episodes = episodes;
    results.game = agent ? agent->game : selected;
    for (int episode = 0; episode < episodes; ++episode) {
        Environment env;
        env.game = agent ? agent->game : selected;
        env.reset(seedBase + unsigned(episode));
        std::mt19937 random(seedBase + unsigned(episode) + 3000000);
        while (!env.done)
            env.step(agent ? (planning ? reflect(*agent, env).chosen : agent->act(env.observe()))
                           : int(random() % actionCount));
        results.stars += env.stars;
        results.missed += env.missed;
        results.hits += env.hits;
        results.avoided += env.avoided;
        results.blocks += env.shieldBlocks;
        results.shields += env.shieldsCaught;
        results.completed += env.completed();
        results.resolved += env.waves;
        results.reward += env.episodeReward;
        results.score += env.score;
    }
    return results;
}
} // namespace arcade
