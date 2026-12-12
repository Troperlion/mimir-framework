#pragma once
#include "player_style.hpp"
#include <queue>
namespace arcade {
// Original compact maze and procedural graphics; no external game assets.
struct PacmanWorld {
    static constexpr int size = 15, cells = size * size, inputs = cells * 3 + 22;
    inline static constexpr const char *maze[] = {
        "###############", "#o.....#.....o#", "#.###.#.#.###.#", "#.............#",
        "#.###.###.###.#", "#...#.....#...#", "###.#.###.#.###", "#...#.....#...#",
        "#.#.#.###.#.#.#", "#...#.....#...#", "#.###.###.###.#", "#.............#",
        "#.###.#.#.###.#", "#o....#.#....o#", "###############"};
    std::array<int, cells> pellets{};
    std::array<int, 3> ghosts{}, rest{};
    int player = 172, direction = 2, score = 0, lives = 3, steps = 0, power = 0, remaining = 0,
        idle = 0, phase = 0;
    bool done = false, won = false;
    std::string reason;
    static bool wall(int p) { return p < 0 || p >= cells || maze[p / size][p % size] == '#'; }
    static int neighbor(int p, int d) {
        int x = p % size + (d == 0) - (d == 2), y = p / size + (d == 1) - (d == 3);
        return x < 0 || y < 0 || x >= size || y >= size ? -1 : y * size + x;
    }
    static int home(int g) { return 7 * size + 6 + g; }
    void actors() {
        player = 11 * size + 7;
        direction = 2;
        power = 0;
        for (int g = 0; g < 3; ++g) {
            ghosts[g] = home(g);
            rest[g] = 0;
        }
    }
    void reset(unsigned seed) {
        score = steps = idle = 0;
        lives = 3;
        done = won = false;
        reason.clear();
        phase = int(seed % 40);
        remaining = 0;
        for (int p = 0; p < cells; ++p) {
            pellets[p] = wall(p) ? 0 : maze[p / size][p % size] == 'o' ? 2 : 1;
            remaining += pellets[p] > 0;
        }
        actors();
        if (pellets[player]) {
            pellets[player] = 0;
            --remaining;
        }
    }
    static std::array<int, cells> distances(int start) {
        std::array<int, cells> result;
        result.fill(cells);
        if (wall(start))
            return result;
        std::queue<int> q;
        q.push(start);
        result[start] = 0;
        while (!q.empty()) {
            int p = q.front();
            q.pop();
            for (int d = 0; d < 4; ++d) {
                int n = neighbor(p, d);
                if (!wall(n) && result[n] == cells) {
                    result[n] = result[p] + 1;
                    q.push(n);
                }
            }
        }
        return result;
    }
    int foodDistance() const {
        const auto distance = distances(player);
        int best = cells;
        for (int p = 0; p < cells; ++p)
            if (pellets[p])
                best = std::min(best, distance[p]);
        return best;
    }
    std::vector<float> observe() const {
        std::vector<float> x(inputs, 0);
        for (int p = 0; p < cells; ++p) {
            x[p] = wall(p);
            x[cells + p] = pellets[p] / 2.f;
        }
        for (int g = 0; g < 3; ++g)
            x[cells * 2 + ghosts[g]] += (power ? -1.f : 1.f) / 3;
        int k = cells * 3;
        x[k] = player % size / 14.f;
        x[k + 1] = player / size / 14.f;
        x[k + 2 + direction] = 1;
        x[k + 6] = power / 30.f;
        x[k + 7] = lives / 3.f;
        x[k + 8] = remaining / float(cells);
        x[k + 9] = idle / 180.f;
        x[k + 10] = steps / 2000.f;
        x[k + 11] = ((steps + phase) % 40) / 40.f;
        for (int g = 0; g < 3; ++g)
            x[k + 12 + g] = rest[g] / 4.f;
        x[k + 15] = steps % 2;
        // Identity matters: the three ghosts use different pursuit tactics.
        for (int g = 0; g < 3; ++g) {
            x[k + 16 + g * 2] = ghosts[g] % size / 14.f;
            x[k + 17 + g * 2] = ghosts[g] / size / 14.f;
        }
        return x;
    }
    float step(int action) {
        require(!done && action >= 0 && action < 4, "Action Pacman invalide");
        const int before = foodDistance();
        ++steps;
        ++idle;
        if (power > 0)
            --power;
        float reward = -.02f;
        int next = neighbor(player, action);
        if (!wall(next)) {
            player = next;
            direction = action;
        } else
            reward -= .15f;
        if (pellets[player]) {
            bool energizer = pellets[player] == 2;
            score += energizer ? 50 : 10;
            reward += energizer ? 2 : 1;
            if (energizer)
                power = 30;
            pellets[player] = 0;
            --remaining;
            idle = 0;
        }
        auto contacts = [&]() {
            for (int g = 0; g < 3; ++g)
                if (!rest[g] && ghosts[g] == player) {
                    if (power) {
                        score += 200;
                        reward += 5;
                        ghosts[g] = home(g);
                        rest[g] = 4;
                    } else {
                        --lives;
                        reward -= 8;
                        if (!lives) {
                            done = true;
                            reason = "Les fantômes vous ont attrapé";
                        } else
                            actors();
                        return true;
                    }
                }
            return false;
        };
        bool hit = contacts();
        if (!hit && steps % 2 == 0) {
            const auto fleeing = distances(player);
            for (int g = 0; g < 3; ++g) {
                if (rest[g]) {
                    --rest[g];
                    continue;
                }
                int target = player;
                if ((steps + phase) % 40 < 10)
                    target = g == 0 ? 16 : g == 1 ? 28 : 196;
                else if (g == 1) {
                    for (int i = 0; i < 2; ++i) {
                        int n = neighbor(target, direction);
                        if (!wall(n))
                            target = n;
                    }
                } else if (g == 2 && fleeing[ghosts[g]] < 5)
                    target = 196;
                const auto distance = power ? fleeing : distances(target);
                int best = ghosts[g], value = power ? -1 : cells + 1;
                for (int d = 0; d < 4; ++d) {
                    int n = neighbor(ghosts[g], (d + g + steps / 2) % 4);
                    if (wall(n))
                        continue;
                    if (power ? distance[n] > value : distance[n] < value) {
                        value = distance[n];
                        best = n;
                    }
                }
                ghosts[g] = best;
            }
            hit = contacts();
        }
        if (!done && !remaining) {
            done = won = true;
            reason = "Toutes les pastilles ramassées";
            reward += 15;
        }
        if (!done && (idle >= 180 || steps >= 2000)) {
            done = true;
            reason = "Fin de l’essai : limite sans progression";
            reward -= 3;
        }
        if (!done && !hit)
            reward += .02f * (before - foodDistance());
        return reward;
    }
    json state() const {
        return {{"pellets", pellets},     {"ghosts", ghosts},
                {"rest", rest},           {"player", player},
                {"direction", direction}, {"score", score},
                {"lives", lives},         {"steps", steps},
                {"power", power},         {"remaining", remaining},
                {"idle", idle},           {"phase", phase},
                {"done", done},           {"won", won},
                {"reason", reason}};
    }
    void restore(const json &j) {
        pellets = j.at("pellets").get<decltype(pellets)>();
        ghosts = j.at("ghosts").get<decltype(ghosts)>();
        rest = j.at("rest").get<decltype(rest)>();
        player = j.at("player");
        direction = j.at("direction");
        score = j.at("score");
        lives = j.at("lives");
        steps = j.at("steps");
        power = j.at("power");
        remaining = j.at("remaining");
        idle = j.at("idle");
        phase = j.at("phase");
        done = j.at("done");
        won = j.at("won");
        reason = j.at("reason");
        require(!wall(player) && direction >= 0 && direction < 4 && lives >= 0 && lives <= 3 &&
                    steps >= 0 && steps <= 2000 && power >= 0 && power <= 30,
                "Etat Pacman invalide");
        int count = 0;
        for (int p = 0; p < cells; ++p) {
            require(pellets[p] >= 0 && pellets[p] <= 2 && (!wall(p) || !pellets[p]),
                    "Pastille Pacman invalide");
            count += pellets[p] > 0;
        }
        require(count == remaining && idle >= 0 && idle <= 2000 && phase >= 0 && phase < 40,
                "Compteurs Pacman invalides");
        for (int g = 0; g < 3; ++g)
            require(!wall(ghosts[g]) && rest[g] >= 0 && rest[g] <= 4, "Fantome Pacman invalide");
    }
};
struct PacmanPolicy {
    std::shared_ptr<Model> model;
    Optimizer localOptimizer;
    Optimizer &optimizer;
    explicit PacmanPolicy(unsigned seed)
        : optimizer(sharedArcade ? sharedArcade->optimizer : localOptimizer) {
        if (sharedArcade) {
            model = sharedArcade->model;
            return;
        }
        model = std::make_unique<Model>();
        model->setName("pacman_live_dqn_v1");
        model->modelConfig = {{"type", "arcade_pacman_dqn"},
                              {"input_dim", PacmanWorld::inputs},
                              {"output_dim", 4},
                              {"pacman_contract", "maze15_obs697_actions4_v1"},
                              {"grad_clip_norm", 5.f}};
        int widths[] = {PacmanWorld::inputs, 64, 32, 4};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            std::string stem = "pacman/fc" + std::to_string(i);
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
        require(!x.empty() && x.size() % PacmanWorld::inputs == 0, "Observation Pacman invalide");
        auto y = arcadeForward(*model, Game::Pacman, SharedTask::Action, x, PacmanWorld::inputs, 4,
                               training);
        require(y.size() == x.size() / PacmanWorld::inputs * 4, "Sortie Pacman invalide");
        for (float v : y)
            require(std::isfinite(v), "Q Pacman non fini");
        return y;
    }
    uint64_t fingerprint() const { return boardFingerprint(*model); }
    void copyFrom(const PacmanPolicy &other) {
        if (isSharedModel(*model))
            return;
        auto &dst = model->getMutableLayers();
        const auto &src = other.model->getLayers();
        for (size_t i = 0; i < dst.size(); ++i)
            if (dst[i].getWeightsSize())
                std::copy_n(src[i].getWeights(), src[i].getWeightsSize(), dst[i].getWeights());
    }
};
struct PacmanExperience {
    std::vector<float> before, after;
    int action = 0;
    float reward = 0;
    bool done = false;
};
inline void to_json(json &j, const PacmanExperience &e) {
    j = json::array({e.before, e.after, e.action, e.reward, e.done});
}
inline void from_json(const json &j, PacmanExperience &e) {
    e.before = j.at(0).get<std::vector<float>>();
    e.after = j.at(1).get<std::vector<float>>();
    e.action = j.at(2);
    e.reward = j.at(3);
    e.done = j.at(4);
    require(e.before.size() == PacmanWorld::inputs && e.after.size() == PacmanWorld::inputs &&
                e.action >= 0 && e.action < 4 && std::isfinite(e.reward),
            "Replay Pacman invalide");
    for (const auto *x : {&e.before, &e.after})
        for (float v : *x)
            require(std::isfinite(v), "Replay Pacman non fini");
}
struct PacmanSession {
    PacmanWorld world;
    PacmanPolicy online, target;
    std::mt19937 rng;
    std::vector<PacmanExperience> replay;
    size_t cursor = 0, totalSteps = 0, updates = 0, attempts = 0, completed = 0;
    int best = 0, lastAction = 0, queuedDirection = 2, nodes = 0;
    bool paused = true, human = false, loaded = false, exploring = false, hasDecision = false;
    float rate = 8, accumulator = 0, retryWait = 0, loss = 0, lastReward = 0;
    std::vector<float> q{0, 0, 0, 0}, scores{0, 0, 0, 0};
    std::array<std::vector<int>, 4> paths;
    std::deque<float> losses;
    uint64_t initialFingerprint = 0;
    explicit PacmanSession(unsigned seed) : online(seed), target(seed + 1), rng(seed) {
        target.copyFrom(online);
        initialFingerprint = online.fingerprint();
        retry();
    }
    float epsilon() const { return .04f + .76f * std::max(0.f, 1 - totalSteps / 25000.f); }
    void preview() {
        q = online.forward(world.observe());
        scores = q;
        nodes = 0;
        for (auto &path : paths)
            path.clear();
        if (world.done)
            return;
        struct Leaf {
            PacmanWorld state;
            std::vector<int> path;
            float reward, discount;
        };
        std::vector<Leaf> leaves;
        auto search = [&](auto &&self, const PacmanWorld &state, std::vector<int> path,
                          float reward, float discount) -> void {
            if (path.size() == 3 || state.done) {
                leaves.push_back({state, std::move(path), reward, discount});
                return;
            }
            for (int a = 0; a < 4; ++a) {
                auto next = state;
                float r = next.step(a);
                auto moves = path;
                moves.push_back(a);
                ++nodes;
                self(self, next, std::move(moves), reward + discount * r, discount * .97f);
            }
        };
        search(search, world, {}, 0, 1);
        std::vector<float> batch;
        for (const auto &leaf : leaves) {
            auto x = leaf.state.observe();
            batch.insert(batch.end(), x.begin(), x.end());
        }
        const auto tails = online.forward(batch);
        scores.assign(4, -1e30f);
        for (size_t i = 0; i < leaves.size(); ++i) {
            const auto &leaf = leaves[i];
            float value =
                leaf.reward +
                (leaf.state.done ? 0
                                 : leaf.discount * *std::max_element(tails.begin() + i * 4,
                                                                     tails.begin() + (i + 1) * 4));
            int a = leaf.path.front();
            if (value > scores[a]) {
                scores[a] = value;
                paths[a] = leaf.path;
            }
        }
    }
    void retry() {
        world.reset(rng());
        ++attempts;
        hasDecision = false;
        exploring = false;
        queuedDirection = 2;
        retryWait = accumulator = 0;
        preview();
    }
    void learn() {
        constexpr size_t batch = 32;
        std::vector<const PacmanExperience *> samples;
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
            auto start = choose.begin() + i * 4;
            int a = int(std::max_element(start, start + 4) - start);
            const auto &e = *samples[i];
            float value = e.reward + (e.done ? 0 : .97f * expected[i * 4 + a]);
            size_t p = i * 4 + e.action;
            float d = predicted[p] - value;
            gradient[p] = std::clamp(d, -1.f, 1.f) / batch;
            loss += (std::abs(d) < 1 ? .5f * d * d : std::abs(d) - .5f) / batch;
        }
        require(std::isfinite(loss), "Perte Pacman non finie");
        arcadeBackward(*online.model, SharedTask::Action, gradient);
        arcadeStep(*online.model, online.optimizer, Game::Pacman, SharedTask::Action, .0007f);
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
        if (human) {
            lastAction = queuedDirection;
            if (PacmanWorld::wall(PacmanWorld::neighbor(world.player, lastAction)))
                lastAction = world.direction;
        } else if (double(rng()) / std::mt19937::max() < epsilon()) {
            lastAction = int(rng() % 4);
            exploring = true;
        }
        hasDecision = true;
        auto before = world.observe();
        lastReward = world.step(lastAction);
        best = std::max(best, world.score);
        PacmanExperience e{std::move(before), world.observe(), lastAction, lastReward, world.done};
        if (replay.size() < 4096)
            replay.push_back(std::move(e));
        else
            replay[cursor] = std::move(e);
        cursor = (cursor + 1) % 4096;
        ++totalSteps;
        if (replay.size() >= 32 && totalSteps % 2 == 0)
            learn();
        if (world.done) {
            ++completed;
            retryWait = 0;
        }
    }
    void advance(float dt) {
        if (paused)
            return;
        if (world.done) {
            if (!human) {
                retryWait += dt;
                if (retryWait > .6f)
                    retry();
            }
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
        return {{"game", "PACMAN"},
                {"steps", totalSteps},
                {"updates", updates},
                {"attempts", attempts},
                {"completed", completed},
                {"best", best},
                {"score", world.score},
                {"lives", world.lives},
                {"remaining", world.remaining},
                {"paused", paused},
                {"human", human},
                {"loaded", loaded},
                {"loss", loss},
                {"epsilon", epsilon()},
                {"initial_fingerprint", initialFingerprint},
                {"fingerprint", online.fingerprint()},
                {"reflection_depth", 3},
                {"reflection_nodes", nodes},
                {"scores", scores},
                {"q", q},
                {"paths", paths}};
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
        writeJson(path / "pacman.json", {{"contract", "pacman_live_v1"},
                                         {"online_fingerprint", online.fingerprint()},
                                         {"target_fingerprint", target.fingerprint()},
                                         {"world", world.state()},
                                         {"rng", random.str()},
                                         {"replay", replay},
                                         {"cursor", cursor},
                                         {"steps", totalSteps},
                                         {"updates", updates},
                                         {"attempts", attempts},
                                         {"completed", completed},
                                         {"best", best},
                                         {"loss", loss},
                                         {"human", human},
                                         {"queued_direction", queuedDirection},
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
                "Snapshot Pacman invalide");
        const auto path = root / "snapshots" / name;
        const auto j = readJson(path / "pacman.json");
        require(j.at("contract") == "pacman_live_v1", "Contrat Pacman invalide");
        loadPersonalNetwork(*online.model, online.optimizer, path / "online",
                            j.at("online_fingerprint"), "pacman_contract",
                            "maze15_obs697_actions4_v1");
        loadPersonalNetwork(*target.model, target.optimizer, path / "target",
                            j.at("target_fingerprint"), "pacman_contract",
                            "maze15_obs697_actions4_v1");
        world.restore(j.at("world"));
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG Pacman invalide");
        replay = j.at("replay").get<decltype(replay)>();
        cursor = j.at("cursor");
        require(replay.size() <= 4096 && cursor < 4096, "Replay Pacman trop grand");
        totalSteps = j.at("steps");
        updates = j.at("updates");
        attempts = j.at("attempts");
        completed = j.at("completed");
        best = j.at("best");
        loss = j.at("loss");
        human = j.at("human");
        queuedDirection = j.at("queued_direction");
        require(queuedDirection >= 0 && queuedDirection < 4 && std::isfinite(loss),
                "Session Pacman invalide");
        initialFingerprint = j.at("initial_fingerprint");
        paused = true;
        loaded = true;
        hasDecision = false;
        preview();
    }
};
} // namespace arcade
