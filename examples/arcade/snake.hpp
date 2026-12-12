#pragma once
#include "training.hpp"
#include "player_style.hpp"
#include <deque>
namespace arcade {
struct SnakeWorld {
    static constexpr int size = 12;
    std::deque<int> body;
    int direction = 0, food = -1, score = 0, steps = 0, hungry = 0;
    bool done = false, won = false;
    std::string reason;
    std::mt19937 rng{1};
    static int dx(int d) { return d == 0 ? 1 : d == 2 ? -1 : 0; }
    static int dy(int d) { return d == 1 ? 1 : d == 3 ? -1 : 0; }
    int neighbor(int d) const {
        int x = body.front() % size + dx(d), y = body.front() / size + dy(d);
        return x < 0 || y < 0 || x >= size || y >= size ? -1 : y * size + x;
    }
    bool collision(int target, bool grow) const {
        if (target < 0)
            return true;
        const auto end = grow ? body.end() : std::prev(body.end());
        return std::find(body.begin(), end, target) != end;
    }
    void spawnFood() {
        std::vector<int> free;
        for (int p = 0; p < size * size; ++p)
            if (std::find(body.begin(), body.end(), p) == body.end())
                free.push_back(p);
        if (free.empty()) {
            won = done = true;
            food = -1;
            reason = "Grille remplie";
        } else
            food = free[rng() % free.size()];
    }
    void reset(unsigned seed) {
        rng.seed(seed);
        body = {6 * size + 6, 6 * size + 5, 6 * size + 4};
        direction = score = steps = hungry = 0;
        done = won = false;
        reason.clear();
        spawnFood();
    }
    std::vector<float> observe() const {
        std::vector<float> x(observationSize, 0);
        const int directions[] = {direction, (direction + 1) % 4, (direction + 3) % 4};
        for (int i = 0; i < 3; ++i) {
            int p = neighbor(directions[i]);
            x[i] = collision(p, p == food);
        }
        x[3 + direction] = 1;
        if (food >= 0) {
            x[7] = food % size < body.front() % size;
            x[8] = food % size > body.front() % size;
            x[9] = food / size < body.front() / size;
            x[10] = food / size > body.front() / size;
        }
        x[11] = body.front() % size / float(size - 1);
        x[12] = body.front() / size / float(size - 1);
        x[13] = food < 0 ? 0 : food % size / float(size - 1);
        x[14] = food < 0 ? 0 : food / size / float(size - 1);
        x[15] = body.size() / float(size * size);
        x[16] = hungry / float(std::max(80, int(body.size()) * 12));
        for (int d = 0; d < 4; ++d) {
            int cx = body.front() % size, cy = body.front() / size, k = 0;
            bool occupied = false;
            while (true) {
                cx += dx(d);
                cy += dy(d);
                if (cx < 0 || cy < 0 || cx >= size || cy >= size)
                    break;
                ++k;
                if (std::find(body.begin(), body.end(), cy * size + cx) != body.end()) {
                    occupied = true;
                    break;
                }
            }
            x[17 + d] = k / float(size);
            x[21 + d] = occupied;
        }
        int index = 25;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                if (dx || dy) {
                    int cx = body.front() % size + dx, cy = body.front() / size + dy;
                    x[index++] = cx < 0 || cy < 0 || cx >= size || cy >= size ||
                                 std::find(body.begin(), body.end(), cy * size + cx) != body.end();
                }
        x[33] = steps / 2000.f;
        x[34] = food < 0 ? 0 : (food % size - body.front() % size) / float(size);
        x[35] = food < 0 ? 0 : (food / size - body.front() / size) / float(size);
        x[36] = 1;
        return x;
    }
    float step(int action, bool spawn = true) {
        require(!done, "Snake termine : nouvel essai requis");
        require(action >= 0 && action < 3, "Action Snake invalide");
        direction = (direction + (action == 0 ? 3 : action == 2 ? 1 : 0)) % 4;
        ++steps;
        ++hungry;
        const int target = neighbor(direction);
        const bool grow = target == food;
        if (collision(target, grow)) {
            done = true;
            reason = target < 0 ? "Collision avec un mur" : "Collision avec le corps";
            return -5;
        }
        const int before = food < 0 ? 0
                                    : std::abs(food % size - body.front() % size) +
                                          std::abs(food / size - body.front() / size);
        body.push_front(target);
        if (!grow)
            body.pop_back();
        float reward = -.01f;
        if (grow) {
            ++score;
            hungry = 0;
            reward = 5;
            if (spawn)
                spawnFood();
            else {
                food = -1;
                if (body.size() == size * size) {
                    won = done = true;
                    reason = "Grille remplie";
                }
            }
            if (won)
                reward = 10;
        } else {
            const int after =
                std::abs(food % size - target % size) + std::abs(food / size - target / size);
            reward += .03f * (before - after);
        }
        if (!done && (hungry >= std::max(80, int(body.size()) * 12) || steps >= 2000)) {
            done = true;
            reason = "Boucle sans nourriture";
            reward = -2;
        }
        return reward;
    }
    json state() const {
        std::ostringstream random;
        random << rng;
        return {{"body", body},     {"direction", direction}, {"food", food}, {"score", score},
                {"steps", steps},   {"hungry", hungry},       {"done", done}, {"won", won},
                {"reason", reason}, {"rng", random.str()}};
    }
    void restore(const json &j) {
        body = j.at("body").get<std::deque<int>>();
        direction = j.at("direction");
        food = j.at("food");
        score = j.at("score");
        steps = j.at("steps");
        hungry = j.at("hungry");
        done = j.at("done");
        won = j.at("won");
        reason = j.at("reason");
        require(body.size() >= 3 && body.size() <= size * size && direction >= 0 && direction < 4 &&
                    food >= -1 && food < size * size,
                "Etat Snake incompatible");
        std::set<int> unique;
        for (int p : body)
            require(p >= 0 && p < size * size && unique.insert(p).second, "Corps Snake invalide");
        require(food < 0 || !unique.count(food), "Nourriture dans le corps");
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG Snake invalide");
    }
};
struct SnakeSession {
    Agent online, target;
    PlayerStyle style;
    SnakeWorld world;
    std::mt19937 rng;
    std::vector<Transition> replay;
    size_t cursor = 0, totalSteps = 0, updates = 0, attempts = 0, completed = 0;
    int best = 0, humanBest = -1, aiBest = 0, queuedDirection = -1, lastAction = 1;
    bool humanOnly = true, aiOnly = true;
    bool paused = true, human = false, exploring = false, loaded = false, hasDecision = false;
    float rate = 12, accumulator = 0, retryWait = 0, loss = 0, emaLoss = 0, lastReward = 0;
    std::vector<float> q{0, 0, 0}, scores{0, 0, 0}, decisionObservation;
    std::deque<int> episodeScores;
    std::deque<float> losses;
    uint64_t initialFingerprint = 0;
    explicit SnakeSession(unsigned seed)
        : online(seed, Game::Snake), target(seed + 1, Game::Snake), style(seed + 2, Game::Snake),
          rng(seed) {
        target.copyFrom(online);
        initialFingerprint = online.fingerprint();
        retry();
    }
    float epsilon() const { return .05f + .85f * std::max(0.f, 1 - float(totalSteps) / 20000.f); }
    void retry() {
        world.reset(rng());
        ++attempts;
        humanOnly = aiOnly = true;
        hasDecision = false;
        lastAction = 1;
        exploring = false;
        queuedDirection = -1;
        retryWait = accumulator = 0;
        preview();
    }
    std::vector<float> humanFeatures() const {
        auto state = world.observe();
        std::vector<float> x;
        for (int a = 0; a < 3; ++a) {
            std::vector<float> row(PlayerStyle::inputs, 0);
            row[a] = 1;
            for (int i = 0; i < 20; ++i)
                row[i + 3] = state[i];
            row[23] = 1;
            x.insert(x.end(), row.begin(), row.end());
        }
        return x;
    }
    Reflection reflection;
    void preview() {
        decisionObservation = world.observe();
        q = online.forward(decisionObservation);
        scores = q;
        reflection = Reflection{};
        reflection.depth = 4;
        reflection.rawQ = q;
        for (int a = 0; a < 3; ++a)
            if (world.done)
                reflection.candidates[a].score = q[a];
        if (!world.done) {
            struct Leaf {
                SnakeWorld state;
                std::vector<int> path;
                float reward, discount;
            };
            std::vector<Leaf> leaves;
            auto search = [&](auto &&self, const SnakeWorld &state, std::vector<int> path,
                              float reward, float discount) -> void {
                // Stop at the visible apple: the next apple is unknown.
                if (int(path.size()) == reflection.depth || state.done || state.food < 0) {
                    leaves.push_back({state, std::move(path), reward, discount});
                    return;
                }
                for (int a = 0; a < 3; ++a) {
                    auto next = state;
                    float r = next.step(a, false);
                    auto moves = path;
                    moves.push_back(a);
                    ++reflection.nodes;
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
            for (size_t i = 0; i < leaves.size(); ++i) {
                const auto &leaf = leaves[i];
                float tail = leaf.state.done
                                 ? 0
                                 : leaf.discount * *std::max_element(tails.begin() + i * 3,
                                                                     tails.begin() + (i + 1) * 3);
                float value = leaf.reward + tail;
                auto &c = reflection.candidates[leaf.path.front()];
                if (value > c.score) {
                    c.score = value;
                    c.visibleReturn = leaf.reward;
                    c.neuralTail = tail;
                    c.path = leaf.path;
                    c.finalLane = leaf.state.body.front();
                }
            }
            for (int a = 0; a < 3; ++a)
                scores[a] = reflection.candidates[a].score;
        }
        if (style.observations) {
            auto p = style.probabilities(humanFeatures());
            for (int i = 0; i < 3; ++i)
                scores[i] += .15f * style.weight() * style.confidence(p) * p[i];
        }
        for (int a = 0; a < 3; ++a) {
            auto &c = reflection.candidates[a];
            c.personalBias = scores[a] - c.score;
            c.score = scores[a];
        }
        reflection.chosen = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        float second = -1e30f;
        for (int a = 0; a < 3; ++a)
            if (a != reflection.chosen)
                second = std::max(second, scores[a]);
        reflection.margin = scores[reflection.chosen] - second;
    }
    void learn() {
        constexpr size_t batch = 64;
        std::vector<const Transition *> examples;
        std::vector<float> x, next;
        for (size_t i = 0; i < batch; ++i) {
            const auto &t = replay[rng() % replay.size()];
            examples.push_back(&t);
            x.insert(x.end(), t.observation.begin(), t.observation.end());
            next.insert(next.end(), t.next.begin(), t.next.end());
        }
        const auto choose = online.forward(next), expected = target.forward(next);
        online.model->zeroGradients();
        const auto predicted = online.forward(x, true);
        std::vector<float> gradient(predicted.size(), 0);
        loss = 0;
        for (size_t i = 0; i < batch; ++i) {
            const auto &t = *examples[i];
            auto start = choose.begin() + i * 3;
            size_t a = size_t(std::max_element(start, start + 3) - start);
            const float value = t.reward + (t.terminal ? 0.f : .97f * expected[i * 3 + a]);
            const size_t p = i * 3 + t.action;
            float d = predicted[p] - value;
            loss += (std::abs(d) < 1 ? .5f * d * d : std::abs(d) - .5f) / batch;
            gradient[p] = std::clamp(d, -1.f, 1.f) / batch;
        }
        require(std::isfinite(loss), "Perte Snake non finie");
        arcadeBackward(*online.model, SharedTask::Action, gradient);
        arcadeStep(*online.model, online.optimizer, Game::Snake, SharedTask::Action, .0007f);
        if (++updates % 50 == 0)
            target.copyFrom(online);
        emaLoss = updates == 1 ? loss : emaLoss * .95f + loss * .05f;
        losses.push_back(emaLoss);
        if (losses.size() > 100)
            losses.pop_front();
    }
    void step() {
        if (world.done)
            return;
        if (human)
            aiOnly = false;
        else
            humanOnly = false;
        preview();
        lastAction = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        exploring = false;
        if (human) {
            lastAction = 1;
            if (queuedDirection >= 0) {
                const int delta = (queuedDirection - world.direction + 4) % 4;
                if (delta == 1)
                    lastAction = 2;
                else if (delta == 3)
                    lastAction = 0;
            }
            style.observeChoices({humanFeatures(), size_t(lastAction)});
        } else if (double(rng()) / std::mt19937::max() < epsilon()) {
            lastAction = int(rng() % 3);
            exploring = true;
        }
        hasDecision = true;
        auto before = world.observe();
        lastReward = world.step(lastAction);
        best = std::max(best, world.score);
        if (world.done) {
            if (humanOnly)
                humanBest = std::max(humanBest, world.score);
            if (aiOnly) {
                aiBest = std::max(aiBest, world.score);
                if (humanBest >= 0)
                    lastReward += world.score > humanBest   ? 2.f
                                  : world.score < humanBest ? -2.f
                                                            : 0.f;
            }
        }
        Transition t{std::move(before), world.observe(), lastAction, lastReward, world.done};
        if (replay.size() < 16384)
            replay.push_back(std::move(t));
        else
            replay[cursor] = std::move(t);
        cursor = (cursor + 1) % 16384;
        ++totalSteps;
        if (replay.size() >= 64 && totalSteps % 2 == 0)
            learn();
        if (world.done) {
            ++completed;
            episodeScores.push_back(world.score);
            if (episodeScores.size() > 100)
                episodeScores.pop_front();
            retryWait = 0;
        }
    }
    void advance(float dt) {
        if (paused)
            return;
        if (world.done) {
            if (!human) {
                retryWait += dt;
                if (retryWait >= .6f * std::min(1.f, 12.f / rate))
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
        return {{"reflection", reflection.toJson()},
                {"game", "SNAKE"},
                {"method",
                 sharedArcade ? "shared_multigame_bootstrap_Q" : "trial_and_error_Double_DQN"},
                {"attempts", attempts},
                {"completed", completed},
                {"steps", totalSteps},
                {"updates", updates},
                {"best", best},
                {"human_best", humanBest},
                {"ai_best", aiBest},
                {"score", world.score},
                {"epsilon", epsilon()},
                {"loss", loss},
                {"paused", paused},
                {"human", human},
                {"human_choices", style.observations},
                {"initial_fingerprint", initialFingerprint},
                {"fingerprint", online.fingerprint()},
                {"loaded", loaded}};
    }
    void save(const fs::path &root) {
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto path = root / "snapshots" / name;
        online.save(path / "online", true);
        target.save(path / "target");
        savePersonalNetwork(*style.model, style.optimizer, path / "style");
        std::ostringstream random;
        random << rng;
        writeJson(path / "snake.json", {{"contract", "snake_live_trials_v1"},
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
                                        {"ema_loss", emaLoss},
                                        {"human", human},
                                        {"human_only", humanOnly},
                                        {"ai_only", aiOnly},
                                        {"human_best", humanBest},
                                        {"ai_best", aiBest},
                                        {"queued_direction", queuedDirection},
                                        {"initial_fingerprint", initialFingerprint},
                                        {"episode_scores", episodeScores},
                                        {"style", style.state()},
                                        {"style_fingerprint", boardFingerprint(*style.model)}});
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
                "Snapshot Snake invalide");
        const auto path = root / "snapshots" / name;
        const auto j = readJson(path / "snake.json");
        require(j.at("contract") == "snake_live_trials_v1", "Checkpoint Snake incompatible");
        online.load(path / "online", true);
        target.load(path / "target");
        loadPersonalNetwork(*style.model, style.optimizer, path / "style",
                            j.at("style_fingerprint"), "style_contract", style.contractName());
        style.restore(j.at("style"));
        world.restore(j.at("world"));
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG essais invalide");
        replay = j.at("replay").get<std::vector<Transition>>();
        cursor = j.at("cursor");
        require(replay.size() <= 16384 && cursor < 16384, "Replay Snake invalide");
        totalSteps = j.at("steps");
        updates = j.at("updates");
        attempts = j.at("attempts");
        completed = j.at("completed");
        best = j.at("best");
        loss = j.at("loss");
        emaLoss = j.at("ema_loss");
        human = j.at("human");
        humanOnly = j.value("human_only", false);
        aiOnly = j.value("ai_only", false);
        humanBest = j.value("human_best", -1);
        aiBest = j.value("ai_best", 0);
        queuedDirection = j.at("queued_direction");
        initialFingerprint = j.at("initial_fingerprint");
        episodeScores = j.at("episode_scores").get<std::deque<int>>();
        paused = true;
        loaded = true;
        preview();
    }
};
} // namespace arcade
