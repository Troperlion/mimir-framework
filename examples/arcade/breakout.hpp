#pragma once
#include "player_style.hpp"
#include <array>
#include <chrono>
#include <deque>
#include <limits>

namespace arcade {

// Positions are normalized to the playfield. One action advances one fixed
// 1/60-second simulation tick; rendering cadence never changes the physics.
struct BreakoutWorld {
    static constexpr int rows = 5, cols = 10, count = rows * cols, inputs = count + 12,
                         maxSteps = 18000;
    static constexpr float left = .04f, right = .96f, brickTop = .11f, brickWidth = .084f,
                           brickHeight = .032f;
    static constexpr float gapX = .009f, gapY = .012f, paddleY = .91f, paddleHalf = .10f,
                           paddleHeight = .018f, radius = .011f;
    std::array<int, count> bricks{};
    float paddle = .5f, ballX = .5f, ballY = .85f, ballVX = .006f, ballVY = -.013f;
    int lives = 3, score = 0, remaining = count, steps = 0, idle = 0, hits = 0, returns = 0;
    bool done = false, won = false;
    std::string reason;
    std::mt19937 rng{1};
    static float brickX(int i) { return left + (i % cols) * (brickWidth + gapX); }
    static float brickY(int i) { return brickTop + (i / cols) * (brickHeight + gapY); }
    void serve() {
        ballX = paddle;
        ballY = paddleY - radius - .04f;
        ballVX = (rng() % 2 ? 1.f : -1.f) * (.004f + float(rng() % 4001) / 1000000.f);
        ballVY = -.013f;
    }
    void reset(unsigned seed) {
        rng.seed(seed);
        bricks.fill(1);
        paddle = .5f;
        lives = 3;
        score = steps = idle = hits = returns = 0;
        remaining = count;
        done = won = false;
        reason.clear();
        serve();
    }
    std::vector<float> observe() const {
        std::vector<float> x(inputs, 0.f);
        for (int i = 0; i < count; ++i)
            x[i] = float(bricks[i]);
        x[count] = paddle;
        x[count + 1] = ballX;
        x[count + 2] = ballY;
        x[count + 3] = ballVX / .035f;
        x[count + 4] = ballVY / .035f;
        x[count + 5] = lives / 3.f;
        x[count + 6] = remaining / float(count);
        x[count + 7] = steps / float(maxSteps);
        x[count + 8] = idle / 6000.f;
        x[count + 9] = ballX - paddle;
        x[count + 10] = ballVY > 0 ? 1.f : 0.f;
        x[count + 11] = 1;
        return x;
    }
    struct Contact {
        double time;
        float nx = 0, ny = 0;
        int brick = -1;
        bool paddle = false;
    };
    // Swept circle / rectangle: faces plus rounded corners. An expanded AABB
    // alone would generate false corner impacts and tunneling at high speed.
    void brickContact(int i, double limit, Contact &best) const {
        const double x0 = brickX(i), x1 = x0 + brickWidth, y0 = brickY(i), y1 = y0 + brickHeight;
        const double vx = ballVX, vy = ballVY, px = ballX, py = ballY;
        auto candidate = [&](double t, float nx, float ny) {
            if (t >= -1e-8 && t <= limit + 1e-8 && t < best.time - 1e-10 &&
                vx * nx + vy * ny < -1e-10)
                best = {std::max(0., t), nx, ny, i, false};
        };
        if (vx > 0) {
            double t = (x0 - radius - px) / vx, y = py + vy * t;
            if (y >= y0 && y <= y1)
                candidate(t, -1, 0);
        }
        if (vx < 0) {
            double t = (x1 + radius - px) / vx, y = py + vy * t;
            if (y >= y0 && y <= y1)
                candidate(t, 1, 0);
        }
        if (vy > 0) {
            double t = (y0 - radius - py) / vy, x = px + vx * t;
            if (x >= x0 && x <= x1)
                candidate(t, 0, -1);
        }
        if (vy < 0) {
            double t = (y1 + radius - py) / vy, x = px + vx * t;
            if (x >= x0 && x <= x1)
                candidate(t, 0, 1);
        }
        const double speed2 = vx * vx + vy * vy;
        if (speed2 < 1e-15)
            return;
        for (int corner = 0; corner < 4; ++corner) {
            const bool highX = corner & 1, highY = corner & 2;
            const double cx = highX ? x1 : x0, cy = highY ? y1 : y0, dx = px - cx, dy = py - cy;
            const double b = dx * vx + dy * vy,
                         discriminant = b * b - speed2 * (dx * dx + dy * dy - radius * radius);
            if (discriminant < 0)
                continue;
            const double t = (-b - std::sqrt(discriminant)) / speed2, x = px + vx * t,
                         y = py + vy * t;
            if ((highX ? x >= x1 : x <= x0) && (highY ? y >= y1 : y <= y0))
                candidate(t, float((x - cx) / radius), float((y - cy) / radius));
        }
    }
    float step(int action) {
        require(!done && action >= 0 && action < 3, "Action casse-brique invalide");
        require(std::isfinite(ballX) && std::isfinite(ballY) && std::isfinite(ballVX) &&
                    std::isfinite(ballVY),
                "Balle casse-brique non finie");
        paddle = std::clamp(paddle + (action - 1) * .025f, paddleHalf, 1 - paddleHalf);
        ++steps;
        ++idle;
        float reward = -.0005f;
        double time = 1.;
        int collisions = 0;
        while (time > 1e-8 && !done && collisions++ < 48) {
            Contact best{time + 1., 0, 0, -1, false};
            auto wall = [&](double t, float nx, float ny) {
                if (t >= -1e-8 && t <= time + 1e-8 && t < best.time)
                    best = {std::max(0., t), nx, ny, -1, false};
            };
            if (ballVX < 0)
                wall((radius - ballX) / ballVX, 1, 0);
            if (ballVX > 0)
                wall((1 - radius - ballX) / ballVX, -1, 0);
            if (ballVY < 0)
                wall((radius - ballY) / ballVY, 0, 1);
            if (ballVY > 0 && ballY <= paddleY - radius + 1e-7f) {
                const double t = (paddleY - radius - ballY) / ballVY, x = ballX + ballVX * t;
                if (t >= -1e-8 && t <= time + 1e-8 && std::abs(x - paddle) <= paddleHalf + radius &&
                    t < best.time)
                    best = {std::max(0., t), 0, -1, -1, true};
            }
            for (int i = 0; i < count; ++i)
                if (bricks[i])
                    brickContact(i, time, best);
            if (best.time > time) {
                ballX += ballVX * float(time);
                ballY += ballVY * float(time);
                break;
            }
            ballX += ballVX * float(best.time);
            ballY += ballVY * float(best.time);
            time -= best.time;
            if (best.paddle) {
                const float speed = std::clamp(std::hypot(ballVX, ballVY) * 1.01f, .014f, .035f);
                const float offset = std::clamp((ballX - paddle) / paddleHalf, -1.f, 1.f);
                ballVX = speed * .85f * offset;
                ballVY = -std::sqrt(std::max(.000001f, speed * speed - ballVX * ballVX));
                ++returns;
                reward += .12f;
            } else {
                const float dot = ballVX * best.nx + ballVY * best.ny;
                ballVX -= 2 * dot * best.nx;
                ballVY -= 2 * dot * best.ny;
                if (best.brick >= 0) {
                    bricks[best.brick] = 0;
                    --remaining;
                    ++hits;
                    idle = 0;
                    score += 10 * (rows - best.brick / cols);
                    reward += .4f;
                    const float speed = std::hypot(ballVX, ballVY),
                                scale = std::min(1.002f, .035f / std::max(speed, 1e-8f));
                    ballVX *= scale;
                    ballVY *= scale;
                    if (!remaining) {
                        done = won = true;
                        reason = "Toutes les briques sont cassées";
                        reward += 5.f;
                    }
                }
            }
            // Separate from the surface, then consume the rest of the tick.
            ballX += best.nx * 1e-6f;
            ballY += best.ny * 1e-6f;
        }
        if (!done && ballY - radius > 1) {
            --lives;
            reward -= 2.f;
            if (lives == 0) {
                done = true;
                reason = "Plus de vies";
            } else
                serve();
        }
        if (!done && (steps >= maxSteps || idle >= 6000)) {
            done = true;
            reason = "Fin de l’essai : limite sans progression";
            reward -= 1.f;
        }
        return reward;
    }
    json state() const {
        std::ostringstream random;
        random << rng;
        return {{"bricks", bricks},   {"paddle", paddle},   {"ball_x", ballX},
                {"ball_y", ballY},    {"ball_vx", ballVX},  {"ball_vy", ballVY},
                {"lives", lives},     {"score", score},     {"remaining", remaining},
                {"steps", steps},     {"idle", idle},       {"hits", hits},
                {"returns", returns}, {"done", done},       {"won", won},
                {"reason", reason},   {"rng", random.str()}};
    }
    void restore(const json &j) {
        bricks = j.at("bricks").get<decltype(bricks)>();
        paddle = j.at("paddle");
        ballX = j.at("ball_x");
        ballY = j.at("ball_y");
        ballVX = j.at("ball_vx");
        ballVY = j.at("ball_vy");
        lives = j.at("lives");
        score = j.at("score");
        remaining = j.at("remaining");
        steps = j.at("steps");
        idle = j.at("idle");
        hits = j.at("hits");
        returns = j.at("returns");
        done = j.at("done");
        won = j.at("won");
        reason = j.at("reason");
        int total = 0;
        for (int b : bricks) {
            require(b == 0 || b == 1, "Brique casse-brique invalide");
            total += b;
        }
        require(total == remaining && lives >= 0 && lives <= 3 && score >= 0 && steps >= 0 &&
                    steps <= maxSteps && idle >= 0 && idle <= 6000 && hits >= 0 && returns >= 0,
                "Compteurs casse-brique invalides");
        for (float v : {paddle, ballX, ballY, ballVX, ballVY})
            require(std::isfinite(v), "Etat casse-brique non fini");
        require(paddle >= paddleHalf && paddle <= 1 - paddleHalf && ballX >= 0 && ballX <= 1 &&
                    ballY >= 0 && ballY <= 1.1f && std::abs(ballVX) <= .25f &&
                    std::abs(ballVY) <= .25f && (!won || (done && remaining == 0)) &&
                    (done || (lives > 0 && remaining > 0)),
                "Geometrie casse-brique invalide");
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG casse-brique invalide");
    }
};

struct BreakoutPolicy {
    inline static constexpr const char *contract = "bricks50_kinematics12_actions3_v1";
    std::shared_ptr<Model> model;
    Optimizer localOptimizer;
    Optimizer &optimizer;
    explicit BreakoutPolicy(unsigned seed)
        : optimizer(sharedArcade ? sharedArcade->optimizer : localOptimizer) {
        if (sharedArcade) {
            model = sharedArcade->model;
            return;
        }
        model = std::make_unique<Model>();
        model->setName("breakout_live_dqn_v1");
        model->modelConfig = {{"type", "arcade_breakout_dqn"},
                              {"input_dim", BreakoutWorld::inputs},
                              {"output_dim", 3},
                              {"breakout_contract", contract},
                              {"grad_clip_norm", 5.f}};
        const int widths[] = {BreakoutWorld::inputs, 96, 64, 3};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            const auto stem = "breakout/fc" + std::to_string(i);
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
        require(!x.empty() && x.size() % BreakoutWorld::inputs == 0,
                "Observation casse-brique invalide");
        auto y = arcadeForward(*model, Game::Breakout, SharedTask::Action, x, BreakoutWorld::inputs,
                               3, training);
        require(y.size() == x.size() / BreakoutWorld::inputs * 3, "Sortie casse-brique invalide");
        for (float v : y)
            require(std::isfinite(v), "Q casse-brique non fini");
        return y;
    }
    uint64_t fingerprint() const { return boardFingerprint(*model); }
    void copyFrom(const BreakoutPolicy &other) {
        if (isSharedModel(*model))
            return;
        auto &dst = model->getMutableLayers();
        const auto &src = other.model->getLayers();
        for (size_t i = 0; i < dst.size(); ++i)
            if (dst[i].getWeightsSize())
                std::copy_n(src[i].getWeights(), src[i].getWeightsSize(), dst[i].getWeights());
    }
};
struct BreakoutExperience {
    std::vector<float> before, after;
    int action = 1;
    float reward = 0;
    bool done = false;
};
inline void to_json(json &j, const BreakoutExperience &e) {
    j = json::array({e.before, e.after, e.action, e.reward, e.done});
}
inline void from_json(const json &j, BreakoutExperience &e) {
    e.before = j.at(0).get<std::vector<float>>();
    e.after = j.at(1).get<std::vector<float>>();
    e.action = j.at(2);
    e.reward = j.at(3);
    e.done = j.at(4);
    require(e.before.size() == BreakoutWorld::inputs && e.after.size() == BreakoutWorld::inputs &&
                e.action >= 0 && e.action < 3 && std::isfinite(e.reward),
            "Replay casse-brique invalide");
    for (const auto *values : {&e.before, &e.after})
        for (float v : *values)
            require(std::isfinite(v), "Replay casse-brique non fini");
}

struct BreakoutSession {
    static constexpr size_t capacity = 8192, batch = 32;
    BreakoutWorld world;
    BreakoutPolicy online, target;
    PlayerStyle style;
    std::mt19937 rng;
    std::vector<BreakoutExperience> replay;
    size_t cursor = 0, totalSteps = 0, updates = 0, attempts = 0, completed = 0;
    int best = 0, lastAction = 1, queuedAction = 1;
    bool paused = true, human = false, loaded = false, exploring = false, hasDecision = false;
    float rate = 60, accumulator = 0, retryWait = 0, loss = 0, emaLoss = 0, lastReward = 0;
    std::vector<float> q{0, 0, 0}, scores{0, 0, 0};
    std::deque<float> losses;
    uint64_t initialFingerprint = 0;
    explicit BreakoutSession(unsigned seed)
        : online(seed), target(seed + 1), style(seed + 2, Game::Breakout), rng(seed) {
        target.copyFrom(online);
        initialFingerprint = online.fingerprint();
        retry();
    }
    float epsilon() const { return .05f + .85f * std::max(0.f, 1 - totalSteps / 50000.f); }
    std::vector<float> humanFeatures() const {
        auto state = world.observe();
        std::vector<float> packed;
        for (int action = 0; action < 3; ++action) {
            std::vector<float> row(PlayerStyle::inputs, 0);
            row[action] = 1;
            for (int i = 0; i < 12; ++i)
                row[3 + i] = state[BreakoutWorld::count + i];
            for (int r = 0; r < BreakoutWorld::rows; ++r)
                for (int c = 0; c < BreakoutWorld::cols; ++c)
                    row[15 + r] +=
                        world.bricks[r * BreakoutWorld::cols + c] / float(BreakoutWorld::cols);
            row[23] = 1;
            packed.insert(packed.end(), row.begin(), row.end());
        }
        return packed;
    }
    void preview() {
        q = online.forward(world.observe());
        scores = q;
        if (style.observations) {
            const auto p = style.probabilities(humanFeatures());
            for (int a = 0; a < 3; ++a)
                scores[a] += .1f * style.weight() * style.confidence(p) * p[a];
        }
    }
    void retry() {
        world.reset(rng());
        ++attempts;
        queuedAction = 1;
        hasDecision = exploring = false;
        accumulator = retryWait = 0;
        lastReward = 0;
        preview();
    }
    void learn() {
        std::vector<const BreakoutExperience *> samples;
        std::vector<float> input, next;
        for (size_t i = 0; i < batch; ++i) {
            const auto &e = replay[rng() % replay.size()];
            samples.push_back(&e);
            input.insert(input.end(), e.before.begin(), e.before.end());
            next.insert(next.end(), e.after.begin(), e.after.end());
        }
        const auto choose = online.forward(next), future = target.forward(next);
        online.model->zeroGradients();
        const auto prediction = online.forward(input, true);
        std::vector<float> gradient(prediction.size(), 0);
        loss = 0;
        for (size_t i = 0; i < batch; ++i) {
            const auto &e = *samples[i];
            auto start = choose.begin() + i * 3;
            const size_t action = std::max_element(start, start + 3) - start;
            const float targetValue = e.reward + (e.done ? 0.f : .99f * future[i * 3 + action]);
            const size_t index = i * 3 + e.action;
            const float difference = prediction[index] - targetValue;
            gradient[index] = std::clamp(difference, -1.f, 1.f) / batch;
            loss += (std::abs(difference) < 1 ? .5f * difference * difference
                                              : std::abs(difference) - .5f) /
                    batch;
        }
        require(std::isfinite(loss), "Perte casse-brique non finie");
        arcadeBackward(*online.model, SharedTask::Action, gradient);
        arcadeStep(*online.model, online.optimizer, Game::Breakout, SharedTask::Action, .0007f);
        if (++updates % 100 == 0)
            target.copyFrom(online);
        emaLoss = updates == 1 ? loss : .95f * emaLoss + .05f * loss;
        losses.push_back(emaLoss);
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
            lastAction = std::clamp(queuedAction, 0, 2);
            style.observeChoices({humanFeatures(), size_t(lastAction)});
        } else if (double(rng()) / std::mt19937::max() < epsilon()) {
            lastAction = int(rng() % 3);
            exploring = true;
        }
        hasDecision = true;
        auto before = world.observe();
        lastReward = world.step(lastAction);
        best = std::max(best, world.score);
        BreakoutExperience e{std::move(before), world.observe(), lastAction, lastReward,
                             world.done};
        if (replay.size() < capacity)
            replay.push_back(std::move(e));
        else
            replay[cursor] = std::move(e);
        cursor = (cursor + 1) % capacity;
        ++totalSteps;
        if (replay.size() >= batch && totalSteps % 4 == 0)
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
                if (retryWait >= .6f * std::min(1.f, 60.f / rate))
                    retry();
            }
            return;
        }
        accumulator += dt;
        int budget = 0;
        while (accumulator >= 1 / rate && !world.done && budget++ < 32) {
            accumulator -= 1 / rate;
            step();
        }
    }
    json report() const {
        return {{"game", "BREAKOUT"},
                {"method",
                 sharedArcade ? "shared_multigame_bootstrap_Q" : "trial_and_error_Double_DQN"},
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
                {"rate", rate},
                {"initial_fingerprint", initialFingerprint},
                {"fingerprint", online.fingerprint()},
                {"has_decision", hasDecision},
                {"last_action", lastAction},
                {"human_choices", style.observations},
                {"q", q},
                {"scores", scores},
                {"last_reward", lastReward},
                {"world", world.state()}};
    }
    void save(const fs::path &root) {
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto path = root / "snapshots" / name;
        savePersonalNetwork(*online.model, online.optimizer, path / "online");
        savePersonalNetwork(*target.model, target.optimizer, path / "target");
        savePersonalNetwork(*style.model, style.optimizer, path / "style");
        std::ostringstream random;
        random << rng;
        writeJson(path / "breakout.json", {{"contract", "breakout_live_v1"},
                                           {"online_fingerprint", online.fingerprint()},
                                           {"target_fingerprint", target.fingerprint()},
                                           {"style_fingerprint", boardFingerprint(*style.model)},
                                           {"style", style.state()},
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
                                           {"losses", losses},
                                           {"human", human},
                                           {"queued_action", queuedAction},
                                           {"initial_fingerprint", initialFingerprint},
                                           {"rate", rate},
                                           {"accumulator", accumulator},
                                           {"retry_wait", retryWait},
                                           {"has_decision", hasDecision},
                                           {"exploring", exploring},
                                           {"last_action", lastAction},
                                           {"last_reward", lastReward},
                                           {"q", q},
                                           {"scores", scores}});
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
                "Snapshot casse-brique invalide");
        const auto path = root / "snapshots" / name;
        const auto j = readJson(path / "breakout.json");
        require(j.at("contract") == "breakout_live_v1", "Contrat casse-brique incompatible");
        loadPersonalNetwork(*online.model, online.optimizer, path / "online",
                            j.at("online_fingerprint"), "breakout_contract",
                            BreakoutPolicy::contract);
        loadPersonalNetwork(*target.model, target.optimizer, path / "target",
                            j.at("target_fingerprint"), "breakout_contract",
                            BreakoutPolicy::contract);
        loadPersonalNetwork(*style.model, style.optimizer, path / "style",
                            j.at("style_fingerprint"), "style_contract", style.contractName());
        style.restore(j.at("style"));
        world.restore(j.at("world"));
        std::istringstream random(j.at("rng").get<std::string>());
        require(bool(random >> rng), "RNG essais casse-brique invalide");
        replay = j.at("replay").get<decltype(replay)>();
        cursor = j.at("cursor");
        require(replay.size() <= capacity && cursor < capacity &&
                    (replay.size() == capacity || cursor == replay.size()),
                "Replay casse-brique trop grand");
        totalSteps = j.at("steps");
        updates = j.at("updates");
        attempts = j.at("attempts");
        completed = j.at("completed");
        best = j.at("best");
        loss = j.at("loss");
        emaLoss = j.at("ema_loss");
        losses = j.at("losses").get<decltype(losses)>();
        human = j.at("human");
        queuedAction = j.at("queued_action");
        initialFingerprint = j.at("initial_fingerprint");
        rate = j.at("rate");
        accumulator = j.at("accumulator");
        retryWait = j.at("retry_wait");
        hasDecision = j.at("has_decision");
        exploring = j.at("exploring");
        lastAction = j.at("last_action");
        lastReward = j.at("last_reward");
        q = j.at("q").get<decltype(q)>();
        scores = j.at("scores").get<decltype(scores)>();
        require(queuedAction >= 0 && queuedAction < 3 && lastAction >= 0 && lastAction < 3 &&
                    q.size() == 3 && scores.size() == 3 && losses.size() <= 100 &&
                    std::isfinite(loss) && std::isfinite(emaLoss) && std::isfinite(rate) &&
                    rate >= 1 && rate <= 480 && std::isfinite(accumulator) && accumulator >= 0 &&
                    std::isfinite(retryWait) && retryWait >= 0 && std::isfinite(lastReward),
                "Session casse-brique invalide");
        for (const auto *values : {&q, &scores})
            for (float v : *values)
                require(std::isfinite(v), "Scores casse-brique invalides");
        for (float v : losses)
            require(std::isfinite(v), "Historique casse-brique invalide");
        paused = true;
        loaded = true;
    }
};
} // namespace arcade
