#pragma once
#include "include/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace arcade {
using json = nlohmann::json;
inline constexpr int lanes = 5, fallTicks = 10, wavesPerEpisode = 45, objectCount = 3;
inline constexpr int observationSize = lanes + 5 + objectCount * 9;
inline constexpr int actionCount = 3;
inline constexpr const char *contract = "neon_catch_v2_drift3_lives_shields_combo_obs37_lookahead3";
inline constexpr const char *actionNames[] = {"GAUCHE", "ATTENDRE", "DROITE"};
enum class Game { Catch, Rally, Chess, Go, Draughts, Snake, Pacman, Biped, Breakout, Reversi };
inline const char *contractFor(Game game) {
    if (game == Game::Catch)
        return contract;
    if (game == Game::Rally)
        return "neon_rally_v1_paddle_ball_obs37_goal15_lives3";
    if (game == Game::Snake)
        return "snake_trials_v1_grid12_obs37_relative3";
    throw std::logic_error("Les modeles de plateau sont uniquement live");
}
inline const char *gameSlug(Game game) {
    switch (game) {
    case Game::Catch:
        return "neon-catch-v2";
    case Game::Rally:
        return "neon-rally-v1";
    case Game::Chess:
        return "chess-live";
    case Game::Go:
        return "go-live";
    case Game::Draughts:
        return "draughts-live";
    case Game::Snake:
        return "snake-live";
    case Game::Pacman:
        return "pacman-live";
    case Game::Biped:
        return "biped-live";
    case Game::Breakout:
        return "breakout-live";
    case Game::Reversi:
        return "reversi-live";
    }
    return "arcade";
}
inline const char *gameTitle(Game game) {
    switch (game) {
    case Game::Catch:
        return "NEON CATCH";
    case Game::Rally:
        return "NEON RALLY";
    case Game::Chess:
        return "ÉCHECS";
    case Game::Go:
        return "GO 9 × 9";
    case Game::Draughts:
        return "DAMES 10 × 10";
    case Game::Snake:
        return "SNAKE";
    case Game::Pacman:
        return "PACMAN";
    case Game::Biped:
        return "BIPED";
    case Game::Breakout:
        return "CASSE-BRIQUE";
    case Game::Reversi:
        return "REVERSI";
    }
    return "ARCADE";
}
enum class Kind { Star, Meteor, Shield };
struct Falling {
    int column = 0, remaining = 0, velocity = 0, phase = 0;
    Kind kind = Kind::Star;
    bool active = false;
    json save() const { return {column, remaining, velocity, phase, int(kind), active}; }
    void load(const json &j) {
        column = j.at(0);
        remaining = j.at(1);
        velocity = j.at(2);
        phase = j.at(3);
        kind = Kind(j.at(4).get<int>());
        active = j.at(5);
        if (column < 0 || column >= lanes || remaining < 0 || remaining > fallTicks ||
            velocity < -1 || velocity > 1 || phase < 0 || phase >= 3 || int(kind) < 0 ||
            int(kind) > 2 || (active && remaining == 0))
            throw std::runtime_error("Objet arcade invalide");
    }
};

// Training, human play and counterfactuals share the same transition function.
// Preview transitions disable spawning; no RNG or unseen future is exposed.
struct Environment {
    Game game = Game::Catch;
    float paddle = .5f, ballX = .5f, ballY = .12f, ballVX = .025f, ballVY = .055f;
    bool ballActive = true;
    std::mt19937 rng{1};
    std::array<Falling, objectCount> objects{};
    int player = 2, health = 3, shield = 0, combo = 0, ticks = 0, cooldown = 3;
    int spawned = 0, waves = 0, stars = 0, missed = 0, hits = 0, avoided = 0, score = 0;
    int shieldsCaught = 0, shieldBlocks = 0;
    bool done = false;
    float episodeReward = 0;

    void spawn() {
        if (spawned >= wavesPerEpisode)
            return;
        auto free =
            std::find_if(objects.begin(), objects.end(), [](const auto &o) { return !o.active; });
        if (free == objects.end())
            return;
        Falling o;
        o.active = true;
        o.column = int(rng() % lanes);
        const unsigned type = rng() % 10;
        o.kind = type < 6 ? Kind::Star : (type < 9 ? Kind::Meteor : Kind::Shield);
        o.remaining = fallTicks - std::min(2, spawned / 15) - int(rng() % 2);
        o.velocity = rng() % 3 == 0 ? (rng() % 2 ? 1 : -1) : 0;
        *free = o;
        ++spawned;
        cooldown = 3;
    }
    void serve() {
        ballX = .15f + float(rng() % 7001) / 10000.f;
        ballY = .12f;
        ballVX = (rng() % 2 ? 1.f : -1.f) * (.012f + float(rng() % 2801) / 100000.f);
        ballVY = .055f;
        ballActive = true;
    }
    float landing() const {
        if (!ballActive || ballVY <= 0)
            return ballX;
        const float position = (ballX - .02f) + ballVX * std::max(0.f, (.92f - ballY) / ballVY);
        float phase = std::fmod(position, 1.92f);
        if (phase < 0)
            phase += 1.92f;
        return .02f + (phase <= .96f ? phase : 1.92f - phase);
    }
    bool completed() const {
        return game == Game::Catch ? (health > 0 && waves == wavesPerEpisode) : stars >= 15;
    }
    float stepRally(int action, bool allowServe) {
        const float target = landing(), before = std::abs(paddle - target);
        paddle = std::clamp(paddle + (action - 1) * .07f, .13f, .87f);
        player = std::clamp(int(std::round(paddle * (lanes - 1))), 0, lanes - 1);
        ++ticks;
        float reward = -.001f + (ballVY > 0 ? .03f * (before - std::abs(paddle - target)) : 0.f);
        if (ballActive) {
            ballX += ballVX;
            ballY += ballVY;
            if (ballX < .02f) {
                ballX = .04f - ballX;
                ballVX = std::abs(ballVX);
            }
            if (ballX > .98f) {
                ballX = 1.96f - ballX;
                ballVX = -std::abs(ballVX);
            }
            if (ballY < .035f) {
                ballY = .07f - ballY;
                ballVY = std::abs(ballVY);
            }
            if (ballVY > 0 && ballY >= .92f) {
                ++waves;
                if (std::abs(ballX - paddle) <= .145f) {
                    ++stars;
                    combo = std::min(5, combo + 1);
                    score += 10;
                    reward += 1;
                    const float offset = (ballX - paddle) / .145f;
                    ballY = 1.84f - ballY;
                    ballVY = -std::min(.09f, std::abs(ballVY) + .002f);
                    ballVX = std::clamp(ballVX * .4f + offset * .045f, -.075f, .075f);
                } else {
                    ++hits;
                    ++missed;
                    --health;
                    combo = 0;
                    score -= 15;
                    reward -= 2;
                    if (health > 0 && allowServe)
                        serve();
                    else
                        ballActive = false;
                }
            }
        }
        done = health <= 0 || stars >= 15 || ticks >= 800 || !ballActive;
        episodeReward += reward;
        return reward;
    }
    void reset(unsigned seed) {
        const auto selected = game;
        *this = Environment{};
        game = selected;
        rng.seed(seed);
        if (game == Game::Rally) {
            serve();
            return;
        }
        spawn();
        spawn(); // Two visible objects already demand a trade-off at the start.
    }
    std::vector<float> observe() const {
        std::vector<float> x(observationSize, 0.f);
        if (game == Game::Rally) {
            x[0] = paddle;
            x[1] = ballX;
            x[2] = ballY;
            x[3] = ballVX / .1f;
            x[4] = ballVY / .1f;
            x[5] = health / 3.f;
            x[6] = ticks / 800.f;
            x[7] = stars / 15.f;
            x[8] = ballX - paddle;
            x[9] = ballActive ? 1.f : 0.f;
            x[10] = landing();
            x[11] = ballVY > 0 ? std::min(1.f, std::max(0.f, (.92f - ballY) / ballVY) / 20.f) : 1.f;
            x[12] = landing() - paddle;
            return x;
        }
        x[player] = 1;
        x[5] = health / 3.f;
        x[6] = shield / 2.f;
        x[7] = combo / 5.f;
        x[8] = cooldown / 3.f;
        x[9] = spawned / float(wavesPerEpisode);
        for (size_t i = 0; i < objects.size(); ++i) {
            const auto &o = objects[i];
            if (!o.active)
                continue;
            const size_t b = 10 + i * 9;
            x[b] = 1;
            x[b + 1] = o.column / float(lanes - 1);
            x[b + 2] = o.remaining / float(fallTicks);
            x[b + 3] = float(o.velocity);
            x[b + 4] = o.phase / 3.f;
            x[b + 5 + int(o.kind)] = 1;
            x[b + 8] = (o.column - player) / float(lanes - 1);
        }
        return x;
    }
    float step(int action, bool allowSpawns = true) {
        if (action < 0 || action >= actionCount)
            throw std::invalid_argument("Action arcade invalide");
        if (done)
            throw std::logic_error("Partie terminee : reset requis");
        if (game == Game::Rally)
            return stepRally(action, allowSpawns);
        player = std::clamp(player + action - 1, 0, lanes - 1);
        ++ticks;
        float reward = -.002f;
        for (auto &o : objects) {
            if (!o.active)
                continue;
            if (++o.phase == 3) {
                o.phase = 0;
                if (o.column + o.velocity < 0 || o.column + o.velocity >= lanes)
                    o.velocity = -o.velocity;
                o.column += o.velocity;
            }
            if (--o.remaining > 0)
                continue;
            const bool caught = player == o.column;
            if (o.kind == Kind::Star) {
                if (caught) {
                    ++stars;
                    combo = std::min(5, combo + 1);
                    score += 10 + 2 * combo;
                    reward += 1 + .12f * combo;
                } else {
                    ++missed;
                    combo = 0;
                    reward -= .35f;
                }
            } else if (o.kind == Kind::Meteor) {
                if (!caught) {
                    ++avoided;
                    reward += .15f;
                } else if (shield > 0) {
                    --shield;
                    ++shieldBlocks;
                    reward -= .1f;
                } else {
                    ++hits;
                    health = std::max(0, health - 1);
                    combo = 0;
                    score -= 15;
                    reward -= 2.f;
                }
            } else if (caught) {
                ++shieldsCaught;
                shield = std::min(2, shield + 1);
                score += 3;
                reward += .3f;
            }
            o.active = false;
            ++waves;
        }
        cooldown = std::max(0, cooldown - 1);
        const bool clear =
            std::none_of(objects.begin(), objects.end(), [](const auto &o) { return o.active; });
        done = health == 0 || (spawned == wavesPerEpisode && clear);
        if (!done && allowSpawns && cooldown == 0)
            spawn();
        episodeReward += reward;
        return reward;
    }
    json save() const {
        std::ostringstream state;
        state << rng;
        json falling = json::array();
        for (const auto &o : objects)
            falling.push_back(o.save());
        json result = {{"rng", state.str()},
                       {"objects", falling},
                       {"player", player},
                       {"health", health},
                       {"shield", shield},
                       {"combo", combo},
                       {"ticks", ticks},
                       {"cooldown", cooldown},
                       {"spawned", spawned},
                       {"waves", waves},
                       {"stars", stars},
                       {"missed", missed},
                       {"hits", hits},
                       {"avoided", avoided},
                       {"score", score},
                       {"shields_caught", shieldsCaught},
                       {"shield_blocks", shieldBlocks},
                       {"done", done},
                       {"episode_reward", episodeReward}};
        if (game == Game::Rally)
            result["rally"] = {{"paddle", paddle}, {"ball_x", ballX}, {"ball_y", ballY},
                               {"vx", ballVX},     {"vy", ballVY},    {"active", ballActive}};
        return result;
    }
    void load(const json &j) {
        game = j.contains("rally") ? Game::Rally : Game::Catch;
        if (game == Game::Rally) {
            const auto &r = j.at("rally");
            paddle = r.at("paddle");
            ballX = r.at("ball_x");
            ballY = r.at("ball_y");
            ballVX = r.at("vx");
            ballVY = r.at("vy");
            ballActive = r.at("active");
            if (!std::isfinite(paddle + ballX + ballY + ballVX + ballVY) || paddle < .13f ||
                paddle > .87f || ballX < 0 || ballX > 1 || ballY < 0 || ballY > 1.1f ||
                std::abs(ballVX) > .1f || std::abs(ballVY) > .1f)
                throw std::runtime_error("Etat Rally invalide");
        }
        std::istringstream state(j.at("rng").get<std::string>());
        if (!(state >> rng))
            throw std::runtime_error("Etat aleatoire arcade invalide");
        if (j.at("objects").size() != objectCount)
            throw std::runtime_error("Nombre d'objets incompatible");
        for (size_t i = 0; i < objects.size(); ++i)
            objects[i].load(j.at("objects").at(i));
        player = j.at("player");
        health = j.at("health");
        shield = j.at("shield");
        combo = j.at("combo");
        ticks = j.at("ticks");
        cooldown = j.at("cooldown");
        spawned = j.at("spawned");
        waves = j.at("waves");
        stars = j.at("stars");
        missed = j.at("missed");
        hits = j.at("hits");
        avoided = j.at("avoided");
        score = j.at("score");
        shieldsCaught = j.at("shields_caught");
        shieldBlocks = j.at("shield_blocks");
        done = j.at("done");
        episodeReward = j.at("episode_reward");
        if (player < 0 || player >= lanes || health < 0 || health > 3 || shield < 0 || shield > 2 ||
            combo < 0 || combo > 5 || cooldown < 0 || cooldown > 3 || waves < 0 ||
            (game == Game::Catch && (spawned < waves || spawned > wavesPerEpisode)) ||
            !std::isfinite(episodeReward))
            throw std::runtime_error("Etat du jeu incompatible");
    }
};
} // namespace arcade
