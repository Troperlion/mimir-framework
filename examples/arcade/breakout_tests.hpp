#pragma once
#include "breakout.hpp"

namespace arcade {
inline void breakoutTests() {
    BreakoutWorld w;
    w.reset(42);
    require(w.remaining == 50 && w.lives == 3 && !w.done && w.observe().size() == 62,
            "Depart casse-brique invalide");
    w.paddle = BreakoutWorld::paddleHalf + .001f;
    w.step(0);
    require(w.paddle == BreakoutWorld::paddleHalf, "Raquette sort du bord gauche");
    w.paddle = 1 - BreakoutWorld::paddleHalf - .001f;
    w.step(2);
    require(w.paddle == 1 - BreakoutWorld::paddleHalf, "Raquette sort du bord droit");

    w.reset(42);
    w.ballX = BreakoutWorld::radius + .001f;
    w.ballY = .6f;
    w.ballVX = -.03f;
    w.ballVY = 0;
    w.step(1);
    require(w.ballVX > 0 && w.ballX >= BreakoutWorld::radius, "Rebond mur gauche absent");
    w.reset(42);
    w.ballX = 1 - BreakoutWorld::radius - .001f;
    w.ballY = .6f;
    w.ballVX = .03f;
    w.ballVY = 0;
    w.step(1);
    require(w.ballVX < 0 && w.ballX <= 1 - BreakoutWorld::radius, "Rebond mur droit absent");
    w.reset(42);
    w.ballX = .5f;
    w.ballY = BreakoutWorld::radius + .001f;
    w.ballVX = 0;
    w.ballVY = -.03f;
    w.step(1);
    require(w.ballVY > 0 && w.ballY >= BreakoutWorld::radius, "Rebond plafond absent");
    w.reset(42);
    w.ballX = w.ballY = BreakoutWorld::radius + .001f;
    w.ballVX = w.ballVY = -.04f;
    w.step(1);
    require(w.ballVX > 0 && w.ballVY > 0, "Double rebond au coin incorrect");

    w.reset(42);
    w.ballX = w.paddle;
    w.ballY = BreakoutWorld::paddleY - BreakoutWorld::radius - .002f;
    w.ballVX = 0;
    w.ballVY = .02f;
    require(w.step(1) > .11f && w.ballVY < 0 && w.returns == 1 &&
                w.ballY < BreakoutWorld::paddleY - BreakoutWorld::radius,
            "Rebond raquette absent");
    for (int lives = 2; lives >= 0; --lives) {
        w.paddle = .1f;
        w.ballX = .8f;
        w.ballY = 1.02f;
        w.ballVX = 0;
        w.ballVY = .02f;
        require(w.step(1) < -1.9f && w.lives == lives && w.done == (lives == 0),
                "Vie casse-brique non retiree");
    }
    require(!w.won && !w.reason.empty(), "Defaite casse-brique absente");

    constexpr int brick = 44;
    w.reset(42);
    w.ballX = BreakoutWorld::brickX(brick) + BreakoutWorld::brickWidth / 2;
    w.ballY =
        BreakoutWorld::brickY(brick) + BreakoutWorld::brickHeight + BreakoutWorld::radius + .01f;
    w.ballVX = 0;
    w.ballVY = -.06f;
    require(w.step(1) > .39f && !w.bricks[brick] && w.remaining == 49 && w.score == 10 &&
                w.ballVY > 0,
            "Collision brique ou score incorrect");
    w.step(1);
    require(w.remaining == 49 && w.hits == 1, "Meme brique detruite plusieurs fois");
    w.reset(42);
    w.ballX = BreakoutWorld::brickX(brick) + BreakoutWorld::brickWidth / 2;
    w.ballY = .75f;
    w.ballVX = 0;
    w.ballVY = -.6f;
    w.step(1);
    require(!w.bricks[brick] && w.remaining == 49 && w.ballVY > 0,
            "Balle rapide traverse les briques");

    auto isolated = [&]() {
        w.reset(42);
        w.bricks.fill(0);
        w.bricks[brick] = w.bricks[49] = 1;
        w.remaining = 2;
    };
    isolated();
    w.ballX = BreakoutWorld::brickX(brick) - BreakoutWorld::radius - .015f;
    w.ballY = BreakoutWorld::brickY(brick) + BreakoutWorld::brickHeight / 2;
    w.ballVX = .06f;
    w.ballVY = 0;
    w.step(1);
    require(!w.bricks[brick] && w.bricks[49] && w.ballVX < 0 && w.remaining == 1,
            "Rebond lateral brique incorrect");
    isolated();
    w.ballX = BreakoutWorld::brickX(brick) - .03f;
    w.ballY = BreakoutWorld::brickY(brick) - .03f;
    w.ballVX = w.ballVY = .04f;
    w.step(1);
    require(!w.bricks[brick] && w.ballVX < 0 && w.ballVY < 0 &&
                std::abs(w.ballVX - w.ballVY) < 1e-6f,
            "Rebond arrondi coin de brique incorrect");
    isolated();
    w.bricks[49] = 0;
    w.remaining = 1;
    w.ballX = BreakoutWorld::brickX(brick) + BreakoutWorld::brickWidth / 2;
    w.ballY =
        BreakoutWorld::brickY(brick) + BreakoutWorld::brickHeight + BreakoutWorld::radius + .01f;
    w.ballVX = 0;
    w.ballVY = -.06f;
    require(w.step(1) > 5 && w.won && w.done && w.remaining == 0, "Victoire casse-brique absente");
    w.reset(42);
    w.idle = 5999;
    w.ballX = .5f;
    w.ballY = .6f;
    w.ballVX = 0;
    w.ballVY = .001f;
    w.step(1);
    require(w.done && !w.won, "Essai casse-brique sans progression non borne");
    w.reset(42);
    w.steps = BreakoutWorld::maxSteps - 1;
    w.step(1);
    require(w.done && !w.won, "Duree casse-brique non bornee");
    w.reset(42);
    for (int i = 0; i < 70; ++i)
        w.step(i % 3);
    BreakoutWorld restored;
    restored.restore(w.state());
    for (int i = 0; i < 100 && !w.done; ++i) {
        const int action = (i * 17) % 3;
        require(w.step(action) == restored.step(action) && w.state() == restored.state(),
                "Reprise physique/RNG casse-brique non exacte");
    }
    auto bad = w.state();
    bad["remaining"] = 99;
    bool rejected = false;
    try {
        restored.restore(bad);
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Etat de briques incoherent accepte");

    BreakoutSession trial(137);
    const auto initial = trial.online.fingerprint();
    const auto paused = trial.world.state();
    trial.preview();
    trial.advance(10);
    require(trial.totalSteps == 0 && trial.updates == 0 && trial.world.state() == paused &&
                trial.online.fingerprint() == initial,
            "Casse-brique apprend ou avance en pause");
    for (int i = 0; i < 420; ++i) {
        if (trial.world.done)
            trial.retry();
        trial.step();
    }
    require(trial.updates > 0 && trial.online.fingerprint() != initial &&
                trial.style.observations == 0,
            "Pas de vrais gradients casse-brique ou faux choix humains");
    trial.world.lives = 1;
    trial.world.ballX = .9f;
    trial.world.ballY = 1.02f;
    trial.world.ballVX = 0;
    trial.world.ballVY = .02f;
    trial.step();
    require(trial.world.done && trial.completed > 0, "Essai casse-brique ne termine pas");
    const auto learned = trial.online.fingerprint();
    const auto replaySize = trial.replay.size();
    const auto attempts = trial.attempts;
    trial.paused = false;
    trial.advance(.7f);
    trial.paused = true;
    require(!trial.world.done && trial.attempts == attempts + 1 &&
                trial.online.fingerprint() == learned && trial.replay.size() == replaySize,
            "Retry automatique oublie l'apprentissage");

    const auto root = fs::temp_directory_path() /
                      ("mimir-breakout-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    trial.save(root);
    BreakoutSession resumed(138);
    resumed.load(root);
    require(resumed.loaded && resumed.paused && resumed.world.state() == trial.world.state() &&
                resumed.online.fingerprint() == trial.online.fingerprint() &&
                resumed.target.fingerprint() == trial.target.fingerprint() &&
                resumed.replay.size() == trial.replay.size(),
            "Reprise casse-brique perdue");
    for (int i = 0; i < 48; ++i) {
        if (trial.world.done) {
            trial.retry();
            resumed.retry();
        }
        trial.step();
        resumed.step();
    }
    require(trial.world.state() == resumed.world.state() &&
                trial.online.fingerprint() == resumed.online.fingerprint() &&
                trial.target.fingerprint() == resumed.target.fingerprint() &&
                trial.rng == resumed.rng && trial.updates == resumed.updates &&
                trial.loss == resumed.loss,
            "Reprise RNG/replay/Adam/target casse-brique non exacte");

    BreakoutSession human(139);
    human.human = true;
    human.queuedAction = 0;
    const float paddle = human.world.paddle;
    human.step();
    require(human.world.paddle < paddle && human.style.observations == 1 && human.lastAction == 0,
            "Commande humaine casse-brique ignoree");
    human.human = false;
    human.step();
    require(human.style.observations == 1, "Essai IA contamine les observations humaines");
    std::cout
        << "BREAKOUT_TEST_OK walls paddle circle_corners swept_bricks no_tunneling lives score victory bounded_trials paused_fresh native_gradients retries_keep_weights exact_RNG_replay_Adam_target_resume human_only\n";
}
} // namespace arcade
