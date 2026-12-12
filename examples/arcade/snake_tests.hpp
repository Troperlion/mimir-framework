#pragma once
#include "snake.hpp"
namespace arcade {
inline void snakeTests() {
    SnakeWorld w;
    w.reset(42);
    w.food = w.neighbor(0);
    const auto length = w.body.size();
    require(w.step(1) == 5 && w.score == 1 && w.body.size() == length + 1,
            "Croissance Snake incorrecte");
    require(std::find(w.body.begin(), w.body.end(), w.food) == w.body.end(), "Pomme dans le corps");
    w.body = {83, 82, 81};
    w.direction = 0;
    w.done = false;
    w.food = 0;
    require(w.step(1) == -5 && w.done, "Mur Snake non detecte");
    w.reset(4);
    w.body = {26, 27, 39, 38};
    w.direction = 2;
    w.food = 0;
    require(w.step(0) > -5 && !w.done && w.body.front() == 38, "La queue ne peut pas se liberer");
    w.reset(4);
    w.body = {26, 27, 39, 38};
    w.direction = 3;
    w.food = 0;
    require(w.step(2) == -5 && w.done, "Collision corps non detectee");
    w.reset(4);
    w.food = 0;
    w.hungry = 79;
    require(w.step(1) == -2 && w.done, "Boucle Snake non bornee");
    w.reset(4);
    w.body.clear();
    for (int y = 0; y < 12; ++y)
        for (int k = 0; k < 12; ++k) {
            int x = y % 2 ? 11 - k : k;
            int p = y * 12 + x;
            if (p)
                w.body.push_back(p);
        }
    w.direction = 2;
    w.food = 0;
    require(w.step(1) == 10 && w.won && w.body.size() == 144, "Victoire Snake incorrecte");
    SnakeSession planner(83);
    for (auto &layer : planner.online.model->getMutableLayers())
        if (layer.getWeightsSize())
            std::fill_n(layer.getWeights(), layer.getWeightsSize(), 0.f);
    planner.world.body = {82, 81, 80};
    planner.world.direction = 0;
    planner.world.food = 0;
    const auto snapshot = planner.world.state();
    const auto weights = planner.online.fingerprint();
    planner.preview();
    require(planner.world.state() == snapshot && planner.online.fingerprint() == weights,
            "Projection Snake modifie le jeu ou apprend");
    require(planner.reflection.nodes > 3 && planner.scores[1] < planner.scores[0],
            "Snake ne prevoit pas le mur au deuxieme coup");
    planner.world.rng.seed(987);
    planner.preview();
    const auto forecast = planner.scores;
    planner.world.rng.seed(23);
    planner.preview();
    require(planner.scores == forecast, "Projection lit la future pomme");
    planner.world.food = planner.world.neighbor(0);
    auto projected = planner.world;
    const auto randomBefore = projected.rng;
    projected.step(1, false);
    require(projected.food == -1 && projected.rng == randomBefore,
            "Projection genere une future pomme");
    SnakeSession trial(84);
    const auto initial = trial.online.fingerprint();
    trial.advance(10);
    require(trial.totalSteps == 0 && trial.updates == 0, "Snake apprend en pause");
    for (int i = 0; i < 500; ++i) {
        if (trial.world.done) {
            auto weights = trial.online.fingerprint();
            trial.retry();
            require(weights == trial.online.fingerprint(), "Retry efface les poids");
        }
        trial.step();
    }
    require(trial.completed > 1 && trial.attempts > 1 && trial.updates > 0 &&
                trial.online.fingerprint() != initial,
            "Pas de vrais essais/gradients Snake");
    require(trial.style.observations == 0, "L'IA est etiquetee humaine");
    const auto root = fs::temp_directory_path() /
                      ("mimir-snake-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    trial.save(root);
    SnakeSession resumed(92);
    resumed.load(root);
    require(resumed.world.state() == trial.world.state() &&
                resumed.online.fingerprint() == trial.online.fingerprint(),
            "Reprise Snake perdue");
    for (int i = 0; i < 32; ++i) {
        if (trial.world.done) {
            trial.retry();
            resumed.retry();
        }
        trial.step();
        resumed.step();
    }
    require(trial.world.state() == resumed.world.state() &&
                trial.online.fingerprint() == resumed.online.fingerprint(),
            "Reprise RNG/Adam/replay non deterministe");
    SnakeSession human(91);
    human.human = true;
    human.world.food = human.world.neighbor(0);
    human.step();
    human.world.body = {83, 82, 81};
    human.world.direction = 0;
    human.world.food = 0;
    human.queuedDirection = 0;
    human.step();
    require(human.style.observations == 2 && human.humanBest == 1, "Snake n'apprend pas du joueur");
    human.human = false;
    human.retry();
    human.world.body = {83, 82, 81};
    human.world.direction = 0;
    human.world.food = 0;
    for (int i = 0; i < 300 && !human.world.done; ++i)
        human.step();
    require(human.style.observations == 2, "Essai IA contamine les choix humains");
    std::cout
        << "SNAKE_TEST_OK growth walls body vacating_tail starvation full_grid fresh_weights retries_keep_weights live_gradients exact_replay_rng_Adam_resume human_only\n";
}
} // namespace arcade
