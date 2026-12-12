#pragma once
#include "pacman.hpp"
namespace arcade {
inline void pacmanTests() {
    PacmanWorld w;
    w.reset(42);
    for (int y = 0; y < 15; ++y)
        require(std::strlen(PacmanWorld::maze[y]) == 15, "Largeur du labyrinthe Pacman incorrecte");
    const auto distances = PacmanWorld::distances(w.player);
    for (int p = 0; p < PacmanWorld::cells; ++p)
        if (!PacmanWorld::wall(p))
            require(distances[p] < PacmanWorld::cells, "Couloir Pacman inaccessible");
    w.player = 16;
    w.step(2);
    require(w.player == 16 && !w.done, "Pacman traverse un mur");
    w.reset(42);
    w.player = 17;
    w.ghosts[0] = 16;
    const int remaining = w.remaining;
    require(w.step(2) > 0 && w.score == 250 && w.power == 30 && w.remaining == remaining - 1 &&
                w.rest[0] == 4,
            "Super-pastille ou capture fantome incorrecte");
    w.reset(42);
    w.player = 17;
    w.ghosts[0] = 18;
    w.step(0);
    require(w.lives == 2 && w.player == 172 && !w.done, "Collision Pacman ne retire pas une vie");
    w.player = 17;
    w.ghosts[0] = 18;
    w.lives = 1;
    w.step(0);
    require(w.done && !w.won && w.lives == 0, "Defaite Pacman absente");
    w.reset(42);
    w.pellets.fill(0);
    w.pellets[173] = 1;
    w.remaining = 1;
    w.step(0);
    require(w.done && w.won && w.remaining == 0, "Victoire Pacman absente");
    w.reset(42);
    w.player = 16;
    w.idle = 179;
    w.pellets[16] = 0;
    w.step(2);
    require(w.done && !w.won, "Essai Pacman sans progression non borne");
    w.reset(42);
    PacmanWorld restored;
    restored.restore(w.state());
    for (int i = 0; i < 80 && !w.done; ++i)
        require(w.step(i % 4) == restored.step(i % 4) && w.state() == restored.state(),
                "Fantomes Pacman non deterministes");
    PacmanSession trial(923);
    const auto initial = trial.online.fingerprint();
    const auto before = trial.world.state();
    trial.preview();
    require(trial.world.state() == before && trial.online.fingerprint() == initial &&
                trial.nodes == 84,
            "Projection Pacman modifie le jeu ou reseau");
    trial.advance(10);
    require(trial.totalSteps == 0 && trial.updates == 0, "Pacman apprend en pause");
    for (int i = 0; i < 96; ++i) {
        if (trial.world.done)
            trial.retry();
        trial.step();
    }
    require(trial.updates > 0 && trial.online.fingerprint() != initial,
            "Pas de vrai gradient Pacman");
    const auto learned = trial.online.fingerprint();
    trial.retry();
    require(trial.online.fingerprint() == learned, "Nouvel essai efface le modele Pacman");
    const auto root = fs::temp_directory_path() /
                      ("mimir-pacman-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(path, e);
        }
    } cleanup{root};
    trial.save(root);
    PacmanSession resumed(924);
    resumed.load(root);
    require(resumed.loaded && resumed.paused && resumed.world.state() == trial.world.state() &&
                resumed.online.fingerprint() == learned,
            "Reprise Pacman perdue");
    for (int i = 0; i < 12; ++i) {
        if (trial.world.done) {
            trial.retry();
            resumed.retry();
        }
        trial.step();
        resumed.step();
    }
    require(trial.world.state() == resumed.world.state() &&
                trial.online.fingerprint() == resumed.online.fingerprint() &&
                trial.rng == resumed.rng,
            "Reprise Pacman RNG/replay/Adam non exacte");
    PacmanSession human(925);
    human.human = true;
    human.queuedDirection = 0;
    human.step();
    require(human.world.player == 173 && human.totalSteps == 1, "Commande humaine Pacman ignoree");
    std::cout
        << "PACMAN_TEST_OK connected_maze walls pellets power ghosts lives victory bounded_trials frozen_projection native_gradients retries exact_RNG_replay_Adam_resume human_controls\n";
}
} // namespace arcade
