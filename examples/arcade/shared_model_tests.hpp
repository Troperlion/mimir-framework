#pragma once
#include "shared_model.hpp"
#include "arcade_rival.hpp"
#include "snake.hpp"
#include "pacman.hpp"
#include "locomotion.hpp"
#include "breakout.hpp"
#include "board_learning.hpp"

namespace arcade {
inline void sharedModelTests() {
    // Legacy standalone tests run first. Restore their mode even if an
    // assertion fails so a failed shared-model test cannot leak global state.
    struct RestoreMode {
        std::shared_ptr<SharedArcadeModel> previous;
        ~RestoreMode() { sharedArcade = std::move(previous); }
    } restore{sharedArcade};
    sharedArcade = std::make_shared<SharedArcadeModel>(5301);
    const auto common = sharedArcade;
    auto aliases = [&](const auto &owner) {
        require(owner.model.get() == common->model.get(),
                "Un jeu possede encore ses propres poids");
        require(&owner.optimizer == &common->optimizer,
                "Un jeu possede encore son propre optimiseur");
    };
    Trainer catcher(5302, Game::Catch), rally(5303, Game::Rally);
    ArcadeRival catchRival(Game::Catch, 5304), rallyRival(Game::Rally, 5305);
    aliases(catcher.online);
    aliases(catcher.target);
    aliases(rally.online);
    aliases(rally.target);
    aliases(catchRival.learner.online);
    aliases(catchRival.learner.target);
    aliases(catchRival.style);
    aliases(rallyRival.learner.online);
    aliases(rallyRival.learner.target);
    aliases(rallyRival.style);
    SnakeSession snake(5306);
    PacmanSession pacman(5307);
    LocomotionSession walker(Morphology::Biped, 5308);
    BreakoutSession breakout(5309);
    aliases(snake.online);
    aliases(snake.target);
    aliases(snake.style);
    aliases(pacman.online);
    aliases(pacman.target);
    aliases(walker.online);
    aliases(walker.target);
    aliases(breakout.online);
    aliases(breakout.target);
    aliases(breakout.style);
    const std::array<Game, 4> boardGames = {Game::Chess, Game::Go, Game::Draughts, Game::Reversi};
    std::array<std::unique_ptr<BoardSession>, 4> boards;
    for (size_t i = 0; i < boards.size(); ++i) {
        boards[i] = std::make_unique<BoardSession>(boardGames[i], 5310 + unsigned(i));
        aliases(boards[i]->network);
        aliases(boards[i]->opponent);
        aliases(*boards[i]->style);
    }
    require(common->updates == 0 && common->optimizer.step == 0,
            "Creation d'un jeu entraine ou reinitialise le modele commun");

    auto trains = [&](Game game, auto &&learn) {
        const auto weights = common->fingerprint(), updates = common->updates,
                   gameUpdates = common->perGameUpdates[size_t(game)];
        const auto optimizerStep = common->optimizer.step;
        learn();
        require(common->fingerprint() != weights && common->updates > updates &&
                    common->optimizer.step > optimizerStep,
                "Le jeu ne modifie pas les poids et Adam communs");
        require(common->perGameUpdates[size_t(game)] > gameUpdates,
                "Apprentissage commun attribue au mauvais jeu");
    };
    auto fillArcade = [&](Trainer &trainer) {
        for (int i = 0; i < 64; ++i) {
            if (trainer.env.done)
                trainer.env.reset(5400 + unsigned(i));
            auto before = trainer.env.observe();
            int action = i % 3;
            const float reward = trainer.env.step(action);
            trainer.replay.push_back(
                {std::move(before), trainer.env.observe(), action, reward, trainer.env.done});
        }
    };
    fillArcade(catcher);
    fillArcade(rally);
    const auto rallyObservation = rally.env.observe(),
               beforeCatch = rally.online.forward(rallyObservation);
    trains(Game::Catch, [&]() { catcher.learn(); });
    require(rally.online.forward(rallyObservation) != beforeCatch,
            "Apprendre Catch ne change pas les predictions de Rally");
    trains(Game::Rally, [&]() { rally.learn(); });
    for (int i = 0; i < 64; ++i) {
        if (snake.world.done)
            snake.world.reset(5500 + unsigned(i));
        auto before = snake.world.observe();
        int action = i % 3;
        float reward = snake.world.step(action);
        snake.replay.push_back(
            {std::move(before), snake.world.observe(), action, reward, snake.world.done});
    }
    trains(Game::Snake, [&]() { snake.learn(); });
    for (size_t i = 0; i < boards.size(); ++i)
        trains(boardGames[i], [&]() { boards[i]->step(); });
    for (int i = 0; i < 32; ++i) {
        if (pacman.world.done)
            pacman.world.reset(5600 + unsigned(i));
        auto before = pacman.world.observe();
        int action = i % 4;
        float reward = pacman.world.step(action);
        pacman.replay.push_back(
            {std::move(before), pacman.world.observe(), action, reward, pacman.world.done});
    }
    trains(Game::Pacman, [&]() { pacman.learn(); });
    for (int i = 0; i < 32; ++i) {
        if (walker.world.done)
            walker.world.reset(5700 + unsigned(i));
        auto before = walker.world.observe();
        int action = i % walker.world.validActions();
        float reward = walker.world.step(action);
        walker.replay.push_back(
            {std::move(before), walker.world.observe(), action, reward, walker.world.done});
    }
    trains(Game::Biped, [&]() { walker.learn(); });
    for (int i = 0; i < 32; ++i) {
        if (breakout.world.done)
            breakout.world.reset(5800 + unsigned(i));
        auto before = breakout.world.observe();
        int action = i % 3;
        float reward = breakout.world.step(action);
        breakout.replay.push_back(
            {std::move(before), breakout.world.observe(), action, reward, breakout.world.done});
    }
    trains(Game::Breakout, [&]() { breakout.learn(); });
    // Human choice learning uses the same trunk and optimizer too.
    trains(Game::Catch,
           [&]() { catchRival.style.observeChoices({PlayerStyle::packArcade(catcher.env), 1}); });
    for (uint64_t updates : common->perGameUpdates)
        require(updates > 0, "Un des dix jeux n'entraine pas le modele commun");
    // Games are created lazily when selected. Opening another game or another
    // skeleton must keep the learning already accumulated elsewhere.
    const auto learnedWeights = common->fingerprint(), learnedUpdates = common->updates;
    const auto learnedOptimizerStep = common->optimizer.step;
    for (int morphology = 0; morphology < 7; ++morphology) {
        LocomotionSession added(Morphology(morphology), 5900 + unsigned(morphology));
        aliases(added.online);
        aliases(added.target);
    }
    SnakeSession addedSnake(5910);
    aliases(addedSnake.online);
    aliases(addedSnake.target);
    aliases(addedSnake.style);
    BoardSession addedBoard(Game::Reversi, 5911);
    aliases(addedBoard.network);
    aliases(addedBoard.opponent);
    aliases(*addedBoard.style);
    require(common->fingerprint() == learnedWeights && common->updates == learnedUpdates &&
                common->optimizer.step == learnedOptimizerStep,
            "Ouvrir un autre jeu ou squelette efface l'apprentissage commun");

    const auto root = fs::temp_directory_path() /
                      ("mimir-shared-arcade-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(path, e);
        }
    } cleanup{root};
    const auto savedWeights = common->fingerprint(), savedUpdates = common->updates;
    const auto savedPerGame = common->perGameUpdates;
    const auto savedOptimizerStep = common->optimizer.step;
    common->save(root);
    const auto fixed = LiveValue::encode(Board(Game::Chess));
    boards[0]->network.learn(fixed, {.35f});
    const auto expectedWeights = common->fingerprint(), expectedUpdates = common->updates;
    const auto expectedOptimizerStep = common->optimizer.step;
    common->load(root);
    require(common->fingerprint() == savedWeights && common->updates == savedUpdates &&
                common->optimizer.step == savedOptimizerStep &&
                common->perGameUpdates == savedPerGame,
            "Reprise du modele commun ou d'Adam inexacte");
    aliases(catcher.online);
    aliases(snake.online);
    aliases(walker.online);
    aliases(boards[0]->network);
    boards[0]->network.learn(fixed, {.35f});
    require(common->fingerprint() == expectedWeights && common->updates == expectedUpdates &&
                common->optimizer.step == expectedOptimizerStep,
            "Continuation Adam commune non deterministe");
    std::cout
        << "SHARED_ARCADE_TEST_OK ten_games same_model same_optimizer targets_and_styles_shared per_game_real_gradients cross_game_predictions exact_checkpoint_adam_resume\n";
}
} // namespace arcade
