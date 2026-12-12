#pragma once
#include "board_learning.hpp"

namespace arcade {
inline void boardSelfplayTests() {
    const auto root = fs::temp_directory_path() /
                      ("mimir-board-selfplay-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    for (Game game : {Game::Chess, Game::Go, Game::Draughts, Game::Reversi}) {
        BoardSession duel(game, 123);
        require(duel.network.model.get() != duel.opponent.model.get() &&
                    duel.network.fingerprint() == duel.opponent.fingerprint(),
                "Les IA ne sont pas des copies indépendantes identiques");
        const auto &a = duel.network.model->getLayers();
        const auto &b = duel.opponent.model->getLayers();
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].getWeightsSize())
                require(a[i].getWeights() != b[i].getWeights(), "Les IA partagent leurs poids");
        const auto initial = duel.network.fingerprint();
        const auto position = duel.boardState();
        duel.advance(20);
        require(duel.boardState() == position && duel.totalUpdates() == 0,
                "Auto-jeu avance en pause");
        // Passing a candidate by reference is safe even when the first move
        // prepares the second model and refreshes the candidate container.
        duel.move(duel.candidates.front().move);
        require(duel.network.updates == 1 && duel.opponent.updates == 0 &&
                    duel.network.fingerprint() != initial && duel.opponent.fingerprint() == initial,
                "Le premier coup entraîne le mauvais réseau");
        const auto first = duel.network.fingerprint();
        duel.step();
        require(duel.network.updates == 1 && duel.opponent.updates == 1 &&
                    duel.network.fingerprint() == first && duel.opponent.fingerprint() != initial,
                "Le second coup ne possède pas son propre optimiseur");
        require(duel.style->observations == 0 && duel.network.optimizer.step == 1 &&
                    duel.opponent.optimizer.step == 1,
                "Auto-jeu pollue les exemples humains ou Adam");
        const auto pureA = duel.network.fingerprint(), pureB = duel.opponent.fingerprint();
        duel.refresh();
        require(duel.network.fingerprint() == pureA && duel.opponent.fingerprint() == pureB,
                "La réflexion entraîne les IA");

        // The TD target uses the opponent's critic, not the actor's current
        // estimate. Choose a legal nonterminal move and compare before update.
        const auto move = duel.candidates.front().move;
        const auto before = duel.board;
        const auto next = before.after(move);
        require(!next.done, "Fixture TD terminale inattendue");
        const float reward = .025f * (next.material(before.side) - before.material(before.side));
        const float expected = std::clamp(
            reward - .99f * duel.agentForSide(next.side).predict(LiveValue::encode(next))[0], -1.f,
            1.f);
        duel.move(move);
        require(duel.lastLearner == 0 && duel.lastTarget == expected,
                "La cible TD n'utilise pas le critique adverse");

        const auto folder = root / gameSlug(game);
        duel.savePlayer(folder);
        BoardSession loaded(game, 991);
        loaded.loadPlayer(folder);
        require(loaded.paused && loaded.restoredPlayer &&
                    loaded.boardState() == duel.boardState() &&
                    loaded.network.fingerprint() == duel.network.fingerprint() &&
                    loaded.opponent.fingerprint() == duel.opponent.fingerprint() &&
                    loaded.primarySide == duel.primarySide &&
                    loaded.trajectoryAgents == duel.trajectoryAgents,
                "Reprise des deux IA/plateau inexacte");
        for (int i = 0; i < 4; ++i) {
            duel.step();
            loaded.step();
        }
        require(loaded.boardState() == duel.boardState() &&
                    loaded.network.fingerprint() == duel.network.fingerprint() &&
                    loaded.opponent.fingerprint() == duel.opponent.fingerprint() &&
                    loaded.rng == duel.rng && loaded.opponentRng == duel.opponentRng &&
                    loaded.network.optimizer.step == duel.network.optimizer.step &&
                    loaded.opponent.optimizer.step == duel.opponent.optimizer.step &&
                    loaded.network.loss == duel.network.loss &&
                    loaded.opponent.loss == duel.opponent.loss,
                "Reprise RNG et deux Adam non déterministe");

        BoardSession human(game, 125);
        human.human = true;
        const auto sleeping = human.opponent.fingerprint();
        human.move(human.candidates.front().move, false, true);
        require(human.style->observations == 1 && human.opponent.fingerprint() == sleeping &&
                    human.opponent.updates == 0,
                "Le mode humain entraîne la seconde IA");
        const auto trainedHumanA = human.network.fingerprint();
        human.human = false;
        human.prepareSelfplay();
        require(human.opponent.fingerprint() == trainedHumanA && human.opponent.optimizer.step == 0,
                "La seconde IA ne copie pas le modèle humain actuel au premier auto-jeu");
        human.refresh();
        human.step();
        const auto trainedB = human.opponent.fingerprint();
        require(human.style->observations == 1 && human.opponent.updates == 1,
                "Une décision auto est attribuée au joueur humain");
        human.human = true;
        human.refresh();
        human.step();
        human.human = false;
        human.prepareSelfplay();
        require(human.opponent.fingerprint() == trainedB && human.opponent.updates == 1,
                "Tab a réinitialisé l'IA déjà entraînée");

        // A v1 profile contains just A and the human choice model. Preserve
        // both exactly and initialize an independent B from the loaded A.
        const auto legacy = root / (std::string(gameSlug(game)) + "-legacy"),
                   generation = legacy / "snapshots/generation_1";
        savePersonalNetwork(*human.network.model, human.network.optimizer, generation / "value");
        savePersonalNetwork(*human.style->model, human.style->optimizer, generation / "style");
        writeJson(generation / "profile.json",
                  {{"contract", human.profileContract(1)},
                   {"style", human.style->state()},
                   {"style_fingerprint", boardFingerprint(*human.style->model)},
                   {"value_fingerprint", human.network.fingerprint()},
                   {"initial_fingerprint", human.network.initialFingerprint},
                   {"value_updates", human.network.updates},
                   {"value_samples", human.network.samples},
                   {"value_loss", human.network.loss},
                   {"value_ema_loss", human.network.emaLoss},
                   {"moves", human.totalMoves},
                   {"episodes", human.episodes}});
        writeJson(legacy / "latest.json", {{"snapshot", "generation_1"}});
        BoardSession migrated(game, 992);
        migrated.loadPlayer(legacy);
        require(migrated.network.fingerprint() == human.network.fingerprint() &&
                    migrated.opponent.fingerprint() == human.network.fingerprint() &&
                    migrated.network.optimizer.step == human.network.optimizer.step &&
                    migrated.opponent.optimizer.step == 0 &&
                    migrated.style->observations == human.style->observations,
                "Migration du profil à un seul réseau incorrecte");
    }
    BoardMove pass;
    pass.pass = true;
    BoardSession go(Game::Go, 128);
    LiveValue expectedA(Game::Go, 128), expectedB(Game::Go, 128);
    const auto firstBoard = go.board, secondBoard = firstBoard.after(pass);
    const auto firstInput = LiveValue::encode(firstBoard),
               secondInput = LiveValue::encode(secondBoard);
    expectedA.learn(firstInput, {-.99f * expectedB.predict(secondInput)[0]});
    expectedB.learn(secondInput, {1.f});
    expectedA.learn(firstInput, {-1.f});
    expectedB.learn(secondInput, {1.f});
    go.move(pass);
    go.move(pass);
    require(go.network.fingerprint() == expectedA.fingerprint() &&
                go.opponent.fingerprint() == expectedB.fingerprint(),
            "Les cibles terminales gagnant/perdant sont incorrectes");
    require(go.board.done && go.board.winner == -1 && go.network.updates == 2 &&
                go.opponent.updates == 2 && go.network.samples == 2 && go.opponent.samples == 2 &&
                go.selfplayGames == 1 && go.selfplayWins[1] == 1 && go.selfplayWins[0] == 0,
            "Issue finale du Go non distribuée aux deux IA");
    const auto a = go.network.fingerprint(), b = go.opponent.fingerprint();
    go.newGame();
    require(go.primarySide == -1 && go.actorIndex() == 1 && go.network.fingerprint() == a &&
                go.opponent.fingerprint() == b,
            "Les couleurs ne changent pas après la partie");
    go.move(pass);
    go.move(pass);
    require(go.selfplayGames == 2 && go.selfplayWins[0] == 1 && go.selfplayWins[1] == 1,
            "Le score des IA est confondu avec la couleur");
    // End a game in human mode after B has played: its earlier positions
    // still belong to B even though the current mode uses A for both colors.
    BoardSession mixed(Game::Go, 129);
    BoardMove stone;
    for (const auto &candidate : mixed.candidates)
        if (!candidate.move.pass) {
            stone = candidate.move;
            break;
        }
    mixed.move(stone);
    mixed.move(pass);
    const auto beforeTerminalB = mixed.opponent.fingerprint();
    mixed.human = true;
    mixed.refresh();
    mixed.move(pass, false, true);
    require(mixed.board.done && mixed.trajectoryAgents == std::vector<int>({0, 1, 0}) &&
                mixed.network.updates == 3 && mixed.network.samples == 4 &&
                mixed.opponent.updates == 2 && mixed.opponent.samples == 2 &&
                mixed.opponent.fingerprint() != beforeTerminalB && mixed.style->observations == 1 &&
                mixed.selfplayGames == 0,
            "Le changement de mode perd la propriété des exemples terminaux");
    mixed.newGame();
    require(mixed.primarySide == 1, "Une partie mixte inverse les couleurs du tournoi");
    std::cout
        << "BOARD_SELFPLAY_TEST_OK identical_independent_models per_actor_gradients opponent_TD two_Adam terminal_credit alternate_colors exact_resume legacy_migration human_only\n";
}
} // namespace arcade
