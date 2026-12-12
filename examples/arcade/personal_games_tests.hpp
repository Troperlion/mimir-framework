#pragma once
#include "board_learning.hpp"
#include "arcade_rival.hpp"
namespace arcade {
inline void personalGamesTests() {
    PlayerStyle changing(991, Game::Catch);
    Environment context;
    context.reset(41);
    const auto features = PlayerStyle::packArcade(context);
    for (int i = 0; i < 40; ++i)
        changing.observeChoices({features, 0});
    const auto oldPrediction = changing.probabilities(features);
    const float oldSkill = changing.predictionSkill;
    changing.observeChoices({features, 2});
    require(changing.predictionSkill < oldSkill, "Fiabilite ignore un changement adverse");
    for (int i = 0; i < 40; ++i)
        changing.observeChoices({features, 2});
    const auto changed = changing.probabilities(features);
    require(changed[2] > oldPrediction[2] && changed[2] > changed[0],
            "Le profil ne s'adapte pas a une nouvelle tactique");

    const auto root = fs::temp_directory_path() /
                      ("mimir-all-player-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(path, e);
        }
    } cleanup{root};
    for (Game game : {Game::Chess, Game::Go, Game::Draughts}) {
        BoardSession session(game, 71);
        require(!session.candidates.empty() && !session.candidates.front().reply.empty(),
                "Pas de reflexion sans profil humain");
        const auto beforeProjection = session.board.cells;
        const auto fingerprint = session.network.fingerprint();
        session.refresh();
        require(session.board.cells == beforeProjection &&
                    session.network.fingerprint() == fingerprint,
                "Reflexion plateau modifie la partie");
        session.human = true;
        const auto legal = session.board.legal();
        const float before = session.style->predict(session.board, legal)[0];
        for (int i = 0; i < 12; ++i)
            session.style->observe(session.board, legal[0]);
        require(session.style->predict(session.board, legal)[0] > before,
                "Preferences humaines non apprises");
        require(std::isfinite(session.style->predictionSkill) && session.style->predictionSkill > 0,
                "Fiabilite predictive non apprise");
        require(session.style->confidence(std::vector<float>{.5f, .5f}) < 1e-6f &&
                    session.style->confidence(std::vector<float>{1.f, 0.f}) > .99f,
                "Confiance de profil incoherente");
        session.move(legal[0], false, true);
        const auto observations = session.style->observations;
        bool influenced = false;
        for (const auto &c : session.candidates)
            influenced |= std::abs(c.styleDelta) > 1e-7f;
        require(influenced, "Profil ignore dans un jeu de plateau");
        session.step();
        require(session.style->observations == observations, "Coup IA etiquete humain");
        session.newGame();
        session.savePlayer(root / gameSlug(game));
        BoardSession loaded(game, 93);
        loaded.human = true;
        loaded.loadPlayer(root / gameSlug(game));
        require(loaded.style->predict(loaded.board, legal) ==
                    session.style->predict(session.board, legal),
                "Profil plateau non conserve");
        require(loaded.style->predictionSkill == session.style->predictionSkill,
                "Fiabilite du profil perdue a la reprise");
        require(loaded.network.fingerprint() == session.network.fingerprint(),
                "Valeur plateau non conservee");
    }
    for (Game game : {Game::Catch, Game::Rally}) {
        ArcadeRival rival(game, 73);
        Environment human;
        human.game = game;
        human.reset(5432);
        const auto initial = human.save();
        rival.start(5432);
        const auto original = rival.learner.online.fingerprint();
        while (!human.done) {
            auto before = human;
            const float reward = human.step(1);
            rival.record(before, 1, reward, human, true);
        }
        rival.humanFinished(human.score);
        const size_t observations = rival.style.observations;
        require(observations == rival.humanSteps && rival.learner.updates > 0 &&
                    rival.learner.online.fingerprint() != original,
                "Pas d'apprentissage du joueur arcade");
        Environment ai;
        ai.game = game;
        ai.reset(rival.roundSeed);
        require(ai.save() == initial, "Le defi ne repart pas du meme etat");
        rival.phase = ArcadeRival::AI;
        while (!ai.done) {
            const auto reflection = rival.reflectPersonal(ai);
            const int action = reflection.chosen;
            for (const auto &c : reflection.candidates)
                require(std::abs(c.score - c.visibleReturn - c.neuralTail - c.personalBias) < 1e-4f,
                        "Score personnel arcade incoherent");
            auto before = ai;
            const float reward = ai.step(action);
            rival.record(before, action, reward, ai, false);
            if (ai.done)
                require(
                    std::abs(rival.learner
                                 .replay[(rival.learner.cursor + rival.learner.replay.size() - 1) %
                                         rival.learner.replay.size()]
                                 .reward -
                             (reward + (ai.score > human.score   ? 2.f
                                        : ai.score < human.score ? -2.f
                                                                 : 0.f))) < 1e-5f,
                    "Objectif battre le joueur absent");
        }
        rival.aiFinished(ai.score);
        require(rival.rounds == 1 && rival.aiWins + rival.humanWins + rival.draws == 1,
                "Resultat du defi incorrect");
        require(rival.style.observations == observations,
                "La riposte IA contamine le profil humain");
        rival.save(root / gameSlug(game));
        ArcadeRival loaded(game, 81);
        loaded.load(root / gameSlug(game));
        require(loaded.style.observations == rival.style.observations &&
                    loaded.learner.online.fingerprint() == rival.learner.online.fingerprint(),
                "Reprise arcade personnelle incorrecte");
        Environment fresh;
        fresh.game = game;
        fresh.reset(93);
        require(loaded.reflectPersonal(fresh).toJson() == rival.reflectPersonal(fresh).toJson(),
                "Decision personnelle arcade non conservee");
    }
    std::cout
        << "ALL_PLAYER_GAMES_OK five_conditional_profiles board_policy_influence arcade_human_learning same_seed_challenge win_reward human_only exact_reload\n";
}
} // namespace arcade
