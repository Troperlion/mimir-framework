#include "training.hpp"
#include "arcade_rival.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include "snake_ui.hpp"
#endif
#include "snake_tests.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include "pacman_ui.hpp"
#endif
#include "pacman_tests.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include "breakout_ui.hpp"
#endif
#include "breakout_tests.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include "biped_ui.hpp"
#endif
#include "locomotion_tests.hpp"
#include "annotor_skeleton_tests.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include "board_ui.hpp"
#endif
#include "board_tests.hpp"
#include "board_selfplay_tests.hpp"
#include "personal_games_tests.hpp"
#include "shared_model_tests.hpp"
#ifndef MIMIR_ARCADE_HEADLESS
#include <SFML/Graphics.hpp>
#endif
#include <optional>
#include <cstdlib>
#include "FrameworkLog.hpp"

using namespace arcade;

namespace {
struct Options {
    Game game = Game::Catch;
    Morphology morphology = Morphology::Biped;
    bool explicitMorph = false;
    fs::path skeletonPath;
    std::string skeletonEntity;
    bool resumePlayer = false;
    fs::path playerProfile = fs::path(MIMIR_ARCADE_DIR) / "artifacts/player-profiles";
    bool explicitOut = false;
    fs::path out = fs::path(MIMIR_ARCADE_DIR) / "artifacts/neon-catch-v2";
    std::string font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", screenshot;
    size_t steps = 180000;
    unsigned seed = 7319;
    int frames = 0;
    bool training = false, evaluation = false, resume = false, selfTest = false, manual = false;
};
Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() {
            require(i + 1 < argc, "Valeur manquante : " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--train")
            o.training = true;
        else if (arg == "--evaluate")
            o.evaluation = true;
        else if (arg == "--resume-player")
            o.resumePlayer = true;
        else if (arg == "--player-profile")
            o.playerProfile = value();
        else if (arg == "--resume")
            o.resume = true;
        else if (arg == "--self-test")
            o.selfTest = true;
        else if (arg == "--manual")
            o.manual = true;
        else if (arg == "--out") {
            o.out = value();
            o.explicitOut = true;
        } else if (arg == "--skeleton")
            o.skeletonPath = value();
        else if (arg == "--skeleton-entity")
            o.skeletonEntity = value();
        else if (arg == "--morph") {
            o.morphology = parseMorph(value());
            o.explicitMorph = true;
        } else if (arg == "--game") {
            const auto name = value();
            require(
                name == "reversi" || name == "catch" || name == "rally" || name == "chess" ||
                    name == "go" || name == "draughts" || name == "snake" || name == "pacman" ||
                    name == "breakout" || name == "casse-brique" || name == "casse-briques" ||
                    (name == "biped" || name == "locomotion"),
                "Choisir catch, rally, chess, go, draughts, snake, pacman, biped, breakout ou reversi");
            o.game = name == "reversi"                           ? Game::Reversi
                     : name == "rally"                           ? Game::Rally
                     : name == "chess"                           ? Game::Chess
                     : name == "go"                              ? Game::Go
                     : name == "draughts"                        ? Game::Draughts
                     : name == "snake"                           ? Game::Snake
                     : name == "pacman"                          ? Game::Pacman
                     : (name == "biped" || name == "locomotion") ? Game::Biped
                     : (name == "breakout" || name == "casse-brique" || name == "casse-briques")
                         ? Game::Breakout
                         : Game::Catch;
        } else if (arg == "--steps") {
            const auto v = value();
            require(!v.empty() && v[0] != '-', "Nombre de pas invalide");
            o.steps = std::stoull(v);
        } else if (arg == "--seed") {
            const auto v = value();
            require(!v.empty() && v[0] != '-', "Graine invalide");
            o.seed = unsigned(std::stoul(v));
        } else if (arg == "--frames") {
            o.frames = std::stoi(value());
            require(o.frames > 0, "--frames doit etre positif");
        } else if (arg == "--font")
            o.font = value();
        else if (arg == "--screenshot")
            o.screenshot = value();
        else if (arg == "--help") {
#ifdef MIMIR_ARCADE_HEADLESS
            std::cout
                << "Binaire sans interface : --train, --evaluate ou --self-test obligatoire.\n";
#endif
            std::cout
                << "Mimir Arcade | 10 jeux, adversaires personnels en apprentissage live\n"
                << "  --train --steps 180000 [--seed 7319] [--resume]  Apprendre par recompenses\n"
                << "  --game catch|rally|chess|go|draughts|snake|pacman|biped|breakout|reversi  Choisir le jeu (F1-F10)\n"
                << "  --morph biped|quadruped|apode|hexapod|octopod|decapod|myriapod  Morphologie (F8, M)\n"
                << "  --skeleton ANNOTATION.json [--skeleton-entity ID]  Squelette Annotor pour F8\n"
                << "  --evaluate                                  Comparer IA / hasard\n"
                << "  --manual                                    Jouer vous-meme (clavier / souris)\n"
                << "  --out DOSSIER                               Run et checkpoint\n"
                << "  --resume-player [--player-profile DOSSIER]   Reprendre vos apprentissages personnels\n"
                << "  --self-test                                 Tests sans fenetre\n"
                << "  --frames N --screenshot IMAGE.png            Capture de la vraie fenetre\n"
                << "  --font CHEMIN.ttf                            Police TrueType\n"
                << "Plateaux : Espace lance IA A contre IA B ; S joue un coup ; N reinitialise le modele commun pour tous les jeux.\n"
                << "Casse-brique (F9) : fleches gauche/droite ou souris ; S : un pas ; + / - : vitesse.\n"
                << "F1-F10 : jeux ; Tab : humain/IA ; Espace : pause ; R : nouvelle partie.\n";
            std::exit(0);
        } else
            throw std::runtime_error("Option inconnue : " + arg);
    }
    if (!o.skeletonPath.empty())
        o.explicitMorph = true;
    require(o.skeletonEntity.empty() || !o.skeletonPath.empty(),
            "--skeleton-entity necessite --skeleton");
    if (o.explicitMorph) {
        require(o.game == Game::Catch || o.game == Game::Biped,
                "--morph est reserve au jeu de locomotion");
        o.game = Game::Biped;
    }
    require(!(o.game == Game::Biped && o.manual),
            "La locomotion est autonome : --manual ne s’applique pas à ce jeu");
    if (!o.explicitOut)
        o.out = fs::path(MIMIR_ARCADE_DIR) / "artifacts" / gameSlug(o.game);
    require(int(o.training) + int(o.evaluation) + int(o.selfTest) <= 1, "Choisir un seul mode");
#ifdef MIMIR_ARCADE_HEADLESS
    require(o.training || o.evaluation || o.selfTest,
            "Binaire sans interface : utiliser --train, --evaluate ou --self-test");
#endif
    require(int(o.game) < 2 || (!o.training && !o.evaluation && !o.resume),
            "Ces jeux apprennent seulement en live dans la fenetre, sans preentrainement");
    require(!o.resume || o.training, "--resume necessite --train");
    require(o.screenshot.empty() || o.frames > 0, "Une capture necessite --frames N");
    return o;
}

#ifndef MIMIR_ARCADE_HEADLESS
fs::path personalPath(const Options &o, Game game) {
    const auto path =
        (sharedArcade ? o.playerProfile / "shared-v1" / "games" : o.playerProfile) / gameSlug(game);
    if (!sharedArcade && o.resumePlayer && game == Game::Draughts &&
        !fs::exists(path / "latest.json")) {
        if (fs::exists(o.playerProfile / "latest.json"))
            return o.playerProfile;
        const auto legacy = fs::path(MIMIR_ARCADE_DIR) / "artifacts/draughts-player";
        if (o.playerProfile == fs::path(MIMIR_ARCADE_DIR) / "artifacts/player-profiles" &&
            fs::exists(legacy / "latest.json"))
            return legacy;
    }
    return path;
}

#endif

void selfTest() {
    Environment a, b;
    a.reset(42);
    b.reset(42);
    for (int i = 0; i < 60; ++i) {
        if (a.done) {
            a.reset(unsigned(i + 100));
            b.reset(unsigned(i + 100));
        }
        require(a.observe() == b.observe(), "Simulation non deterministe");
        require(a.step(i % 3) == b.step(i % 3), "Recompense non deterministe");
    }
    Environment restored;
    restored.load(a.save());
    for (int i = 0; i < 50; ++i) {
        if (a.done) {
            a.reset(unsigned(i + 200));
            restored.reset(unsigned(i + 200));
        }
        require(a.step(i % 3) == restored.step(i % 3) && a.save() == restored.save(),
                "Reprise du jeu divergente");
    }
    auto fixture = [](Kind kind) {
        Environment e;
        e.reset(1);
        e.objects = {};
        e.spawned = 1;
        e.objects[0] = {2, 1, 0, 0, kind, true};
        return e;
    };
    auto star = fixture(Kind::Star);
    require(star.step(1, false) > 1 && star.stars == 1 && star.score == 12 && star.combo == 1,
            "Etoile/combo incorrect");
    auto impact = fixture(Kind::Meteor);
    require(impact.step(1, false) < -2 && impact.hits == 1 && impact.health == 2,
            "Collision incorrecte");
    auto blocked = fixture(Kind::Meteor);
    blocked.shield = 1;
    blocked.step(1, false);
    require(blocked.health == 3 && blocked.shield == 0 && blocked.shieldBlocks == 1,
            "Bouclier inoperant");
    auto shield = fixture(Kind::Shield);
    shield.step(1, false);
    require(shield.shield == 1, "Bonus non capture");
    auto drift = fixture(Kind::Star);
    drift.objects[0] = {0, 2, -1, 2, Kind::Star, true};
    drift.step(1, false);
    require(drift.objects[0].column == 1 && drift.objects[0].velocity == 1,
            "Rebond lateral incorrect");
    drift.player = 0;
    drift.step(0, false);
    require(drift.player == 0, "Sortie du terrain");
    bool rejected = false;
    try {
        drift.step(3);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Action invalide acceptee");
    Environment episode;
    episode.reset(4);
    for (int i = 0; i < fallTicks * wavesPerEpisode && !episode.done; ++i)
        episode.step(1);
    require(episode.done && (episode.waves == wavesPerEpisode || episode.health == 0),
            "Fin de partie incorrecte");
    Agent network(82), copy(83);
    copy.copyFrom(network);
    require(copy.forward(a.observe()) == network.forward(a.observe()), "Reseau cible divergent");
    Environment situation;
    situation.reset(34);
    const auto state = situation.save();
    const auto fingerprint = network.fingerprint();
    const auto reasoning = reflect(network, situation);
    require(reasoning.nodes == 39 && reasoning.depth == 3, "Arbre de reflexion incomplet");
    require(situation.save() == state && fingerprint == network.fingerprint(), "Reflexion mutante");
    auto otherFuture = situation;
    otherFuture.rng.seed(987654);
    require(reasoning.toJson() == reflect(network, otherFuture).toJson(),
            "La reflexion a lu les futurs spawns");
    for (int action = 0; action < actionCount; ++action) {
        const auto &c = reasoning.candidates[action];
        auto projected = situation;
        require(c.path.size() == 3 && c.path.front() == action, "Trajectoire incoherente");
        float reward = 0, discount = 1;
        for (int move : c.path) {
            reward += discount * projected.step(move, false);
            discount *= .97f;
        }
        const auto tail = network.forward(projected.observe());
        require(std::abs(c.visibleReturn - reward) < 1e-5f &&
                    std::abs(c.neuralTail -
                             discount * *std::max_element(tail.begin(), tail.end())) < 1e-5f &&
                    std::abs(c.score - c.visibleReturn - c.neuralTail) < 1e-5f,
                "Score de reflexion invente");
        require(reasoning.candidates[reasoning.chosen].score >= c.score,
                "Le pilote ignore sa reflexion");
    }
    const auto root = fs::temp_directory_path() /
                      ("mimir-arcade-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    Trainer original(23);
    for (int i = 0; i < 520; ++i)
        original.advance();
    original.save(root);
    Trainer resumed(23);
    resumed.load(root);
    require(original.online.fingerprint() == resumed.online.fingerprint(), "Chargement divergent");
    require(original.online.optimizer.step == resumed.online.optimizer.step,
            "Pas optimiseur perdu");
    for (int i = 0; i < 24; ++i) {
        original.advance();
        resumed.advance();
    }
    require(original.env.save() == resumed.env.save(), "Reprise aleatoire divergente");
    require(original.online.fingerprint() == resumed.online.fingerprint(),
            "Reprise Adam divergente");
    const auto before = original.online.fingerprint();
    const auto evaluation = evaluate(&original.online, 3, 2000000, true);
    require(evaluation.episodes == 3 && evaluation.resolved <= 3 * wavesPerEpisode,
            "Comptage evaluation incorrect");
    require(before == original.online.fingerprint(), "Evaluation non gelee");
    Environment rally;
    rally.game = Game::Rally;
    rally.reset(72);
    rally.paddle = .5f;
    rally.ballX = .5f;
    rally.ballY = .9f;
    rally.ballVX = 0;
    rally.ballVY = .06f;
    require(rally.step(1, false) > .9f && rally.stars == 1 && rally.ballVY < 0,
            "Renvoi Rally incorrect");
    auto wall = rally;
    wall.ballX = .97f;
    wall.ballVX = .04f;
    wall.ballY = .3f;
    wall.step(1, false);
    require(wall.ballVX < 0 && wall.ballX < .98f, "Rebond Rally incorrect");
    auto miss = rally;
    miss.paddle = .13f;
    miss.ballX = .8f;
    miss.ballY = .9f;
    miss.ballVY = .06f;
    const auto rngBefore = miss.save().at("rng");
    miss.step(1, false);
    require(miss.health == 2 && !miss.ballActive && miss.done && miss.save().at("rng") == rngBefore,
            "Projection Rally lit un service futur");
    auto winner = rally;
    winner.stars = 14;
    winner.ballX = winner.paddle;
    winner.ballY = .9f;
    winner.ballVX = 0;
    winner.ballVY = .06f;
    winner.step(1, false);
    require(winner.completed() && winner.done, "Victoire Rally incorrecte");
    Agent rallyNetwork(82, Game::Rally);
    Environment visible;
    visible.game = Game::Rally;
    visible.reset(8);
    const auto rallyReflection = reflect(rallyNetwork, visible);
    auto future = visible;
    future.rng.seed(100);
    require(rallyReflection.toJson() == reflect(rallyNetwork, future).toJson(),
            "Reflexion Rally depend du RNG futur");
    Trainer rallyTrainer(44, Game::Rally);
    for (int i = 0; i < 520; ++i)
        rallyTrainer.advance();
    rallyTrainer.save(root / "rally");
    Trainer rallyResume(44, Game::Rally);
    rallyResume.load(root / "rally");
    for (int i = 0; i < 24; ++i) {
        rallyTrainer.advance();
        rallyResume.advance();
    }
    require(rallyTrainer.env.save() == rallyResume.env.save() &&
                rallyTrainer.online.fingerprint() == rallyResume.online.fingerprint(),
            "Reprise Rally divergente");
    bool wrongGame = false;
    try {
        network.load(root / "rally/resume/step_00000520/online");
    } catch (const std::exception &) {
        wrongGame = true;
    }
    require(wrongGame, "Checkpoint d'un autre jeu accepte");
    boardTests();
    boardSelfplayTests();
    personalGamesTests();
    snakeTests();
    pacmanTests();
    breakoutTests();
    locomotionTests();
    annotorSkeletonTests();
    sharedModelTests();
    std::cout
        << "ARCADE_TEST_OK catch_and_rally collisions rebounds goal15 lives shields checkpoint deterministic_resume reflection_39nodes no_future_spawns frozen_evaluation\n";
}

#ifndef MIMIR_ARCADE_HEADLESS
const sf::Color cyan{74, 238, 224}, violet{162, 139, 255}, gold{255, 208, 100}, red{255, 105, 128},
    ink{10, 15, 30};
void panel(sf::RenderTarget &target, float x, float y, float w, float h, sf::Color fill,
           sf::Color border = {38, 49, 77}) {
    sf::RectangleShape box({w, h});
    box.setPosition({x, y});
    box.setFillColor(fill);
    box.setOutlineColor(border);
    box.setOutlineThickness(1);
    target.draw(box);
}
void text(sf::RenderTarget &target, const sf::Font &font, const std::string &label, float x,
          float y, unsigned size = 16, sf::Color color = {220, 229, 246}) {
    sf::Text t(font, sf::String::fromUtf8(label.begin(), label.end()), size);
    t.setPosition({x, y});
    t.setFillColor(color);
    target.draw(t);
}
void circle(sf::RenderTarget &target, float x, float y, float radius, sf::Color color) {
    sf::CircleShape shape(radius);
    shape.setOrigin({radius, radius});
    shape.setPosition({x, y});
    shape.setFillColor(color);
    target.draw(shape);
}
void starShape(sf::RenderTarget &target, float x, float y, float rotation) {
    circle(target, x, y, 29, {255, 208, 100, 15});
    circle(target, x, y, 22, {255, 208, 100, 22});
    sf::ConvexShape star(10);
    for (int i = 0; i < 10; ++i) {
        const float angle = float(i) * 3.14159265f / 5 - 3.14159265f / 2 + rotation;
        const float r = i % 2 ? 9.f : 19.f;
        star.setPoint(i, {std::cos(angle) * r, std::sin(angle) * r});
    }
    star.setPosition({x, y});
    star.setFillColor(gold);
    target.draw(star);
}

struct PlaySession {
    Environment env, reflectionState;
    Agent agent;
    std::unique_ptr<ArcadeRival> rival;
    fs::path profile;
    bool available = false, ai = false, paused = false;
    uint64_t fingerprint;
    unsigned gameSeed;
    float accumulator = 0, gameOverWait = 0, visualPlayer = 2, flash = 0;
    int lastAction = 1, previousScore = 0, reflectedAt = 0;
    Reflection reflection;
    std::vector<std::string> history;
    json summary;
    PlaySession(Game game, const fs::path &path, const Options &o)
        : agent(o.seed, game), gameSeed(o.seed) {
        rival = std::make_unique<ArcadeRival>(game, o.seed);
        profile = personalPath(o, game);
        if (o.resumePlayer && fs::exists(profile / "latest.json"))
            rival->load(profile);
        env.game = game;
        env.reset(gameSeed);
        reflectionState = env;
        available = sharedArcade || fs::exists(path / "policy/arcade.json");
        if (available && !sharedArcade)
            agent.load(path / "policy");
        fingerprint = agent.fingerprint();
        ai = available && !o.manual;
        if (o.manual)
            rival->start(gameSeed);
        updateReflection();
        if (fs::exists(path / "evaluation.json"))
            summary = readJson(path / "evaluation.json");
    }
    void updateReflection() {
        reflectionState = env;
        reflectedAt = env.ticks;
        if (rival->phase != ArcadeRival::Demo)
            reflection = rival->reflectPersonal(env);
        else if (available)
            reflection = reflect(agent, env);
    }
    void reset() {
        const bool challenge = rival->phase != ArcadeRival::Demo;
        env.reset(++gameSeed);
        if (challenge) {
            rival->start(gameSeed);
            ai = false;
        }
        reflectionState = env;
        accumulator = gameOverWait = 0;
        previousScore = 0;
        flash = 0;
        lastAction = 1;
        history.clear();
        updateReflection();
    }
    void toggleMode() {
        if (rival->phase == ArcadeRival::Demo) {
            rival->start(gameSeed);
            ai = false;
        } else {
            rival->phase = ArcadeRival::Demo;
            ai = available;
        }
        env.reset(gameSeed);
        accumulator = gameOverWait = 0;
        lastAction = 1;
        history.clear();
        updateReflection();
    }
};
void play(const Options &o) {
    std::array<std::unique_ptr<PlaySession>, 2> sessions;
    for (int i = 0; i < 2; ++i) {
        const auto game = Game(i);
        const auto path =
            game == o.game ? o.out : fs::path(MIMIR_ARCADE_DIR) / "artifacts" / gameSlug(game);
        sessions[i] = std::make_unique<PlaySession>(game, path, o);
    }
    int morphology = int(o.morphology);
    std::array<std::unique_ptr<LocomotionSession>, 7> walkers;
    std::array<size_t, 7> savedWalkerTrials{};
    auto skeletonFor = [&](int m) {
        if (m == int(o.morphology) && !o.skeletonPath.empty())
            return readAnnotorSkeleton(o.skeletonPath, o.skeletonEntity);
        if (m == 0)
            return readAnnotorSkeleton(fs::path(MIMIR_ARCADE_DIR) / "assets/biped.json");
        return json();
    };
    auto walkerPath = [&](int m) {
        return (sharedArcade ? o.playerProfile / "shared-v1" / "games" : o.playerProfile) /
               "articulated-annotor-v3" / morphSlug(Morphology(m)) /
               std::to_string(walkers[m]->world.skeletonFingerprint());
    };
    auto ensureWalker = [&](int m) {
        if (!walkers[m]) {
            walkers[m] = std::make_unique<LocomotionSession>(
                Morphology(m), o.seed + unsigned(700 + m), skeletonFor(m));
            if (o.resumePlayer && fs::exists(walkerPath(m) / "latest.json"))
                walkers[m]->load(walkerPath(m));
            else
                walkers[m]->paused = false;
            savedWalkerTrials[m] = walkers[m]->completed;
        }
    };
    std::unique_ptr<PacmanSession> pacman;
    size_t savedPacmanTrials = 0;
    std::unique_ptr<SnakeSession> snake;
    size_t savedSnakeTrials = 0;
    std::unique_ptr<BreakoutSession> breakout;
    size_t savedBreakoutTrials = 0;
    bool breakoutLeftHeld = false, breakoutRightHeld = false;
    std::optional<float> breakoutMouseTarget;
    std::array<std::unique_ptr<BoardSession>, 4> boards;
    std::array<size_t, 4> savedPlayerObservations{};
    std::array<uint64_t, 4> savedBoardUpdates{};
    std::array<int, 4> savedBoardEpisodes{};
    int selected = int(o.game), switches = 0;
    auto boardIndex = [](int game) { return game == int(Game::Reversi) ? 3 : game - 2; };
    auto ensureBoard = [&](int game) {
        if (game == 8 && !breakout) {
            breakout = std::make_unique<BreakoutSession>(o.seed + 8);
            if (o.resumePlayer && fs::exists(personalPath(o, Game::Breakout) / "latest.json"))
                breakout->load(personalPath(o, Game::Breakout));
            if (o.manual)
                breakout->human = true;
            savedBreakoutTrials = breakout->completed;
        }
        if (game == 7)
            ensureWalker(morphology);
        if (game == 6 && !pacman) {
            pacman = std::make_unique<PacmanSession>(o.seed + 6);
            if (o.resumePlayer && fs::exists(personalPath(o, Game::Pacman) / "latest.json"))
                pacman->load(personalPath(o, Game::Pacman));
            if (o.manual)
                pacman->human = true;
            savedPacmanTrials = pacman->completed;
        }

        if (game == 5 && !snake) {
            snake = std::make_unique<SnakeSession>(o.seed + 5);
            snake->human = o.manual;
            if (o.resumePlayer && fs::exists(personalPath(o, Game::Snake) / "latest.json"))
                snake->load(personalPath(o, Game::Snake));
            if (o.manual)
                snake->human = true;
            savedSnakeTrials = snake->completed;
        }
        if (((game >= 2 && game < 5) || game == int(Game::Reversi)) && !boards[boardIndex(game)]) {
            auto &session = boards[boardIndex(game)];
            session = std::make_unique<BoardSession>(Game(game), o.seed + unsigned(game));
            session->human = o.manual;
            if (o.resumePlayer && fs::exists(personalPath(o, Game(game)) / "latest.json"))
                session->loadPlayer(personalPath(o, Game(game)));
            if (o.manual && !session->human) {
                session->human = true;
                session->refresh();
            }
            savedPlayerObservations[boardIndex(game)] = session->style->observations;
            savedBoardUpdates[boardIndex(game)] = session->totalUpdates();
            savedBoardEpisodes[boardIndex(game)] = session->episodes;
        }
    };
    auto saveBoard = [&](size_t index) {
        auto &session = *boards[index];
        session.savePlayer(personalPath(o, session.board.game));
        savedPlayerObservations[index] = session.style->observations;
        savedBoardUpdates[index] = session.totalUpdates();
        savedBoardEpisodes[index] = session.episodes;
    };
    ensureBoard(selected);
    auto select = [&](int game) {
        if (selected != game) {
            ensureBoard(game);
            selected = game;
            ++switches;
            if (game == 9 || (game >= 2 && game <= 4))
                boards[boardIndex(game)]->refresh();
            if (game == 5)
                snake->preview();
            if (game == 6)
                pacman->preview();
            if (game == 7)
                walkers[morphology]->preview();
            if (game == 8)
                breakout->preview();
            breakoutLeftHeld = breakoutRightHeld = false;
            breakoutMouseTarget.reset();
        }
    };
    auto breakoutInput = [&]() {
        if (breakoutLeftHeld != breakoutRightHeld)
            return breakoutLeftHeld ? 0 : 2;
        if (breakoutMouseTarget) {
            const float distance = *breakoutMouseTarget - breakout->world.paddle;
            return std::abs(distance) < .0125f ? 1 : distance < 0.f ? 0 : 2;
        }
        return breakout->queuedAction;
    };
    auto breakoutStep = [&]() {
        breakout->queuedAction = breakoutInput();
        breakout->step();
        if (!breakoutLeftHeld && !breakoutRightHeld && !breakoutMouseTarget)
            breakout->queuedAction = 1;
    };
    auto breakoutMode = [&]() {
        breakout->human = !breakout->human;
        breakout->queuedAction = 1;
        breakoutLeftHeld = breakoutRightHeld = false;
        breakoutMouseTarget.reset();
    };
    const auto commonRoot = o.playerProfile / "shared-v1" / "model";
    uint64_t savedCommonUpdates = sharedArcade->updates;
    auto checkpointCommon = [&]() {
        for (const auto &session : sessions)
            if (session->rival->humanSteps || session->rival->aiSteps)
                session->rival->save(session->profile);
        for (size_t i = 0; i < boards.size(); ++i)
            if (boards[i] && boards[i]->totalMoves)
                saveBoard(i);
        for (int m = 0; m < 7; ++m)
            if (walkers[m] && walkers[m]->totalSteps)
                walkers[m]->save(walkerPath(m));
        if (snake && snake->totalSteps)
            snake->save(personalPath(o, Game::Snake));
        if (pacman && pacman->totalSteps)
            pacman->save(personalPath(o, Game::Pacman));
        if (breakout && breakout->totalSteps)
            breakout->save(personalPath(o, Game::Breakout));
        sharedArcade->save(commonRoot);
        savedCommonUpdates = sharedArcade->updates;
    };
    sf::Font font;
    require(font.openFromFile(o.font), "Police absente : utiliser --font CHEMIN.ttf");
    sf::RenderWindow window(sf::VideoMode({1280, 820}),
                            "MIMIR ARCADE | 10 jeux et apprentissage live",
                            sf::Style::Titlebar | sf::Style::Close);
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);
    sf::Clock clock;
    float elapsed = 0;
    int rendered = 0;
    auto numeric = [](float value, int precision = 2) {
        std::ostringstream s;
        s << std::fixed << std::setprecision(precision) << value;
        return s.str();
    };
    auto selectors = [&]() {
        const char *names[] = {"F1 CATCH", "F2 RALLY",  "F3 ÉCHECS", "F4 GO",      "F5 DAMES",
                               "F6 SNAKE", "F7 PACMAN", "F8 MARCHE", "F9 BRIQUES", "F10 REVERSI"};
        for (int i = 0; i < 10; ++i) {
            panel(window, 420 + i * 82, 36, 80, 46,
                  selected == i ? sf::Color{25, 61, 70} : sf::Color{23, 32, 54},
                  selected == i ? cyan : sf::Color{48, 59, 83});
            text(window, font, names[i], 425 + i * 82, 51, 10,
                 selected == i ? cyan : sf::Color{169, 183, 209});
        }
        text(window, font,
             "MODÈLE COMMUN · 10 jeux · " + std::to_string(sharedArcade->updates) +
                 " mises à jour · N : réinitialiser pour tous",
             640, 106, 11, cyan);
#ifdef MIMIR_ARCADE_SOFTWARE_VIDEO
        const char *storage = std::getenv("MIMIR_ARCADE_STORAGE");
        if (storage && std::string(storage) == "ram")
            text(window, font, "SAUVEGARDES TEMPORAIRES · RAM", 640, 88, 11, {238, 187, 99});
#endif
    };
    auto present = [&]() {
        if (sharedArcade->updates >= savedCommonUpdates + 32)
            checkpointCommon();
        window.display();
        ++rendered;
        if (o.frames > 0 && rendered >= o.frames) {
            if (!o.screenshot.empty()) {
                sf::Texture capture(window.getSize());
                capture.update(window);
                require(capture.copyToImage().saveToFile(o.screenshot), "Capture impossible");
            }
            window.close();
        }
    };
    while (window.isOpen()) {
        while (auto event = window.pollEvent()) {
            if (event->is<sf::Event::FocusLost>()) {
                breakoutLeftHeld = breakoutRightHeld = false;
                breakoutMouseTarget.reset();
                if (breakout)
                    breakout->queuedAction = 1;
            }
            if (const auto *k = event->getIf<sf::Event::KeyReleased>()) {
                if (k->code == sf::Keyboard::Key::Left || k->code == sf::Keyboard::Key::A)
                    breakoutLeftHeld = false;
                if (k->code == sf::Keyboard::Key::Right || k->code == sf::Keyboard::Key::D)
                    breakoutRightHeld = false;
                if (breakout && !breakout->paused && !breakoutLeftHeld && !breakoutRightHeld)
                    breakout->queuedAction = 1;
            }
            if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                int game = k->code == sf::Keyboard::Key::F1    ? 0
                           : k->code == sf::Keyboard::Key::F2  ? 1
                           : k->code == sf::Keyboard::Key::F3  ? 2
                           : k->code == sf::Keyboard::Key::F4  ? 3
                           : k->code == sf::Keyboard::Key::F5  ? 4
                           : k->code == sf::Keyboard::Key::F6  ? 5
                           : k->code == sf::Keyboard::Key::F7  ? 6
                           : k->code == sf::Keyboard::Key::F8  ? 7
                           : k->code == sf::Keyboard::Key::F9  ? 8
                           : k->code == sf::Keyboard::Key::F10 ? 9
                                                               : -1;
                if (game >= 0) {
                    select(game);
                    continue;
                }
                if (k->code == sf::Keyboard::Key::N) {
                    sharedArcade->reset(o.seed + unsigned(rendered) + 1);
                    for (auto &session : sessions) {
                        session->paused = true;
                        session->updateReflection();
                    }
                    for (auto &board : boards)
                        if (board) {
                            board->paused = true;
                            board->invalidateOllamaTurn();
                            board->refresh();
                        }
                    for (auto &walker : walkers)
                        if (walker) {
                            walker->paused = true;
                            walker->preview();
                        }
                    if (snake) {
                        snake->paused = true;
                        snake->preview();
                    }
                    if (pacman) {
                        pacman->paused = true;
                        pacman->preview();
                    }
                    if (breakout) {
                        breakout->paused = true;
                        breakout->preview();
                    }
                    checkpointCommon();
                    continue;
                }
            }
            if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                c && c->button == sf::Mouse::Button::Left && c->position.y >= 36 &&
                c->position.y <= 82 && c->position.x >= 420 && c->position.x < 1240) {
                select((c->position.x - 420) / 82);
                continue;
            }
            if (selected == 8) {
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                    if (k->code == sf::Keyboard::Key::Escape)
                        window.close();
                    if (k->code == sf::Keyboard::Key::Space)
                        breakout->paused = !breakout->paused;
                    if (k->code == sf::Keyboard::Key::Tab)
                        breakoutMode();
                    if (k->code == sf::Keyboard::Key::R) {
                        breakout->retry();
                        breakoutMouseTarget.reset();
                    }
                    if (k->code == sf::Keyboard::Key::S)
                        breakoutStep();
                    if (k->code == sf::Keyboard::Key::N) {
                        breakout =
                            std::make_unique<BreakoutSession>(o.seed + unsigned(rendered) + 8);
                        savedBreakoutTrials = 0;
                        breakoutLeftHeld = breakoutRightHeld = false;
                        breakoutMouseTarget.reset();
                        if (fs::exists(personalPath(o, Game::Breakout) / "latest.json"))
                            breakout->save(personalPath(o, Game::Breakout));
                        continue;
                    }
                    if (k->code == sf::Keyboard::Key::Add || k->code == sf::Keyboard::Key::Equal)
                        breakout->rate = std::min(480.f, breakout->rate * 2);
                    if (k->code == sf::Keyboard::Key::Subtract ||
                        k->code == sf::Keyboard::Key::Hyphen)
                        breakout->rate = std::max(15.f, breakout->rate / 2);
                    if (k->code == sf::Keyboard::Key::Left || k->code == sf::Keyboard::Key::A) {
                        breakoutLeftHeld = true;
                        breakout->queuedAction = 0;
                        breakoutMouseTarget.reset();
                    }
                    if (k->code == sf::Keyboard::Key::Right || k->code == sf::Keyboard::Key::D) {
                        breakoutRightHeld = true;
                        breakout->queuedAction = 2;
                        breakoutMouseTarget.reset();
                    }
                }
                if (const auto *movement = event->getIf<sf::Event::MouseMoved>();
                    movement && breakout->human && movement->position.x >= BreakoutView::left &&
                    movement->position.x <= BreakoutView::left + BreakoutView::size &&
                    movement->position.y >= BreakoutView::top &&
                    movement->position.y <= BreakoutView::top + BreakoutView::size)
                    breakoutMouseTarget = std::clamp(
                        (movement->position.x - BreakoutView::left) / BreakoutView::size, .1f, .9f);
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left) {
                    if (c->position.x >= 640 && c->position.x <= 872) {
                        int y = c->position.y;
                        if (y >= 490 && y <= 532)
                            breakout->paused = !breakout->paused;
                        if (y >= 544 && y <= 586)
                            breakoutMode();
                        if (y >= 598 && y <= 640)
                            breakoutStep();
                    } else if (breakout->human && c->position.x >= BreakoutView::left &&
                               c->position.x <= BreakoutView::left + BreakoutView::size &&
                               c->position.y >= BreakoutView::top &&
                               c->position.y <= BreakoutView::top + BreakoutView::size)
                        breakoutMouseTarget = std::clamp(
                            (c->position.x - BreakoutView::left) / BreakoutView::size, .1f, .9f);
                }
                continue;
            }
            if (selected == 7) {
                int nextMorph = -1;
                if (const auto *k = event->getIf<sf::Event::KeyPressed>();
                    k && k->code == sf::Keyboard::Key::M)
                    nextMorph = (morphology + 1) % 7;
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left && c->position.y >= 269 &&
                    c->position.y <= 299 && c->position.x >= 48 && c->position.x < 1238)
                    nextMorph = std::min(6, (c->position.x - 48) / 170);
                if (nextMorph >= 0) {
                    morphology = nextMorph;
                    ensureWalker(morphology);
                    continue;
                }
            }
            if (selected == 7) {
                auto &walker = walkers[morphology];
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                    if (k->code == sf::Keyboard::Key::Escape)
                        window.close();
                    if (k->code == sf::Keyboard::Key::Space)
                        walker->paused = !walker->paused;
                    if (k->code == sf::Keyboard::Key::R)
                        walker->retry();
                    if (k->code == sf::Keyboard::Key::S)
                        walker->step();
                    if (k->code == sf::Keyboard::Key::N) {
                        walker = std::make_unique<LocomotionSession>(Morphology(morphology),
                                                                     o.seed + unsigned(rendered),
                                                                     skeletonFor(morphology));
                        savedWalkerTrials[morphology] = 0;
                        if (fs::exists(walkerPath(morphology) / "latest.json"))
                            walker->save(walkerPath(morphology));
                        continue;
                    }
                    if (k->code == sf::Keyboard::Key::Add || k->code == sf::Keyboard::Key::Equal)
                        walker->rate = std::min(80.f, walker->rate * 2);
                    if (k->code == sf::Keyboard::Key::Subtract ||
                        k->code == sf::Keyboard::Key::Hyphen)
                        walker->rate = std::max(2.5f, walker->rate / 2);
                }
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left && c->position.x >= 870 &&
                    c->position.x <= 1225) {
                    int y = c->position.y;
                    if (y >= 627 && y <= 661)
                        walker->paused = !walker->paused;
                    if (y >= 671 && y <= 705)
                        walker->step();
                }
                continue;
            }
            if (selected == 6) {
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                    if (k->code == sf::Keyboard::Key::Escape)
                        window.close();
                    if (k->code == sf::Keyboard::Key::Space)
                        pacman->paused = !pacman->paused;
                    if (k->code == sf::Keyboard::Key::Tab)
                        pacman->human = !pacman->human;
                    if (k->code == sf::Keyboard::Key::R)
                        pacman->retry();
                    if (k->code == sf::Keyboard::Key::S)
                        pacman->step();
                    if (k->code == sf::Keyboard::Key::N) {
                        pacman = std::make_unique<PacmanSession>(o.seed + unsigned(rendered));
                        savedPacmanTrials = 0;
                        if (fs::exists(personalPath(o, Game::Pacman) / "latest.json"))
                            pacman->save(personalPath(o, Game::Pacman));
                        continue;
                    }
                    if (k->code == sf::Keyboard::Key::Add || k->code == sf::Keyboard::Key::Equal)
                        pacman->rate = std::min(64.f, pacman->rate * 2);
                    if (k->code == sf::Keyboard::Key::Subtract ||
                        k->code == sf::Keyboard::Key::Hyphen)
                        pacman->rate = std::max(2.f, pacman->rate / 2);
                    if (k->code == sf::Keyboard::Key::Right)
                        pacman->queuedDirection = 0;
                    if (k->code == sf::Keyboard::Key::Down)
                        pacman->queuedDirection = 1;
                    if (k->code == sf::Keyboard::Key::Left)
                        pacman->queuedDirection = 2;
                    if (k->code == sf::Keyboard::Key::Up)
                        pacman->queuedDirection = 3;
                }
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left && c->position.x >= 640 &&
                    c->position.x <= 872) {
                    int y = c->position.y;
                    if (y >= 490 && y <= 532)
                        pacman->paused = !pacman->paused;
                    if (y >= 544 && y <= 586)
                        pacman->human = !pacman->human;
                    if (y >= 598 && y <= 640)
                        pacman->step();
                }
                continue;
            }
            if (selected == 5) {
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                    if (k->code == sf::Keyboard::Key::Escape)
                        window.close();
                    if (k->code == sf::Keyboard::Key::Space)
                        snake->paused = !snake->paused;
                    if (k->code == sf::Keyboard::Key::Tab)
                        snake->human = !snake->human;
                    if (k->code == sf::Keyboard::Key::R)
                        snake->retry();
                    if (k->code == sf::Keyboard::Key::S)
                        snake->step();
                    if (k->code == sf::Keyboard::Key::N) {
                        snake = std::make_unique<SnakeSession>(o.seed + unsigned(rendered));
                        savedSnakeTrials = 0;
                        if (fs::exists(personalPath(o, Game::Snake) / "latest.json"))
                            snake->save(personalPath(o, Game::Snake));
                        continue;
                    }
                    if (k->code == sf::Keyboard::Key::Add || k->code == sf::Keyboard::Key::Equal)
                        snake->rate = std::min(200.f, snake->rate * 2);
                    if (k->code == sf::Keyboard::Key::Subtract ||
                        k->code == sf::Keyboard::Key::Hyphen)
                        snake->rate = std::max(2.f, snake->rate / 2);
                    if (k->code == sf::Keyboard::Key::Right)
                        snake->queuedDirection = 0;
                    if (k->code == sf::Keyboard::Key::Down)
                        snake->queuedDirection = 1;
                    if (k->code == sf::Keyboard::Key::Left)
                        snake->queuedDirection = 2;
                    if (k->code == sf::Keyboard::Key::Up)
                        snake->queuedDirection = 3;
                }
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left && c->position.x >= 640 &&
                    c->position.x <= 872) {
                    int y = c->position.y;
                    if (y >= 490 && y <= 532)
                        snake->paused = !snake->paused;
                    if (y >= 544 && y <= 586)
                        snake->human = !snake->human;
                    if (y >= 598 && y <= 640)
                        snake->step();
                }
                continue;
            }
            if (selected >= 2) {
                auto &b = *boards[boardIndex(selected)];
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto *k = event->getIf<sf::Event::KeyPressed>()) {
                    if (k->code == sf::Keyboard::Key::Escape)
                        window.close();
                    if (k->code == sf::Keyboard::Key::Space)
                        b.paused = !b.paused;
                    if (k->code == sf::Keyboard::Key::Tab)
                        b.toggleHuman();
                    if (k->code == sf::Keyboard::Key::O)
                        b.toggleOllama();
                    if (k->code == sf::Keyboard::Key::R)
                        b.newGame();
                    if (k->code == sf::Keyboard::Key::N) {
                        boards[boardIndex(selected)] = std::make_unique<BoardSession>(
                            Game(selected), o.seed + unsigned(rendered + selected));
                        savedPlayerObservations[boardIndex(selected)] = 0;
                        savedBoardUpdates[boardIndex(selected)] = 0;
                        savedBoardEpisodes[boardIndex(selected)] = 0;
                        if (fs::exists(personalPath(o, Game(selected)) / "latest.json"))
                            saveBoard(size_t(boardIndex(selected)));
                        continue;
                    }
                    if (k->code == sf::Keyboard::Key::S)
                        b.step();
                    if (k->code == sf::Keyboard::Key::P)
                        b.pass();
                    if (k->code == sf::Keyboard::Key::Add || k->code == sf::Keyboard::Key::Equal)
                        b.rate = std::min(20.f, b.rate * 2);
                    if (k->code == sf::Keyboard::Key::Subtract ||
                        k->code == sf::Keyboard::Key::Hyphen)
                        b.rate = std::max(.5f, b.rate / 2);
                }
                if (const auto *c = event->getIf<sf::Event::MouseButtonPressed>();
                    c && c->button == sf::Mouse::Button::Left) {
                    const int x = c->position.x, y = c->position.y;
                    if (x >= 58 && x < 558 && y >= 146 && y < 646)
                        b.click(int((x - 58) * b.board.n / 500.f),
                                int((y - 146) * b.board.n / 500.f));
                    if (x >= 640 && x <= 872) {
                        if (y >= 490 && y <= 532)
                            b.paused = !b.paused;
                        if (y >= 544 && y <= 586)
                            b.toggleHuman();
                        if (y >= 598 && y <= 640) {
                            if (b.board.game == Game::Go)
                                b.pass();
                            else
                                b.step();
                        }
                    }
                }
                continue;
            }

            auto &active = *sessions[selected];
            if (event->is<sf::Event::Closed>())
                window.close();
            if (const auto *key = event->getIf<sf::Event::KeyPressed>()) {
                if (key->code == sf::Keyboard::Key::Escape)
                    window.close();
                if (key->code == sf::Keyboard::Key::Tab)
                    active.toggleMode();
                if (key->code == sf::Keyboard::Key::Space)
                    active.paused = !active.paused;
                if (key->code == sf::Keyboard::Key::R)
                    active.reset();
                if (key->code == sf::Keyboard::Key::N) {
                    bool challenge = active.rival->phase != ArcadeRival::Demo;
                    active.rival =
                        std::make_unique<ArcadeRival>(active.env.game, o.seed + unsigned(rendered));
                    if (challenge)
                        active.rival->start(active.gameSeed);
                    active.env.reset(active.gameSeed);
                    active.ai = !challenge;
                    active.updateReflection();
                    if (fs::exists(active.profile / "latest.json"))
                        active.rival->save(active.profile);
                }
            }
            if (const auto *click = event->getIf<sf::Event::MouseButtonPressed>();
                click && click->button == sf::Mouse::Button::Left) {
                const auto p = click->position;
                if (p.x >= 642 && p.x <= 874) {
                    if (p.y >= 574 && p.y <= 620)
                        active.toggleMode();
                    if (p.y >= 634 && p.y <= 680)
                        active.reset();
                }
            }
        }
        if (!window.isOpen())
            break;
        if (selected == 8) {
            float dt = std::min(.08f, clock.restart().asSeconds());
            elapsed += dt;
            if (breakout->human)
                breakout->queuedAction = breakoutInput();
            breakout->advance(dt);
            if (breakout->completed != savedBreakoutTrials) {
                breakout->save(personalPath(o, Game::Breakout));
                savedBreakoutTrials = breakout->completed;
            }
            window.clear(ink);
            drawBreakout(window, font, *breakout);
            selectors();
            present();
            continue;
        }
        if (selected == 7) {
            auto &walker = *walkers[morphology];
            float dt = std::min(.08f, clock.restart().asSeconds());
            elapsed += dt;
            walker.advance(dt);
            if (walker.completed != savedWalkerTrials[morphology]) {
                walker.save(walkerPath(morphology));
                savedWalkerTrials[morphology] = walker.completed;
            }
            window.clear(ink);
            drawBiped(window, font, walker);
            selectors();
            present();
            continue;
        }
        if (selected == 6) {
            float dt = std::min(.08f, clock.restart().asSeconds());
            elapsed += dt;
            pacman->advance(dt);
            if (pacman->completed != savedPacmanTrials) {
                pacman->save(personalPath(o, Game::Pacman));
                savedPacmanTrials = pacman->completed;
            }
            window.clear(ink);
            drawPacman(window, font, *pacman);
            selectors();
            present();
            continue;
        }
        if (selected == 5) {
            float dt = std::min(.08f, clock.restart().asSeconds());
            elapsed += dt;
            snake->advance(dt);
            if (snake->completed != savedSnakeTrials) {
                snake->save(personalPath(o, Game::Snake));
                savedSnakeTrials = snake->completed;
            }
            window.clear(ink);
            drawSnake(window, font, *snake);
            selectors();
            present();
            continue;
        }
        if (selected >= 2) {
            const float dt = std::min(.08f, clock.restart().asSeconds());
            elapsed += dt;
            const size_t index = size_t(boardIndex(selected));
            auto &session = *boards[index];
            session.advance(dt);
            if (session.style->observations != savedPlayerObservations[index] ||
                session.episodes != savedBoardEpisodes[index] ||
                session.totalUpdates() >= savedBoardUpdates[index] + 64)
                saveBoard(index);
            window.clear(ink);
            drawBoardUI(window, font, *boards[boardIndex(selected)]);
            selectors();
            present();
            continue;
        }
        auto &session = *sessions[selected];
        auto &env = session.env;
        auto &agent = session.agent;
        auto &ai = session.ai;
        auto &paused = session.paused;
        auto &accumulator = session.accumulator;
        auto &gameOverWait = session.gameOverWait;
        auto &visualPlayer = session.visualPlayer;
        auto &flash = session.flash;
        auto &lastAction = session.lastAction;
        auto &previousScore = session.previousScore;
        auto &reflectedAt = session.reflectedAt;
        auto &reflection = session.reflection;
        auto &history = session.history;
        const auto &summary = session.summary;
        auto &rival = *session.rival;
        const bool challenge = rival.phase != ArcadeRival::Demo;
        const bool available = session.available || challenge, rally = env.game == Game::Rally;
        const float dt = std::min(.08f, clock.restart().asSeconds());
        elapsed += dt;
        flash = std::max(0.f, flash - dt);
        if (!paused && !env.done) {
            accumulator += dt;
            while (accumulator >= .12f && !env.done) {
                accumulator -= .12f;
                if (available) {
                    session.reflectionState = env;
                    reflection = challenge ? rival.reflectPersonal(env) : reflect(agent, env);
                    reflectedAt = env.ticks;
                }
                if (ai)
                    lastAction = reflection.chosen;
                else {
                    const bool left = sf::Keyboard::isKeyPressed(sf::Keyboard::Key::Left) ||
                                      sf::Keyboard::isKeyPressed(sf::Keyboard::Key::A);
                    const bool right = sf::Keyboard::isKeyPressed(sf::Keyboard::Key::Right) ||
                                       sf::Keyboard::isKeyPressed(sf::Keyboard::Key::D);
                    lastAction = left == right ? 1 : (left ? 0 : 2);
                }
                const auto before = env;
                const float reward = env.step(lastAction);
                if (sharedArcade || challenge) {
                    bool human = challenge ? rival.phase == ArcadeRival::Human : !ai;
                    rival.record(before, lastAction, reward, env, human);
                    if (human && (rival.humanSteps % 32 == 0 || env.done))
                        rival.save(session.profile);
                    if (env.done && challenge) {
                        if (human)
                            rival.humanFinished(env.score);
                        else
                            rival.aiFinished(env.score);
                    }
                }

                history.insert(history.begin(), "t" + std::to_string(reflectedAt) + "  " +
                                                    actionNames[lastAction] + "  retour " +
                                                    numeric(reward));
                if (history.size() > 4)
                    history.pop_back();
                if (env.score != previousScore) {
                    flash = .3f;
                    previousScore = env.score;
                }
            }
        }
        if (env.done && !paused) {
            if (rival.phase == ArcadeRival::Human) {
                rival.wait += dt;
                if (rival.wait > 1.5f) {
                    rival.phase = ArcadeRival::AI;
                    ai = true;
                    env.reset(rival.roundSeed);
                    accumulator = 0;
                    lastAction = 1;
                    session.updateReflection();
                }
            } else if (rival.phase == ArcadeRival::Demo && ai) {
                gameOverWait += dt;
                if (gameOverWait > 3.5f)
                    session.reset();
            }
        }
        visualPlayer += (float(env.player) - visualPlayer) * std::min(1.f, dt * 22);
        window.clear(ink);
        for (int i = 0; i < 90; ++i) {
            const float x = float((i * 137 + 47) % 1280),
                        y = std::fmod(float(i * 97) + elapsed * (3 + i % 5), 820.f);
            circle(window, x, y, i % 4 == 0 ? 1.4f : .8f,
                   {90, 121, 178, static_cast<std::uint8_t>(50 + i % 100)});
        }
        text(window, font, "MÍMIR  /  ARCADE LAB  /  6 JEUX", 34, 19, 12, cyan);
        text(window, font, gameTitle(env.game), 32, 40, 34);
        selectors();
        text(window, font,
             rally ? "Renvoyer la balle · Rebonds · 15 renvois pour gagner"
                   : "Trajectoires mobiles · Boucliers · Combos · Trois vies",
             34, 88, 15, {142, 159, 191});
        panel(window, 32, 126, 570, 630, {13, 22, 42}, {45, 67, 98});
        if (rally) {
            panel(window, 55, 146, 524, 566, {12, 30, 49}, {40, 78, 102});
            for (int dash = 0; dash < 12; ++dash)
                panel(window, 62 + dash * 43, 416, 23, 2, {29, 64, 85}, {29, 64, 85});
            panel(window, 62, 164, 510, 5, violet, violet);
            const float px = 62 + env.paddle * 510;
            panel(window, px - 66, 666, 132, 13, cyan, cyan);
            circle(window, 62 + env.ballX * 510, 164 + env.ballY * 550, 12, {255, 208, 100, 28});
            circle(window, 62 + env.ballX * 510, 164 + env.ballY * 550, 7, gold);
            if (available && !env.done) {
                const auto &path = reflection.candidates[reflection.chosen].path;
                auto preview = session.reflectionState;
                for (size_t i = 0; i < path.size() && !preview.done; ++i) {
                    preview.step(path[i], false);
                    circle(window, 62 + preview.ballX * 510, 164 + preview.ballY * 550, 6,
                           {74, 238, 224, 65});
                    text(window, font, std::to_string(i + 1), 70 + preview.ballX * 510,
                         156 + preview.ballY * 550, 11, cyan);
                }
            }
            text(window, font, "15 renvois · 3 vies · vitesse progressive", 82, 728, 13,
                 {147, 173, 198});
        } else {
            for (int lane = 0; lane < lanes; ++lane) {
                panel(window, 55 + lane * 105, 146, 94, 565,
                      lane == env.player ? sf::Color{21, 46, 61} : sf::Color{16, 27, 47},
                      {25, 39, 61});
                for (int dash = 0; dash < 14; ++dash)
                    panel(window, 101 + lane * 105, 155 + dash * 38, 1, 10, {38, 55, 77},
                          {38, 55, 77});
            }
            for (const auto &object : env.objects) {
                if (!object.active)
                    continue;
                const float x = 102 + object.column * 105;
                const float progress = std::clamp(
                    (fallTicks - object.remaining + (paused ? 0.f : accumulator / .12f)) /
                        fallTicks,
                    0.f, 1.f);
                const float y = 166 + progress * 490;
                if (object.kind == Kind::Meteor) {
                    for (int i = 4; i > 0; --i)
                        circle(window, x, y - i * 10, 15.f - i * 2,
                               {255, 91, 124, static_cast<std::uint8_t>(65 - i * 10)});
                    sf::CircleShape rock(18, 7);
                    rock.setOrigin({18, 18});
                    rock.setPosition({x, y});
                    rock.setRotation(sf::radians(elapsed * 1.8f));
                    rock.setFillColor(red);
                    window.draw(rock);
                    circle(window, x - 5, y - 4, 4, {132, 40, 69});
                    circle(window, x + 5, y + 6, 3, {132, 40, 69});
                } else if (object.kind == Kind::Star)
                    starShape(window, x, y, elapsed * .8f);
                else {
                    sf::CircleShape bonus(17, 6);
                    bonus.setOrigin({17, 17});
                    bonus.setPosition({x, y});
                    bonus.setFillColor(violet);
                    window.draw(bonus);
                    text(window, font, "+", x - 7, y - 15, 22, ink);
                }
                text(window, font,
                     std::to_string(object.remaining) + "t" +
                         (object.velocity > 0   ? " →"
                          : object.velocity < 0 ? " ←"
                                                : ""),
                     x - 19, y + 24, 11, {174, 190, 214});
            }
            const float shipX = 102 + visualPlayer * 105;
            if (env.shield) {
                sf::CircleShape ring(31);
                ring.setOrigin({31, 31});
                ring.setPosition({shipX, 680});
                ring.setFillColor({162, 139, 255, 20});
                ring.setOutlineColor(violet);
                ring.setOutlineThickness(2);
                window.draw(ring);
            }
            sf::ConvexShape ship(6);
            const std::array<sf::Vector2f, 6> points = {
                sf::Vector2f{0, -21}, {25, 13}, {11, 8}, {0, 13}, {-11, 8}, {-25, 13}};
            for (size_t i = 0; i < points.size(); ++i)
                ship.setPoint(i, points[i]);
            ship.setPosition({shipX, 680});
            ship.setFillColor(flash > 0 ? gold : cyan);
            window.draw(ship);
            circle(window, shipX, 703, 3 + 2 * std::sin(elapsed * 30), violet);
            if (available && !env.done) {
                const auto &route = reflection.candidates[reflection.chosen].path;
                int lane = reflection.startLane;
                for (size_t i = 0; i < route.size(); ++i) {
                    lane = std::clamp(lane + route[i] - 1, 0, lanes - 1);
                    circle(window, 102 + lane * 105, 640 - i * 20, 8, {74, 238, 224, 55});
                    text(window, font, std::to_string(i + 1), 98 + lane * 105, 632 - i * 20, 11,
                         cyan);
                }
            }
            for (int lane = 0; lane < lanes; ++lane)
                text(window, font, "0" + std::to_string(lane + 1), 84 + lane * 105, 727, 11,
                     {100, 124, 156});
        }
        panel(window, 622, 126, 270, 630, {15, 23, 42});
        text(window, font,
             challenge ? (rival.phase == ArcadeRival::Human    ? "DÉFI / VOTRE TOUR"
                          : rival.phase == ArcadeRival::Result ? "RÉSULTAT DU DÉFI"
                                                               : "DÉFI / TOUR DE L’IA")
                       : "DÉMO / IA MÍMIR",
             642, 145, 15, ai ? cyan : gold);
        text(window, font, "SCORE", 642, 182, 11, {132, 151, 182});
        text(window, font, std::to_string(env.score), 642, 197, 38);
        text(window, font, "VIES", 642, 259, 11, {132, 151, 182});
        for (int i = 0; i < 3; ++i)
            circle(window, 714 + i * 25, 268, 7, i < env.health ? red : sf::Color{52, 47, 64});
        text(window, font,
             rally ? "Renvois  " + std::to_string(env.stars) + " / 15"
                   : "Boucliers  " + std::to_string(env.shield) + " / 2",
             642, 292, 14, violet);
        text(window, font,
             rally ? "Vitesse  " + numeric(std::abs(env.ballVY) * 100, 1)
                   : "Combo  ×" + std::to_string(env.combo),
             642, 321, 15, gold);
        text(window, font,
             rally ? "Touches  " + std::to_string(env.waves)
                   : "Objets résolus  " + std::to_string(env.waves) + " / 45",
             642, 362, 13);
        text(window, font,
             rally ? "Balles perdues  " + std::to_string(env.missed)
                   : "Étoiles    " + std::to_string(env.stars) + "   /   ratées " +
                         std::to_string(env.missed),
             642, 397, 13);
        text(window, font,
             std::string(rally ? "Vies perdues   " : "Impacts   ") + std::to_string(env.hits), 642,
             428, 13, red);
        text(window, font,
             rally ? "Objectif : tenir les échanges"
                   : "Protégés  " + std::to_string(env.shieldBlocks),
             642, 459, 13, violet);
        text(window, font, "ACTION EXÉCUTÉE", 642, 506, 11, {132, 151, 182});
        text(window, font, actionNames[lastAction], 642, 527, 21, cyan);
        panel(window, 642, 574, 232, 46, {26, 45, 64}, cyan);
        text(window, font, challenge ? "TAB  →  RETOUR À LA DÉMO" : "TAB  →  DÉFI CONTRE L’IA", 653,
             590, 11, cyan);
        panel(window, 642, 634, 232, 46, {30, 34, 57}, violet);
        text(window, font, "R  →  NOUVELLE PARTIE", 653, 650, 11, violet);
        if (challenge) {
            text(window, font,
                 "VOUS / IA : " +
                     std::to_string(rival.phase == ArcadeRival::Human ? env.score
                                                                      : rival.humanScore) +
                     " / " +
                     std::to_string(rival.phase == ArcadeRival::AI ? env.score : rival.aiScore),
                 642, 704, 12, gold);
            text(window, font,
                 "Victoires " + std::to_string(rival.humanWins) + " / " +
                     std::to_string(rival.aiWins) + "  ·  appris " +
                     std::to_string(rival.humanSteps),
                 642, 727, 11, cyan);
        } else if (!summary.empty()) {
            text(window, font, "SCORE MOYEN EN TEST", 642, 705, 10, {132, 151, 182});
            text(window, font,
                 numeric(summary.at("trained").at("mean_score"), 1) + " / hasard " +
                     numeric(summary.at("random").at("mean_score"), 1),
                 642, 725, 13, cyan);
        }
        panel(window, 912, 126, 336, 630, {16, 24, 43});
        text(window, font, "RÉFLEXION DU PILOTE", 932, 145, 18, cyan);
        text(window, font, "Projection : 3 pas · 39 branches max.", 932, 177, 12, {158, 175, 203});
        text(window, font,
             rally ? "Balle visible + valeur apprise Mímir"
                   : "Objets visibles + valeur apprise Mímir",
             932, 198, 11, {158, 175, 203});
        text(window, font,
             challenge ? "Appris : " + std::to_string(rival.humanSteps) + " choix · " +
                             std::to_string(rival.learner.updates) + " gradients"
                       : "État t" + std::to_string(reflectedAt) +
                             (ai ? " · décision IA" : " · proposition IA"),
             932, 223, 12, violet);
        if (available) {
            for (int action = 0; action < actionCount; ++action) {
                const auto &c = reflection.candidates[action];
                const float y = 255 + action * 103;
                const bool chosen = action == reflection.chosen;
                panel(window, 930, y, 300, 94,
                      chosen ? sf::Color{22, 53, 62} : sf::Color{22, 32, 52},
                      chosen ? cyan : sf::Color{38, 49, 77});
                text(window, font, std::string(chosen ? "●  " : "   ") + actionNames[action], 941,
                     y + 8, 13, chosen ? cyan : sf::Color{195, 206, 227});
                text(window, font,
                     "Score " + numeric(c.score) + "  |  Q " + numeric(reflection.rawQ[action]),
                     941, y + 31, 12);
                text(window, font,
                     "Visible " + numeric(c.visibleReturn) + " + suite " + numeric(c.neuralTail) +
                         (challenge ? " style " + numeric(c.personalBias) : ""),
                     941, y + 51, 11, {158, 175, 203});
                text(window, font,
                     std::string(rally ? "Renvois +" : "Étoiles +") + std::to_string(c.stars) +
                         " · dégâts " + std::to_string(c.impacts) +
                         (rally ? std::string{} : " · bouclier -" + std::to_string(c.blocks)),
                     941, y + 71, 11, c.impacts ? red : gold);
            }
            text(window, font, "Choix : " + std::string(actionNames[reflection.chosen]), 932, 575,
                 16, cyan);
            text(window, font, "Écart entre les deux meilleurs : " + numeric(reflection.margin, 3),
                 932, 604, 11, violet);
            text(window, font, "Score = retour projeté, pas une probabilité.", 932, 628, 10,
                 {158, 175, 203});
            text(window, font,
                 rally ? "Le prochain service est inconnu." : "Les prochains spawns sont inconnus.",
                 932, 648, 11, {158, 175, 203});
            text(window, font, "DERNIÈRES ACTIONS / RETOURS OBSERVÉS", 932, 679, 10,
                 {132, 151, 182});
            for (size_t i = 0; i < history.size(); ++i)
                text(window, font, history[i], 932, 699 + i * 13, 10, {174, 191, 215});
        } else
            text(window, font, "Entraîner le modèle pour voir ses évaluations.", 932, 270, 11,
                 {158, 175, 203});
        text(
            window, font,
            "F1–F10   Jeux     ← →   Déplacer     ESPACE   Pause     TAB   Défi / démo     R   Rejouer     N   Nouveau rival",
            34, 782, 13, {132, 151, 182});
        if (paused || env.done) {
            panel(window, 87, 306, 462, 168, {12, 20, 38, 245}, paused ? violet : gold);
            text(window, font,
                 paused                               ? "PAUSE"
                 : rival.phase == ArcadeRival::Result ? rival.outcome()
                 : rival.phase == ArcadeRival::Human  ? "L’IA VA VOUS DÉFIER"
                 : env.health == 0                    ? "PARTIE PERDUE"
                 : rally                              ? "MATCH TERMINÉ"
                                                      : "SECTEUR TERMINÉ",
                 110, 330, 26, paused ? violet : gold);
            text(window, font,
                 paused      ? "ESPACE pour reprendre"
                 : challenge ? "Vous " + std::to_string(rival.humanScore) + " / IA " +
                                   std::to_string(rival.aiScore)
                             : "Score : " + std::to_string(env.score),
                 110, 380, 20);
            text(window, font,
                 paused ? "La réflexion reste visible à droite."
                        : "R pour rejouer · TAB pour changer de pilote",
                 110, 423, 12, {142, 159, 191});
        }
        present();
    }
    json saved = json::array();
    for (const auto &state : sessions) {
        if (!sharedArcade)
            require(state->agent.fingerprint() == state->fingerprint,
                    "Les poids ont change pendant le jeu");
        saved.push_back({{"game", gameTitle(state->env.game)},
                         {"ticks", state->env.ticks},
                         {"score", state->env.score},
                         {"paused", state->paused},
                         {"ai", state->ai},
                         {"game_seed", state->gameSeed},
                         {"weights_frozen", !sharedArcade},
                         {"policy_fingerprint", state->agent.fingerprint()},
                         {"personal", state->rival->report()}});
        if (state->rival->humanSteps || state->rival->aiSteps)
            state->rival->save(state->profile);
    }
    for (size_t i = 0; i < boards.size(); ++i)
        if (boards[i] && (boards[i]->totalMoves || boards[i]->style->observations))
            saveBoard(i);
    for (int m = 0; m < 7; ++m)
        if (walkers[m] && walkers[m]->totalSteps)
            walkers[m]->save(walkerPath(m));
    if (pacman && pacman->totalSteps)
        pacman->save(personalPath(o, Game::Pacman));
    if (snake && snake->totalSteps)
        snake->save(personalPath(o, Game::Snake));
    if (breakout && breakout->totalSteps)
        breakout->save(personalPath(o, Game::Breakout));
    sharedArcade->save(commonRoot);
    json live = json::array();
    for (const auto &b : boards)
        if (b)
            live.push_back(b->report());
    if (selected == 8) {
        std::cout << "ARCADE_PLAY_COMPLETE "
                  << json{{"shared_model", sharedArcade->report()},
                          {"game", "BREAKOUT"},
                          {"breakout", breakout->report()},
                          {"switches", switches},
                          {"sessions", saved},
                          {"board_sessions", live},
                          {"frames", rendered}}
                         .dump()
                  << '\n';
        return;
    }
    if (selected == 7) {
        std::cout << "ARCADE_PLAY_COMPLETE "
                  << json{{"shared_model", sharedArcade->report()},
                          {"game", "LOCOMOTION"},
                          {"locomotion", walkers[morphology]->report()},
                          {"frames", rendered}}
                         .dump()
                  << '\n';
        return;
    }
    if (selected == 6) {
        std::cout << "ARCADE_PLAY_COMPLETE "
                  << json{{"shared_model", sharedArcade->report()},
                          {"game", "PACMAN"},
                          {"pacman", pacman->report()},
                          {"sessions", saved},
                          {"board_sessions", live},
                          {"frames", rendered}}
                         .dump()
                  << '\n';
        return;
    }
    if (selected == 5) {
        std::cout << "ARCADE_PLAY_COMPLETE "
                  << json{{"shared_model", sharedArcade->report()},
                          {"game", "SNAKE"},
                          {"snake", snake->report()},
                          {"sessions", saved},
                          {"board_sessions", live},
                          {"frames", rendered}}
                         .dump()
                  << '\n';
        return;
    }
    if (selected >= 2) {
        std::cout << "ARCADE_PLAY_COMPLETE "
                  << json{{"shared_model", sharedArcade->report()},
                          {"game", gameTitle(Game(selected))},
                          {"switches", switches},
                          {"sessions", saved},
                          {"board_sessions", live},
                          {"snake", snake ? snake->report() : json(nullptr)},
                          {"breakout", breakout ? breakout->report() : json(nullptr)},
                          {"frames", rendered},
                          {"live_training", true}}
                         .dump()
                  << '\n';
        return;
    }
    const auto &last = *sessions[selected];
    std::cout << "ARCADE_PLAY_COMPLETE "
              << json{{"shared_model", sharedArcade->report()},
                      {"game", gameTitle(last.env.game)},
                      {"switches", switches},
                      {"sessions", saved},
                      {"board_sessions", live},
                      {"snake", snake ? snake->report() : json(nullptr)},
                      {"breakout", breakout ? breakout->report() : json(nullptr)},
                      {"ai", last.ai},
                      {"paused", last.paused},
                      {"game_seed", last.gameSeed},
                      {"score", last.env.score},
                      {"frames", rendered},
                      {"policy_fingerprint", last.agent.fingerprint()},
                      {"weights_frozen", !sharedArcade},
                      {"reflection", (last.available || last.rival->phase != ArcadeRival::Demo)
                                         ? last.reflection.toJson()
                                         : json(nullptr)}}
                     .dump()
              << '\n';
}

#else
void play(const Options &) {
    throw std::runtime_error(
        "Ce binaire sans interface necessite --train, --evaluate ou --self-test");
}
#endif

} // namespace

int main(int argc, char **argv) {
    framework_log_set_stream(&std::clog, std::getenv("MIMIR_ARCADE_VERBOSE") != nullptr);
    try {
        // Release native tensors before process-wide allocator singletons are
        // destroyed; the shared owner must not survive until static teardown.
        struct SharedLifetime {
            ~SharedLifetime() { sharedArcade.reset(); }
        } sharedLifetime;
        const Options o = parse(argc, argv);
        if (o.selfTest)
            selfTest();
        else {
            sharedArcade = std::make_shared<SharedArcadeModel>(o.seed);
            const auto commonRoot = o.playerProfile / "shared-v1" / "model";
            if (fs::exists(commonRoot / "latest.json"))
                sharedArcade->load(commonRoot);
            if (o.training)
                trainShared(o.out, commonRoot, o.steps, o.seed, o.resume, o.game);
            else if (o.evaluation) {
                Agent agent(o.seed, o.game);
                require(sharedArcade->loaded, "Aucun modele commun sauvegarde a evaluer");
                const auto before = agent.fingerprint();
                std::cout << json{{"trained", evaluate(&agent, 200, 2000000, true).toJson()},
                                  {"raw_dqn", evaluate(&agent, 200, 2000000).toJson()},
                                  {"random",
                                   evaluate(nullptr, 200, 2000000, false, o.game).toJson()}}
                                 .dump(2)
                          << '\n';
                require(before == agent.fingerprint(), "Evaluation non gelee");
            } else
                play(o);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[arcade] " << e.what() << '\n';
        return 1;
    }
}
