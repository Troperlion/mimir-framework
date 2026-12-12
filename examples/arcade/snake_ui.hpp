#pragma once
#include "snake.hpp"
#include "board_ui.hpp"
namespace arcade {
inline void drawSnake(sf::RenderTarget &t, const sf::Font &font, const SnakeSession &s) {
    const sf::Color cyan{74, 238, 224}, gold{255, 208, 100}, red{255, 105, 128},
        violet{162, 139, 255};
    boardText(t, font, "MÍMIR / ESSAIS ET ERREURS", 34, 19, 12, cyan);
    boardText(t, font, "SNAKE", 32, 40, 34);
    boardText(t, font, "Essayer · Récompenser · Corriger · Recommencer", 34, 88, 14,
              {145, 166, 197});
    boardBox(t, 32, 126, 570, 630, {14, 25, 41});
    const float cell = 42, left = 65, top = 151;
    for (int y = 0; y < SnakeWorld::size; ++y)
        for (int x = 0; x < SnakeWorld::size; ++x)
            boardBox(t, left + x * cell, top + y * cell, cell - 1, cell - 1, {19, 35, 49},
                     {24, 43, 57});
    if (s.world.food >= 0) {
        int p = s.world.food;
        sf::CircleShape apple(12);
        apple.setOrigin({12, 12});
        apple.setPosition({left + (p % 12 + .5f) * cell, top + (p / 12 + .5f) * cell});
        apple.setFillColor(gold);
        t.draw(apple);
    }
    for (size_t i = s.world.body.size(); i > 0; --i) {
        int p = s.world.body[i - 1];
        boardBox(t, left + (p % 12) * cell + 3, top + (p / 12) * cell + 3, cell - 7, cell - 7,
                 i == 1 ? (s.world.done ? red : cyan) : sf::Color{34, 132, 119}, {53, 187, 168});
    }
    int head = s.world.body.front();
    float hx = left + (head % 12 + .5f) * cell, hy = top + (head / 12 + .5f) * cell;
    boardText(t, font,
              s.world.direction == 0   ? "→"
              : s.world.direction == 1 ? "↓"
              : s.world.direction == 2 ? "←"
                                       : "↑",
              hx - 10, hy - 16, 23, {12, 27, 36});
    boardText(t, font, "Nourriture +5 · Collision −5 · Boucle −2", 65, 682, 14, gold);
    boardText(t, font,
              s.world.done ? s.world.reason
              : s.human    ? "Vous jouez ; le modèle observe et apprend."
                           : "Le réseau choisit et découvre ses erreurs.",
              65, 714, 13, {145, 166, 197});
    boardBox(t, 622, 126, 270, 630, {15, 23, 42});
    boardText(t, font,
              s.paused  ? "ESSAIS EN PAUSE"
              : s.human ? "VOUS / APPRENTISSAGE"
                        : "IA / TRY AND RETRIES",
              640, 145, 15, s.paused ? violet : cyan);
    boardText(t, font, "Essai   " + std::to_string(s.attempts), 640, 185, 24);
    boardText(t, font, "Essais terminés   " + std::to_string(s.completed), 640, 222, 13);
    boardText(t, font,
              "Vous / IA : " + (s.humanBest < 0 ? std::string("—") : std::to_string(s.humanBest)) +
                  " / " + std::to_string(s.aiBest),
              640, 243, 11, {145, 166, 197});
    boardText(t, font, "Pommes   " + std::to_string(s.world.score), 640, 258, 21, gold);
    boardText(t, font, "Record   " + std::to_string(s.best), 640, 292, 16, cyan);
    boardText(t, font,
              "Pas / gradients   " + std::to_string(s.totalSteps) + " / " +
                  std::to_string(s.updates),
              640, 331, 13);
    boardText(t, font, "Perte TD   " + boardNumber(s.emaLoss), 640, 362, 14, violet);
    boardText(t, font, "Exploration   " + boardNumber(s.epsilon() * 100, 1) + " %", 640, 394, 14);
    boardText(t, font, "Vitesse   " + boardNumber(s.rate, 0) + " pas / s", 640, 427, 14);
    boardText(t, font, "+ / − : accélérer les essais", 640, 453, 11, {145, 166, 197});
    boardBox(t, 640, 490, 232, 42, {26, 45, 64}, cyan);
    boardText(t, font, s.paused ? "ESPACE : DÉMARRER / REPRENDRE" : "ESPACE : PAUSE", 651, 504, 11,
              cyan);
    boardBox(t, 640, 544, 232, 42, {28, 40, 58});
    boardText(t, font, s.human ? "TAB : AUTO-APPRENTISSAGE IA" : "TAB : JOUER AU CLAVIER", 651, 558,
              11);
    boardBox(t, 640, 598, 232, 42, {30, 34, 57}, violet);
    boardText(t, font, "S : UN PAS D’APPRENTISSAGE", 651, 612, 11, violet);
    boardText(t, font, "R : nouvel essai, mêmes poids", 640, 665, 11);
    boardText(t, font, "N : modèle commun neuf pour tous", 640, 690, 11, gold);
    boardText(t, font,
              s.loaded ? "Essais et apprentissage repris" : "Départ neuf, sans préentraînement",
              640, 725, 11, {145, 166, 197});
    boardBox(t, 912, 126, 336, 630, {16, 24, 43});
    boardText(t, font, "RÉFLEXION DU MODÈLE MÍMIR", 930, 145, 17, cyan);
    boardText(t, font, "Q commun · replay · récompenses", 930, 179, 12, {145, 166, 197});
    boardText(t, font, "Anticipation : 4 coups, pomme visible.", 930, 201, 11, {145, 166, 197});
    const char *labels[] = {"TOURNER À GAUCHE", "TOUT DROIT", "TOURNER À DROITE"};
    const auto obs = s.decisionObservation.empty() ? s.world.observe() : s.decisionObservation;
    const int danger[] = {2, 0, 1};
    const int proposed = int(std::max_element(s.scores.begin(), s.scores.end()) - s.scores.begin());
    for (int action = 0; action < 3; ++action) {
        float y = 239 + action * 80;
        bool chosen = action == (s.hasDecision ? s.lastAction : proposed);
        boardBox(t, 930, y, 300, 70, chosen ? sf::Color{22, 53, 62} : sf::Color{22, 32, 52},
                 chosen ? cyan : sf::Color{42, 59, 83});
        boardText(t, font, labels[action], 941, y + 8, 12,
                  chosen ? cyan : sf::Color{219, 230, 244});
        boardText(t, font,
                  "Q " + boardNumber(s.q[action]) + " · prévu " + boardNumber(s.scores[action]),
                  941, y + 30, 11);
        boardText(t, font,
                  obs[danger[action]] ? "Danger immédiat observé" : "Pas de collision immédiate",
                  941, y + 49, 11, obs[danger[action]] ? red : sf::Color{145, 166, 197});
    }
    boardText(t, font,
              !s.hasDecision ? "Proposition, en attente d’un pas"
              : s.human      ? "Choix humain observé"
              : s.exploring  ? "Choix exploratoire (essai)"
                             : "Choix estimé le plus rentable",
              930, 506, 13, gold);
    boardText(t, font, "Dernière récompense : " + boardNumber(s.lastReward, 2), 930, 539, 12);
    boardText(t, font, "Perte observée au fil des mises à jour", 930, 575, 11, violet);
    if (s.losses.size() > 1) {
        float maximum = .001f;
        for (float loss : s.losses)
            maximum = std::max(maximum, loss);
        sf::VertexArray plot(sf::PrimitiveType::LineStrip, s.losses.size());
        for (size_t i = 0; i < s.losses.size(); ++i) {
            plot[i].position = {935 + 290.f * i / (s.losses.size() - 1),
                                650 - 45 * s.losses[i] / maximum};
            plot[i].color = cyan;
        }
        t.draw(plot);
    }
    boardText(t, font, "Après l’échec, seuls le serpent et", 930, 682, 12, {145, 166, 197});
    boardText(t, font, "la nourriture sont réinitialisés.", 930, 705, 12, {145, 166, 197});
    boardText(t, font, "Les poids et expériences sont gardés.", 930, 728, 11, {145, 166, 197});
    if (s.world.done || s.paused) {
        boardBox(t, 110, 331, 414, 113, {12, 20, 38, 240}, s.paused ? violet : red);
        boardText(t, font,
                  s.paused      ? "PAUSE"
                  : s.world.won ? "GRILLE REMPLIE"
                                : "ÉCHEC → NOUVEL ESSAI",
                  132, 347, 23, s.paused ? violet : red);
        boardText(t, font,
                  s.paused  ? "ESPACE pour regarder l’apprentissage"
                  : s.human ? "R pour recommencer, sans oublier"
                            : "Le modèle conserve ce qu’il vient d’apprendre.",
                  132, 395, 12);
    }
    boardText(
        t, font,
        "F1–F10 : jeux    ESPACE : live/pause    S : un pas    TAB : humain/IA    FLÈCHES : jouer    R : réessayer    N : poids neufs",
        34, 782, 12, {145, 166, 197});
}
} // namespace arcade
