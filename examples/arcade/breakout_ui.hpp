#pragma once
#include "breakout.hpp"
#include "board_ui.hpp"

namespace arcade {
namespace BreakoutView {
inline constexpr float left = 56.f, top = 148.f, size = 522.f;
}

inline void drawBreakout(sf::RenderTarget &target, const sf::Font &font,
                         const BreakoutSession &session) {
    const auto &world = session.world;
    const sf::Color cyan{74, 238, 224}, gold{255, 208, 100}, violet{162, 139, 255};
    const sf::Color muted{145, 166, 197}, field{9, 17, 31};
    const auto point = [](float x, float y) {
        return sf::Vector2f{BreakoutView::left + x * BreakoutView::size,
                            BreakoutView::top + y * BreakoutView::size};
    };
    const auto circle = [&](sf::Vector2f position, float radius, sf::Color color) {
        sf::CircleShape shape(radius);
        shape.setOrigin({radius, radius});
        shape.setPosition(position);
        shape.setFillColor(color);
        target.draw(shape);
    };

    boardText(target, font, "MÍMIR / ARCADE LAB", 34, 19, 12, cyan);
    boardText(target, font, "CASSE-BRIQUE", 32, 40, 34);
    boardText(target, font, "50 briques · Trois vies · Un rebond peut tout changer", 34, 88, 14,
              muted);
    boardBox(target, 32, 126, 570, 630, {14, 25, 41});
    boardBox(target, BreakoutView::left, BreakoutView::top, BreakoutView::size, BreakoutView::size,
             field, {37, 65, 84});
    // The world uses a square normalized court; every visible collision surface
    // is mapped through the same coordinates, including the paddle's top face.
    boardBox(target, BreakoutView::left, BreakoutView::top, 2, BreakoutView::size, {48, 118, 139},
             {48, 118, 139});
    boardBox(target, BreakoutView::left + BreakoutView::size - 2, BreakoutView::top, 2,
             BreakoutView::size, {48, 118, 139}, {48, 118, 139});
    boardBox(target, BreakoutView::left, BreakoutView::top, BreakoutView::size, 2, {48, 118, 139},
             {48, 118, 139});
    for (int dash = 0; dash < 20; ++dash)
        boardBox(target, BreakoutView::left + dash * BreakoutView::size / 20.f + 4,
                 BreakoutView::top + BreakoutView::size - 2, BreakoutView::size / 20.f - 8, 1,
                 {123, 52, 73}, {123, 52, 73});

    const std::array<sf::Color, BreakoutWorld::rows> rows{
        {{255, 103, 143}, {255, 156, 107}, {255, 211, 111}, {87, 224, 175}, {94, 167, 255}}};
    for (int index = 0; index < BreakoutWorld::count; ++index) {
        if (!world.bricks[index])
            continue;
        const auto color = rows[index / BreakoutWorld::cols];
        const auto position = point(BreakoutWorld::brickX(index), BreakoutWorld::brickY(index));
        const float width = BreakoutWorld::brickWidth * BreakoutView::size;
        const float height = BreakoutWorld::brickHeight * BreakoutView::size;
        boardBox(target, position.x, position.y, width, height, color,
                 {color.r, color.g, color.b, 160});
        boardBox(target, position.x + 2, position.y + 2, width - 4, 2, {255, 255, 255, 85},
                 {255, 255, 255, 40});
        boardBox(target, position.x + 2, position.y + height - 3, width - 4, 1, {27, 39, 58, 80},
                 {27, 39, 58, 40});
    }

    const auto paddle = point(world.paddle - BreakoutWorld::paddleHalf, BreakoutWorld::paddleY);
    const float paddleWidth = 2 * BreakoutWorld::paddleHalf * BreakoutView::size;
    const float paddleHeight = BreakoutWorld::paddleHeight * BreakoutView::size;
    boardBox(target, paddle.x - 3, paddle.y - 2, paddleWidth + 6, paddleHeight + 4,
             {55, 185, 184, 30}, {55, 185, 184, 50});
    boardBox(target, paddle.x, paddle.y, paddleWidth, paddleHeight, cyan, {173, 255, 244});
    boardBox(target, paddle.x + paddleWidth * .4f, paddle.y + 2, paddleWidth * .2f,
             paddleHeight - 4, {203, 255, 248}, {203, 255, 248});
    if (world.ballY >= -BreakoutWorld::radius && world.ballY <= 1 + BreakoutWorld::radius) {
        const auto ball = point(world.ballX, world.ballY);
        circle(ball, BreakoutWorld::radius * BreakoutView::size + 4, {74, 238, 224, 40});
        circle(ball, BreakoutWorld::radius * BreakoutView::size, {246, 254, 255});
    }
    boardText(target, font, "VIES", 59, 682, 11, muted);
    for (int life = 0; life < 3; ++life)
        circle({105.f + life * 20, 690.f}, 5, life < world.lives ? cyan : sf::Color{40, 57, 76});
    boardText(target, font,
              "BRIQUES  " + std::to_string(world.remaining) + " / " +
                  std::to_string(BreakoutWorld::count),
              342, 680, 14, gold);
    boardText(target, font,
              session.human ? "← → ou souris : déplacer votre raquette"
                            : "Le modèle essaie des commandes et apprend leurs effets.",
              59, 709, 12, muted);
    boardText(target, font,
              world.done ? world.reason : "Renvois, briques et vies déterminent les récompenses.",
              59, 735, 11, world.done ? gold : muted);

    boardBox(target, 622, 126, 270, 630, {15, 23, 42});
    boardText(target, font,
              session.paused  ? "EN PAUSE"
              : session.human ? "VOUS / APPRENTISSAGE"
                              : "IA / APPRENTISSAGE LIVE",
              640, 145, 14, session.paused ? violet : cyan);
    boardText(target, font, "Score  " + std::to_string(world.score), 640, 184, 28, gold);
    boardText(target, font, "Record  " + std::to_string(session.best), 640, 228, 17, cyan);
    boardText(target, font,
              "Essai " + std::to_string(session.attempts) + " · Finis " +
                  std::to_string(session.completed),
              640, 266, 13);
    boardText(target, font, "Pas / gradients", 640, 307, 12, muted);
    boardText(target, font,
              std::to_string(session.totalSteps) + " / " + std::to_string(session.updates), 640,
              327, 16);
    boardText(target, font, "Perte TD  " + boardNumber(session.emaLoss), 640, 364, 13, violet);
    boardText(target, font, "Exploration  " + boardNumber(session.epsilon() * 100, 1) + " %", 640,
              398, 13);
    boardText(target, font, "Vitesse  " + boardNumber(session.rate, 0) + " pas / s", 640, 432, 13);
    boardText(target, font, "+ / − : régler la vitesse", 640, 459, 11, muted);
    boardBox(target, 640, 490, 232, 42, {26, 45, 64}, cyan);
    boardText(target, font, session.paused ? "ESPACE : DÉMARRER / REPRENDRE" : "ESPACE : PAUSE",
              650, 504, 11, cyan);
    boardBox(target, 640, 544, 232, 42, {28, 40, 58});
    boardText(target, font, session.human ? "TAB : PILOTAGE IA" : "TAB : JOUER VOUS-MÊME", 650, 558,
              11);
    boardBox(target, 640, 598, 232, 42, {30, 34, 57}, violet);
    boardText(target, font, "S : UN PAS D’APPRENTISSAGE", 650, 612, 11, violet);
    boardText(target, font, "R : nouvel essai, mêmes poids", 640, 665, 11);
    boardText(target, font, "N : modèle commun neuf pour tous", 640, 690, 11, gold);
    boardText(target, font,
              session.loaded ? "Apprentissage repris" : "Départ neuf, sans préentraînement", 640,
              725, 11, muted);

    boardBox(target, 912, 126, 336, 630, {16, 24, 43});
    boardText(target, font, "DÉCISIONS DU MODÈLE", 930, 145, 17, cyan);
    boardText(target, font, "Q commun · mémoire des expériences", 930, 179, 12, muted);
    boardText(target, font, "Gain estimé pour chaque commande", 930, 201, 11, muted);
    const char *labels[] = {"GAUCHE", "ATTENDRE", "DROITE"};
    const int proposed = int(std::max_element(session.scores.begin(), session.scores.end()) -
                             session.scores.begin());
    const int selected = session.hasDecision ? session.lastAction : proposed;
    const float minimum = *std::min_element(session.scores.begin(), session.scores.end());
    const float maximum = *std::max_element(session.scores.begin(), session.scores.end());
    for (int action = 0; action < 3; ++action) {
        const float y = 237 + action * 80;
        const bool chosen = action == selected;
        boardBox(target, 930, y, 300, 70, chosen ? sf::Color{22, 53, 62} : sf::Color{22, 32, 52},
                 chosen ? cyan : sf::Color{42, 59, 83});
        boardText(target, font, labels[action], 942, y + 8, 13,
                  chosen ? cyan : sf::Color{219, 230, 244});
        boardText(target, font,
                  "Q " + boardNumber(session.q[action]) + " · score " +
                      boardNumber(session.scores[action]),
                  942, y + 31, 11);
        const float fraction =
            maximum > minimum ? (session.scores[action] - minimum) / (maximum - minimum) : .5f;
        boardBox(target, 942, y + 56, 274, 3, {36, 50, 68}, {36, 50, 68});
        boardBox(target, 942, y + 56, 2 + 272 * fraction, 3, chosen ? cyan : violet,
                 chosen ? cyan : violet);
    }
    boardText(target, font,
              session.hasDecision
                  ? "Dernière commande exécutée : " + std::string(labels[session.lastAction])
                  : "Proposition, aucun pas encore joué",
              930, 505, 12, gold);
    boardText(target, font,
              session.hasDecision && session.exploring
                  ? "Ce choix exploratoire a été essayé."
                  : "Les valeurs Q sont des estimations de gain.",
              930, 531, 11, muted);
    boardText(target, font, "Dernière récompense : " + boardNumber(session.lastReward, 3), 930, 553,
              11, gold);
    boardText(target, font, "Perte observée au fil des mises à jour", 930, 585, 11, violet);
    if (session.losses.size() > 1) {
        float peak = .001f;
        for (float loss : session.losses)
            peak = std::max(peak, loss);
        sf::VertexArray curve(sf::PrimitiveType::LineStrip, session.losses.size());
        for (size_t index = 0; index < session.losses.size(); ++index) {
            curve[index].position = {935 + 290.f * index / (session.losses.size() - 1),
                                     650 - 43 * session.losses[index] / peak};
            curve[index].color = cyan;
        }
        target.draw(curve);
    } else {
        boardText(target, font, "La courbe apparaît après les premières", 935, 615, 11, muted);
        boardText(target, font, "mises à jour du modèle.", 935, 636, 11, muted);
    }
    boardText(target, font, "Nouvelles tentatives, mêmes poids", 930, 682, 12, cyan);
    boardText(target, font, "Les expériences restent en mémoire", 930, 710, 11, muted);
    boardText(target, font, "quand une nouvelle partie commence.", 930, 732, 11, muted);

    if (session.paused || world.done) {
        boardBox(target, 97, 354, 440, 108, {12, 20, 38, 240}, world.done ? gold : violet);
        boardText(target, font,
                  world.done ? (world.won ? "TOUTES LES BRIQUES CASSÉES" : "FIN DE L’ESSAI")
                             : "PRÊT À CASSER DES BRIQUES",
                  116, 371, 20, world.done ? gold : violet);
        boardText(target, font,
                  world.done ? (session.human ? "R : rejouer en conservant l’apprentissage"
                                              : "L’IA recommence en conservant ses expériences.")
                             : "ESPACE : démarrer · TAB : jouer vous-même",
                  116, 416, 12);
    }
    boardText(
        target, font,
        "F1–F10 : jeux    ESPACE : pause    S : un pas    TAB : humain/IA    ← → / SOURIS : raquette    R : réessayer    N : poids neufs",
        34, 782, 12, muted);
}
} // namespace arcade
