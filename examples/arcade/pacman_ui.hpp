#pragma once
#include "pacman.hpp"
#include "board_ui.hpp"
namespace arcade {
inline void drawPacman(sf::RenderTarget &t, const sf::Font &font, const PacmanSession &s) {
    const sf::Color cyan{74, 238, 224}, gold{255, 208, 80}, violet{162, 139, 255};
    boardText(t, font, "MÍMIR / LABYRINTHE", 34, 19, 12, cyan);
    boardText(t, font, "PAC-MAN", 32, 40, 34);
    boardText(t, font, "Pastilles · Super-pastilles · Trois fantômes", 34, 88, 14, {145, 166, 197});
    boardBox(t, 32, 126, 570, 630, {10, 16, 32});
    constexpr float left = 65, top = 151, cell = 33;
    auto center = [&](int p) {
        return sf::Vector2f{left + (p % 15 + .5f) * cell, top + (p / 15 + .5f) * cell};
    };
    auto circle = [&](sf::Vector2f position, float radius, sf::Color color) {
        sf::CircleShape c(radius);
        c.setOrigin({radius, radius});
        c.setPosition(position);
        c.setFillColor(color);
        t.draw(c);
    };
    for (int p = 0; p < PacmanWorld::cells; ++p) {
        float x = left + p % 15 * cell, y = top + p / 15 * cell;
        if (PacmanWorld::wall(p))
            boardBox(t, x + 2, y + 2, cell - 4, cell - 4, {17, 30, 78}, {46, 86, 208});
        else if (s.world.pellets[p])
            circle(center(p), s.world.pellets[p] == 2 ? 7 : 2.5f, gold);
    }
    const sf::Color colors[] = {{255, 99, 129}, {255, 157, 229}, {93, 221, 244}};
    for (int g = 0; g < 3; ++g) {
        auto p = center(s.world.ghosts[g]);
        auto color = s.world.power ? sf::Color{71, 93, 248} : colors[g];
        if (s.world.rest[g])
            color = {90, 98, 130};
        circle(p, 12, color);
        boardBox(t, p.x - 12, p.y, 24, 12, color);
        circle({p.x - 5, p.y - 2}, 4, sf::Color::White);
        circle({p.x + 5, p.y - 2}, 4, sf::Color::White);
        circle({p.x - 4, p.y - 2}, 2, {17, 24, 48});
        circle({p.x + 6, p.y - 2}, 2, {17, 24, 48});
    }
    auto p = center(s.world.player);
    circle(p, 13, gold);
    constexpr float pi = 3.14159265f;
    float angle = s.world.direction * pi / 2;
    sf::ConvexShape mouth(3);
    mouth.setPoint(0, p);
    mouth.setPoint(1, {p.x + 15 * std::cos(angle - .45f), p.y + 15 * std::sin(angle - .45f)});
    mouth.setPoint(2, {p.x + 15 * std::cos(angle + .45f), p.y + 15 * std::sin(angle + .45f)});
    mouth.setFillColor({10, 16, 32});
    t.draw(mouth);
    boardText(t, font,
              "Score " + std::to_string(s.world.score) + "   Vies " +
                  std::to_string(s.world.lives) + "   Pastilles " +
                  std::to_string(s.world.remaining),
              65, 670, 16, gold);
    boardText(t, font,
              s.world.power
                  ? "SUPER : fantômes vulnérables, " + std::to_string(s.world.power) + " pas"
                  : "Évitez les fantômes ; cherchez les super-pastilles.",
              65, 705, 12, s.world.power ? cyan : sf::Color{145, 166, 197});
    boardBox(t, 622, 126, 270, 630, {15, 23, 42});
    boardText(t, font,
              s.paused  ? "EN PAUSE"
              : s.human ? "VOUS / LE MODÈLE APPREND"
                        : "IA / APPRENTISSAGE LIVE",
              640, 145, 14, s.paused ? violet : cyan);
    boardText(t, font, "Essai " + std::to_string(s.attempts), 640, 188, 24);
    boardText(t, font, "Record " + std::to_string(s.best), 640, 230, 20, gold);
    boardText(t, font,
              "Pas / gradients : " + std::to_string(s.totalSteps) + " / " +
                  std::to_string(s.updates),
              640, 280, 13);
    boardText(t, font, "Perte TD : " + boardNumber(s.loss), 640, 316, 14, violet);
    boardText(t, font, "Exploration : " + boardNumber(s.epsilon() * 100, 1) + " %", 640, 354, 13);
    boardText(t, font, "Vitesse : " + boardNumber(s.rate, 0) + " pas / s", 640, 394, 13);
    boardText(t, font, "+ / − : régler la vitesse", 640, 430, 12, {145, 166, 197});
    boardBox(t, 640, 490, 232, 42, {26, 45, 64}, cyan);
    boardText(t, font, s.paused ? "ESPACE : DÉMARRER / REPRENDRE" : "ESPACE : PAUSE", 650, 504, 11,
              cyan);
    boardBox(t, 640, 544, 232, 42, {28, 40, 58});
    boardText(t, font, s.human ? "TAB : PILOTAGE IA" : "TAB : JOUER AU CLAVIER", 650, 558, 11);
    boardBox(t, 640, 598, 232, 42, {30, 34, 57}, violet);
    boardText(t, font, "S : UN PAS D’APPRENTISSAGE", 650, 612, 11, violet);
    boardText(t, font, "R : nouvel essai, poids conservés", 640, 665, 11);
    boardText(t, font, "N : modèle commun neuf pour tous", 640, 690, 11, gold);
    boardText(t, font, s.loaded ? "Apprentissage repris" : "Départ neuf, sans préentraînement", 640,
              725, 11, {145, 166, 197});
    boardBox(t, 912, 126, 336, 630, {16, 24, 43});
    boardText(t, font, "RÉFLEXION DU MODÈLE MÍMIR", 930, 145, 16, cyan);
    boardText(t, font, "Q commun · replay · 4 directions", 930, 180, 12, {145, 166, 197});
    boardText(t, font, "Anticipation : 3 coups, " + std::to_string(s.nodes) + " projections", 930,
              205, 12, {145, 166, 197});
    const char *labels[] = {"DROITE", "BAS", "GAUCHE", "HAUT"};
    int proposed = int(std::max_element(s.scores.begin(), s.scores.end()) - s.scores.begin());
    for (int a = 0; a < 4; ++a) {
        float y = 245 + a * 67;
        bool chosen = a == (s.hasDecision ? s.lastAction : proposed);
        boardBox(t, 930, y, 300, 57, chosen ? sf::Color{22, 53, 62} : sf::Color{22, 32, 52},
                 chosen ? cyan : sf::Color{42, 59, 83});
        boardText(t, font, labels[a], 941, y + 6, 13, chosen ? cyan : sf::Color::White);
        boardText(t, font, "Q " + boardNumber(s.q[a]) + " · prévu " + boardNumber(s.scores[a]), 941,
                  y + 31, 11);
    }
    boardText(t, font,
              !s.hasDecision ? "Proposition pour le prochain pas"
              : s.human      ? "Commande humaine observée"
              : s.exploring  ? "Exploration : essayer et apprendre"
                             : "Choix après simulation des suites",
              930, 531, 12, gold);
    boardText(t, font, "Dernier retour : " + boardNumber(s.lastReward), 930, 565, 12);
    boardText(t, font, "Les fantômes poursuivent, anticipent", 930, 614, 12, {145, 166, 197});
    boardText(t, font, "ou patrouillent ; super = fuite.", 930, 637, 12, {145, 166, 197});
    boardText(t, font, "Les essais gardent poids et mémoire.", 930, 684, 12, cyan);
    boardText(t, font, "Les flèches préparent le prochain", 930, 715, 12, {145, 166, 197});
    boardText(t, font, "virage possible en mode humain.", 930, 736, 12, {145, 166, 197});
    if (s.paused || s.world.done) {
        boardBox(t, 105, 330, 420, 110, {12, 20, 38, 240}, s.paused ? violet : gold);
        boardText(t, font,
                  s.paused      ? "PAUSE"
                  : s.world.won ? "LABYRINTHE NETTOYÉ"
                                : "FIN DE L’ESSAI",
                  125, 346, 24, s.paused ? violet : gold);
        boardText(t, font, s.paused ? "ESPACE pour démarrer, TAB pour jouer" : s.world.reason, 125,
                  395, 12);
    }
    boardText(
        t, font,
        "F1–F10 : jeux    ESPACE : pause    S : un pas    TAB : humain/IA    FLÈCHES : jouer    R : réessayer    N : poids neufs",
        34, 782, 12, {145, 166, 197});
}
} // namespace arcade
