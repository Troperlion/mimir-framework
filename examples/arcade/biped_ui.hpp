#pragma once
#include "locomotion.hpp"
#include "board_ui.hpp"
namespace arcade {
inline std::string jointAction(const ArticulatedWorld &w, int a) {
    if (!a)
        return "relâcher tous les moteurs";
    int i = w.motorJoint(a), m = (a - 1) % 3 - 1;
    return w.joints[i].name + (m < 0 ? " : couple −" : m > 0 ? " : couple +" : " : relâcher");
}
inline void drawBiped(sf::RenderTarget &t, const sf::Font &font, const LocomotionSession &s) {
    const sf::Color cyan{74, 238, 224}, gold{255, 208, 100}, violet{162, 139, 255},
        red{255, 95, 117};
    const auto &w = s.world;
    boardText(t, font, "MÍMIR / APPRENTISSAGE MOTEUR AUTONOME", 34, 19, 12, cyan);
    boardText(t, font, w.title(), 32, 40, 34);
    boardText(t, font, "Le modèle apprend à agir sur les articulations de son squelette", 34, 88,
              14, {145, 166, 197});
    boardBox(t, 32, 126, 1216, 378, {12, 21, 36});
    constexpr float ground = 432;
    const float scale = w.fromAnnotor() ? 70.f : 81.f;
    auto point = [&](SkeletonPoint p) {
        return sf::Vector2f{640 + p.x * scale, ground - p.y * scale};
    };
    auto dot = [&](sf::Vector2f p, float r, sf::Color c) {
        sf::CircleShape shape(r);
        shape.setOrigin({r, r});
        shape.setPosition(p);
        shape.setFillColor(c);
        t.draw(shape);
    };
    auto line = [&](sf::Vector2f a, sf::Vector2f b, float width, sf::Color color) {
        auto d = b - a;
        float length = std::hypot(d.x, d.y);
        if (length < .001f)
            return;
        sf::RectangleShape shape({length, width});
        shape.setOrigin({0, width / 2});
        shape.setPosition(a);
        shape.setRotation(sf::radians(std::atan2(d.y, d.x)));
        shape.setFillColor(color);
        t.draw(shape);
    };
    boardText(t, font, "OBJECTIF : ATTEINDRE LA CASE ROUGE ET SE STABILISER", 52, 146, 12, red);
    boardText(t, font, "Temps : " + boardNumber(std::max(0.f, w.duration - w.time), 1) + " s", 1010,
              145, 24, w.time > 35 ? red : gold);
    boardText(t, font, "Cible aléatoire : " + boardNumber(w.target, 2) + " m", 1010, 183, 13,
              {145, 166, 197});
    boardBox(t, 48, ground, 1184, 4, {80, 108, 131});
    boardBox(t, 48, ground + 4, 1184, 48, {19, 32, 43});
    auto goal = point({w.target, 0});
    boardBox(t, goal.x - w.cellHalfWidth() * scale, ground, 2 * w.cellHalfWidth() * scale, 36,
             {208, 43, 65}, red);
    boardText(t, font, "ARRIVÉE", goal.x - 34, ground + 9, 12, sf::Color::White);
    line({goal.x, ground - 12}, {goal.x, ground - 125}, 2, red);
    sf::ConvexShape flag(3);
    flag.setPoint(0, {goal.x, ground - 125});
    flag.setPoint(1, {goal.x + 36, ground - 113});
    flag.setPoint(2, {goal.x, ground - 101});
    flag.setFillColor(red);
    t.draw(flag);
    for (int i = -7; i <= 7; ++i) {
        auto p = point({float(i), 0});
        line({p.x, ground - 3}, {p.x, ground + 5}, 1, {74, 97, 118});
        boardText(t, font, std::to_string(i), p.x - 4, 480, 10, {116, 141, 161});
    }
    for (size_t i = 0; i < w.bones.size(); ++i) {
        auto b = w.bones[i];
        line(point(w.position[b.a]), point(w.position[b.b]),
             i ? (w.legCount() == 2 && i > 2 ? 4 : 7) : 12,
             i == 0              ? violet
             : ((i - 1) / 2) % 2 ? gold
                                 : cyan);
    }
    for (size_t i = 0; i < w.position.size(); ++i)
        dot(point(w.position[i]), 3.5f, violet);
    for (int f : w.feet)
        if (w.position[f].y <= w.radius[f] + .004f) {
            auto p = point(w.position[f]);
            line({p.x - 5, ground + 2}, {p.x + 5, ground + 2}, 3, cyan);
        }
    int selected = s.lastAction ? w.motorJoint(s.lastAction) : w.motorJoints.front();
    selected = std::min(selected, int(w.joints.size()) - 1);
    for (size_t i = 0; i < w.joints.size(); ++i) {
        auto j = w.joints[i];
        auto color = std::abs(w.jointOffset(int(i))) > j.half * .95f ? red
                     : w.motors[i]                                   ? gold
                                                                     : violet;
        dot(point(w.position[j.b]), int(i) == selected ? 6 : 4, color);
    }
    if (w.fromAnnotor()) {
        if (w.headIndex >= 0)
            dot(point(w.position[w.headIndex]), 10, {244, 211, 173});
    } else if (w.legCount() == 2)
        dot(point(w.position[1] + SkeletonPoint{0, .15f}), 11, {244, 211, 173});
    else if (!w.apodal())
        dot(point(w.position[1] + SkeletonPoint{.10f, .06f}), 10, {244, 211, 173});
    else
        dot(point(w.position.back()), 7, gold);
    boardText(t, font,
              "Contacts : " + std::to_string(w.contacts()) + " / " + std::to_string(w.feet.size()),
              52, 182, 14, cyan);
    boardText(t, font, "Distance : " + boardNumber(std::abs(w.target - w.x), 2) + " m", 52, 211, 13,
              {145, 166, 197});
    boardText(t, font,
              std::string(w.fromAnnotor() ? "Annotor · " : "") +
                  "Os : " + std::to_string(w.bones.size()) +
                  " · moteurs : " + std::to_string(w.motorJoints.size()),
              52, 238, 13, violet);
    const char *morphs[] = {"BIPÈDE · 2",   "QUADRUPÈDE · 4", "APODE · 0",     "HEXAPODE · 6",
                            "OCTOPODE · 8", "DÉCAPODE · 10",  "MYRIAPODE · 20"};
    for (int i = 0; i < 7; ++i) {
        bool active = int(w.kind) == i;
        boardBox(t, 48 + i * 170, 269, 162, 30,
                 active ? sf::Color{25, 61, 70} : sf::Color{23, 32, 54},
                 active ? cyan : sf::Color{48, 59, 83});
        boardText(t, font, morphs[i], 55 + i * 170, 278, 11,
                  active ? cyan : sf::Color{169, 183, 209});
    }
    boardBox(t, 32, 520, 390, 236, {15, 23, 42});
    boardText(t, font, "SQUELETTE ET ARTICULATIONS", 50, 535, 16, cyan);
    boardText(t, font, "Os rigides · butées angulaires · gravité", 50, 568, 12, {219, 230, 244});
    auto j = w.joints[selected];
    boardText(t, font, j.name, 50, 601, 15, gold);
    boardText(t, font,
              "Angle / repos : " + boardNumber(w.jointOffset(selected) * 57.2958f, 1) + "°", 50,
              630, 12);
    boardText(t, font,
              "Butées : ±" + boardNumber(j.half * 57.2958f, 1) + "° · couple max " +
                  boardNumber(j.torque, 2),
              50, 656, 12);
    boardText(t, font, "Erreur os : " + boardNumber(w.boneError() * 1000, 2) + " mm", 50, 687, 12,
              violet);
    boardText(t, font, "Le modèle décide des couples de chaque", 50, 716, 11, {145, 166, 197});
    boardText(t, font, "articulation ; les contacts font le déplacement.", 50, 735, 11,
              {145, 166, 197});
    boardBox(t, 442, 520, 390, 236, {15, 23, 42});
    boardText(t, font, "POLITIQUE MÍMIR / MODÈLE COMMUN", 460, 535, 16, cyan);
    boardText(t, font,
              std::to_string(w.validActions()) + " actions articulaires · essais et erreurs", 460,
              568, 12, {145, 166, 197});
    std::vector<int> order(w.validActions());
    for (int i = 0; i < w.validActions(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return s.scores[a] > s.scores[b]; });
    for (int i = 0; i < 3; ++i)
        boardText(t, font, jointAction(w, order[i]) + " : " + boardNumber(s.scores[order[i]], 2),
                  460, 599 + i * 26, 12, i ? sf::Color{184, 199, 219} : gold);
    boardText(t, font, s.exploring ? "Exploration : nouveau geste essayé" : "Action du modèle", 460,
              687, 12, violet);
    boardText(t, font, "Retour " + boardNumber(s.lastReward) + " · perte " + boardNumber(s.loss),
              460, 714, 12, {145, 166, 197});
    boardBox(t, 852, 520, 396, 236, {15, 23, 42});
    boardText(t, font,
              "Essai " + std::to_string(s.attempts) + " · arrivées " + std::to_string(s.wins), 870,
              535, 18, gold);
    boardText(t, font,
              "Pas / gradients : " + std::to_string(s.totalSteps) + " / " +
                  std::to_string(s.updates),
              870, 570, 12);
    boardText(t, font,
              "Exploration " + boardNumber(s.epsilon() * 100, 1) + " % · vitesse ×" +
                  boardNumber(s.rate / 10, 1),
              870, 597, 12, {145, 166, 197});
    boardBox(t, 870, 627, 355, 34, {26, 45, 64}, cyan);
    boardText(t, font,
              s.paused ? "ESPACE : REPRENDRE L’APPRENTISSAGE"
                       : "ESPACE : SUSPENDRE L’APPRENTISSAGE",
              884, 637, 11, cyan);
    boardBox(t, 870, 671, 355, 34, {28, 40, 58});
    boardText(t, font, "S : UNE DÉCISION DU MODÈLE", 884, 681, 11);
    boardText(t, font,
              s.loaded ? "Squelette et apprentissage repris en pause"
                       : "Apprentissage autonome · modèle commun",
              870, 727, 10, {145, 166, 197});
    if (w.done) {
        boardBox(t, 388, 165, 504, 78, {12, 20, 38, 235}, w.won ? cyan : red);
        boardText(t, font, w.won ? "ARRIVÉE RÉUSSIE" : "FIN DE L’ESSAI", 408, 177, 22,
                  w.won ? cyan : red);
        boardText(t, font, w.reason, 408, 214, 12);
    } else if (s.paused)
        boardText(t, font, "APPRENTISSAGE EN PAUSE", 570, 194, 14, violet);
    boardText(
        t, font,
        "F1–F10 : jeux    ESPACE : suspendre/reprendre    S : une décision IA    R : réessayer    N : modèle commun neuf    M : morphologie    + / − : vitesse",
        34, 782, 11, {145, 166, 197});
}
} // namespace arcade
