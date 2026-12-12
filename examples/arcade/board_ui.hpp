#pragma once
#include "board_learning.hpp"
#include <SFML/Graphics.hpp>
#include <iomanip>
namespace arcade {
inline void boardText(sf::RenderTarget &t, const sf::Font &f, const std::string &s, float x,
                      float y, unsigned size = 14, sf::Color color = {219, 230, 244}) {
    sf::Text text(f, sf::String::fromUtf8(s.begin(), s.end()), size);
    text.setPosition({x, y});
    text.setFillColor(color);
    t.draw(text);
}
inline void boardBox(sf::RenderTarget &t, float x, float y, float w, float h, sf::Color fill,
                     sf::Color border = {42, 59, 83}) {
    sf::RectangleShape r({w, h});
    r.setPosition({x, y});
    r.setFillColor(fill);
    r.setOutlineColor(border);
    r.setOutlineThickness(1);
    t.draw(r);
}
inline std::string boardNumber(float value, int precision = 3) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}
inline void drawBoardUI(sf::RenderTarget &target, const sf::Font &font,
                        const BoardSession &session) {
    const auto &b = session.board;
    const float cell = 500.f / b.n;
    boardText(target, font, "MÍMIR  /  ARCADE LAB  /  APPRENTISSAGE LIVE", 34, 19, 12,
              {74, 238, 224});
    boardText(target, font, gameTitle(b.game), 32, 40, 34);
    boardText(target, font,
              b.game == Game::Reversi ? "8 × 8 · Retournements · Passe forcée · Majorité de disques"
              : b.game == Game::Chess ? "Roque · Prise en passant · Promotion · Mat"
              : b.game == Game::Go    ? "Surface 9 × 9 · Captures · Superko · Komi 7,5"
                                      : "Dames 10 × 10 · Prises facultatives · Rafle au choix",
              34, 88, 14, {145, 166, 197});
    boardBox(target, 32, 126, 570, 630, {16, 27, 45});
    for (int y = 0; y < b.n; ++y)
        for (int x = 0; x < b.n; ++x) {
            const int p = y * b.n + x;
            float px = 58 + x * cell, py = 146 + y * cell;
            sf::Color bg = b.game == Game::Reversi ? sf::Color{28, 112, 77}
                           : b.game == Game::Go    ? sf::Color{183, 143, 87}
                           : (x + y) % 2           ? sf::Color{45, 71, 92}
                                                   : sf::Color{181, 196, 199};
            boardBox(target, px, py, cell, cell, bg,
                     b.game == Game::Go ? bg : sf::Color{42, 59, 83});
            if (session.selected == p)
                boardBox(target, px + 2, py + 2, cell - 4, cell - 4, {165, 139, 52, 140},
                         {255, 208, 100});
        }
    if (b.game == Game::Reversi) {
        for (const auto &c : session.candidates)
            if (!c.move.pass) {
                sf::CircleShape dot(5);
                dot.setOrigin({5, 5});
                dot.setPosition(
                    {58 + (c.move.to % 8 + .5f) * cell, 146 + (c.move.to / 8 + .5f) * cell});
                dot.setFillColor({110, 204, 157});
                target.draw(dot);
            }
        boardText(
            target, font,
            "Noirs : " + std::to_string(std::count(b.cells.begin(), b.cells.end(), 1)) +
                "   Blancs : " + std::to_string(std::count(b.cells.begin(), b.cells.end(), -1)),
            58, 670, 11);
    }
    if (b.game == Game::Go) {
        for (int i = 0; i < b.n; ++i) {
            boardBox(target, 58 + cell * .5f, 146 + (i + .5f) * cell, cell * (b.n - 1), 1,
                     {46, 38, 24}, {46, 38, 24});
            boardBox(target, 58 + (i + .5f) * cell, 146 + cell * .5f, 1, cell * (b.n - 1),
                     {46, 38, 24}, {46, 38, 24});
        }
    }
    for (int p = 0; p < b.n * b.n; ++p) {
        const int piece = b.cells[p];
        if (!piece)
            continue;
        const float x = 58 + (p % b.n + .5f) * cell, y = 146 + (p / b.n + .5f) * cell;
        if (b.game == Game::Chess) {
            const char *white[] = {"", "♙", "♘", "♗", "♖", "♕", "♔"};
            const char *black[] = {"", "♟", "♞", "♝", "♜", "♛", "♚"};
            sf::Text glyph(
                font,
                sf::String::fromUtf8((piece > 0 ? white : black)[std::abs(piece)],
                                     (piece > 0 ? white : black)[std::abs(piece)] +
                                         std::char_traits<char>::length(
                                             (piece > 0 ? white : black)[std::abs(piece)])),
                unsigned(cell * .78f));
            glyph.setPosition({x - cell * .34f, y - cell * .53f});
            glyph.setFillColor(piece > 0 ? sf::Color{250, 247, 222} : sf::Color{17, 26, 43});
            glyph.setOutlineColor(piece > 0 ? sf::Color{32, 43, 55} : sf::Color{165, 184, 199});
            glyph.setOutlineThickness(1);
            target.draw(glyph);
        } else {
            sf::CircleShape stone(cell * .34f);
            stone.setOrigin({cell * .34f, cell * .34f});
            stone.setPosition({x, y});
            stone.setFillColor(
                (b.game == Game::Go || b.game == Game::Reversi)
                    ? (piece > 0 ? sf::Color{20, 24, 30} : sf::Color{241, 239, 220})
                    : (piece > 0 ? sf::Color{74, 238, 224} : sf::Color{255, 105, 128}));
            stone.setOutlineColor({20, 32, 46});
            stone.setOutlineThickness(2);
            target.draw(stone);
            if (b.game == Game::Draughts && std::abs(piece) == 2)
                boardText(target, font, "D", x - 9, y - 14, 20, {16, 29, 40});
        }
    }
    if (session.selected >= 0)
        for (const auto &c : session.candidates)
            if (c.move.from == session.selected) {
                sf::CircleShape marker(6);
                marker.setOrigin({6, 6});
                marker.setPosition(
                    {58 + (c.move.to % b.n + .5f) * cell, 146 + (c.move.to / b.n + .5f) * cell});
                marker.setFillColor({255, 208, 100});
                target.draw(marker);
            }
    if (b.game == Game::Go && !session.candidates.empty() &&
        !session.candidates.front().move.pass) {
        int p = session.candidates.front().move.to;
        sf::CircleShape ring(cell * .22f);
        ring.setOrigin({cell * .22f, cell * .22f});
        ring.setPosition({58 + (p % b.n + .5f) * cell, 146 + (p / b.n + .5f) * cell});
        ring.setFillColor(sf::Color::Transparent);
        ring.setOutlineColor({54, 251, 226});
        ring.setOutlineThickness(3);
        target.draw(ring);
    }
    for (int i = 0; i < b.n; ++i) {
        boardText(target, font, std::string(1, char('a' + i)), 58 + (i + .4f) * cell, 652, 12,
                  {139, 164, 193});
        boardText(target, font, std::to_string(b.n - i), 39, 146 + (i + .3f) * cell, 12,
                  {139, 164, 193});
    }
    boardText(target, font,
              "Tour : " + b.colorName(b.side) +
                  (b.game == Game::Chess && b.inCheck(b.side) ? " · ÉCHEC" : ""),
              58, 684, 18, {255, 208, 100});
    boardText(target, font, session.lastMove, 58, 710, 14);
    boardText(target, font, session.message, 58, 738, 10, {145, 166, 197});
    boardBox(target, 622, 126, 270, 630, {15, 23, 42});
    const std::string learningStatus =
        session.ollamaOpponent ? (session.paused                ? "DUEL MÍMIR / OLLAMA · EN PAUSE"
                                  : session.ollamaRequestActive ? "OLLAMA RÉFLÉCHIT"
                                                                : "DUEL MÍMIR / OLLAMA")
        : !session.human && session.restoredPlayer
            ? (session.paused ? "AUTO-JEU REPRIS · EN PAUSE" : "AUTO-JEU REPRIS · EN DIRECT")
            : (session.paused ? "APPRENTISSAGE EN PAUSE" : "APPRENTISSAGE EN DIRECT");
    boardText(target, font, learningStatus, 640, 145, 14,
              session.paused ? sf::Color{162, 139, 255} : sf::Color{74, 238, 224});
    if (session.ollamaOpponent) {
        boardText(target, font, "MÍMIR CONTRE OLLAMA", 640, 177, 16, {74, 238, 224});
        boardText(target, font,
                  "Mímir : " + b.colorName(session.primarySide) +
                      " · Ollama : " + b.colorName(session.ollamaSide),
                  640, 205, 12);
        boardText(target, font,
                  session.ollamaRequestActive ? "Ollama calcule un coup légal"
                  : session.ollamaReadyIndex  ? "Coup Ollama prêt · S ou Espace"
                                              : "Au trait : " + b.colorName(b.side),
                  640, 229, 12, {145, 166, 197});
        boardText(target, font, "Modèle : " + session.ollamaModel, 640, 263, 12, {162, 139, 255});
        boardText(target, font,
                  "Mímir " + std::to_string(session.agentMoves[0]) + " · Ollama " +
                      std::to_string(session.ollamaMoves) + " coups",
                  640, 289, 12);
        boardText(target, font, "Parties " + std::to_string(session.ollamaGames), 640, 304, 11,
                  {145, 166, 197});
        boardText(target, font, "Mímir · mises à jour   " + std::to_string(session.network.updates),
                  640, 328, 14, {74, 238, 224});
        boardText(target, font,
                  "Victoires Mímir " + std::to_string(session.ollamaWins[0]) + " · Ollama " +
                      std::to_string(session.ollamaWins[1]) + " · nulles " +
                      std::to_string(session.ollamaDraws),
                  640, 353, 11, {255, 208, 100});
        boardText(target, font, "Perte Mímir " + boardNumber(session.network.emaLoss), 640, 380, 12,
                  {255, 208, 100});
        boardText(target, font,
                  session.ollamaError.empty() ? "Les deux camps alimentent le même modèle Mímir."
                                              : session.ollamaError,
                  640, 411, 10,
                  session.ollamaError.empty() ? sf::Color{162, 139, 255}
                                              : sf::Color{255, 121, 145});
    } else if (session.human) {
        boardText(target, font, "Vous : " + b.colorName(1), 640, 177, 13);
        boardText(target, font,
                  session.style
                      ? "Style : " + std::to_string(session.style->observations) + " coups humains"
                      : "Poids aléatoires au démarrage",
                  640, 209, 12, {145, 166, 197});
        boardText(target, font,
                  session.restoredPlayer ? "Votre apprentissage a été repris"
                  : session.style        ? "CE choix humain : " + boardNumber(session.style->loss)
                                         : "Aucun checkpoint chargé",
                  640, 231, 12, {145, 166, 197});
        boardText(target, font, "Mises à jour    " + std::to_string(session.network.updates), 640,
                  271, 16, {74, 238, 224});
        boardText(target, font, "Coups joués    " + std::to_string(session.totalMoves), 640, 305,
                  14);
        boardText(target, font,
                  "Vous " + std::to_string(session.humanWins) + " · IA " +
                      std::to_string(session.aiWins) + " · = " + std::to_string(session.humanDraws),
                  640, 335, 14);
        boardText(target, font, "Perte TD    " + boardNumber(session.network.emaLoss), 640, 367, 14,
                  {255, 208, 100});
        boardText(target, font,
                  session.network.currentFingerprint == session.network.initialFingerprint
                      ? "Poids : initiaux"
                      : "Poids : modifiés par les parties",
                  640, 399, 12, {162, 139, 255});
    } else {
        const std::string active = session.actorIndex() == 0 ? "IA A" : "IA B";
        boardText(target, font, "Mímir commun · deux camps", 640, 177, 16, {74, 238, 224});
        boardText(target, font,
                  "A : " + b.colorName(session.primarySide) +
                      " · B : " + b.colorName(-session.primarySide),
                  640, 205, 12);
        boardText(target, font, b.done ? "Partie terminée" : "Au trait : " + active, 640, 229, 12,
                  {145, 166, 197});
        boardText(target, font, "A · mises à jour   " + std::to_string(session.network.updates),
                  640, 263, 14, {74, 238, 224});
        boardText(target, font, "B · mises à jour   " + std::to_string(session.opponent.updates),
                  640, 289, 14, {162, 139, 255});
        boardText(target, font,
                  "Coups " + std::to_string(session.totalMoves) + " · parties " +
                      std::to_string(session.selfplayGames),
                  640, 316, 12);
        boardText(target, font,
                  "Victoires A " + std::to_string(session.selfplayWins[0]) + " · B " +
                      std::to_string(session.selfplayWins[1]) + " · nuls " +
                      std::to_string(session.selfplayDraws),
                  640, 341, 12, {255, 208, 100});
        boardText(target, font,
                  "Perte A " + boardNumber(session.network.emaLoss) + " · B " +
                      boardNumber(session.opponent.emaLoss),
                  640, 368, 12, {255, 208, 100});
        boardText(target, font, "Un modèle et un optimiseur pour tous", 640, 399, 11,
                  {162, 139, 255});
    }
    boardText(target, font, "Vitesse    " + boardNumber(session.rate, 0) + " coups / s", 640, 432,
              14);
    boardText(target, font, "+ / − : régler la vitesse", 640, 458, 11, {145, 166, 197});
    boardBox(target, 640, 490, 232, 42, {26, 45, 64}, {74, 238, 224});
    boardText(target, font,
              session.paused ? "ESPACE : DÉMARRER / REPRENDRE" : "ESPACE : METTRE EN PAUSE", 651,
              503, 11, {74, 238, 224});
    boardBox(target, 640, 544, 232, 42, {28, 40, 58});
    boardText(target, font,
              session.human ? "TAB : REVENIR À L’AUTO-JEU" : "TAB : JOUER CONTRE MÍMIR", 651, 557,
              11);
    boardBox(target, 640, 598, 232, 42, {30, 34, 57}, {162, 139, 255});
    boardText(target, font,
              (b.game == Game::Go || b.game == Game::Reversi) ? "P : PASSER · O : DUEL OLLAMA"
                                                              : "O : DUEL OLLAMA · S : UN COUP",
              651, 611, 10, {162, 139, 255});
    boardText(target, font,
              session.human ? "R : nouvelle partie, mêmes poids"
                            : "R : rejouer, modèle commun conservé",
              640, 667, 11);
    boardText(target, font, "N : modèle commun neuf · tous les jeux", 640, 691, 11,
              {255, 208, 100});
    boardText(target, font,
              (session.human               ? std::string("Exploration IA : ")
               : session.actorIndex() == 0 ? "Exploration A : "
                                           : "Exploration B : ") +
                  boardNumber(session.explorationRate() * 100, 1) + " %",
              640, 724, 11, {145, 166, 197});
    boardBox(target, 912, 126, 336, 630, {16, 24, 43});
    const bool personal = session.human && session.style;
    boardText(target, font,
              session.human || session.ollamaOpponent ? "COUPS ÉVALUÉS PAR MÍMIR"
              : session.actorIndex() == 0             ? "COUPS ÉVALUÉS PAR L’IA A"
                                                      : "COUPS ÉVALUÉS PAR L’IA B",
              930, 145, 17, {74, 238, 224});
    boardText(target, font,
              std::to_string(session.candidates.size()) + " coups · recherche jusqu’à 3 demi-coups",
              930, 178, 12, {145, 166, 197});
    boardText(target, font,
              personal ? "Score = valeur + matériel + adaptation"
                       : "Score = valeur + bonus de matériel",
              930, 201, 11, {145, 166, 197});
    for (size_t i = 0; i < std::min<size_t>(5, session.candidates.size()); ++i) {
        const auto &c = session.candidates[i];
        const float y = 235 + i * 58;
        boardBox(target, 930, y, 300, 51, i == 0 ? sf::Color{22, 53, 62} : sf::Color{22, 32, 52},
                 i == 0 ? sf::Color{74, 238, 224} : sf::Color{42, 59, 83});
        boardText(target, font, session.board.label(c.move), 940, y + 5, 13);
        boardText(target, font,
                  "V " + boardNumber(c.value, 2) + " mat " + boardNumber(c.bonus, 2) +
                      (personal ? " style " + boardNumber(c.styleDelta, 3) : "") + " = " +
                      boardNumber(c.score, 2),
                  940, y + 27, 11, {160, 190, 208});
    }
    const std::string result =
        b.winner ? (session.human ? "Gagnant : " + b.colorName(b.winner)
                                  : std::string("Gagnant : IA ") +
                                        (b.winner == session.primarySide ? "A" : "B") + " · " +
                                        b.colorName(b.winner))
                 : "Partie nulle";
    boardText(target, font,
              session.board.done  ? result
              : session.exploring ? "Dernier choix : exploration"
                                  : "Dernier choix : réseau / humain",
              930, 545, 13, {255, 208, 100});
    boardText(target, font,
              session.human ? "Perte d’apprentissage observée" : "Perte du modèle ayant joué", 930,
              580, 12, {162, 139, 255});
    if (session.losses.size() > 1) {
        float max = .001f;
        for (float v : session.losses)
            max = std::max(max, v);
        sf::VertexArray plot(sf::PrimitiveType::LineStrip, session.losses.size());
        for (size_t i = 0; i < session.losses.size(); ++i) {
            plot[i].position = {935 + 290.f * i / (session.losses.size() - 1),
                                655 - 45 * session.losses[i] / max};
            plot[i].color = {74, 238, 224};
        }
        target.draw(plot);
    }
    boardText(target, font,
              personal                 ? "Anticipé : " + session.anticipatedReply
              : session.ollamaOpponent ? "Ollama joue uniquement un coup légal."
                                       : "Chaque camp entraîne le modèle commun.",
              930, 682, 11, {145, 166, 197});
    boardText(target, font,
              personal ? "Fiabilité adverse : " + boardNumber(session.style->predictionSkill, 2)
                       : "Résultat final : victoire +1 · défaite −1 · nul 0.",
              930, 708, 11, {145, 166, 197});
    boardText(target, font,
              personal ? "Choix anticipés justes : " +
                             std::to_string(session.style->correctBeforeUpdate) + " / " +
                             std::to_string(session.style->observations)
                       : "L’exploration ne garantit pas la force de jeu.",
              930, 728, 11, {145, 166, 197});
    boardText(
        target, font,
        "F1–F10 : jeux    ESPACE : live/pause    S : un coup    TAB : humain    O : duel Ollama    R : partie    N : poids neufs",
        34, 782, 11, {145, 166, 197});
}
} // namespace arcade
