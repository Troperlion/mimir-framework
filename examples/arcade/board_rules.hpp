#pragma once
#include "environment.hpp"
#include <set>
#include <functional>

namespace arcade {
struct BoardMove {
    int from = -1, to = -1, promotion = 0;
    std::vector<int> path, captured;
    bool pass = false;
};
struct Board {
    Game game;
    int n = 8, side = 1, ply = 0, quiet = 0, castle = 15, ep = -1, passes = 0, winner = 0;
    bool done = false;
    std::string reason;
    std::vector<int> cells;
    std::vector<uint64_t> history;
    explicit Board(Game selected = Game::Chess) : game(selected) { reset(); }
    bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < n && y < n; }
    int at(int x, int y) const { return inside(x, y) ? cells[y * n + x] : 0; }
    uint64_t hash(bool positionOnly = false) const {
        uint64_t h = 1469598103934665603ULL;
        for (int p : cells) {
            h ^= uint64_t(p + 7);
            h *= 1099511628211ULL;
        }
        if (!positionOnly) {
            h ^= uint64_t(side + 1 + castle * 3 + (ep + 1) * 49);
            h *= 1099511628211ULL;
        }
        return h;
    }
    void reset() {
        n = game == Game::Go ? 9 : game == Game::Draughts ? 10 : 8;
        cells.assign(n * n, 0);
        side = 1;
        ply = quiet = passes = winner = 0;
        castle = game == Game::Chess ? 15 : 0;
        ep = -1;
        done = false;
        reason.clear();
        if (game == Game::Chess) {
            const int back[] = {4, 2, 3, 5, 6, 3, 2, 4};
            for (int x = 0; x < 8; ++x) {
                cells[x] = -back[x];
                cells[8 + x] = -1;
                cells[48 + x] = 1;
                cells[56 + x] = back[x];
            }
        } else if (game == Game::Draughts) {
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x)
                    if ((x + y) % 2 && (y < 4 || y >= 6))
                        cells[y * n + x] = y < 4 ? -1 : 1;
        }
        if (game == Game::Reversi) {
            cells[27] = cells[36] = -1;
            cells[28] = cells[35] = 1;
        }
        history = {hash(game == Game::Go)};
    }
    std::string colorName(int color) const {
        return (game == Game::Go || game == Game::Reversi) ? (color == 1 ? "Noir" : "Blanc")
                                                           : (color == 1 ? "Blanc" : "Noir");
    }
    std::string square(int p) const {
        return p < 0 ? "—" : std::string(1, char('a' + p % n)) + std::to_string(n - p / n);
    }
    std::string label(const BoardMove &m) const {
        if (m.pass)
            return "Passer";
        std::string s = m.from < 0
                            ? square(m.to)
                            : square(m.from) + (m.captured.empty() ? " → " : " × ") + square(m.to);
        if (m.promotion)
            s += " = " + std::string(m.promotion == 5   ? "D"
                                     : m.promotion == 4 ? "T"
                                     : m.promotion == 3 ? "F"
                                                        : "C");
        if (m.captured.size() > 1)
            s += " (" + std::to_string(m.captured.size()) + ")";
        return s;
    }
    bool attacked(int square, int by) const {
        const int x = square % 8, y = square / 8;
        for (int dx : {-1, 1})
            if (inside(x + dx, y + by) && at(x + dx, y + by) == by)
                return true;
        const int knights[8][2] = {{1, 2},  {2, 1},  {-1, 2},  {-2, 1},
                                   {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
        for (auto &d : knights)
            if (inside(x + d[0], y + d[1]) && at(x + d[0], y + d[1]) == by * 2)
                return true;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy)
                    continue;
                for (int k = 1; inside(x + dx * k, y + dy * k); ++k) {
                    int piece = at(x + dx * k, y + dy * k);
                    if (!piece)
                        continue;
                    if (piece * by > 0) {
                        int type = std::abs(piece);
                        if (type == 5 || (k == 1 && type == 6) ||
                            (dx && dy ? type == 3 : type == 4))
                            return true;
                    }
                    break;
                }
            }
        return false;
    }
    bool inCheck(int color) const {
        const auto king = std::find(cells.begin(), cells.end(), color * 6);
        return king == cells.end() || attacked(int(king - cells.begin()), -color);
    }
    void chessApply(const BoardMove &m) {
        const int piece = cells[m.from], target = cells[m.to], oldEp = ep;
        ep = -1;
        quiet = (std::abs(piece) == 1 || target) ? 0 : quiet + 1;
        if (std::abs(piece) == 1 && m.to == oldEp && !target && m.to % 8 != m.from % 8)
            cells[m.to + side * 8] = 0;
        if (std::abs(piece) == 6) {
            castle &= side == 1 ? 12 : 3;
            if (std::abs(m.to - m.from) == 2) {
                int rook = m.to > m.from ? m.from + 3 : m.from - 4;
                int dest = m.to > m.from ? m.from + 1 : m.from - 1;
                cells[dest] = cells[rook];
                cells[rook] = 0;
            }
        }
        for (auto entry : {std::pair{63, 1}, std::pair{56, 2}, std::pair{7, 4}, std::pair{0, 8}})
            if (m.from == entry.first || m.to == entry.first)
                castle &= ~entry.second;
        cells[m.to] = m.promotion ? side * m.promotion : piece;
        cells[m.from] = 0;
        if (std::abs(piece) == 1 && std::abs(m.to - m.from) == 16)
            ep = (m.to + m.from) / 2;
        side = -side;
        ++ply;
    }
    std::vector<BoardMove> chessLegal() const {
        std::vector<BoardMove> pseudo, out;
        auto add = [&](int from, int to) {
            if (!inside(to % 8, to / 8) || cells[to] * side > 0 || std::abs(cells[to]) == 6)
                return;
            if (std::abs(cells[from]) == 1 && (to / 8 == 0 || to / 8 == 7)) {
                for (int type : {5, 4, 3, 2})
                    pseudo.push_back({from,
                                      to,
                                      type,
                                      {from, to},
                                      cells[to] ? std::vector<int>{to} : std::vector<int>{},
                                      false});
            } else
                pseudo.push_back({from,
                                  to,
                                  0,
                                  {from, to},
                                  cells[to] ? std::vector<int>{to} : std::vector<int>{},
                                  false});
        };
        for (int from = 0; from < 64; ++from) {
            const int p = cells[from], x = from % 8, y = from / 8;
            if (p * side <= 0)
                continue;
            const int type = std::abs(p);
            if (type == 1) {
                const int ny = y - side;
                if (inside(x, ny) && !at(x, ny)) {
                    add(from, ny * 8 + x);
                    if (y == (side == 1 ? 6 : 1) && !at(x, y - 2 * side))
                        add(from, (y - 2 * side) * 8 + x);
                }
                for (int dx : {-1, 1})
                    if (inside(x + dx, ny)) {
                        int to = ny * 8 + x + dx;
                        if (cells[to] * side < 0 || (to == ep && cells[to + side * 8] == -side))
                            add(from, to);
                    }
            } else if (type == 2) {
                for (auto d :
                     {std::pair{1, 2}, std::pair{2, 1}, std::pair{-1, 2}, std::pair{-2, 1},
                      std::pair{1, -2}, std::pair{2, -1}, std::pair{-1, -2}, std::pair{-2, -1}})
                    if (inside(x + d.first, y + d.second))
                        add(from, (y + d.second) * 8 + x + d.first);
            } else {
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if ((!dx && !dy) || (type == 3 && (!dx || !dy)) || (type == 4 && dx && dy))
                            continue;
                        for (int k = 1; inside(x + dx * k, y + dy * k) && (type != 6 || k == 1);
                             ++k) {
                            int to = (y + dy * k) * 8 + x + dx * k;
                            add(from, to);
                            if (cells[to])
                                break;
                        }
                    }
                const int home = side == 1 ? 60 : 4, bit = side == 1 ? 1 : 4;
                if (type == 6 && from == home && !inCheck(side)) {
                    if ((castle & bit) && cells[home + 3] == side * 4 && !cells[home + 1] &&
                        !cells[home + 2] && !attacked(home + 1, -side) &&
                        !attacked(home + 2, -side))
                        add(from, home + 2);
                    if ((castle & (bit * 2)) && cells[home - 4] == side * 4 && !cells[home - 1] &&
                        !cells[home - 2] && !cells[home - 3] && !attacked(home - 1, -side) &&
                        !attacked(home - 2, -side))
                        add(from, home - 2);
                }
            }
        }
        for (const auto &m : pseudo) {
            auto next = *this;
            next.chessApply(m);
            if (!next.inCheck(side))
                out.push_back(m);
        }
        return out;
    }
    std::pair<std::vector<int>, int> group(int start) const {
        std::vector<int> stones{start};
        std::set<int> visited{start}, liberties;
        for (size_t i = 0; i < stones.size(); ++i) {
            int p = stones[i];
            for (auto d : {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
                int x = p % n + d.first, y = p / n + d.second;
                if (!inside(x, y))
                    continue;
                int q = y * n + x;
                if (!cells[q])
                    liberties.insert(q);
                else if (cells[q] == cells[start] && visited.insert(q).second)
                    stones.push_back(q);
            }
        }
        return {stones, int(liberties.size())};
    }
    bool goPlace(int to, bool record = true) {
        if (to < 0 || to >= n * n || cells[to])
            return false;
        const auto before = cells;
        cells[to] = side;
        for (auto d : {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
            int x = to % n + d.first, y = to / n + d.second;
            if (!inside(x, y) || at(x, y) != -side)
                continue;
            auto g = group(y * n + x);
            if (!g.second)
                for (int p : g.first)
                    cells[p] = 0;
        }
        const auto signature = hash(true);
        if (!group(to).second ||
            std::find(history.begin(), history.end(), signature) != history.end()) {
            cells = before;
            return false;
        }
        if (record)
            history.push_back(signature);
        return true;
    }
    double goScore() const {
        double score = -7.5;
        std::set<int> visited;
        for (int p = 0; p < n * n; ++p) {
            if (cells[p]) {
                score += cells[p];
                continue;
            }
            if (!visited.insert(p).second)
                continue;
            std::vector<int> region{p};
            std::set<int> colors;
            for (size_t i = 0; i < region.size(); ++i)
                for (auto d :
                     {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
                    int x = region[i] % n + d.first, y = region[i] / n + d.second;
                    if (!inside(x, y))
                        continue;
                    int q = y * n + x;
                    if (cells[q])
                        colors.insert(cells[q]);
                    else if (visited.insert(q).second)
                        region.push_back(q);
                }
            if (colors.size() == 1)
                score += *colors.begin() * int(region.size());
        }
        return score;
    }
    std::vector<BoardMove> draughtsLegal() const {
        std::vector<BoardMove> captures, quietMoves;
        auto walk = [&](auto &&self, std::vector<int> board, int start, int current, int piece,
                        std::vector<int> path, std::vector<int> taken) -> void {
            // Every landing ends a valid turn: taking another piece remains
            // a choice, just like declining the first capture altogether.
            if (!taken.empty())
                captures.push_back({start, current, 0, path, taken, false});
            int x = current % n, y = current / n;
            for (int dy : {-1, 1})
                for (int dx : {-1, 1}) {
                    int victim = -1;
                    for (int k = 1; inside(x + k * dx, y + k * dy); ++k) {
                        int to = (y + k * dy) * n + x + k * dx;
                        if (board[to]) {
                            if (victim >= 0 || board[to] * side > 0 ||
                                std::find(taken.begin(), taken.end(), to) != taken.end())
                                break;
                            victim = to;
                            if (std::abs(piece) == 1 && k != 1)
                                break;
                        } else if (victim >= 0) {
                            auto next = board;
                            next[current] = 0;
                            next[to] = piece;
                            auto moves = path;
                            auto victims = taken;
                            moves.push_back(to);
                            victims.push_back(victim);
                            self(self, std::move(next), start, to, piece, std::move(moves),
                                 std::move(victims));
                            if (std::abs(piece) == 1)
                                break;
                        } else if (std::abs(piece) == 1)
                            break;
                    }
                }
        };
        for (int from = 0; from < n * n; ++from) {
            const int piece = cells[from];
            if (piece * side <= 0)
                continue;
            walk(walk, cells, from, from, piece, {from}, {});
            for (int dy : {-1, 1})
                for (int dx : {-1, 1}) {
                    if (std::abs(piece) == 1 && dy != -side)
                        continue;
                    for (int k = 1; inside(from % n + k * dx, from / n + k * dy); ++k) {
                        int to = (from / n + k * dy) * n + from % n + k * dx;
                        if (cells[to])
                            break;
                        quietMoves.push_back({from, to, 0, {from, to}, {}, false});
                        if (std::abs(piece) == 1)
                            break;
                    }
                }
        }
        captures.insert(captures.end(), quietMoves.begin(), quietMoves.end());
        return captures;
    }
    std::vector<int> reversiFlips(int to) const {
        std::vector<int> flips;
        if (to < 0 || to >= n * n || cells[to])
            return flips;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy)
                    continue;
                std::vector<int> line;
                int x = to % n + dx, y = to / n + dy;
                while (inside(x, y) && at(x, y) == -side) {
                    line.push_back(y * n + x);
                    x += dx;
                    y += dy;
                }
                if (!line.empty() && inside(x, y) && at(x, y) == side)
                    flips.insert(flips.end(), line.begin(), line.end());
            }
        return flips;
    }
    std::vector<BoardMove> reversiPlacements() const {
        std::vector<BoardMove> moves;
        for (int p = 0; p < n * n; ++p) {
            auto flips = reversiFlips(p);
            if (!flips.empty())
                moves.push_back({-1, p, 0, {}, std::move(flips), false});
        }
        return moves;
    }
    std::vector<BoardMove> legal() const {
        if (done)
            return {};
        if (game == Game::Reversi) {
            auto moves = reversiPlacements();
            if (moves.empty())
                moves.push_back({-1, -1, 0, {}, {}, true});
            return moves;
        }
        if (game == Game::Chess)
            return chessLegal();
        if (game == Game::Draughts)
            return draughtsLegal();
        std::vector<BoardMove> result;
        for (int p = 0; p < n * n; ++p)
            if (!cells[p]) {
                auto copy = *this;
                if (copy.goPlace(p, false))
                    result.push_back({-1, p, 0, {}, {}, false});
            }
        result.push_back({-1, -1, 0, {}, {}, true});
        return result;
    }
    Board after(const BoardMove &m) const {
        Board next = *this;
        if (game == Game::Reversi) {
            if (m.pass) {
                require(reversiPlacements().empty(), "Passe Reversi interdite : coup disponible");
                ++next.passes;
            } else {
                auto flips = reversiFlips(m.to);
                require(!flips.empty(), "Coup Reversi illegal");
                next.cells[m.to] = side;
                for (int p : flips)
                    next.cells[p] = side;
                next.passes = 0;
            }
            next.side = -side;
            ++next.ply;
            if (next.reversiPlacements().empty()) {
                auto other = next;
                other.side = -next.side;
                if (other.reversiPlacements().empty()) {
                    next.done = true;
                    int black = int(std::count(next.cells.begin(), next.cells.end(), 1)),
                        white = int(std::count(next.cells.begin(), next.cells.end(), -1));
                    next.winner = black > white ? 1 : black < white ? -1 : 0;
                    next.reason = "Disques : noir " + std::to_string(black) + " · blanc " +
                                  std::to_string(white);
                }
            }
            next.history.push_back(next.hash());
            return next;
        }
        if (game == Game::Chess)
            next.chessApply(m);
        else if (game == Game::Draughts) {
            int piece = next.cells[m.from];
            next.cells[m.from] = 0;
            for (int p : m.captured)
                next.cells[p] = 0;
            if (std::abs(piece) == 1 && m.to / n == (side == 1 ? 0 : n - 1))
                piece = side * 2;
            next.cells[m.to] = piece;
            next.quiet = m.captured.empty() && std::abs(cells[m.from]) == 2 ? quiet + 1 : 0;
            next.side = -side;
            ++next.ply;
        } else {
            if (m.pass)
                ++next.passes;
            else {
                if (!next.goPlace(m.to))
                    throw std::logic_error("Coup Go illegal");
                next.passes = 0;
            }
            next.side = -side;
            ++next.ply;
        }
        if (game == Game::Go) {
            if (next.passes >= 2 || next.ply >= 360) {
                next.done = true;
                double s = next.goScore();
                next.winner = s > 0 ? 1 : -1;
                next.reason = "Score de surface : noir " + std::to_string(s);
            }
        } else {
            next.history.push_back(next.hash());
            const auto moves = next.legal();
            if (moves.empty()) {
                next.done = true;
                next.winner = game == Game::Draughts || next.inCheck(next.side) ? side : 0;
                next.reason = next.winner
                                  ? (game == Game::Chess ? "Échec et mat" : "Aucun coup possible")
                                  : "Pat";
            } else if (next.quiet >= (game == Game::Chess ? 100 : 50) ||
                       std::count(next.history.begin(), next.history.end(), next.hash()) >= 3 ||
                       next.ply >= 400) {
                next.done = true;
                next.reason = "Nulle : répétition, inactivité ou limite de coups";
            } else if (game == Game::Chess) {
                int material = 0;
                for (int p : next.cells)
                    if (std::abs(p) != 6 && p)
                        material += std::abs(p) == 2 || std::abs(p) == 3 ? 1 : 3;
                if (material <= 1) {
                    next.done = true;
                    next.reason = "Matériel insuffisant";
                }
            }
        }
        return next;
    }
    float material(int perspective) const {
        float value = 0;
        const float weights[] = {0, 1, 3, 3, 5, 9, 0};
        for (int p : cells)
            if (p)
                value +=
                    (p > 0 ? 1 : -1) * (game == Game::Chess      ? weights[std::abs(p)]
                                        : game == Game::Draughts ? (std::abs(p) == 2 ? 3.f : 1.f)
                                                                 : 1.f);
        return value * perspective;
    }
};
} // namespace arcade
