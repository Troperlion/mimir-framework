#pragma once
#include "board_rules.hpp"
#include "agent.hpp"
#include "ollama_opponent.hpp"
#include <deque>
#include "player_style.hpp"
#include <chrono>
#include <array>
#include <future>
#include <optional>
#include <thread>

namespace arcade {
// Runtime value views share the common model and Adam. Standalone networks
// remain available to the isolated regression suite. Samples are actual moves.
struct LiveValue {
    static constexpr int inputs = 1208;
    Game game;
    std::shared_ptr<Model> model;
    Optimizer localOptimizer;
    Optimizer &optimizer;
    uint64_t initialFingerprint = 0, currentFingerprint = 0, updates = 0, samples = 0;
    float loss = 0, emaLoss = 0;
    explicit LiveValue(Game selected, unsigned seed)
        : game(selected), optimizer(sharedArcade ? sharedArcade->optimizer : localOptimizer) {
        if (sharedArcade) {
            model = sharedArcade->model;
            initialFingerprint = currentFingerprint = fingerprint();
            return;
        }
        model = std::make_unique<Model>();
        model->setName(std::string("live_") + gameTitle(game));
        model->modelConfig = {{"type", "arcade_live_value"},
                              {"input_dim", inputs},
                              {"output_dim", 1},
                              {"grad_clip_norm", 2.f},
                              {"pretrained", false},
                              {"board_value_contract", gameSlug(game)}};
        const int widths[] = {inputs, 48, 24, 1};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            const std::string stem = "board/fc" + std::to_string(i);
            model->push(stem, "Linear", widths[i - 1] * widths[i] + widths[i]);
            auto &l = model->getMutableLayers().back();
            l.inputs = {previous};
            l.output = stem + "_linear";
            l.in_features = widths[i - 1];
            l.out_features = widths[i];
            l.use_bias = true;
            const std::string linearOutput = l.output;
            model->push(stem + "/activation", i == 3 ? "Tanh" : "ReLU", 0);
            auto &a = model->getMutableLayers().back();
            a.inputs = {linearOutput};
            a.output = i == 3 ? "x" : stem + "_hidden";
            previous = a.output;
        }
        model->allocateParams();
        model->initializeWeights("xavier", seed);
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
        initialFingerprint = currentFingerprint = fingerprint();
    }
    uint64_t fingerprint() const {
        uint64_t hash = 1469598103934665603ULL;
        for (const auto &l : model->getLayers())
            for (size_t i = 0; i < l.getWeightsSize(); ++i) {
                uint32_t bits;
                std::memcpy(&bits, l.getWeights() + i, 4);
                hash ^= bits;
                hash *= 1099511628211ULL;
            }
        return hash;
    }
    void cloneWeightsFrom(const LiveValue &source) {
        if (isSharedModel(*model))
            return;
        auto &dst = model->getMutableLayers();
        const auto &src = source.model->getLayers();
        require(dst.size() == src.size(), "Architectures de valeur incompatibles");
        for (size_t i = 0; i < dst.size(); ++i) {
            require(dst[i].getWeightsSize() == src[i].getWeightsSize(),
                    "Dimensions de valeur incompatibles");
            if (dst[i].getWeightsSize())
                std::copy_n(src[i].getWeights(), src[i].getWeightsSize(), dst[i].getWeights());
        }
        optimizer = Optimizer{};
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
        model->clearSerializedOptimizer();
        model->zeroGradients();
        initialFingerprint = currentFingerprint = fingerprint();
        updates = samples = 0;
        loss = emaLoss = 0;
    }
    static std::vector<float> encode(const Board &b) {
        std::vector<float> x(inputs, 0.f);
        for (int i = 0; i < b.n * b.n; ++i) {
            int p = b.cells[i] * b.side;
            if (!p)
                continue;
            int position = b.side == 1 ? i : b.n * b.n - 1 - i;
            int plane = std::abs(p) - 1 + (p < 0 ? 6 : 0);
            x[plane * 100 + position] = 1;
        }
        x[1200] = std::min(1.f, b.quiet / 100.f);
        x[1201] = b.ply / 400.f;
        x[1202] = b.passes / 2.f;
        x[1203] = (b.castle & (b.side == 1 ? 1 : 4)) ? 1 : 0;
        x[1204] = (b.castle & (b.side == 1 ? 2 : 8)) ? 1 : 0;
        x[1205] = b.ep < 0 ? 0.f : (b.ep % b.n + 1) / float(b.n);
        x[1206] = b.game == Game::Go ? b.side * .75f : 0.f;
        x[1207] = 1;
        return x;
    }
    std::vector<float> predict(const std::vector<float> &x, bool training = false) {
        auto y = arcadeForward(*model, game, SharedTask::Value, x, inputs, 1, training);
        require(y.size() == x.size() / inputs, "Dimensions de valeur live invalides");
        for (float v : y)
            require(std::isfinite(v), "Valeur live non finie");
        return y;
    }
    void learn(const std::vector<float> &x, const std::vector<float> &targets) {
        model->zeroGradients();
        auto y = predict(x, true);
        require(y.size() == targets.size(), "Cibles live incompatibles");
        std::vector<float> gradient(y.size());
        loss = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            float delta = y[i] - targets[i];
            loss += .5f * delta * delta / y.size();
            gradient[i] = delta / y.size();
        }
        arcadeBackward(*model, SharedTask::Value, gradient);
        arcadeStep(*model, optimizer, game, SharedTask::Value, .0006f);
        ++updates;
        samples += targets.size();
        emaLoss = updates == 1 ? loss : emaLoss * .95f + loss * .05f;
        currentFingerprint = fingerprint();
        require(std::isfinite(loss), "Perte live non finie");
    }
};
struct BoardCandidate {
    BoardMove move;
    float value = 0, bonus = 0, score = 0, styleDelta = 0, replyWeight = 0;
    std::string reply;
};
struct BoardSession {
    Board board;
    LiveValue network, opponent;
    std::mt19937 rng, opponentRng;
    int primarySide = 1;
    std::array<uint64_t, 2> agentMoves{};
    std::array<int, 2> selfplayWins{};
    int selfplayDraws = 0, selfplayGames = 0;
    std::array<int, 2> ollamaWins{};
    int ollamaDraws = 0, ollamaGames = 0, ollamaMoves = 0;
    bool selfplayOnly = true, selfplayStarted = false;
    bool ollamaOpponent = false, ollamaRequestActive = false, ollamaStepRequested = false;
    int ollamaSide = -1;
    std::string ollamaModel = "qwen3.5:latest", ollamaError;
    uint64_t ollamaGeneration = 0, ollamaRequestGeneration = 0;
    std::future<size_t> ollamaFuture;
    std::optional<size_t> ollamaReadyIndex;
    Board ollamaRequestBoard;
    std::vector<BoardMove> ollamaRequestMoves;
    float lastTarget = 0;
    int lastLearner = -1;

    std::unique_ptr<PlayerStyle> style;
    bool restoredPlayer = false;
    std::string anticipatedReply = "Pas encore de prédiction";
    float lastStyleDelta = 0, lastReplyWeight = 0;
    bool paused = true, human = false, exploring = false;
    int reflectionNodes = 0;
    int actorIndex() const {
        return human || ollamaOpponent ? 0 : (board.side == primarySide ? 0 : 1);
    }
    LiveValue &agent(int index) { return index == 0 ? network : opponent; }
    const LiveValue &agent(int index) const { return index == 0 ? network : opponent; }
    LiveValue &agentForSide(int side) {
        return agent(human || ollamaOpponent ? 0 : (side == primarySide ? 0 : 1));
    }
    const LiveValue &agentForSide(int side) const {
        return agent(human || ollamaOpponent ? 0 : (side == primarySide ? 0 : 1));
    }
    uint64_t totalUpdates() const { return network.updates + opponent.updates; }
    uint64_t totalSamples() const { return network.samples + opponent.samples; }
    float explorationRate() const {
        return human ? .02f : .04f + .21f * std::exp(-float(agentMoves[actorIndex()]) / 800.f);
    }
    int selected = -1, episodes = 0, winsWhite = 0, winsBlack = 0, draws = 0, totalMoves = 0;
    int humanWins = 0, aiWins = 0, humanDraws = 0, humanTurns = 0, nonHumanTurns = 0;
    float rate = 2, accumulator = 0, finishedWait = 0;
    std::string lastMove = "Aucun coup joué", message = "Espace : démarrer l’apprentissage";
    std::vector<BoardCandidate> candidates;
    std::vector<std::vector<float>> trajectory;
    std::vector<int> trajectorySides, trajectoryAgents;
    std::deque<float> losses;
    explicit BoardSession(Game game, unsigned seed)
        : board(game), network(game, seed), opponent(game, seed), rng(seed),
          opponentRng(seed ^ 0x9e3779b9u) {
        style = std::make_unique<PlayerStyle>(seed + 900, game);
        refresh();
    }
    bool samePosition(const Board &a, const Board &b) const {
        return a.game == b.game && a.n == b.n && a.cells == b.cells && a.side == b.side &&
               a.ply == b.ply && a.quiet == b.quiet && a.castle == b.castle && a.ep == b.ep &&
               a.passes == b.passes && a.history == b.history && a.done == b.done &&
               a.winner == b.winner;
    }
    void invalidateOllamaTurn() {
        ++ollamaGeneration;
        ollamaRequestActive = false;
        ollamaStepRequested = false;
        ollamaReadyIndex.reset();
        ollamaRequestMoves.clear();
        ollamaError.clear();
    }
    void toggleHuman() {
        human = !human;
        if (human)
            ollamaOpponent = false;
        invalidateOllamaTurn();
        message = human ? "Mode humain" : "Mode auto-jeu";
        refresh();
    }
    void toggleOllama() {
        if (board.ply > 0)
            selfplayOnly = false;
        if (!ollamaOpponent) {
            ollamaModel = ollamaModelName();
            ollamaOpponent = true;
            human = false;
            primarySide = 1;
            message = "Mímir contre Ollama · Espace pour démarrer";
        } else {
            ollamaOpponent = false;
            message = "Mode auto-jeu Mímir contre Mímir";
        }
        invalidateOllamaTurn();
        refresh();
    }
    void applyOllamaTurn() {
        if (!ollamaReadyIndex)
            return;
        if (!ollamaOpponent || !samePosition(board, ollamaRequestBoard) ||
            *ollamaReadyIndex >= ollamaRequestMoves.size()) {
            ollamaReadyIndex.reset();
            ollamaRequestMoves.clear();
            ollamaStepRequested = false;
            return;
        }
        const auto action = ollamaRequestMoves[*ollamaReadyIndex];
        ollamaReadyIndex.reset();
        ollamaRequestMoves.clear();
        ollamaStepRequested = false;
        move(action, false, false, true);
    }
    void pollOllamaTurn() {
        if (!ollamaFuture.valid() ||
            ollamaFuture.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        try {
            const size_t index = ollamaFuture.get();
            const bool current = ollamaRequestActive &&
                                 ollamaRequestGeneration == ollamaGeneration && ollamaOpponent &&
                                 samePosition(board, ollamaRequestBoard);
            ollamaRequestActive = false;
            if (!current) {
                ollamaRequestMoves.clear();
                ollamaStepRequested = false;
                return;
            }
            if (index >= ollamaRequestMoves.size()) {
                ollamaRequestMoves.clear();
                ollamaStepRequested = false;
                ollamaError = "Index de coup Ollama hors limites";
                message = "Erreur Ollama : " + ollamaError;
                paused = true;
                return;
            }
            ollamaReadyIndex = index;
            ollamaError.clear();
            if (!paused || ollamaStepRequested)
                applyOllamaTurn();
            else
                message = "Ollama a choisi un coup · Espace pour reprendre, S pour jouer";
        } catch (const std::exception &error) {
            const bool current = ollamaRequestActive &&
                                 ollamaRequestGeneration == ollamaGeneration && ollamaOpponent;
            ollamaRequestActive = false;
            ollamaRequestMoves.clear();
            ollamaReadyIndex.reset();
            ollamaStepRequested = false;
            if (current) {
                ollamaError = error.what();
                message = "Erreur Ollama : " + ollamaError;
                paused = true;
            }
        }
    }
    void requestOllamaTurn(bool singleStep = false) {
        if (!ollamaOpponent || board.done || board.side != ollamaSide || ollamaReadyIndex ||
            ollamaRequestActive)
            return;
        if (ollamaFuture.valid())
            return;
        const auto moves = board.legal();
        if (moves.empty())
            return;
        ollamaRequestBoard = board;
        ollamaRequestMoves = moves;
        ollamaRequestGeneration = ollamaGeneration;
        ollamaRequestActive = true;
        ollamaStepRequested = singleStep;
        ollamaError.clear();
        const Board position = ollamaRequestBoard;
        const std::string previousMove = lastMove;
        const std::string model = ollamaModel;
        auto promise = std::make_shared<std::promise<size_t>>();
        ollamaFuture = promise->get_future();
        std::thread worker;
        try {
            worker = std::thread([promise, position, moves, previousMove, model]() {
                try {
                    promise->set_value(chooseOllamaBoardMove(position, moves, previousMove, model));
                } catch (...) {
                    promise->set_exception(std::current_exception());
                }
            });
            worker.detach();
        } catch (...) {
            if (worker.joinable())
                worker.join();
            ollamaFuture = {};
            ollamaRequestActive = false;
            ollamaRequestMoves.clear();
            ollamaStepRequested = false;
            throw;
        }
        message = "Ollama réfléchit...";
    }
    void refresh() {
        candidates.clear();
        if (board.done)
            return;
        const auto moves = board.legal();
        std::vector<float> input;
        std::vector<Board> next;
        for (const auto &m : moves) {
            next.push_back(board.after(m));
            auto x = LiveValue::encode(next.back());
            input.insert(input.end(), x.begin(), x.end());
        }
        if (input.empty())
            return;
        const auto values = agentForSide(-board.side).predict(input);
        for (size_t i = 0; i < moves.size(); ++i) {
            const auto &state = next[i];
            float bonus = .025f * (state.material(board.side) - board.material(board.side));
            float v = state.done ? (state.winner == 0            ? 0.f
                                    : state.winner == board.side ? 1.f
                                                                 : -1.f)
                                 : -.99f * values[i];
            candidates.push_back({moves[i], v, bonus, state.done ? v : v + bonus, 0, 0, {}});
        }
        // Selective third ply: deepen the four leading proposals, considering
        // both the strongest reply and the opponent's most likely reply.
        std::vector<size_t> order(candidates.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return candidates[a].score > candidates[b].score;
        });
        reflectionNodes = int(moves.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            auto &candidate = candidates[i];
            const auto &state = next[i];
            if (state.done)
                continue;
            const auto replies = state.legal();
            if (replies.empty())
                continue;
            bool personal = style && human && board.side == -1 && style->observations;
            std::vector<float> weights(replies.size(), 1.f / replies.size());
            if (personal)
                weights = style->predict(state, replies);
            std::vector<Board> outcomes;
            std::vector<float> batch;
            for (const auto &reply : replies) {
                outcomes.push_back(state.after(reply));
                auto x = LiveValue::encode(outcomes.back());
                batch.insert(batch.end(), x.begin(), x.end());
            }
            const auto tails = agentForSide(board.side).predict(batch);
            std::vector<float> responseValues;
            for (size_t j = 0; j < outcomes.size(); ++j) {
                const auto &outcome = outcomes[j];
                responseValues.push_back(outcome.done ? (outcome.winner == 0            ? 0.f
                                                         : outcome.winner == board.side ? 1.f
                                                                                        : -1.f)
                                                      : .025f * (outcome.material(board.side) -
                                                                 state.material(board.side)) +
                                                            .99f * tails[j]);
            }
            reflectionNodes += int(replies.size());
            size_t worst = size_t(std::min_element(responseValues.begin(), responseValues.end()) -
                                  responseValues.begin());
            size_t likely =
                size_t(std::max_element(weights.begin(), weights.end()) - weights.begin());
            if (std::find(order.begin(), order.begin() + std::min<size_t>(4, order.size()), i) !=
                order.begin() + std::min<size_t>(4, order.size())) {
                for (size_t j = 0; j < outcomes.size(); ++j)
                    if ((j == worst || (personal && j == likely)) && !outcomes[j].done) {
                        const auto continuations = outcomes[j].legal();
                        if (continuations.empty())
                            continue;
                        std::vector<Board> futures;
                        std::vector<float> input;
                        for (const auto &m : continuations) {
                            futures.push_back(outcomes[j].after(m));
                            auto x = LiveValue::encode(futures.back());
                            input.insert(input.end(), x.begin(), x.end());
                        }
                        const auto values = agentForSide(-board.side).predict(input);
                        float best = -1e30f;
                        for (size_t k = 0; k < futures.size(); ++k) {
                            const auto &future = futures[k];
                            float value = future.done ? (future.winner == 0            ? 0.f
                                                         : future.winner == board.side ? 1.f
                                                                                       : -1.f)
                                                      : .025f * (future.material(board.side) -
                                                                 outcomes[j].material(board.side)) -
                                                            .99f * values[k];
                            best = std::max(best, value);
                        }
                        responseValues[j] = .025f * (outcomes[j].material(board.side) -
                                                     state.material(board.side)) +
                                            .99f * best;
                        reflectionNodes += int(continuations.size());
                    }
            }
            worst = size_t(std::min_element(responseValues.begin(), responseValues.end()) -
                           responseValues.begin());
            candidate.value = .99f * responseValues[worst];
            candidate.score = candidate.bonus + candidate.value;
            candidate.reply = state.label(replies[worst]);
            if (personal) {
                float expected = 0;
                for (size_t j = 0; j < weights.size(); ++j)
                    expected += weights[j] * responseValues[j];
                // Never buy more than a quarter-point of tactical risk to exploit a habit.
                candidate.styleDelta =
                    std::min(.25f, style->weight() * style->confidence(weights) * .99f *
                                       (expected - responseValues[worst]));
                candidate.score += candidate.styleDelta;
                candidate.reply = state.label(replies[likely]);
                candidate.replyWeight = weights[likely];
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const auto &a, const auto &b) { return a.score > b.score; });
    }
    void prepareSelfplay() {
        if (!human && !ollamaOpponent && !selfplayStarted) {
            if (!opponent.updates)
                opponent.cloneWeightsFrom(network);
            selfplayStarted = true;
            refresh();
        }
    }
    void move(BoardMove action, bool exploration = false, bool fromHuman = false,
              bool fromOllama = false) {
        if (board.done)
            return;
        prepareSelfplay();
        if (style) {
            for (const auto &c : candidates)
                if (PlayerStyle::sameMove(c.move, action)) {
                    anticipatedReply = c.reply.empty() ? "Aucune réponse à prévoir" : c.reply;
                    lastStyleDelta = c.styleDelta;
                    lastReplyWeight = c.replyWeight;
                    break;
                }
        }
        if (style && fromHuman)
            style->observe(board, action);
        if (human || fromHuman)
            selfplayOnly = false;
        if (board.side == 1) {
            if (fromHuman)
                ++humanTurns;
            else
                ++nonHumanTurns;
        }
        auto before = LiveValue::encode(board);
        const int mover = board.side, owner = actorIndex();
        auto next = board.after(action);
        const float reward = .025f * (next.material(mover) - board.material(mover));
        const float tail =
            next.done ? 0.f : agentForSide(next.side).predict(LiveValue::encode(next))[0];
        const float target = next.done ? (next.winner == 0       ? 0.f
                                          : next.winner == mover ? 1.f
                                                                 : -1.f)
                                       : std::clamp(reward - .99f * tail, -1.f, 1.f);
        trajectory.push_back(before);
        trajectorySides.push_back(mover);
        trajectoryAgents.push_back(owner);
        agent(owner).learn(before, {target});
        if (fromOllama)
            ++ollamaMoves;
        else
            ++agentMoves[owner];
        lastTarget = target;
        lastLearner = owner;
        lastMove = (fromOllama   ? std::string("Ollama · ")
                    : human      ? std::string{}
                    : owner == 0 ? "IA A · "
                                 : "IA B · ") +
                   board.colorName(mover) + " : " + board.label(action);
        board = std::move(next);
        ++totalMoves;
        selected = -1;
        exploring = exploration;
        losses.push_back(agent(owner).emaLoss);
        if (losses.size() > 100)
            losses.pop_front();
        if (board.done) {
            if (humanTurns > 0 && nonHumanTurns == 0) {
                if (board.winner == 1)
                    ++humanWins;
                else if (board.winner == -1)
                    ++aiWins;
                else
                    ++humanDraws;
            }
            ++episodes;
            if (board.winner == 1)
                ++winsWhite;
            else if (board.winner == -1)
                ++winsBlack;
            else
                ++draws;
            if (selfplayOnly) {
                if (ollamaOpponent) {
                    ++ollamaGames;
                    if (!board.winner)
                        ++ollamaDraws;
                    else
                        ++ollamaWins[board.winner == primarySide ? 0 : 1];
                } else {
                    ++selfplayGames;
                    if (!board.winner)
                        ++selfplayDraws;
                    else
                        ++selfplayWins[board.winner == primarySide ? 0 : 1];
                }
            }
            // Credit only the positions this particular network actually played.
            // Ownership is recorded per move so changing human/auto mid-game
            // never redirects earlier samples into the wrong optimizer.
            for (int index = 0; index < 2; ++index) {
                std::vector<float> batch, targets;
                for (size_t i = 0; i < trajectory.size(); ++i)
                    if (trajectoryAgents[i] == index) {
                        batch.insert(batch.end(), trajectory[i].begin(), trajectory[i].end());
                        targets.push_back(board.winner == 0                    ? 0.f
                                          : board.winner == trajectorySides[i] ? 1.f
                                                                               : -1.f);
                    }
                if (!batch.empty())
                    agent(index).learn(batch, targets);
            }
            message = board.reason;
            finishedWait = 0;
        } else
            message = fromOllama    ? "Coup légal choisi par Ollama"
                      : exploration ? "Exploration : coup légal aléatoire"
                                    : "Coup choisi après anticipation des réponses";
        refresh();
    }
    void step() {
        if (board.done || candidates.empty())
            return;
        if (ollamaOpponent && board.side == ollamaSide) {
            if (ollamaReadyIndex)
                applyOllamaTurn();
            else if (ollamaRequestActive)
                ollamaStepRequested = true;
            else
                requestOllamaTurn(true);
            return;
        }
        prepareSelfplay();
        auto &random = actorIndex() == 0 ? rng : opponentRng;
        const bool explore = double(random()) / std::mt19937::max() < explorationRate();
        const auto action = candidates[explore ? random() % candidates.size() : 0].move;
        move(action, explore);
    }
    void newGame() {
        invalidateOllamaTurn();
        if (board.done && selfplayOnly && !ollamaOpponent)
            primarySide = -primarySide;
        board.reset();
        humanTurns = nonHumanTurns = 0;
        selfplayOnly = true;
        trajectory.clear();
        trajectorySides.clear();
        trajectoryAgents.clear();
        selected = -1;
        accumulator = finishedWait = 0;
        message = "Nouvelle partie ; les deux IA conservent leurs poids";
        refresh();
    }
    void advance(float dt) {
        pollOllamaTurn();
        if (paused)
            return;
        if (board.done) {
            finishedWait += dt;
            if (finishedWait > 3)
                newGame();
            return;
        }
        if (ollamaOpponent && board.side == ollamaSide) {
            if (ollamaReadyIndex)
                applyOllamaTurn();
            else
                requestOllamaTurn();
            return;
        }
        if (human && board.side == 1)
            return;
        accumulator += dt;
        int limit = 0;
        while (accumulator >= 1 / rate && !board.done && !(human && board.side == 1) &&
               !(ollamaOpponent && board.side == ollamaSide) && limit++ < 3) {
            accumulator -= 1 / rate;
            step();
        }
        if (ollamaOpponent && board.side == ollamaSide)
            requestOllamaTurn();
    }
    void click(int x, int y) {
        if (!human || paused || board.done || board.side != 1)
            return;
        if (x < 0 || y < 0 || x >= board.n || y >= board.n)
            return;
        int to = y * board.n + x;
        if (board.game == Game::Go || board.game == Game::Reversi) {
            for (const auto &c : candidates)
                if (!c.move.pass && c.move.to == to) {
                    move(c.move, false, true);
                    return;
                }
            message = "Case interdite : aucun coup légal ici";
            return;
        }
        const BoardCandidate *chosen = nullptr;
        for (const auto &c : candidates)
            if (c.move.from == selected && c.move.to == to && (!chosen || c.move.promotion == 5))
                chosen = &c;
        if (chosen) {
            move(chosen->move, false, true);
            return;
        }
        selected = board.cells[to] * board.side > 0 ? to : -1;
    }
    void pass() {
        if (human && !paused && board.side == 1)
            for (const auto &c : candidates)
                if (c.move.pass) {
                    move(c.move, false, true);
                    return;
                }
    }
    json boardState() const {
        return {{"game", gameSlug(board.game)}, {"n", board.n},       {"cells", board.cells},
                {"side", board.side},           {"ply", board.ply},   {"quiet", board.quiet},
                {"castle", board.castle},       {"ep", board.ep},     {"passes", board.passes},
                {"winner", board.winner},       {"done", board.done}, {"reason", board.reason},
                {"history", board.history}};
    }
    void restoreBoard(const json &state) {
        require(state.at("game") == gameSlug(board.game), "Partie sauvegardée d'un autre jeu");
        const int expected = board.game == Game::Go ? 9 : board.game == Game::Draughts ? 10 : 8;
        board.n = state.at("n");
        board.cells = state.at("cells").get<std::vector<int>>();
        board.side = state.at("side");
        board.ply = state.at("ply");
        board.quiet = state.at("quiet");
        board.castle = state.at("castle");
        board.ep = state.at("ep");
        board.passes = state.at("passes");
        board.winner = state.at("winner");
        board.done = state.at("done");
        board.reason = state.at("reason");
        board.history = state.at("history").get<std::vector<uint64_t>>();
        require(board.n == expected && board.cells.size() == size_t(expected * expected) &&
                    (board.side == 1 || board.side == -1) && board.ply >= 0 && board.ply <= 400 &&
                    board.quiet >= 0 && board.castle >= 0 && board.castle <= 15 && board.ep >= -1 &&
                    board.ep < expected * expected && board.passes >= 0 && board.passes <= 2 &&
                    board.winner >= -1 && board.winner <= 1 && board.history.size() <= 4096 &&
                    (board.done || !board.winner),
                "Etat de plateau invalide");
        const int pieceLimit = board.game == Game::Chess ? 6 : board.game == Game::Draughts ? 2 : 1;
        for (int piece : board.cells)
            require(piece >= -pieceLimit && piece <= pieceLimit, "Pièce sauvegardée invalide");
    }
    std::string profileContract(int version) const {
        return (sharedArcade ? std::string("shared_v1_") : std::string{}) +
               (board.game == Game::Draughts ? std::string("draughts")
                                             : std::string(gameSlug(board.game))) +
               "_personal_v" + std::to_string(version);
    }
    static json valueState(const LiveValue &value) {
        return {{"initial_fingerprint", value.initialFingerprint},
                {"current_fingerprint", value.fingerprint()},
                {"updates", value.updates},
                {"samples", value.samples},
                {"loss", value.loss},
                {"ema_loss", value.emaLoss}};
    }
    static void restoreValueState(LiveValue &value, const json &state) {
        value.initialFingerprint = state.at("initial_fingerprint");
        value.currentFingerprint = value.fingerprint();
        require(isSharedModel(*value.model) ||
                    value.currentFingerprint == state.at("current_fingerprint").get<uint64_t>(),
                "Empreinte de valeur incorrecte");
        value.updates = state.at("updates");
        value.samples = state.at("samples");
        value.loss = state.at("loss");
        value.emaLoss = state.at("ema_loss");
        require(std::isfinite(value.loss) && std::isfinite(value.emaLoss),
                "Perte de valeur sauvegardée invalide");
    }
    void savePlayer(const fs::path &root) {
        require(style != nullptr, "Profil personnel absent");
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto folder = root / "snapshots" / name;
        savePersonalNetwork(*network.model, network.optimizer, folder / "value");
        savePersonalNetwork(*opponent.model, opponent.optimizer, folder / "opponent");
        savePersonalNetwork(*style->model, style->optimizer, folder / "style");
        std::ostringstream randomA, randomB;
        randomA << rng;
        randomB << opponentRng;
        writeJson(folder / "profile.json",
                  {{"contract", profileContract(2)},
                   {"style", style->state()},
                   {"style_fingerprint", boardFingerprint(*style->model)},
                   {"agents", json::array({valueState(network), valueState(opponent)})},
                   {"board", boardState()},
                   {"primary_side", primarySide},
                   {"ollama_opponent", ollamaOpponent},
                   {"ollama_side", ollamaSide},
                   {"ollama_model", ollamaModel},
                   {"rng", randomA.str()},
                   {"opponent_rng", randomB.str()},
                   {"agent_moves", agentMoves},
                   {"selfplay_wins", selfplayWins},
                   {"selfplay_draws", selfplayDraws},
                   {"selfplay_games", selfplayGames},
                   {"selfplay_only", selfplayOnly},
                   {"selfplay_started", selfplayStarted},
                   {"ollama_wins", ollamaWins},
                   {"ollama_draws", ollamaDraws},
                   {"ollama_games", ollamaGames},
                   {"ollama_moves", ollamaMoves},
                   {"trajectory", trajectory},
                   {"trajectory_sides", trajectorySides},
                   {"trajectory_agents", trajectoryAgents},
                   {"moves", totalMoves},
                   {"episodes", episodes},
                   {"wins_white", winsWhite},
                   {"wins_black", winsBlack},
                   {"draws", draws},
                   {"human_wins", humanWins},
                   {"ai_wins", aiWins},
                   {"human_draws", humanDraws},
                   {"human_turns", humanTurns},
                   {"non_human_turns", nonHumanTurns},
                   {"human", human},
                   {"rate", rate},
                   {"accumulator", accumulator},
                   {"finished_wait", finishedWait},
                   {"losses", losses},
                   {"last_move", lastMove},
                   {"message", message},
                   {"exploring", exploring},
                   {"last_target", lastTarget},
                   {"last_learner", lastLearner},
                   {"anticipated_reply", anticipatedReply},
                   {"last_style_delta", lastStyleDelta},
                   {"last_reply_weight", lastReplyWeight}});
        writeJson(root / "latest.json", {{"snapshot", name}});
        std::vector<fs::path> snapshots;
        for (const auto &entry : fs::directory_iterator(root / "snapshots"))
            if (entry.is_directory() &&
                entry.path().filename().string().rfind("generation_", 0) == 0)
                snapshots.push_back(entry.path());
        std::sort(snapshots.begin(), snapshots.end());
        while (snapshots.size() > 2) {
            fs::remove_all(snapshots.front());
            snapshots.erase(snapshots.begin());
        }
    }
    void loadPlayer(const fs::path &root) {
        require(style != nullptr, "Profil personnel absent");
        const auto name = readJson(root / "latest.json").at("snapshot").get<std::string>();
        require(name.rfind("generation_", 0) == 0 && name.find_first_of("/\\") == std::string::npos,
                "Snapshot personnel invalide");
        const auto folder = root / "snapshots" / name;
        const auto meta = readJson(folder / "profile.json");
        const bool modern = meta.at("contract") == profileContract(2);
        require(modern || meta.at("contract") == profileContract(1),
                "Profil personnel incompatible");
        if (modern) {
            require(meta.at("agents").size() == 2, "Deux réseaux de valeur sont requis");
            loadPersonalNetwork(*network.model, network.optimizer, folder / "value",
                                meta.at("agents")[0].at("current_fingerprint"),
                                "board_value_contract", gameSlug(board.game));
            loadPersonalNetwork(*opponent.model, opponent.optimizer, folder / "opponent",
                                meta.at("agents")[1].at("current_fingerprint"),
                                "board_value_contract", gameSlug(board.game));
            restoreValueState(network, meta.at("agents")[0]);
            restoreValueState(opponent, meta.at("agents")[1]);
        } else {
            loadPersonalNetwork(*network.model, network.optimizer, folder / "value",
                                meta.at("value_fingerprint"), "board_value_contract",
                                gameSlug(board.game));
            network.initialFingerprint = meta.at("initial_fingerprint");
            network.currentFingerprint = network.fingerprint();
            network.updates = meta.at("value_updates");
            network.samples = meta.at("value_samples");
            network.loss = meta.at("value_loss");
            network.emaLoss = meta.at("value_ema_loss");
            // Legacy snapshots had one critic. Preserve it and the human profile;
            // B receives identical weights with its own fresh Adam moments.
            opponent.cloneWeightsFrom(network);
            selfplayStarted = false;
            primarySide = 1;
            board.reset();
            trajectory.clear();
            trajectorySides.clear();
            trajectoryAgents.clear();
            losses.clear();
            selfplayWins = {0, 0};
            selfplayGames = selfplayDraws = 0;
            selfplayOnly = true;
            winsWhite = winsBlack = draws = humanTurns = nonHumanTurns = 0;
            accumulator = finishedWait = 0;
            agentMoves = {uint64_t(meta.at("moves").get<int>()), 0};
        }
        loadPersonalNetwork(*style->model, style->optimizer, folder / "style",
                            meta.at("style_fingerprint"), "style_contract", style->contractName());
        style->restore(meta.at("style"));
        totalMoves = meta.at("moves");
        episodes = meta.at("episodes");
        humanWins = meta.value("human_wins", 0);
        aiWins = meta.value("ai_wins", 0);
        humanDraws = meta.value("human_draws", 0);
        if (modern) {
            restoreBoard(meta.at("board"));
            primarySide = meta.at("primary_side");
            agentMoves = meta.at("agent_moves").get<decltype(agentMoves)>();
            selfplayWins = meta.at("selfplay_wins").get<decltype(selfplayWins)>();
            selfplayDraws = meta.at("selfplay_draws");
            selfplayGames = meta.at("selfplay_games");
            selfplayOnly = meta.at("selfplay_only");
            selfplayStarted = meta.at("selfplay_started");
            ollamaWins = meta.value("ollama_wins", decltype(ollamaWins){});
            ollamaDraws = meta.value("ollama_draws", 0);
            ollamaGames = meta.value("ollama_games", 0);
            ollamaMoves = meta.value("ollama_moves", 0);
            trajectory = meta.at("trajectory").get<decltype(trajectory)>();
            trajectorySides = meta.at("trajectory_sides").get<decltype(trajectorySides)>();
            trajectoryAgents = meta.at("trajectory_agents").get<decltype(trajectoryAgents)>();
            require((primarySide == 1 || primarySide == -1) && trajectory.size() <= 400 &&
                        trajectory.size() == trajectorySides.size() &&
                        trajectory.size() == trajectoryAgents.size(),
                    "Trajectoire de plateau invalide");
            for (size_t i = 0; i < trajectory.size(); ++i) {
                require(trajectory[i].size() == LiveValue::inputs &&
                            (trajectorySides[i] == 1 || trajectorySides[i] == -1) &&
                            trajectoryAgents[i] >= 0 && trajectoryAgents[i] < 2,
                        "Transition de plateau invalide");
                for (float value : trajectory[i])
                    require(std::isfinite(value), "Transition de plateau non finie");
            }
            std::istringstream randomA(meta.at("rng").get<std::string>()),
                randomB(meta.at("opponent_rng").get<std::string>());
            require(bool(randomA >> rng) && bool(randomB >> opponentRng), "RNG auto-jeu invalide");
            winsWhite = meta.at("wins_white");
            winsBlack = meta.at("wins_black");
            draws = meta.at("draws");
            humanTurns = meta.at("human_turns");
            nonHumanTurns = meta.at("non_human_turns");
            human = meta.at("human");
            rate = meta.at("rate");
            accumulator = meta.at("accumulator");
            finishedWait = meta.at("finished_wait");
            losses = meta.at("losses").get<decltype(losses)>();
            ollamaOpponent = meta.value("ollama_opponent", false);
            ollamaSide = meta.value("ollama_side", -1);
            ollamaModel = meta.value("ollama_model", ollamaModel);
            require((ollamaSide == 1 || ollamaSide == -1) && validOllamaModelName(ollamaModel),
                    "Profil Ollama invalide");
            if (ollamaOpponent)
                human = false;
            lastMove = meta.at("last_move");
            message = meta.at("message");
            exploring = meta.at("exploring");
            lastTarget = meta.at("last_target");
            lastLearner = meta.at("last_learner");
            anticipatedReply = meta.at("anticipated_reply");
            lastStyleDelta = meta.at("last_style_delta");
            lastReplyWeight = meta.at("last_reply_weight");
            require(std::isfinite(rate) && rate >= .5f && rate <= 20 &&
                        std::isfinite(accumulator) && accumulator >= 0 &&
                        std::isfinite(finishedWait) && finishedWait >= 0 &&
                        std::isfinite(lastTarget) && lastLearner >= -1 && lastLearner <= 1 &&
                        losses.size() <= 100,
                    "Session de plateau invalide");
            for (float value : losses)
                require(std::isfinite(value), "Historique de plateau invalide");
        }
        require(totalMoves >= 0 && episodes >= 0 && humanWins >= 0 && aiWins >= 0 &&
                    humanDraws >= 0 && ollamaMoves >= 0 && selfplayGames >= 0 &&
                    selfplayGames <= episodes && selfplayWins[0] >= 0 && selfplayWins[1] >= 0 &&
                    selfplayDraws >= 0 &&
                    selfplayWins[0] + selfplayWins[1] + selfplayDraws == selfplayGames &&
                    agentMoves[0] + agentMoves[1] + uint64_t(ollamaMoves) == uint64_t(totalMoves),
                "Compteurs de plateau invalides");
        require(ollamaGames >= 0 && ollamaGames <= episodes && ollamaWins[0] >= 0 &&
                    ollamaWins[1] >= 0 && ollamaDraws >= 0 &&
                    ollamaWins[0] + ollamaWins[1] + ollamaDraws == ollamaGames,
                "Compteurs de duel Ollama invalides");
        restoredPlayer = true;
        paused = true;
        selected = -1;
        refresh();
    }
    json report() const {
        json agents = json::array();
        for (int index = 0; index < 2; ++index) {
            const auto &value = agent(index);
            agents.push_back({{"id", index == 0 ? "A" : "B"},
                              {"side", index == 0 ? primarySide : -primarySide},
                              {"updates", value.updates},
                              {"samples", value.samples},
                              {"moves", agentMoves[index]},
                              {"initial_fingerprint", value.initialFingerprint},
                              {"current_fingerprint", value.fingerprint()},
                              {"loss", value.loss},
                              {"ema_loss", value.emaLoss},
                              {"parameters", value.model->totalParamCount()},
                              {"optimizer_step", value.optimizer.step}});
        }
        return {{"game", gameTitle(board.game)},
                {"pretrained", false},
                {"checkpoint_loaded", restoredPlayer},
                {"two_ai_selfplay", !human && !ollamaOpponent},
                {"primary_side", primarySide},
                {"selfplay_started", selfplayStarted},
                {"active_agent", actorIndex() == 0 ? "A" : "B"},
                {"agents", agents},
                {"board", boardState()},
                {"mimir_vs_ollama", ollamaOpponent},
                {"ollama_model", ollamaModel},
                {"selfplay_wins", selfplayWins},
                {"selfplay_draws", selfplayDraws},
                {"selfplay_games", selfplayGames},
                {"ollama_wins", ollamaWins},
                {"ollama_draws", ollamaDraws},
                {"ollama_games", ollamaGames},
                {"ollama_moves", ollamaMoves},
                {"updates", totalUpdates()},
                {"samples", totalSamples()},
                {"moves", totalMoves},
                {"episodes", episodes},
                {"human_wins", humanWins},
                {"ai_wins", aiWins},
                {"human_draws", humanDraws},
                {"ollama_opponent", ollamaOpponent},
                {"ollama_side", ollamaSide},
                {"ollama_thinking", ollamaRequestActive},
                {"ollama_error", ollamaError},
                {"initial_fingerprint", network.initialFingerprint},
                {"current_fingerprint", network.fingerprint()},
                {"style_observations", style ? style->observations : 0},
                {"style_updates", style ? style->updates : 0},
                {"reflection_nodes", reflectionNodes},
                {"reflection_depth", 3},
                {"exploration_rate", explorationRate()},
                {"opponent_prediction_skill", style ? style->predictionSkill : 0},
                {"style_adaptation", lastStyleDelta},
                {"anticipated_reply", anticipatedReply},
                {"paused", paused},
                {"human", human},
                {"loss", agent(actorIndex()).loss},
                {"parameters", network.model->totalParamCount()}};
    }
};
} // namespace arcade
