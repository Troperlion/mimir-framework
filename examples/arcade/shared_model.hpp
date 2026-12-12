#pragma once
#include "environment.hpp"
#include "Model.hpp"
#include "Serialization/Serialization.hpp"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>

namespace arcade {
enum class SharedTask { Action, Value, Style };

// A single native network and a single Adam state serve every game and role.
// Adapters preserve each simulator's compact observations/actions; the game
// and task indicators disambiguate their meaning inside the shared trunk.
struct SharedArcadeModel {
    static constexpr int observationWidth = 1208, gameCount = 10, taskCount = 3;
    static constexpr int inputs = observationWidth + gameCount + taskCount, outputs = 123;
    inline static constexpr const char *contract =
        "arcade_common_obs1208_game10_task3_actions121_value_style_v1";
    std::shared_ptr<Model> model;
    Optimizer optimizer;
    uint64_t initialFingerprint = 0, updates = 0;
    std::array<uint64_t, gameCount> perGameUpdates{};
    std::array<uint64_t, taskCount> perTaskUpdates{};
    bool loaded = false;
    unsigned seed = 0;

    explicit SharedArcadeModel(unsigned initialSeed) : model(std::make_shared<Model>()) {
        model->setName("arcade_shared_multigame_v1");
        model->modelConfig = {{"type", "arcade_shared_multigame"},
                              {"shared_arcade_contract", contract},
                              {"input_dim", inputs},
                              {"output_dim", outputs},
                              {"grad_clip_norm", 5.f}};
        const int widths[] = {inputs, 96, 64, outputs};
        std::string previous = "__input__";
        for (int i = 1; i < 4; ++i) {
            const std::string stem = "arcade_shared/fc" + std::to_string(i);
            model->push(stem, "Linear", widths[i - 1] * widths[i] + widths[i]);
            auto &l = model->getMutableLayers().back();
            l.inputs = {previous};
            l.output = i == 3 ? "x" : stem + "/linear";
            l.in_features = widths[i - 1];
            l.out_features = widths[i];
            l.use_bias = true;
            previous = l.output;
            if (i < 3) {
                model->push(stem + "/relu", "ReLU", 0);
                auto &a = model->getMutableLayers().back();
                a.inputs = {previous};
                a.output = stem + "/hidden";
                previous = a.output;
            }
        }
        model->allocateParams();
        reset(initialSeed);
    }
    static void check(bool valid, const std::string &message) {
        if (!valid)
            throw std::runtime_error(message);
    }
    static int taskOffset(SharedTask task) {
        return task == SharedTask::Action ? 0 : task == SharedTask::Value ? 121 : 122;
    }
    uint64_t fingerprint() const {
        uint64_t hash = 1469598103934665603ULL;
        for (const auto &l : model->getLayers())
            for (size_t i = 0; i < l.getWeightsSize(); ++i) {
                uint32_t bits;
                std::memcpy(&bits, l.getWeights() + i, sizeof(bits));
                hash ^= bits;
                hash *= 1099511628211ULL;
            }
        return hash;
    }
    void reset(unsigned nextSeed) {
        seed = nextSeed;
        model->initializeWeights("xavier", seed);
        model->zeroGradients();
        model->clearSerializedOptimizer();
        optimizer = Optimizer{};
        optimizer.type = OptimizerType::ADAM;
        optimizer.decay_strategy = LRDecayStrategy::NONE;
        initialFingerprint = fingerprint();
        updates = 0;
        perGameUpdates.fill(0);
        perTaskUpdates.fill(0);
        loaded = false;
        trainingReady = false;
        trainingValues.clear();
    }
    std::vector<float> forward(Game game, SharedTask task, const std::vector<float> &x,
                               int inputWidth, int outputWidth, bool training = false) {
        const int gameIndex = int(game), taskIndex = int(task);
        check(gameIndex >= 0 && gameIndex < gameCount && taskIndex >= 0 && taskIndex < taskCount,
              "Contexte du modele commun invalide");
        check(inputWidth > 0 && inputWidth <= observationWidth && !x.empty() &&
                  x.size() % size_t(inputWidth) == 0,
              "Observation du modele commun invalide");
        check(outputWidth > 0 &&
                  (task == SharedTask::Action ? outputWidth <= 121 : outputWidth == 1),
              "Sortie du modele commun invalide");
        const size_t rows = x.size() / inputWidth;
        std::vector<float> padded(rows * inputs, 0.f);
        for (size_t row = 0; row < rows; ++row) {
            for (int col = 0; col < inputWidth; ++col) {
                const float v = x[row * inputWidth + col];
                check(std::isfinite(v), "Observation commune non finie");
                padded[row * inputs + col] = v;
            }
            padded[row * inputs + observationWidth + gameIndex] = 1.f;
            padded[row * inputs + observationWidth + gameCount + taskIndex] = 1.f;
        }
        const auto raw = model->forwardPass(padded, training);
        check(raw.size() == rows * outputs, "Dimensions natives du modele commun invalides");
        std::vector<float> compact(rows * outputWidth);
        const int offset = taskOffset(task);
        for (size_t row = 0; row < rows; ++row)
            for (int col = 0; col < outputWidth; ++col) {
                float value = raw[row * outputs + offset + col];
                check(std::isfinite(value), "Prediction commune non finie");
                if (task == SharedTask::Value)
                    value = std::tanh(value);
                compact[row * outputWidth + col] = value;
            }
        if (training) {
            trainingTask = task;
            trainingRows = rows;
            trainingWidth = outputWidth;
            trainingValues = task == SharedTask::Value ? compact : std::vector<float>{};
            trainingReady = true;
        }
        return compact;
    }
    void backward(SharedTask task, const std::vector<float> &gradient) {
        check(trainingReady && task == trainingTask &&
                  gradient.size() == trainingRows * trainingWidth,
              "Gradient commun sans passe d'entrainement compatible");
        std::vector<float> expanded(trainingRows * outputs, 0.f);
        const int offset = taskOffset(task);
        for (size_t row = 0; row < trainingRows; ++row)
            for (int col = 0; col < trainingWidth; ++col) {
                const size_t at = row * trainingWidth + col;
                float g = gradient[at];
                check(std::isfinite(g), "Gradient commun non fini");
                if (task == SharedTask::Value)
                    g *= 1.f - trainingValues[at] * trainingValues[at];
                expanded[row * outputs + offset + col] = g;
            }
        model->backwardPass(expanded);
        trainingReady = false;
    }
    void step(Game game, SharedTask task, float lr) {
        check(int(game) >= 0 && int(game) < gameCount && int(task) >= 0 && int(task) < taskCount &&
                  std::isfinite(lr) && lr > 0,
              "Mise a jour commune invalide");
        model->optimizerStep(optimizer, lr);
        ++updates;
        ++perGameUpdates[int(game)];
        ++perTaskUpdates[int(task)];
    }
    void save(const std::filesystem::path &root) {
        namespace fs = std::filesystem;
        const auto name =
            "generation_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const auto folder = root / "snapshots" / name;
        Mimir::Serialization::SaveOptions options;
        options.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        options.save_optimizer = true;
        options.save_tokenizer = options.save_encoder = false;
        options.include_git_info = false;
        model->setSerializedOptimizer(optimizer);
        std::string error;
        check(Mimir::Serialization::save_checkpoint(*model, (folder / "model").string(), options,
                                                    &error),
              "Sauvegarde du modele commun : " + error);
        writeState(folder / "shared.json", {{"contract", contract},
                                            {"fingerprint", fingerprint()},
                                            {"initial_fingerprint", initialFingerprint},
                                            {"updates", updates},
                                            {"per_game_updates", perGameUpdates},
                                            {"per_task_updates", perTaskUpdates},
                                            {"seed", seed},
                                            {"optimizer_step", optimizer.step}});
        writeState(root / "latest.json", {{"contract", contract}, {"snapshot", name}});
        std::vector<fs::path> generations;
        for (const auto &item : fs::directory_iterator(root / "snapshots"))
            if (item.is_directory() && item.path().filename().string().rfind("generation_", 0) == 0)
                generations.push_back(item.path());
        std::sort(generations.begin(), generations.end());
        while (generations.size() > 2) {
            fs::remove_all(generations.front());
            generations.erase(generations.begin());
        }
    }
    void load(const std::filesystem::path &root) {
        const auto pointer = readState(root / "latest.json");
        check(pointer.at("contract") == contract, "Contrat du checkpoint commun incompatible");
        const auto name = pointer.at("snapshot").get<std::string>();
        check(name.rfind("generation_", 0) == 0 && name.find_first_of("/\\") == std::string::npos,
              "Snapshot commun invalide");
        const auto folder = root / "snapshots" / name;
        const auto state = readState(folder / "shared.json");
        check(state.at("contract") == contract, "Contrat du modele commun incompatible");
        const auto restoredGameUpdates =
            state.at("per_game_updates").get<decltype(perGameUpdates)>();
        const auto restoredTaskUpdates =
            state.at("per_task_updates").get<decltype(perTaskUpdates)>();
        const uint64_t restoredUpdates = state.at("updates");
        uint64_t gameSum = 0, taskSum = 0;
        for (uint64_t count : restoredGameUpdates)
            gameSum += count;
        for (uint64_t count : restoredTaskUpdates)
            taskSum += count;
        check(gameSum == restoredUpdates && taskSum == restoredUpdates,
              "Compteurs du modele commun invalides");
        Mimir::Serialization::LoadOptions options;
        options.format = Mimir::Serialization::CheckpointFormat::RawFolder;
        options.load_optimizer = true;
        options.load_tokenizer = options.load_encoder = false;
        std::string error;
        check(Mimir::Serialization::load_checkpoint(*model, (folder / "model").string(), options,
                                                    &error),
              "Reprise du modele commun : " + error);
        check(model->modelConfig.value("shared_arcade_contract", std::string{}) == contract &&
                  model->modelConfig.value("input_dim", 0) == inputs &&
                  model->modelConfig.value("output_dim", 0) == outputs,
              "Architecture du modele commun incompatible");
        check(fingerprint() == state.at("fingerprint").get<uint64_t>() &&
                  model->getSerializedOptimizer(),
              "Poids ou optimiseur du modele commun invalides");
        for (const auto &l : model->getLayers())
            for (size_t i = 0; i < l.getWeightsSize(); ++i)
                check(std::isfinite(l.getWeights()[i]), "Poids commun non fini");
        optimizer = *model->getSerializedOptimizer();
        check(optimizer.step == state.at("optimizer_step").get<size_t>() &&
                  optimizer.step == restoredUpdates,
              "Etape Adam commune invalide");
        model->restoreOptimizerState(optimizer);
        initialFingerprint = state.at("initial_fingerprint");
        updates = restoredUpdates;
        perGameUpdates = restoredGameUpdates;
        perTaskUpdates = restoredTaskUpdates;
        seed = state.at("seed");
        loaded = true;
        trainingReady = false;
        trainingValues.clear();
        model->zeroGradients();
    }
    json report() const {
        json games = json::object();
        for (int i = 0; i < gameCount; ++i)
            games[gameSlug(Game(i))] = perGameUpdates[i];
        return {{"contract", contract},
                {"model_id", uint64_t(reinterpret_cast<std::uintptr_t>(model.get()))},
                {"input_dim", inputs},
                {"output_dim", outputs},
                {"parameters", model->totalParamCount()},
                {"fingerprint", fingerprint()},
                {"initial_fingerprint", initialFingerprint},
                {"updates", updates},
                {"optimizer_step", optimizer.step},
                {"per_game_updates", games},
                {"per_task_updates", perTaskUpdates},
                {"seed", seed},
                {"loaded", loaded}};
    }

  private:
    bool trainingReady = false;
    SharedTask trainingTask = SharedTask::Action;
    size_t trainingRows = 0;
    int trainingWidth = 0;
    std::vector<float> trainingValues;
    static json readState(const std::filesystem::path &file) {
        std::ifstream input(file);
        check(bool(input), "Fichier commun manquant : " + file.string());
        json value;
        input >> value;
        return value;
    }
    static void writeState(const std::filesystem::path &file, const json &state) {
        std::filesystem::create_directories(file.parent_path());
        const auto pending = std::filesystem::path(file.string() + ".writing");
        {
            std::ofstream output(pending);
            output << state.dump(2) << '\n';
            check(bool(output), "Ecriture du modele commun impossible : " + file.string());
        }
        std::filesystem::rename(pending, file);
    }
};
inline std::shared_ptr<SharedArcadeModel> sharedArcade;
inline bool isSharedModel(const Model &model) {
    return sharedArcade && sharedArcade->model.get() == &model;
}
inline std::vector<float> arcadeForward(Model &model, Game game, SharedTask task,
                                        const std::vector<float> &x, int inputWidth,
                                        int outputWidth, bool training = false) {
    return isSharedModel(model)
               ? sharedArcade->forward(game, task, x, inputWidth, outputWidth, training)
               : model.forwardPass(x, training);
}
inline void arcadeBackward(Model &model, SharedTask task, const std::vector<float> &gradient) {
    if (isSharedModel(model))
        sharedArcade->backward(task, gradient);
    else
        model.backwardPass(gradient);
}
inline void arcadeStep(Model &model, Optimizer &optimizer, Game game, SharedTask task, float lr) {
    if (isSharedModel(model))
        sharedArcade->step(game, task, lr);
    else
        model.optimizerStep(optimizer, lr);
}
} // namespace arcade
