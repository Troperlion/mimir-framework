#include "Model.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include "runtimes/losses/LossDispatch.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <cmath>

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::runtime_error("spectral SIDE DUMP, or model CONFIG_JSON DUMP [STEPS]");
        Model::setFrameworkLogsSuppressed(true);
        std::ofstream dump(argv[3], std::ios::binary);
        auto write = [&](const float *p, size_t n) {
            dump.write(reinterpret_cast<const char *>(p), n * sizeof(float));
        };
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto t) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        };
        if (std::string(argv[1]) == "spectral") {
            const int side = std::stoi(argv[2]);
            std::vector<float> x(size_t(side) * side * 3), y(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = std::sin(float(i) * .013f) * .3f;
                y[i] = std::cos(float(i) * .017f) * .2f;
            }
            for (int step = 0; step < 3; ++step) {
                auto t = Clock::now();
                auto result = RuntimeLossGrad::Host::spectral_dct_l1_hwc(x, y, side, side, 3);
                std::cout << json{{"spectral_ms", ms(t)},
                                  {"side", side},
                                  {"step", step},
                                  {"loss", result.loss}}
                                 .dump()
                          << std::endl;
                dump.write(reinterpret_cast<const char *>(&result.loss), sizeof(result.loss));
                write(result.grad.data(), result.grad.size());
            }
        } else {
            json source;
            std::ifstream config(argv[2]);
            config >> source;
            json cfg = source.contains("model_config") ? source["model_config"] : source;
            cfg["profile_step_timing"] = true;
            auto model = ModelArchitectures::create("vae_conv", cfg);
            model->allocateParams();
            model->initializeWeights("xavier", 42);
            const bool taps = argc > 5 && std::string(argv[5]) == "--viz-taps";
            if (taps) {
                model->setVizTapsEnabled(true);
                model->setVizTapsLimits(200, 1024);
            }
            std::vector<float> input(size_t(cfg.at("image_w").get<int>()) *
                                     cfg.at("image_h").get<int>() * cfg.at("image_c").get<int>());
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = std::sin(float(i) * .013f) * .3f;
            size_t streamed_weights = 0;
            for (const auto &layer : model->getLayers())
                if (layer.weight_block && layer.weight_block->isStreamed())
                    ++streamed_weights;
            Optimizer optimizer;
            optimizer.type = cfg.value("optimizer", std::string("lion")) == "lion"
                                 ? OptimizerType::LION
                                 : OptimizerType::ADAMW;
            optimizer.weight_decay = cfg.value("weight_decay", 0.f);
            Model::TrainStepRequest request;
            request.float_inputs["__input__"] = &input;
            request.target = &input;
            request.optimizer = &optimizer;
            request.learning_rate = .00001f;
            for (int step = 0; step < (argc > 4 ? std::stoi(argv[4]) : 3); ++step) {
                const auto start = Clock::now();
                auto result = model->trainStep(request);
                if (!result || !std::isfinite(result->loss))
                    throw std::runtime_error("invalid VAE step");
                size_t captured = 0;
                if (taps)
                    captured = model->consumeVizTaps().size();
                std::cout << json{{"step", step},
                                  {"streamed_weight_blocks", streamed_weights},
                                  {"step_ms", ms(start)},
                                  {"viz_frames", captured},
                                  {"loss", result->loss},
                                  {"metrics", result->metrics}}
                                 .dump()
                          << std::endl;
                dump.write(reinterpret_cast<const char *>(&result->loss), sizeof(result->loss));
            }
            bool validate = false;
            for (int arg = 5; arg < argc; ++arg)
                if (std::string(argv[arg]) == "--validate")
                    validate = true;
            if (validate) {
                const auto start = Clock::now();
                const auto &output = model->forwardPassView(input, false);
                std::cout
                    << json{{"validation_ms", ms(start)}, {"output_size", output.size()}}.dump()
                    << std::endl;
                write(output.data(), output.size());
            }
            for (const auto &layer : model->getLayers()) {
                write(layer.getWeights(), layer.getWeightsSize());
                write(layer.grad_weights.data(), layer.grad_weights.size());
            }
        }
        if (!dump)
            throw std::runtime_error("dump failed");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
