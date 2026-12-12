#include "runtimes/GradientCommit.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

static void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
static bool exact(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
int main() {
    try {
        Layer layer;
        layer.weights.assign(4, .5f);
        layer.grad_weights = {1, 2, 3, 4};
        layer.grad_bias = {5};
        require(RuntimeGradientCommit::parameters(layer, {.5f, -.5f, 1.f}, {2.f}),
                "valid separate bias commit");
        require(layer.grad_weights == std::vector<float>({1.5f, 1.5f, 4.f, 6.f}) &&
                    layer.grad_bias == std::vector<float>({7.f}),
                "separate bias counted incorrectly");
        require(RuntimeGradientCommit::parameters(layer, {1, 2, 3, 4}, {4}, true),
                "valid packed bias commit");
        require(layer.grad_weights == std::vector<float>({2.5f, 3.5f, 7.f, 10.f}) &&
                    layer.grad_bias == std::vector<float>({11.f}),
                "packed bias counted twice");
        {
            Layer trailing;
            trailing.weights.assign(8, .5f);
            trailing.grad_weights = {1, 2, 3, 4, 5, 6, 7, 8};
            trailing.grad_bias.assign(3, .25f);
            require(RuntimeGradientCommit::parameters(trailing, {.5f, -.5f, 1.f}, {2.f, -3.f, .5f},
                                                      false, 3),
                    "explicit bias offset commit");
            require(trailing.grad_weights ==
                        std::vector<float>({1.5f, 1.5f, 4.f, 6.f, 2.f, 6.5f, 7.f, 8.f}),
                    "explicit beta offset overwrote unused parameter tail");
            require(trailing.grad_bias == std::vector<float>({2.25f, -2.75f, .75f}),
                    "explicit beta offset mirror");
            const auto before = trailing.grad_weights, bias_before = trailing.grad_bias;
            require(!RuntimeGradientCommit::parameters(trailing, {1, 2, 3}, {1, 2, 3}, false, 7),
                    "out of bounds explicit bias offset accepted");
            require(exact(before, trailing.grad_weights) && exact(bias_before, trailing.grad_bias),
                    "bad explicit bias offset changed gradients");
            trailing.grad_weights[3] = std::numeric_limits<float>::max();
            const auto overflow_before = trailing.grad_weights;
            require(!RuntimeGradientCommit::parameters(
                        trailing, {1, 2, 3}, {std::numeric_limits<float>::max(), 0, 0}, false, 3),
                    "overflow at explicit bias offset accepted");
            require(exact(overflow_before, trailing.grad_weights) &&
                        exact(bias_before, trailing.grad_bias),
                    "explicit offset overflow changed gradients");
        }
        const float max = std::numeric_limits<float>::max(),
                    nan = std::numeric_limits<float>::quiet_NaN();
        auto refused = [&](const std::vector<float> &dw, const std::vector<float> &db,
                           bool packed = false) {
            auto before = layer.grad_weights, bias = layer.grad_bias;
            require(!RuntimeGradientCommit::parameters(layer, dw, db, packed),
                    "invalid commit accepted");
            require(exact(before, layer.grad_weights) && exact(bias, layer.grad_bias),
                    "failed commit modified gradients");
        };
        refused({1, 2, nan}, {});
        refused({1, 2, 3}, {std::numeric_limits<float>::infinity()});
        refused({1, 2, 3, 4, 5}, {});
        refused({1}, {1, 2, 3, 4, 5});
        layer.grad_weights = {1, 2, max, 4};
        refused({1, 2, max}, {});
        layer.grad_weights = {1, 2, 3, max};
        refused({1, 2, 3}, {max});
        layer.grad_weights = {1, 2, 3, 4};
        layer.grad_bias = {max};
        refused({1, 2, 3}, {max});
        layer.grad_weights = {1, 2, nan, 4};
        refused({1, 2, 3}, {});
        layer.grad_weights = {1, 2, 3, 4};
        layer.grad_bias = {nan};
        refused({1, 2, 3}, {});
        // The packed delta may overflow before a separate bias cancels it.
        layer.grad_weights = {1, 2, 3, max};
        layer.grad_bias = {0};
        refused({0, 0, 0, max}, {-max});
        for (size_t count : {33u, 257u, 16385u})
            for (bool packed : {false, true}) {
                Layer probe;
                probe.weights.assign(count, 0.f);
                probe.grad_weights.assign(count, .125f);
                probe.grad_bias.assign(3, .25f);
                std::vector<float> dw(count), db{.1f, -.2f, .3f};
                for (size_t i = 0; i < count; ++i)
                    dw[i] = float(int(i % 17) - 8) * .03125f;
                auto expected = probe.grad_weights, bias_expected = probe.grad_bias;
                for (size_t i = 0; i < count; ++i)
                    expected[i] += dw[i];
                for (size_t i = 0; i < db.size(); ++i) {
                    bias_expected[i] += db[i];
                    if (!packed)
                        expected[count - db.size() + i] += db[i];
                }
                require(RuntimeGradientCommit::parameters(probe, dw, db, packed),
                        "large gradient commit failed");
                require(exact(probe.grad_weights, expected) &&
                            exact(probe.grad_bias, bias_expected),
                        "SIMD preflight changed committed values");
                probe.grad_weights[count / 2] = max;
                dw[count / 2] = max;
                const auto before = probe.grad_weights;
                require(!RuntimeGradientCommit::parameters(probe, dw, db, packed) &&
                            exact(probe.grad_weights, before),
                        "SIMD preflight committed an overflowing interior lane");
            }
        std::cout << "GRADIENT_COMMIT_TRANSACTIONAL_OK\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
