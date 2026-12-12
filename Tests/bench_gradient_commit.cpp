#include "runtimes/GradientCommit.hpp"
#include "include/json.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

// Original transactional scalar preflight, retained as an independent
// reference for both timings and exact committed gradients.
static bool reference(Layer &l, const std::vector<float> &w, const std::vector<float> &b) {
    auto finite = [](const auto &v) {
        for (float f : v)
            if (!std::isfinite(f))
                return false;
        return true;
    };
    const size_t n = l.getWeightsSize();
    if (w.size() > n || b.size() > n || !finite(w) || !finite(b) || !finite(l.grad_weights) ||
        !finite(l.grad_bias))
        return false;
    const size_t offset = n - b.size();
    const bool hw = l.grad_weights.size() == n, hb = l.grad_bias.size() == b.size();
    for (size_t i = 0; i < n; ++i) {
        float result = hw ? l.grad_weights[i] : 0.f;
        if (i < w.size()) {
            result += w[i];
            if (!std::isfinite(result))
                return false;
        }
        if (i >= offset) {
            result += b[i - offset];
            if (!std::isfinite(result))
                return false;
        }
    }
    for (size_t i = 0; i < b.size(); ++i)
        if (!std::isfinite((hb ? l.grad_bias[i] : 0.f) + b[i]))
            return false;
    if (!hw)
        l.grad_weights.assign(n, 0.f);
    for (size_t i = 0; i < w.size(); ++i)
        l.grad_weights[i] += w[i];
    if (!b.empty()) {
        if (!hb)
            l.grad_bias.assign(b.size(), 0.f);
        for (size_t i = 0; i < b.size(); ++i) {
            l.grad_bias[i] += b[i];
            l.grad_weights[offset + i] += b[i];
        }
    }
    return true;
}
int main() {
    try {
        nlohmann::json rows = nlohmann::json::array();
        for (size_t n : {33u, 4099u, 262147u, 1048579u}) {
            Layer a, b;
            a.weights.assign(n, 0.f);
            b.weights = a.weights;
            a.grad_weights.assign(n, .125f);
            b.grad_weights = a.grad_weights;
            a.grad_bias.assign(3, .25f);
            b.grad_bias = a.grad_bias;
            std::vector<float> dw(n), db{.1f, -.2f, .3f};
            for (size_t i = 0; i < n; ++i)
                dw[i] = float(int(i % 17) - 8) * .03125f;
            auto measure = [&](Layer &layer, auto operation) {
                std::vector<double> samples;
                for (int i = 0; i < 30; ++i) {
                    std::fill(layer.grad_weights.begin(), layer.grad_weights.end(), .125f);
                    std::fill(layer.grad_bias.begin(), layer.grad_bias.end(), .25f);
                    const auto start = std::chrono::steady_clock::now();
                    if (!operation())
                        throw std::runtime_error("commit failed");
                    samples.push_back(std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - start)
                                          .count());
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };
            const double before = measure(a, [&] { return reference(a, dw, db); });
            const double after =
                measure(b, [&] { return RuntimeGradientCommit::parameters(b, dw, db); });
            if (std::memcmp(a.grad_weights.data(), b.grad_weights.data(), n * sizeof(float)) ||
                std::memcmp(a.grad_bias.data(), b.grad_bias.data(), db.size() * sizeof(float)))
                throw std::runtime_error("numerical difference");
            rows.push_back({{"parameters", n},
                            {"reference_us", before},
                            {"candidate_us", after},
                            {"exact", true}});
        }
        std::cout << rows.dump() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
