#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace Mimir {
struct CausalReinforcementPolicy {
    std::vector<double> probabilities, ce_coefficients;
    size_t action = 0;
    double baseline = 0., reward = 0., advantage = 0., loss = 0., entropy = 0.;
    // Categorical on-policy REINFORCE with an action-independent expected-reward
    // baseline, detached from the gradient. Scores are negative answer-token CE.
    static CausalReinforcementPolicy sample(const std::vector<double> &scores,
                                            const std::vector<double> &rewards, double scale,
                                            std::mt19937 &rng) {
        if (scores.size() < 2 || scores.size() != rewards.size() || !std::isfinite(scale) ||
            scale <= 0.)
            throw std::invalid_argument("invalid REINFORCE policy dimensions or scale");
        CausalReinforcementPolicy out;
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0.;
        for (size_t i = 0; i < scores.size(); ++i) {
            if (!std::isfinite(scores[i]) || !std::isfinite(rewards[i]))
                throw std::invalid_argument("non-finite REINFORCE score or reward");
            out.probabilities.push_back(std::exp(scores[i] - maximum));
            sum += out.probabilities.back();
        }
        for (size_t i = 0; i < scores.size(); ++i) {
            out.probabilities[i] /= sum;
            out.baseline += out.probabilities[i] * rewards[i];
            if (out.probabilities[i] > 0.)
                out.entropy -= out.probabilities[i] * std::log(out.probabilities[i]);
        }
        std::discrete_distribution<size_t> distribution(out.probabilities.begin(),
                                                        out.probabilities.end());
        out.action = distribution(rng);
        out.reward = rewards[out.action];
        out.advantage = out.reward - out.baseline;
        out.loss = -scale * out.advantage * std::log(out.probabilities[out.action]);
        // d[-A log pi(a)]/d CE_i = A * (1[i=a] - pi_i).
        for (size_t i = 0; i < scores.size(); ++i)
            out.ce_coefficients.push_back(scale * out.advantage *
                                          ((i == out.action ? 1. : 0.) - out.probabilities[i]));
        return out;
    }
};
}
