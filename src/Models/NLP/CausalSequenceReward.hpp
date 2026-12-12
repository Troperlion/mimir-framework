#pragma once
#include "CausalValidationReward.hpp"
#include <algorithm>
#include <vector>
namespace Mimir {
// Ordered token overlap is a verifiable training signal, not a semantic judge.
inline nlohmann::json causalSequenceReward(const std::vector<int> &generated,
                                           const std::vector<int> &reference,
                                           CausalValidationReward::Weights weights) {
    if (reference.empty())
        throw std::invalid_argument("free RL requires a nonempty reference");
    std::vector<size_t> previous(reference.size() + 1), current(reference.size() + 1);
    for (int token : generated) {
        current[0] = 0;
        for (size_t j = 1; j <= reference.size(); ++j)
            current[j] = token == reference[j - 1] ? previous[j - 1] + 1
                                                   : std::max(previous[j], current[j - 1]);
        previous.swap(current);
    }
    const double overlap =
        2. * double(previous.back()) / double(generated.size() + reference.size());
    const bool exact = generated == reference;
    const double quality = 0.5 * overlap + 0.5 * double(exact);
    CausalValidationReward assessor(weights);
    const auto generation = assessor.recordGeneration(generated);
    const double reward = weights.correct * quality - weights.incorrect * (1. - quality) -
                          generation.at("repetition_penalty").get<double>() -
                          generation.at("empty_penalty").get<double>();
    return {{"reward", reward},
            {"exact_match", exact},
            {"ordered_token_f1", overlap},
            {"quality", quality},
            {"generation", generation}};
}
// Less repetition alone must not reinforce a wrong answer. A partial answer
// may still earn an advantage when its ordered overlap actually improves.
inline double causalAccuracyFirstAdvantage(const nlohmann::json &sampled,
                                           const nlohmann::json &baseline) {
    const double relative =
        sampled.at("reward").get<double>() - baseline.at("reward").get<double>();
    if (!sampled.at("exact_match").get<bool>() &&
        sampled.at("quality").get<double>() <= baseline.at("quality").get<double>())
        return std::min(0., relative);
    return relative;
}

}
