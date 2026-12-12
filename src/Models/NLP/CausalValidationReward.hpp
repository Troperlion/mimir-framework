#pragma once

#include "../../include/json.hpp"
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Mimir {
// Evaluation bookkeeping only: no model, gradients or optimizer access.
class CausalValidationReward {
  public:
    struct Weights {
        double correct = 1., incorrect = 1., repetition = 1., empty = 1.;
    };
    explicit CausalValidationReward(Weights weights) : weights_(weights) {
        for (double weight :
             {weights.correct, weights.incorrect, weights.repetition, weights.empty})
            if (!std::isfinite(weight) || weight < 0.)
                throw std::invalid_argument(
                    "validation reward/penalty weights must be finite and non-negative");
    }
    void recordProbe(bool correct) {
        if (correct)
            ++correct_;
        else
            ++incorrect_;
    }
    void recordIgnored() { ++ignored_; }
    // Caller removes control/boundary/unknown tokens before assessing content.
    nlohmann::json recordGeneration(const std::vector<int> &content) {
        ++generations_;
        const bool empty = content.empty();
        if (empty)
            ++empty_;
        std::set<std::pair<int, int>> seen;
        size_t repeated = 0;
        for (size_t i = 1; i < content.size(); ++i)
            if (!seen.emplace(content[i - 1], content[i]).second)
                ++repeated;
        const size_t bigrams = content.empty() ? 0 : content.size() - 1;
        const double rate = bigrams ? double(repeated) / double(bigrams) : 0.;
        repetition_sum_ += rate;
        return {{"empty_or_special_only", empty},
                {"content_tokens", content.size()},
                {"repeated_bigram_rate", rate},
                {"repetition_penalty", rate * weights_.repetition},
                {"empty_penalty", empty ? weights_.empty : 0.}};
    }
    nlohmann::json report() const {
        const size_t scored = correct_ + incorrect_;
        const double reward = scored ? double(correct_) * weights_.correct / double(scored) : 0.;
        const double wrong = scored ? double(incorrect_) * weights_.incorrect / double(scored) : 0.;
        const double repetition =
            generations_ ? repetition_sum_ * weights_.repetition / double(generations_) : 0.;
        const double empty =
            generations_ ? double(empty_) * weights_.empty / double(generations_) : 0.;
        const bool available = scored > 0 || generations_ > 0;
        return {{"version", 1},
                {"evaluation_only", true},
                {"available", available},
                {"probe_component_available", scored > 0},
                {"generation_component_available", generations_ > 0},
                {"weights",
                 {{"correct", weights_.correct},
                  {"incorrect", weights_.incorrect},
                  {"repetition", weights_.repetition},
                  {"empty", weights_.empty}}},
                {"correct_items", correct_},
                {"incorrect_items", incorrect_},
                {"ignored_items", ignored_},
                {"scored_items", scored},
                {"generation_items", generations_},
                {"empty_generations", empty_},
                {"reward_mean", reward},
                {"incorrect_penalty_mean", wrong},
                {"repetition_penalty_mean", repetition},
                {"empty_penalty_mean", empty},
                {"score", available ? nlohmann::json(reward - wrong - repetition - empty)
                                    : nlohmann::json(nullptr)}};
    }

  private:
    Weights weights_;
    size_t correct_ = 0, incorrect_ = 0, ignored_ = 0, generations_ = 0, empty_ = 0;
    double repetition_sum_ = 0.;
};
}
