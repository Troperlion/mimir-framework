#pragma once

#include <algorithm>
#include <cctype>
#include <string>

namespace Mimir::Viz {

inline std::string normalizeValidationFeedback(std::string value) {
    const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
    value.erase(value.begin(), std::find_if_not(value.begin(), value.end(), space));
    value.erase(std::find_if_not(value.rbegin(), value.rend(), space).base(), value.end());
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "rewarded")
        return "reward";
    if (value == "penalized" || value == "penality")
        return "penalty";
    if (value == "watch")
        return "plateau";
    return value;
}

enum class ValidationFeedbackTone { Neutral, Progress, Reward, Penalty, Watch, Failure };

struct ValidationFeedbackDisplay {
    std::string label;
    ValidationFeedbackTone tone = ValidationFeedbackTone::Neutral;
    // Matches the public Visualizer::ValidationFeedbackIcon enum.
    int icon = 0;
};

inline ValidationFeedbackDisplay validationFeedbackDisplay(bool in_progress, bool has_result,
                                                           bool ok,
                                                           const std::string &raw_feedback) {
    if (in_progress)
        return {"Validation en cours", ValidationFeedbackTone::Progress, 0};
    if (!has_result)
        return {"Entraînement", ValidationFeedbackTone::Neutral, 0};
    if (!ok)
        return {"Validation en échec", ValidationFeedbackTone::Failure, 0};
    const auto feedback = normalizeValidationFeedback(raw_feedback);
    if (feedback == "reward")
        return {"Récompense de validation", ValidationFeedbackTone::Reward, 1};
    if (feedback == "penalty")
        return {"Pénalité de validation", ValidationFeedbackTone::Penalty, 2};
    if (feedback == "plateau")
        return {"Validation : surveillance", ValidationFeedbackTone::Watch, 0};
    if (feedback == "baseline")
        return {"Validation : référence", ValidationFeedbackTone::Neutral, 0};
    if (feedback == "warmup")
        return {"Validation : échauffement", ValidationFeedbackTone::Neutral, 0};
    return {"Validation terminée", ValidationFeedbackTone::Neutral, 0};
}

} // namespace Mimir::Viz
