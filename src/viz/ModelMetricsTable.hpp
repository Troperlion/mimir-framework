#pragma once
#include "MeasuredTextWrap.hpp"
#include "Models/NLP/CausalControlTemplate.hpp"
#include <map>
#include <string>
#include <vector>
namespace MimirViz {
inline std::map<std::string, std::string> modelMetricText(const nlohmann::json &config) {
    std::map<std::string, std::string> result;
    if (config.contains("token_usage") && config["token_usage"].is_object()) {
        const auto &usage = config["token_usage"];
        for (const auto &field :
             {std::pair{"training_processed_tokens", "Tokens traités / entraînement"},
              std::pair{"evaluation_processed_tokens", "Tokens traités / évaluation et inférence"},
              std::pair{"prompt_tokens", "Tokens entrée / cumul"},
              std::pair{"completion_tokens", "Tokens sortie / cumul"},
              std::pair{"total_tokens", "Tokens génération / total"}})
            if (usage.contains(field.first))
                result[field.second] = usage[field.first].dump();
    }
    if (config.value("type", std::string{}) == "lumen_diffusion") {
        const auto causal = config.value("text_causal_checkpoint", std::string{});
        const auto t5 = config.value("text_t5_checkpoint", std::string{});
        const auto vae = config.value("text_vae_checkpoint", std::string{});
        result["Conditionnement texte"] = !causal.empty() ? "CausalLM"
                                          : !t5.empty()   ? "T5"
                                          : !vae.empty()  ? "VAEText"
                                                          : "Transformer";
        result["Contexte texte"] =
            config.value("dynamic_text_seq_len", false) ? "Dynamique" : "Fixe";
        result["Objectif diffusion"] = "Prédiction du bruit epsilon";
        if (!causal.empty())
            result["Réflexion"] = config.value("reflection", false) ? "Activée" : "Désactivée";
        return result;
    }
    if (config.value("type", std::string{}) != "causal_lm")
        return result;
    const auto control = Mimir::CausalControlTemplate::fromModel(config);
    result["Template dataset"] = control.declared ? control.name : "legacy (non déclaré)";
    result["Mode du template"] = control.declared ? control.mode : "legacy";
    for (const auto &field : {std::pair{"dataset_profile", "Profil dataset"},
                              std::pair{"corpus_format", "Format dataset"}})
        if (config.contains(field.first) && config[field.first].is_string())
            result[field.second] = config[field.first].get<std::string>();
    std::string tokens;
    for (const auto &token : control.tokens) {
        if (!tokens.empty())
            tokens += "  ";
        tokens += token;
    }
    result["Balises du template"] =
        tokens.empty() ? (control.declared && control.mode == "plain" ? "Aucune (texte brut)"
                                                                      : "Non déclarées")
                       : tokens;
    std::string roles;
    for (const auto &entry : control.roles) {
        if (!roles.empty())
            roles += "\n";
        roles += entry.first + " : " + entry.second;
    }
    if (!roles.empty())
        result["Rôles du template"] = roles;
    return result;
}
struct MetricsTableRow {
    float key_width = 0, value_x = 0, value_width = 0, height = 0;
    std::vector<std::string> keys, values;
};
template <class MeasureKey, class MeasureValue>
MetricsTableRow layoutMetricsTableRow(const std::string &key, const std::string &value, float width,
                                      float preferred_key_width, MeasureKey key_measure,
                                      MeasureValue value_measure) {
    MetricsTableRow out;
    const float usable = std::max(2.f, width - 28.f);
    out.key_width = std::clamp(preferred_key_width, usable * .35f, usable * .65f);
    out.value_x = 8.f + out.key_width + 12.f;
    out.value_width = std::max(1.f, width - out.value_x - 8.f);
    wrapMeasuredUtf8(key, out.key_width, key_measure,
                     [&](const auto &line) { out.keys.push_back(line); });
    wrapMeasuredUtf8(value, out.value_width, value_measure,
                     [&](const auto &line) { out.values.push_back(line); });
    out.height = 8.f + 15.f * std::max<size_t>(1, std::max(out.keys.size(), out.values.size()));
    return out;
}
}
