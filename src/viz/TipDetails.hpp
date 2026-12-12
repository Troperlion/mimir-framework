#pragma once
#include "../include/json.hpp"
#include <string>
#include <vector>
#include <utility>
namespace mimir::viz {
using TipSections = std::vector<std::pair<std::string, std::string>>;
inline std::string encodeTipSections(const TipSections &sections) {
    return "@mimir-tip-sections-v1\n" + nlohmann::json(sections).dump();
}
inline TipSections decodeTipSections(const std::string &text) {
    const std::string prefix = "@mimir-tip-sections-v1\n";
    if (text.compare(0, prefix.size(), prefix) == 0) {
        try {
            return nlohmann::json::parse(text.substr(prefix.size())).get<TipSections>();
        } catch (const nlohmann::json::exception &) {
        }
    }
    return text.empty() ? TipSections{} : TipSections{{"Détails du tenseur", text}};
}
}
