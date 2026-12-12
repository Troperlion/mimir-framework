#pragma once
#include "morphology.hpp"
#include <map>
#include <set>
#include <cctype>
namespace arcade {
inline std::string annotorJointRole(const json &p) {
    if (p.contains("role") && p.at("role").is_string() && !p.at("role").get<std::string>().empty())
        return p.at("role").get<std::string>();
    std::string name = p.value("name", std::string{});
    for (char &c : name)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    for (auto pair : {std::pair<const char *, const char *>{"É", "é"}, {"Ê", "ê"}, {"Œ", "œ"}}) {
        size_t at = 0;
        while ((at = name.find(pair.first, at)) != std::string::npos) {
            name.replace(at, std::strlen(pair.first), pair.second);
            at += std::strlen(pair.second);
        }
    }
    auto matches = [&](std::initializer_list<const char *> words) {
        for (const char *word : words) {
            std::string prefix = word;
            if (name == prefix || name.rfind(prefix + " ", 0) == 0)
                return true;
        }
        return false;
    };
    if (matches({"tête", "tete", "head"}))
        return "tête";
    if (matches({"main", "hand"}))
        return "saisie";
    if (matches({"pied", "foot"}))
        return "support";
    if (matches({"hanche", "hanches", "bassin", "pelvis", "hip", "épaule", "epaule", "coude",
                 "poignet", "genou", "cheville", "cou"}))
        return "articulation majeure";
    return "point";
}
// This reads annotation data only. Captions, phrases and example notes never
// become simulator instructions. Preserve the selected skeleton verbatim.
inline json selectAnnotorSkeleton(const json &annotation, const std::string &entityId = {}) {
    require(annotation.is_object() && annotation.contains("entities") &&
                annotation.at("entities").is_array(),
            "Annotation Annotor : entities manquant");
    const json *selected = nullptr;
    for (const auto &e : annotation.at("entities"))
        if (e.is_object() && e.contains("skeleton") && e.at("skeleton").is_object() &&
            (entityId.empty() || e.value("id", std::string{}) == entityId)) {
            require(!selected, "Plusieurs squelettes Annotor : preciser --skeleton-entity ID");
            selected = &e;
        }
    require(selected, "Aucun squelette Annotor pour cette entite");
    double width = annotation.value("width", 0.0), height = annotation.value("height", 0.0);
    require(std::isfinite(width) && std::isfinite(height) && width > 0 && height > 0,
            "Dimensions de l'image Annotor manquantes ou invalides");
    return {{"entity", selected->value("id", std::string{})},
            {"width", width},
            {"height", height},
            {"skeleton", selected->at("skeleton")}};
}
inline json readAnnotorSkeleton(const fs::path &path, const std::string &entityId = {}) {
    return selectAnnotorSkeleton(readJson(path), entityId);
}
} // namespace arcade
