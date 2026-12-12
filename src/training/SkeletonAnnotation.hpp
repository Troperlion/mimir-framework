#pragma once
#include "include/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <iomanip>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SkeletonAnnotation {
using nlohmann::json;
inline bool wordPrefix(const std::string &name, const std::string &prefix) {
    if (name.compare(0, prefix.size(), prefix) != 0)
        return false;
    if (name.size() == prefix.size() ||
        std::isspace(static_cast<unsigned char>(name[prefix.size()])))
        return true;
    // ECMAScript \s also accepts these UTF-8 separators, including the French
    // non-breaking spaces commonly pasted into custom joint names.
    static constexpr std::string_view separators[] = {
        u8"\u00a0", u8"\u1680", u8"\u2000", u8"\u2001", u8"\u2002", u8"\u2003", u8"\u2004",
        u8"\u2005", u8"\u2006", u8"\u2007", u8"\u2008", u8"\u2009", u8"\u200a", u8"\u2028",
        u8"\u2029", u8"\u202f", u8"\u205f", u8"\u3000", u8"\ufeff"};
    const std::string_view tail(name.data() + prefix.size(), name.size() - prefix.size());
    for (const auto separator : separators)
        if (tail.substr(0, separator.size()) == separator)
            return true;
    return false;
}
inline std::string lowerName(std::string name) {
    for (char &c : name)
        if (static_cast<unsigned char>(c) < 128)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static const std::pair<std::string, std::string> substitutions[] = {
        {"Ê", "ê"}, {"É", "é"}, {"È", "è"}, {"Œ", "œ"}};
    for (const auto &pair : substitutions) {
        size_t at = 0;
        while ((at = name.find(pair.first, at)) != std::string::npos) {
            name.replace(at, pair.first.size(), pair.second);
            at += pair.second.size();
        }
    }
    return name;
}
// Match Annotor's explicit overrides and legacy name/role fallbacks. These
// helpers interpret metadata without renaming points or modifying the document.
inline std::string role(const json &point) {
    if (point.contains("role"))
        return point.at("role").get<std::string>();
    const auto name = lowerName(point.value("name", std::string()));
    for (const char *word : {"tête", "tete", "head"})
        if (wordPrefix(name, word))
            return "tête";
    for (const char *word : {"main", "hand"})
        if (wordPrefix(name, word))
            return "saisie";
    for (const char *word : {"pied", "foot"})
        if (wordPrefix(name, word))
            return "support";
    for (const char *word : {"hanche", "hanches", "bassin", "pelvis", "hip", "épaule", "epaule",
                             "coude", "poignet", "genou", "cheville", "cou"})
        if (wordPrefix(name, word))
            return "articulation majeure";
    return "point";
}
inline std::string markerKind(const json &point) {
    if (point.contains("marker"))
        return point.at("marker").get<std::string>();
    const auto name = lowerName(point.value("name", std::string()));
    for (const char *word : {"main", "hand"})
        if (wordPrefix(name, word))
            return "hand";
    for (const char *word : {"pied", "foot"})
        if (wordPrefix(name, word))
            return "foot";
    const auto explicit_role = point.value("role", std::string());
    return explicit_role == "saisie" ? "hand" : explicit_role == "support" ? "foot" : "point";
}
inline std::string facialFeature(const json &point) {
    if (point.contains("facial_feature"))
        return point.at("facial_feature").get<std::string>();
    if (!point.contains("parent") || !point["parent"].is_string())
        return {};
    const auto prefix = point["parent"].get<std::string>() + " · ",
               name = point.value("name", std::string());
    static const std::pair<std::string, std::string> features[] = {{"eye_left", "œil gauche"},
                                                                   {"eye_right", "œil droit"},
                                                                   {"nose", "nez"},
                                                                   {"mouth", "bouche"},
                                                                   {"ear_left", "oreille gauche"},
                                                                   {"ear_right", "oreille droite"}};
    for (const auto &pair : features)
        if (name == prefix + pair.second)
            return pair.first;
    return {};
}
inline bool hasDirection(const json &point) {
    return point.contains("direction") && point["direction"].is_object() &&
           point["direction"].contains("from") && point["direction"].contains("to");
}
inline bool hasEdgeEndpoints(const json &edge) {
    return edge.contains("from") && edge.contains("to");
}
inline bool list(const json &v, bool strict) {
    return v.is_array() || (!strict && v.is_object() && v.empty());
}
inline void validate(const json &a, bool strict = false) {
    if (!a.contains("entities"))
        return;
    const auto &entities = a.at("entities");
    if (!list(entities, strict))
        throw std::runtime_error("Dataset skeleton: entities must be a list");
    auto check = [](bool ok, const char *message) {
        if (!ok)
            throw std::runtime_error(std::string("Dataset skeleton: ") + message);
    };
    auto nonempty = [](const json &v) {
        return v.is_string() &&
               v.get<std::string>().find_first_not_of(" \t\r\n") != std::string::npos;
    };
    for (const auto &e : entities) {
        if (!e.is_object() || !e.contains("skeleton"))
            continue;
        check(!e.contains("id") || e["id"].is_string(), "invalid skeleton entity id");
        const auto &s = e["skeleton"];
        check(s.is_object(), "skeleton must be an object");
        check(!s.contains("name") || s["name"].is_string(), "invalid name");
        if (!s.contains("points"))
            continue;
        check(list(s["points"], strict), "invalid points");
        std::unordered_set<std::string> names;
        for (const auto &p : s["points"]) {
            check(p.is_object(), "point must be an object");
            if (!p.contains("name"))
                continue;
            check(nonempty(p["name"]), "invalid point name");
            check(names.insert(p["name"].get<std::string>()).second, "duplicate point name");
            check(!strict || p.contains("position"), "missing point position");
            if (p.contains("position") && !p["position"].is_null()) {
                const auto &pos = p["position"];
                check(pos.is_array() && pos.size() == 2, "position must be [x,y]");
                for (const auto &v : pos) {
                    check(v.is_number(), "non-numeric position");
                    const double n = v.get<double>();
                    check(std::isfinite(n) && n >= 0 && n <= 1, "position outside [0,1]");
                }
            }
            auto choice = [&](const char *key, std::initializer_list<const char *> allowed) {
                if (!p.contains(key))
                    return;
                check(p[key].is_string(), "point convention must be a string");
                const auto value = p[key].get<std::string>();
                bool found = false;
                for (const auto *candidate : allowed)
                    if (value == candidate) {
                        found = true;
                        break;
                    }
                check(found, "unknown point convention");
            };
            choice("role",
                   {"point", "tête", "support", "saisie", "articulation majeure", "détail facial"});
            choice("marker", {"point", "hand", "foot"});
            choice("stance", {"digitigrade", "plantigrade", "unguligrade"});
            choice("facial_feature",
                   {"eye_left", "eye_right", "nose", "mouth", "ear_left", "ear_right"});
            if (p.contains("direction")) {
                // Direction and position may be annotated independently.
                const auto &d = p["direction"];
                check(d.is_object(), "direction must be an object");
                for (const auto *key : {"from", "to"}) {
                    if (!d.contains(key))
                        continue;
                    check(d[key].is_array() && d[key].size() == 2,
                          "direction endpoints must be [x,y]");
                    for (const auto &value : d[key]) {
                        check(value.is_number(), "non-numeric direction endpoint");
                        const double v = value.get<double>();
                        check(std::isfinite(v) && v >= 0 && v <= 1,
                              "direction endpoint outside [0,1]");
                    }
                }
                if (hasDirection(p))
                    check(d["from"] != d["to"], "direction endpoints must be distinct");
            }
            if (p.contains("entities")) {
                check(list(p["entities"], strict), "linked entities must be a list");
                std::unordered_set<std::string> linked;
                for (const auto &id : p["entities"]) {
                    check(id.is_string(), "invalid linked entity");
                    const auto key = id.get<std::string>();
                    check(linked.insert(key).second, "duplicate linked entity");
                }
            }
        }
        for (const auto &p : s["points"])
            if (p.contains("name") && p.contains("parent") && !p["parent"].is_null()) {
                check(p["parent"].is_string(), "invalid parent");
                const auto parent = p["parent"].get<std::string>();
                check(parent != p["name"].get<std::string>(), "self parent");
            }
        if (s.contains("edges")) {
            check(list(s["edges"], strict), "edges must be a list");
            for (const auto &edge : s["edges"]) {
                check(edge.is_object(), "invalid edge");
                for (const char *key : {"from", "to"})
                    if (edge.contains(key))
                        check(edge[key].is_string(), "invalid edge endpoint");
                if (!hasEdgeEndpoints(edge))
                    continue;
                const auto from = edge["from"].get<std::string>(),
                           to = edge["to"].get<std::string>();
                check(from != to, "self edge");
                check(!edge.contains("label") || edge["label"].is_string(), "invalid edge label");
            }
        }
    }
}

// Regional emphasis, not a pose prediction head. Coordinates refer to the whole
// image and are rasterized on the caller's latent/pixel grid.
inline std::vector<std::array<double, 4>> regions(const json &a) {
    validate(a);
    std::vector<std::array<double, 4>> result;
    if (!a.contains("entities"))
        return result;
    const auto &entities = a["entities"];
    auto patch = [&](double x, double y) {
        result.push_back({std::max(0., x - .025), std::max(0., y - .025), std::min(1., x + .025),
                          std::min(1., y + .025)});
    };
    auto segment = [&](const json &p, const json &q) {
        const double x = p[0].get<double>(), y = p[1].get<double>(), dx = q[0].get<double>() - x,
                     dy = q[1].get<double>() - y;
        const int steps = std::max(1, int(std::ceil(std::hypot(dx, dy) / .025)));
        for (int i = 0; i <= steps; ++i)
            patch(x + dx * i / steps, y + dy * i / steps);
    };
    for (const auto &e : entities) {
        if (!e.contains("skeleton") || !e["skeleton"].contains("points"))
            continue;
        const auto &s = e["skeleton"];
        std::unordered_map<std::string, json> placed;
        for (const auto &p : s["points"])
            if (p.contains("name") && p.contains("position") && !p["position"].is_null()) {
                placed[p["name"].get<std::string>()] = p["position"];
                patch(p["position"][0].get<double>(), p["position"][1].get<double>());
            }
        auto connect = [&](const std::string &from, const std::string &to) {
            if (placed.count(from) && placed.count(to))
                segment(placed.at(from), placed.at(to));
        };
        for (const auto &p : s["points"]) {
            if (!p.contains("name"))
                continue;
            const auto name = p["name"].get<std::string>();
            // The arrow origin is explicitly annotated, independent of the
            // point and its parent. Do not infer a wrist/heel from either.
            if (placed.count(name) && hasDirection(p) && markerKind(p) != "point")
                segment(p["direction"]["from"], p["direction"]["to"]);
            if (p.contains("parent") && p["parent"].is_string())
                connect(name, p["parent"].get<std::string>());
            if (placed.count(name) && p.contains("entities"))
                for (const auto &id : p["entities"])
                    for (const auto &target : entities) {
                        if (target.value("id", std::string()) != id.get<std::string>() ||
                            target.value("id", std::string()) == e.value("id", std::string()) ||
                            !target.contains("bbox"))
                            continue;
                        const auto &b = target["bbox"];
                        if (b.is_array() && b.size() == 4)
                            segment(placed.at(name),
                                    json::array({(b[0].get<double>() + b[2].get<double>()) * .5,
                                                 (b[1].get<double>() + b[3].get<double>()) * .5}));
                    }
        }
        if (s.contains("edges"))
            for (const auto &edge : s["edges"])
                if (hasEdgeEndpoints(edge))
                    connect(edge["from"].get<std::string>(), edge["to"].get<std::string>());
    }
    return result;
}
inline std::string prompt(const json &a) {
    validate(a);
    if (!a.contains("entities"))
        return {};
    std::unordered_map<std::string, std::string> phrases;
    for (const auto &e : a["entities"])
        if (e.contains("id")) {
            const auto id = e["id"].get<std::string>();
            auto phrase = e.value("phrase", std::string());
            phrases[id] = phrase.empty() ? id : phrase;
        }
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);
    for (const auto &e : a["entities"]) {
        if (!e.contains("skeleton") || !e["skeleton"].contains("points"))
            continue;
        const auto &s = e["skeleton"];
        const auto id = e.value("id", std::string());
        out << "entity " << id << " " << phrases[id] << " skeleton "
            << s.value("name", std::string());
        out << " pose2d normalized_image x_right y_down";
        if (s.value("name", std::string()) == "humain" ||
            s.value("name", std::string()) == "human" ||
            std::any_of(s["points"].begin(), s["points"].end(),
                        [](const json &p) { return !facialFeature(p).empty(); }))
            out << " anatomical_sides character_left_right";
        out << ": ";
        for (const auto &p : s["points"]) {
            if (!p.contains("name"))
                continue;
            out << p["name"].get<std::string>();
            if (p.contains("position") && !p["position"].is_null())
                out << " at " << p["position"][0].get<double>() << ","
                    << p["position"][1].get<double>();
            if (p.contains("parent") && p["parent"].is_string())
                out << " connected to " << p["parent"].get<std::string>();
            if (p.contains("entities"))
                for (const auto &id : p["entities"])
                    out << " linked to " << phrases[id.get<std::string>()] << " ["
                        << id.get<std::string>() << "]";
            const auto nature = role(p), marker = markerKind(p), feature = facialFeature(p);
            if (p.contains("role") || nature != "point")
                out << " role " << nature;
            if (p.contains("marker") || marker != "point")
                out << " marker " << marker;
            if (!feature.empty())
                out << " facial_feature " << feature;
            if (hasDirection(p) && marker != "point") {
                const auto &d = p["direction"];
                // JSON coordinates retain precision, including arrows shorter
                // than the legacy 3-decimal formatting of point positions.
                out << " direction2d from " << d["from"].dump() << " to " << d["to"].dump();
                if (marker == "hand")
                    out << " wrist_to_fingers";
                else if (marker == "foot")
                    out << " heel_to_toes";
            }
            if (p.contains("stance"))
                out << " stance " << p["stance"].get<std::string>();
            out << ". ";
        }
        if (s.contains("edges"))
            for (const auto &edge : s["edges"])
                if (hasEdgeEndpoints(edge))
                    out << edge["from"].get<std::string>() << " "
                        << edge.value("label", std::string()) << " connected to "
                        << edge["to"].get<std::string>() << ". ";
    }
    return out.str();
}
} // namespace SkeletonAnnotation
