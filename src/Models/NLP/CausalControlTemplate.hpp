#pragma once
#include "../../include/json.hpp"
#include "../../Sha256.hpp"
#include <fstream>
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace Mimir {
struct CausalControlTemplate {
    using Json = nlohmann::json;
    bool declared = false;
    std::string name, mode;
    std::vector<std::string> tokens;
    std::map<std::string, std::string> roles;

    static const std::map<std::string, std::string> &canonical() {
        static const std::map<std::string, std::string> values = {
            {"system", "<SYSTEM>"},        {"user", "<USER>"},       {"context", "<CONTEXT>"},
            {"context_end", "</CONTEXT>"}, {"reflect", "<REFLECT>"}, {"assistant", "<ASSISTANT>"},
            {"final", "<FINAL>"}};
        return values;
    }
    std::string token(const std::string &role) const {
        const auto found = roles.find(role);
        return found == roles.end() ? std::string{} : found->second;
    }
    static CausalControlTemplate parse(const Json &input) {
        CausalControlTemplate result;
        if (input.is_null())
            return result;
        if (!input.is_object())
            throw std::runtime_error("control_template must resolve to an object");
        for (auto it = input.begin(); it != input.end(); ++it)
            if (it.key() != "name" && it.key() != "mode" && it.key() != "tokens" &&
                it.key() != "roles" && it.key() != "version")
                throw std::runtime_error("Unknown control_template field: " + it.key());
        if (input.value("version", 1) != 1)
            throw std::runtime_error("Unsupported control_template version");
        result.declared = true;
        result.name = input.value("name", std::string{});
        result.mode = input.value("mode", result.name);
        if (result.mode != "plain" && result.mode != "dialogue" && result.mode != "reflection")
            throw std::runtime_error("control_template mode must be plain, dialogue or reflection");
        if (result.name.empty())
            result.name = result.mode;
        if (!input.contains("tokens") || !input["tokens"].is_array())
            throw std::runtime_error("control_template.tokens must be an array");
        result.tokens = input["tokens"].get<std::vector<std::string>>();
        std::set<std::string> unique;
        for (const auto &marker : result.tokens) {
            if (marker.size() < 3 || marker.size() > 128 || marker.front() != '<' ||
                marker.back() != '>' || marker.find_first_of(" \t\r\n") != std::string::npos ||
                !unique.insert(marker).second || marker == "<BOS>" || marker == "<EOS>" ||
                marker == "<PAD>" || marker == "<UNK>")
                throw std::runtime_error("Invalid/duplicate/reserved control_template token: " +
                                         marker);
        }
        for (const auto &entry : canonical())
            if (unique.count(entry.second))
                result.roles[entry.first] = entry.second;
        if (input.contains("roles")) {
            // An empty Lua table round-trips as [] even for an empty JSON map.
            if (!input["roles"].is_object() &&
                !(input["roles"].is_array() && input["roles"].empty()))
                throw std::runtime_error("control_template.roles must be an object");
            for (auto it = input["roles"].begin(); it != input["roles"].end(); ++it) {
                if (!canonical().count(it.key()) || !it.value().is_string() ||
                    !unique.count(it.value().get<std::string>()))
                    throw std::runtime_error("Invalid control_template role: " + it.key());
                result.roles[it.key()] = it.value().get<std::string>();
            }
        }
        std::set<std::string> mapped;
        for (const auto &entry : result.roles)
            if (!mapped.insert(entry.second).second)
                throw std::runtime_error("Control roles must use distinct tokens");
        if (mapped != unique)
            throw std::runtime_error(
                "Every control_template token needs a known role or explicit roles mapping");
        if (result.mode == "plain" && !result.tokens.empty())
            throw std::runtime_error("plain template must have no control tokens");
        if (result.mode == "dialogue" &&
            (result.token("user").empty() || result.token("assistant").empty()))
            throw std::runtime_error("dialogue template requires user and assistant roles");
        if (result.mode == "reflection" &&
            (result.token("reflect").empty() || result.token("final").empty()))
            throw std::runtime_error("reflection template requires reflect and final roles");
        auto before = [&](const std::string &first, const std::string &second) {
            return std::find(result.tokens.begin(), result.tokens.end(), result.token(first)) <
                   std::find(result.tokens.begin(), result.tokens.end(), result.token(second));
        };
        if (result.mode == "reflection" && !before("reflect", "final"))
            throw std::runtime_error("reflection template requires reflect before final");
        if (result.mode == "dialogue" &&
            (!before("user", "assistant") ||
             (!result.token("system").empty() && !before("system", "user")) ||
             (!result.token("final").empty() && !before("assistant", "final"))))
            throw std::runtime_error("dialogue control_template role order is invalid");
        if (!result.token("reflect").empty()) {
            bool has_exit = false;
            for (const auto &role : {"assistant", "final"})
                if (!result.token(role).empty() && before("reflect", role))
                    has_exit = true;
            if (!has_exit)
                throw std::runtime_error(
                    "reflect role requires a later assistant or final boundary");
        }
        return result;
    }
    Json json() const {
        if (!declared)
            return nullptr;
        return Json{
            {"version", 1}, {"name", name}, {"mode", mode}, {"tokens", tokens}, {"roles", roles}};
    }
    static CausalControlTemplate fromModel(const Json &config) {
        return parse(config.value("control_template", Json(nullptr)));
    }
    static CausalControlTemplate fromIndex(const std::string &path, const Json &profile,
                                           const std::string &profile_name,
                                           const std::string &identity) {
        if (!profile.contains("control_template"))
            return {};
        Json declaration = profile["control_template"];
        if (declaration.is_string()) {
            std::ifstream input(path);
            Json root;
            input >> root;
            if (sha256(root.dump() + "\nprofile=" + profile_name) != identity)
                throw std::runtime_error(
                    "Dataset index changed while resolving its control_template");
            const auto reference = declaration.get<std::string>();
            if (!root.contains("control_templates") || !root["control_templates"].is_object() ||
                !root["control_templates"].contains(reference))
                throw std::runtime_error("Unknown dataset control_template reference: " +
                                         reference);
            declaration = root["control_templates"][reference];
        }
        auto result = parse(declaration);
        const auto format = profile.value("format", std::string{});
        if ((result.mode == "plain") != (format == "plain_utf8"))
            throw std::runtime_error(
                "Dataset control_template is incompatible with its corpus format");
        return result;
    }
    std::string initialPhase() const {
        return mode == "reflection" ? "reflect" : mode == "plain" ? "plain" : "assistant";
    }
    bool allows(const std::string &phase, const std::string &marker) const {
        if (mode == "plain" || phase == "final")
            return false;
        bool generation_role = false;
        for (const auto &role : {"reflect", "assistant", "final"})
            if (!token(role).empty() && marker == token(role))
                generation_role = true;
        if (!generation_role || token(phase).empty())
            return false;
        const auto current = std::find(tokens.begin(), tokens.end(), token(phase));
        const auto next = std::find(tokens.begin(), tokens.end(), marker);
        return current != tokens.end() && next != tokens.end() && next > current;
    }
    void advance(std::string &phase, const std::string &marker) const {
        if (!allows(phase, marker))
            return;
        for (const auto &role : {"reflect", "assistant", "final"})
            if (marker == token(role)) {
                phase = role;
                break;
            }
    }
    bool reflectionBeforeAssistant() const {
        if (token("reflect").empty() || token("assistant").empty())
            return false;
        return std::find(tokens.begin(), tokens.end(), token("reflect")) <
               std::find(tokens.begin(), tokens.end(), token("assistant"));
    }
};
} // namespace Mimir
