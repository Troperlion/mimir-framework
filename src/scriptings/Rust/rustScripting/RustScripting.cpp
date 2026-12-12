#include "RustScripting.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/NativeBridge.hpp"
#include "RustBootstrap.hpp"
#include <fstream>
#include <sstream>
#include <regex>
#include <spawn.h>
#include <sys/wait.h>
#include <cerrno>
extern char **environ;
namespace {
// The namespace wrappers are generated from the actual native manifest each run.
// Generic mimir::call/results also support closures and future nested namespaces.
bool identifier(const std::string &s) {
    return std::regex_match(s, std::regex("[A-Za-z_][A-Za-z_0-9]*"));
}
void module(std::ostream &out, const json &object, const std::string &path) {
    if (!object.is_object())
        return;
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (!identifier(it.key()))
            continue;
        const auto name = "r#" + it.key();
        if (it.value().is_object() && it.value().contains("$mimir_function")) {
            out << "pub fn " << name
                << "(args: &[crate::mimir::Value]) -> crate::mimir::Result<crate::mimir::Value> { crate::mimir::call("
                << json(path + it.key()).dump() << ", args) }\n";
            out << "pub mod " << name
                << " { pub fn results(args: &[crate::mimir::Value]) -> crate::mimir::Result<Vec<crate::mimir::Value>> { crate::mimir::results("
                << json(path + it.key()).dump() << ", args) } }\n";
        } else if (it.value().is_object()) {
            out << "#[allow(non_snake_case)] pub mod " << name << " {\n";
            module(out, it.value(), path + it.key() + ".");
            out << "}\n";
        }
    }
}
// Ignore comments and literals when detecting crate structure. Keep inner
// documentation as an attribute marker: include! cannot expand those comments.
std::string rustTokens(const std::string &source) {
    std::string tokens;
    for (size_t i = 0; i < source.size();) {
        if (i == 0 && source.compare(i, 3, "\xef\xbb\xbf") == 0) {
            i += 3;
            continue;
        }
        if (source.compare(i, 2, "//") == 0) {
            if (source.compare(i, 3, "//!") == 0)
                tokens += "#![doc] ";
            const auto end = source.find('\n', i);
            i = end == std::string::npos ? source.size() : end;
            tokens += ' ';
            continue;
        }
        if (source.compare(i, 2, "/*") == 0) {
            if (source.compare(i, 3, "/*!") == 0)
                tokens += "#![doc] ";
            int depth = 1;
            i += 2;
            while (i < source.size() && depth) {
                if (source.compare(i, 2, "/*") == 0) {
                    ++depth;
                    i += 2;
                } else if (source.compare(i, 2, "*/") == 0) {
                    --depth;
                    i += 2;
                } else
                    ++i;
            }
            tokens += ' ';
            continue;
        }
        if (source[i] == 'r') {
            size_t quote = i + 1;
            while (quote < source.size() && source[quote] == '#')
                ++quote;
            if (quote < source.size() && source[quote] == '"') {
                const std::string end = "\"" + std::string(quote - i - 1, '#');
                const auto close = source.find(end, quote + 1);
                i = close == std::string::npos ? source.size() : close + end.size();
                tokens += ' ';
                continue;
            }
        }
        if (source[i] == '"') {
            ++i;
            while (i < source.size()) {
                if (source[i] == '\\') {
                    i += 2;
                    continue;
                }
                if (source[i++] == '"')
                    break;
            }
            tokens += ' ';
            continue;
        }
        if (source[i] == '\'') {
            // A character has a closing quote after one scalar or an escape;
            // a lifetime such as 'static is left in the token stream.
            size_t end = i + 1;
            if (end < source.size() && source[end] == '\\') {
                ++end;
                if (end < source.size() && source[end] == 'u' && end + 1 < source.size() &&
                    source[end + 1] == '{') {
                    end = source.find('}', end + 2);
                    if (end != std::string::npos)
                        ++end;
                } else if (end < source.size() && source[end] == 'x')
                    end += 3;
                else
                    ++end;
            } else if (end < source.size()) {
                ++end;
                while (end < source.size() &&
                       (static_cast<unsigned char>(source[end]) & 0xc0) == 0x80)
                    ++end;
            }
            if (end < source.size() && source[end] == '\'') {
                i = end + 1;
                tokens += ' ';
                continue;
            }
        }
        tokens += source[i++];
    }
    return tokens;
}
bool topLevel(const std::string &tokens, const std::regex &declaration) {
    size_t cursor = 0;
    int braces = 0;
    for (auto match = std::sregex_iterator(tokens.begin(), tokens.end(), declaration);
         match != std::sregex_iterator(); ++match) {
        const auto position = static_cast<size_t>(match->position());
        while (cursor < position) {
            if (tokens[cursor] == '{')
                ++braces;
            else if (tokens[cursor] == '}')
                --braces;
            ++cursor;
        }
        if (braces == 0)
            return true;
    }
    return false;
}
bool compile(const std::string &source, const std::string &output,
             const std::vector<std::string> &extra = {}, bool library = false) {
    std::vector<std::string> args{"rustc",        "--edition=2021",
                                  "--crate-name", library ? "mimir_native_client" : "mimir_script",
                                  "-C",           "opt-level=1"};
    if (library) {
        args.push_back("--crate-type");
        args.push_back("rlib");
    }
    args.insert(args.end(), extra.begin(), extra.end());
    args.insert(args.end(), {source, "-o", output});
    std::vector<char *> argv;
    for (auto &a : args)
        argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid;
    if (posix_spawnp(&pid, "rustc", nullptr, nullptr, argv.data(), environ))
        return false;
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
}
RustScripting::RustScripting() : native_(std::make_unique<LuaScripting>()) {}
RustScripting::~RustScripting() { RustContext::getInstance().datasetPrefetcher.reset(); }
void RustScripting::setArgs(const std::string &path, const std::vector<std::string> &args) {
    cacheArgs(path, args);
}
void RustScripting::setSystemConfig(const json &conf, const std::string &path,
                                    const std::string &dir) {
    RustContext::getInstance().currentConfig = conf;
    conf_path_ = path;
    conf_dir_ = dir;
}
bool RustScripting::loadScript(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        RustContext::getInstance().addLog("[rust] unable to open script: " + path);
        return false;
    }
    std::ostringstream code;
    code << file.rdbuf();
    file.close();
    return runScript(code.str(), std::filesystem::absolute(path).string());
}
bool RustScripting::executeScript(const std::string &code) { return runScript(code, ""); }
bool RustScripting::runScript(const std::string &code, const std::string &source_file) {
    auto &ctx = RustContext::getInstance();
    try {
        NativeBridge::TemporaryDirectory temporary;
        return NativeBridge::execute(
            *native_, ctx, scriptPath(), scriptArgs(), ctx.currentConfig, conf_path_, conf_dir_,
            [&](const json &globals) {
                std::ostringstream sdk;
                sdk << kMimirRustClient << "\n";
                module(sdk, globals.at("Mimir"), "");
                sdk << "#[allow(non_snake_case)] pub mod Mimir { pub use super::*; }\n";
                for (const auto &pair :
                     {std::pair<const char *, const char *>{"architectures", "Architectures"},
                      {"tokenizer", "Tokenizer"},
                      {"dataset", "Dataset"},
                      {"htop", "Htop"},
                      {"viz", "Viz"}})
                    sdk << "pub use " << pair.second << " as " << pair.first << ";\n";
                for (const auto *name : {"log", "read_json", "write_json"}) {
                    sdk << "pub fn " << name << "(args: &[Value]) -> Result<Value> { call(\""
                        << name << "\", args) }\n";
                    sdk << "pub mod " << name
                        << " { pub fn results(args: &[super::Value]) -> super::Result<Vec<super::Value>> { super::results(\""
                        << name << "\", args) } }\n";
                }
                temporary.write("mimir.rs", sdk.str());
                // Full Rust crates keep module and include paths relative to their original source.
                // Statement snippets retain the previous convenient --rust file convention.
                std::string user = code;
                if (user.rfind("#!", 0) == 0 && user.rfind("#![", 0) != 0)
                    user.erase(0, user.find('\n'));
                const auto tokens = rustTokens(user);
                const bool full = topLevel(tokens, std::regex("\\bfn\\s+(r#)?main\\s*\\("));
                const bool own_module =
                    full && topLevel(tokens, std::regex("\\bmod\\s+(r#)?mimir\\b"));
                const bool crate_attributes =
                    full && std::regex_search(tokens, std::regex("^\\s*#!\\s*\\["));
                std::ostringstream entry;
                std::vector<std::string> extra;
                std::string source;
                if (own_module || crate_attributes) {
                    // Compile a complete crate in its original location, so
                    // inner attributes and sibling modules keep Rust semantics.
                    // An explicit local mimir module (the IDE example) is used
                    // as-is; otherwise provide the same generated SDK as a crate.
                    source = source_file.empty() ? temporary.write("entry.rs", user) : source_file;
                    if (!own_module) {
                        const auto sdk_source =
                            temporary.write("sdk.rs", sdk.str() + "\npub use crate as mimir;\n");
                        const auto sdk_library =
                            (temporary.path / "libmimir_native_client.rlib").string();
                        if (!compile(sdk_source, sdk_library, {}, true))
                            throw std::runtime_error("rustc SDK compilation failed");
                        extra = {"--extern", "mimir=" + sdk_library, "--extern",
                                 "Mimir=" + sdk_library};
                    }
                } else {
                    entry << "#[allow(dead_code, non_snake_case, unused_imports)] #[path = "
                          << json((temporary.path / "mimir.rs").string()).dump()
                          << "] pub mod mimir;\nuse mimir::*;\n";
                    if (full && !source_file.empty())
                        entry << "include!(" << json(source_file).dump() << ");\n";
                    else if (full)
                        entry << user;
                    else
                        entry << "fn main() -> mimir::Result<()> {\n" << user << "\nOk(())\n}\n";
                    source = temporary.write("entry.rs", entry.str());
                }
                const auto executable = (temporary.path / "script").string();
                if (!compile(source, executable, extra))
                    throw std::runtime_error("rustc compilation failed");
                std::vector<std::string> args{executable};
                args.insert(args.end(), scriptArgs().begin(), scriptArgs().end());
                return args;
            },
            "rust");
    } catch (const std::exception &e) {
        ctx.addLog(std::string("[rust] execution error: ") + e.what());
        return false;
    }
}
void RustScripting::registerAPI() {}
