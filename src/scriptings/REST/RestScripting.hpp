#pragma once

#include "scriptings/ScriptingContext.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class LuaScripting;

struct RestOptions {
    uint16_t port = 8765;
    size_t max_request_bytes = 64 * 1024 * 1024;
    std::string token;
    std::function<void(const json &)> on_ready;
};

// A local HTTP frontend to the same registered functions as the Lua runtime.
// Every request borrows this instance's persistent model/optimizer context.
class RestScripting {
  public:
    RestScripting();
    ~RestScripting();
    void setArgs(const std::string &path, const std::vector<std::string> &args);
    void setSystemConfig(const json &config, const std::string &path, const std::string &directory);
    bool serve(const RestOptions &options = RestOptions{});
    ScriptingContext &context() { return context_; }

  private:
    std::unique_ptr<LuaScripting> native_;
    ScriptingContext context_;
    std::string script_path_ = "rest";
    std::vector<std::string> args_;
    std::string conf_path_, conf_dir_;
};
