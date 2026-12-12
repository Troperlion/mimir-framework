#pragma once

#include "scriptings/ScriptingContext.hpp"
#include <memory>
#include <string>
#include <vector>

class LuaScripting;

namespace NativeBridge {

// Every frontend borrows the same registered Lua API and retains its own model,
// tokenizer, dataset and optimizer context. Handles live for this session only.
class ApiSession {
  public:
    ApiSession(LuaScripting &native, ScriptingContext &context, const std::string &script_path,
               const std::vector<std::string> &args, const json &conf, const std::string &conf_path,
               const std::string &conf_dir);
    ~ApiSession();
    ApiSession(const ApiSession &) = delete;
    ApiSession &operator=(const ApiSession &) = delete;

    const json &globals() const;
    const std::string &id() const;
    // {function: handle,args:[...]} or {path: "Model.forward",args:[...]}.
    // A native exception is {error:string}; every successful Lua return slot,
    // including nil/false, is preserved in {results:[...]}.
    json call(const json &request);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace NativeBridge
