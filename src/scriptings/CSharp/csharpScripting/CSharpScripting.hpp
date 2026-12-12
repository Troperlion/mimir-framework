#pragma once

#include <memory>
#include <string>
#include <vector>

#include "scriptings/ScriptingRuntime.hpp"
#include "scriptings/ScriptingContext.hpp"

class LuaScripting;

class CSharpScripting : public ScriptingRuntime {
  public:
    CSharpScripting();
    ~CSharpScripting() override;
    void setArgs(const std::string &script_path,
                 const std::vector<std::string> &script_args) override;
    bool loadScript(const std::string &filepath) override;
    bool executeScript(const std::string &code) override;
    void registerAPI() override;
    void setSystemConfig(const json &conf, const std::string &path, const std::string &dir);

  private:
    bool runScript(const std::string &code, const std::string &source_file);
    std::unique_ptr<LuaScripting> native_;
    std::string conf_path_, conf_dir_;
};

class CSharpContext : public ScriptingContext {
  public:
    static CSharpContext &getInstance() {
        static CSharpContext instance;
        return instance;
    }

  private:
    CSharpContext() = default;
    ~CSharpContext() = default;
    CSharpContext(const CSharpContext &) = delete;
    CSharpContext &operator=(const CSharpContext &) = delete;
};
