#include "CSharpScripting.hpp"
#include "CSharpBootstrap.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/NativeBridge.hpp"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
namespace {
// No shell, package downloads or global environment changes are needed.
bool run(const std::vector<std::string> &arguments, const std::string &home,
         const std::string &output = {}) {
    std::vector<char *> argv;
    for (const auto &argument : arguments)
        argv.push_back(const_cast<char *>(argument.c_str()));
    argv.push_back(nullptr);
    std::vector<std::string> environment;
    for (char **item = environ; *item; ++item) {
        const std::string entry = *item;
        if (entry.rfind("DOTNET_CLI_HOME=", 0) != 0 &&
            entry.rfind("DOTNET_CLI_TELEMETRY_OPTOUT=", 0) != 0 &&
            entry.rfind("DOTNET_SKIP_FIRST_TIME_EXPERIENCE=", 0) != 0)
            environment.push_back(entry);
    }
    environment.push_back("DOTNET_CLI_HOME=" + home);
    environment.emplace_back("DOTNET_CLI_TELEMETRY_OPTOUT=1");
    environment.emplace_back("DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1");
    environment.emplace_back("DOTNET_NOLOGO=1");
    environment.emplace_back("DOTNET_GENERATE_ASPNET_CERTIFICATE=false");
    environment.emplace_back("DOTNET_ADD_GLOBAL_TOOLS_TO_PATH=false");
    std::vector<char *> env;
    for (auto &entry : environment)
        env.push_back(entry.data());
    env.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (!output.empty())
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, output.c_str(),
                                         O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t pid;
    const int error =
        posix_spawnp(&pid, arguments.front().c_str(), &actions, nullptr, argv.data(), env.data());
    posix_spawn_file_actions_destroy(&actions);
    if (error)
        return false;
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

std::string identifier(const std::string &name) {
    static const std::regex ordinary("[A-Za-z_][A-Za-z_0-9]*");
    if (std::regex_match(name, ordinary))
        return name;
    std::ostringstream result;
    result << "api";
    for (unsigned char byte : name)
        result << '_' << std::hex << unsigned(byte);
    return result.str();
}

std::string facade(const json &globals) {
    // Generate the same functional SDK facade as the IDE helper from the live
    // registry. Scripts can use it without depending on an IDE installation.
    std::map<std::string, std::vector<std::string>> api;
    for (const auto &module : globals.at("Mimir").items()) {
        if (!module.value().is_object())
            continue;
        api.try_emplace(module.key());
        for (const auto &field : module.value().items())
            if (field.value().is_object() && field.value().contains("$mimir_function"))
                api[module.key()].push_back(field.key());
    }
    std::ostringstream out;
    out << "public sealed class MimirApi { private readonly MimirClient client;\n";
    for (const auto &module : api)
        out << "public MimirModule_" << identifier(module.first) << " @" << identifier(module.first)
            << " { get; }\n";
    out << "public MimirGlobalResults Results { get; }\npublic MimirApi(MimirClient client) {\n"
        << "this.client = client ?? throw new ArgumentNullException(nameof(client));\n";
    for (const auto &module : api)
        out << '@' << identifier(module.first) << " = new MimirModule_" << identifier(module.first)
            << "(client);\n";
    out << "Results = new MimirGlobalResults(client); }\n";
    for (const auto *name : {"log", "read_json", "write_json"})
        out << "public dynamic " << name << "(params object[] args) => client.Invoke(\"" << name
            << "\", args);\n";
    out << "}\npublic sealed class MimirGlobalResults { private readonly MimirClient client;\n"
        << "internal MimirGlobalResults(MimirClient client) { this.client = client; }\n";
    for (const auto *name : {"log", "read_json", "write_json"})
        out << "public object[] " << name << "(params object[] args) => client.InvokeResults(\""
            << name << "\", args);\n";
    out << "}\n";
    for (const auto &module : api) {
        const auto suffix = identifier(module.first);
        const bool collision =
            std::find(module.second.begin(), module.second.end(), "Results") != module.second.end();
        const auto results = collision ? "LuaResults" : "Results";
        out << "public sealed class MimirModule_" << suffix
            << " { private readonly MimirClient client;\n"
            << "public MimirResults_" << suffix << ' ' << results << " { get; }\n"
            << "internal MimirModule_" << suffix << "(MimirClient client) { this.client = client; "
            << results << " = new MimirResults_" << suffix << "(client); }\n";
        for (const auto &name : module.second)
            out << "public dynamic @" << identifier(name)
                << "(params object[] args) => client.Invoke("
                << json(module.first + "." + name).dump() << ", args);\n";
        out << "}\npublic sealed class MimirResults_" << suffix
            << " { private readonly MimirClient client;\n"
            << "internal MimirResults_" << suffix
            << "(MimirClient client) { this.client = client; }\n";
        for (const auto &name : module.second)
            out << "public object[] @" << identifier(name)
                << "(params object[] args) => client.InvokeResults("
                << json(module.first + "." + name).dump() << ", args);\n";
        out << "}\n";
    }
    return out.str();
}
std::string program(const std::string &source, const json &globals) {
    // Keep initial using directives before the injected top-level variables.
    std::istringstream input(source);
    std::ostringstream directives, body;
    std::string line;
    const std::regex using_directive(
        R"(^\s*(global\s+)?using\s+(static\s+)?([A-Za-z_][A-Za-z_0-9]*\s*=\s*)?[A-Za-z_][A-Za-z_0-9.:]*(<[^;()]+>)?;\s*(//.*)?$)");
    bool header = true;
    while (std::getline(input, line)) {
        if (header && line.rfind("#!", 0) == 0)
            continue;
        if (header && std::regex_match(line, using_directive))
            directives << line << '\n';
        else {
            body << line << '\n';
            if (line.find_first_not_of(" \t\r") != std::string::npos &&
                line.find_first_not_of(" \t\r") != line.find("//"))
                header = false;
        }
    }
    std::ostringstream out;
    out << "using System;\nusing System.Dynamic;\nusing System.IO;\nusing System.Text.Json;\nusing System.Collections.Generic;\n"
        << directives.str();
    out << "using var __mimir = new MimirClient();\n";
    std::set<std::string> declared;
    const std::regex identifier("[A-Za-z_][A-Za-z_0-9]*");
    for (const auto &entry : globals.items()) {
        if (!std::regex_match(entry.key(), identifier))
            continue;
        out << "dynamic @" << entry.key() << " = __mimir.Globals[" << json(entry.key()).dump()
            << "];\n";
        declared.insert(entry.key());
    }
    // Namespace exports follow the live Lua registry, so IO, future modules and
    // newly added adapters are usable without maintaining another API list.
    for (const auto &entry : globals.at("Mimir").items()) {
        if (!std::regex_match(entry.key(), identifier) || !declared.insert(entry.key()).second)
            continue;
        out << "dynamic @" << entry.key() << " = ((MimirObject)__mimir.Globals[\"Mimir\"])["
            << json(entry.key()).dump() << "];\n";
    }
    for (const auto &alias : {std::pair<const char *, const char *>{"model", "Model"},
                              {"architectures", "Architectures"},
                              {"tokenizer", "Tokenizer"},
                              {"dataset", "Dataset"},
                              {"htop", "Htop"},
                              {"viz", "Viz"}}) {
        if (declared.insert(alias.first).second)
            out << "dynamic @" << alias.first << " = ((MimirObject)__mimir.Globals[\"Mimir\"])[\""
                << alias.second << "\"];\n";
    }
    out << body.str() << '\n' << kMimirCSharpClient << '\n' << facade(globals);
    return out.str();
}
}
CSharpScripting::CSharpScripting() : native_(std::make_unique<LuaScripting>()) {}
CSharpScripting::~CSharpScripting() { CSharpContext::getInstance().datasetPrefetcher.reset(); }
void CSharpScripting::setArgs(const std::string &path, const std::vector<std::string> &args) {
    cacheArgs(path, args);
}
void CSharpScripting::setSystemConfig(const json &conf, const std::string &path,
                                      const std::string &dir) {
    CSharpContext::getInstance().currentConfig = conf;
    conf_path_ = path;
    conf_dir_ = dir;
}
bool CSharpScripting::loadScript(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        CSharpContext::getInstance().addLog("[csharp] unable to open script: " + path);
        return false;
    }
    std::ostringstream source;
    source << file.rdbuf();
    return runScript(source.str(), std::filesystem::absolute(path).string());
}
bool CSharpScripting::executeScript(const std::string &code) { return runScript(code, ""); }
bool CSharpScripting::runScript(const std::string &code, const std::string &source_file) {
    auto &context = CSharpContext::getInstance();
    try {
        NativeBridge::TemporaryDirectory temporary;
        return NativeBridge::execute(
            *native_, context, scriptPath(), scriptArgs(), context.currentConfig, conf_path_,
            conf_dir_,
            [&](const json &globals) {
                const auto sdks = (temporary.path / "sdks.txt").string();
                if (!run({"dotnet", "--list-sdks"}, temporary.path.string(), sdks))
                    throw std::runtime_error(".NET SDK 8 or newer is required for the C# bridge");
                std::ifstream installed(sdks);
                int major = 0;
                std::string line;
                while (std::getline(installed, line)) {
                    std::istringstream version(line);
                    int candidate = 0;
                    if (version >> candidate)
                        major = std::max(major, candidate);
                }
                if (major < 8)
                    throw std::runtime_error(".NET SDK 8 or newer is required for the C# bridge");
                temporary.write("Program.cs", program(code, globals));
                const std::string project =
                    "<Project Sdk=\"Microsoft.NET.Sdk\"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net" +
                    std::to_string(major) +
                    ".0</TargetFramework><ImplicitUsings>disable</ImplicitUsings><Nullable>disable</Nullable>" +
                    "<EnableDefaultCompileItems>false</EnableDefaultCompileItems><UseAppHost>false</UseAppHost><NuGetAudit>false</NuGetAudit>" +
                    "</PropertyGroup><ItemGroup><Compile Include=\"Program.cs\" /></ItemGroup></Project>";
                const auto project_path = temporary.write("Script.csproj", project);
                const auto config_path = temporary.write(
                    "NuGet.Config",
                    "<configuration><packageSources><clear /></packageSources></configuration>");
                const auto output = temporary.path / "out";
                if (!run({"dotnet", "build", project_path, "--configuration", "Release", "--output",
                          output.string(), "--configfile", config_path, "--nologo", "--verbosity",
                          "quiet"},
                         temporary.path.string()))
                    throw std::runtime_error(
                        "C# SDK compilation failed" +
                        (source_file.empty() ? std::string() : ": " + source_file));
                std::vector<std::string> arguments{"dotnet", (output / "Script.dll").string()};
                arguments.insert(arguments.end(), scriptArgs().begin(), scriptArgs().end());
                return arguments;
            },
            "csharp");
    } catch (const std::exception &error) {
        context.addLog(std::string("[csharp] execution error: ") + error.what());
        return false;
    }
}
void CSharpScripting::registerAPI() {}
