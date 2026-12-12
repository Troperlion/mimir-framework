#include "NativeBridge.hpp"
#include "NativeBridgeSession.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <limits>
#include <random>
#include <stdexcept>
#include <fcntl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/ScriptingBridgeCommon.hpp"

extern char **environ;

namespace {
struct Descriptor {
    int fd = -1;
    ~Descriptor() {
        if (fd >= 0)
            close(fd);
    }
};

bool sendLine(int fd, const json &value) {
    const std::string data = value.dump() + "\n";
    size_t offset = 0;
    while (offset < data.size()) {
        const auto n = send(fd, data.data() + offset, data.size() - offset, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        offset += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

bool NativeBridge::execute(LuaScripting &native, ScriptingContext &context,
                           const std::string &script_path,
                           const std::vector<std::string> &script_args, const json &conf,
                           const std::string &conf_path, const std::string &conf_dir,
                           const Prepare &prepare, const std::string &language) {
    auto &ctx = context;
    try {
        ApiSession values(native, context, script_path, script_args, conf, conf_path, conf_dir);
        const auto &globals = values.globals();
        auto arguments = prepare(globals);
        if (arguments.empty())
            throw std::runtime_error("empty bridge command");
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair))
            throw std::runtime_error("cannot create native bridge channel");
        Descriptor parent{pair[0]}, child{pair[1]};
        // Move the child endpoint away from fd 3 before installing spawn actions.
        Descriptor endpoint{fcntl(child.fd, F_DUPFD_CLOEXEC, 10)};
        if (endpoint.fd < 0)
            throw std::runtime_error("cannot duplicate native bridge channel");
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addclose(&actions, parent.fd);
        posix_spawn_file_actions_addclose(&actions, child.fd);
        posix_spawn_file_actions_adddup2(&actions, endpoint.fd, 3);
        posix_spawn_file_actions_addclose(&actions, endpoint.fd);
        std::vector<char *> argv;
        for (auto &arg : arguments)
            argv.push_back(arg.data());
        argv.push_back(nullptr);
        pid_t pid;
        std::vector<std::string> environment;
        for (char **e = environ; *e; ++e)
            if (std::string(*e).rfind("MIMIR_NATIVE_BRIDGE=", 0) != 0)
                environment.emplace_back(*e);
        environment.emplace_back("MIMIR_NATIVE_BRIDGE=1");
        std::vector<char *> env;
        for (auto &e : environment)
            env.push_back(e.data());
        env.push_back(nullptr);
        const int error = posix_spawnp(&pid, arguments.front().c_str(), &actions, nullptr,
                                       argv.data(), env.data());
        posix_spawn_file_actions_destroy(&actions);
        if (error)
            throw std::runtime_error("cannot start " + arguments.front() + ": " +
                                     std::string(strerror(error)));
        struct ChildProcess {
            pid_t pid;
            int channel;
            ~ChildProcess() {
                if (pid > 0) {
                    if (shutdown(channel, SHUT_RDWR) != 0)
                        kill(pid, SIGTERM);
                    int status;
                    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
                    }
                }
            }
        } process{pid, parent.fd};
        close(child.fd);
        child.fd = -1;
        close(endpoint.fd);
        endpoint.fd = -1;
        bool ok = sendLine(parent.fd, json{{"globals", globals}, {"session", values.id()}});
        std::string pending;
        char buffer[65536];
        while (ok) {
            const auto n = recv(parent.fd, buffer, sizeof(buffer), 0);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                if (n < 0)
                    ok = false;
                break;
            }
            pending.append(buffer, static_cast<size_t>(n));
            size_t end;
            while ((end = pending.find('\n')) != std::string::npos) {
                json reply;
                try {
                    reply = values.call(json::parse(pending.substr(0, end)));
                } catch (const std::exception &e) {
                    reply = json{{"error", e.what()}};
                }
                pending.erase(0, end + 1);
                if (!sendLine(parent.fd, reply)) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok)
            kill(pid, SIGTERM);
        shutdown(parent.fd, SHUT_RDWR);
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(pid, &status, 0);
        } while (waited < 0 && errno == EINTR);
        process.pid = -1;
        ok = ok && waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (!ok) {
            std::string detail;
            if (waited == pid && WIFEXITED(status))
                detail = " (exit=" + std::to_string(WEXITSTATUS(status)) + ")";
            else if (waited == pid && WIFSIGNALED(status))
                detail = " (signal=" + std::to_string(WTERMSIG(status)) + ")";
            ctx.addLog("[" + language + "] script execution failed" + detail);
        }
        return ok;
    } catch (const std::exception &e) {
        ctx.addLog(("[" + language + "] execution error: ") + e.what());
        return false;
    }
}

std::string NativeBridge::writeTemporary(const std::filesystem::path &directory,
                                         const std::string &suffix, const std::string &contents) {
    std::string pattern = (directory / (".mimir-XXXXXX" + suffix)).string();
    std::vector<char> filename(pattern.begin(), pattern.end());
    filename.push_back('\0');
    Descriptor fd{mkstemps(filename.data(), static_cast<int>(suffix.size()))};
    if (fd.fd < 0)
        throw std::runtime_error("cannot create bridge temporary: " + std::string(strerror(errno)));
    try {
        size_t offset = 0;
        while (offset < contents.size()) {
            auto n = write(fd.fd, contents.data() + offset, contents.size() - offset);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("cannot write bridge temporary");
            offset += static_cast<size_t>(n);
        }
    } catch (...) {
        unlink(filename.data());
        throw;
    }
    return filename.data();
}
NativeBridge::TemporaryDirectory::TemporaryDirectory() {
    auto pattern = (std::filesystem::temp_directory_path() / "mimir-bridge-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    if (!mkdtemp(name.data()))
        throw std::runtime_error("cannot create bridge directory");
    path = name.data();
}
NativeBridge::TemporaryDirectory::~TemporaryDirectory() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}
std::string NativeBridge::TemporaryDirectory::write(const std::string &name,
                                                    const std::string &contents) const {
    const auto file = path / name;
    std::ofstream out(file, std::ios::binary);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!out)
        throw std::runtime_error("cannot write bridge file: " + file.string());
    return file.string();
}
