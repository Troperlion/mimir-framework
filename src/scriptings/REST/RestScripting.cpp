#include "RestScripting.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/NativeBridgeSession.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
volatile std::sig_atomic_t stopping = 0;
void stopServer(int) { stopping = 1; }

struct Signals {
    struct sigaction old_int{}, old_term{};
    Signals() {
        stopping = 0;
        struct sigaction action{};
        action.sa_handler = stopServer;
        sigemptyset(&action.sa_mask);
        if (sigaction(SIGINT, &action, &old_int) != 0)
            throw std::runtime_error("Cannot install REST SIGINT handler");
        if (sigaction(SIGTERM, &action, &old_term) != 0) {
            sigaction(SIGINT, &old_int, nullptr);
            throw std::runtime_error("Cannot install REST SIGTERM handler");
        }
    }
    ~Signals() {
        sigaction(SIGINT, &old_int, nullptr);
        sigaction(SIGTERM, &old_term, nullptr);
    }
};

struct Descriptor {
    int value = -1;
    explicit Descriptor(int fd) : value(fd) {}
    ~Descriptor() {
        if (value >= 0)
            close(value);
    }
    Descriptor(const Descriptor &) = delete;
    Descriptor &operator=(const Descriptor &) = delete;
};

struct HttpError : std::runtime_error {
    int status;
    HttpError(int code, const std::string &message) : std::runtime_error(message), status(code) {}
};

struct Request {
    std::string method, target, body;
    std::map<std::string, std::string> headers;
};

std::string lower(std::string value) {
    for (char &byte : value)
        byte = static_cast<char>(std::tolower(static_cast<unsigned char>(byte)));
    return value;
}

std::string trim(const std::string &value) {
    const auto first = value.find_first_not_of(" \t");
    return first == std::string::npos
               ? std::string{}
               : value.substr(first, value.find_last_not_of(" \t") - first + 1);
}

bool headerName(const std::string &name) {
    return !name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char ch) {
        return ch != 0 && (std::isalnum(ch) || std::strchr("!#$%&'*+-.^_`|~", ch));
    });
}

void cloexec(int fd) {
    const int flags = fcntl(fd, F_GETFD);
    if (flags < 0 || fcntl(fd, F_SETFD, flags | FD_CLOEXEC) < 0)
        throw std::runtime_error("Cannot configure REST socket descriptor");
}

using Clock = std::chrono::steady_clock;
size_t receive(int fd, char *destination, size_t capacity, Clock::time_point deadline) {
    for (;;) {
        if (stopping)
            throw HttpError(503, "REST server is stopping");
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (remaining <= 0)
            throw HttpError(408, "Request timeout");
        pollfd ready{fd, POLLIN, 0};
        const int result = poll(&ready, 1, static_cast<int>(std::min<int64_t>(remaining, 1000)));
        if (result < 0 && errno == EINTR)
            continue;
        if (result < 0)
            throw HttpError(400, "Cannot read HTTP request");
        if (result == 0)
            continue;
        const auto count = recv(fd, destination, capacity, 0);
        if (count < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
        if (count <= 0)
            throw HttpError(400, "Truncated HTTP request");
        return static_cast<size_t>(count);
    }
}

Request readRequest(int fd, size_t maximum_bytes) {
    const auto deadline = Clock::now() + std::chrono::seconds(15);
    const size_t header_limit = std::min<size_t>(64 * 1024, maximum_bytes);
    std::string data;
    size_t separator = std::string::npos;
    char buffer[16384];
    while ((separator = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() >= header_limit)
            throw HttpError(413, "HTTP headers exceed request limit");
        data.append(
            buffer,
            receive(fd, buffer, std::min(sizeof(buffer), header_limit - data.size()), deadline));
    }
    const size_t header_bytes = separator + 4;
    if (header_bytes > header_limit)
        throw HttpError(413, "HTTP headers exceed request limit");
    Request request;
    const auto first_end = data.find("\r\n");
    if (first_end == std::string::npos)
        throw HttpError(400, "Missing HTTP request line");
    std::istringstream line(data.substr(0, first_end));
    std::string version, extra;
    if (!(line >> request.method >> request.target >> version) || (line >> extra) ||
        (version != "HTTP/1.0" && version != "HTTP/1.1") || request.target.empty() ||
        request.target.front() != '/' ||
        request.target.find_first_of("\r\n\0", 0, 3) != std::string::npos)
        throw HttpError(400, "Invalid HTTP request line");
    size_t cursor = first_end + 2, headers = 0;
    while (cursor < separator) {
        const size_t end = data.find("\r\n", cursor);
        if (end == std::string::npos || end > separator || ++headers > 128)
            throw HttpError(400, "Invalid HTTP headers");
        const auto header = data.substr(cursor, end - cursor);
        const auto colon = header.find(':');
        if (colon == std::string::npos || !headerName(header.substr(0, colon)))
            throw HttpError(400, "Invalid HTTP header");
        auto name = lower(header.substr(0, colon));
        auto value = trim(header.substr(colon + 1));
        if (std::any_of(value.begin(), value.end(),
                        [](unsigned char ch) { return (ch < 32 && ch != '\t') || ch == 127; }))
            throw HttpError(400, "Invalid HTTP header value");
        if (!request.headers.emplace(name, value).second)
            throw HttpError(400, "Duplicate HTTP header");
        cursor = end + 2;
    }
    if (request.headers.count("transfer-encoding"))
        throw HttpError(400, "Transfer-Encoding is unsupported; use Content-Length");
    size_t content_length = 0;
    const auto length = request.headers.find("content-length");
    if (length != request.headers.end()) {
        if (length->second.empty())
            throw HttpError(400, "Invalid Content-Length");
        for (const char digit : length->second) {
            if (digit < '0' || digit > '9')
                throw HttpError(400, "Invalid Content-Length");
            if (content_length > (std::numeric_limits<size_t>::max() - size_t(digit - '0')) / 10)
                throw HttpError(413, "HTTP body exceeds request limit");
            content_length = content_length * 10 + size_t(digit - '0');
        }
    } else if (request.method == "POST") {
        throw HttpError(400, "POST requests require Content-Length");
    }
    if (content_length > maximum_bytes - header_bytes)
        throw HttpError(413, "HTTP body exceeds request limit");
    request.body.assign(data, header_bytes, std::min(content_length, data.size() - header_bytes));
    while (request.body.size() < content_length) {
        const auto count = receive(
            fd, buffer, std::min(sizeof(buffer), content_length - request.body.size()), deadline);
        request.body.append(buffer, count);
    }
    return request;
}

const char *reason(int status) {
    switch (status) {
    case 200:
        return "OK";
    case 400:
        return "Bad Request";
    case 401:
        return "Unauthorized";
    case 404:
        return "Not Found";
    case 408:
        return "Request Timeout";
    case 413:
        return "Payload Too Large";
    case 503:
        return "Service Unavailable";
    default:
        return "Internal Server Error";
    }
}

bool respond(int fd, int status, const json &value) {
    const auto body = value.dump();
    std::string output = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\n";
    output +=
        "Content-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n";
    if (status == 401)
        output += "WWW-Authenticate: Bearer\r\n";
    output += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    size_t offset = 0;
    while (offset < output.size()) {
        const auto count = send(fd, output.data() + offset, output.size() - offset, MSG_NOSIGNAL);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        offset += static_cast<size_t>(count);
    }
    return true;
}

bool authorized(const Request &request, const std::string &token) {
    const auto found = request.headers.find("authorization");
    if (found == request.headers.end() || found->second.size() < 7 ||
        lower(found->second.substr(0, 7)) != "bearer ")
        return false;
    const auto provided = found->second.substr(7);
    size_t difference = provided.size() ^ token.size();
    const size_t count = std::max(provided.size(), token.size());
    for (size_t index = 0; index < count; ++index)
        difference |=
            size_t(index < provided.size() ? static_cast<unsigned char>(provided[index]) : 0) ^
            size_t(index < token.size() ? static_cast<unsigned char>(token[index]) : 0);
    return difference == 0;
}

void handle(int fd, NativeBridge::ApiSession &session, const RestOptions &options,
            const std::string &token, uint16_t port, bool &shutdown_requested) {
    try {
        auto request = readRequest(fd, options.max_request_bytes);
        if (request.method == "GET" && request.target == "/health") {
            respond(
                fd, 200,
                {{"status", "ok"}, {"service", "mimir"}, {"host", "127.0.0.1"}, {"port", port}});
            return;
        }
        const bool api = request.method == "GET" && request.target == "/api";
        const bool call = request.method == "POST" &&
                          (request.target == "/call" || request.target.rfind("/call/", 0) == 0);
        const bool shutdown = request.method == "POST" && request.target == "/shutdown";
        if (!api && !call && !shutdown)
            throw HttpError(404, "Unknown REST endpoint");
        if (!authorized(request, token))
            throw HttpError(401, "Bearer token required");
        if (api) {
            respond(fd, 200, {{"globals", session.globals()}, {"session", session.id()}});
            return;
        }
        if (shutdown) {
            shutdown_requested = true;
            respond(fd, 200, {{"status", "stopping"}});
            return;
        }
        json command;
        try {
            command = json::parse(request.body);
        } catch (const std::exception &) {
            throw HttpError(400, "Malformed JSON request");
        }
        if (!command.is_object())
            throw HttpError(400, "Call request must be an object");
        if (!command.contains("args"))
            command["args"] = json::array();
        if (!command["args"].is_array())
            throw HttpError(400, "Call args must be an array");
        if (request.target != "/call") {
            auto path = request.target.substr(6);
            if (path.empty() ||
                path.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./") !=
                    std::string::npos)
                throw HttpError(400, "Invalid native API path");
            std::replace(path.begin(), path.end(), '/', '.');
            command.erase("function");
            command["path"] = path;
        }
        const bool by_path = command.contains("path"), by_function = command.contains("function");
        if (by_path == by_function ||
            (by_path && (!command["path"].is_string() ||
                         command["path"].get_ref<const std::string &>().empty())) ||
            (by_function && !command["function"].is_number_integer()))
            throw HttpError(400, "Specify a native API path or function handle");
        respond(fd, 200, session.call(command));
    } catch (const HttpError &error) {
        respond(fd, error.status, {{"error", error.what()}});
    } catch (const std::exception &) {
        respond(fd, 500, {{"error", "Internal REST error"}});
    }
}
} // namespace

RestScripting::RestScripting() : native_(std::make_unique<LuaScripting>()) {}
RestScripting::~RestScripting() { context_.datasetPrefetcher.reset(); }

void RestScripting::setArgs(const std::string &path, const std::vector<std::string> &args) {
    script_path_ = path;
    args_ = args;
}

void RestScripting::setSystemConfig(const json &config, const std::string &path,
                                    const std::string &directory) {
    context_.currentConfig = config;
    conf_path_ = path;
    conf_dir_ = directory;
}

bool RestScripting::serve(const RestOptions &options) {
    try {
        if (options.max_request_bytes < 256)
            throw std::invalid_argument("REST max_request_bytes must be at least 256");
        NativeBridge::ApiSession session(*native_, context_, script_path_, args_,
                                         context_.currentConfig, conf_path_, conf_dir_);
        const std::string token = options.token.empty() ? session.id() : options.token;
        if (token.size() > 4096 || std::any_of(token.begin(), token.end(), [](unsigned char ch) {
                return ch <= 32 || ch >= 127;
            }))
            throw std::invalid_argument(
                "REST token must contain 1 to 4096 visible ASCII characters");
        Signals signals;
        Descriptor listener(socket(AF_INET, SOCK_STREAM, 0));
        if (listener.value < 0)
            throw std::runtime_error("Cannot create REST listening socket");
        cloexec(listener.value);
        int reuse = 1;
        if (setsockopt(listener.value, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0)
            throw std::runtime_error("Cannot configure REST listening socket");
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(options.port);
        if (bind(listener.value, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0)
            throw std::runtime_error("Cannot bind REST loopback port: " +
                                     std::string(std::strerror(errno)));
        if (listen(listener.value, 16) < 0)
            throw std::runtime_error("Cannot listen on REST socket");
        socklen_t address_size = sizeof(address);
        if (getsockname(listener.value, reinterpret_cast<sockaddr *>(&address), &address_size) < 0)
            throw std::runtime_error("Cannot inspect REST listening socket");
        const uint16_t port = ntohs(address.sin_port);
        const json ready{{"host", "127.0.0.1"}, {"port", port}, {"token", token}};
        if (options.on_ready)
            options.on_ready(ready);
        else
            std::cout << "MIMIR_REST_READY " << ready.dump() << std::endl;
        bool shutdown_requested = false;
        while (!stopping && !shutdown_requested) {
            pollfd ready_socket{listener.value, POLLIN, 0};
            const int result = poll(&ready_socket, 1, 250);
            if (result < 0 && errno == EINTR)
                continue;
            if (result < 0 || ready_socket.revents & (POLLERR | POLLHUP | POLLNVAL))
                throw std::runtime_error("REST listening socket failed");
            if (result == 0 || !(ready_socket.revents & POLLIN))
                continue;
            Descriptor client(accept(listener.value, nullptr, nullptr));
            if (client.value < 0 && errno == EINTR)
                continue;
            if (client.value < 0)
                throw std::runtime_error("Cannot accept REST request");
            cloexec(client.value);
            timeval timeout{15, 0};
            setsockopt(client.value, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            setsockopt(client.value, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            handle(client.value, session, options, token, port, shutdown_requested);
        }
        return true;
    } catch (const std::exception &error) {
        context_.addLog(std::string("[rest] ") + error.what());
        return false;
    }
}
