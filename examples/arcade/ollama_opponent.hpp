#pragma once
#include "board_rules.hpp"
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <sstream>
#include <climits>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace arcade {
struct OllamaSocketRuntime {
#ifdef _WIN32
    WSADATA data{};
    OllamaSocketRuntime() {
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0)
            throw std::runtime_error("Initialisation Winsock impossible");
    }
    ~OllamaSocketRuntime() { WSACleanup(); }
#else
    OllamaSocketRuntime() = default;
#endif
};
#ifdef _WIN32
using OllamaSocket = SOCKET;
inline constexpr OllamaSocket invalidOllamaSocket = INVALID_SOCKET;
inline int ollamaSocketError() { return WSAGetLastError(); }
inline bool ollamaSocketInterrupted() { return ollamaSocketError() == WSAEINTR; }
inline std::string ollamaSocketErrorText() {
    return "erreur socket " + std::to_string(ollamaSocketError());
}
inline void closeOllamaSocket(OllamaSocket fd) { ::closesocket(fd); }
inline constexpr int ollamaSendFlags = 0;
inline void setOllamaSocketTimeout(OllamaSocket fd, int option) {
    const DWORD timeout = 60000;
    if (::setsockopt(fd, SOL_SOCKET, option, reinterpret_cast<const char *>(&timeout),
                     sizeof(timeout)) == SOCKET_ERROR)
        throw std::runtime_error("Configuration du délai socket impossible : " +
                                 ollamaSocketErrorText());
}
#else
using OllamaSocket = int;
inline constexpr OllamaSocket invalidOllamaSocket = -1;
inline int ollamaSocketError() { return errno; }
inline bool ollamaSocketInterrupted() { return errno == EINTR; }
inline std::string ollamaSocketErrorText() { return std::strerror(errno); }
inline void closeOllamaSocket(OllamaSocket fd) { ::close(fd); }
#ifdef MSG_NOSIGNAL
inline constexpr int ollamaSendFlags = MSG_NOSIGNAL;
#else
inline constexpr int ollamaSendFlags = 0;
#endif
inline void setOllamaSocketTimeout(OllamaSocket fd, int option) {
    timeval timeout{60, 0};
    if (::setsockopt(fd, SOL_SOCKET, option, &timeout, sizeof(timeout)) < 0)
        throw std::runtime_error("Configuration du délai socket impossible : " +
                                 ollamaSocketErrorText());
}
#endif
inline void ollamaRequire(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
inline bool validOllamaModelName(const std::string &model) {
    return !model.empty() && model.size() <= 128 &&
           std::all_of(model.begin(), model.end(), [](unsigned char c) {
               return std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '/' || c == ':';
           });
}
inline std::string ollamaModelName() {
    const char *configured = std::getenv("MIMIR_ARCADE_OLLAMA_MODEL");
    const std::string model = configured && *configured ? configured : "qwen3.5:latest";
    ollamaRequire(validOllamaModelName(model), "Nom de modèle Ollama invalide");
    return model;
}
inline uint16_t ollamaPort() {
    const char *configured = std::getenv("MIMIR_ARCADE_OLLAMA_PORT");
    if (!configured || !*configured)
        return 11434;
    char *end = nullptr;
    const long port = std::strtol(configured, &end, 10);
    ollamaRequire(end != configured && *end == '\0' && port > 0 && port <= 65535,
                  "Port Ollama invalide");
    return static_cast<uint16_t>(port);
}

inline std::string decodeChunkedHttpBody(const std::string &body) {
    std::string decoded;
    size_t cursor = 0;
    while (true) {
        const auto lineEnd = body.find("\r\n", cursor);
        ollamaRequire(lineEnd != std::string::npos, "Réponse HTTP Ollama tronquée");
        auto sizeText = body.substr(cursor, lineEnd - cursor);
        const auto extension = sizeText.find(';');
        if (extension != std::string::npos)
            sizeText.resize(extension);
        size_t chunkSize = 0;
        try {
            size_t parsed = 0;
            chunkSize = std::stoull(sizeText, &parsed, 16);
            ollamaRequire(parsed == sizeText.size(), "Taille de bloc HTTP Ollama invalide");
        } catch (const std::exception &) {
            throw std::runtime_error("Taille de bloc HTTP Ollama invalide");
        }
        cursor = lineEnd + 2;
        if (chunkSize == 0)
            return decoded;
        ollamaRequire(chunkSize <= body.size() - cursor && body.size() - cursor - chunkSize >= 2,
                      "Réponse HTTP Ollama tronquée");
        decoded.append(body, cursor, chunkSize);
        cursor += chunkSize + 2;
    }
}

inline bool completeChunkedHttpBody(const std::string &body) {
    size_t cursor = 0;
    while (true) {
        const auto lineEnd = body.find("\r\n", cursor);
        if (lineEnd == std::string::npos)
            return false;
        auto sizeText = body.substr(cursor, lineEnd - cursor);
        const auto extension = sizeText.find(';');
        if (extension != std::string::npos)
            sizeText.resize(extension);
        size_t chunkSize = 0;
        try {
            size_t parsed = 0;
            chunkSize = std::stoull(sizeText, &parsed, 16);
            ollamaRequire(parsed == sizeText.size(), "Taille de bloc HTTP Ollama invalide");
        } catch (const std::exception &) {
            throw std::runtime_error("Taille de bloc HTTP Ollama invalide");
        }
        cursor = lineEnd + 2;
        if (chunkSize == 0)
            return body.compare(cursor, 2, "\r\n") == 0 ||
                   body.find("\r\n\r\n", cursor) != std::string::npos;
        if (chunkSize > body.size() - cursor || body.size() - cursor - chunkSize < 2)
            return false;
        ollamaRequire(body.compare(cursor + chunkSize, 2, "\r\n") == 0,
                      "Réponse HTTP Ollama tronquée");
        cursor += chunkSize + 2;
    }
}

inline bool completeHttpResponseBody(const std::string &response, size_t headerEnd,
                                     const std::string &headers) {
    if (headers.find("transfer-encoding: chunked") != std::string::npos)
        return completeChunkedHttpBody(response.substr(headerEnd + 4));
    const auto marker = headers.find("content-length:");
    if (marker == std::string::npos)
        return false;
    const auto lineEnd = headers.find("\r\n", marker);
    auto lengthText = headers.substr(
        marker + 15, lineEnd == std::string::npos ? std::string::npos : lineEnd - marker - 15);
    const auto first = lengthText.find_first_not_of(" \t\r");
    const auto last = lengthText.find_last_not_of(" \t\r");
    ollamaRequire(first != std::string::npos, "Longueur HTTP Ollama invalide");
    lengthText = lengthText.substr(first, last - first + 1);
    size_t length = 0;
    try {
        size_t parsed = 0;
        length = std::stoull(lengthText, &parsed, 10);
        ollamaRequire(parsed == lengthText.size(), "Longueur HTTP Ollama invalide");
    } catch (const std::exception &) {
        throw std::runtime_error("Longueur HTTP Ollama invalide");
    }
    return response.size() - headerEnd - 4 >= length;
}

inline json postOllamaJson(const json &payload, uint16_t port = ollamaPort()) {
    OllamaSocketRuntime socketRuntime;
    const OllamaSocket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == invalidOllamaSocket)
        throw std::runtime_error("Création socket Ollama impossible : " + ollamaSocketErrorText());
    struct SocketGuard {
        OllamaSocket fd;
        ~SocketGuard() {
            if (fd != invalidOllamaSocket)
                closeOllamaSocket(fd);
        }
    } guard{fd};
    setOllamaSocketTimeout(fd, SO_RCVTIMEO);
    setOllamaSocketTimeout(fd, SO_SNDTIMEO);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr *>(&address), int(sizeof(address))) != 0)
        throw std::runtime_error("Ollama inaccessible sur 127.0.0.1:" + std::to_string(port) +
                                 " : " + ollamaSocketErrorText());
    const std::string body = payload.dump();
    const std::string request =
        "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
        "\r\n"
        "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < request.size()) {
        const auto length = static_cast<int>(std::min<size_t>(request.size() - sent, INT_MAX));
        const int count = ::send(fd, request.data() + sent, length, ollamaSendFlags);
        if (count < 0 && ollamaSocketInterrupted())
            continue;
        if (count <= 0)
            throw std::runtime_error("Envoi vers Ollama impossible : " + ollamaSocketErrorText());
        sent += size_t(count);
    }
    std::string response;
    char buffer[8192];
    while (true) {
        const int count = ::recv(fd, buffer, int(sizeof(buffer)), 0);
        if (count < 0 && ollamaSocketInterrupted())
            continue;
        if (count < 0)
            throw std::runtime_error("Lecture Ollama impossible : " + ollamaSocketErrorText());
        if (count == 0)
            break;
        ollamaRequire(response.size() + size_t(count) <= 8 * 1024 * 1024,
                      "Réponse Ollama trop volumineuse");
        response.append(buffer, size_t(count));
        const auto currentHeaderEnd = response.find("\r\n\r\n");
        if (currentHeaderEnd != std::string::npos) {
            const auto statusEnd = response.find("\r\n");
            ollamaRequire(statusEnd != std::string::npos, "Statut HTTP Ollama absent");
            auto currentHeaders = response.substr(statusEnd + 2, currentHeaderEnd - statusEnd - 2);
            std::transform(currentHeaders.begin(), currentHeaders.end(), currentHeaders.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
            if (completeHttpResponseBody(response, currentHeaderEnd, currentHeaders))
                break;
        }
    }
    const auto headerEnd = response.find("\r\n\r\n");
    ollamaRequire(headerEnd != std::string::npos, "En-têtes HTTP Ollama invalides");
    const auto statusEnd = response.find("\r\n");
    ollamaRequire(statusEnd != std::string::npos, "Statut HTTP Ollama absent");
    std::istringstream statusLine(response.substr(0, statusEnd));
    std::string protocol;
    int status = 0;
    statusLine >> protocol >> status;
    ollamaRequire(status >= 100 && status <= 599, "Statut HTTP Ollama invalide");
    auto headers = response.substr(statusEnd + 2, headerEnd - statusEnd - 2);
    std::transform(headers.begin(), headers.end(), headers.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    std::string responseBody = response.substr(headerEnd + 4);
    if (headers.find("transfer-encoding: chunked") != std::string::npos)
        responseBody = decodeChunkedHttpBody(responseBody);
    json result;
    try {
        result = json::parse(responseBody);
    } catch (const std::exception &) {
        throw std::runtime_error("Réponse JSON Ollama invalide");
    }
    if (status < 200 || status >= 300) {
        std::string detail = "HTTP " + std::to_string(status);
        if (result.is_object() && result.contains("error"))
            detail = result["error"].is_string() ? result["error"].get<std::string>()
                                                 : result["error"].dump();
        throw std::runtime_error("Ollama : " + detail);
    }
    if (result.contains("error") && result["error"].is_string())
        throw std::runtime_error("Ollama : " + result["error"].get<std::string>());
    return result;
}

inline char ollamaPiece(const Board &board, int piece) {
    if (board.game == Game::Go || board.game == Game::Reversi)
        return piece > 0 ? 'X' : 'O';
    if (board.game == Game::Draughts)
        return piece > 0 ? (std::abs(piece) == 2 ? 'W' : 'w') : (std::abs(piece) == 2 ? 'B' : 'b');
    const char pieces[] = " PNBRQK";
    const char value = pieces[std::abs(piece)];
    return piece > 0 ? value : char(std::tolower(static_cast<unsigned char>(value)));
}

inline std::string ollamaBoardMove(const Board &board, const BoardMove &move) {
    if (board.game != Game::Draughts || move.path.size() < 3)
        return board.label(move);
    std::string label;
    const char *separator = move.captured.empty() ? " → " : " × ";
    for (size_t i = 0; i < move.path.size(); ++i) {
        if (i)
            label += separator;
        label += board.square(move.path[i]);
    }
    return label + " (" + std::to_string(move.captured.size()) + " prises)";
}

inline std::string ollamaBoardPrompt(const Board &board, const std::vector<BoardMove> &moves,
                                     const std::string &previousMove) {
    std::ostringstream prompt;
    prompt
        << "Jeu : " << gameTitle(board.game) << ". Camp : " << board.colorName(board.side)
        << ". Choisis un coup légal, stratégique et indexé. La liste est exhaustive. Réponds seulement au JSON demandé.\n";
    if (!previousMove.empty())
        prompt << "Dernier coup : " << previousMove << '\n';
    prompt << "Plateau, rangées du haut vers le bas, colonnes a-" << char('a' + board.n - 1)
           << ":\n";
    for (int y = 0; y < board.n; ++y) {
        prompt << board.n - y << ' ';
        for (int x = 0; x < board.n; ++x)
            prompt << (board.cells[y * board.n + x]
                           ? ollamaPiece(board, board.cells[y * board.n + x])
                           : '.');
        prompt << '\n';
    }
    prompt << "Coups légaux, index zéro: coup\n";
    for (size_t i = 0; i < moves.size(); ++i)
        prompt << i << ':' << ollamaBoardMove(board, moves[i]) << '\n';
    prompt << "Retourne move_index choisi. Au Go, Passer est permis si listé.";
    return prompt.str();
}

inline size_t chooseOllamaBoardMove(const Board &board, const std::vector<BoardMove> &moves,
                                    const std::string &previousMove, const std::string &model) {
    ollamaRequire(!moves.empty(), "Aucun coup légal à envoyer à Ollama");
    ollamaRequire(validOllamaModelName(model), "Nom de modèle Ollama invalide");
    const auto payload = json{
        {"model", model},
        {"prompt", ollamaBoardPrompt(board, moves, previousMove)},
        {"format", json{{"type", "object"},
                        {"properties",
                         {{"move_index",
                           {{"type", "integer"}, {"minimum", 0}, {"maximum", moves.size() - 1}}}}},
                        {"required", json::array({"move_index"})},
                        {"additionalProperties", false}}},
        {"stream", false},
        {"think", false},
        {"options", {{"temperature", 0.1}, {"num_predict", 32}}}};
    const auto response = postOllamaJson(payload);
    ollamaRequire(response.contains("response") && response["response"].is_string(),
                  "Réponse de coup Ollama absente");
    json choice;
    try {
        choice = json::parse(response["response"].get<std::string>());
    } catch (const std::exception &) {
        throw std::runtime_error("Choix de coup Ollama invalide");
    }
    ollamaRequire(choice.contains("move_index") && choice["move_index"].is_number_integer(),
                  "Index de coup Ollama absent");
    const auto index = choice["move_index"].get<long long>();
    ollamaRequire(index >= 0 && size_t(index) < moves.size(),
                  "Ollama a choisi un index hors de la liste légale");
    return size_t(index);
}
} // namespace arcade
