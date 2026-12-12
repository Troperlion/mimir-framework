#pragma once
#include "Tokenizer.hpp"
#include "Sha256.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// One committed snapshot, replaced atomically. A killed writer can leave .tmp,
// but never publishes a partial snapshot. OS locks are released even on SIGKILL.
class TokenizerPreparationCache {
    std::filesystem::path path_;
#ifdef _WIN32
    HANDLE lock_ = INVALID_HANDLE_VALUE;
#else
    int lock_ = -1;
#endif
    static void require(bool ok, const char *message) {
        if (!ok)
            throw std::runtime_error(std::string("Tokenizer preparation buffer: ") + message);
    }
    static std::string digest(SHA256 &hash) {
        unsigned char value[SHA256::DIGEST_SIZE];
        hash.final(value);
        return {reinterpret_cast<const char *>(value), SHA256::DIGEST_SIZE};
    }

  public:
    explicit TokenizerPreparationCache(std::filesystem::path path) : path_(std::move(path)) {
        if (path_.empty())
            return;
        if (!path_.parent_path().empty())
            std::filesystem::create_directories(path_.parent_path());
        const auto lock_path = std::filesystem::path(path_.string() + ".lock");
#ifdef _WIN32
        lock_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(lock_ != INVALID_HANDLE_VALUE,
                "already used by another process or lock unavailable");
#else
        lock_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        require(lock_ >= 0, "cannot open lock");
        if (::flock(lock_, LOCK_EX | LOCK_NB) != 0) {
            ::close(lock_);
            lock_ = -1;
            require(false, "already used by another process; use a separate cache path");
        }
#endif
    }
    ~TokenizerPreparationCache() {
#ifdef _WIN32
        if (lock_ != INVALID_HANDLE_VALUE)
            CloseHandle(lock_);
#else
        if (lock_ >= 0)
            ::close(lock_);
#endif
    }
    TokenizerPreparationCache(const TokenizerPreparationCache &) = delete;
    bool enabled() const { return !path_.empty(); }
    const std::filesystem::path &path() const { return path_; }
    void save(json state, const Tokenizer &tokenizer, const Tokenizer::BPECounts &counts) {
        if (!enabled())
            return;
        state["tokenizer"] = tokenizer.to_json();
        state["count_entries"] = counts.size();
        const auto encoded = state.dump();
        require(encoded.size() <= 64 * 1024 * 1024, "snapshot header exceeds 64 MiB");
        const auto temporary = std::filesystem::path(path_.string() + ".tmp");
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        require(bool(out), "cannot open temporary file");
        SHA256 hash;
        hash.init();
        auto write = [&](const char *data, size_t n) {
            out.write(data, static_cast<std::streamsize>(n));
            require(bool(out), "write failed");
            hash.update(reinterpret_cast<const unsigned char *>(data), static_cast<unsigned>(n));
        };
        auto number = [&](uint64_t n) {
            std::array<char, 8> bytes{};
            for (size_t i = 0; i < 8; ++i)
                bytes[i] = static_cast<char>((n >> (i * 8)) & 255);
            write(bytes.data(), bytes.size());
        };
        write("MIMTOKP1", 8);
        number(encoded.size());
        write(encoded.data(), encoded.size());
        // Stream dictionary entries rather than building a second giant JSON map.
        for (const auto &item : counts) {
            number(item.first.size());
            write(item.first.data(), item.first.size());
            number(item.second);
        }
        const auto checksum = digest(hash);
        out.write(checksum.data(), checksum.size());
        out.flush();
        require(bool(out), "flush failed");
        out.close();
        require(!out.fail(), "close failed");
#ifdef _WIN32
        const auto handle = CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        require(handle != INVALID_HANDLE_VALUE, "cannot sync temporary file");
        const bool synced = FlushFileBuffers(handle) != 0;
        CloseHandle(handle);
        require(synced, "sync failed");
        require(MoveFileExW(temporary.c_str(), path_.c_str(),
                            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0,
                "atomic replacement failed");
#else
        const int fd = ::open(temporary.c_str(), O_RDONLY);
        require(fd >= 0, "cannot sync temporary file");
        const bool synced = ::fsync(fd) == 0;
        ::close(fd);
        require(synced, "sync failed");
        std::filesystem::rename(temporary, path_);
        const auto parent =
            path_.parent_path().empty() ? std::filesystem::path(".") : path_.parent_path();
        const int directory = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        require(directory >= 0, "cannot sync snapshot directory");
        const bool directory_synced = ::fsync(directory) == 0;
        ::close(directory);
        require(directory_synced, "snapshot directory sync failed");
#endif
    }
    bool load(const std::string &identity, json &state, Tokenizer::BPECounts &counts,
              std::string &reason, const std::string &ready_identity = {}) const {
        if (!enabled() || !std::filesystem::exists(path_))
            return false;
        try {
            std::ifstream in(path_, std::ios::binary);
            require(bool(in), "cannot open snapshot");
            SHA256 hash;
            hash.init();
            auto read = [&](size_t n) {
                require(n <= 64 * 1024 * 1024, "oversized entry");
                std::string value(n, '\0');
                in.read(value.data(), n);
                require(bool(in), "truncated snapshot");
                hash.update(reinterpret_cast<const unsigned char *>(value.data()),
                            static_cast<unsigned>(n));
                return value;
            };
            auto number = [&]() {
                const auto bytes = read(8);
                uint64_t n = 0;
                for (size_t i = 0; i < 8; ++i)
                    n |= static_cast<uint64_t>(static_cast<unsigned char>(bytes[i])) << (i * 8);
                return n;
            };
            require(read(8) == "MIMTOKP1", "unsupported snapshot format");
            auto candidate = json::parse(read(number()));
            require(candidate.at("identity").get<std::string>() == identity ||
                        (!ready_identity.empty() &&
                         candidate.value("phase", std::string{}) == "ready" &&
                         candidate.value("ready_identity", std::string{}) == ready_identity),
                    "dataset, tokenizer or parameters changed");
            const auto entries = candidate.at("count_entries").get<uint64_t>();
            require(entries <= std::filesystem::file_size(path_) / 16, "invalid dictionary size");
            Tokenizer::BPECounts restored;
            for (uint64_t i = 0; i < entries; ++i) {
                auto word = read(number());
                const auto frequency = number();
                require(!word.empty() && frequency > 0 &&
                            restored.emplace(std::move(word), frequency).second,
                        "invalid dictionary entry");
            }
            const auto expected = digest(hash);
            std::string stored(SHA256::DIGEST_SIZE, '\0');
            in.read(stored.data(), stored.size());
            require(bool(in) && expected == stored, "checksum mismatch");
            require(in.peek() == std::char_traits<char>::eof(), "trailing data");
            state = std::move(candidate);
            counts = std::move(restored);
            return true;
        } catch (const std::exception &error) {
            reason = error.what();
            return false;
        }
    }
};
