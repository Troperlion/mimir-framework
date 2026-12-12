#include "Sha256.hpp"
#include "Sha256Acceleration.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
static void backend(const char *value) {
#ifdef _WIN32
    _putenv_s("MIMIR_CPU_SHA", value ? value : "");
#else
    if (value)
        setenv("MIMIR_CPU_SHA", value, 1);
    else
        unsetenv("MIMIR_CPU_SHA");
#endif
}
static std::string digest(const std::vector<unsigned char> &data, std::size_t offset,
                          std::size_t size, const std::vector<unsigned int> &fragments) {
    SHA256 hash;
    hash.init();
    std::size_t position = 0, part = 0;
    hash.update(nullptr, 0);
    while (position < size) {
        const auto n = static_cast<unsigned int>(
            std::min(size - position, std::size_t(fragments[part++ % fragments.size()])));
        hash.update(data.data() + offset + position, n);
        position += n;
    }
    std::array<unsigned char, SHA256::DIGEST_SIZE> bytes;
    hash.final(bytes.data());
    const char hex[] = "0123456789abcdef";
    std::string result;
    for (auto b : bytes) {
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}
int main(int argc, char **argv) {
    try {
        // Optional real regression for partial-buffer + UINT_MAX update. Anonymous
        // read-only zero pages avoid allocating 4 GiB of physical user data. This
        // mode is deliberately excluded from the ordinary CTest invocation.
        if (argc > 1 && std::string(argv[1]) == "--large") {
#if defined(__linux__)
            if (sizeof(std::size_t) < 8) {
                std::cout << "SKIP large SHA stream requires a 64-bit address space\n";
                return 77;
            }
            const auto bytes = std::size_t(std::numeric_limits<unsigned int>::max());
            const char *selected = Mimir::Sha256Acceleration::selectedBackend();
            void *mapping = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping == MAP_FAILED) {
                std::cout << "SKIP large SHA virtual mapping unavailable\n";
                return 77;
            }
            SHA256 hash;
            hash.init();
            const unsigned char prefix = 0;
            hash.update(&prefix, 1);
            hash.update(static_cast<const unsigned char *>(mapping),
                        std::numeric_limits<unsigned int>::max());
            std::array<unsigned char, SHA256::DIGEST_SIZE> result;
            hash.final(result.data());
            munmap(mapping, bytes);
            const char hex[] = "0123456789abcdef";
            std::string output;
            for (auto v : result) {
                output += hex[v >> 4];
                output += hex[v & 15];
            }
            std::cout << "SHA256_LARGE_STREAM_OK bytes=" << (std::uint64_t(bytes) + 1)
                      << " backend=" << selected << " digest=" << output << '\n';
            return 0;
#else
            std::cout << "SKIP large SHA stream currently requires Linux mmap\n";
            return 77;
#endif
        }

        const char *inherited = std::getenv("MIMIR_CPU_SHA");
        const bool have_inherited = inherited != nullptr;
        const std::string saved = inherited ? inherited : "";
        const bool available = Mimir::Sha256Acceleration::available();
        const std::vector<std::pair<std::string, std::string>> vectors = {
            {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
            {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
            {std::string(1000000, 'a'),
             "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}};
        for (const char *mode : {"scalar", "auto", "sha"}) {
            if (std::strcmp(mode, "sha") == 0 && !available)
                continue;
            backend(mode);
            for (const auto &v : vectors)
                check(sha256(v.first) == v.second, "SHA-256 standard vector mismatch");
        }
        std::mt19937 rng(321);
        std::vector<unsigned char> bytes(2 * 1024 * 1024 + 32);
        for (auto &b : bytes)
            b = static_cast<unsigned char>(rng());
        const std::vector<std::size_t> sizes = {0,
                                                1,
                                                2,
                                                7,
                                                15,
                                                16,
                                                31,
                                                32,
                                                55,
                                                56,
                                                57,
                                                63,
                                                64,
                                                65,
                                                119,
                                                120,
                                                121,
                                                127,
                                                128,
                                                129,
                                                255,
                                                256,
                                                257,
                                                1024,
                                                65535,
                                                65536,
                                                65537,
                                                1024 * 1024 + 1,
                                                2 * 1024 * 1024};
        unsigned cases = 0;
        for (std::size_t size : sizes)
            for (std::size_t offset :
                 {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(15)}) {
                backend("scalar");
                const auto expected = sha256(bytes.data() + offset, size);
                for (const char *mode : {"scalar", "auto", "sha"}) {
                    if (std::strcmp(mode, "sha") == 0 && !available)
                        continue;
                    backend(mode);
                    check(digest(bytes, offset, size, {1, 3, 55, 64, 127, 65537}) == expected,
                          "Fragmented SHA mismatch");
                    check(digest(bytes, offset, size, {1048576}) == expected, "Bulk SHA mismatch");
                    ++cases;
                }
            }
        backend("auto");
        const auto reference = sha256(bytes.data(), bytes.size());
        std::array<std::string, 4> results;
        std::vector<std::thread> workers;
        for (std::size_t i = 0; i < results.size(); ++i)
            workers.emplace_back([&, i] { results[i] = sha256(bytes.data(), bytes.size()); });
        for (auto &thread : workers)
            thread.join();
        for (const auto &result : results)
            check(result == reference, "Concurrent SHA mismatch");
        backend("invalid");
        bool rejected = false;
        try {
            SHA256 hash;
            hash.init();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "Invalid backend accepted");
        if (!available) {
            backend("sha");
            rejected = false;
            try {
                SHA256 hash;
                hash.init();
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "Unsupported forced hardware backend accepted");
        }
        backend(have_inherited ? saved.c_str() : nullptr);
        std::cout
            << "SHA256_ACCELERATION_OK available=" << available << " cases=" << cases
            << " standard vectors, padding, unaligned inputs, fragmented streams, concurrency, backend controls\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
