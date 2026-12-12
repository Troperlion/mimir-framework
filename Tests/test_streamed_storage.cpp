#include "runtimes/cpu/StreamedTensorStorage.hpp"
#include <filesystem>
#include <vector>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <chrono>

static void check(bool value) {
    if (!value)
        throw std::runtime_error("streamed storage regression");
}
int main() try {
    if (!StreamedTensorStorage::supported())
        return 77;
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("mimir-mapped-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(path, e);
        }
    } cleanup{directory};
    for (size_t count : {size_t(1), size_t(1024), size_t(2071), size_t(32771)}) {
        StreamedTensorStorage storage(count * sizeof(float), 4096, directory.string());
        float *address = storage.data();
        std::vector<float> expected(count);
        for (size_t i = 0; i < count; ++i) {
            check(address[i] == 0.f);
            expected[i] = float(int(i % 511) - 255) * .125f;
        }
        size_t visited = 0;
        storage.forEachChunk([&](float *block, size_t offset, size_t length) {
            check(offset == visited && length && length * sizeof(float) <= storage.windowBytes());
            std::memcpy(block, expected.data() + offset, length * sizeof(float));
            visited += length;
        });
        check(visited == count);
        for (int pass = 0; pass < 3; ++pass) {
            storage.releasePages();
            check(storage.data() == address &&
                  std::memcmp(address, expected.data(), count * sizeof(float)) == 0);
        }
        bool failed = false;
        try {
            storage.forEachChunk(
                [](float *, size_t, size_t) { throw std::runtime_error("visitor failure"); });
        } catch (const std::runtime_error &) {
            failed = true;
        }
        check(failed && std::memcmp(address, expected.data(), count * sizeof(float)) == 0);
        check(std::filesystem::is_empty(directory));
    }
    for (size_t bytes : {size_t(0), size_t(3)}) {
        bool failed = false;
        try {
            StreamedTensorStorage invalid(bytes, 4096, directory.string());
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        check(failed);
    }
    std::cout << "STREAMED_STORAGE_EXACT_OK\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
