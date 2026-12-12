#include "runtimes/portable/PortableDevice.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace PortableStaging;
static void check(bool b, const char *message) {
    if (!b)
        throw std::runtime_error(message);
}
static void mode(const char *value) {
#ifdef _WIN32
    _putenv_s("MIMIR_GPU_SHARED_MEMORY", value);
#else
    setenv("MIMIR_GPU_SHARED_MEMORY", value, 1);
#endif
}
struct FailingDevice : Device {
    bool fail = false;
    int calls = 0;
    bool run(std::vector<float> &, const std::vector<int> &) override { return false; }
    bool runBatch(std::vector<float> &memory, const std::vector<std::vector<int>> &,
                  const std::vector<MemoryRange> &ranges) override {
        for (const auto &range : ranges)
            if (!range.count)
                return false; // OpenCL's zero-byte read rule.
        ++calls;
        std::fill(memory.begin(), memory.end(), 42.f);
        return !fail;
    }
};
static void fallback() {
    FailingDevice device;
    std::vector<float> x{1, 2, 3}, y(3, -1);
    const std::vector<MemorySegment> segments{{x.data(), 1, 3}, {y.data(), 4, 3}};
    device.fail = true;
    check(!device.runStagedSegments(7, segments, {{1}}, {{4, 3}}) &&
              x == std::vector<float>({1, 2, 3}) && y == std::vector<float>(3, -1),
          "failed fallback committed partial memory");
    const int calls = device.calls;
    check(!device.runStagedSegments(7, segments, {{1}}, {{0, 1}}) && device.calls == calls,
          "download to unowned arena gap accepted");
    check(!device.runStagedSegments(7, {{x.data(), 1, 3}, {y.data(), 2, 3}}, {{1}}, {{4, 3}}),
          "overlapping segment offsets accepted");
    check(!device.runStagedSegments(7, {{nullptr, 1, 3}}, {{1}}, {{1, 3}}),
          "null owned allocation accepted");
    device.fail = false;
    check(device.runStagedSegments(7, segments, {{1}}, {{4, 3}}), "fallback result");
    check(x == std::vector<float>({1, 2, 3}) && y == std::vector<float>(3, 42),
          "fallback changed unrequested inputs");
    const auto before_x = x, before_y = y;
    check(device.runStagedSegments(7, segments, {{1}}, {}, false) && x == before_x && y == before_y,
          "explicit no-download committed host shadows");
    check(device.runStagedSegments(7, segments, {{1}}, {{7, 0}}) && x == before_x && y == before_y,
          "zero-length download reached device or committed shadows");
    std::cout
        << "STAGED_SEGMENTS_FALLBACK_OK atomic failure, ownership, alias and selective commit\n";
}
int main(int argc, char **argv) {
    try {
        mode("auto");
        fallback();
        const std::string backend = argc > 1 ? argv[1] : "VULKAN";
        if (backend == "--fallback")
            return 0;
#ifndef MIMIR_STAGED_FALLBACK_ONLY
        auto device = createDevice(backend, 0);
        if (!device) {
            std::cout << "SKIP " << backend << " unavailable\n";
            return 77;
        }
        bool fast = device->supportsStagedSegments();
        for (int n : {257, 4096, 1027, 257}) {
            std::vector<float> input(n), temporary(n, 0), result(n, -123), off;
            for (int i = 0; i < n; ++i)
                input[i] = float(i % 23) - 11.f;
            const size_t count = size_t(n), elements = 1 + 3 * count;
            const std::vector<MemorySegment> segments{{result.data(), 1 + count, count},
                                                      {input.data(), 1, count},
                                                      {temporary.data(), 1 + 2 * count, count}};
            const std::vector<std::vector<int>> commands{
                {34, 256, (n + 255) / 256, 1, 1 + 2 * n, n, 0, 0},
                {38, 256, (n + 255) / 256, 1 + 2 * n, 1 + n, n}};
            const std::vector<MemoryRange> ranges{{size_t(1 + n + 17), size_t(n - 34)}};
            auto verify = [&]() {
                for (int i = 0; i < n; ++i)
                    check(result[i] == (i >= 17 && i < n - 17 ? std::max(0.f, input[i]) : -123.f),
                          "selective staged output mismatch");
            };
            const auto before = device->batchStatistics();
            mode("auto");
            check(device->runStagedSegments(elements, segments, commands, ranges),
                  "auto shared batch failed");
            verify();
            const auto after = device->batchStatistics();
            if (fast)
                check(after.staged_segment_batches == before.staged_segment_batches + 1 &&
                          after.host_arena_bytes_avoided > before.host_arena_bytes_avoided &&
                          after.host_copy_bytes_avoided > before.host_copy_bytes_avoided,
                      "direct mapped path was not measured");
            off = result;
            std::fill(result.begin(), result.end(), -123.f);
            mode("off");
            check(!device->supportsStagedSegments(), "opt-out ignored");
            check(device->runStagedSegments(elements, segments, commands, ranges),
                  "off fallback batch failed");
            verify();
            check(!std::memcmp(off.data(), result.data(), count * sizeof(float)),
                  "auto/off numerical mismatch");
            const auto preserved = result;
            mode("auto");
            check(device->runStagedSegments(elements, segments, commands, {}, false) &&
                      result == preserved,
                  "no-download batch committed output");
            for (const char *setting : {"auto", "off"}) {
                mode(setting);
                check(device->runStagedSegments(elements, segments, commands, {{elements, 0}}) &&
                          result == preserved,
                      "zero-length download failed or committed output");
            }
            mode("auto");
            check(!device->runStagedSegments(elements, segments, commands, {{elements + 1, 1}}) &&
                      result == preserved,
                  "invalid range modified caller buffer");
            check(device->runStagedSegments(elements, segments, commands, ranges),
                  "recovery after bad range failed");
            verify();
        }
        const auto stats = device->batchStatistics();
        std::cout << "STAGED_SEGMENTS_OK backend=" << backend << " direct=" << fast
                  << " batches=" << stats.staged_segment_batches
                  << " arena_bytes_avoided=" << stats.host_arena_bytes_avoided
                  << " host_copy_bytes_avoided=" << stats.host_copy_bytes_avoided
                  << " exact auto/off, growth/shrink, selective downloads and recovery\n";
#endif
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
