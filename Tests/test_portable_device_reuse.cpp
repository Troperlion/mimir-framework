#include "runtimes/portable/PortableDevice.hpp"
#include "runtimes/GpuPointwiseFusion.hpp"
#include "runtimes/portable/PointwiseFusionIds.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "VULKAN";
        auto device = PortableStaging::createDevice(backend, 0);
        if (!device)
            return 77;
        auto require = [](bool value) {
            if (!value)
                throw std::runtime_error("portable descriptor/transfer reuse failed");
        };
        if (argc > 2 && std::string(argv[2]) == "--streaming") {
            std::vector<Layer> layers;
            layers.emplace_back("relu", "ReLU", 0);
            layers.emplace_back("silu", "SiLU", 0);
            std::vector<const Layer *> chain{&layers[0], &layers[1]};
            std::vector<float> input(1031), gradient(input.size(), .125f);
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = float(int(i % 19) - 9) * .125f;
            auto same = [&](const std::vector<float> &a, const std::vector<float> &b) {
                require(a.size() == b.size() &&
                        std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
            };
            auto streamed = PortableStaging::createDevice(backend, 0);
            require(bool(streamed));
            for (bool retain : {false, true}) {
                Mimir::GpuFusion::Program whole, tiled;
                require(whole.prepare(chain, input, retain));
                tiled = whole;
                auto args = std::vector<int>{
                    43,      256,          5,          whole.input, whole.operations, whole.output,
                    whole.n, whole.stages, int(retain)};
                setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "1073741824");
                require(device->runBatch(whole.memory, {args}));
                setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "512");
                require(streamed->allocationLimitBytes() <= 512 &&
                        streamed->runBatch(tiled.memory, {args}));
                same(whole.memory, tiled.memory);
            }
            std::vector<const std::vector<float> *> saved{&input, &input};
            Mimir::GpuFusion::Program whole, tiled;
            require(whole.prepare(chain, gradient, false, &saved));
            tiled = whole;
            auto args = std::vector<int>{
                44,           256,     5,           whole.input, whole.snapshots, whole.operations,
                whole.output, whole.n, whole.stages};
            setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "1073741824");
            require(device->run(whole.memory, args));
            setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "512");
            require(streamed->run(tiled.memory, args));
            same(whole.memory, tiled.memory);
            std::vector<float> unary(1 + 2 * input.size());
            std::copy(input.begin(), input.end(), unary.begin() + 1);
            auto expected = unary;
            args = {34, 256, 5, 1, int(1 + input.size()), int(input.size()), 0, 0};
            setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "1073741824");
            require(device->run(expected, args));
            setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "512");
            require(streamed->run(unary, args));
            same(unary, expected);
            const int n = int(input.size());
            const std::vector<std::vector<int>> independent{
                {33, 256, 5, 1, n},
                {35, 256, 5, 1, 1 + n, 1 + 2 * n, n, 2},
                {36, 256, 5, 1, 1 + n, 1 + 2 * n, n, 0, 0},
                {37, 256, 5, 1, 1 + n, 1 + 2 * n, 1 + 3 * n, 1 + 4 * n, n, 2},
                {38, 256, 5, 1, 1 + n, n}};
            for (const auto &command : independent) {
                std::vector<float> reference(1 + 5 * input.size());
                for (size_t i = 0; i < reference.size(); ++i)
                    reference[i] = float(int(i % 17) - 8) * .125f;
                auto tiled_memory = reference;
                setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "1073741824");
                require(device->run(reference, command));
                setTestEnvironment("MIMIR_GPU_MAX_ALLOCATION_BYTES", "512");
                require(streamed->run(tiled_memory, command));
                same(reference, tiled_memory);
            }
            require(streamed->batchStatistics().submissions > 4);
            std::cout
                << backend
                << "_TENSOR_STREAMING_EXACT_OK limit=512 forward/backward retained/final unary/binary/copy/zero\n";
            return 0;
        }
        for (int count : {257, 4096, 1027, 257}) {
            std::vector<float> memory(1 + 2 * count);
            std::vector<int> args{34, 256, (count + 255) / 256, 1, 1 + count, count, 0, 0};
            auto reset = [&] {
                for (int i = 0; i < count; ++i)
                    memory[1 + i] = float((i + count) % 19) - 9.f;
                std::fill(memory.begin() + 1 + count, memory.end(), -123.f);
            };
            auto check = [&] {
                for (int i = 0; i < count; ++i)
                    require(memory[1 + count + i] == std::max(0.f, memory[1 + i]));
            };
            reset();
            require(device->run(memory, args));
            check();
            reset();
            require(device->runBatch(memory, {args}, {{size_t(1 + count), size_t(count)}}));
            check();
            auto reverse = args;
            std::swap(reverse[3], reverse[4]);
            auto longer = args;
            longer.push_back(0);
            reset();
            require(device->runBatch(memory, {args, reverse, longer},
                                     {{size_t(1 + count), size_t(count)}}));
            check();
            reset();
            require(device->run(memory, args));
            check();
            reset();
            require(!device->runBatch(memory, {args}, {{memory.size() + 1, 1}}));
            reset();
            require(device->runBatch(memory, {args}, {{size_t(1 + count), size_t(count)}}));
            check();
        }
        std::cout
            << backend
            << "_DEVICE_REUSE_OK single/batch transitions, growth, shrinking, changed parameters and error recovery\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
