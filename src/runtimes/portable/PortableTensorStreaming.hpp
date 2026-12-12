#pragma once
#include "PortableDevice.hpp"
#include "PortableWorkBudget.hpp"
#include <climits>

namespace PortableStaging {
// Only kernels with independent element ownership may use this path. Reductions,
// random-index kernels, convolution and matrix products retain their own routes.
inline bool runStreamedTensor(Device &device, std::vector<float> &memory,
                              const std::vector<int> &original, size_t limit) {
    if (original.empty() || original.size() > limit / sizeof(int))
        return false;
    std::vector<int> sources, targets;
    size_t count_index = 0, metadata_index = 0, metadata = 0, depth = 0;
    bool fusion = false, backward = false, retain = false;
    switch (original[0]) {
    case 33:
        if (original.size() < 5)
            return false;
        targets = {3};
        count_index = 4;
        break;
    case 34:
        if (original.size() < 8)
            return false;
        sources = {3};
        targets = {4};
        count_index = 5;
        break;
    case 35:
        if (original.size() < 8)
            return false;
        sources = {3, 4};
        targets = {5};
        count_index = 6;
        break;
    case 36:
        if (original.size() < 9)
            return false;
        sources = {3, 4};
        targets = {5};
        count_index = 6;
        break;
    case 37:
        if (original.size() < 10)
            return false;
        sources = {3, 4, 5};
        targets = {6, 7};
        count_index = 8;
        break;
    case 38:
        if (original.size() < 6)
            return false;
        sources = {3};
        targets = {4};
        count_index = 5;
        break;
    case 43:
    case 44:
        if (original.size() < 9)
            return false;
        fusion = true;
        backward = original[0] == 44;
        count_index = backward ? 7 : 6;
        if (original[backward ? 8 : 7] <= 0 ||
            size_t(original[backward ? 8 : 7]) >
                Mimir::Planning::ExecutionPolicy::Limits::portable_reduction_span)
            return false;
        depth = size_t(original[backward ? 8 : 7]);
        metadata = depth * 2;
        metadata_index = backward ? 5 : 4;
        retain = !backward && original[8] != 0;
        sources = {3};
        targets = {backward ? 6 : 5};
        break;
    default:
        return false;
    }
    if (original[count_index] < 0)
        return false;
    const size_t count = size_t(original[count_index]);
    if (depth && count > std::numeric_limits<size_t>::max() / depth)
        return false;
    const size_t input_rows = sources.size() + (backward ? depth : 0);
    const size_t output_rows = retain ? depth : targets.size(), rows = input_rows + output_rows;
    auto fits = [&](int offset, size_t n) {
        return offset >= 0 && size_t(offset) <= memory.size() &&
               n <= memory.size() - size_t(offset);
    };
    for (int field : sources)
        if (!fits(original[field], count))
            return false;
    for (int field : targets)
        if (!fits(original[field], retain ? depth * count : count))
            return false;
    if (fusion && !fits(original[metadata_index], metadata))
        return false;
    if (backward && !fits(original[4], depth * count))
        return false;
    // Partial overlap would introduce cross-window dependencies.
    auto overlaps = [&](int a, size_t an, int b, size_t bn) {
        return size_t(a) < size_t(b) + bn && size_t(b) < size_t(a) + an;
    };
    for (int dst : targets)
        for (int src : sources)
            if (original[dst] != original[src] &&
                overlaps(original[dst], output_rows * count, original[src], count))
                return false;
    if (fusion &&
        (overlaps(original[targets[0]], output_rows * count, original[metadata_index], metadata) ||
         (backward && overlaps(original[targets[0]], count, original[4], depth * count))))
        return false;
    if (targets.size() > 1 && overlaps(original[targets[0]], count, original[targets[1]], count))
        return false;
    if (!count)
        return true;
    const size_t elements =
        std::min({limit / sizeof(float), size_t(INT_MAX),
                  size_t(Mimir::Planning::ExecutionPolicy::Limits::portable_parallel_elements)});
    if (elements <= 1 + metadata || !rows)
        return false;
    const size_t window =
        std::min({(elements - 1 - metadata) / rows,
                  size_t(Mimir::Planning::ExecutionPolicy::Limits::portable_parallel_invocations),
                  size_t(Mimir::Planning::ExecutionPolicy::Limits::portable_parallel_work /
                         std::max(size_t(1), depth))});
    if (!window)
        return false;
    std::vector<float> tile;
    for (size_t offset = 0; offset < count;) {
        const size_t n = std::min(window, count - offset);
        tile.assign(1 + metadata + rows * n, 0.f);
        auto args = original;
        size_t cursor = 1;
        for (int field : sources) {
            std::copy_n(memory.data() + original[field] + offset, n, tile.data() + cursor);
            args[field] = int(cursor);
            cursor += n;
        }
        if (backward) {
            args[4] = int(cursor);
            for (size_t j = 0; j < depth; ++j)
                std::copy_n(memory.data() + original[4] + j * count + offset, n,
                            tile.data() + cursor + j * n);
            cursor += depth * n;
        }
        if (fusion) {
            std::copy_n(memory.data() + original[metadata_index], metadata, tile.data() + cursor);
            args[metadata_index] = int(cursor);
            cursor += metadata;
        }
        const size_t output = cursor;
        for (int field : targets) {
            args[field] = int(cursor);
            cursor += n;
        }
        args[count_index] = int(n);
        args[1] = 256;
        args[2] = int((n + 255) / 256);
        if (!parallelDispatchFits(tile.size(), args) || !device.run(tile, args))
            return false;
        device.noteStreamedChunk(tile.size() * sizeof(float));
        if (retain) {
            for (size_t j = 0; j < depth; ++j)
                std::copy_n(tile.data() + output + j * n, n,
                            memory.data() + original[targets[0]] + j * count + offset);
        } else
            for (size_t j = 0; j < targets.size(); ++j)
                std::copy_n(tile.data() + output + j * n, n,
                            memory.data() + original[targets[j]] + offset);
        offset += n;
    }
    return true;
}
}
