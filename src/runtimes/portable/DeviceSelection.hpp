#pragma once
#include <cstddef>
#include <optional>
#include <vector>
namespace PortableStaging {
struct DeviceCandidate {
    bool physical_gpu = false, usable = true;
};
// Backend enumeration order may put a CPU software driver ahead of a GPU.
// Give every engine the same stable GPU-first index space. Unusable devices
// have no index; an explicit index never silently falls back to another one.
inline std::optional<size_t> selectDevice(const std::vector<DeviceCandidate> &devices, int index,
                                          bool require_physical_gpu = false) {
    if (index < 0)
        return std::nullopt;
    size_t position = 0;
    for (bool gpu : {true, false})
        for (size_t i = 0; i < devices.size(); ++i) {
            const auto &candidate = devices[i];
            if (!candidate.usable || candidate.physical_gpu != gpu)
                continue;
            if (position++ == static_cast<size_t>(index))
                return require_physical_gpu && !gpu ? std::nullopt : std::optional<size_t>(i);
        }
    return std::nullopt;
}
}
