#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <string>

namespace MimirViz {
struct ComponentUsage {
    double forward_ms = 0, backward_ms = 0, weights_bytes = 0, buffers_bytes = 0;
    double timeMs() const { return forward_ms + backward_ms; }
    double memoryBytes() const { return weights_bytes + buffers_bytes; }
    void add(const ComponentUsage &other) {
        forward_ms += other.forward_ms;
        backward_ms += other.backward_ms;
        weights_bytes += other.weights_bytes;
        buffers_bytes += other.buffers_bytes;
    }
};
using ComponentUsages = std::map<std::string, ComponentUsage>;
inline std::map<std::string, double> componentUsageMetrics(const ComponentUsages &usages) {
    std::map<std::string, double> result;
    for (const auto &[name, value] : usages) {
        const auto prefix = "component_usage/" + name + "/";
        result[prefix + "forward_ms"] = value.forward_ms;
        result[prefix + "backward_ms"] = value.backward_ms;
        result[prefix + "weights_bytes"] = value.weights_bytes;
        result[prefix + "buffers_bytes"] = value.buffers_bytes;
    }
    return result;
}
inline ComponentUsages componentUsages(const std::map<std::string, double> &metrics) {
    ComponentUsages result;
    const std::string prefix = "component_usage/";
    for (const auto &[key, raw] : metrics) {
        if (key.rfind(prefix, 0) != 0)
            continue;
        const auto slash = key.rfind('/');
        if (slash <= prefix.size())
            continue;
        const double value = std::isfinite(raw) ? std::max(0., raw) : 0.;
        auto &row = result[key.substr(prefix.size(), slash - prefix.size())];
        const auto field = key.substr(slash + 1);
        if (field == "forward_ms")
            row.forward_ms = value;
        else if (field == "backward_ms")
            row.backward_ms = value;
        else if (field == "weights_bytes")
            row.weights_bytes = value;
        else if (field == "buffers_bytes")
            row.buffers_bytes = value;
    }
    return result;
}
inline double usageFraction(double value, double total) {
    return total > 0 && std::isfinite(value) && std::isfinite(total)
               ? std::clamp(value / total, 0., 1.)
               : 0.;
}
}
