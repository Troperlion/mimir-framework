#pragma once
#include "ComponentUsage.hpp"
#include <map>
#include <string>
#include <vector>
namespace MimirViz {
inline std::map<std::string, double> componentDetailMetrics(const ComponentUsages &details) {
    std::map<std::string, double> result;
    for (const auto &[path, value] : details) {
        const auto key = "component_usage_detail/" + path + "/";
        result[key + "forward_ms"] = value.forward_ms;
        result[key + "backward_ms"] = value.backward_ms;
        result[key + "weights_bytes"] = value.weights_bytes;
        result[key + "buffers_bytes"] = value.buffers_bytes;
    }
    return result;
}
inline ComponentUsages componentDetails(const std::map<std::string, double> &metrics) {
    std::map<std::string, double> converted;
    const std::string prefix = "component_usage_detail/";
    for (const auto &[key, value] : metrics)
        if (key.rfind(prefix, 0) == 0)
            converted["component_usage/" + key.substr(prefix.size())] = value;
    return componentUsages(converted);
}
struct UsageTreeNode {
    std::string id, label;
    ComponentUsage usage;
    std::map<std::string, UsageTreeNode> children;
    bool owns_metrics = false;
};
// Aggregate leaves only. Root totals remain authoritative, never added twice.
inline std::map<std::string, UsageTreeNode> componentUsageTree(const ComponentUsages &roots,
                                                               const ComponentUsages &details) {
    std::map<std::string, UsageTreeNode> trees;
    for (const auto &[root, usage] : roots)
        trees[root] = {root, root, usage, {}};
    for (const auto &[path, usage] : details) {
        std::string owner;
        for (const auto &[root, _] : roots)
            if (root.size() > owner.size() && path.rfind(root + "/", 0) == 0)
                owner = root;
        if (owner.empty())
            continue;
        auto *node = &trees.at(owner);
        size_t start = owner.size() + 1;
        while (start < path.size()) {
            auto end = path.find('/', start);
            auto label = path.substr(start, end == std::string::npos ? end : end - start);
            if (!label.empty()) {
                auto &child = node->children[label];
                child.label = label;
                child.id = node->id + "/" + label;
                child.usage.add(usage);
                node = &child;
            }
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
        node->owns_metrics = true;
    }
    return trees;
}
// Skip common wrapper namespaces (e.g. lumen/text/causal/causal_lm).
inline const UsageTreeNode &componentTreeBranch(const UsageTreeNode &root) {
    const auto *node = &root;
    while (node->children.size() == 1 && !node->children.begin()->second.owns_metrics &&
           !node->children.begin()->second.children.empty())
        node = &node->children.begin()->second;
    return *node;
}
} // namespace MimirViz
