#include "runtimes/baremetal/StaticDrivers.hpp"
#include <mutex>

namespace Mimir::Baremetal {
namespace {
using Factory = AbstractRuntime *(*)();
struct Provider {
    const char *name;
    Factory factory;
    AbstractRuntime *object = nullptr;
    RuntimeConfig last{};
    bool configured = false;
};
Provider *provider(RuntimeKind kind) {
    switch (kind) {
#ifdef MIMIR_BAREMETAL_STATIC_VULKAN
    case RuntimeKind::Vulkan: {
        static Provider entry{"VULKAN", mimir_baremetal_vulkan_runtime_v1};
        return &entry;
    }
#endif
#ifdef MIMIR_BAREMETAL_STATIC_OPENCL
    case RuntimeKind::OpenCL: {
        static Provider entry{"OPENCL", mimir_baremetal_opencl_runtime_v1};
        return &entry;
    }
#endif
#ifdef MIMIR_BAREMETAL_STATIC_CUDA
    case RuntimeKind::CUDA: {
        static Provider entry{"CUDA", mimir_baremetal_cuda_runtime_v1};
        return &entry;
    }
#endif
#ifdef MIMIR_BAREMETAL_STATIC_ROCM
    case RuntimeKind::ROCm: {
        static Provider entry{"ROCM", mimir_baremetal_rocm_runtime_v1};
        return &entry;
    }
#endif
    default:
        return nullptr;
    }
}
std::mutex &guard() {
    static std::mutex lock;
    return lock;
}
bool same_configuration(const RuntimeConfig &a, const RuntimeConfig &b) {
    return a.backend == b.backend && a.disabled == b.disabled && a.verbose == b.verbose &&
           a.linear_enabled == b.linear_enabled && a.linear_min_ops == b.linear_min_ops &&
           a.conv_enabled == b.conv_enabled && a.conv_min_ops == b.conv_min_ops &&
           a.norm_enabled == b.norm_enabled && a.norm_min_elements == b.norm_min_elements &&
           a.attention_enabled == b.attention_enabled &&
           a.attention_min_ops == b.attention_min_ops && a.device_index == b.device_index;
}
RuntimeConfig configuration(const char *backend) {
    RuntimeConfig cfg = RuntimeConfig::fromEnv(backend);
    // Match Model's normal native GPU defaults while preserving every explicit
    // environment switch, including the MIMIR_DISABLE_<API> kill switch.
    auto enable_default = [&](const char *suffix, bool &value) {
        const std::string name = std::string("MIMIR_") + backend + suffix;
        const char *configured = std::getenv(name.c_str());
        if (!configured || !*configured)
            value = true;
    };
    enable_default("_LINEAR", cfg.linear_enabled);
    enable_default("_CONV", cfg.conv_enabled);
    enable_default("_NORM", cfg.norm_enabled);
    enable_default("_ATTENTION", cfg.attention_enabled);
    return cfg;
}
}
AbstractRuntime *runtime(RuntimeKind kind) {
    std::lock_guard<std::mutex> lock(guard());
    Provider *entry = provider(kind);
    if (!entry)
        return nullptr;
    const RuntimeConfig cfg = configuration(entry->name);
    try {
        if (!entry->object && !cfg.disabled)
            entry->object = entry->factory();
        if (!entry->object)
            return nullptr;
        if (cfg.disabled) {
            if (entry->object->isInitialized())
                entry->object->shutdown();
            entry->configured = false;
            return nullptr;
        }
        if (!entry->configured || !entry->object->isInitialized() ||
            !same_configuration(entry->last, cfg)) {
            if (entry->object->isInitialized())
                entry->object->shutdown();
            entry->configured = entry->object->initialize(cfg) && entry->object->isInitialized() &&
                                !entry->object->config().disabled;
            if (!entry->configured) {
                entry->object->shutdown();
                return nullptr;
            }
            entry->last = cfg;
        }
        return entry->object;
    } catch (...) {
        entry->configured = false;
        return nullptr;
    }
}
bool available(RuntimeKind kind) {
    std::lock_guard<std::mutex> lock(guard());
    Provider *entry = provider(kind);
    return entry && entry->configured && entry->object && entry->object->isInitialized() &&
           !entry->object->config().disabled && !configuration(entry->name).disabled;
}
}
