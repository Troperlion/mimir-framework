#include "CpuHardware.hpp"
#include "CpuMemory.hpp"
#include "CpuLowPrecision.hpp"
#include "CpuInt4.hpp"
#include "SimdDispatch.hpp"
#include "Sha256Acceleration.hpp"
#include "Planning/CpuTopology.hpp"
#include "include/json.hpp"
#include <iostream>
#include <filesystem>
#ifdef ENABLE_VULKAN
#include <vulkan/vulkan.h>
#endif
#ifdef ENABLE_OPENCL
#include <CL/cl.h>
#endif
using json = nlohmann::json;
static std::string policy(const char *key, const char *fallback) {
    const auto *p = std::getenv(key);
    return p && *p ? p : fallback;
}
static json lowPrecision(RuntimeCpuLowPrecision::Kind kind, size_t m = 16, size_t n = 16,
                         size_t k = 64) {
    try {
        const char *selected = RuntimeCpuLowPrecision::selectedBackend(kind, m, n, k);
        return {{"backend", selected},
                {"available", true},
                {"hardware_accelerated", std::string(selected) != "scalar"}};
    } catch (const std::exception &e) {
        return {{"backend", nullptr}, {"available", false}, {"reason", e.what()}};
    }
}
static json int4() {
    try {
        const char *selected = RuntimeCpuInt4::selectedBackend();
        return {{"backend", selected},
                {"available", true},
                {"hardware_accelerated", std::string(selected) != "scalar"},
                {"explicit_packed_weights_required", true}};
    } catch (const std::exception &e) {
        return {{"backend", nullptr}, {"available", false}, {"reason", e.what()}};
    }
}
static json devices() {
    json out = json::array();
#ifdef ENABLE_VULKAN
    VkInstance instance = VK_NULL_HANDLE;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    if (vkCreateInstance(&info, nullptr, &instance) == VK_SUCCESS) {
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS) {
            std::vector<VkPhysicalDevice> devices(count);
            if (vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS)
                for (auto d : devices) {
                    VkPhysicalDeviceProperties p{};
                    vkGetPhysicalDeviceProperties(d, &p);
                    uint32_t n = 0;
                    vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr);
                    std::vector<VkExtensionProperties> ext(n);
                    vkEnumerateDeviceExtensionProperties(d, nullptr, &n, ext.data());
                    bool coop = false;
                    for (auto &e : ext)
                        if (std::string(e.extensionName) == "VK_KHR_cooperative_matrix")
                            coop = true;
                    out.push_back(
                        {{"api", "VULKAN"},
                         {"name", p.deviceName},
                         {"physical_gpu", (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                                           p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)},
                         {"uma", p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU},
                         {"device_type", int(p.deviceType)},
                         {"cooperative_matrix_extension", coop},
                         {"cooperative_matrix_kernel_compiled", false},
                         {"generic_fp32_kernels_compiled", true}});
                }
        }
        vkDestroyInstance(instance, nullptr);
    }
#endif
#ifdef ENABLE_OPENCL
    cl_uint count = 0;
    if (clGetPlatformIDs(0, nullptr, &count) == CL_SUCCESS) {
        std::vector<cl_platform_id> platforms(count);
        clGetPlatformIDs(count, platforms.data(), nullptr);
        for (auto platform : platforms) {
            cl_uint n = 0;
            if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &n) != CL_SUCCESS)
                continue;
            std::vector<cl_device_id> ds(n);
            clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, n, ds.data(), nullptr);
            for (auto d : ds) {
                char name[512] = {};
                cl_device_type type = 0;
                cl_bool unified = 0;
                clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(name), name, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
                clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified,
                                nullptr);
                size_t size = 0;
                clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, nullptr, &size);
                std::string extensions(size, '\0');
                if (size)
                    clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, size, extensions.data(), nullptr);
                out.push_back({{"api", "OPENCL"},
                               {"name", name},
                               {"physical_gpu", bool(type & CL_DEVICE_TYPE_GPU)},
                               {"uma", bool(unified)},
                               {"intel_matrix_extension",
                                extensions.find("cl_intel_subgroup_matrix_multiply_accumulate") !=
                                    std::string::npos},
                               {"intel_matrix_kernel_compiled", false},
                               {"generic_fp32_kernels_compiled", true}});
            }
        }
    }
#endif
    return out;
}
int main(int argc, char **argv) {
    try {
        bool queryDevices = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--devices")
                queryDevices = true;
            else if (a != "--json") {
                std::cerr << "Usage: mimir_cpu_info [--json] [--devices]\n";
                return 2;
            }
        }
        Mimir::CpuMemory::validatePolicies();
        const auto &f = Mimir::CpuHardware::capabilities();
        const auto &s = RuntimeSimd::features();
        const auto topology = Mimir::Planning::CpuTopology::discover();
        json report = {{"vendor", f.vendor},
                       {"cpu", f.brand},
                       {"logical_cpus", topology.cpus.size()},
                       {"physical_cores", topology.physical_cores},
                       {"physical_first", topology.physical_first},
                       {"cache_core_counts", topology.cache_core_counts},
                       {"isa", RuntimeSimd::isaName(RuntimeSimd::selectedIsa())},
                       {"xcr0", f.xcr0},
                       {"hardware",
                        {{"avx2", s.avx2},
                         {"fma", s.fma},
                         {"f16c", s.f16c},
                         {"avx512", s.avx512f},
                         {"sha", f.sha},
                         {"clzero", f.clzero},
                         {"avx_vnni", f.avx_vnni},
                         {"avx512_vnni", f.avx512_vnni},
                         {"avx512_bf16", f.avx512_bf16},
                         {"avx512_fp16", f.avx512_fp16},
                         {"amx_tile", f.amx_tile},
                         {"amx_int8", f.amx_int8},
                         {"amx_bf16", f.amx_bf16},
                         {"amx_fp16", f.amx_fp16},
                         {"amx_os_supported", f.amx_os_supported},
                         {"ibs", f.ibs},
                         {"rdpru", f.rdpru},
                         {"waitpkg", f.waitpkg},
                         {"cldemote", f.cldemote}}},
                       {"selected",
                        {{"sha256", Mimir::Sha256Acceleration::selectedBackend()},
                         {"zero", policy("MIMIR_CPU_ZERO", "auto") == "clzero" ? "clzero" : "libc"},
                         {"hugepages", policy("MIMIR_CPU_HUGEPAGES", "auto")},
                         {"int8", lowPrecision(RuntimeCpuLowPrecision::Kind::Int8)},
                         {"bf16", lowPrecision(RuntimeCpuLowPrecision::Kind::BF16)},
                         {"f16", lowPrecision(RuntimeCpuLowPrecision::Kind::F16)}}},
                       {"worker_candidates", Mimir::Planning::CpuTopology::workerCounts(
                                                 topology, int(topology.cpus.size()))},
                       {"npu_nodes_exposed", std::filesystem::exists("/dev/accel")},
                       {"npu_backend_available", false},
                       {"future_ace_backend_available", false},
                       {"notes",
                        {"Hardware support alone is not a kernel execution claim",
                         "FP16 storage/F16C conversion is distinct from native FP16 matrix MAC",
                         "THP is per-allocation advice, not a guarantee of huge-page backing",
                         "Unimplemented device matrix/NPU adapters never become native routes"}}};
        if (queryDevices)
            report["devices"] = devices();
        report["selected_probe_shape"] = {{"m", 16}, {"n", 16}, {"k", 64}};
        report["selected"]["int4"] = int4();
        report["packed_gemv"] = {
            {"shape", {{"m", 1}, {"n", 31005}, {"k", 256}}},
            {"bf16", lowPrecision(RuntimeCpuLowPrecision::Kind::BF16, 1, 31005, 256)},
            {"f16", lowPrecision(RuntimeCpuLowPrecision::Kind::F16, 1, 31005, 256)}};
        report["notes"].push_back(
            "Scalar low-precision selection uses the existing packed FP32 SIMD AMP fallback, not a scalar whole-CPU mode");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
