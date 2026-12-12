#include "runtimes/baremetal/StaticDrivers.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "Layers.hpp"
#include "Model.hpp"
#include <cstring>
#include <cassert>
#include <cstdio>
#include <cstdlib>
extern "C" unsigned static_fixture_initializations();
extern "C" unsigned static_fixture_shutdowns();
int main() {
    setenv("MIMIR_PLANNER_AUTOTUNE", "0", 1);
    for (const char *name : {"MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_OPENCL", "MIMIR_DISABLE_CUDA",
                             "MIMIR_DISABLE_ROCM", "MIMIR_STATIC_FIXTURE_FAIL"})
        unsetenv(name);
    auto &router = RuntimeRouter::instance();
    router.setActivators({}, {}, {}, {}, {});
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    const auto &registered = router.configuredRuntimes();
    assert(registered.size() == 4);
    AbstractRuntime *vulkan = Mimir::Baremetal::runtime(RuntimeKind::Vulkan);
    assert(vulkan && Mimir::Baremetal::available(RuntimeKind::Vulkan));
    assert(vulkan->config().backend == "VULKAN" && vulkan->config().linear_enabled);
    assert(static_fixture_initializations() == 1);
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(static_fixture_initializations() == 1); // Model's repeated null refresh is idempotent.
    assert(Mimir::Baremetal::runtime(RuntimeKind::CPU) == nullptr);
    Layer layer("fixture", "Identity", 0);
    std::vector<float> input{2, -3};
    std::vector<std::vector<float>> output;
    AbstractRuntime *selected = nullptr;
    assert(router.dispatchForwardLayer({&input}, output, layer, false, &selected));
    assert(selected == Mimir::Baremetal::runtime(RuntimeKind::ROCm));
    assert(output == std::vector<std::vector<float>>({{6, -9}}));
    assert(router.dispatchBackwardLayer({&input}, {&input}, output, layer, true, &selected));
    assert(output == std::vector<std::vector<float>>({{6, -9}}));
    // Explicit slots stay authoritative instead of being overwritten by the
    // corresponding archive factory.
    router.setRuntimes(vulkan, nullptr, nullptr, nullptr, nullptr);
    assert(router.configuredRuntimes().front() == vulkan);
    setenv("MIMIR_DISABLE_VULKAN", "1", 1);
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(!Mimir::Baremetal::available(RuntimeKind::Vulkan));
    assert(router.configuredRuntimes().size() == 3 && !vulkan->isInitialized());
    const auto old_count = static_fixture_initializations();
    unsetenv("MIMIR_DISABLE_VULKAN");
    setenv("MIMIR_VULKAN_DEVICE", "2", 1);
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(Mimir::Baremetal::available(RuntimeKind::Vulkan));
    assert(vulkan->config().device_index == 2 && static_fixture_initializations() == old_count + 1);
    setenv("MIMIR_VULKAN_LINEAR", "0", 1);
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(!vulkan->config().linear_enabled && static_fixture_initializations() == old_count + 2);
    setenv("MIMIR_STATIC_FIXTURE_FAIL", "1", 1);
    setenv("MIMIR_VULKAN_DEVICE", "3", 1);
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(!Mimir::Baremetal::available(RuntimeKind::Vulkan) && !vulkan->isInitialized());
    assert(static_fixture_shutdowns() >= 3);
    unsetenv("MIMIR_STATIC_FIXTURE_FAIL");
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(Mimir::Baremetal::available(RuntimeKind::Vulkan));
    // Compile and call the current Model.cpp, not an archived older Model:
    // actual Model initialization callbacks retain the static providers when
    // refresh_runtime_router_bindings supplies null OS-engine pointers.
    Model::setFrameworkLogsSuppressed(true);
    Model model;
    assert(model.initializeComputeEngine() && model.hasVulkanCompute());
    assert(model.initializeOpenCLComputeEngine() && model.hasOpenCLCompute());
    assert(model.initializeCudaComputeEngine() && model.hasCudaCompute());
    assert(model.initializeRocmComputeEngine() && model.hasRocmCompute());
    assert(model.initializeCpuComputeEngine() && model.hasCpuCompute());
    assert(router.configuredRuntimes().size() == 5);
    for (const char *name : {"MIMIR_DISABLE_VULKAN", "MIMIR_DISABLE_OPENCL", "MIMIR_DISABLE_CUDA",
                             "MIMIR_DISABLE_ROCM"})
        setenv(name, "1", 1);
    assert(!model.initializeComputeEngine() && !model.hasVulkanCompute());
    assert(!model.initializeOpenCLComputeEngine() && !model.hasOpenCLCompute());
    assert(!model.initializeCudaComputeEngine() && !model.hasCudaCompute());
    assert(!model.initializeRocmComputeEngine() && !model.hasRocmCompute());
    assert(router.configuredRuntimes().size() == 1 && model.hasCpuCompute());
    Layer relu("cpu-fallback", "ReLU", 0);
    selected = nullptr;
    assert(router.dispatchForwardLayer({&input}, output, relu, false, &selected));
    assert(selected && std::strcmp(selected->name(), "CPU") == 0);
    assert(output == std::vector<std::vector<float>>({{2, 0}}));
    // Re-enabling a provider through the real Model API restores availability
    // and leaves the initialized CPU fallback registered.
    unsetenv("MIMIR_DISABLE_VULKAN");
    assert(model.initializeComputeEngine() && model.hasVulkanCompute());
    assert(router.configuredRuntimes().size() == 2 && model.hasCpuCompute());
    router.setActivators({}, {}, {}, {}, {});
    std::puts(
        "MIMIR_STATIC_DRIVER_MODEL_OK constructor initialization availability disable cpu_fallback reenable");
    std::puts(
        "MIMIR_STATIC_DRIVER_BRIDGE_OK archive_registration selected_runtime dispatch env_disable device_reinit failure_recovery");
}
