# Static native GPU providers

> **Publication status:** this document specifies the locally implemented provider bridge. Its new source/header files and CMake integration are not included in this documentation-only publication.

The firmware may link developer-provided GPU runtimes as static archives.
This path implements the framework's `AbstractRuntime` interface directly;
it does not load an OS Vulkan/OpenCL/CUDA/ROCm library or emulate a GPU with CPU
arithmetic. The normal OS backends remain unchanged.

Each selected API requires this corresponding factory symbol:

| API | Factory exported by the archive | CMake archive list |
| --- | --- | --- |
| Vulkan | `extern "C" AbstractRuntime *mimir_baremetal_vulkan_runtime_v1()` | `MIMIR_BAREMETAL_DRIVER_VULKAN_LIBRARIES` |
| OpenCL | `extern "C" AbstractRuntime *mimir_baremetal_opencl_runtime_v1()` | `MIMIR_BAREMETAL_DRIVER_OPENCL_LIBRARIES` |
| CUDA | `extern "C" AbstractRuntime *mimir_baremetal_cuda_runtime_v1()` | `MIMIR_BAREMETAL_DRIVER_CUDA_LIBRARIES` |
| ROCm | `extern "C" AbstractRuntime *mimir_baremetal_rocm_runtime_v1()` | `MIMIR_BAREMETAL_DRIVER_ROCM_LIBRARIES` |

Include `StaticDrivers.hpp` (`src/runtimes/baremetal/StaticDrivers.hpp`, source locale non publiée) when building the provider.
The factory returns a process-lifetime object owned by the archive. Mímir calls
its `initialize`, `shutdown`, capability and execution methods, but never
deletes it. Initialization must copy the supplied configuration into
`config_`, detect the actual device and return false if the hardware or required
services are unavailable. A missing factory causes a link error. A null result
or failed initialization leaves that API unavailable and allows normal fallback.

The factory's symbol has C linkage; the returned C++ interface is **not a stable
cross-version binary ABI**. Build with the same Mímir checkout, target compiler,
C++17 standard library ABI and CPU architecture as the payload. Provide static
dependencies as additional absolute `.a` entries in linker order; archives for
the build host are not interchangeable with target archives.

For example, the firmware builder supplies the equivalent of:

```sh
cmake -S . -B build-driver \
  -DMIMIR_VIZ_BACKEND=NONE -DENABLE_SFML=OFF \
  -DBUILD_MIMIR_STATIC=ON -DMIMIR_BUILD_CLI=ON \
  -DENABLE_VULKAN=OFF -DENABLE_OPENCL=OFF -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF \
  '-DMIMIR_BAREMETAL_DRIVER_VULKAN_LIBRARIES=/absolute/libgpu-runtime.a;/absolute/libgpu-device.a'
```

The provider is linked only to `mimir_core_static`, used by Mímir firmware and
the static Arcade payload. It does not change `mimir_core` or turn on the OS SDK
source branches. `RuntimeRouter::setRuntimes` fills only empty GPU slots with
providers, preserving explicitly supplied runtimes and normal priority.
`Model::has*Compute` and the initialization callbacks use actual provider state.
The normal `MIMIR_DISABLE_<API>`, `MIMIR_<API>_DEVICE` and per-operation runtime
configuration still apply. Changed configuration reinitializes the provider and
rebuilds router metadata; repeated unchanged registration does not reinitialize.

An arbitrary static `libvulkan.a`, `libOpenCL.a`, `libcudart.a` or `libamdhip64.a`
is not sufficient on its own. The provider must implement the device runtime
and all hardware/firmware services it needs. In particular, the PC payload runs
at CPL3; it cannot execute privileged I/O instructions. Its current identity
mapping covers only the first 4 GiB. Providers must respect the BSP's actual
MMIO/DMA and system-call interfaces instead of assuming Linux `/dev` or DRM.

`Mimir::Baremetal::Services::pciRead32` and `pciWrite32` in the same header
call the PC BSP's validated PCI services (syscalls `0x4d30` and `0x4d31`).
Configuration reads accept any bus/device/function. Configuration writes are
restricted to display/processing-accelerator class devices: command register
offset `0x04` may change only memory-space and bus-master enable bits, while
offsets from `0x40` allow vendor configuration. Status write-one-to-clear bits
are preserved by not echoing them back. BAR relocation, bridge configuration
and raw I/O access are forbidden. Services return negative errno on refusal;
an absent device reads as `0xffffffff`. These services are not a Linux PCI API
and do not implement MMIO mappings above 4 GiB, interrupts or a DMA allocator.

`firmware/tests/test_static_drivers.py` verifies archive linking, actual routed
provider selection, dispatch, failure recovery and runtime configuration using
an explicitly labelled host-arithmetic test fixture. It does not validate any
physical GPU, driver or numerical backend implementation.
