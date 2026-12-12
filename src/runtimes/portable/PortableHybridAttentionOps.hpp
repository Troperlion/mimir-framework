#pragma once
#include "PortableNativeOps.hpp"
#include "runtimes/HybridAttentionGpu.hpp"
namespace RuntimeHybridGpu {
struct PortableDriver {
    using Buffer = PortableNativeOps::Buffer;
    template <class... Args> void launch(const char *name, int count, Args... args) {
        PortableStaging::launch(name, 1 + (count - 1) / 256, 256, args...);
    }
    bool finished() { return PortableNativeOps::finished(); }
    bool download(float *src, float *dest, size_t n) {
        return PortableStaging::cudaMemcpy(dest, src, n * sizeof(float),
                                           PortableStaging::cudaMemcpyDeviceToHost) ==
               PortableStaging::cudaSuccess;
    }
};
}
