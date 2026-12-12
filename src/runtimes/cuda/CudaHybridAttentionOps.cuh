#pragma once
#include "runtimes/HybridAttentionGpu.hpp"
#if defined(__HIPCC__) || defined(__CUDACC__)
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include "HybridAttentionKernels.cuh"
#include <string_view>
namespace RuntimeHybridGpu {
#if defined(__HIPCC__)
#define MIMIR_HYBRID_DRIVER HipDriver
#else
#define MIMIR_HYBRID_DRIVER CudaDriver
#endif
struct MIMIR_HYBRID_DRIVER {
    bool ok = true;
    explicit MIMIR_HYBRID_DRIVER(int index = 0) {
#if defined(__HIPCC__)
        ok = hipSetDevice(index) == hipSuccess;
#else
        ok = cudaSetDevice(index) == cudaSuccess;
#endif
    }
    struct Buffer {
        float *ptr = nullptr;
        Buffer() = default;
        Buffer(const Buffer &) = delete;
        Buffer &operator=(const Buffer &) = delete;
#if defined(__HIPCC__)
        ~Buffer() {
            if (ptr)
                (void)hipFree(ptr);
        }
        bool alloc(size_t n) { return n && hipMalloc(&ptr, n * sizeof(float)) == hipSuccess; }
        bool upload(const float *p, size_t n) {
            return hipMemcpy(ptr, p, n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
        }
#else
        ~Buffer() {
            if (ptr)
                (void)cudaFree(ptr);
        }
        bool alloc(size_t n) { return n && cudaMalloc(&ptr, n * sizeof(float)) == cudaSuccess; }
        bool upload(const float *p, size_t n) {
            return cudaMemcpy(ptr, p, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        }
#endif
    };
    template <class... Args> void launch(const char *name, int count, Args... args) {
        if (!ok)
            return;
        const void *kernel = nullptr;
#define HY_KERNEL(n)                                                                               \
    if (std::string_view(name) == #n)                                                              \
        kernel = reinterpret_cast<const void *>(MimirHybridKernels::n);
#include "HybridAttentionKernelList.inc"
#undef HY_KERNEL
        if (!kernel || count <= 0) {
            ok = false;
            return;
        }
        void *values[] = {static_cast<void *>(&args)...};
#if defined(__HIPCC__)
        ok = hipLaunchKernel(kernel, dim3(1 + (count - 1) / 256), dim3(256), values, 0, nullptr) ==
             hipSuccess;
#else
        ok = cudaLaunchKernel(kernel, dim3(1 + (count - 1) / 256), dim3(256), values, 0, nullptr) ==
             cudaSuccess;
#endif
    }
    bool finished() {
#if defined(__HIPCC__)
        return ok && hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess;
#else
        return ok && cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
#endif
    }
    bool download(float *src, float *dest, size_t n) {
#if defined(__HIPCC__)
        return hipMemcpy(dest, src, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
#else
        return cudaMemcpy(dest, src, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
#endif
    }
};
#undef MIMIR_HYBRID_DRIVER
}
#endif
