#include "runtimes/ExactParameterCache.hpp"
#include "runtimes/cuda/CudaHybridAttentionOps.cuh"
#include "runtimes/GpuPointwiseFusion.hpp"
#include "runtimes/optimizers/OptimizerDispatch.hpp"
#include "../ops_sequence_constant.hpp"
#include "runtimes/cuda/CudaRuntime.hpp"

#include "runtimes/LayerOps.hpp"
#include "runtimes/GradientCommit.hpp"
#include "runtimes/cuda/CudaOperationGeometry.hpp"
#include "runtimes/cpu/RuntimeLayerDispatch.hpp"

#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "runtimes/PointwiseFusionKernels.cuh"
#endif
#include <cublas_v2.h>
#include "runtimes/cuda/CudaNativeOps.cuh"
#include "runtimes/optimizers/OptimizerCudaKernel.cuh"
#include "runtimes/losses/LossCudaKernel.cuh"
#include "runtimes/cuda/CudaTrainingOps.cuh"
#include "runtimes/cuda/CudaConvNDOps.cuh"
#include "runtimes/cuda/CudaAttentionOps.cuh"
#include "runtimes/cuda/CudaRecurrentOps.cuh"
#include "runtimes/cuda/CudaDetectionOps.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>
#include <mutex>
#include <array>
#include <vector>

struct CudaRuntime::Impl {
#ifdef ENABLE_CUDA
    cublasHandle_t handle = nullptr;

    struct DeviceBuf {
        void *ptr = nullptr;
        size_t bytes = 0;

        ~DeviceBuf() { reset(); }
        DeviceBuf() = default;
        DeviceBuf(const DeviceBuf &) = delete;
        DeviceBuf &operator=(const DeviceBuf &) = delete;

        void reset() {
            if (ptr) {
                cudaFree(ptr);
                ptr = nullptr;
                bytes = 0;
            }
        }

        bool alloc(size_t nbytes) {
            if (nbytes && ptr && nbytes <= bytes)
                return true;
            reset();
            if (nbytes == 0)
                return true;
            if (cudaMalloc(&ptr, nbytes) != cudaSuccess) {
                ptr = nullptr;
                bytes = 0;
                return false;
            }
            bytes = nbytes;
            return true;
        }

        bool copyFromHost(const void *src, size_t nbytes) {
            if (!ptr || nbytes > bytes)
                return false;
            return cudaMemcpy(ptr, src, nbytes, cudaMemcpyHostToDevice) == cudaSuccess;
        }

        // Blocking D2H completes preceding default-stream kernels and reports
        // execution errors; a separate device-wide barrier is redundant.
        bool copyToHost(void *dst, size_t nbytes) {
            if (!ptr || nbytes > bytes)
                return false;
            return cudaMemcpy(dst, ptr, nbytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    };

    struct CachedBuf {
        DeviceBuf buf;
        size_t count = 0;

        bool ensure(size_t n) {
            if (count == n && buf.ptr)
                return true;
            if (!buf.alloc(n * sizeof(float)))
                return false;
            count = n;
            return true;
        }
    };

    // Scratch is shared by Linear and elementwise calls, never by tensor identity:
    // parameters are uploaded every time, including external in-place updates.
    std::array<DeviceBuf, 6> linear_scratch;
    std::mutex linear_scratch_mutex;
    Mimir::GpuMemory::ExactParameterCache<DeviceBuf> parameter_cache;
    std::array<DeviceBuf, 2> training_scratch;
    std::mutex training_scratch_mutex;
    size_t ones_ready_count = 0;
    CachedBuf device_bias;
    CachedBuf device_ones;
    std::vector<float> host_ones;
#endif

    bool initialized = false;
};

#ifdef ENABLE_CUDA
enum class CudaUnaryOp : int {
    ReLU = 0,
    LeakyReLU = 1,
    Sigmoid = 2,
    Tanh = 3,
    SiLU = 4,
    GELU = 5,
    Softplus = 6,
    Mish = 7,
    HardSigmoid = 8,
    HardSwish = 9,
};

enum class CudaBinaryOp : int {
    Add = 0,
    Subtract = 1,
    Multiply = 2,
    Divide = 3,
};

__global__ static void cuda_unary_kernel(const float *in, float *out, int n, int op, float alpha) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;
    const float x = in[i];
    switch (op) {
    case static_cast<int>(CudaUnaryOp::ReLU):
        out[i] = x > 0.0f ? x : 0.0f;
        break;
    case static_cast<int>(CudaUnaryOp::LeakyReLU):
        out[i] = x > 0.0f ? x : alpha * x;
        break;
    case static_cast<int>(CudaUnaryOp::Sigmoid):
        out[i] = 1.0f / (1.0f + expf(-x));
        break;
    case static_cast<int>(CudaUnaryOp::Tanh):
        out[i] = tanhf(x);
        break;
    case static_cast<int>(CudaUnaryOp::SiLU): {
        const float s = 1.0f / (1.0f + expf(-x));
        out[i] = x * s;
        break;
    }
    case static_cast<int>(CudaUnaryOp::GELU): {
        const float c = 0.7978845608f;
        const float x3 = x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x3)));
        break;
    }
    case static_cast<int>(CudaUnaryOp::Softplus):
        out[i] = x > 20.0f ? x : log1pf(expf(x));
        break;
    case static_cast<int>(CudaUnaryOp::Mish): {
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        out[i] = x * tanhf(sp);
        break;
    }
    case static_cast<int>(CudaUnaryOp::HardSigmoid): {
        const float hs = (x + 3.0f) / 6.0f;
        out[i] = fminf(1.0f, fmaxf(0.0f, hs));
        break;
    }
    case static_cast<int>(CudaUnaryOp::HardSwish): {
        const float hs = fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
        out[i] = x * hs;
        break;
    }
    default:
        out[i] = x;
        break;
    }
}

__global__ static void cuda_binary_kernel(const float *a, const float *b, float *out, int n,
                                          int op) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;
    switch (op) {
    case static_cast<int>(CudaBinaryOp::Add):
        out[i] = a[i] + b[i];
        break;
    case static_cast<int>(CudaBinaryOp::Subtract):
        out[i] = a[i] - b[i];
        break;
    case static_cast<int>(CudaBinaryOp::Multiply):
        out[i] = a[i] * b[i];
        break;
    case static_cast<int>(CudaBinaryOp::Divide): {
        const float d = fabsf(b[i]) < 1e-8f ? (b[i] >= 0.f ? 1e-8f : -1e-8f) : b[i];
        out[i] = a[i] / d;
        break;
    }
    default:
        out[i] = a[i];
        break;
    }
}

template <class Scratch>
static bool cuda_run_unary(Scratch &scratch, std::mutex &mutex, const std::vector<float> &input,
                           std::vector<float> &output, CudaUnaryOp op, float alpha) {
    const int n = static_cast<int>(input.size());
    if (n <= 0)
        return false;

    std::lock_guard<std::mutex> lock(mutex);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (!scratch[0].alloc(bytes))
        return false;
    auto *d_in = static_cast<float *>(scratch[0].ptr);
    if (!scratch[1].alloc(bytes))
        return false;
    auto *d_out = static_cast<float *>(scratch[1].ptr);

    bool ok = true;
    if (cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;

    if (ok) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        cuda_unary_kernel<<<blocks, threads>>>(d_in, d_out, n, static_cast<int>(op), alpha);
        if (cudaGetLastError() != cudaSuccess)
            ok = false;
    }

    if (ok) {
        output.resize(static_cast<size_t>(n));
        if (cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
    }

    return ok;
}

template <class Scratch>
static bool cuda_run_binary(Scratch &scratch, std::mutex &mutex, const std::vector<float> &a,
                            const std::vector<float> &b, std::vector<float> &output,
                            CudaBinaryOp op) {
    const int n = static_cast<int>(a.size());
    if (n <= 0 || a.size() != b.size())
        return false;

    std::lock_guard<std::mutex> lock(mutex);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (!scratch[0].alloc(bytes))
        return false;
    auto *d_a = static_cast<float *>(scratch[0].ptr);
    if (!scratch[1].alloc(bytes))
        return false;
    auto *d_b = static_cast<float *>(scratch[1].ptr);
    if (!scratch[2].alloc(bytes))
        return false;
    auto *d_out = static_cast<float *>(scratch[2].ptr);

    bool ok = true;
    if (cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;
    if (ok && cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;

    if (ok) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        cuda_binary_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n, static_cast<int>(op));
        if (cudaGetLastError() != cudaSuccess)
            ok = false;
    }

    if (ok) {
        output.resize(static_cast<size_t>(n));
        if (cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
    }

    return ok;
}

__global__ static void cuda_unary_backward_kernel(const float *in, const float *grad_out,
                                                  float *grad_in, int n, int op, float alpha) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;

    const float x = in[i];
    const float go = grad_out[i];
    float d = 1.0f;

    switch (op) {
    case static_cast<int>(CudaUnaryOp::ReLU):
        d = x > 0.0f ? 1.0f : 0.0f;
        break;
    case static_cast<int>(CudaUnaryOp::LeakyReLU):
        d = x > 0.0f ? 1.0f : alpha;
        break;
    case static_cast<int>(CudaUnaryOp::Sigmoid): {
        const float s = 1.0f / (1.0f + expf(-x));
        d = s * (1.0f - s);
        break;
    }
    case static_cast<int>(CudaUnaryOp::Tanh): {
        const float t = tanhf(x);
        d = 1.0f - t * t;
        break;
    }
    case static_cast<int>(CudaUnaryOp::SiLU): {
        const float s = 1.0f / (1.0f + expf(-x));
        d = s + x * s * (1.0f - s);
        break;
    }
    case static_cast<int>(CudaUnaryOp::GELU): {
        const float c = 0.7978845608f;
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float u = c * (x + 0.044715f * x3);
        const float t = tanhf(u);
        // In the saturated FP32 tails the tanh derivative is exactly zero.
        // Avoid forming 0 * inf when x*x has overflowed for a finite input.
        if (t == 1.0f) {
            d = 1.0f;
            break;
        }
        if (t == -1.0f) {
            d = 0.0f;
            break;
        }
        const float sech2 = 1.0f - t * t;
        const float du = c * (1.0f + 0.134145f * x2);
        d = 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
        break;
    }
    case static_cast<int>(CudaUnaryOp::Softplus):
        d = 1.0f / (1.0f + expf(-x));
        break;
    case static_cast<int>(CudaUnaryOp::Mish): {
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float t = tanhf(sp);
        const float s = 1.0f / (1.0f + expf(-x));
        d = t + x * s * (1.0f - t * t);
        break;
    }
    case static_cast<int>(CudaUnaryOp::HardSigmoid):
        d = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
        break;
    case static_cast<int>(CudaUnaryOp::HardSwish):
        if (x <= -3.0f)
            d = 0.0f;
        else if (x >= 3.0f)
            d = 1.0f;
        else
            d = x / 3.0f + 0.5f;
        break;
    default:
        d = 1.0f;
        break;
    }

    grad_in[i] = go * d;
}

__global__ static void cuda_binary_backward_kernel(const float *a, const float *b,
                                                   const float *grad_out, float *grad_a,
                                                   float *grad_b, int n, int op) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;

    const float av = a[i];
    const float bv = b[i];
    const float go = grad_out[i];
    constexpr float kEps = 1e-8f;

    switch (op) {
    case static_cast<int>(CudaBinaryOp::Add):
        grad_a[i] = go;
        grad_b[i] = go;
        break;
    case static_cast<int>(CudaBinaryOp::Subtract):
        grad_a[i] = go;
        grad_b[i] = -go;
        break;
    case static_cast<int>(CudaBinaryOp::Multiply):
        grad_a[i] = go * bv;
        grad_b[i] = go * av;
        break;
    case static_cast<int>(CudaBinaryOp::Divide): {
        const bool clamped = fabsf(bv) < kEps;
        const float d = clamped ? (bv >= 0.f ? kEps : -kEps) : bv;
        grad_a[i] = go / d;
        grad_b[i] = clamped ? 0.f : -(go * (av / d)) / d;
        break;
    }
    default:
        grad_a[i] = go;
        grad_b[i] = 0.0f;
        break;
    }
}

template <class Scratch>
static bool cuda_run_unary_backward(Scratch &scratch, std::mutex &mutex,
                                    const std::vector<float> &in,
                                    const std::vector<float> &grad_out, std::vector<float> &grad_in,
                                    CudaUnaryOp op, float alpha) {
    const int n = static_cast<int>(in.size());
    if (n <= 0 || grad_out.size() != in.size())
        return false;

    std::lock_guard<std::mutex> lock(mutex);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (!scratch[0].alloc(bytes))
        return false;
    auto *d_in = static_cast<float *>(scratch[0].ptr);
    if (!scratch[1].alloc(bytes))
        return false;
    auto *d_go = static_cast<float *>(scratch[1].ptr);
    if (!scratch[2].alloc(bytes))
        return false;
    auto *d_gi = static_cast<float *>(scratch[2].ptr);

    bool ok = true;
    if (cudaMemcpy(d_in, in.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;
    if (ok && cudaMemcpy(d_go, grad_out.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;

    if (ok) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        cuda_unary_backward_kernel<<<blocks, threads>>>(d_in, d_go, d_gi, n, static_cast<int>(op),
                                                        alpha);
        if (cudaGetLastError() != cudaSuccess)
            ok = false;
    }

    if (ok) {
        grad_in.resize(static_cast<size_t>(n));
        if (cudaMemcpy(grad_in.data(), d_gi, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
    }

    return ok;
}

template <class Scratch>
static bool cuda_run_binary_backward(Scratch &scratch, std::mutex &mutex,
                                     const std::vector<float> &a, const std::vector<float> &b,
                                     const std::vector<float> &grad_out, std::vector<float> &grad_a,
                                     std::vector<float> &grad_b, CudaBinaryOp op) {
    const int n = static_cast<int>(a.size());
    if (n <= 0 || b.size() != a.size() || grad_out.size() != a.size())
        return false;

    std::lock_guard<std::mutex> lock(mutex);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (!scratch[0].alloc(bytes))
        return false;
    auto *d_a = static_cast<float *>(scratch[0].ptr);
    if (!scratch[1].alloc(bytes))
        return false;
    auto *d_b = static_cast<float *>(scratch[1].ptr);
    if (!scratch[2].alloc(bytes))
        return false;
    auto *d_go = static_cast<float *>(scratch[2].ptr);
    if (!scratch[3].alloc(bytes))
        return false;
    auto *d_ga = static_cast<float *>(scratch[3].ptr);
    if (!scratch[4].alloc(bytes))
        return false;
    auto *d_gb = static_cast<float *>(scratch[4].ptr);

    bool ok = true;
    if (cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;
    if (ok && cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;
    if (ok && cudaMemcpy(d_go, grad_out.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        ok = false;

    if (ok) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        cuda_binary_backward_kernel<<<blocks, threads>>>(d_a, d_b, d_go, d_ga, d_gb, n,
                                                         static_cast<int>(op));
        if (cudaGetLastError() != cudaSuccess)
            ok = false;
    }

    if (ok) {
        grad_a.resize(static_cast<size_t>(n));
        grad_b.resize(static_cast<size_t>(n));
        if (cudaMemcpy(grad_a.data(), d_ga, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
        if (ok && cudaMemcpy(grad_b.data(), d_gb, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
    }

    return ok;
}
#endif

bool CudaRuntime::initialize(const RuntimeConfig &cfg) {
    config_ = cfg;

#ifndef ENABLE_CUDA
    (void)cfg;
    shutdown();
    return false;
#else
    if (impl_ && impl_->initialized)
        return true;

    if (config_.disabled) {
        shutdown();
        return false;
    }

    if (!impl_) {
        impl_ = new (std::nothrow) Impl();
        if (!impl_)
            return false;
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        shutdown();
        return false;
    }

    int device_index = config_.device_index;
    if (device_index < 0 || device_index >= device_count) {
        device_index = 0;
    }

    if (cudaSetDevice(device_index) != cudaSuccess) {
        shutdown();
        return false;
    }

    if (cublasCreate(&impl_->handle) != CUBLAS_STATUS_SUCCESS) {
        shutdown();
        return false;
    }

    (void)cublasSetStream(impl_->handle, nullptr);

    impl_->initialized = true;
    return true;
#endif
}

void CudaRuntime::shutdown() {
#ifdef ENABLE_CUDA
    if (impl_) {
        if (impl_->handle) {
            cublasDestroy(impl_->handle);
            impl_->handle = nullptr;
        }
        impl_->device_bias.buf.reset();
        impl_->device_ones.buf.reset();
        impl_->host_ones.clear();
        impl_->initialized = false;
    }
#endif

    delete impl_;
    impl_ = nullptr;
}

bool CudaRuntime::isInitialized() const { return impl_ && impl_->initialized; }

bool CudaRuntime::supportsForwardLayerType(const LayerType type) const {
    switch (config_.disabled) {
    case true:
        return false;
    case false:
        break;
    }

    switch (type) {
    case LayerType::UNKNOWN:
    case LayerType::Lambda:
        return false;
    default:
        return RuntimeLayerDispatch::cpu_supports_forward_layer_type(type);
    }
}

bool CudaRuntime::supportsBackwardLayerType(const LayerType type) const {
    switch (config_.disabled) {
    case true:
        return false;
    case false:
        break;
    }

    if (type == LayerType::NMS)
        return true;
    switch (type) {
    case LayerType::UNKNOWN:
    case LayerType::Lambda:
        return false;
    default:
        return RuntimeLayerDispatch::cpu_supports_backward_layer_type(type);
    }
}

RuntimeCapabilityLevel CudaRuntime::queryForwardCapability(const LayerType type) const {
    if (RuntimeHybridAttention::supported(type)) {
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
        return config_.disabled ? RuntimeCapabilityLevel::Unsupported
                                : RuntimeCapabilityLevel::Native;
#else
        return RuntimeCapabilityLevel::Unsupported;
#endif
    }

    if (!supportsForwardLayerType(type))
        return RuntimeCapabilityLevel::Unsupported;
#ifndef ENABLE_CUDA
    return RuntimeCapabilityLevel::HostFallback;
#else
    if (type == LayerType::NMS)
        return RuntimeCapabilityLevel::Native;
    if (CudaOperationGeometry::poolType(type) || CudaOperationGeometry::movementType(type) ||
        CudaOperationGeometry::projectionType(type) ||
        CudaOperationGeometry::extendedConvType(type) ||
        CudaOperationGeometry::convolutionNDType(type) ||
        CudaOperationGeometry::stochasticType(type) || CudaOperationGeometry::batchNormType(type) ||
        CudaOperationGeometry::attentionType(type) || CudaOperationGeometry::recurrentType(type))
        return RuntimeCapabilityLevel::Native;
    switch (type) {
    case LayerType::Linear:
    case LayerType::MatMul:
    case LayerType::BatchMatMul:
    case LayerType::Conv2d:
    case LayerType::LayerNorm:
    case LayerType::RMSNorm:
    case LayerType::SelfAttention:
    case LayerType::MultiHeadAttention:
        return RuntimeCapabilityLevel::NativeOptimized;
    case LayerType::InstanceNorm2d:
    case LayerType::GEGLU:
    case LayerType::GroupNorm:
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear:
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
    case LayerType::Add:
    case LayerType::Subtract:
    case LayerType::Multiply:
    case LayerType::Divide:
    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::Sigmoid:
    case LayerType::Tanh:
    case LayerType::SiLU:
    case LayerType::GELU:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish:
        return RuntimeCapabilityLevel::Native;
    default:
        return RuntimeCapabilityLevel::HostFallback;
    }
#endif
}

RuntimeCapabilityLevel CudaRuntime::queryBackwardCapability(const LayerType type) const {
    if (RuntimeHybridAttention::supported(type)) {
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
        return config_.disabled ? RuntimeCapabilityLevel::Unsupported
                                : RuntimeCapabilityLevel::Native;
#else
        return RuntimeCapabilityLevel::Unsupported;
#endif
    }

    if (!supportsBackwardLayerType(type))
        return RuntimeCapabilityLevel::Unsupported;
#ifndef ENABLE_CUDA
    return RuntimeCapabilityLevel::HostFallback;
#else
    if (type == LayerType::NMS)
        return RuntimeCapabilityLevel::Native;
    if (CudaOperationGeometry::poolType(type) || CudaOperationGeometry::movementType(type) ||
        CudaOperationGeometry::projectionType(type) ||
        CudaOperationGeometry::extendedConvType(type) ||
        CudaOperationGeometry::convolutionNDType(type) ||
        CudaOperationGeometry::stochasticType(type) || CudaOperationGeometry::batchNormType(type) ||
        CudaOperationGeometry::attentionType(type) || CudaOperationGeometry::recurrentType(type))
        return RuntimeCapabilityLevel::Native;
    switch (type) {
    case LayerType::LayerNorm:
    case LayerType::RMSNorm:
    case LayerType::Conv2d:
    case LayerType::InstanceNorm2d:
    case LayerType::GEGLU:
    case LayerType::GroupNorm:
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear:
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
    case LayerType::Linear:
    case LayerType::MatMul:
    case LayerType::BatchMatMul:
    case LayerType::Add:
    case LayerType::Subtract:
    case LayerType::Multiply:
    case LayerType::Divide:
    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::Sigmoid:
    case LayerType::Tanh:
    case LayerType::SiLU:
    case LayerType::GELU:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish:
        return RuntimeCapabilityLevel::Native;
    default:
        return RuntimeCapabilityLevel::HostFallback;
    }
#endif
}

RuntimeCapabilityLevel
CudaRuntime::queryForwardOperationCapability(const Layer &layer,
                                             const std::vector<const std::vector<float> *> &inputs,
                                             bool training) const {
    if (RuntimeHybridAttention::supported(layer.type_enum))
        return !config_.disabled && config_.attention_enabled &&
                       runtimeCapabilityIsNative(queryForwardCapability(layer.type_enum)) &&
                       RuntimeHybridGpu::fits(layer, inputs, false)
                   ? RuntimeCapabilityLevel::Native
                   : RuntimeCapabilityLevel::Unsupported;

    if (layer.type_enum == LayerType::Constant && SequenceConstant::enabled(layer))
        return RuntimeCapabilityLevel::HostFallback;
    if (layer.type_enum == LayerType::NMS) {
        if (config_.disabled || inputs.size() < 2 || !inputs[0] || !inputs[1] ||
            inputs[0]->size() % 4 || inputs[0]->size() > INT_MAX ||
            inputs[1]->size() > (1U << 24) || inputs[1]->size() != inputs[0]->size() / 4 ||
            (inputs.size() > 2 && inputs[2] && inputs[2]->size() != inputs[1]->size()) ||
            !std::isfinite(layer.nms_iou_threshold) || layer.nms_iou_threshold < 0 ||
            layer.nms_iou_threshold > 1 || !std::isfinite(layer.nms_score_threshold) ||
            layer.nms_max_detections < 0)
            return RuntimeCapabilityLevel::Unsupported;
        return queryForwardCapability(layer.type_enum);
    }
    (void)training;
    if (config_.disabled || inputs.empty() || !inputs[0] || inputs[0]->empty() ||
        inputs[0]->size() > INT_MAX)
        return RuntimeCapabilityLevel::Unsupported;
    if (CudaOperationGeometry::recurrentType(layer.type_enum)) {
        CudaOperationGeometry::Recurrent g;
        return g.valid(layer, inputs[0]->size()) ? queryForwardCapability(layer.type_enum)
                                                 : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::attentionType(layer.type_enum)) {
        CudaOperationGeometry::Attention g;
        return config_.attention_enabled && g.valid(layer, inputs) &&
                       Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                           2LL * g.q * g.k * g.ed, config_.attention_min_ops)
                   ? queryForwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::convolutionNDType(layer.type_enum)) {
        CudaOperationGeometry::ConvND g;
        return inputs.size() == 1 && config_.conv_enabled && g.valid(layer, inputs[0]->size()) &&
                       Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                           static_cast<long long>(g.outputSize()) * g.ig * g.kernel_spatial,
                           config_.conv_min_ops)
                   ? queryForwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::extendedConvType(layer.type_enum)) {
        CudaOperationGeometry::ExtendedConv g;
        return config_.conv_enabled && g.valid(layer, inputs[0]->size()) &&
                       Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                           static_cast<long long>(g.outputSize()) * g.kh * g.kw *
                               (g.mode == 2 ? 1 : g.ic),
                           config_.conv_min_ops)
                   ? queryForwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::batchNormType(layer.type_enum)) {
        CudaOperationGeometry::BatchNorm g;
        return config_.norm_enabled &&
                       Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                           inputs[0]->size(), config_.norm_min_elements) &&
                       g.valid(layer, inputs[0]->size())
                   ? queryForwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::stochasticType(layer.type_enum)) {
        if (layer.type_enum == LayerType::Reparameterize &&
            (inputs.size() < 2 || !inputs[1] || inputs[1]->size() != inputs[0]->size()))
            return RuntimeCapabilityLevel::Unsupported;
        if (layer.type_enum != LayerType::Reparameterize && !std::isfinite(layer.dropout_p))
            return RuntimeCapabilityLevel::Unsupported;
        return queryForwardCapability(layer.type_enum);
    }
    if (layer.type_enum == LayerType::GEGLU) {
        return layer.seq_len > 0 && layer.out_features > 0 &&
                       inputs[0]->size() == 2ULL * layer.seq_len * layer.out_features
                   ? queryForwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::projectionType(layer.type_enum)) {
        CudaOperationGeometry::Projection g;
        return g.valid(layer, inputs) ? queryForwardCapability(layer.type_enum)
                                      : RuntimeCapabilityLevel::Unsupported;
    }
    if (layer.type_enum == LayerType::LayerNorm || layer.type_enum == LayerType::RMSNorm) {
        const size_t n = inputs[0]->size(),
                     width = layer.in_features > 0 ? static_cast<size_t>(layer.in_features) : n;
        if (!config_.norm_enabled ||
            !Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(n, config_.norm_min_elements) ||
            !width || n % width ||
            (layer.affine &&
             (!layer.getWeights() ||
              layer.getWeightsSize() <
                  width *
                      (layer.type_enum == LayerType::LayerNorm && layer.use_bias ? 2ULL : 1ULL))) ||
            !std::isfinite(layer.eps) || !(layer.eps > 0.f) ||
            (layer.type_enum == LayerType::RMSNorm && layer.in_features <= 0 &&
             (layer.embed_dim > 0 || !layer.shape.empty() || !layer.target_shape.empty())))
            return RuntimeCapabilityLevel::Unsupported;
        return queryForwardCapability(layer.type_enum);
    }
    if (CudaOperationGeometry::poolType(layer.type_enum)) {
        CudaOperationGeometry::Pool g;
        return g.valid(layer, inputs[0]->size()) ? queryForwardCapability(layer.type_enum)
                                                 : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::movementType(layer.type_enum)) {
        CudaOperationGeometry::Movement g;
        return g.valid(layer, inputs) ? queryForwardCapability(layer.type_enum)
                                      : RuntimeCapabilityLevel::Unsupported;
    }
    const size_t count = inputs[0]->size();
    bool valid = true;
    switch (layer.type_enum) {
    case LayerType::InstanceNorm2d:
    case LayerType::GroupNorm: {
        CudaOperationGeometry::Norm shape;
        valid = config_.norm_enabled &&
                Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(count,
                                                                     config_.norm_min_elements) &&
                shape.valid(layer, count);
        break;
    }
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear: {
        CudaOperationGeometry::Resize shape;
        valid = shape.valid(layer, count);
        break;
    }
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
        valid = config_.linear_enabled &&
                Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(count, config_.linear_min_ops);
        break;
    case LayerType::Conv2d: {
        CudaOperationGeometry::Conv shape;
        valid = shape.valid(layer, count);
        break;
    }
    default:
        break;
    }
    return valid ? queryConfiguredForwardOperationCapability(layer, inputs, true)
                 : RuntimeCapabilityLevel::Unsupported;
}

namespace {
#ifdef ENABLE_CUDA
bool cuda_axis_geometry(const std::vector<float> &x, const Layer &layer, int &size, int &inner) {
    if (x.empty() || x.size() > INT_MAX)
        return false;
    const auto shape = LayerOps::infer_shape_for_axis_op(x, layer);
    if (shape.empty())
        return false;
    int axis = layer.axis;
    if (axis < 0)
        axis += static_cast<int>(shape.size());
    if (axis < 0 || axis >= static_cast<int>(shape.size()))
        axis = static_cast<int>(shape.size()) - 1;
    size = shape[axis];
    long long stride = 1;
    for (size_t i = axis + 1; i < shape.size(); ++i) {
        if (shape[i] <= 0 || stride > INT_MAX / shape[i])
            return false;
        stride *= shape[i];
    }
    inner = stride;
    return size > 0 && static_cast<long long>(size) * inner <= INT_MAX &&
           x.size() % (static_cast<size_t>(size) * inner) == 0;
}
bool cuda_accumulate_parameters(Layer &layer, const std::vector<float> &weights,
                                const std::vector<float> &bias) {
    return RuntimeGradientCommit::parameters(layer, weights, bias, false, weights.size());
}
#endif
}

RuntimeCapabilityLevel CudaRuntime::queryBackwardOperationCapability(
    const Layer &layer, const std::vector<const std::vector<float> *> &inputs,
    const std::vector<const std::vector<float> *> &grad_outputs, bool training) const {
    if (RuntimeHybridAttention::supported(layer.type_enum))
        return grad_outputs.size() == 1 && grad_outputs[0] &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training)) &&
                       RuntimeHybridGpu::fits(layer, inputs, true) &&
                       grad_outputs[0]->size() == inputs[0]->size()
                   ? RuntimeCapabilityLevel::Native
                   : RuntimeCapabilityLevel::Unsupported;

    if (layer.type_enum == LayerType::Constant && SequenceConstant::enabled(layer))
        return RuntimeCapabilityLevel::HostFallback;
    if (layer.type_enum == LayerType::NMS) {
        return inputs.size() >= 2 && inputs.size() <= 3 && grad_outputs.size() == 1 &&
                       grad_outputs[0] &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training)) &&
                       grad_outputs[0]->size() <= inputs[1]->size()
                   ? RuntimeCapabilityLevel::Native
                   : RuntimeCapabilityLevel::Unsupported;
    }

    if (inputs.empty() || !inputs[0] || grad_outputs.empty() || !grad_outputs[0])
        return RuntimeCapabilityLevel::Unsupported;
    if (CudaOperationGeometry::recurrentType(layer.type_enum)) {
        CudaOperationGeometry::Recurrent g;
        return !config_.disabled && grad_outputs.size() == 1 && g.valid(layer, inputs[0]->size()) &&
                       grad_outputs[0]->size() == g.outputSize()
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::attentionType(layer.type_enum)) {
        CudaOperationGeometry::Attention g;
        return grad_outputs.size() == 1 && g.valid(layer, inputs, true) &&
                       grad_outputs[0]->size() == g.output &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training))
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::convolutionNDType(layer.type_enum)) {
        CudaOperationGeometry::ConvND g;
        return grad_outputs.size() == 1 && g.valid(layer, inputs[0]->size()) &&
                       grad_outputs[0]->size() == g.outputSize() &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training))
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::extendedConvType(layer.type_enum)) {
        CudaOperationGeometry::ExtendedConv g;
        return grad_outputs.size() == 1 && g.valid(layer, inputs[0]->size()) &&
                       grad_outputs[0]->size() == g.outputSize() &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training))
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::batchNormType(layer.type_enum) ||
        CudaOperationGeometry::stochasticType(layer.type_enum)) {
        if (grad_outputs.size() != 1 || grad_outputs[0]->size() != inputs[0]->size() ||
            !runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return RuntimeCapabilityLevel::Unsupported;
        return queryBackwardCapability(layer.type_enum);
    }
    if (layer.type_enum == LayerType::GEGLU) {
        return grad_outputs.size() == 1 && grad_outputs[0]->size() * 2 == inputs[0]->size() &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training))
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::projectionType(layer.type_enum)) {
        CudaOperationGeometry::Projection g;
        return !config_.disabled && g.valid(layer, inputs) && grad_outputs.size() == 1 &&
                       grad_outputs[0]->size() == g.output
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::poolType(layer.type_enum)) {
        CudaOperationGeometry::Pool g;
        return !config_.disabled && g.valid(layer, inputs[0]->size()) && grad_outputs.size() == 1 &&
                       grad_outputs[0]->size() == g.outputSize()
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    if (CudaOperationGeometry::movementType(layer.type_enum)) {
        CudaOperationGeometry::Movement g;
        if (config_.disabled || !g.valid(layer, inputs) || grad_outputs.size() != g.sizes.size())
            return RuntimeCapabilityLevel::Unsupported;
        for (size_t i = 0; i < g.sizes.size(); ++i)
            if (!grad_outputs[i] || grad_outputs[i]->size() != g.sizes[i])
                return RuntimeCapabilityLevel::Unsupported;
        return queryBackwardCapability(layer.type_enum);
    }
    if (layer.type_enum == LayerType::LayerNorm || layer.type_enum == LayerType::RMSNorm) {
        return grad_outputs.size() == 1 && grad_outputs[0]->size() == inputs[0]->size() &&
                       runtimeCapabilityIsNative(
                           queryForwardOperationCapability(layer, inputs, training))
                   ? queryBackwardCapability(layer.type_enum)
                   : RuntimeCapabilityLevel::Unsupported;
    }
    switch (layer.type_enum) {
    case LayerType::Linear: {
        if (config_.disabled || !config_.linear_enabled || inputs.size() != 1 ||
            grad_outputs.size() != 1 || layer.in_features <= 0 || layer.out_features <= 0 ||
            inputs[0]->size() > INT_MAX)
            return RuntimeCapabilityLevel::Unsupported;
        const size_t in = static_cast<size_t>(layer.in_features),
                     out = static_cast<size_t>(layer.out_features);
        const size_t batch =
            layer.seq_len > 0 ? static_cast<size_t>(layer.seq_len) : inputs[0]->size() / in;
        if (!batch || inputs[0]->size() != batch * in || grad_outputs[0]->size() != batch * out ||
            !layer.getWeights() || layer.getWeightsSize() < in * out + (layer.use_bias ? out : 0))
            return RuntimeCapabilityLevel::Unsupported;
        return AbstractRuntime::queryBackwardOperationCapability(layer, inputs, grad_outputs,
                                                                 training);
    }
    case LayerType::InstanceNorm2d:
    case LayerType::GroupNorm:
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
        if (grad_outputs[0]->size() != inputs[0]->size())
            return RuntimeCapabilityLevel::Unsupported;
        break;
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear: {
        CudaOperationGeometry::Resize shape;
        if (!shape.valid(layer, inputs[0]->size()) || grad_outputs[0]->size() != shape.outputSize())
            return RuntimeCapabilityLevel::Unsupported;
        break;
    }
    case LayerType::Conv2d: {
        CudaOperationGeometry::Conv shape;
        if (!shape.valid(layer, inputs[0]->size()) || grad_outputs[0]->size() != shape.outputSize())
            return RuntimeCapabilityLevel::Unsupported;
        break;
    }
    default:
        return AbstractRuntime::queryBackwardOperationCapability(layer, inputs, grad_outputs,
                                                                 training);
    }
    return runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training))
               ? queryBackwardCapability(layer.type_enum)
               : RuntimeCapabilityLevel::Unsupported;
}
bool CudaRuntime::linearForward(const float *input, const float *weights, const float *bias_or_null,
                                float *output, int batch, int in_f, int out_f) {
#ifndef ENABLE_CUDA
    (void)input;
    (void)weights;
    (void)bias_or_null;
    (void)output;
    (void)batch;
    (void)in_f;
    (void)out_f;
    return false;
#else
    if (!isInitialized() || !impl_->handle)
        return false;
    if (!input || !weights || !output)
        return false;
    if (batch <= 0 || in_f <= 0 || out_f <= 0)
        return false;

    const size_t bytes_in = static_cast<size_t>(batch) * static_cast<size_t>(in_f) * sizeof(float);
    const size_t bytes_w = static_cast<size_t>(out_f) * static_cast<size_t>(in_f) * sizeof(float);
    const size_t bytes_out =
        static_cast<size_t>(batch) * static_cast<size_t>(out_f) * sizeof(float);

    std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
    auto &d_in = impl_->linear_scratch[0];
    auto &d_w = impl_->linear_scratch[1];
    auto &d_out = impl_->linear_scratch[2];

    if (!d_in.alloc(bytes_in))
        return false;
    if (!d_out.alloc(bytes_out))
        return false;

    if (!d_in.copyFromHost(input, bytes_in))
        return false;
    auto cachedParameter = [&](const void *host, size_t bytes) {
        return impl_->parameter_cache.acquire(
            host, bytes,
            [](size_t count) {
                auto buffer = std::make_unique<Impl::DeviceBuf>();
                if (!buffer->alloc(count))
                    return std::unique_ptr<Impl::DeviceBuf>{};
                return buffer;
            },
            [](Impl::DeviceBuf &buffer, const void *source, size_t count) {
                return buffer.copyFromHost(source, count);
            });
    };
    auto resident_weights = cachedParameter(weights, bytes_w);
    Impl::DeviceBuf *weight_buffer = resident_weights.get();
    if (!weight_buffer) {
        if (!d_w.alloc(bytes_w) || !d_w.copyFromHost(weights, bytes_w))
            return false;
        impl_->parameter_cache.noteUpload(bytes_w);
        weight_buffer = &d_w;
    }

    // GEMM 1: output = input * weights^T
    // cublas column-major: C(out_f x batch) = A^T(out_f x in_f) * B(in_f x batch)
    const float alpha = 1.0f;
    const float beta0 = 0.0f;

    if (cublasSgemm(impl_->handle, CUBLAS_OP_T, CUBLAS_OP_N, out_f, batch, in_f, &alpha,
                    reinterpret_cast<const float *>(weight_buffer->ptr), in_f,
                    reinterpret_cast<const float *>(d_in.ptr), in_f, &beta0,
                    reinterpret_cast<float *>(d_out.ptr), out_f) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    if (bias_or_null) {
        // output += bias[:,1] * ones[1,batch]
        auto resident_bias =
            cachedParameter(bias_or_null, static_cast<size_t>(out_f) * sizeof(float));
        Impl::DeviceBuf *bias_buffer = resident_bias.get();
        if (!bias_buffer) {
            if (!impl_->device_bias.ensure(static_cast<size_t>(out_f)) ||
                !impl_->device_bias.buf.copyFromHost(bias_or_null,
                                                     static_cast<size_t>(out_f) * sizeof(float)))
                return false;
            impl_->parameter_cache.noteUpload(static_cast<size_t>(out_f) * sizeof(float));
            bias_buffer = &impl_->device_bias.buf;
        }

        // A failed growth may have released the old allocation. Invalidate the
        // upload marker before ensure(), so a later smaller call reinitializes it.
        if (impl_->device_ones.count != static_cast<size_t>(batch) || !impl_->device_ones.buf.ptr)
            impl_->ones_ready_count = 0;
        if (!impl_->device_ones.ensure(static_cast<size_t>(batch)))
            return false;
        if (static_cast<int>(impl_->host_ones.size()) != batch) {
            impl_->host_ones.assign(static_cast<size_t>(batch), 1.0f);
        }
        if (impl_->ones_ready_count != static_cast<size_t>(batch)) {
            if (!impl_->device_ones.buf.copyFromHost(impl_->host_ones.data(),
                                                     static_cast<size_t>(batch) * sizeof(float)))
                return false;
            impl_->ones_ready_count = static_cast<size_t>(batch);
        }

        const float beta1 = 1.0f;
        const int k = 1;
        if (cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, out_f, batch, k, &alpha,
                        reinterpret_cast<const float *>(bias_buffer->ptr), out_f,
                        reinterpret_cast<const float *>(impl_->device_ones.buf.ptr), 1, &beta1,
                        reinterpret_cast<float *>(d_out.ptr), out_f) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    // copyToHost is blocking and orders the preceding GEMMs; an additional
    // device-wide synchronization would also stall unrelated work.
    return d_out.copyToHost(output, bytes_out);
#endif
}

bool CudaRuntime::forwardLayer(const std::vector<const std::vector<float> *> &inputs,
                               std::vector<std::vector<float>> &outputs, const Layer &layer,
                               bool training) {
    (void)training;
    if (!isInitialized())
        return false;
    if (config_.disabled)
        return false;
    if (!supportsForwardLayerType(layer.type_enum))
        return false;
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
    if (RuntimeHybridAttention::supported(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        RuntimeHybridGpu::CudaDriver driver(config_.device_index);
        std::vector<float> y;
        if (!RuntimeHybridGpu::execute(driver, layer, *inputs[0], y))
            return false;
        outputs = {std::move(y)};
        return true;
    }
#endif

#ifdef ENABLE_CUDA
    if (layer.type_enum == LayerType::NMS) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        return CudaNativeOps::nms(inputs, outputs, layer);
    }
    if (CudaOperationGeometry::recurrentType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::Recurrent g;
        g.valid(layer, inputs[0]->size());
        outputs.resize(1);
        return CudaNativeOps::recurrent(*inputs[0], outputs[0], layer, g);
    }
    if (CudaOperationGeometry::attentionType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::Attention g;
        g.valid(layer, inputs);
        return CudaNativeOps::attention(inputs, outputs, layer, g, nullptr, nullptr, impl_->handle);
    }
    if (CudaOperationGeometry::convolutionNDType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::ConvND g;
        if (!g.valid(layer, inputs[0]->size()))
            return false;
        std::vector<float> result;
        if (!CudaNativeOps::convolution_nd(*inputs[0], layer, g, result))
            return false;
        outputs = {std::move(result)};
        return true;
    }
    if (CudaOperationGeometry::extendedConvType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::ExtendedConv g;
        g.valid(layer, inputs[0]->size());
        outputs.resize(1);
        return CudaNativeOps::extended_conv(*inputs[0], layer, g, outputs[0]);
    }
    if (CudaOperationGeometry::batchNormType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::BatchNorm g;
        g.valid(layer, inputs[0]->size());
        outputs.resize(1);
        return CudaNativeOps::batch_norm(*inputs[0], outputs[0], layer, g, training);
    }
    if (CudaOperationGeometry::stochasticType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        if (layer.type_enum == LayerType::Reparameterize)
            return CudaNativeOps::reparameterize(inputs, outputs, training);
        outputs.resize(1);
        return CudaNativeOps::dropout(*inputs[0], outputs[0], layer, training);
    }
    if (layer.type_enum == LayerType::GEGLU || layer.type_enum == LayerType::UpsampleBicubic) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        CudaOperationGeometry::Resize g;
        if (layer.type_enum == LayerType::UpsampleBicubic)
            g.valid(layer, inputs[0]->size());
        outputs.resize(1);
        return layer.type_enum == LayerType::GEGLU
                   ? CudaNativeOps::geglu(*inputs[0], outputs[0], layer.out_features)
                   : CudaNativeOps::bicubic(*inputs[0], outputs[0], g);
    }
    if (CudaOperationGeometry::projectionType(layer.type_enum)) {
        CudaOperationGeometry::Projection g;
        if (!g.valid(layer, inputs))
            return false;
        return CudaNativeOps::projection(inputs, outputs, layer, g);
    }
    if (layer.type_enum == LayerType::LayerNorm || layer.type_enum == LayerType::RMSNorm) {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        outputs.resize(1);
        return CudaNativeOps::row_norm(*inputs[0], layer, outputs[0]);
    }
    if (CudaOperationGeometry::poolType(layer.type_enum)) {
        if (inputs.empty() || !inputs[0])
            return false;
        CudaOperationGeometry::Pool g;
        if (!g.valid(layer, inputs[0]->size()))
            return false;
        outputs.resize(1);
        return CudaNativeOps::pool(*inputs[0], outputs[0], g);
    }
    if (CudaOperationGeometry::movementType(layer.type_enum)) {
        CudaOperationGeometry::Movement g;
        if (!g.valid(layer, inputs))
            return false;
        if (layer.type_enum == LayerType::Constant) {
            std::vector<float> weights(layer.getWeights(),
                                       layer.getWeights() + layer.getWeightsSize());
            return CudaNativeOps::movement({&weights}, outputs, layer, g);
        }
        return CudaNativeOps::movement(inputs, outputs, layer, g);
    }
#endif
    switch (layer.type_enum) {
    case LayerType::Linear:
        if (config_.linear_enabled) {
            if (!inputs.empty() && inputs[0]) {
                const std::vector<float> &x = *inputs[0];
                const int in_f = layer.in_features;
                const int out_f = layer.out_features;
                const int seq_len = layer.seq_len;
                const int batch =
                    (seq_len > 0) ? seq_len : (in_f > 0 ? static_cast<int>(x.size()) / in_f : 0);

                if (batch > 0 && in_f > 0 && out_f > 0) {
                    const size_t expected_in =
                        static_cast<size_t>(batch) * static_cast<size_t>(in_f);
                    const size_t expected_w =
                        static_cast<size_t>(out_f) * static_cast<size_t>(in_f);
                    const size_t expected_total_w =
                        expected_w + (layer.use_bias ? static_cast<size_t>(out_f) : 0ULL);
                    // Fallback pour les chemins non encore couverts en backward GPU.
                    const long long ops = static_cast<long long>(batch) *
                                          static_cast<long long>(in_f) *
                                          static_cast<long long>(out_f);
                    if (Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                            ops, config_.linear_min_ops) &&
                        x.size() == expected_in) {
                        const float *w = layer.getWeights();
                        if (w && layer.getWeightsSize() >= expected_total_w) {
                            const float *b = layer.use_bias ? (w + expected_w) : nullptr;
                            outputs.resize(1);
                            outputs[0].assign(
                                static_cast<size_t>(batch) * static_cast<size_t>(out_f), 0.0f);
                            if (linearForward(x.data(), w, b, outputs[0].data(), batch, in_f,
                                              out_f)) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        break;

    case LayerType::MatMul:
        if (!config_.linear_enabled)
            break;
        do {
            if (inputs.size() < 2 || !inputs[0] || !inputs[1])
                break;
            const std::vector<float> &A = *inputs[0];
            const std::vector<float> &B = *inputs[1];

            const int M = layer.in_features;
            const int K = layer.out_features;
            const int N = layer.embed_dim;
            if (M <= 0 || K <= 0 || N <= 0)
                break;

            const int batches = 1;

            const size_t a_batch_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
            const size_t b_batch_elems = static_cast<size_t>(K) * static_cast<size_t>(N);
            const size_t c_batch_elems = static_cast<size_t>(M) * static_cast<size_t>(N);

            if (A.size() != static_cast<size_t>(batches) * a_batch_elems)
                break;
            if (B.size() != static_cast<size_t>(batches) * b_batch_elems)
                break;

            const long long ops = static_cast<long long>(batches) * static_cast<long long>(M) *
                                  static_cast<long long>(K) * static_cast<long long>(N);
            if (!Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(ops, config_.linear_min_ops))
                break;

#ifdef ENABLE_CUDA
            std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
            auto &d_a = impl_->linear_scratch[0];
            auto &d_b = impl_->linear_scratch[1];
            auto &d_c = impl_->linear_scratch[2];
            if (!d_a.alloc(static_cast<size_t>(batches) * a_batch_elems * sizeof(float)))
                break;
            if (!d_b.alloc(static_cast<size_t>(batches) * b_batch_elems * sizeof(float)))
                break;
            if (!d_c.alloc(static_cast<size_t>(batches) * c_batch_elems * sizeof(float)))
                break;
            if (!d_a.copyFromHost(A.data(),
                                  static_cast<size_t>(batches) * a_batch_elems * sizeof(float)))
                break;
            if (!d_b.copyFromHost(B.data(),
                                  static_cast<size_t>(batches) * b_batch_elems * sizeof(float)))
                break;

            // Row-major mapping via column-major GEMM:
            // C[M,N] = A[M,K] * B[K,N]  <=>  C_cm[N,M] = B_cm[N,K] * A_cm[K,M]
            const float alpha = 1.0f;
            const float beta = 0.0f;
            bool ok = true;
            for (int bi = 0; bi < batches; ++bi) {
                const float *a_ptr = reinterpret_cast<const float *>(d_a.ptr) +
                                     static_cast<size_t>(bi) * a_batch_elems;
                const float *b_ptr = reinterpret_cast<const float *>(d_b.ptr) +
                                     static_cast<size_t>(bi) * b_batch_elems;
                float *c_ptr =
                    reinterpret_cast<float *>(d_c.ptr) + static_cast<size_t>(bi) * c_batch_elems;
                if (cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, b_ptr, N,
                                a_ptr, K, &beta, c_ptr, N) != CUBLAS_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;

            outputs.resize(1);
            outputs[0].resize(static_cast<size_t>(batches) * c_batch_elems);
            if (!d_c.copyToHost(outputs[0].data(),
                                static_cast<size_t>(batches) * c_batch_elems * sizeof(float)))
                break;
            return true;
#endif
        } while (false);
        break;

    case LayerType::BatchMatMul:
        if (!config_.linear_enabled)
            break;
        do {
            if (inputs.size() < 2 || !inputs[0] || !inputs[1])
                break;
            const std::vector<float> &A = *inputs[0];
            const std::vector<float> &B = *inputs[1];

            const int M = layer.in_features;
            const int K = layer.out_features;
            const int N = layer.embed_dim;
            const int batches = layer.seq_len;
            if (M <= 0 || K <= 0 || N <= 0 || batches <= 0)
                break;

            const size_t a_batch_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
            const size_t b_batch_elems = static_cast<size_t>(K) * static_cast<size_t>(N);
            const size_t c_batch_elems = static_cast<size_t>(M) * static_cast<size_t>(N);

            if (A.size() != static_cast<size_t>(batches) * a_batch_elems)
                break;
            if (B.size() != static_cast<size_t>(batches) * b_batch_elems)
                break;

            const long long ops = static_cast<long long>(batches) * static_cast<long long>(M) *
                                  static_cast<long long>(K) * static_cast<long long>(N);
            if (!Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(ops, config_.linear_min_ops))
                break;

#ifdef ENABLE_CUDA
            std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
            auto &d_a = impl_->linear_scratch[0];
            auto &d_b = impl_->linear_scratch[1];
            auto &d_c = impl_->linear_scratch[2];
            if (!d_a.alloc(static_cast<size_t>(batches) * a_batch_elems * sizeof(float)))
                break;
            if (!d_b.alloc(static_cast<size_t>(batches) * b_batch_elems * sizeof(float)))
                break;
            if (!d_c.alloc(static_cast<size_t>(batches) * c_batch_elems * sizeof(float)))
                break;
            if (!d_a.copyFromHost(A.data(),
                                  static_cast<size_t>(batches) * a_batch_elems * sizeof(float)))
                break;
            if (!d_b.copyFromHost(B.data(),
                                  static_cast<size_t>(batches) * b_batch_elems * sizeof(float)))
                break;

            const float alpha = 1.0f;
            const float beta = 0.0f;
            // Row-major C = A B maps to column-major C^T = B^T A^T.
            // A strided call exposes every independent batch to cuBLAS at once.
            if (cublasSgemmStridedBatched(
                    impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                    reinterpret_cast<const float *>(d_b.ptr), N,
                    static_cast<long long>(b_batch_elems), reinterpret_cast<const float *>(d_a.ptr),
                    K, static_cast<long long>(a_batch_elems), &beta,
                    reinterpret_cast<float *>(d_c.ptr), N, static_cast<long long>(c_batch_elems),
                    batches) != CUBLAS_STATUS_SUCCESS)
                break;

            outputs.resize(1);
            outputs[0].resize(static_cast<size_t>(batches) * c_batch_elems);
            if (!d_c.copyToHost(outputs[0].data(),
                                static_cast<size_t>(batches) * c_batch_elems * sizeof(float)))
                break;
            return true;
#endif
        } while (false);
        break;

#ifdef ENABLE_CUDA
    case LayerType::InstanceNorm2d:
    case LayerType::GroupNorm: {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        const auto &x = *inputs[0];
        CudaOperationGeometry::Norm shape;
        if (!shape.valid(layer, x.size()))
            return false;
        std::vector<float> result;
        const float *weights = layer.affine ? layer.getWeights() : nullptr;
        if (!CudaNativeOps::groupnorm(x, weights, layer.getWeightsSize(), shape.channels,
                                      shape.spatial, shape.groups, layer.eps,
                                      layer.affine && layer.use_bias, result))
            return false;
        outputs = {std::move(result)};
        return true;
    }
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear: {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        const auto &x = *inputs[0];
        CudaOperationGeometry::Resize shape;
        if (!shape.valid(layer, x.size()))
            return false;
        std::vector<float> result;
        if (!CudaNativeOps::resize(x, result, shape.c, shape.ih, shape.iw, shape.oh, shape.ow,
                                   shape.sh, shape.sw,
                                   layer.type_enum == LayerType::UpsampleBilinear, false))
            return false;
        outputs = {std::move(result)};
        return true;
    }
    case LayerType::Softmax:
    case LayerType::LogSoftmax: {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        const auto &x = *inputs[0];
        int size = 0, inner = 0;
        if (!cuda_axis_geometry(x, layer, size, inner))
            return false;
        std::vector<float> result;
        if (!CudaNativeOps::softmax(x, result, size, inner,
                                    layer.type_enum == LayerType::LogSoftmax))
            return false;
        outputs = {std::move(result)};
        return true;
    }

    case LayerType::Conv2d:
        if (!config_.conv_enabled)
            return false;
        do {
            if (inputs.empty() || !inputs[0])
                return false;
            const std::vector<float> &xc = *inputs[0];
            CudaOperationGeometry::Conv geometry;
            if (!geometry.valid(layer, xc.size()))
                return false;
            const int C_in = std::max(1, layer.in_channels);
            const int C_out = std::max(1, layer.out_channels);
            const int k = std::max(1, layer.kernel_h > 0 ? layer.kernel_h : layer.get_kernel_h());
            const int str = std::max(1, layer.get_stride_h());
            const int pad = std::max(0, layer.get_pad_h());
            const int dil = std::max(1, layer.dilation_h != 1 ? layer.dilation_h : layer.dilation);
            const int H = std::max(1, layer.input_height);
            const int W = std::max(1, layer.input_width);
            const int H_out = (H + 2 * pad - dil * (k - 1) - 1) / str + 1;
            const int W_out = (W + 2 * pad - dil * (k - 1) - 1) / str + 1;
            if (H_out <= 0 || W_out <= 0)
                return false;

            const int K = C_in * k * k;
            const int HW = H_out * W_out;
            const long long ops = static_cast<long long>(C_out) * K * HW;
            if (!Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(ops, config_.conv_min_ops))
                return false;
            if (static_cast<int>(xc.size()) != C_in * H * W)
                return false;

            const size_t w_k = static_cast<size_t>(C_out) * K;
            const float *wc = layer.getWeights();
            if (!wc || layer.getWeightsSize() < w_k + (layer.use_bias ? C_out : 0u))
                return false;

            // Im2col runs on the device too: col[K, HW].
            const size_t col_sz = static_cast<size_t>(K) * HW;
            std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
            auto &d_input = impl_->linear_scratch[0];
            auto &d_col = impl_->linear_scratch[1];
            auto &d_w = impl_->linear_scratch[2];
            auto &d_out = impl_->linear_scratch[3];
            if (!d_input.alloc(xc.size() * sizeof(float)))
                return false;
            if (!d_input.copyFromHost(xc.data(), xc.size() * sizeof(float)))
                return false;
            if (!d_col.alloc(col_sz * sizeof(float)))
                return false;
            if (!d_w.alloc(w_k * sizeof(float)))
                return false;
            if (!d_out.alloc(static_cast<size_t>(C_out) * HW * sizeof(float)))
                return false;
            CudaNativeOps::im2col<<<(col_sz + CudaNativeOps::threads - 1) / CudaNativeOps::threads,
                                    CudaNativeOps::threads>>>(
                reinterpret_cast<const float *>(d_input.ptr), reinterpret_cast<float *>(d_col.ptr),
                static_cast<int>(col_sz), H, W, k, str, pad, dil, H_out, W_out);
            if (cudaGetLastError() != cudaSuccess)
                return false;
            if (!d_w.copyFromHost(wc, w_k * sizeof(float)))
                return false;

            // SGEMM: output_rm[C_out,HW] = weights_rm[C_out,K] × col_rm[K,HW]
            // cuBLAS (col-major): C[HW,C_out] = B[HW,K] × A[K,C_out]
            // → cublasSgemm(OP_N,OP_N, HW, C_out, K, 1, col, HW, w, K, 0, out, HW)
            const float cv_a = 1.0f, cv_b0 = 0.0f;
            if (cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, HW, C_out, K, &cv_a,
                            reinterpret_cast<const float *>(d_col.ptr), HW,
                            reinterpret_cast<const float *>(d_w.ptr), K, &cv_b0,
                            reinterpret_cast<float *>(d_out.ptr), HW) != CUBLAS_STATUS_SUCCESS)
                return false;

            // Bias: d_out_cm[HW,C_out] += ones_HW[HW] × bias[C_out]^T  (cublasSger)
            if (layer.use_bias) {
                std::vector<float> ones_hw(static_cast<size_t>(HW), 1.0f);
                auto &d_bias = impl_->linear_scratch[4];
                auto &d_ones_hw = impl_->linear_scratch[5];
                if (!d_bias.alloc(static_cast<size_t>(C_out) * sizeof(float)))
                    return false;
                if (!d_ones_hw.alloc(static_cast<size_t>(HW) * sizeof(float)))
                    return false;
                if (!d_bias.copyFromHost(wc + w_k, static_cast<size_t>(C_out) * sizeof(float)))
                    return false;
                if (!d_ones_hw.copyFromHost(ones_hw.data(),
                                            static_cast<size_t>(HW) * sizeof(float)))
                    return false;
                if (cublasSger(impl_->handle, HW, C_out, &cv_a,
                               reinterpret_cast<const float *>(d_ones_hw.ptr), 1,
                               reinterpret_cast<const float *>(d_bias.ptr), 1,
                               reinterpret_cast<float *>(d_out.ptr), HW) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }

            outputs.resize(1);
            outputs[0].resize(static_cast<size_t>(C_out) * HW);
            if (!d_out.copyToHost(outputs[0].data(),
                                  static_cast<size_t>(C_out) * HW * sizeof(float)))
                return false;
            return true;
        } while (false);
        return false;

    case LayerType::Add:
    case LayerType::Subtract:
    case LayerType::Multiply:
    case LayerType::Divide:
        if (!config_.linear_enabled)
            break;
        do {
            if (inputs.size() < 2 || !inputs[0] || !inputs[1])
                break;
            const std::vector<float> &a = *inputs[0];
            const std::vector<float> &b = *inputs[1];
            if (a.empty() || a.size() != b.size())
                break;
            if (!Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                    static_cast<long long>(a.size()), config_.linear_min_ops))
                break;

            int op_code = 0;
            if (!RuntimeLayerOps::resolveBinaryOp(layer.type_enum, op_code))
                break;
            const CudaBinaryOp op = static_cast<CudaBinaryOp>(op_code);

            outputs.resize(1);
            if (!cuda_run_binary(impl_->linear_scratch, impl_->linear_scratch_mutex, a, b,
                                 outputs[0], op))
                return false;
            return true;
        } while (false);
        break;

    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::Sigmoid:
    case LayerType::Tanh:
    case LayerType::SiLU:
    case LayerType::GELU:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish:
        if (!config_.linear_enabled)
            break;
        do {
            if (inputs.empty() || !inputs[0])
                break;
            const std::vector<float> &in = *inputs[0];
            if (in.empty())
                break;
            if (!Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(
                    static_cast<long long>(in.size()), config_.linear_min_ops))
                break;

            int op_code = 0;
            float alpha = 0.01f;
            if (!RuntimeLayerOps::resolveUnaryOp(layer.type_enum, layer, op_code, alpha))
                break;
            const CudaUnaryOp op = static_cast<CudaUnaryOp>(op_code);

            outputs.resize(1);
            if (!cuda_run_unary(impl_->linear_scratch, impl_->linear_scratch_mutex, in, outputs[0],
                                op, alpha))
                return false;
            return true;
        } while (false);
        break;

#endif // ENABLE_CUDA
    default:
        break;
    }

#ifdef ENABLE_CUDA
    // Never hide a device failure behind a CPU result labelled CUDA.
    return false;
#else
    return RuntimeLayerDispatch::cpu_forward_layer(inputs, outputs, layer, training);
#endif
}

bool CudaRuntime::forwardLayerWithContext(const std::vector<const std::vector<float> *> &inputs,
                                          std::vector<std::vector<float>> &outputs,
                                          const Layer &layer, bool training,
                                          const RuntimeForwardContext &context) {
#ifdef ENABLE_CUDA
    if (layer.type_enum == LayerType::Dropout || layer.type_enum == LayerType::Dropout2d ||
        layer.type_enum == LayerType::AlphaDropout) {
        if (context.output_mask)
            context.output_mask->clear();
        if (!isInitialized() ||
            !runtimeCapabilityIsNative(queryForwardOperationCapability(layer, inputs, training)))
            return false;
        outputs.resize(1);
        return CudaNativeOps::dropout(*inputs[0], outputs[0], layer, training, context.output_mask);
    }
#endif
    return AbstractRuntime::forwardLayerWithContext(inputs, outputs, layer, training, context);
}

bool CudaRuntime::backwardLayer(const std::vector<const std::vector<float> *> &inputs,
                                const std::vector<const std::vector<float> *> &grad_outputs,
                                std::vector<std::vector<float>> &grad_inputs, Layer &layer,
                                bool training) {
    (void)training;
    if (!isInitialized())
        return false;
    if (config_.disabled)
        return false;
    if (!supportsBackwardLayerType(layer.type_enum))
        return false;
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
    if (RuntimeHybridAttention::supported(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        RuntimeHybridGpu::CudaDriver driver(config_.device_index);
        std::vector<float> y, dx, dw;
        if (!RuntimeHybridGpu::execute(driver, layer, *inputs[0], y, grad_outputs[0], &dx, &dw) ||
            !RuntimeGradientCommit::parameters(layer, dw, {}))
            return false;
        grad_inputs = {std::move(dx)};
        return true;
    }
#endif
#ifdef ENABLE_CUDA
    if (!impl_ || !impl_->handle)
        return false;
    if (inputs.empty() || !inputs[0] || grad_outputs.empty() || !grad_outputs[0])
        return false;

    if (layer.type_enum == LayerType::NMS) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        return CudaNativeOps::nmsBackward(inputs, grad_outputs, grad_inputs, layer);
    }
    if (CudaOperationGeometry::recurrentType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::Recurrent g;
        g.valid(layer, inputs[0]->size());
        std::vector<float> gi, dw;
        if (!CudaNativeOps::recurrent(*inputs[0], gi, layer, g, grad_outputs[0], &dw))
            return false;
        if (!RuntimeGradientCommit::finite(gi) || !cuda_accumulate_parameters(layer, dw, {}))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (CudaOperationGeometry::attentionType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::Attention g;
        g.valid(layer, inputs, true);
        std::vector<float> dw;
        std::vector<std::vector<float>> gi;
        if (!CudaNativeOps::attention(inputs, gi, layer, g, grad_outputs[0], &dw, impl_->handle))
            return false;
        std::vector<float> db;
        if (g.obias >= 0)
            db.assign(dw.begin() + g.obias, dw.begin() + g.obias + g.ed);
        if (!RuntimeGradientCommit::finite(gi) ||
            !RuntimeGradientCommit::parameters(layer, dw, db, true))
            return false;
        grad_inputs = std::move(gi);
        return true;
    }
    if (CudaOperationGeometry::convolutionNDType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::ConvND g;
        if (!g.valid(layer, inputs[0]->size()))
            return false;
        std::vector<float> gi, dw;
        if (!CudaNativeOps::convolution_nd(*inputs[0], layer, g, gi, grad_outputs[0], &dw))
            return false;
        std::vector<float> db;
        if (g.bias) {
            db.assign(dw.begin() + g.parameters, dw.end());
            dw.resize(g.parameters);
        }
        if (!RuntimeGradientCommit::finite(gi) || !cuda_accumulate_parameters(layer, dw, db))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (CudaOperationGeometry::extendedConvType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::ExtendedConv g;
        g.valid(layer, inputs[0]->size());
        std::vector<float> gi, dw;
        if (!CudaNativeOps::extended_conv(*inputs[0], layer, g, gi, grad_outputs[0], &dw))
            return false;
        std::vector<float> db;
        if (g.bias) {
            db.assign(dw.begin() + g.parameters, dw.end());
            dw.resize(g.parameters);
        }
        if (!RuntimeGradientCommit::finite(gi) || !cuda_accumulate_parameters(layer, dw, db))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (CudaOperationGeometry::batchNormType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::BatchNorm g;
        g.valid(layer, inputs[0]->size());
        std::vector<float> gi, dw;
        if (!CudaNativeOps::batch_norm(*inputs[0], gi, layer, g, training, grad_outputs[0], &dw))
            return false;
        if (!RuntimeGradientCommit::finite(gi) ||
            (g.affine && !cuda_accumulate_parameters(layer, dw, {})))
            return false; // CPU BatchNorm stores beta only in grad_weights.
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (CudaOperationGeometry::stochasticType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        if (layer.type_enum == LayerType::Reparameterize)
            return CudaNativeOps::reparameterize(inputs, grad_inputs, training, grad_outputs[0]);
        const auto *saved = inputs.size() > 1 ? inputs[1] : nullptr;
        std::vector<float> gi;
        if (!CudaNativeOps::dropout(*grad_outputs[0], gi, layer, training, nullptr, saved, true))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (layer.type_enum == LayerType::GEGLU || layer.type_enum == LayerType::UpsampleBicubic) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::Resize g;
        if (layer.type_enum == LayerType::UpsampleBicubic)
            g.valid(layer, inputs[0]->size());
        grad_inputs.resize(1);
        return layer.type_enum == LayerType::GEGLU
                   ? CudaNativeOps::geglu(*inputs[0], grad_inputs[0], layer.out_features,
                                          grad_outputs[0])
                   : CudaNativeOps::bicubic(*inputs[0], grad_inputs[0], g, grad_outputs[0]);
    }
    if (CudaOperationGeometry::projectionType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::Projection g;
        g.valid(layer, inputs);
        std::vector<float> dw;
        std::vector<std::vector<float>> gi;
        if (!CudaNativeOps::projection(inputs, gi, layer, g, grad_outputs[0], &dw))
            return false;
        if (!RuntimeGradientCommit::finite(gi))
            return false;
        if (g.mode == 4 && g.bias) {
            std::vector<float> db(dw.end() - g.dim, dw.end());
            dw.resize(dw.size() - g.dim);
            if (!cuda_accumulate_parameters(layer, dw, db))
                return false;
        } else if (!cuda_accumulate_parameters(layer, dw, {}))
            return false;
        grad_inputs = std::move(gi);
        return true;
    }
    if (layer.type_enum == LayerType::LayerNorm || layer.type_enum == LayerType::RMSNorm) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        std::vector<float> gi, dw, db;
        if (!CudaNativeOps::row_norm(*inputs[0], layer, gi, grad_outputs[0], &dw, &db))
            return false;
        if (!RuntimeGradientCommit::finite(gi) ||
            (!dw.empty() && !cuda_accumulate_parameters(layer, dw, db)))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    if (CudaOperationGeometry::poolType(layer.type_enum) ||
        CudaOperationGeometry::movementType(layer.type_enum)) {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        if (CudaOperationGeometry::poolType(layer.type_enum)) {
            CudaOperationGeometry::Pool g;
            g.valid(layer, inputs[0]->size());
            grad_inputs.resize(1);
            return CudaNativeOps::pool(*inputs[0], grad_inputs[0], g, grad_outputs[0]);
        }
        if (layer.type_enum == LayerType::Constant) {
            if (layer.trainable_parameter) {
                if (!cuda_accumulate_parameters(layer, *grad_outputs[0], {}))
                    return false;
            }
            grad_inputs.clear();
            return true;
        }
        CudaOperationGeometry::Movement g;
        g.valid(layer, inputs);
        g.sizes.clear();
        for (auto *x : inputs)
            g.sizes.push_back(x->size());
        return CudaNativeOps::movement(grad_outputs, grad_inputs, layer, g, true);
    }
    switch (layer.type_enum) {
    case LayerType::Linear: {
        if (!config_.linear_enabled)
            return false;
        const std::vector<float> &x = *inputs[0];
        const std::vector<float> &go = *grad_outputs[0];

        const int in_f = layer.in_features;
        const int out_f = layer.out_features;
        const int batch = (layer.seq_len > 0) ? layer.seq_len
                                              : (in_f > 0 ? static_cast<int>(x.size()) / in_f : 0);
        if (batch <= 0 || in_f <= 0 || out_f <= 0)
            return false;

        const size_t x_elems = static_cast<size_t>(batch) * static_cast<size_t>(in_f);
        const size_t go_elems = static_cast<size_t>(batch) * static_cast<size_t>(out_f);
        const size_t w_elems = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);
        if (x.size() != x_elems || go.size() != go_elems)
            return false;

        const float *w = layer.getWeights();
        if (!w || layer.getWeightsSize() < w_elems)
            return false;

        std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
        auto &d_x = impl_->linear_scratch[0];
        auto &d_w = impl_->linear_scratch[1];
        auto &d_go = impl_->linear_scratch[2];
        auto &d_gx = impl_->linear_scratch[3];
        auto &d_gw = impl_->linear_scratch[4];
        if (!d_x.alloc(x_elems * sizeof(float)))
            return false;
        if (!d_go.alloc(go_elems * sizeof(float)))
            return false;
        if (!d_w.alloc(w_elems * sizeof(float)))
            return false;
        if (!d_gx.alloc(x_elems * sizeof(float)))
            return false;
        if (!d_gw.alloc(w_elems * sizeof(float)))
            return false;
        if (!d_x.copyFromHost(x.data(), x_elems * sizeof(float)))
            return false;
        if (!d_go.copyFromHost(go.data(), go_elems * sizeof(float)))
            return false;
        if (!d_w.copyFromHost(w, w_elems * sizeof(float)))
            return false;

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // grad_input = grad_out * W
        if (cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_N, in_f, batch, out_f, &alpha,
                        reinterpret_cast<const float *>(d_w.ptr), in_f,
                        reinterpret_cast<const float *>(d_go.ptr), out_f, &beta,
                        reinterpret_cast<float *>(d_gx.ptr), in_f) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        // grad_W = grad_out^T * X
        if (cublasSgemm(impl_->handle, CUBLAS_OP_N, CUBLAS_OP_T, in_f, out_f, batch, &alpha,
                        reinterpret_cast<const float *>(d_x.ptr), in_f,
                        reinterpret_cast<const float *>(d_go.ptr), out_f, &beta,
                        reinterpret_cast<float *>(d_gw.ptr), in_f) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }

        std::vector<float> grad_x(x_elems);
        std::vector<float> grad_w(w_elems, 0.0f);
        if (!d_gx.copyToHost(grad_x.data(), x_elems * sizeof(float)))
            return false;
        if (!d_gw.copyToHost(grad_w.data(), w_elems * sizeof(float)))
            return false;

        std::vector<float> bias_gradient;
        if (layer.use_bias && layer.getWeightsSize() >= w_elems + static_cast<size_t>(out_f)) {
            bias_gradient.assign(out_f, 0.f);
            for (int b = 0; b < batch; ++b)
                for (int o = 0; o < out_f; ++o)
                    bias_gradient[o] += go[static_cast<size_t>(b) * out_f + o];
        }
        if (!RuntimeGradientCommit::finite(grad_x) ||
            !cuda_accumulate_parameters(layer, grad_w, bias_gradient))
            return false;
        grad_inputs = {std::move(grad_x)};
        return true;
    }

    case LayerType::MatMul:
    case LayerType::BatchMatMul: {
        if (!config_.linear_enabled)
            return false;
        if (inputs.size() < 2 || !inputs[1])
            return false;

        const std::vector<float> &A = *inputs[0];
        const std::vector<float> &B = *inputs[1];
        const std::vector<float> &go = *grad_outputs[0];
        const int M = layer.in_features;
        const int K = layer.out_features;
        const int N = layer.embed_dim;
        const int batches = (layer.type_enum == LayerType::BatchMatMul) ? layer.seq_len : 1;
        if (M <= 0 || K <= 0 || N <= 0 || batches <= 0)
            return false;

        const size_t a_batch = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t b_batch = static_cast<size_t>(K) * static_cast<size_t>(N);
        const size_t c_batch = static_cast<size_t>(M) * static_cast<size_t>(N);
        const size_t a_elems = static_cast<size_t>(batches) * a_batch;
        const size_t b_elems = static_cast<size_t>(batches) * b_batch;
        const size_t c_elems = static_cast<size_t>(batches) * c_batch;
        if (A.size() != a_elems || B.size() != b_elems || go.size() != c_elems)
            return false;

        std::lock_guard<std::mutex> scratch_lock(impl_->linear_scratch_mutex);
        auto &d_a = impl_->linear_scratch[0];
        auto &d_b = impl_->linear_scratch[1];
        auto &d_go = impl_->linear_scratch[2];
        auto &d_ga = impl_->linear_scratch[3];
        auto &d_gb = impl_->linear_scratch[4];
        if (!d_a.alloc(a_elems * sizeof(float)))
            return false;
        if (!d_b.alloc(b_elems * sizeof(float)))
            return false;
        if (!d_go.alloc(c_elems * sizeof(float)))
            return false;
        if (!d_ga.alloc(a_elems * sizeof(float)))
            return false;
        if (!d_gb.alloc(b_elems * sizeof(float)))
            return false;
        if (!d_a.copyFromHost(A.data(), a_elems * sizeof(float)))
            return false;
        if (!d_b.copyFromHost(B.data(), b_elems * sizeof(float)))
            return false;
        if (!d_go.copyFromHost(go.data(), c_elems * sizeof(float)))
            return false;

        const float alpha = 1.0f;
        const float beta = 0.0f;
        // dA^T = B * dC^T; dB^T = dC^T * A.
        if (cublasSgemmStridedBatched(
                impl_->handle, CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha,
                reinterpret_cast<const float *>(d_b.ptr), N, static_cast<long long>(b_batch),
                reinterpret_cast<const float *>(d_go.ptr), N, static_cast<long long>(c_batch),
                &beta, reinterpret_cast<float *>(d_ga.ptr), K, static_cast<long long>(a_batch),
                batches) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (cublasSgemmStridedBatched(
                impl_->handle, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha,
                reinterpret_cast<const float *>(d_go.ptr), N, static_cast<long long>(c_batch),
                reinterpret_cast<const float *>(d_a.ptr), K, static_cast<long long>(a_batch), &beta,
                reinterpret_cast<float *>(d_gb.ptr), N, static_cast<long long>(b_batch),
                batches) != CUBLAS_STATUS_SUCCESS)
            return false;

        grad_inputs.resize(2);
        grad_inputs[0].resize(a_elems);
        grad_inputs[1].resize(b_elems);
        if (!d_ga.copyToHost(grad_inputs[0].data(), a_elems * sizeof(float)))
            return false;
        if (!d_gb.copyToHost(grad_inputs[1].data(), b_elems * sizeof(float)))
            return false;
        return true;
    }

    case LayerType::Add:
    case LayerType::Subtract:
    case LayerType::Multiply:
    case LayerType::Divide: {
        if (!config_.linear_enabled)
            return false;
        if (inputs.size() < 2 || !inputs[1])
            return false;
        const std::vector<float> &a = *inputs[0];
        const std::vector<float> &b = *inputs[1];
        const std::vector<float> &go = *grad_outputs[0];
        if (a.empty() || a.size() != b.size() || go.size() != a.size())
            return false;

        int op_code = 0;
        if (!RuntimeLayerOps::resolveBinaryOp(layer.type_enum, op_code))
            return false;
        const CudaBinaryOp op = static_cast<CudaBinaryOp>(op_code);

        grad_inputs.resize(2);
        return cuda_run_binary_backward(impl_->linear_scratch, impl_->linear_scratch_mutex, a, b,
                                        go, grad_inputs[0], grad_inputs[1], op);
    }

    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::Sigmoid:
    case LayerType::Tanh:
    case LayerType::SiLU:
    case LayerType::GELU:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish: {
        if (!config_.linear_enabled)
            return false;
        const std::vector<float> &in = *inputs[0];
        const std::vector<float> &go = *grad_outputs[0];
        if (in.empty() || go.size() != in.size())
            return false;

        int op_code = 0;
        float alpha = 0.01f;
        if (!RuntimeLayerOps::resolveUnaryOp(layer.type_enum, layer, op_code, alpha))
            return false;
        const CudaUnaryOp op = static_cast<CudaUnaryOp>(op_code);

        grad_inputs.resize(1);
        return cuda_run_unary_backward(impl_->linear_scratch, impl_->linear_scratch_mutex, in, go,
                                       grad_inputs[0], op, alpha);
    }

    case LayerType::Conv2d: {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        const auto &x = *inputs[0];
        const auto &go = *grad_outputs[0];
        CudaOperationGeometry::Conv shape;
        if (!shape.valid(layer, x.size()))
            return false;
        std::vector<float> gi, gw, gb;
        if (!CudaNativeOps::conv_backward(impl_->handle, x, go, layer.getWeights(), shape.ic,
                                          shape.oc, shape.h, shape.w, shape.k, shape.stride,
                                          shape.pad, shape.dilation, shape.oh, shape.ow,
                                          layer.use_bias, gi, gw, gb))
            return false;
        if (!RuntimeGradientCommit::finite(gi) || !cuda_accumulate_parameters(layer, gw, gb))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    case LayerType::InstanceNorm2d:
    case LayerType::GroupNorm: {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        const auto &x = *inputs[0];
        CudaOperationGeometry::Norm shape;
        if (!shape.valid(layer, x.size()))
            return false;
        std::vector<float> gi, gw, gb;
        if (!CudaNativeOps::groupnorm(x, layer.affine ? layer.getWeights() : nullptr,
                                      layer.getWeightsSize(), shape.channels, shape.spatial,
                                      shape.groups, layer.eps, layer.affine && layer.use_bias, gi,
                                      grad_outputs[0], &gw, &gb))
            return false;
        if (!RuntimeGradientCommit::finite(gi) ||
            (layer.affine && !cuda_accumulate_parameters(layer, gw, gb)))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    case LayerType::UpsampleNearest:
    case LayerType::UpsampleBicubic:
    case LayerType::UpsampleBilinear: {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        CudaOperationGeometry::Resize shape;
        if (!shape.valid(layer, inputs[0]->size()))
            return false;
        std::vector<float> gi;
        if (!CudaNativeOps::resize(*grad_outputs[0], gi, shape.c, shape.ih, shape.iw, shape.oh,
                                   shape.ow, shape.sh, shape.sw,
                                   layer.type_enum == LayerType::UpsampleBilinear, true))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    case LayerType::Softmax:
    case LayerType::LogSoftmax: {
        if (!runtimeCapabilityIsNative(
                queryBackwardOperationCapability(layer, inputs, grad_outputs, training)))
            return false;
        int size = 0, inner = 0;
        if (!cuda_axis_geometry(*inputs[0], layer, size, inner))
            return false;
        std::vector<float> gi;
        if (!CudaNativeOps::softmax(*inputs[0], gi, size, inner,
                                    layer.type_enum == LayerType::LogSoftmax, grad_outputs[0]))
            return false;
        grad_inputs = {std::move(gi)};
        return true;
    }
    case LayerType::LayerNorm:
    case LayerType::RMSNorm:
        if (!config_.norm_enabled)
            return false;
        break;
    case LayerType::SelfAttention:
    case LayerType::MultiHeadAttention:
    case LayerType::CrossAttention:
        if (!config_.attention_enabled)
            return false;
        break;
    case LayerType::MaxPool2d:
    case LayerType::MaxPool1d:
    case LayerType::AvgPool2d:
    case LayerType::AvgPool1d:
    case LayerType::GlobalAvgPool2d:
    case LayerType::AdaptiveAvgPool2d:
        break;
    default:
        return false;
    }

#endif // ENABLE_CUDA

#ifdef ENABLE_CUDA
    return false;
#else
    return RuntimeLayerDispatch::cpu_backward_layer(inputs, grad_outputs, grad_inputs, layer,
                                                    training);
#endif
}

bool CudaRuntime::supportsOptimizer() const {
#ifdef ENABLE_CUDA
    return isInitialized() && !config_.disabled;
#else
    return false;
#endif
}
bool CudaRuntime::optimizerStep(const RuntimeOptimizerRequest &request) {
#ifdef ENABLE_CUDA
    if (!supportsOptimizer() ||
        (!optimizerDeviceSizeFits(request) || !optimizerRequestValid(request)) ||
        cudaSetDevice(config_.device_index) != cudaSuccess)
        return false;
    auto memory = optimizerPack(request, true);
    auto args = optimizerParameters(request, true);
    std::lock_guard<std::mutex> lock(impl_->training_scratch_mutex);
    auto &data = impl_->training_scratch[0];
    auto &parameters = impl_->training_scratch[1];
    if (!data.alloc(memory.size() * 4) || !parameters.alloc(args.size() * 4) ||
        !data.copyFromHost(memory.data(), optimizerInputCount(args) * sizeof(float)) ||
        !parameters.copyFromHost(args.data(), args.size() * 4))
        return false;
    const int n = int(request.count);
    std::vector<int> passes{0};
    if (args[2] == 4 || args[2] == 8) {
        passes.push_back(1);
        passes.push_back(3);
        passes.push_back(2);
    }
    for (int pass : passes) {
        mimir_optimizer<<<pass == 3 ? 1 : (n + 255) / 256, 256>>>(
            static_cast<float *>(data.ptr), static_cast<int *>(parameters.ptr), pass);
        if (cudaGetLastError() != cudaSuccess)
            return false;
    }
    const size_t result_count = optimizerResultCount(args);
    if (!data.copyToHost(memory.data(), result_count * sizeof(float)))
        return false;
    return optimizerCommit(request, memory, true);
#else
    (void)request;
    return false;
#endif
}

#include "runtimes/losses/LossDispatch.hpp"
bool CudaRuntime::reconstructionLoss(const RuntimeLossGrad::Request &r,
                                     RuntimeLossGrad::LossWithGrad &out) {
#ifdef ENABLE_CUDA
    if (!supportsReconstructionLoss() || !RuntimeLossGrad::deviceSizeFits(r) ||
        cudaSetDevice(config_.device_index) != cudaSuccess)
        return false;
    auto memory = RuntimeLossGrad::pack(r);
    auto args = RuntimeLossGrad::parameters(r);
    std::lock_guard<std::mutex> lock(impl_->training_scratch_mutex);
    auto &data = impl_->training_scratch[0];
    auto &parameters = impl_->training_scratch[1];
    if (!data.alloc(memory.size() * 4) || !parameters.alloc(args.size() * 4) ||
        !data.copyFromHost(memory.data(), memory.size() * 4) ||
        !parameters.copyFromHost(args.data(), args.size() * 4))
        return false;
    for (int pass : RuntimeLossGrad::passes(args)) {
        mimir_reconstruction<<<pass == 91 ? 1 : (args[1] + 255) / 256, 256>>>(
            static_cast<float *>(data.ptr), static_cast<int *>(parameters.ptr), pass);
        if (cudaGetLastError() != cudaSuccess)
            return false;
    }
    if (!data.copyToHost(memory.data(), memory.size() * 4))
        return false;
    return RuntimeLossGrad::unpack(r, memory, out);
#else
    (void)r;
    (void)out;
    return false;
#endif
}

RuntimeCapabilityLevel
CudaRuntime::queryPointwiseFusionCapability(const std::vector<const Layer *> &chain, bool backward,
                                            bool) const {
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
    if (isInitialized() && !config_.disabled && config_.linear_enabled &&
        Mimir::GpuFusion::supported(chain, backward))
        return RuntimeCapabilityLevel::NativeOptimized;
#endif
    (void)chain;
    (void)backward;
    return RuntimeCapabilityLevel::Unsupported;
}

bool CudaRuntime::pointwiseFusionForward(const std::vector<const Layer *> &chain,
                                         const std::vector<float> &input,
                                         std::vector<std::vector<float>> &output, bool retain,
                                         bool training) {
    return producerFusionForward(chain, {&input}, output, retain, training);
}
bool CudaRuntime::producerFusionForward(const std::vector<const Layer *> &chain,
                                        const std::vector<const std::vector<float> *> &inputs,
                                        std::vector<std::vector<float>> &output, bool retain,
                                        bool training) {
    if (inputs.empty() || !inputs[0] || inputs.size() > 2 || (inputs.size() == 2 && !inputs[1]))
        return false;
    const auto &input = *inputs[0];
    const auto *kv = inputs.size() == 2 ? inputs[1] : nullptr;

#if defined(ENABLE_CUDA) && defined(__CUDACC__)
    if (!runtimeCapabilityIsNative(queryPointwiseFusionCapability(chain, false, training)) ||
        !Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(input.size(), config_.linear_min_ops))
        return false;
    Mimir::GpuFusion::Program program;
    if (!program.prepare(chain, input, retain, nullptr, kv, training))
        return false;
    if (program.n) {
        std::lock_guard<std::mutex> lock(impl_->linear_scratch_mutex);
        auto &buffer = impl_->linear_scratch[0];
        const size_t bytes = program.memory.size() * sizeof(float);
        if (!buffer.alloc(bytes) ||
            !buffer.copyFromHost(program.memory.data(), size_t(program.output) * sizeof(float)))
            return false;
        auto *data = static_cast<float *>(buffer.ptr);
        for (size_t stage = 0; stage < program.preparations.size(); ++stage) {
            const auto preparation = program.preparations[stage];
            const int count = preparation.first, work = preparation.second;
            const int blocks = (count + 255) / 256;
            if (program.producer_kind == 22)
                fusion_norm_statistics<<<blocks, 256>>>(
                    data + program.input, data + program.operations, program.stages, count, work);
            else if (stage == 0)
                fusion_attention_project<<<blocks, 256>>>(
                    data + program.input, data + program.operations, program.stages, count, work);
            else if (stage == 1)
                fusion_attention_probabilities<<<blocks, 256>>>(
                    data + program.input, data + program.operations, program.stages, count, work);
            else
                fusion_attention_context<<<blocks, 256>>>(
                    data + program.input, data + program.operations, program.stages, count, work);
        }
        const int blocks = (program.n + 255) / 256;
        pointwise_fusion_forward<<<blocks, 256>>>(data + program.input, data + program.operations,
                                                  data + program.output, program.n, program.stages,
                                                  program.retain);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(program.memory.data() + program.output, data + program.output,
                       program.output_count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
    }
    program.forwardResult(output);
    return true;
#else
    (void)chain;
    (void)input;
    (void)output;
    (void)retain;
    (void)training;
    return false;
#endif
}

bool CudaRuntime::pointwiseFusionBackward(const std::vector<const Layer *> &chain,
                                          const std::vector<const std::vector<float> *> &inputs,
                                          const std::vector<float> &input,
                                          std::vector<float> &output) {
#if defined(ENABLE_CUDA) && defined(__CUDACC__)
    if (!runtimeCapabilityIsNative(queryPointwiseFusionCapability(chain, true, true)) ||
        !Mimir::Planning::ExecutionPolicy::runtimeWorkAllowed(input.size(), config_.linear_min_ops))
        return false;
    Mimir::GpuFusion::Program program;
    if (!program.prepare(chain, input, false, &inputs))
        return false;
    if (program.n) {
        std::lock_guard<std::mutex> lock(impl_->linear_scratch_mutex);
        auto &buffer = impl_->linear_scratch[0];
        const size_t bytes = program.memory.size() * sizeof(float);
        if (!buffer.alloc(bytes) ||
            !buffer.copyFromHost(program.memory.data(), size_t(program.output) * sizeof(float)))
            return false;
        auto *data = static_cast<float *>(buffer.ptr);
        const int blocks = (program.n + 255) / 256;
        pointwise_fusion_backward<<<blocks, 256>>>(data + program.input, data + program.snapshots,
                                                   data + program.operations, data + program.output,
                                                   program.n, program.stages);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(program.memory.data() + program.output, data + program.output,
                       program.output_count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
    }
    program.backwardResult(output);
    return true;
#else
    (void)chain;
    (void)input;
    (void)output;
    (void)inputs;
    return false;
#endif
}

Mimir::GpuMemory::ParameterTransferStatistics CudaRuntime::parameterTransferStatistics() const {
#ifdef ENABLE_CUDA
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->linear_scratch_mutex);
        return impl_->parameter_cache.statistics();
    }
#endif
    return {};
}
