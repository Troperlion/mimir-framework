#pragma once
#include "FusionOperations.hpp"
#include "cuda/CudaOperationGeometry.hpp"
#include "Planning/ExecutionPolicy.hpp"
#include <array>
#include <cmath>
#include <limits>

namespace Mimir::GpuFusion {
// Scalar metadata and device-owned workspace. All offsets are relative to this
// payload, so portable and vendor kernels consume the identical program.
struct Producer {
    std::vector<float> payload;
    size_t output = 0, groups = 0, projection = 0, context = 0;
    int opcode = 0;
    bool build(const Layer &l, const std::vector<float> &x, const std::vector<float> *kv,
               bool training) {
        constexpr size_t limit = Planning::ExecutionPolicy::Limits::portable_staged_elements;
        if (x.empty() || x.size() > limit)
            return false;
        payload.assign(64, 0.f);
        payload[1] = 64.f;
        auto weights = [&]() {
            if (l.getWeightsSize() > limit - payload.size() ||
                (l.getWeightsSize() && !l.getWeights()))
                return false;
            if (l.getWeightsSize())
                payload.insert(payload.end(), l.getWeights(), l.getWeights() + l.getWeightsSize());
            return true;
        };
        if (FusionOperations::attention(l.type_enum)) {
            CudaOperationGeometry::Attention g;
            if (!g.valid(l, kv ? std::vector<const std::vector<float> *>{&x, kv}
                               : std::vector<const std::vector<float> *>{&x}))
                return false;
            opcode = 24;
            output = g.output;
            projection = size_t(g.q + 2 * g.k) * g.ed;
            context = output;
            const size_t scores = size_t(g.heads) * g.q * g.k;
            const size_t work = projection * std::max(g.ed, g.ked) +
                                scores * (2 * (g.ed / g.heads) + 3) + output * (g.k + g.ed);
            if (work > Planning::ExecutionPolicy::Limits::portable_parallel_invocations ||
                std::max(g.ed, g.ked) >
                    int(Planning::ExecutionPolicy::Limits::portable_reduction_span) ||
                size_t(g.k) * (g.ed / g.heads + 4) >
                    Planning::ExecutionPolicy::Limits::portable_reduction_span ||
                !weights())
                return false;
            payload[2] = g.ed;
            payload[3] = g.ked;
            payload[4] = g.heads;
            payload[5] = g.q;
            payload[6] = g.k;
            payload[7] = g.cross;
            payload[8] = g.causal;
            payload[9] = g.qbias;
            payload[10] = g.obias;
            payload[11] = g.mainParameters;
            const size_t additional = (kv ? kv->size() : 0) + projection + scores + output;
            if (additional > limit - payload.size())
                return false;
            payload[12] = float(payload.size());
            if (kv)
                payload.insert(payload.end(), kv->begin(), kv->end());
            payload[13] = float(payload.size());
            payload.resize(payload.size() + size_t(g.q) * g.ed);
            payload[14] = float(payload.size());
            payload.resize(payload.size() + size_t(g.k) * g.ed);
            payload[15] = float(payload.size());
            payload.resize(payload.size() + size_t(g.k) * g.ed);
            payload[16] = float(payload.size());
            payload.resize(payload.size() + scores);
            payload[17] = float(payload.size());
            payload.resize(payload.size() + output);
        } else if (l.type_enum == LayerType::Conv2d ||
                   CudaOperationGeometry::extendedConvType(l.type_enum)) {
            int mode = 0, ic = std::max(1, l.in_channels), oc = std::max(1, l.out_channels),
                h = l.input_height, w = l.input_width;
            int kh = l.get_kernel_h(), kw = kh, stride = l.get_stride_h(), pad = l.get_pad_h(),
                dilation = std::max(1, l.dilation);
            int oh = 0, ow = 0;
            if (l.type_enum != LayerType::Conv2d) {
                CudaOperationGeometry::ExtendedConv g;
                if (!g.valid(l, x.size()))
                    return false;
                mode = g.mode;
                ic = g.ic;
                oc = g.oc;
                h = g.h;
                w = g.w;
                kh = g.kh;
                kw = g.kw;
                stride = g.stride;
                pad = g.pad;
                oh = g.oh;
                ow = g.ow;
                dilation = 1;
            } else {
                if (h <= 0 || w <= 0 || kh <= 0 || stride <= 0 || pad < 0 ||
                    size_t(ic) * h * w != x.size())
                    return false;
                const int64_t a = int64_t(h) + 2LL * pad - int64_t(dilation) * (kh - 1) - 1,
                              b = int64_t(w) + 2LL * pad - int64_t(dilation) * (kw - 1) - 1;
                if (a < 0 || b < 0 || a / stride + 1 > INT_MAX || b / stride + 1 > INT_MAX)
                    return false;
                oh = int(a / stride + 1);
                ow = int(b / stride + 1);
            }
            const size_t parameters = size_t(oc) * (mode == 2 ? 1 : ic) * kh * kw;
            output = size_t(oc) * oh * ow;
            if (size_t(mode == 2 ? 1 : ic) * kh * kw >
                    Planning::ExecutionPolicy::Limits::portable_reduction_span ||
                output > limit || parameters > limit ||
                l.getWeightsSize() < parameters + (l.use_bias ? oc : 0) ||
                output > Planning::ExecutionPolicy::Limits::portable_parallel_invocations /
                             std::max(size_t(1), size_t(mode == 2 ? 1 : ic) * kh * kw) ||
                !weights())
                return false;
            opcode = 23;
            payload[2] = mode;
            payload[3] = ic;
            payload[4] = oc;
            payload[5] = h;
            payload[6] = w;
            payload[7] = kh;
            payload[8] = kw;
            payload[9] = stride;
            payload[10] = pad;
            payload[11] = dilation;
            payload[12] = oh;
            payload[13] = ow;
            payload[14] = l.use_bias ? float(parameters) : -1.f;
        } else {
            int mode = -1, width = 0, channels = 1, spatial = 1, batch = 1, affine_width = 0;
            bool bias = false, running = false;
            if (!std::isfinite(l.eps) || l.eps < 0.f)
                return false;
            if (l.type_enum == LayerType::LayerNorm || l.type_enum == LayerType::RMSNorm) {
                mode = l.type_enum == LayerType::RMSNorm ? 1 : 0;
                width = l.in_features > 0
                            ? l.in_features
                            : (mode == 1 && l.embed_dim > 0           ? l.embed_dim
                               : mode == 1 && !l.shape.empty()        ? l.shape.back()
                               : mode == 1 && !l.target_shape.empty() ? l.target_shape.back()
                                                                      : int(x.size()));
                affine_width = width;
                bias = mode == 0 && l.use_bias;
            } else if (l.type_enum == LayerType::GroupNorm ||
                       l.type_enum == LayerType::InstanceNorm2d) {
                mode = l.type_enum == LayerType::GroupNorm ? 2 : 3;
                channels = l.in_channels > 0 ? l.in_channels : (mode == 2 ? 64 : 3);
                const int h = l.input_height > 0 ? l.input_height : 32,
                          w = l.input_width > 0 ? l.input_width : 32;
                if (h <= 0 || w <= 0 || int64_t(h) * w > INT_MAX)
                    return false;
                spatial = h * w;
                const int count = mode == 3 ? channels : l.num_groups;
                if (count <= 0 || channels % count || x.size() % (size_t(channels) * spatial))
                    return false;
                batch = int(x.size() / (size_t(channels) * spatial));
                if (mode == 3 && batch != 1)
                    return false;
                width = channels / count * spatial;
                affine_width = channels;
                bias = mode == 3 || l.use_bias;
            } else if (CudaOperationGeometry::batchNormType(l.type_enum)) {
                mode = 4;
                CudaOperationGeometry::BatchNorm g;
                if (!g.valid(l, x.size()))
                    return false;
                channels = g.channels;
                spatial = g.spatial;
                batch = g.batch;
                width = batch * spatial;
                affine_width = channels;
                bias = g.bias;
                running = !training && g.running;
            }
            if (mode < 0 || width <= 0 ||
                size_t(width) > Planning::ExecutionPolicy::Limits::portable_reduction_span ||
                x.size() % size_t(width))
                return false;
            if (l.affine &&
                (!l.getWeights() || l.getWeightsSize() < size_t(affine_width) * (bias ? 2 : 1)))
                return false;
            if (!weights())
                return false;
            opcode = 22;
            output = x.size();
            groups = mode == 4 ? size_t(channels) : x.size() / width;
            if (output > Planning::ExecutionPolicy::Limits::portable_parallel_invocations)
                return false;
            payload[2] = mode;
            payload[3] = width;
            payload[4] = channels;
            payload[5] = spatial;
            payload[6] = affine_width;
            payload[7] = l.affine;
            payload[8] = l.affine && bias ? affine_width : -1;
            payload[9] = l.eps;
            payload[10] = running;
            const size_t more = 2 * groups + (running ? 2 * size_t(channels) : 0);
            if (more > limit - payload.size())
                return false;
            payload[11] = float(payload.size());
            if (running)
                payload.insert(payload.end(), l.running_mean.begin(), l.running_mean.end());
            payload[12] = float(payload.size());
            if (running)
                payload.insert(payload.end(), l.running_var.begin(), l.running_var.end());
            payload[13] = float(groups);
            payload[14] = batch;
            payload[15] = float(payload.size());
            payload.resize(payload.size() + 2 * groups);
        }
        payload[0] = float(opcode);
        return true;
    }
};
}
