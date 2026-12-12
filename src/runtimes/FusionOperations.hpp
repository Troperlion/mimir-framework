#pragma once
#include "Layers.hpp"
#include "runtimes/LayerOps.hpp"
#include "runtimes/PrimerGeometry.hpp"

// One capability catalogue for planner, CPU, CUDA/HIP and portable kernels.
// These are elementwise operations only: reductions and multi-input edges keep
// their own dependency barriers, even inside a logical planner fusion group.
namespace Mimir::FusionOperations {
inline bool producer(LayerType type) {
    switch (type) {
    case LayerType::Linear:
    case LayerType::Conv2d:
    case LayerType::Conv1d:
    case LayerType::ConvTranspose2d:
    case LayerType::DepthwiseConv2d:
    case LayerType::LayerNorm:
    case LayerType::RMSNorm:
    case LayerType::GroupNorm:
    case LayerType::InstanceNorm2d:
    case LayerType::BatchNorm1d:
    case LayerType::BatchNorm2d:
    case LayerType::SelfAttention:
    case LayerType::MultiHeadAttention:
    case LayerType::CrossAttention:
        return true;
    default:
        return false;
    }
}
inline bool attention(LayerType type) {
    return type == LayerType::SelfAttention || type == LayerType::MultiHeadAttention ||
           type == LayerType::CrossAttention;
}
inline bool passthrough(LayerType type) {
    return type == LayerType::Identity || type == LayerType::Flatten ||
           type == LayerType::Reshape || type == LayerType::View;
}
inline bool resolve(const Layer &layer, int &opcode, float &alpha) {
    if (passthrough(layer.type_enum)) {
        opcode = 10;
        alpha = .01f;
        return true;
    }
    const int primer = RuntimePrimer::unaryCode(layer.type_enum);
    if (primer >= 0) {
        opcode = 11 + primer;
        alpha = .01f;
        return true;
    }
    return RuntimeLayerOps::resolveUnaryOp(layer.type_enum, layer, opcode, alpha);
}
inline bool supports(LayerType type) {
    if (passthrough(type) || RuntimePrimer::unaryCode(type) >= 0)
        return true;
    switch (type) {
    case LayerType::Identity:
    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::GELU:
    case LayerType::SiLU:
    case LayerType::Tanh:
    case LayerType::Sigmoid:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish:
        return true;
    default:
        return false;
    }
}
}
