#pragma once
#include "Layers.hpp"
#include <climits>
#include <cmath>

namespace PortableLayerGeometry {
// Forward and its adjoint must use the same normalized trailing dimension.
inline int rowNormWidth(const Layer &layer, size_t count, bool backward) {
    (void)backward;
    if (count > INT_MAX)
        return 0;
    if (layer.in_features > 0)
        return layer.in_features;
    if (layer.type_enum == LayerType::RMSNorm) {
        if (layer.embed_dim > 0)
            return layer.embed_dim;
        if (!layer.shape.empty() && layer.shape.back() > 0)
            return layer.shape.back();
        if (!layer.target_shape.empty() && layer.target_shape.back() > 0)
            return layer.target_shape.back();
    }
    return static_cast<int>(count);
}
inline bool rowNormFits(const Layer &layer, size_t count, bool backward) {
    const int width = rowNormWidth(layer, count, backward);
    if (width <= 0 || count % static_cast<size_t>(width) || !std::isfinite(layer.eps) ||
        layer.eps <= 0)
        return false;
    if (!backward && layer.type_enum == LayerType::LayerNorm && layer.affine)
        return layer.getWeights() &&
               layer.getWeightsSize() >= static_cast<size_t>(width) * (layer.use_bias ? 2 : 1);
    // RMSNorm fills missing gamma coefficients with 1 in both passes. Its
    // derivative only writes coefficients that exist in the parameter block.
    return true;
}
}
