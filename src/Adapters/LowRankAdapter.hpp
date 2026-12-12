#pragma once

#include <cstddef>
#include <string>
#include <vector>

class Model;

namespace Mimir::Adapters {

// Factors use logical [out,in] coordinates; transposed tracks host storage.
// The original matrix is immutable; only A, B and DoRA magnitude are optimized.
struct LowRankAdapter {
    std::string layer_name, component;
    size_t offset = 0, rows = 0, cols = 0, rank = 0;
    float alpha = 1.f;
    bool dora = false;
    bool transposed = false; // Physical base/gradient storage is [in,out].
    std::vector<float> base, a, b, magnitude;
    std::vector<float> grad_a, grad_b, grad_magnitude;

    void compose(float* packed) const;
    void differentiate(const float* packed_gradient);
};

// Includes every original parameter, including unadapted layers and biases.
std::string baseFingerprint(const Model& model);

} // namespace Mimir::Adapters
