#include "LowRankAdapter.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Mimir::Adapters {
namespace {
constexpr double norm_epsilon = 1e-12;
void validate(const LowRankAdapter &p) {
    auto product = [](size_t x, size_t y) {
        if (!x || !y || x > std::numeric_limits<size_t>::max() / sizeof(float) / y)
            throw std::invalid_argument("Invalid adapter dimensions");
        return x * y;
    };
    if (p.base.size() != product(p.rows, p.cols) || p.a.size() != product(p.rank, p.cols) ||
        p.b.size() != product(p.rows, p.rank) || !std::isfinite(p.alpha) || p.alpha <= 0.f ||
        (p.dora ? p.magnitude.size() != p.rows : !p.magnitude.empty()))
        throw std::invalid_argument("Invalid low rank adapter state");
}
std::vector<double> direction(const LowRankAdapter &p, size_t row) {
    std::vector<double> d(p.cols);
    const double scale = double(p.alpha) / double(p.rank);
    for (size_t j = 0; j < p.cols; ++j) {
        double delta = 0.;
        for (size_t k = 0; k < p.rank; ++k)
            delta += double(p.b[row * p.rank + k]) * p.a[k * p.cols + j];
        d[j] = double(p.base[p.transposed ? j * p.rows + row : row * p.cols + j]) + scale * delta;
    }
    return d;
}
}

void LowRankAdapter::compose(float *packed) const {
    validate(*this);
    if (!packed)
        throw std::invalid_argument("Missing adapter destination");
    for (size_t i = 0; i < rows; ++i) {
        const auto d = direction(*this, i);
        double scale = 1.;
        if (dora) {
            double square = 0.;
            for (double v : d)
                square += v * v;
            scale = double(magnitude[i]) / std::max(std::sqrt(square), norm_epsilon);
        }
        for (size_t j = 0; j < cols; ++j) {
            const float value = static_cast<float>(d[j] * scale);
            if (!std::isfinite(value))
                throw std::runtime_error("Non-finite adapter effective weight");
            packed[offset + (transposed ? j * rows + i : i * cols + j)] = value;
        }
    }
}

void LowRankAdapter::differentiate(const float *packed_gradient) {
    validate(*this);
    if (!packed_gradient)
        throw std::invalid_argument("Missing adapter gradient");
    std::vector<double> ga(a.size(), 0.), gb(b.size(), 0.);
    grad_magnitude.assign(magnitude.size(), 0.f);
    const double scale = double(alpha) / double(rank);
    for (size_t i = 0; i < rows; ++i) {
        auto d = direction(*this, i);
        double square = 0., dot = 0.;
        for (size_t j = 0; j < cols; ++j) {
            square += d[j] * d[j];
            dot +=
                double(packed_gradient[offset + (transposed ? j * rows + i : i * cols + j)]) * d[j];
        }
        const double raw_norm = std::sqrt(square), norm = std::max(raw_norm, norm_epsilon);
        if (dora)
            grad_magnitude[i] = static_cast<float>(dot / norm);
        for (size_t j = 0; j < cols; ++j) {
            double derivative =
                packed_gradient[offset + (transposed ? j * rows + i : i * cols + j)];
            if (dora)
                derivative =
                    double(magnitude[i]) / norm *
                    (derivative - (raw_norm > norm_epsilon ? d[j] * dot / (norm * norm) : 0.));
            for (size_t k = 0; k < rank; ++k) {
                ga[k * cols + j] += scale * double(b[i * rank + k]) * derivative;
                gb[i * rank + k] += scale * double(a[k * cols + j]) * derivative;
            }
        }
    }
    grad_a.assign(ga.begin(), ga.end());
    grad_b.assign(gb.begin(), gb.end());
}

} // namespace Mimir::Adapters
