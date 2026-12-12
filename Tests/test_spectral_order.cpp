#include "runtimes/losses/LossDispatch.hpp"
#include "runtimes/cpu/SimdDispatch.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <array>

struct Basis {
    int n;
    std::vector<float> cosine, alpha;
    explicit Basis(int length) : n(length), cosine(size_t(n) * n), alpha(n) {
        const double inv = 1.0 / double(n), pi = 3.1415926535897932384626433832795;
        for (int k = 0; k < n; ++k)
            alpha[k] = float(std::sqrt(k ? 2.0 * inv : inv));
        for (int x = 0; x < n; ++x)
            for (int k = 0; k < n; ++k)
                cosine[size_t(x) * n + k] =
                    float(std::cos((pi * (double(x) + .5) * double(k)) * inv));
    }
};
static std::vector<float> transform(const std::vector<float> &input, int w, int h, int c,
                                    bool inverse) {
    const Basis x(w), y(h);
    std::vector<float> row(size_t(w) * h), col(row.size()), out(input.size());
    for (int channel = 0; channel < c; ++channel) {
        if (!inverse) {
            for (int yy = 0; yy < h; ++yy)
                for (int k = 0; k < w; ++k) {
                    double sum = 0;
                    for (int xx = 0; xx < w; ++xx)
                        sum += double(input[(size_t(yy) * w + xx) * c + channel]) *
                               double(x.cosine[size_t(xx) * w + k]);
                    row[size_t(yy) * w + k] = float(double(x.alpha[k]) * sum);
                }
            for (int xx = 0; xx < w; ++xx)
                for (int k = 0; k < h; ++k) {
                    double sum = 0;
                    for (int yy = 0; yy < h; ++yy)
                        sum +=
                            double(row[size_t(yy) * w + xx]) * double(y.cosine[size_t(yy) * h + k]);
                    col[size_t(k) * w + xx] = float(double(y.alpha[k]) * sum);
                }
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx)
                    out[(size_t(yy) * w + xx) * c + channel] = col[size_t(yy) * w + xx];
        } else {
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx)
                    col[size_t(yy) * w + xx] = input[(size_t(yy) * w + xx) * c + channel];
            for (int xx = 0; xx < w; ++xx)
                for (int yy = 0; yy < h; ++yy) {
                    double sum = 0;
                    for (int k = 0; k < h; ++k)
                        sum += double(y.alpha[k]) * double(col[size_t(k) * w + xx]) *
                               double(y.cosine[size_t(yy) * h + k]);
                    row[size_t(yy) * w + xx] = float(sum);
                }
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx) {
                    double sum = 0;
                    for (int k = 0; k < w; ++k)
                        sum += double(x.alpha[k]) * double(row[size_t(yy) * w + k]) *
                               double(x.cosine[size_t(xx) * w + k]);
                    out[(size_t(yy) * w + xx) * c + channel] = float(sum);
                }
        }
    }
    return out;
}
int main() {
    try {
        for (auto shape : {std::array<int, 3>{1, 1, 1},
                           {3, 5, 2},
                           {17, 9, 3},
                           {31, 32, 1},
                           {64, 65, 3},
                           {129, 17, 4},
                           {257, 129, 1}}) {
            const int w = shape[0], h = shape[1], c = shape[2];
            const size_t n = size_t(w) * h * c;
            std::vector<float> p(n), t(n);
            for (size_t i = 0; i < n; ++i) {
                p[i] = std::sin(float(i) * .13f);
                t[i] = std::cos(float(i) * .17f);
            }
            const auto a = transform(p, w, h, c, false), b = transform(t, w, h, c, false);
            std::vector<float> delta(n);
            double absolute = 0;
            const double inv = 1.0 / double(n);
            for (size_t i = 0; i < n; ++i) {
                const float d = a[i] - b[i];
                absolute += double(std::abs(d));
                delta[i] = float(inv) * (d > 0 ? 1.f : d < 0 ? -1.f : 0.f);
            }
            const double expected = absolute * inv;
            const auto gradient = transform(delta, w, h, c, true);
            for (auto isa : {RuntimeSimd::Isa::Scalar, RuntimeSimd::Isa::AVX2})
                if (RuntimeSimd::supported(isa)) {
                    RuntimeSimd::requestIsa(isa);
                    const auto result = RuntimeLossGrad::Host::spectral_dct_l1_hwc(p, t, w, h, c);
                    if (std::memcmp(&result.loss, &expected, sizeof(double)) ||
                        std::memcmp(result.grad.data(), gradient.data(), n * sizeof(float)))
                        throw std::runtime_error("ordered spectral loss/gradient changed");
                }
        }
        RuntimeSimd::clearIsaRequest();
        std::cout
            << "SPECTRAL_ORDER_EXACT_OK rectangular, channels, tails, scalar, AVX2 and parallel transforms\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
