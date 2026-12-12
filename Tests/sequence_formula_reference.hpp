#pragma once
#include "LayerTypes.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Independent scalar definitions used only by mathematical regression tests.
namespace FormulaReference {
using Vec = std::vector<double>;
inline double sigmoid(double x) { return 1. / (1. + std::exp(-x)); }
inline Vec recurrent_reference(LayerType type, int T, int I, int H, bool bias, const Vec &x,
                               const Vec &w) {
    const int gates = type == LayerType::RNN ? 1 : (type == LayerType::GRU ? 3 : 4);
    const int recur = gates * H * I, bi = recur + gates * H * H, bh = bi + gates * H;
    Vec output(T * H), hidden(H), cell(H);
    for (int t = 0; t < T; ++t) {
        Vec pre(gates * H), next(H), reset(H);
        for (int gate = 0; gate < gates; ++gate)
            for (int h = 0; h < H; ++h) {
                int row = gate * H + h;
                if (bias)
                    pre[row] = w[bi + row] + w[bh + row];
                for (int i = 0; i < I; ++i)
                    pre[row] += w[row * I + i] * x[t * I + i];
                if (type != LayerType::GRU || gate != 2)
                    for (int k = 0; k < H; ++k)
                        pre[row] += w[recur + row * H + k] * hidden[k];
            }
        if (type == LayerType::GRU) {
            for (int h = 0; h < H; ++h)
                reset[h] = sigmoid(pre[h]);
            for (int h = 0; h < H; ++h) {
                for (int k = 0; k < H; ++k)
                    pre[2 * H + h] += w[recur + (2 * H + h) * H + k] * reset[k] * hidden[k];
                double z = sigmoid(pre[H + h]);
                next[h] = z * hidden[h] + (1. - z) * std::tanh(pre[2 * H + h]);
            }
        } else if (type == LayerType::LSTM) {
            for (int h = 0; h < H; ++h) {
                cell[h] =
                    sigmoid(pre[H + h]) * cell[h] + sigmoid(pre[h]) * std::tanh(pre[2 * H + h]);
                next[h] = sigmoid(pre[3 * H + h]) * std::tanh(cell[h]);
            }
        } else
            for (int h = 0; h < H; ++h)
                next[h] = std::tanh(pre[h]);
        hidden = next;
        std::copy(next.begin(), next.end(), output.begin() + t * H);
    }
    return output;
}

template <class Geometry>
inline Vec attention_reference(const Geometry &g, const Vec &x, const Vec &kv, const Vec &w) {
    const int D = g.ed, H = g.heads, A = D / H;
    Vec q(g.q * D), k(g.k * D), v(g.k * D), ctx(g.q * D), out(g.q * D);
    for (int part = 0; part < 3; ++part) {
        Vec &projected = part == 0 ? q : (part == 1 ? k : v);
        const Vec &input = g.cross && part ? kv : x;
        int width = g.cross && part ? g.ked : D, steps = part ? g.k : g.q;
        for (int t = 0; t < steps; ++t)
            for (int d = 0; d < D; ++d) {
                double value = !g.cross && g.qbias >= 0 ? w[g.qbias + part * D + d] : 0.;
                for (int f = 0; f < width; ++f) {
                    int wi = g.cross ? (part ? D * D + f * 2 * D + (part - 1) * D + d : f * D + d)
                                     : (part * D + d) * D + f;
                    value += input[t * width + f] * w[wi];
                }
                projected[t * D + d] = value;
            }
    }
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < g.q; ++t) {
            Vec scores(g.k, -std::numeric_limits<double>::infinity());
            double max = -std::numeric_limits<double>::infinity(), total = 0;
            for (int j = 0; j < g.k; ++j)
                if (!g.causal || j <= t) {
                    scores[j] = 0.;
                    for (int d = 0; d < A; ++d)
                        scores[j] += q[t * D + h * A + d] * k[j * D + h * A + d];
                    scores[j] /= std::sqrt(double(A));
                    max = std::max(max, scores[j]);
                }
            for (double &s : scores) {
                s = std::exp(s - max);
                total += s;
            }
            for (int d = 0; d < A; ++d)
                for (int j = 0; j < g.k; ++j)
                    ctx[t * D + h * A + d] += scores[j] / total * v[j * D + h * A + d];
        }
    for (int t = 0; t < g.q; ++t)
        for (int d = 0; d < D; ++d) {
            out[t * D + d] = g.obias >= 0 ? w[g.obias + d] : 0.;
            for (int f = 0; f < D; ++f)
                out[t * D + d] += ctx[t * D + f] * w[g.mainParameters - D * D + f * D + d];
        }
    return out;
}
} // namespace FormulaReference
