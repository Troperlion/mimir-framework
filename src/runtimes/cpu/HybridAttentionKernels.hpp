#pragma once
// Native causal token mixers. The recurrence and derivatives are implemented
// here; this path never invokes an external inference/training framework.
#include "../HybridAttentionGeometry.hpp"
#include "SimdDispatch.hpp"
#include "FiniteCheckDispatch.hpp"
#include "Parallel.hpp"
#include "ReusableScratch.hpp"
#include "Planning/ExecutionPolicy.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <type_traits>

namespace CpuHybridAttention {
using Vec = std::vector<float>;
using RuntimeHybridAttention::Geometry;
inline float sigmoid(float x) {
    return x >= 0.f ? 1.f / (1.f + std::exp(-x)) : std::exp(x) / (1.f + std::exp(x));
}
inline float silu(float x) { return x * sigmoid(x); }
inline float siluGrad(float x) {
    const float s = sigmoid(x);
    return s * (1.f + x * (1.f - s));
}
inline float softplus(float x) { return std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x))); }
inline float decayHazard(float log_scale, float step) {
    // log(softplus(step)) ~ step in the negative tail. Evaluate the
    // product exp(log_scale)*softplus(step) without overflowing either factor.
    const float log_step = step < -20.f ? step : std::log(softplus(step));
    return std::exp(log_scale + log_step);
}
inline float decayRate(float log_scale, float step) {
    return std::exp(-decayHazard(log_scale, step));
}
inline void decayBackward(float log_scale, float step, float rate, float grad, float &dstep,
                          float &dlog_scale) {
    if (rate == 0.f) {
        dstep = 0.f;
        dlog_scale = 0.f;
        return;
    }
    const float common = -(grad * rate) * decayHazard(log_scale, step);
    const float ratio = step < -20.f ? 1.f : sigmoid(step) / softplus(step);
    dstep = common * ratio;
    dlog_scale = common;
}
inline void finite(const Vec &x) {
    if (!Mimir::RuntimeChecks::allFiniteDispatched(x.data(), x.size()))
        throw std::invalid_argument("Non-finite hybrid attention tensor");
}
inline int workers(size_t steps, size_t model) {
    if (Mimir::Planning::ExecutionPolicy::vaeCpuOptimizations())
        return Mimir::Planning::ExecutionPolicy::vaeMatmulWorkers(steps, model, model);
    return Mimir::Planning::ExecutionPolicy::cpuWorkers(
        RuntimeHybridAttention::multiply(steps, model));
}
inline Vec project(const Vec &x, int steps, int input, int output, const float *w) {
    Vec y(size_t(steps) * output);
    RuntimeSimd::matmulTranspose(y.data(), x.data(), w, steps, output, input, false,
                                 workers(steps, input));
    return y;
}
inline void projectBackward(const Vec &x, const Vec &dy, int steps, int input, int output,
                            const float *w, float *dw, Vec &dx) {
    RuntimeSimd::matmulStridedContinue(dw, dy.data(), x.data(), output, input, steps, 1, output,
                                       input, 1, input, false, workers(steps, input));
    RuntimeSimd::matmulStridedContinue(dx.data(), dy.data(), w, steps, input, output, output, 1,
                                       input, 1, input, false, workers(steps, input));
}
inline Vec normalize(const Vec &x, int width, float eps, const float *gamma, bool rms) {
    Vec y(x.size());
    const float factor = rms ? 1.f / float(width) : 1.f;
    RuntimeParallel::forEach(x.size() / size_t(width),
                             workers(x.size() / size_t(width), size_t(width)), [&](size_t row) {
                                 const size_t begin = row * size_t(width);
                                 double square = 0.;
                                 for (int d = 0; d < width; ++d)
                                     square += double(x[begin + d]) * x[begin + d];
                                 const float inv = 1.f / std::sqrt(float(square) * factor + eps);
                                 for (int d = 0; d < width; ++d)
                                     y[begin + d] = x[begin + d] * inv * (gamma ? gamma[d] : 1.f);
                             });
    return y;
}
inline Vec normalizeBackward(const Vec &x, const Vec &dy, int width, float eps, const float *gamma,
                             float *dgamma, bool rms) {
    Vec dx(x.size());
    const float factor = rms ? 1.f / float(width) : 1.f;
    const size_t rows = x.size() / size_t(width);
    Vec inverse(dgamma ? rows : 0);
    RuntimeParallel::forEach(rows, workers(rows, size_t(width)), [&](size_t row) {
        const size_t begin = row * size_t(width);
        double square = 0., dot = 0.;
        for (int d = 0; d < width; ++d) {
            square += double(x[begin + d]) * x[begin + d];
            dot += double(dy[begin + d]) * (gamma ? gamma[d] : 1.f) * x[begin + d];
        }
        const float inv = 1.f / std::sqrt(float(square) * factor + eps);
        if (dgamma)
            inverse[row] = inv;
        for (int d = 0; d < width; ++d)
            dx[begin + d] = inv * (dy[begin + d] * (gamma ? gamma[d] : 1.f) -
                                   x[begin + d] * float(dot) * factor * inv * inv);
    });
    // Each gamma lane owns its reduction. Rows retain the original order.
    if (dgamma)
        RuntimeParallel::forEach(size_t(width), workers(rows, size_t(width)), [&](size_t d) {
            for (size_t row = 0; row < rows; ++row) {
                const size_t i = row * size_t(width) + d;
                dgamma[d] += dy[i] * x[i] * inverse[row];
            }
        });
    return dx;
}

inline void partialRoPE(Vec &x, int steps, int heads, int width, int rotated, float theta,
                        bool inverse = false) {
    Vec denominators(size_t(rotated / 2));
    for (int d = 0; d < rotated / 2; ++d)
        denominators[d] = std::pow(theta, 2.f * float(d) / float(rotated));
    RuntimeParallel::forEach(size_t(steps), workers(steps, heads * width), [&](size_t t) {
        for (int d = 0; d < rotated / 2; ++d) {
            const float angle = float(t) / denominators[d];
            const float c = std::cos(angle), s = std::sin(angle) * (inverse ? -1.f : 1.f);
            for (int h = 0; h < heads; ++h) {
                const size_t a = (t * heads + h) * width + d, b = a + rotated / 2;
                const float v = x[a];
                x[a] = v * c - x[b] * s;
                x[b] = v * s + x[b] * c;
            }
        }
    });
}

inline void queryAttention(const Layer &layer, const Geometry &g, const Vec &x, const Vec *dy,
                           const float *w, Vec &y, Vec *dx, Vec *dw) {
    const int steps = int(x.size() / size_t(g.model)), qw = int(g.q_width), kw = int(g.kv_width),
              hd = g.key_dim;
    const bool backward = dy != nullptr;
    const auto axpy = RuntimeSimd::preparedAxpy(false);
    Vec qraw = project(x, steps, g.model, qw, w + g.qkv),
        gate = project(x, steps, g.model, qw, w + g.z);
    Vec kraw = project(x, steps, g.model, kw, w + g.beta),
        v = project(x, steps, g.model, kw, w + g.alpha);
    Vec q = normalize(qraw, hd, layer.eps, w + g.norm, true),
        k = normalize(kraw, hd, layer.eps, w + g.norm + hd, true);
    partialRoPE(q, steps, g.heads, hd, g.rotary, layer.rope_theta);
    partialRoPE(k, steps, g.kv_heads, hd, g.rotary, layer.rope_theta);
    Vec context(size_t(steps) * qw, 0.f),
        prob(backward ? RuntimeHybridAttention::multiply(
                            RuntimeHybridAttention::multiply(size_t(g.heads), size_t(steps)),
                            size_t(steps))
                      : 0);
    const float scale = 1.f / std::sqrt(float(hd));
    constexpr int query_tile = 8;
    const size_t tiles = (size_t(steps) + query_tile - 1) / query_tile;
    RuntimeParallel::forEach(size_t(g.heads) * tiles, workers(steps, qw), [&](size_t task) {
        const int h = int(task / tiles), kh = h / (g.heads / g.kv_heads);
        const size_t tile = task % tiles;
        // Independent query rows can use all workers even with few heads.
        // Pair early/late causal tiles so static scheduling balances the work.
        const size_t query = tile % 2 == 0 ? tile / 2 : tiles - 1 - tile / 2;
        const int first = int(query) * query_tile;
        // Bounded query tiles share packed key panels. The unused entries above
        // each row's causal diagonal never participate in the softmax.
        const int rows = std::min(query_tile, steps - first), columns = first + rows;
        RuntimeScratch::FloatBuffer scores(size_t(rows) * columns);
        RuntimeSimd::matmulStrided(scores.data(), q.data() + (size_t(first) * g.heads + h) * hd,
                                   k.data() + size_t(kh) * hd, rows, columns, hd,
                                   size_t(g.heads) * hd, 1, 1, size_t(g.kv_heads) * hd, columns,
                                   false, false, 1);
        for (int r = 0; r < rows; ++r) {
            const int t = first + r;
            float *row = scores.data() + size_t(r) * columns;
            float maximum = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= t; ++j) {
                row[j] *= scale;
                maximum = std::max(maximum, row[j]);
            }
            float sum = 0.f;
            for (int j = 0; j <= t; ++j) {
                row[j] = std::exp(row[j] - maximum);
                sum += row[j];
            }
            for (int j = 0; j <= t; ++j) {
                const float p = row[j] / sum;
                if (backward)
                    prob[(size_t(h) * steps + t) * steps + j] = p;
                axpy(context.data() + (size_t(t) * g.heads + h) * hd,
                     v.data() + (size_t(j) * g.kv_heads + kh) * hd, p, hd);
            }
        }
    });
    Vec gated = context;
    for (size_t i = 0; i < gated.size(); ++i)
        gated[i] *= sigmoid(gate[i]);
    y = project(gated, steps, qw, g.model, w + g.out);
    if (!backward)
        return;
    dx->assign(x.size(), 0.f);
    dw->assign(g.parameters, 0.f);
    Vec dg(gated.size(), 0.f);
    projectBackward(gated, *dy, steps, qw, g.model, w + g.out, dw->data() + g.out, dg);
    Vec dc(context.size()), dgate(gate.size());
    for (size_t i = 0; i < dc.size(); ++i) {
        const float s = sigmoid(gate[i]);
        dc[i] = dg[i] * s;
        dgate[i] = dg[i] * context[i] * s * (1.f - s);
    }
    Vec dq(q.size(), 0.f), dk(k.size(), 0.f), dv(v.size(), 0.f);
    // Each group owns shared K/V gradients; heads and time retain their original
    // per-destination order, so no atomics or reassociated reductions are used.
    const int backward_workers = workers(steps, qw);
    RuntimeParallel::forEach(size_t(g.kv_heads), backward_workers, [&](size_t group) {
        const int kh = int(group), first = kh * (g.heads / g.kv_heads),
                  last = first + g.heads / g.kv_heads;
        Vec dp(size_t(steps), 0.f);
        auto process = [&](auto vectorized) {
            for (int h = first; h < last; ++h)
                for (int t = 0; t < steps; ++t) {
                    float dot = 0.f;
                    for (int s = 0; s <= t; ++s) {
                        const float p = prob[(size_t(h) * steps + t) * steps + s];
                        const float *grad = dc.data() + (size_t(t) * g.heads + h) * hd;
                        if constexpr (decltype(vectorized)::value) {
                            dp[s] = RuntimeSimd::dotContinue(
                                grad, v.data() + (size_t(s) * g.kv_heads + kh) * hd, hd, 0.f, 1, 1,
                                false);
                            axpy(dv.data() + (size_t(s) * g.kv_heads + kh) * hd, grad, p, hd);
                        } else {
                            dp[s] = 0.f;
                            for (int d = 0; d < hd; ++d) {
                                dp[s] += grad[d] * v[(size_t(s) * g.kv_heads + kh) * hd + d];
                                dv[(size_t(s) * g.kv_heads + kh) * hd + d] += p * grad[d];
                            }
                        }
                        dot += p * dp[s];
                    }
                    for (int s = 0; s <= t; ++s) {
                        const float ds =
                            (dp[s] - dot) * prob[(size_t(h) * steps + t) * steps + s] * scale;
                        if constexpr (decltype(vectorized)::value) {
                            axpy(dq.data() + (size_t(t) * g.heads + h) * hd,
                                 k.data() + (size_t(s) * g.kv_heads + kh) * hd, ds, hd);
                            axpy(dk.data() + (size_t(s) * g.kv_heads + kh) * hd,
                                 q.data() + (size_t(t) * g.heads + h) * hd, ds, hd);
                        } else {
                            for (int d = 0; d < hd; ++d) {
                                dq[(size_t(t) * g.heads + h) * hd + d] +=
                                    ds * k[(size_t(s) * g.kv_heads + kh) * hd + d];
                                dk[(size_t(s) * g.kv_heads + kh) * hd + d] +=
                                    ds * q[(size_t(t) * g.heads + h) * hd + d];
                            }
                        }
                    }
                }
        };
        // Avoid setup and separate passes for the short serial reductions. The
        // parallel variant amortizes prepared SIMD updates over a KV group.
        if (backward_workers > 1)
            process(std::true_type{});
        else
            process(std::false_type{});
    });
    partialRoPE(dq, steps, g.heads, hd, g.rotary, layer.rope_theta, true);
    partialRoPE(dk, steps, g.kv_heads, hd, g.rotary, layer.rope_theta, true);
    dq = normalizeBackward(qraw, dq, hd, layer.eps, w + g.norm, dw->data() + g.norm, true);
    dk =
        normalizeBackward(kraw, dk, hd, layer.eps, w + g.norm + hd, dw->data() + g.norm + hd, true);
    projectBackward(x, dq, steps, g.model, qw, w + g.qkv, dw->data() + g.qkv, *dx);
    projectBackward(x, dgate, steps, g.model, qw, w + g.z, dw->data() + g.z, *dx);
    projectBackward(x, dk, steps, g.model, kw, w + g.beta, dw->data() + g.beta, *dx);
    projectBackward(x, dv, steps, g.model, kw, w + g.alpha, dw->data() + g.alpha, *dx);
}

#if defined(_MSC_VER)
#define MIMIR_HYBRID_RESTRICT __restrict
#define MIMIR_HYBRID_NOINLINE __declspec(noinline)
#else
#define MIMIR_HYBRID_RESTRICT __restrict__
#define MIMIR_HYBRID_NOINLINE __attribute__((noinline))
#endif
// This serial BPTT owns distinct tensor spans. Explicit no-alias information
// avoids a regression from the much larger parallel operator's capture frame.
MIMIR_HYBRID_NOINLINE inline void
deltaBackwardSerial(const Geometry &g, int steps, const float *MIMIR_HYBRID_RESTRICT w,
                    const float *MIMIR_HYBRID_RESTRICT q, const float *MIMIR_HYBRID_RESTRICT k,
                    const float *MIMIR_HYBRID_RESTRICT v, const float *MIMIR_HYBRID_RESTRICT a,
                    const float *MIMIR_HYBRID_RESTRICT beta,
                    const float *MIMIR_HYBRID_RESTRICT decay,
                    const float *MIMIR_HYBRID_RESTRICT history,
                    const float *MIMIR_HYBRID_RESTRICT dcore, float *MIMIR_HYBRID_RESTRICT dq,
                    float *MIMIR_HYBRID_RESTRICT dk, float *MIMIR_HYBRID_RESTRICT dv,
                    float *MIMIR_HYBRID_RESTRICT db, float *MIMIR_HYBRID_RESTRICT da,
                    float *MIMIR_HYBRID_RESTRICT ds, float *MIMIR_HYBRID_RESTRICT dw) {
    const int hd = g.key_dim, vd = g.value_dim;
    const float scale = 1.f / std::sqrt(float(hd));
    const size_t state_size = size_t(g.heads) * hd * vd;
    Vec memory(size_t(vd), 0.f), ddelta(size_t(vd), 0.f), delta(size_t(vd), 0.f);
    for (int t = steps; t-- > 0;)
        for (int h = 0; h < g.heads; ++h) {
            const int kh = h / (g.heads / g.kv_heads);
            const size_t at = size_t(t) * g.heads + h, base = size_t(h) * hd * vd;
            const float rate = decay[at], update = beta[at];
            const float *current = history + size_t(t) * state_size;
            const float *previous = t ? history + size_t(t - 1) * state_size : nullptr;
            for (int j = 0; j < vd; ++j) {
                memory[j] = 0.f;
                ddelta[j] = 0.f;
                for (int d = 0; d < hd; ++d) {
                    const size_t qi = (size_t(t) * g.kv_heads + kh) * hd + d,
                                 index = base + size_t(d) * vd + j;
                    const float grad = dcore[(size_t(t) * g.heads + h) * vd + j];
                    if (previous)
                        memory[j] += k[qi] * rate * previous[index];
                    dq[qi] += scale * grad * current[index];
                    ds[index] += scale * q[qi] * grad;
                    ddelta[j] += k[qi] * ds[index];
                }
                delta[j] = update * (v[(size_t(t) * g.heads + h) * vd + j] - memory[j]);
                dv[(size_t(t) * g.heads + h) * vd + j] += update * ddelta[j];
                db[at] += ddelta[j] * (v[(size_t(t) * g.heads + h) * vd + j] - memory[j]);
            }
            float drate = 0.f;
            for (int d = 0; d < hd; ++d)
                for (int j = 0; j < vd; ++j) {
                    const size_t qi = (size_t(t) * g.kv_heads + kh) * hd + d,
                                 index = base + size_t(d) * vd + j;
                    const float old = previous ? previous[index] : 0.f, dm = -update * ddelta[j];
                    dk[qi] += ds[index] * delta[j] + rate * old * dm;
                    const float ddecayed = ds[index] + k[qi] * dm;
                    drate += ddecayed * old;
                    ds[index] = rate * ddecayed;
                }
            db[at] *= update * (1.f - update);
            float dscale = 0.f;
            decayBackward(w[g.decay + h], a[at] + w[g.dt + h], rate, drate, da[at], dscale);
            dw[g.dt + h] += da[at];
            dw[g.decay + h] += dscale;
        }
}
#undef MIMIR_HYBRID_RESTRICT
#undef MIMIR_HYBRID_NOINLINE

inline void deltaNet(const Layer &layer, const Geometry &g, const Vec &x, const Vec *dy,
                     const float *w, Vec &y, Vec *dx, Vec *dw) {
    const int steps = int(x.size() / size_t(g.model)), kw = int(g.kv_width),
              vw = int(g.value_width), mw = int(g.mix_width);
    const int hd = g.key_dim, vd = g.value_dim;
    const bool backward = dy != nullptr;
    const auto axpy = RuntimeSimd::preparedAxpy(false);
    Vec projected = project(x, steps, g.model, mw, w + g.qkv),
        z = project(x, steps, g.model, vw, w + g.z);
    Vec b = project(x, steps, g.model, g.heads, w + g.beta),
        a = project(x, steps, g.model, g.heads, w + g.alpha);
    Vec pre(projected.size(), 0.f), activated(projected.size());
    RuntimeParallel::forEach(projected.size(), workers(steps, mw), [&](size_t i) {
        const int t = int(i / size_t(mw)), c = int(i % size_t(mw));
        for (int lag = 0; lag < g.kernel && lag <= t; ++lag)
            pre[i] += w[g.conv + size_t(c) * g.kernel + lag] * projected[size_t(t - lag) * mw + c];
        activated[i] = silu(pre[i]);
    });
    Vec qraw(size_t(steps) * kw), kraw(qraw.size()), v(size_t(steps) * vw);
    for (int t = 0; t < steps; ++t) {
        std::copy_n(activated.data() + size_t(t) * mw, kw, qraw.data() + size_t(t) * kw);
        std::copy_n(activated.data() + size_t(t) * mw + kw, kw, kraw.data() + size_t(t) * kw);
        std::copy_n(activated.data() + size_t(t) * mw + 2 * kw, vw, v.data() + size_t(t) * vw);
    }
    Vec q = normalize(qraw, hd, 1e-6f, nullptr, false),
        k = normalize(kraw, hd, 1e-6f, nullptr, false);
    const size_t state_size = RuntimeHybridAttention::multiply(
        size_t(g.heads), RuntimeHybridAttention::multiply(size_t(hd), size_t(vd)));
    Vec state(state_size, 0.f),
        history(backward ? RuntimeHybridAttention::multiply(size_t(steps), state_size) : 0),
        core(v.size(), 0.f);
    Vec beta(b.size()), decay(a.size());
    const float scale = 1.f / std::sqrt(float(hd));
    RuntimeParallel::forEach(size_t(g.heads), workers(steps, vw), [&](size_t head) {
        const int h = int(head), kh = h / (g.heads / g.kv_heads);
        const size_t base = size_t(h) * hd * vd;
        Vec memory(size_t(vd), 0.f), delta(size_t(vd), 0.f);
        for (int t = 0; t < steps; ++t) {
            const size_t at = size_t(t) * g.heads + h;
            const float *key = k.data() + (size_t(t) * g.kv_heads + kh) * hd;
            const float *query = q.data() + (size_t(t) * g.kv_heads + kh) * hd;
            beta[at] = sigmoid(b[at]);
            decay[at] = decayRate(w[g.decay + h], a[at] + w[g.dt + h]);
            std::fill(memory.begin(), memory.end(), 0.f);
            for (int d = 0; d < hd; ++d)
                axpy(memory.data(), state.data() + base + size_t(d) * vd, key[d] * decay[at], vd);
            for (int j = 0; j < vd; ++j)
                delta[j] = beta[at] * (v[(size_t(t) * g.heads + h) * vd + j] - memory[j]);
            float *core_row = core.data() + (size_t(t) * g.heads + h) * vd;
            for (int d = 0; d < hd; ++d) {
                float *state_row = state.data() + base + size_t(d) * vd;
#pragma omp simd
                for (int j = 0; j < vd; ++j)
                    state_row[j] = decay[at] * state_row[j] + key[d] * delta[j];
                axpy(core_row, state_row, scale * query[d], vd);
            }
            if (backward)
                std::copy_n(state.data() + base, size_t(hd) * vd,
                            history.data() + size_t(t) * state_size + base);
        }
    });
    Vec normalized = normalize(core, vd, layer.eps, w + g.norm, true), gated(normalized.size());
    for (size_t i = 0; i < gated.size(); ++i)
        gated[i] = normalized[i] * silu(z[i]);
    y = project(gated, steps, vw, g.model, w + g.out);
    if (!backward)
        return;
    dx->assign(x.size(), 0.f);
    dw->assign(g.parameters, 0.f);
    Vec dg(gated.size(), 0.f);
    projectBackward(gated, *dy, steps, vw, g.model, w + g.out, dw->data() + g.out, dg);
    Vec dn(dg.size()), dz(dg.size());
    for (size_t i = 0; i < dg.size(); ++i) {
        dn[i] = dg[i] * silu(z[i]);
        dz[i] = dg[i] * normalized[i] * siluGrad(z[i]);
    }
    Vec dcore = normalizeBackward(core, dn, vd, layer.eps, w + g.norm, dw->data() + g.norm, true);
    Vec dq(q.size(), 0.f), dk(k.size(), 0.f), dv(v.size(), 0.f), db(b.size(), 0.f),
        da(a.size(), 0.f), ds(state_size, 0.f);
    const int backward_workers = workers(steps, vw);
    if (backward_workers == 1) {
        deltaBackwardSerial(g, steps, w, q.data(), k.data(), v.data(), a.data(), beta.data(),
                            decay.data(), history.data(), dcore.data(), dq.data(), dk.data(),
                            dv.data(), db.data(), da.data(), ds.data(), dw->data());
    } else {
        RuntimeParallel::forEach(size_t(g.kv_heads), backward_workers, [&](size_t group) {
            const int kh = int(group), first = kh * (g.heads / g.kv_heads),
                      last = first + g.heads / g.kv_heads;
            Vec memory(size_t(vd), 0.f), ddelta(size_t(vd), 0.f), delta(size_t(vd), 0.f),
                scaled_grad(size_t(vd), 0.f);
            for (int t = steps; t-- > 0;)
                for (int h = first; h < last; ++h) {
                    const size_t at = size_t(t) * g.heads + h, base = size_t(h) * hd * vd;
                    const float rate = decay[at], update = beta[at];
                    const float *current = history.data() + size_t(t) * state_size;
                    const float *previous =
                        t ? history.data() + size_t(t - 1) * state_size : nullptr;
                    const float *grad = dcore.data() + (size_t(t) * g.heads + h) * vd;
                    std::fill(memory.begin(), memory.end(), 0.f);
                    std::fill(ddelta.begin(), ddelta.end(), 0.f);
                    for (int j = 0; j < vd; ++j)
                        scaled_grad[j] = scale * grad[j];
                    for (int d = 0; d < hd; ++d) {
                        const size_t qi = (size_t(t) * g.kv_heads + kh) * hd + d,
                                     index = base + size_t(d) * vd;
                        if (previous)
                            axpy(memory.data(), previous + index, k[qi] * rate, vd);
                        dq[qi] = RuntimeSimd::dotContinue(scaled_grad.data(), current + index, vd,
                                                          dq[qi], 1, 1, false);
                        axpy(ds.data() + index, grad, scale * q[qi], vd);
                        axpy(ddelta.data(), ds.data() + index, k[qi], vd);
                    }
                    for (int j = 0; j < vd; ++j) {
                        delta[j] = update * (v[(size_t(t) * g.heads + h) * vd + j] - memory[j]);
                        dv[(size_t(t) * g.heads + h) * vd + j] += update * ddelta[j];
                        db[at] += ddelta[j] * (v[(size_t(t) * g.heads + h) * vd + j] - memory[j]);
                    }
                    float drate = 0.f;
                    for (int d = 0; d < hd; ++d)
                        for (int j = 0; j < vd; ++j) {
                            const size_t qi = (size_t(t) * g.kv_heads + kh) * hd + d,
                                         index = base + size_t(d) * vd + j;
                            const float old = previous ? previous[index] : 0.f,
                                        dm = -update * ddelta[j];
                            dk[qi] += ds[index] * delta[j] + rate * old * dm;
                            const float ddecayed = ds[index] + k[qi] * dm;
                            drate += ddecayed * old;
                            ds[index] = rate * ddecayed;
                        }
                    db[at] *= update * (1.f - update);
                    float dscale = 0.f;
                    decayBackward(w[g.decay + h], a[at] + w[g.dt + h], rate, drate, da[at], dscale);
                    (*dw)[g.dt + h] += da[at];
                    (*dw)[g.decay + h] += dscale;
                }
        });
    }
    dq = normalizeBackward(qraw, dq, hd, 1e-6f, nullptr, nullptr, false);
    dk = normalizeBackward(kraw, dk, hd, 1e-6f, nullptr, nullptr, false);
    Vec dact(activated.size(), 0.f), dprojected(projected.size(), 0.f);
    for (int t = 0; t < steps; ++t) {
        std::copy_n(dq.data() + size_t(t) * kw, kw, dact.data() + size_t(t) * mw);
        std::copy_n(dk.data() + size_t(t) * kw, kw, dact.data() + size_t(t) * mw + kw);
        std::copy_n(dv.data() + size_t(t) * vw, vw, dact.data() + size_t(t) * mw + 2 * kw);
    }
    RuntimeParallel::forEach(size_t(mw), workers(steps, mw), [&](size_t channel) {
        const int c = int(channel);
        for (int t = 0; t < steps; ++t) {
            const float grad = dact[size_t(t) * mw + c] * siluGrad(pre[size_t(t) * mw + c]);
            for (int lag = 0; lag < g.kernel && lag <= t; ++lag) {
                const size_t wi = g.conv + size_t(c) * g.kernel + lag,
                             xi = size_t(t - lag) * mw + c;
                dprojected[xi] += grad * w[wi];
                (*dw)[wi] += grad * projected[xi];
            }
        }
    });
    projectBackward(x, dprojected, steps, g.model, mw, w + g.qkv, dw->data() + g.qkv, *dx);
    projectBackward(x, dz, steps, g.model, vw, w + g.z, dw->data() + g.z, *dx);
    projectBackward(x, db, steps, g.model, g.heads, w + g.beta, dw->data() + g.beta, *dx);
    projectBackward(x, da, steps, g.model, g.heads, w + g.alpha, dw->data() + g.alpha, *dx);
}

inline void run(const Layer &layer, const Vec &input, const Vec *grad_output, Vec &output,
                Vec *grad_input, Vec *grad_weights) {
    const auto g = RuntimeHybridAttention::geometry(layer);
    if (input.empty() || input.size() % size_t(g.model) ||
        input.size() / size_t(g.model) > size_t(std::numeric_limits<int>::max()) ||
        (layer.seq_len > 0 && input.size() / size_t(g.model) != size_t(layer.seq_len)) ||
        !layer.getWeights() || layer.getWeightsSize() != g.parameters ||
        (grad_output && (grad_output->size() != input.size() || !grad_input || !grad_weights)))
        throw std::invalid_argument("Invalid native hybrid attention tensor/weights shape");
    finite(input);
    if (grad_output)
        finite(*grad_output);
    const float *weights = layer.getWeights();
    if (!Mimir::RuntimeChecks::allFiniteDispatched(weights, g.parameters))
        throw std::invalid_argument("Non-finite hybrid attention weights");
    Vec y, dx, dw;
    if (layer.type_enum == LayerType::GatedDeltaNet)
        deltaNet(layer, g, input, grad_output, weights, y, &dx, &dw);
    else
        queryAttention(layer, g, input, grad_output, weights, y, &dx, &dw);
    finite(y);
    if (grad_output) {
        finite(dx);
        finite(dw);
        *grad_input = std::move(dx);
        *grad_weights = std::move(dw);
    }
    output = std::move(y);
}
}
