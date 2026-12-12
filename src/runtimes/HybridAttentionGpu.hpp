#pragma once
#include "HybridAttentionGeometry.hpp"
#include "cpu/FiniteCheckDispatch.hpp"
#include <deque>
#include <algorithm>
#include <climits>

namespace RuntimeHybridGpu {
// A bounded float arena, also used by the portable backends. Reject unsupported
// geometry before launching; the runtime router can then choose another path.
inline bool fits(const Layer &l, const std::vector<const std::vector<float> *> &inputs,
                 bool backward) {
    try {
        const auto g = RuntimeHybridAttention::geometry(l);
        if (inputs.size() != 1 || !inputs[0] || inputs[0]->empty() || inputs[0]->size() % g.model ||
            !l.getWeights() || l.getWeightsSize() != g.parameters)
            return false;
        const size_t t = inputs[0]->size() / g.model;
        if (t > INT_MAX || (l.seq_len > 0 && t != size_t(l.seq_len)))
            return false;
        auto mul = RuntimeHybridAttention::multiply;
        const bool delta = l.type_enum == LayerType::GatedDeltaNet;
        size_t widest =
            std::max({size_t(g.model), g.q_width, g.kv_width, g.value_width, g.mix_width});
        // Conservative bound on simultaneously resident intermediates + gradients.
        const size_t linear = mul(mul(t, widest), backward ? 48 : 16);
        const size_t state =
            delta ? mul(mul(mul(t, g.heads), g.key_dim), g.value_dim) : mul(mul(t, t), g.heads);
        const size_t params = mul(g.parameters, backward ? 2 : 1),
                     extra = mul(state, backward ? 4 : 1);
        constexpr size_t limit = 64ULL * 1024 * 1024 - 1;
        return params <= limit && linear <= limit - params && extra <= limit - params - linear;
    } catch (...) {
        return false;
    }
}

// Driver supplies GPU allocations and kernel launches. This orchestrator does
// no tensor arithmetic on the host and never calls the CPU implementation.
template <class Driver>
bool execute(Driver &driver, const Layer &l, const std::vector<float> &input,
             std::vector<float> &output, const std::vector<float> *dy = nullptr,
             std::vector<float> *dx = nullptr, std::vector<float> *dw = nullptr) {
    const std::vector<const std::vector<float> *> inputs = {&input};
    if (!fits(l, inputs, dy != nullptr) || (dy && (!dx || !dw || dy->size() != input.size())))
        return false;
    auto finite = [](const float *p, size_t n) {
        return Mimir::RuntimeChecks::allFiniteDispatched(p, n);
    };
    if (!finite(input.data(), input.size()) || !finite(l.getWeights(), l.getWeightsSize()) ||
        (dy && !finite(dy->data(), dy->size())))
        return false;
    const auto g = RuntimeHybridAttention::geometry(l);
    const int t = int(input.size() / g.model), m = g.model, h = g.heads, kv = g.kv_heads,
              k = g.key_dim, v = g.value_dim;
    const bool backward = dy != nullptr, delta = l.type_enum == LayerType::GatedDeltaNet;
    const int qw = int(g.q_width), kw = int(g.kv_width), vw = int(g.value_width),
              mw = int(g.mix_width), cw = delta ? vw : qw;
    std::deque<typename Driver::Buffer> buffers;
    auto alloc = [&](size_t n) -> float * {
        buffers.emplace_back();
        if (!buffers.back().alloc(n))
            throw std::bad_alloc();
        return buffers.back().ptr;
    };
    auto tensor = [&](int width) -> float * { return alloc(size_t(t) * width); };
    auto upload = [&](const float *host, size_t n) -> float * {
        float *p = alloc(n);
        if (!buffers.back().upload(host, n))
            throw std::runtime_error("Hybrid GPU upload failed");
        return p;
    };
    auto launch = [&](const char *name, int count, auto... args) {
        driver.launch(name, count, args...);
    };
    try {
        float *x = upload(input.data(), input.size()), *w = upload(l.getWeights(), g.parameters);
        float *y = tensor(m), *weightsgrad = backward ? alloc(g.parameters) : nullptr,
              *inputgrad = backward ? tensor(m) : nullptr;
        auto project = [&](float *source, int in, int out, size_t offset) {
            float *result = tensor(out);
            launch("hy_project", t * out, source, w + offset, result, t, in, out);
            return result;
        };
        auto projback = [&](float *source, float *grad, int in, int out, size_t offset, float *dest,
                            bool add) {
            launch("hy_project_dx", t * in, grad, w + offset, dest, t, in, out, add);
            launch("hy_project_dw", in * out, source, grad, weightsgrad + offset, t, in, out);
        };
        auto norm = [&](float *source, int width, int columns, float eps, float *gamma, bool rms) {
            float *result = tensor(columns);
            launch("hy_norm", t * columns, source, gamma, result, t * columns / width, width, eps,
                   rms);
            return result;
        };
        auto normback = [&](float *source, float *grad, int width, int columns, float eps,
                            float *gamma, float *dgamma, bool rms) {
            float *result = tensor(columns);
            launch("hy_norm_dx", t * columns, source, grad, gamma, result, t * columns / width,
                   width, eps, rms);
            if (dgamma)
                launch("hy_norm_dw", width, source, grad, dgamma, t * columns / width, width, eps);
            return result;
        };
        auto rope = [&](float *source, int heads, bool inverse) {
            float *result = tensor(heads * k);
            launch("hy_rope", t * heads * k, source, result, t, heads, k, g.rotary, l.rope_theta,
                   inverse);
            return result;
        };
        float *qraw = nullptr, *kraw = nullptr, *value = nullptr, *q = nullptr, *key = nullptr,
              *projected = nullptr, *pre = nullptr;
        float *a = nullptr, *b = nullptr, *prob = nullptr, *history = nullptr;
        float *z = project(x, m, cw, g.z), *core = tensor(cw), *normalized = nullptr;
        if (delta) {
            projected = project(x, m, mw, g.qkv);
            pre = tensor(mw);
            float *act = tensor(mw);
            launch("hy_conv", t * mw, projected, w + g.conv, pre, act, t, mw, g.kernel);
            qraw = tensor(kw);
            kraw = tensor(kw);
            value = tensor(vw);
            launch("hy_slice", t * kw, act, qraw, t, mw, 0, kw, false);
            launch("hy_slice", t * kw, act, kraw, t, mw, kw, kw, false);
            launch("hy_slice", t * vw, act, value, t, mw, 2 * kw, vw, false);
            q = norm(qraw, k, kw, 1e-6f, nullptr, false);
            key = norm(kraw, k, kw, 1e-6f, nullptr, false);
            a = project(x, m, h, g.alpha);
            b = project(x, m, h, g.beta);
            history = alloc(size_t(t) * h * k * v);
            launch("hy_delta", h * v, q, key, value, a, b, w + g.decay, w + g.dt, history, core, t,
                   h, kv, k, v);
            normalized = norm(core, v, vw, l.eps, w + g.norm, true);
        } else {
            qraw = project(x, m, qw, g.qkv);
            kraw = project(x, m, kw, g.beta);
            value = project(x, m, kw, g.alpha);
            q = rope(norm(qraw, k, qw, l.eps, w + g.norm, true), h, false);
            key = rope(norm(kraw, k, kw, l.eps, w + g.norm + k, true), kv, false);
            prob = alloc(size_t(h) * t * t);
            launch("hy_prob", h * t, q, key, prob, t, h, kv, k);
            launch("hy_context", t * qw, prob, value, core, t, h, kv, k);
            normalized = core;
        }
        float *gated = tensor(cw);
        launch("hy_gate", t * cw, normalized, z, gated, t * cw, delta);
        launch("hy_project", t * m, gated, w + g.out, y, t, cw, m);
        if (backward) {
            float *upstream = upload(dy->data(), dy->size()), *dg = tensor(cw), *dn = tensor(cw),
                  *dz = tensor(cw);
            projback(gated, upstream, cw, m, g.out, dg, false);
            launch("hy_gate_backward", t * cw, normalized, z, dg, dn, dz, t * cw, delta);
            float *dq = nullptr, *dk = nullptr, *dv = nullptr;
            if (delta) {
                float *dc =
                    normback(core, dn, v, vw, l.eps, w + g.norm, weightsgrad + g.norm, true);
                size_t states = size_t(t) * h * k * v;
                float *ds = alloc(size_t(h) * k * v), *qp = alloc(states), *kp = alloc(states);
                dv = tensor(vw);
                float *bp = tensor(vw), *ap = tensor(vw), *alp = tensor(vw);
                launch("hy_delta_backward", h * v, q, key, value, a, b, w + g.decay, w + g.dt,
                       history, dc, ds, qp, kp, dv, bp, ap, alp, t, h, kv, k, v);
                dq = tensor(kw);
                dk = tensor(kw);
                float *db = tensor(h), *da = tensor(h);
                launch("hy_delta_reduce_qk", t * kw, qp, kp, dq, dk, t, h, kv, k, v);
                launch("hy_delta_reduce_ab", t * h, bp, ap, db, da, t, h, v);
                launch("hy_delta_reduce_params", h, ap, alp, weightsgrad + g.dt,
                       weightsgrad + g.decay, t, h, v);
                dq = normback(qraw, dq, k, kw, 1e-6f, nullptr, nullptr, false);
                dk = normback(kraw, dk, k, kw, 1e-6f, nullptr, nullptr, false);
                float *dact = tensor(mw), *dpre = tensor(mw), *dpj = tensor(mw);
                launch("hy_slice", t * kw, dq, dact, t, mw, 0, kw, true);
                launch("hy_slice", t * kw, dk, dact, t, mw, kw, kw, true);
                launch("hy_slice", t * vw, dv, dact, t, mw, 2 * kw, vw, true);
                launch("hy_silu_backward", t * mw, pre, dact, dpre, t * mw);
                launch("hy_conv_dx", t * mw, dpre, w + g.conv, dpj, t, mw, g.kernel);
                launch("hy_conv_dw", mw * g.kernel, projected, dpre, weightsgrad + g.conv, t, mw,
                       g.kernel);
                projback(x, dpj, m, mw, g.qkv, inputgrad, false);
                projback(x, db, m, h, g.beta, inputgrad, true);
                projback(x, da, m, h, g.alpha, inputgrad, true);
            } else {
                size_t probabilities = size_t(h) * t * t;
                float *dp = alloc(probabilities), *ds = alloc(probabilities);
                launch("hy_dp", int(probabilities), dn, value, dp, t, h, kv, k);
                launch("hy_softmax_backward", h * t, prob, dp, ds, t, h, k);
                dq = tensor(qw);
                dk = tensor(kw);
                dv = tensor(kw);
                launch("hy_attention_dq", t * qw, ds, key, dq, t, h, kv, k);
                launch("hy_attention_dkv", t * kw, ds, prob, q, dn, dk, dv, t, h, kv, k);
                dq = normback(qraw, rope(dq, h, true), k, qw, l.eps, w + g.norm,
                              weightsgrad + g.norm, true);
                dk = normback(kraw, rope(dk, kv, true), k, kw, l.eps, w + g.norm + k,
                              weightsgrad + g.norm + k, true);
                projback(x, dq, m, qw, g.qkv, inputgrad, false);
                projback(x, dk, m, kw, g.beta, inputgrad, true);
                projback(x, dv, m, kw, g.alpha, inputgrad, true);
            }
            projback(x, dz, m, cw, g.z, inputgrad, true);
        }
        if (!driver.finished())
            return false;
        // Downloads and commits happen only after every kernel succeeded.
        std::vector<float> result(input.size()), gx, gw;
        if (!driver.download(y, result.data(), result.size()))
            return false;
        if (backward) {
            gx.resize(input.size());
            gw.resize(g.parameters);
            if (!driver.download(inputgrad, gx.data(), gx.size()) ||
                !driver.download(weightsgrad, gw.data(), gw.size()))
                return false;
        }
        if (!finite(result.data(), result.size()) || !finite(gx.data(), gx.size()) ||
            !finite(gw.data(), gw.size()))
            return false;
        output = std::move(result);
        if (backward) {
            *dx = std::move(gx);
            *dw = std::move(gw);
        }
        return true;
    } catch (...) {
        return false;
    }
}
}
