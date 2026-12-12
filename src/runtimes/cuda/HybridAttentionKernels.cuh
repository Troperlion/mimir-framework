#pragma once
// Single-source GPU algorithms: CUDA, HIP, generated OpenCL and Vulkan.
// Gather adjoints give every destination a unique writer (no float atomics).
namespace MimirHybridKernels {
__device__ inline float hy_sig(float x) {
    return x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
}
__device__ inline float hy_softplus(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }
// Compute exp(log_decay)*softplus(step) in log space. Separate factors can
// overflow and underflow even when their product is representable.
__device__ inline float hy_decay_hazard(float log_decay, float step) {
    return expf(log_decay + (step < -20.f ? step : logf(hy_softplus(step))));
}
__device__ inline float hy_decay_step_ratio(float step) {
    return step < -20.f ? 1.f : hy_sig(step) / hy_softplus(step);
}
__global__ static void hy_project(const float *x, const float *w, float *y, int rows, int input,
                                  int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width)
        return;
    int t = i / width, c = i % width;
    float sum = 0.f;
    for (int d = 0; d < input; ++d)
        sum += x[t * input + d] * w[c * input + d];
    y[i] = sum;
}
__global__ static void hy_project_dx(const float *dy, const float *w, float *dx, int rows,
                                     int input, int width, bool add) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * input)
        return;
    int t = i / input, d = i % input;
    float sum = 0.f;
    for (int c = 0; c < width; ++c)
        sum += dy[t * width + c] * w[c * input + d];
    dx[i] = sum + (add ? dx[i] : 0.f);
}
__global__ static void hy_project_dw(const float *x, const float *dy, float *dw, int rows,
                                     int input, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * input)
        return;
    int c = i / input, d = i % input;
    float sum = 0.f;
    for (int t = 0; t < rows; ++t)
        sum += dy[t * width + c] * x[t * input + d];
    dw[i] = sum;
}
__global__ static void hy_slice(const float *x, float *y, int rows, int stride, int offset,
                                int width, bool scatter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width)
        return;
    int at = (i / width) * stride + offset + i % width;
    if (scatter)
        y[at] = x[i];
    else
        y[i] = x[at];
}
__global__ static void hy_norm(const float *x, const float *gamma, float *y, int rows, int width,
                               float eps, bool rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width)
        return;
    int base = (i / width) * width;
    float sum = 0.f;
    for (int d = 0; d < width; ++d)
        sum += x[base + d] * x[base + d];
    float inv = rsqrtf(sum * (rms ? 1.f / float(width) : 1.f) + eps);
    y[i] = x[i] * inv * (gamma ? gamma[i % width] : 1.f);
}
__global__ static void hy_norm_dx(const float *x, const float *dy, const float *gamma, float *dx,
                                  int rows, int width, float eps, bool rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width)
        return;
    int base = (i / width) * width;
    float square = 0.f, dot = 0.f;
    for (int d = 0; d < width; ++d) {
        square += x[base + d] * x[base + d];
        dot += x[base + d] * dy[base + d] * (gamma ? gamma[d] : 1.f);
    }
    float factor = rms ? 1.f / float(width) : 1.f, inv = rsqrtf(square * factor + eps);
    dx[i] = inv * (dy[i] * (gamma ? gamma[i % width] : 1.f) - x[i] * dot * factor * inv * inv);
}
__global__ static void hy_norm_dw(const float *x, const float *dy, float *dw, int rows, int width,
                                  float eps) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width)
        return;
    float sum = 0.f;
    for (int r = 0; r < rows; ++r) {
        float sq = 0.f;
        for (int c = 0; c < width; ++c)
            sq += x[r * width + c] * x[r * width + c];
        sum += dy[r * width + d] * x[r * width + d] * rsqrtf(sq / float(width) + eps);
    }
    dw[d] = sum;
}
__global__ static void hy_rope(const float *x, float *y, int steps, int heads, int width,
                               int rotated, float theta, bool inverse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * heads * width)
        return;
    int d = i % width, t = i / (heads * width);
    float v = x[i];
    if (d < rotated) {
        int f = d % (rotated / 2), other = d < rotated / 2 ? i + rotated / 2 : i - rotated / 2;
        float angle = float(t) / powf(theta, 2.f * float(f) / float(rotated)),
              s = sinf(angle) * (inverse ? -1.f : 1.f);
        v = x[i] * cosf(angle) + (d < rotated / 2 ? -s : s) * x[other];
    }
    y[i] = v;
}
__global__ static void hy_gate(const float *x, const float *z, float *y, int count, bool silu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float s = hy_sig(z[i]);
    y[i] = x[i] * s * (silu ? z[i] : 1.f);
}
__global__ static void hy_gate_backward(const float *x, const float *z, const float *dy, float *dx,
                                        float *dz, int count, bool silu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float s = hy_sig(z[i]);
    dx[i] = dy[i] * s * (silu ? z[i] : 1.f);
    dz[i] = dy[i] * x[i] * (silu ? s * (1.f + z[i] * (1.f - s)) : s * (1.f - s));
}
__global__ static void hy_conv(const float *x, const float *w, float *pre, float *y, int steps,
                               int channels, int taps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * channels)
        return;
    int t = i / channels, c = i % channels;
    float sum = 0.f;
    for (int lag = 0; lag < taps && lag <= t; ++lag)
        sum += x[(t - lag) * channels + c] * w[c * taps + lag];
    pre[i] = sum;
    y[i] = sum * hy_sig(sum);
}
__global__ static void hy_silu_backward(const float *pre, const float *dy, float *dx, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float s = hy_sig(pre[i]);
    dx[i] = dy[i] * s * (1.f + pre[i] * (1.f - s));
}
__global__ static void hy_conv_dx(const float *dy, const float *w, float *dx, int steps,
                                  int channels, int taps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * channels)
        return;
    int t = i / channels, c = i % channels;
    float sum = 0.f;
    for (int lag = 0; lag < taps && lag < steps - t; ++lag)
        sum += dy[(t + lag) * channels + c] * w[c * taps + lag];
    dx[i] = sum;
}
__global__ static void hy_conv_dw(const float *x, const float *dy, float *dw, int steps,
                                  int channels, int taps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * taps)
        return;
    int c = i / taps, lag = i % taps;
    float sum = 0.f;
    for (int t = lag; t < steps; ++t)
        sum += dy[t * channels + c] * x[(t - lag) * channels + c];
    dw[i] = sum;
}
// One lane owns a softmax row; masked slots are explicitly zeroed.
__global__ static void hy_prob(const float *q, const float *k, float *p, int steps, int heads,
                               int kv, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * steps)
        return;
    int h = i / steps, t = i % steps, kh = h / (heads / kv);
    float mx = -3.402823466e38f;
    for (int s = 0; s < steps; ++s) {
        float score = 0.f;
        if (s <= t)
            for (int d = 0; d < hd; ++d)
                score += q[(t * heads + h) * hd + d] * k[(s * kv + kh) * hd + d];
        score *= rsqrtf(float(hd));
        p[i * steps + s] = score;
        if (s <= t)
            mx = fmaxf(mx, score);
    }
    float sum = 0.f;
    for (int s = 0; s <= t; ++s) {
        float e = expf(p[i * steps + s] - mx);
        p[i * steps + s] = e;
        sum += e;
    }
    for (int s = 0; s < steps; ++s)
        p[i * steps + s] = s <= t ? p[i * steps + s] / sum : 0.f;
}
__global__ static void hy_context(const float *p, const float *v, float *y, int steps, int heads,
                                  int kv, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * heads * hd)
        return;
    int d = i % hd, h = (i / hd) % heads, t = i / (heads * hd), kh = h / (heads / kv);
    float sum = 0.f;
    for (int s = 0; s <= t; ++s)
        sum += p[(h * steps + t) * steps + s] * v[(s * kv + kh) * hd + d];
    y[i] = sum;
}
__global__ static void hy_dp(const float *dc, const float *v, float *dp, int steps, int heads,
                             int kv, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * steps * steps)
        return;
    int s = i % steps, t = (i / steps) % steps, h = i / (steps * steps), kh = h / (heads / kv);
    float sum = 0.f;
    if (s <= t)
        for (int d = 0; d < hd; ++d)
            sum += dc[(t * heads + h) * hd + d] * v[(s * kv + kh) * hd + d];
    dp[i] = sum;
}
__global__ static void hy_softmax_backward(const float *p, const float *dp, float *ds, int steps,
                                           int heads, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * steps)
        return;
    int t = i % steps, base = i * steps;
    float dot = 0.f;
    for (int j = 0; j <= t; ++j)
        dot += p[base + j] * dp[base + j];
    for (int s = 0; s < steps; ++s)
        ds[base + s] = s <= t ? p[base + s] * (dp[base + s] - dot) * rsqrtf(float(hd)) : 0.f;
}
__global__ static void hy_attention_dq(const float *ds, const float *k, float *dq, int steps,
                                       int heads, int kv, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * heads * hd)
        return;
    int d = i % hd, h = (i / hd) % heads, t = i / (heads * hd), kh = h / (heads / kv);
    float sum = 0.f;
    for (int s = 0; s <= t; ++s)
        sum += ds[(h * steps + t) * steps + s] * k[(s * kv + kh) * hd + d];
    dq[i] = sum;
}
__global__ static void hy_attention_dkv(const float *ds, const float *p, const float *q,
                                        const float *dc, float *dk, float *dv, int steps, int heads,
                                        int kv, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * kv * hd)
        return;
    int d = i % hd, kh = (i / hd) % kv, s = i / (kv * hd);
    float a = 0.f, b = 0.f;
    for (int h = kh * (heads / kv); h < (kh + 1) * (heads / kv); ++h)
        for (int t = s; t < steps; ++t) {
            a += ds[(h * steps + t) * steps + s] * q[(t * heads + h) * hd + d];
            b += p[(h * steps + t) * steps + s] * dc[(t * heads + h) * hd + d];
        }
    dk[i] = a;
    dv[i] = b;
}
// Each (value head, value channel) lane owns an entire recurrent state column.
// Time is sequential, state columns are parallel, and Q/K groups are reduced later.
__global__ static void hy_delta(const float *q, const float *k, const float *v, const float *a,
                                const float *b, const float *al, const float *dt, float *history,
                                float *core, int steps, int heads, int kv, int hd, int vd) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= heads * vd)
        return;
    int h = lane / vd, j = lane % vd, kh = h / (heads / kv), state = heads * hd * vd;
    for (int t = 0; t < steps; ++t) {
        int at = t * heads + h, qi = (t * kv + kh) * hd;
        float rate = expf(-hy_decay_hazard(al[h], a[at] + dt[h])), beta = hy_sig(b[at]), mem = 0.f;
        for (int d = 0; d < hd; ++d) {
            int index = (h * hd + d) * vd + j;
            float old = t > 0 ? history[(t - 1) * state + index] : 0.f;
            mem += k[qi + d] * rate * old;
        }
        float delta = beta * (v[t * heads * vd + lane] - mem), sum = 0.f;
        for (int d = 0; d < hd; ++d) {
            int index = (h * hd + d) * vd + j;
            float old = t > 0 ? history[(t - 1) * state + index] : 0.f;
            float updated = rate * old + k[qi + d] * delta;
            history[t * state + index] = updated;
            sum += q[qi + d] * updated;
        }
        core[t * heads * vd + lane] = sum * rsqrtf(float(hd));
    }
}
__global__ static void hy_delta_backward(const float *q, const float *k, const float *v,
                                         const float *a, const float *b, const float *al,
                                         const float *dt, const float *history, const float *dc,
                                         float *stategrad, float *qp, float *kp, float *dv,
                                         float *bp, float *ap, float *alp, int steps, int heads,
                                         int kv, int hd, int vd) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= heads * vd)
        return;
    int h = lane / vd, j = lane % vd, kh = h / (heads / kv), state = heads * hd * vd;
    for (int d = 0; d < hd; ++d)
        stategrad[(h * hd + d) * vd + j] = 0.f;
    for (int rev = 0; rev < steps; ++rev) {
        int t = steps - 1 - rev, at = t * heads + h, qi = (t * kv + kh) * hd;
        float step = a[at] + dt[h], hazard = hy_decay_hazard(al[h], step), rate = expf(-hazard),
              beta = hy_sig(b[at]), mem = 0.f, dd = 0.f,
              grad = dc[t * heads * vd + lane] * rsqrtf(float(hd));
        for (int d = 0; d < hd; ++d) {
            int index = (h * hd + d) * vd + j;
            float old = t > 0 ? history[(t - 1) * state + index] : 0.f;
            mem += k[qi + d] * rate * old;
            stategrad[index] += q[qi + d] * grad;
            dd += k[qi + d] * stategrad[index];
            qp[t * state + index] = grad * history[t * state + index];
        }
        float delta = beta * (v[t * heads * vd + lane] - mem), dr = 0.f;
        for (int d = 0; d < hd; ++d) {
            int index = (h * hd + d) * vd + j;
            float old = t > 0 ? history[(t - 1) * state + index] : 0.f, dm = -beta * dd,
                  decayed = stategrad[index] + k[qi + d] * dm;
            kp[t * state + index] = stategrad[index] * delta + rate * old * dm;
            dr += decayed * old;
            stategrad[index] = rate * decayed;
        }
        dv[t * heads * vd + lane] = beta * dd;
        bp[t * heads * vd + lane] = dd * (v[t * heads * vd + lane] - mem) * beta * (1.f - beta);
        const float dlog = rate == 0.f ? 0.f : dr * rate * hazard;
        ap[t * heads * vd + lane] = -dlog * hy_decay_step_ratio(step);
        alp[t * heads * vd + lane] = -dlog;
    }
}
__global__ static void hy_delta_reduce_qk(const float *qp, const float *kp, float *dq, float *dk,
                                          int steps, int heads, int kv, int hd, int vd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * kv * hd)
        return;
    int d = i % hd, kh = (i / hd) % kv, t = i / (kv * hd), state = heads * hd * vd;
    float a = 0.f, b = 0.f;
    for (int h = kh * (heads / kv); h < (kh + 1) * (heads / kv); ++h)
        for (int j = 0; j < vd; ++j) {
            int index = t * state + (h * hd + d) * vd + j;
            a += qp[index];
            b += kp[index];
        }
    dq[i] = a;
    dk[i] = b;
}
__global__ static void hy_delta_reduce_ab(const float *bp, const float *ap, float *db, float *da,
                                          int steps, int heads, int vd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * heads)
        return;
    float a = 0.f, b = 0.f;
    for (int j = 0; j < vd; ++j) {
        a += ap[i * vd + j];
        b += bp[i * vd + j];
    }
    da[i] = a;
    db[i] = b;
}
__global__ static void hy_delta_reduce_params(const float *ap, const float *alp, float *ddt,
                                              float *dal, int steps, int heads, int vd) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    float a = 0.f, b = 0.f;
    for (int t = 0; t < steps; ++t)
        for (int j = 0; j < vd; ++j) {
            int i = (t * heads + h) * vd + j;
            a += ap[i];
            b += alp[i];
        }
    ddt[h] = a;
    dal[h] = b;
}
}
