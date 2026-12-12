#pragma once
// Shared CUDA/HIP source; also translated to OpenCL and SPIR-V by the
// portable generator. Program entries are (unary opcode, LeakyReLU alpha).
__device__ static inline float fusion_value(float x, int op, float alpha) {
    switch (op) {
    case 0:
        return x > 0.0f ? x : 0.0f;
    case 1:
        return x > 0.0f ? x : alpha * x;
    case 2:
        return 1.0f / (1.0f + expf(-x));
    case 3:
        return tanhf(x);
    case 4: {
        const float s = 1.0f / (1.0f + expf(-x));
        return x * s;
    }
    case 5: {
        const float c = 0.7978845608f;
        const float x3 = x * x * x;
        return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x3)));
    }
    case 6:
        return x > 20.0f ? x : log1pf(expf(x));
    case 7: {
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        return x * tanhf(sp);
    }
    case 8: {
        const float hs = (x + 3.0f) / 6.0f;
        return fminf(1.0f, fmaxf(0.0f, hs));
    }
    case 9: {
        const float hs = fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
        return x * hs;
    }
    case 11:
        return x > 0.0f ? x * x : 0.0f;
    case 12:
        return x * x;
    case 13:
        return sqrtf(fabsf(x));
    case 14:
        return expf(x);
    case 15:
        return logf(fabsf(x));
    case 16:
        return fabsf(x);
    case 17:
        return x == 0.0f ? 0.0f : 1.0f / x;
    case 18:
        return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
    case 19:
        return sinf(x);
    case 20:
        return cosf(x);
    default:
        return x;
    }
}
__device__ static inline float fusion_derivative(float x, int op, float alpha) {
    float d = 1.0f;

    switch (op) {
    case 0:
        d = x > 0.0f ? 1.0f : 0.0f;
        break;
    case 1:
        d = x > 0.0f ? 1.0f : alpha;
        break;
    case 2: {
        const float s = 1.0f / (1.0f + expf(-x));
        d = s * (1.0f - s);
        break;
    }
    case 3: {
        const float t = tanhf(x);
        d = 1.0f - t * t;
        break;
    }
    case 4: {
        const float s = 1.0f / (1.0f + expf(-x));
        d = s + x * s * (1.0f - s);
        break;
    }
    case 5: {
        const float c = 0.7978845608f;
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float u = c * (x + 0.044715f * x3);
        const float t = tanhf(u);
        if (t == 1.0f) {
            d = 1.0f;
            break;
        }
        if (t == -1.0f) {
            d = 0.0f;
            break;
        }
        const float sech2 = 1.0f - t * t;
        const float du = c * (1.0f + 0.134145f * x2);
        d = 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
        break;
    }
    case 6:
        d = 1.0f / (1.0f + expf(-x));
        break;
    case 7: {
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float t = tanhf(sp);
        const float s = 1.0f / (1.0f + expf(-x));
        d = t + x * s * (1.0f - t * t);
        break;
    }
    case 8:
        d = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
        break;
    case 9:
        if (x <= -3.0f)
            d = 0.0f;
        else if (x >= 3.0f)
            d = 1.0f;
        else
            d = x / 3.0f + 0.5f;
        break;
    default:
        d = 1.0f;
        break;
    }

    return d;
}
__device__ static inline float fusion_producer_value(const float *x, const float *s, int index) {
    int kind = int(s[0]), weight = int(s[1]);
    if (kind == 22) {
        int mode = int(s[2]), width = int(s[3]), channels = int(s[4]), spatial = int(s[5]);
        int group = mode == 4 ? (index / spatial) % channels : index / width;
        int affine = mode <= 1 ? index % width : (index / spatial) % channels;
        int stats = int(s[15]) + 2 * group;
        float value = mode == 1 ? x[index] / s[stats + 1] : (x[index] - s[stats]) * s[stats + 1];
        if (mode == 3)
            value = (x[index] - s[stats]) / s[stats + 1];
        if (s[7] != 0.0f)
            value *= s[weight + affine];
        if (s[8] >= 0.0f)
            value += s[weight + int(s[8]) + affine];
        return value;
    }
    if (kind == 23) {
        int mode = int(s[2]), ic = int(s[3]), h = int(s[5]), w = int(s[6]), kh = int(s[7]),
            kw = int(s[8]);
        int stride = int(s[9]), pad = int(s[10]), dilation = int(s[11]), oh = int(s[12]),
            ow = int(s[13]);
        int channel = index / (oh * ow), row = (index / ow) % oh, column = index % ow;
        float value = mode == 3 && s[14] >= 0.0f ? s[weight + int(s[14]) + channel] : 0.0f;
        int begin = mode == 2 ? channel : 0, end = mode == 2 ? channel + 1 : ic;
        for (int c = begin; c < end; ++c)
            for (int a = 0; a < kh; ++a)
                for (int b = 0; b < kw; ++b) {
                    int iy = row * stride - pad + a * dilation,
                        ix = column * stride - pad + b * dilation;
                    if (mode == 1)
                        ix = 0;
                    if (mode == 3) {
                        iy = row + pad - a;
                        ix = column + pad - b;
                        if (iy < 0 || ix < 0 || iy % stride || ix % stride)
                            continue;
                        iy /= stride;
                        ix /= stride;
                    }
                    if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
                        int wi = mode == 2 ? (channel * kh + a) * kw + b
                                           : ((channel * ic + c) * kh + a) * kw + b;
                        if (mode == 0)
                            value = fmaf(x[(c * h + iy) * w + ix], s[weight + wi], value);
                        else
                            value += x[(c * h + iy) * w + ix] * s[weight + wi];
                    }
                }
        if (mode != 3 && s[14] >= 0.0f)
            value += s[weight + int(s[14]) + channel];
        return value;
    }
    int ed = int(s[2]), row = index / ed, column = index % ed, base = weight + int(s[11]) - ed * ed,
        context = int(s[17]);
    float value = s[10] >= 0.0f ? s[weight + int(s[10]) + column] : 0.0f;
    for (int f = 0; f < ed; ++f)
        value += s[context + row * ed + f] * s[base + f * ed + column];
    return value;
}

__global__ static void pointwise_fusion_forward(const float *input, const float *program,
                                                float *output, int n, int stages, bool retain) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float value = 0.0f;
    int first = 0;
    if (int(program[0]) == 21) {
        int width = int(program[2 * stages]), columns = int(program[2 * stages + 1]);
        bool bias = program[2 * stages + 2] != 0.0f;
        int row = i / columns, column = i % columns;
        for (int k = 0; k < width; ++k)
            value =
                fmaf(input[row * width + k], program[2 * stages + 3 + column * width + k], value);
        if (bias)
            value += program[2 * stages + 3 + width * columns + column];
        if (retain)
            output[i] = value;
        first = 1;
    } else if (int(program[0]) >= 22) {
        value = fusion_producer_value(input, program + 2 * stages, i);
        if (retain)
            output[i] = value;
        first = 1;
    } else
        value = input[i];
    for (int j = first; j < stages; ++j) {
        value = fusion_value(value, int(program[2 * j]), program[2 * j + 1]);
        if (retain)
            output[j * n + i] = value;
    }
    if (!retain)
        output[i] = value;
}
__global__ static void pointwise_fusion_backward(const float *gradient, const float *snapshots,
                                                 const float *program, float *output, int n,
                                                 int stages) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float value = gradient[i];
    for (int j = stages - 1; j >= 0; --j) {
        float d = fusion_derivative(snapshots[j * n + i], int(program[2 * j]), program[2 * j + 1]);
        int op = int(program[2 * j]);
        float x = snapshots[j * n + i];
        if (op == 11)
            value = x > 0.0f ? value * (2.0f * x) : 0.0f;
        else if (op == 12)
            value = value * (2.0f * x);
        else if (op == 13)
            value =
                ((0.5f * value) * (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f))) / sqrtf(fabsf(x));
        else if (op == 14)
            value = value * expf(x);
        else if (op == 15)
            value = value / x;
        else if (op == 16)
            value = value * (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f));
        else if (op == 17)
            value = x == 0.0f ? 0.0f : -(value / x) / x;
        else if (op == 18)
            value = 0.0f;
        else if (op == 19)
            value = value * cosf(x);
        else if (op == 20)
            value = (-value) * sinf(x);
        else
            value = value * d;
        if (!isfinite(value)) {
            output[i] = value;
            return;
        }
    }
    output[i] = value;
}

// PRODUCER_PREPARATIONS: appended IDs preserve existing portable programs.
__global__ static void fusion_norm_statistics(const float *x, float *program, int stages, int count,
                                              int work) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= count)
        return;
    float *s = program + 2 * stages;
    int mode = int(s[2]), width = int(s[3]), channels = int(s[4]), spatial = int(s[5]);
    float mean = 0.0f, variance = 0.0f;
    if (s[10] != 0.0f) {
        mean = s[int(s[11]) + group];
        variance = s[int(s[12]) + group];
    } else {
        if (mode != 1) {
            for (int i = 0; i < width; ++i) {
                int at = mode == 4 ? ((i / spatial) * channels + group) * spatial + i % spatial
                                   : group * width + i;
                mean += x[at];
            }
            mean /= float(width);
        }
        for (int i = 0; i < width; ++i) {
            int at = mode == 4 ? ((i / spatial) * channels + group) * spatial + i % spatial
                               : group * width + i;
            float delta = x[at] - mean;
            variance += delta * delta;
        }
        variance /= float(width);
    }
    int offset = int(s[15]) + 2 * group;
    float deviation = sqrtf(variance + s[9]);
    s[offset] = mean;
    s[offset + 1] = (mode == 1 || mode == 3) ? deviation : 1.0f / deviation;
}
__global__ static void fusion_attention_project(const float *x, float *program, int stages,
                                                int count, int work) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    float *s = program + 2 * stages;
    int ed = int(s[2]), ked = int(s[3]), q = int(s[5]), k = int(s[6]), weight = int(s[1]);
    bool cross = s[7] != 0.0f;
    int part = index < q * ed ? 0 : index < (q + k) * ed ? 1 : 2;
    int local = index - (part == 0   ? 0
                         : part == 1 ? q * ed
                                     : (q + k) * ed),
        row = local / ed, column = local % ed;
    int width = cross && part != 0 ? ked : ed;
    float value = !cross && s[9] >= 0.0f ? s[weight + int(s[9]) + part * ed + column] : 0.0f;
    for (int f = 0; f < width; ++f) {
        float input = cross && part != 0 ? s[int(s[12]) + row * width + f] : x[row * width + f];
        int wi = !cross      ? (part * ed + column) * ed + f
                 : part != 0 ? ed * ed + f * 2 * ed + (part - 1) * ed + column
                             : f * ed + column;
        value += input * s[weight + wi];
    }
    s[int(s[13 + part]) + local] = value;
}
__global__ static void fusion_attention_probabilities(const float *x, float *program, int stages,
                                                      int count, int work) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    float *s = program + 2 * stages;
    int ed = int(s[2]), heads = int(s[4]), q = int(s[5]), k = int(s[6]), width = ed / heads;
    int head = index / q, row = index % q, base = int(s[16]) + index * k;
    float maximum = -INFINITY;
    for (int j = 0; j < k; ++j) {
        float score = -INFINITY;
        if (s[8] == 0.0f || j <= row) {
            score = 0.0f;
            for (int f = 0; f < width; ++f)
                score += s[int(s[13]) + row * ed + head * width + f] *
                         s[int(s[14]) + j * ed + head * width + f];
            score *= 1.0f / sqrtf(float(width));
        }
        s[base + j] = score;
        maximum = fmaxf(maximum, score);
    }
    float total = 0.0f;
    for (int j = 0; j < k; ++j) {
        float value = expf(s[base + j] - maximum);
        s[base + j] = value;
        total += value;
    }
    float inverse = 1.0f / (total + 1e-9f);
    for (int j = 0; j < k; ++j)
        s[base + j] *= inverse;
}
__global__ static void fusion_attention_context(const float *x, float *program, int stages,
                                                int count, int work) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    float *s = program + 2 * stages;
    int ed = int(s[2]), heads = int(s[4]), q = int(s[5]), k = int(s[6]);
    int row = index / ed, column = index % ed, head = column / (ed / heads);
    float value = 0.0f;
    for (int j = 0; j < k; ++j)
        value += s[int(s[16]) + (head * q + row) * k + j] * s[int(s[15]) + j * ed + column];
    s[int(s[17]) + index] = value;
}
