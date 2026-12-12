#include "runtimes/cpu/RuntimeLayerDispatch.hpp"
#include "runtimes/cpu/PointwiseFusion.hpp"
#include "runtimes/cpu/TypedKernels.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Values = std::vector<float>;
using Inputs = std::vector<Values>;
int failures = 0, checks = 0;
Layer operation(LayerType type) { return Layer("formula", LayerRegistry::type_to_string(type), 0); }
std::vector<const Values *> refs(const Inputs &values) {
    std::vector<const Values *> result;
    for (const auto &value : values)
        result.push_back(&value);
    return result;
}
Values forward(const Inputs &values, const Layer &layer, bool training) {
    Inputs output;
    if (!RuntimeLayerDispatch::cpu_forward_layer(refs(values), output, layer, training) ||
        output.size() != 1)
        throw std::runtime_error("forward refused " + layer.type);
    return output[0];
}
bool close(double actual, double expected, double tolerance) {
    return std::isfinite(actual) && std::isfinite(expected) &&
           std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected));
}
void check(bool success, const std::string &name) {
    ++checks;
    if (!success) {
        ++failures;
        std::cerr << "FAIL " << name << '\n';
    }
}
double objective(const Inputs &values, const Layer &layer, const Values &upstream, bool training) {
    const auto output = forward(values, layer, training);
    if (output.size() != upstream.size())
        throw std::runtime_error("upstream shape");
    double sum = 0;
    for (size_t i = 0; i < output.size(); ++i)
        sum += double(output[i]) * upstream[i];
    return sum;
}
bool gradient(Layer layer, Inputs values, const Values &upstream, bool training = true,
              double tol = 0.003) {
    layer.grad_weights.assign(layer.getWeightsSize(), 0);
    layer.grad_bias.clear();
    Inputs actual;
    if (!RuntimeLayerDispatch::cpu_backward_layer(refs(values), {&upstream}, actual, layer,
                                                  training) ||
        actual.size() != values.size())
        return false;
    const auto parameters = layer.grad_weights;
    constexpr float step = 0.001f;
    for (size_t input = 0; input < values.size(); ++input) {
        if (actual[input].size() != values[input].size())
            return false;
        for (size_t i = 0; i < values[input].size(); ++i) {
            const float old = values[input][i];
            values[input][i] = old + step;
            const double plus = objective(values, layer, upstream, training);
            values[input][i] = old - step;
            const double minus = objective(values, layer, upstream, training);
            values[input][i] = old;
            const double expected = (plus - minus) / (2 * step);
            if (!close(actual[input][i], expected, tol)) {
                std::cerr << layer.type << " input " << input << ':' << i
                          << " actual=" << actual[input][i] << " expected=" << expected << '\n';
                return false;
            }
        }
    }
    for (size_t i = 0; i < layer.weights.size(); ++i) {
        const float old = layer.weights[i];
        layer.weights[i] = old + step;
        const double plus = objective(values, layer, upstream, training);
        layer.weights[i] = old - step;
        const double minus = objective(values, layer, upstream, training);
        layer.weights[i] = old;
        const double expected = (plus - minus) / (2 * step);
        if (parameters.size() <= i || !close(parameters[i], expected, tol)) {
            std::cerr << layer.type << " parameter " << i
                      << " actual=" << (parameters.size() > i ? parameters[i] : 0)
                      << " expected=" << expected << '\n';
            return false;
        }
    }
    return true;
}
Values filled(size_t count, double scale = 0.4) {
    Values result(count);
    for (size_t i = 0; i < count; ++i)
        result[i] = float(scale * std::sin(0.73 * i + 0.2));
    return result;
}
// Independent double-precision recurrent reference: all gates consume the
// complete previous state. GRU applies reset before the candidate projection.
Values recurrent(const Layer &layer, const Values &input) {
    const int T = layer.seq_len, I = layer.in_features, H = layer.out_features;
    const int gates = layer.type_enum == LayerType::LSTM  ? 4
                      : layer.type_enum == LayerType::GRU ? 3
                                                          : 1;
    const size_t ih = size_t(gates) * H * I, hh = size_t(gates) * H * H;
    const auto &w = layer.weights;
    std::vector<double> state(H), cell(H), next(H), pre(size_t(gates) * H);
    Values result;
    const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    for (int t = 0; t < T; ++t) {
        for (int gate = 0; gate < gates; ++gate)
            for (int h = 0; h < H; ++h) {
                const int row = gate * H + h;
                double value = 0;
                for (int i = 0; i < I; ++i)
                    value += double(w[size_t(row) * I + i]) * input[size_t(t) * I + i];
                if (layer.type_enum != LayerType::GRU || gate != 2)
                    for (int k = 0; k < H; ++k)
                        value += double(w[ih + size_t(row) * H + k]) * state[k];
                if (layer.use_bias)
                    value += double(w[ih + hh + row]) + w[ih + hh + size_t(gates) * H + row];
                pre[row] = value;
            }
        if (layer.type_enum == LayerType::GRU) {
            for (int h = 0; h < H; ++h) {
                double candidate = pre[2 * H + h];
                for (int k = 0; k < H; ++k)
                    candidate +=
                        double(w[ih + size_t(2 * H + h) * H + k]) * sigmoid(pre[k]) * state[k];
                const double update = sigmoid(pre[H + h]);
                next[h] = (1 - update) * std::tanh(candidate) + update * state[h];
            }
        } else if (layer.type_enum == LayerType::LSTM) {
            for (int h = 0; h < H; ++h) {
                cell[h] =
                    sigmoid(pre[H + h]) * cell[h] + sigmoid(pre[h]) * std::tanh(pre[2 * H + h]);
                next[h] = sigmoid(pre[3 * H + h]) * std::tanh(cell[h]);
            }
        } else
            for (int h = 0; h < H; ++h)
                next[h] = std::tanh(pre[h]);
        state = next;
        for (double value : state)
            result.push_back(float(value));
    }
    return result;
}
void run() {
    RuntimeLayerOps::setHardwareAcceleration(false);
    for (LayerType type :
         {LayerType::Linear, LayerType::Bilinear, LayerType::LayerNorm, LayerType::GroupNorm,
          LayerType::InstanceNorm2d, LayerType::Conv1d, LayerType::Conv2d,
          LayerType::DepthwiseConv2d, LayerType::ConvTranspose2d}) {
        Layer layer = operation(type);
        layer.use_bias = layer.affine = true;
        Inputs input;
        size_t used = 0;
        if (type == LayerType::Linear) {
            layer.in_features = 2;
            layer.out_features = 3;
            layer.seq_len = 3;
            used = 9;
            input = {filled(6)};
        } else if (type == LayerType::Bilinear) {
            layer.in_features = 2;
            layer.out_features = 3;
            layer.embed_dim = 4;
            used = 28;
            input = {filled(6), filled(9, .5)};
        } else if (type == LayerType::LayerNorm) {
            layer.in_features = 3;
            used = 6;
            input = {filled(6)};
        } else if (type == LayerType::GroupNorm || type == LayerType::InstanceNorm2d) {
            layer.in_channels = 2;
            layer.input_height = 2;
            layer.input_width = 3;
            layer.num_groups = 2;
            used = 4;
            input = {filled(12)};
        } else {
            layer.in_channels = 2;
            layer.out_channels = 3;
            layer.kernel_size = 2;
            layer.stride = 2;
            layer.padding = 1;
            layer.input_height = 3;
            layer.input_width = 4;
            const bool one = type == LayerType::Conv1d,
                       depthwise = type == LayerType::DepthwiseConv2d;
            if (depthwise)
                layer.out_channels = 2;
            used = (depthwise ? 2 : 6) * (one ? 2 : 4) + layer.out_channels;
            input = {filled(one ? 14 : 24)};
        }
        layer.weights = filled(used + 2, .5);
        const auto output = forward(input, layer, true);
        check(gradient(layer, input, filled(output.size(), .7)),
              layer.type + " exact bias offset with unused packed tail");
    }
    for (float step : {-100.f, 0.f}) {
        const float actual = CpuHybridAttention::decayRate(100.f, step);
        const double softplus =
            std::max(double(step), 0.) + std::log1p(std::exp(-std::abs(double(step))));
        const double hazard = std::exp(100.) * softplus, expected = std::exp(-hazard);
        float dstep = 0, dscale = 0;
        CpuHybridAttention::decayBackward(100.f, step, actual, 1.f, dstep, dscale);
        const double derivative = expected == 0 ? 0 : -expected * hazard;
        check(close(actual, expected, 2e-6) && close(dscale, derivative, 2e-6) &&
                  close(dstep, derivative / (1. + std::exp(-double(step))) / softplus, 2e-6),
              "GatedDeltaNet decay independent double oracle step=" + std::to_string(step));
        Layer layer = operation(LayerType::GatedDeltaNet);
        layer.embed_dim = 2;
        layer.num_heads = layer.num_kv_heads = 1;
        layer.head_dim = layer.out_features = 2;
        layer.kernel_size = 1;
        layer.seq_len = 3;
        layer.causal = true;
        layer.use_bias = false;
        const auto geometry = RuntimeHybridAttention::geometry(layer);
        layer.weights = filled(geometry.parameters, .5);
        layer.weights[geometry.decay] = 100;
        layer.weights[geometry.dt] = step;
        std::fill_n(layer.weights.data() + geometry.alpha, 2, 0.f);
        check(gradient(layer, {filled(6)}, filled(6, .7), true, .004),
              "GatedDeltaNet saturated decay all derivatives step=" + std::to_string(step));
    }
    for (LayerType type : {LayerType::LayerNorm, LayerType::GroupNorm, LayerType::InstanceNorm2d})
        for (bool bias : {false, true}) {
            Layer layer = operation(type);
            layer.in_features = 3;
            layer.in_channels = 2;
            layer.input_height = 2;
            layer.input_width = 3;
            layer.num_groups = 2;
            layer.affine = true;
            layer.use_bias = bias;
            layer.weights = type == LayerType::LayerNorm ? Values{1.2f, .8f, -.5f, .2f, -.3f, .4f}
                                                         : Values{1.2f, .8f, .2f, -.3f};
            check(gradient(layer, {filled(12)}, filled(12, .7)),
                  layer.type + " affine packed derivatives use_bias=" + std::to_string(bias));
        }
    for (LayerType type : {LayerType::Softmax, LayerType::LogSoftmax})
        for (int axis : {0, 1, 2, -1}) {
            Layer layer = operation(type);
            layer.shape = {2, 3, 2};
            layer.axis = axis;
            check(gradient(layer, {filled(12)}, filled(12, .7)),
                  layer.type + " axis=" + std::to_string(axis));
        }
    {
        Layer layer = operation(LayerType::GroupNorm);
        layer.in_channels = 4;
        layer.input_height = 2;
        layer.input_width = 3;
        layer.num_groups = 2;
        layer.affine = true;
        layer.use_bias = true;
        layer.weights = filled(8, .7);
        check(gradient(layer, {filled(48)}, filled(48, .7)),
              "GroupNorm two batches input and packed derivatives");
    }
    for (LayerType type : {LayerType::LayerNorm, LayerType::RMSNorm, LayerType::BatchNorm1d,
                           LayerType::GroupNorm, LayerType::InstanceNorm2d}) {
        Layer layer = operation(type);
        layer.in_features = 3;
        layer.in_channels = 2;
        layer.input_height = 2;
        layer.input_width = 3;
        layer.num_groups = 2;
        layer.affine = false;
        layer.track_running_stats = false;
        layer.eps = 0;
        check(gradient(layer, {filled(12)}, filled(12, .7)),
              layer.type + " zero epsilon on nonconstant groups");
    }
    for (LayerType type : {LayerType::MaxPool2d, LayerType::AvgPool2d}) {
        Layer layer = operation(type);
        layer.in_channels = 2;
        layer.input_height = 3;
        layer.input_width = 5;
        layer.kernel_h = 2;
        layer.kernel_w = 3;
        layer.stride_h = 1;
        layer.stride_w = 2;
        layer.pad_h = 1;
        layer.pad_w = 0;
        const auto input = filled(30);
        const auto output = forward({input}, layer, true);
        check(output.size() == 16, layer.type + " asymmetric output geometry");
        check(gradient(layer, {input}, filled(output.size(), .7)),
              layer.type + " asymmetric input derivatives");
    }
    for (LayerType type : {LayerType::MaxPool1d, LayerType::AvgPool1d}) {
        Layer layer = operation(type);
        layer.in_channels = 2;
        layer.kernel_size = 3;
        layer.stride = 2;
        layer.padding = 1;
        const auto input = filled(14), output = forward({input}, layer, true);
        check(output.size() == 8, layer.type + " scalar metadata output geometry");
        check(gradient(layer, {input}, filled(output.size(), .7)),
              layer.type + " scalar metadata input derivatives");
    }
    for (bool optimized : {false, true})
        for (LayerType type : {LayerType::Conv1d, LayerType::Conv2d, LayerType::DepthwiseConv2d,
                               LayerType::ConvTranspose2d}) {
            RuntimeLayerOps::setHardwareAcceleration(optimized);
            Layer layer = operation(type);
            layer.in_channels = 2;
            layer.out_channels = 3;
            layer.kernel_size = 2;
            layer.stride = 2;
            layer.padding = 1;
            layer.input_height = 3;
            layer.input_width = 4;
            layer.use_bias = true;
            const bool one = type == LayerType::Conv1d,
                       depthwise = type == LayerType::DepthwiseConv2d;
            if (depthwise)
                layer.out_channels = layer.in_channels;
            const size_t parameters = (depthwise ? 2 : 6) * (one ? 2 : 4) + layer.out_channels;
            layer.weights = filled(parameters, .4);
            const auto input = filled(one ? 14 : 24), output = forward({input}, layer, true);
            check(gradient(layer, {input}, filled(output.size(), .7)),
                  layer.type + " packed derivatives optimized=" + std::to_string(optimized));
        }
    RuntimeLayerOps::setHardwareAcceleration(false);
    {
        Layer layer = operation(LayerType::GEGLU);
        layer.seq_len = 2;
        layer.out_features = 3;
        check(gradient(layer, {filled(12)}, filled(6, .7)), "GEGLU gated activation derivative");
    }
    for (LayerType type : {LayerType::RNN, LayerType::LSTM, LayerType::GRU})
        for (bool bias : {false, true}) {
            Layer layer = operation(type);
            layer.seq_len = 3;
            layer.in_features = 2;
            layer.out_features = 3;
            layer.use_bias = bias;
            const int gates = type == LayerType::LSTM ? 4 : type == LayerType::GRU ? 3 : 1;
            layer.weights = filled(size_t(gates) * 3 * (2 + 3 + (bias ? 2 : 0)), 0.7);
            const auto input = filled(6), upstream = filled(9, 0.6);
            const auto actual = forward({input}, layer, true), expected = recurrent(layer, input);
            bool same = actual.size() == expected.size();
            for (size_t i = 0; same && i < actual.size(); ++i)
                same = close(actual[i], expected[i], 2e-6);
            check(same, layer.type + " independent recurrent forward bias=" + std::to_string(bias));
            check(gradient(layer, {input}, upstream, true, 0.001),
                  layer.type + " recurrent input and packed parameter derivatives");
        }
    for (int geometry = 0; geometry < 3; ++geometry) {
        Layer layer = operation(LayerType::RMSNorm);
        layer.affine = true;
        layer.use_bias = true;
        if (geometry == 0)
            layer.in_features = 3;
        if (geometry == 1)
            layer.embed_dim = 3;
        if (geometry == 2)
            layer.shape = {2, 3};
        layer.weights = {1.2f, .8f, -.5f, .2f, -.3f, .4f};
        check(gradient(layer, {filled(6)}, filled(6, 0.7)),
              "RMSNorm width fallback and unused beta derivatives " + std::to_string(geometry));
    }
    for (bool training : {false, true}) {
        Layer layer = operation(LayerType::BatchNorm1d);
        layer.in_channels = 2;
        layer.affine = true;
        layer.use_bias = true;
        layer.track_running_stats = true;
        layer.running_mean = {.5f, -.2f};
        layer.running_var = {1.5f, .7f};
        layer.weights = {1.2f, .8f, .2f, -.3f};
        check(gradient(layer, {filled(8)}, filled(8, 0.7), training),
              "BatchNorm running versus batch statistics training=" + std::to_string(training));
    }
    {
        Layer layer = operation(LayerType::BatchNorm1d);
        layer.in_channels = 2;
        layer.affine = layer.use_bias = true;
        layer.track_running_stats = false;
        layer.weights = {1.2f, .8f, .3f};
        check(gradient(layer, {filled(8)}, filled(8, .7)),
              "BatchNorm incomplete beta block remains unused in backward");
    }
    {
        Layer layer = operation(LayerType::BatchNorm2d);
        layer.in_channels = 2;
        layer.input_height = layer.input_width = 2;
        layer.affine = false;
        layer.track_running_stats = false;
        check(gradient(layer, {filled(12)}, filled(12, 0.7)),
              "BatchNorm spatial fallback preserves forward channel layout");
    }
    for (LayerType type : {LayerType::SelfAttention, LayerType::CrossAttention})
        for (bool bias : {false, true})
            for (bool optimized : {false, true}) {
                RuntimeLayerOps::setHardwareAcceleration(optimized);
                Layer layer = operation(type);
                layer.embed_dim = layer.in_features = 4;
                layer.num_heads = 2;
                layer.seq_len = 3;
                layer.causal = true;
                layer.use_bias = bias;
                const bool self = type == LayerType::SelfAttention;
                layer.weights = filled(64 + (bias ? (self ? 16 : 4) : 0), 0.4);
                Inputs input{filled(12)};
                if (!self)
                    input.push_back(filled(20, 0.5));
                check(gradient(layer, input, filled(12, .6), true, 0.001),
                      layer.type + " biases and projections optimized=" +
                          std::to_string(optimized) + " bias=" + std::to_string(bias));
            }
    for (bool optimized : {false, true}) {
        RuntimeLayerOps::setHardwareAcceleration(optimized);
        Layer layer = operation(LayerType::SelfAttention);
        layer.embed_dim = layer.num_heads = 1;
        layer.seq_len = 2;
        layer.causal = true;
        layer.use_bias = false;
        layer.weights = {1, -1e10f, 1, 1};
        check(forward({{1, 2}}, layer, true) == Values({1, 1}),
              "Causal attention excludes future logits below -1e9");
        Inputs dx;
        Values x{1, 2}, dy{1, 0};
        check(RuntimeLayerDispatch::cpu_backward_layer({&x}, {&dy}, dx, layer, true) &&
                  dx.size() == 1 && dx[0] == Values({1, 0}),
              "Causal attention extreme negative logits adjoint optimized=" +
                  std::to_string(optimized));
    }
    RuntimeLayerOps::setHardwareAcceleration(false);
    {
        Layer layer = operation(LayerType::Divide);
        Inputs input{{2e-8f, -3e-8f}, {1e-10f, -1e-10f}};
        Values dy{1, 1};
        Inputs gradient;
        check(RuntimeLayerDispatch::cpu_backward_layer(refs(input), {&dy}, gradient, layer, true) &&
                  gradient.size() == 2 && gradient[1] == Values({0, 0}),
              "Divide clamped denominator derivative is zero");
        input = {{1e20f}, {1e20f}};
        dy = {1};
        check(RuntimeLayerDispatch::cpu_backward_layer(refs(input), {&dy}, gradient, layer, true) &&
                  gradient.size() == 2 && std::abs(gradient[1][0] / -1e-20f - 1) < 1e-6,
              "Divide avoids overflow in squared denominator");
        Mimir::TypedTensor a({1}, Mimir::DType::F64), b({1}, Mimir::DType::F64),
            g({1}, Mimir::DType::F64), ga({1}, Mimir::DType::F64), gb({1}, Mimir::DType::F64);
        a.set(0, 1e200);
        b.set(0, 1e200);
        g.set(0, 1);
        Mimir::TypedKernels::binaryBackward(a, b, g, ga, gb, Mimir::TypedKernels::BinaryOp::Divide);
        check(std::abs(gb.get(0) / -1e-200 - 1) < 1e-12,
              "Typed Divide F64 avoids overflow in squared denominator");
    }
    {
        Layer layer = operation(LayerType::GELU);
        Values x{1e20f, -1e20f}, dy{1, 1};
        Inputs dx;
        check(RuntimeLayerDispatch::cpu_backward_layer({&x}, {&dy}, dx, layer, true) &&
                  dx.size() == 1 && dx[0] == Values({1, 0}),
              "GELU finite saturation derivatives");
        check(Mimir::CpuFusion::backward<LayerType::GELU>(x[0], 1, layer) == 1 &&
                  Mimir::CpuFusion::backward<LayerType::GELU>(x[1], 1, layer) == 0,
              "GELU fusion finite saturation derivatives");
        check(std::signbit(Mimir::CpuFusion::backward<LayerType::GELU>(x[1], -1, layer)) &&
                  !std::signbit(Mimir::CpuFusion::backward<LayerType::GELU>(x[1], 1, layer)),
              "GELU fusion saturated gradient preserves signed zero");
    }
}
}
int main() {
    try {
        run();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "CPU_FORMULA_AUDIT " << checks << " checks, " << failures << " failures\n";
    return failures ? 1 : 0;
}
