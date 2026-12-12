#include "checkpoint_test_fixture.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
using B = std::string;
void var(B &s, uint64_t n) {
    while (n >= 128) {
        s += char((n & 127) | 128);
        n >>= 7;
    }
    s += char(n);
}
B v(int field, uint64_t n) {
    B s;
    var(s, uint64_t(field) << 3);
    var(s, n);
    return s;
}
B b(int field, const B &data) {
    B s;
    var(s, (uint64_t(field) << 3) | 2);
    var(s, data.size());
    return s + data;
}
B raw32(const std::vector<float> &values) {
    B s;
    for (float f : values) {
        uint32_t n;
        std::memcpy(&n, &f, 4);
        for (int k = 0; k < 4; ++k)
            s += char(n >> (8 * k));
    }
    return s;
}
B weightTensor(const B &name, const std::vector<size_t> &dims, const std::vector<float> &values) {
    B t;
    for (auto d : dims)
        t += v(1, d);
    return t + v(2, 1) + b(8, name) + b(9, raw32(values));
}
B doubleTensor(const B &name, const std::vector<size_t> &dims, const std::vector<double> &values) {
    B t, raw;
    for (auto d : dims)
        t += v(1, d);
    for (auto value : values) {
        uint64_t bits;
        std::memcpy(&bits, &value, 8);
        for (int k = 0; k < 8; ++k)
            raw += char(bits >> (8 * k));
    }
    return t + v(2, 11) + b(8, name) + b(10, raw);
}
B floatAttr(const B &name, float f) {
    B bits = raw32({f}), fixed;
    var(fixed, (2 << 3) | 5);
    return b(1, name) + fixed + bits + v(20, 1);
}
B intsAttr(const B &name, std::initializer_list<int> values) {
    B s = b(1, name) + v(20, 7);
    for (int n : values)
        s += v(8, n);
    return s;
}
B node(const B &op, std::initializer_list<B> inputs, const B &output,
       const std::vector<B> &attrs = {}) {
    B s;
    for (auto &input : inputs)
        s += b(1, input);
    s += b(2, output) + b(3, "external_" + output) + b(4, op);
    for (const auto &attr : attrs)
        s += b(5, attr);
    return s;
}
B value(const B &name, std::initializer_list<int> shape, int dtype = 1) {
    B dims;
    for (int d : shape)
        dims += b(1, d < 0 ? b(2, "batch") : v(1, d));
    return b(1, name) + b(2, b(1, v(1, dtype) + b(2, dims)));
}
void write(const std::filesystem::path &path, const B &graph) {
    std::ofstream(path, std::ios::binary)
        << v(1, 13) + b(7, b(2, "external_graph") + graph) + b(8, v(2, 18));
}
void require(bool ok, const std::string &error) {
    if (!ok)
        throw std::runtime_error(error);
}
void close(const std::vector<float> &actual, const std::vector<float> &expected) {
    require(actual.size() == expected.size(), "prediction shape mismatch");
    for (size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - expected[i]) < 2e-4f,
                "prediction value mismatch at " + std::to_string(i) + ": " +
                    std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
}
} // namespace
int main() {
    using namespace CheckpointTest;
    try {
        Directory tmp;
        std::string error;
        auto options = loadOptions(CheckpointFormat::Onnx);
        // No Mimir metadata: independent standard protobuf graph with real DAG
        // edges.
        B dense = b(11, value("input", {-1, 3})) + b(12, value("prediction", {-1, 2}));
        dense += b(5, doubleTensor("W", {3, 2}, {-.2, .4, 0, .6, .2, .8})) +
                 b(5, doubleTensor("bias", {2}, {1, 1.2}));
        // Deliberately shuffled node order exercises topological reconstruction.
        dense += b(1, node("Mul", {"twice", "activation"}, "prediction"));
        dense += b(1, node("Add", {"activation", "activation"}, "twice"));
        dense += b(1, node("Relu", {"affine"}, "activation"));
        dense += b(1, node("Add", {"projection", "bias"}, "affine"));
        dense += b(1, node("MatMul", {"input", "W"}, "projection"));
        const auto path = tmp.path / "external.onnx";
        write(path, dense);
        Model model;
        require(load_checkpoint(model, path.string(), options, &error), error);
        close(model.forwardPass(std::vector<float>{1, 2, 3, 3, 2, 1}, false),
              {3.92f, 54.08f, .72f, 38.72f});
        require(model.modelConfig["import_report"]["architecture_source"] == "declared_graph",
                "missing import provenance");
        require(model.modelConfig["import_report"]["nodes"].size() == 5,
                "incorrect detected node inventory");
        // A different graph can replace a live model without relying on Mimir
        // names.
        B conv = b(11, value("image", {1, 1, 3, 3})) + b(12, value("logits", {1, 2}));
        conv += b(5, weightTensor("filter", {1, 1, 2, 2}, {1, 1, 1, 1})) +
                b(5, weightTensor("conv_bias", {1}, {.5f}));
        conv += b(5, weightTensor("gamma", {1}, {2})) + b(5, weightTensor("beta", {1}, {1})) +
                b(5, weightTensor("mean", {1}, {0})) + b(5, weightTensor("var", {1}, {1}));
        conv +=
            b(5, weightTensor("fc", {1, 2}, {2, -1})) + b(5, weightTensor("fc_bias", {2}, {1, 2}));
        conv += b(1, node("Conv", {"image", "filter", "conv_bias"}, "features"));
        conv += b(1, node("BatchNormalization", {"features", "gamma", "beta", "mean", "var"},
                          "normalized"));
        conv += b(1, node("Relu", {"normalized"}, "positive"));
        conv += b(1, node("MaxPool", {"positive"}, "pooled", {intsAttr("kernel_shape", {2, 2})}));
        conv += b(1, node("Flatten", {"pooled"}, "flat"));
        conv += b(1, node("Gemm", {"flat", "fc", "fc_bias"}, "logits",
                          {floatAttr("alpha", .5f), floatAttr("beta", 2.f)}));
        write(path, conv);
        require(load_checkpoint(model, path.string(), options, &error), error);
        const float pooled = 28.5f * 2.f / std::sqrt(1.00001f) + 1.f;
        close(model.forwardPass(std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}, false),
              {pooled + 2.f, -.5f * pooled + 4.f});
        // Invalid node attributes are diagnosed before mutating the existing graph.
        const auto before = weights(model);
        const auto originalConfig = model.modelConfig;
        write(path, b(11, value("X", {1, 1})) + b(12, value("Y", {1, 1})) +
                        b(1, node("UnknownExternalOp", {"X"}, "Y")));
        require(!load_checkpoint(model, path.string(), options, &error) &&
                    error.find("UnknownExternalOp") != std::string::npos,
                "unsupported node accepted");
        require(weights(model) == before && model.modelConfig == originalConfig,
                "failed import changed model");
        // Each dimension fits int, but the native CHW indexing products do not.
        // These fixtures contain only one weight, so rejection needs no big buffer.
        for (const auto &oversized : std::vector<B>{
                 b(11, value("X", {1, 1, 50000, 50000})) + b(12, value("Y", {1, 1, 50000, 50000})) +
                     b(5, weightTensor("small_filter", {1, 1, 1, 1}, {1})) +
                     b(1, node("Conv", {"X", "small_filter"}, "Y")),
                 b(11, value("X", {1, 1, 1, 1})) + b(12, value("Y", {1, 1, 100001, 100001})) +
                     b(5, weightTensor("small_filter", {1, 1, 1, 1}, {1})) +
                     b(1, node("Conv", {"X", "small_filter"}, "Y",
                               {intsAttr("pads", {50000, 50000, 50000, 50000})}))}) {
            write(path, oversized);
            require(!load_checkpoint(model, path.string(), options, &error) &&
                        error.find("integer") != std::string::npos,
                    "oversized native spatial indexing was accepted");
            require(weights(model) == before && model.modelConfig == originalConfig,
                    "oversized spatial graph changed the existing model");
        }
        // External raw tensor files and FP16 initializers are read by the native
        // codec.
        const auto data = tmp.path / "weights.bin";
        std::ofstream(data, std::ios::binary) << "skip" << raw32({2});
        B external = v(1, 1) + v(1, 1) + v(2, 1) + b(8, "external_weight") + v(14, 1);
        for (const auto &kv : std::vector<std::pair<B, B>>{
                 {"location", "weights.bin"}, {"offset", "4"}, {"length", "4"}})
            external += b(13, b(1, kv.first) + b(2, kv.second));
        B small = b(11, value("X", {1, 1})) + b(12, value("Y", {1, 1})) + b(5, external) +
                  b(1, node("MatMul", {"X", "external_weight"}, "Y"));
        write(path, small);
        require(load_checkpoint(model, path.string(), options, &error), error);
        close(model.forwardPass(std::vector<float>{3}, false), {6});
        B halfWeight = v(1, 1) + v(1, 1) + v(2, 10) + b(8, "half_weight") + b(9, B("\0\x40", 2));
        write(path, b(11, value("X", {1, 1}, 10)) + b(12, value("Y", {1, 1}, 10)) +
                        b(5, halfWeight) + b(1, node("MatMul", {"X", "half_weight"}, "Y")));
        require(load_checkpoint(model, path.string(), options, &error), error);
        close(model.forwardPass(std::vector<float>{3}, false), {6});
        std::cout << "EXTERNAL_ONNX_GRAPH_RECONSTRUCTION_OK\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
