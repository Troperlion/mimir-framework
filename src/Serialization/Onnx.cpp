#include "Onnx.hpp"
#include "../Model.hpp"
#include "CheckpointFileIO.hpp"
#include "CheckpointLoadTransaction.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>

namespace Mimir::Serialization {
namespace {
// Small bounded protobuf wire codec; no protobuf/ONNX runtime dependency.
using Bytes = std::string;
void var(Bytes &b, uint64_t v) {
    while (v > 127) {
        b += char((v & 127) | 128);
        v >>= 7;
    }
    b += char(v);
}
Bytes integer(int f, uint64_t v) {
    Bytes b;
    var(b, uint64_t(f) << 3);
    var(b, v);
    return b;
}
Bytes field(int f, const Bytes &v) {
    Bytes b;
    var(b, (uint64_t(f) << 3) | 2);
    var(b, v.size());
    return b + v;
}
struct Wire {
    int id, kind;
    uint64_t number = 0;
    Bytes data;
};
uint64_t readvar(const Bytes &b, size_t &p) {
    uint64_t v = 0;
    for (int n = 0; n < 10; ++n) {
        if (p == b.size())
            throw std::runtime_error("ONNX: truncated varint");
        auto c = uint8_t(b[p++]);
        if (n == 9 && c > 1)
            throw std::runtime_error("ONNX: varint overflow");
        v |= uint64_t(c & 127) << (7 * n);
        if (!(c & 128))
            return v;
    }
    throw std::runtime_error("ONNX: invalid varint");
}
std::vector<Wire> parse(const Bytes &b) {
    std::vector<Wire> r;
    size_t p = 0;
    while (p < b.size()) {
        auto key = readvar(b, p);
        Wire w{int(key >> 3), int(key & 7), 0, {}};
        if (!w.id || (key >> 3) > 0x1fffffff)
            throw std::runtime_error("ONNX: invalid field");
        if (w.kind == 0)
            w.number = readvar(b, p);
        else {
            size_t n;
            if (w.kind == 2)
                n = readvar(b, p);
            else if (w.kind == 5)
                n = 4;
            else if (w.kind == 1)
                n = 8;
            else
                throw std::runtime_error("ONNX: unsupported wire type");
            if (n > b.size() - p)
                throw std::runtime_error("ONNX: truncated field");
            w.data = b.substr(p, n);
            p += n;
        }
        r.push_back(std::move(w));
    }
    return r;
}
Bytes text(const std::vector<Wire> &w, int f) {
    for (auto &x : w)
        if (x.id == f)
            return x.data;
    return {};
}
uint64_t num(const std::vector<Wire> &w, int f, uint64_t fallback = 0) {
    for (auto &x : w)
        if (x.id == f)
            return x.number;
    return fallback;
}
Bytes raw(const float *p, size_t n) {
    Bytes b;
    b.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, 4);
        for (int k = 0; k < 4; ++k)
            b += char(u >> (8 * k));
    }
    return b;
}
Bytes tensor(const Bytes &name, const std::vector<size_t> &dims, const float *p, size_t n) {
    Bytes b;
    for (auto d : dims)
        b += integer(1, d);
    return b + integer(2, 1) + field(8, name) + field(9, raw(p, n));
}
Bytes value(const Bytes &name, int width) {
    Bytes shape = field(1, field(2, "batch")) + field(1, integer(1, width));
    return field(1, name) + field(2, field(1, integer(1, 1) + field(2, shape)));
}
Bytes attr(const Bytes &name, int v) { return field(1, name) + integer(3, v) + integer(20, 2); }
std::string op(const Layer &l) {
    switch (l.type_enum) {
    case LayerType::Linear:
        return "Gemm";
    case LayerType::ReLU:
        return "Relu";
    case LayerType::Sigmoid:
        return "Sigmoid";
    case LayerType::Tanh:
        return "Tanh";
    default:
        throw std::runtime_error("ONNX: unsupported layer " + l.name + " (" + l.type + ")");
    }
}
using Shape = std::vector<int64_t>;
struct ImportedTensor {
    Shape shape;
    int dtype = 0;
    std::vector<float> values;
    std::vector<int64_t> integers;
};
size_t countOf(const Shape &shape) {
    size_t count = 1;
    for (auto dim : shape) {
        if (dim <= 0 || uint64_t(dim) > SIZE_MAX || count > SIZE_MAX / size_t(dim))
            throw std::runtime_error("ONNX: requires fixed positive tensor dimensions here");
        count *= size_t(dim);
    }
    return count;
}
int dimension(int64_t dim) {
    if (dim <= 0 || dim > std::numeric_limits<int>::max())
        throw std::runtime_error("ONNX: dimension outside native integer range");
    return int(dim);
}
uint64_t little(const Bytes &data, size_t position, size_t bytes) {
    if (position > data.size() || bytes > data.size() - position)
        throw std::runtime_error("ONNX: truncated numeric data");
    uint64_t bits = 0;
    for (size_t i = 0; i < bytes; ++i)
        bits |= uint64_t(uint8_t(data[position + i])) << (8 * i);
    return bits;
}
float floating(uint32_t bits) {
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}
float half(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000) << 16;
    const unsigned exponent = (bits >> 10) & 31, mantissa = bits & 1023;
    if (exponent == 31)
        return floating(sign | 0x7f800000 | (mantissa << 13));
    if (exponent)
        return floating(sign | ((exponent + 112) << 23) | (mantissa << 13));
    return std::copysign(std::ldexp(float(mantissa), -24), sign ? -1.f : 1.f);
}
std::vector<uint64_t> repeated(const std::vector<Wire> &fields, int id) {
    std::vector<uint64_t> result;
    for (const auto &f : fields)
        if (f.id == id) {
            if (f.kind == 0)
                result.push_back(f.number);
            else if (f.kind == 2) {
                size_t p = 0;
                while (p < f.data.size())
                    result.push_back(readvar(f.data, p));
            } else
                throw std::runtime_error("ONNX: invalid packed integer field");
        }
    return result;
}
Bytes externalBytes(const std::vector<Wire> &fields, const fs::path &modelPath, size_t expected) {
    std::map<std::string, std::string> attributes;
    for (const auto &f : fields)
        if (f.id == 13) {
            auto entry = parse(f.data);
            const auto key = text(entry, 1);
            if (!attributes.emplace(key, text(entry, 2)).second)
                throw std::runtime_error("ONNX: duplicate external-data property");
        }
    if (!attributes.count("location"))
        throw std::runtime_error("ONNX: missing external-data location");
    const fs::path relative(attributes.at("location"));
    if (relative.empty() || relative.is_absolute() || relative.has_root_name())
        throw std::runtime_error("ONNX: external-data location must be relative");
    for (const auto &part : relative)
        if (part == "..")
            throw std::runtime_error("ONNX: external-data traversal forbidden");
    const auto base = fs::weakly_canonical(
        modelPath.parent_path().empty() ? fs::path(".") : modelPath.parent_path());
    const auto source = fs::weakly_canonical(base / relative);
    const auto inside = source.lexically_relative(base);
    if (inside.empty() || *inside.begin() == "..")
        throw std::runtime_error("ONNX: external-data escapes model directory");
    auto number = [&](const char *key, uint64_t fallback) {
        auto it = attributes.find(key);
        if (it == attributes.end())
            return fallback;
        if (it->second.empty() || it->second.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("ONNX: invalid external-data offset/length");
        size_t read = 0;
        const auto n = std::stoull(it->second, &read);
        if (read != it->second.size())
            throw std::runtime_error("ONNX: invalid external-data number");
        return uint64_t(n);
    };
    const auto offset = number("offset", 0), length = number("length", expected);
    if (length != expected || offset > fs::file_size(source) ||
        length > fs::file_size(source) - offset ||
        offset > uint64_t(std::numeric_limits<std::streamoff>::max()))
        throw std::runtime_error("ONNX: external-data byte range mismatch");
    if (expected > size_t(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("ONNX: external tensor exceeds stream size range");
    Bytes data(expected, '\0');
    std::ifstream input(source, std::ios::binary);
    input.seekg(std::streamoff(offset));
    if (!input.read(data.data(), std::streamsize(expected)))
        throw std::runtime_error("ONNX: cannot read external tensor data");
    return data;
}
ImportedTensor importedTensor(const Bytes &encoded, const fs::path &path) {
    auto fields = parse(encoded);
    ImportedTensor t;
    t.dtype = int(num(fields, 2));
    for (auto d : repeated(fields, 1)) {
        if (d > uint64_t(std::numeric_limits<int64_t>::max()))
            throw std::runtime_error("ONNX: invalid initializer dimension");
        t.shape.push_back(int64_t(d));
    }
    const size_t count = countOf(t.shape);
    size_t width = 0;
    int typed = 0;
    switch (t.dtype) {
    case 1:
        width = 4;
        typed = 4;
        break;
    case 10:
    case 16:
        width = 2;
        typed = 5;
        break;
    case 11:
        width = 8;
        typed = 10;
        break;
    case 7:
        width = 8;
        typed = 7;
        break;
    case 6:
        width = 4;
        typed = 5;
        break;
    default:
        throw std::runtime_error("ONNX: unsupported initializer dtype " + std::to_string(t.dtype));
    }
    if (count > SIZE_MAX / width)
        throw std::runtime_error("ONNX: initializer byte size overflow");
    Bytes data = text(fields, 9);
    const bool external = num(fields, 14) == 1;
    if (num(fields, 14) > 1)
        throw std::runtime_error("ONNX: unsupported data location");
    if (external) {
        if (!data.empty())
            throw std::runtime_error("ONNX: tensor has inline and external data");
        data = externalBytes(fields, path, count * width);
    } else
        for (const auto &f : fields)
            if (f.id == 13)
                throw std::runtime_error("ONNX: external data without EXTERNAL location");
    if (data.empty()) {
        if (typed == 4 || typed == 10) {
            for (const auto &f : fields)
                if (f.id == typed) {
                    if (f.kind != 2 && f.kind != (typed == 4 ? 5 : 1))
                        throw std::runtime_error("ONNX: invalid floating initializer field");
                    data += f.data;
                }
        } else {
            auto integers = repeated(fields, typed);
            if (integers.size() != count)
                throw std::runtime_error("ONNX: typed initializer size mismatch");
            for (auto bits : integers)
                for (size_t k = 0; k < width; ++k)
                    data += char(bits >> (8 * k));
        }
    }
    if (data.size() != count * width)
        throw std::runtime_error("ONNX: initializer data size mismatch");
    if (t.dtype == 7 || t.dtype == 6) {
        t.integers.reserve(count);
        for (size_t i = 0; i < count; ++i)
            t.integers.push_back(t.dtype == 7 ? int64_t(little(data, i * 8, 8))
                                              : int32_t(little(data, i * 4, 4)));
    } else {
        t.values.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const auto bits = little(data, i * width, width);
            if (t.dtype == 1)
                t.values[i] = floating(uint32_t(bits));
            else if (t.dtype == 10)
                t.values[i] = half(uint16_t(bits));
            else if (t.dtype == 16)
                t.values[i] = floating(uint32_t(bits) << 16);
            else {
                double value;
                std::memcpy(&value, &bits, 8);
                t.values[i] = float(value);
            }
        }
    }
    for (const auto &f : fields)
        if (f.id == 3)
            throw std::runtime_error("ONNX: segmented tensor unsupported");
    return t;
}
struct ImportedValue {
    std::string name;
    Shape shape;
    int dtype = 0;
};
ImportedValue importedValue(const Bytes &encoded) {
    auto fields = parse(encoded);
    ImportedValue result;
    result.name = text(fields, 1);
    auto type = parse(text(fields, 2));
    auto tensorType = parse(text(type, 1));
    result.dtype = int(num(tensorType, 1));
    if (result.name.empty() || tensorType.empty())
        throw std::runtime_error("ONNX: unnamed or non-tensor graph value");
    for (const auto &d : parse(text(tensorType, 2)))
        if (d.id == 1) {
            auto dim = parse(d.data);
            bool concrete = false;
            for (const auto &f : dim)
                if (f.id == 1) {
                    if (!f.number || f.number > uint64_t(std::numeric_limits<int>::max()))
                        throw std::runtime_error("ONNX: invalid graph dimension");
                    result.shape.push_back(int64_t(f.number));
                    concrete = true;
                    break;
                }
            if (!concrete)
                result.shape.push_back(-1);
        }
    return result;
}
struct ImportedNode {
    std::string op, name, domain;
    std::vector<std::string> inputs, outputs;
    std::map<std::string, std::vector<Wire>> attributes;
    explicit ImportedNode(const Bytes &encoded) {
        auto fields = parse(encoded);
        op = text(fields, 4);
        name = text(fields, 3);
        domain = text(fields, 7);
        for (const auto &f : fields) {
            if (f.id == 1)
                inputs.push_back(f.data);
            if (f.id == 2)
                outputs.push_back(f.data);
            if (f.id == 5) {
                auto a = parse(f.data);
                if (!attributes.emplace(text(a, 1), std::move(a)).second)
                    throw std::runtime_error("ONNX: duplicate node attribute");
            }
        }
        if (op.empty() || outputs.size() != 1 || outputs[0].empty())
            throw std::runtime_error("ONNX: requires one output per supported node");
        if (!domain.empty() && domain != "ai.onnx")
            throw std::runtime_error("ONNX: custom operator domain unsupported: " + domain +
                                     "::" + op);
    }
    void allowed(std::initializer_list<const char *> names) const {
        for (const auto &entry : attributes) {
            bool found = false;
            for (const auto *name : names)
                found = found || entry.first == name;
            if (!found)
                throw std::runtime_error("unsupported attribute " + entry.first);
        }
    }
    int64_t integer(const char *key, int64_t fallback) const {
        auto it = attributes.find(key);
        if (it == attributes.end())
            return fallback;
        if (num(it->second, 20) != 2)
            throw std::runtime_error(std::string("integer attribute required: ") + key);
        return int64_t(num(it->second, 3));
    }
    float real(const char *key, float fallback) const {
        auto it = attributes.find(key);
        if (it == attributes.end())
            return fallback;
        if (num(it->second, 20) != 1)
            throw std::runtime_error(std::string("float attribute required: ") + key);
        auto value = text(it->second, 2);
        if (value.size() != 4)
            throw std::runtime_error("invalid float attribute");
        return floating(uint32_t(little(value, 0, 4)));
    }
    std::string string(const char *key, const std::string &fallback) const {
        auto it = attributes.find(key);
        if (it == attributes.end())
            return fallback;
        if (num(it->second, 20) != 3)
            throw std::runtime_error(std::string("string attribute required: ") + key);
        return text(it->second, 4);
    }
    Shape ints(const char *key, Shape fallback = {}) const {
        auto it = attributes.find(key);
        if (it == attributes.end())
            return fallback;
        if (num(it->second, 20) != 7)
            throw std::runtime_error(std::string("integers attribute required: ") + key);
        Shape values;
        for (auto v : repeated(it->second, 8))
            values.push_back(int64_t(v));
        return values;
    }
};
struct ImportedGraph {
    std::vector<Layer> layers;
    std::map<std::string, ImportedTensor> tensors;
    std::map<std::string, Shape> shapes;
    std::map<std::string, std::string> values;
    std::set<std::string> materialized;
    nlohmann::json report = nlohmann::json::array();
    fs::path path;
    int64_t opset = 0;
    int64_t ir = 0;
    std::string input, output, name;
    size_t nextName = 0;
    std::string fresh() { return "__onnx_value_" + std::to_string(nextName++); }
    void floatingTensor(const std::string &key) const {
        if (!tensors.count(key) || tensors.at(key).values.empty())
            throw std::runtime_error("constant floating tensor required: " + key);
    }
    std::string native(const std::string &key) {
        if (!values.count(key))
            values[key] = fresh();
        if (tensors.count(key) && materialized.insert(key).second) {
            floatingTensor(key);
            const auto &t = tensors.at(key);
            Layer l("onnx/constant_" + std::to_string(layers.size()), "Constant", t.values.size());
            l.inputs.clear();
            l.output = values[key];
            l.weights = t.values;
            l.shape.clear();
            for (auto d : t.shape)
                l.shape.push_back(dimension(d));
            layers.push_back(std::move(l));
        }
        return values.at(key);
    }
    static bool equalShape(const Shape &a, const Shape &b) { return a == b; }
    Shape addShape(const Shape &a, const Shape &b) const {
        if (a == b)
            return a;
        const size_t rank = std::max(a.size(), b.size());
        Shape result(rank, 1);
        for (size_t i = 0; i < rank; ++i) {
            const int64_t x = i < rank - a.size() ? 1 : a[i - (rank - a.size())],
                          y = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
            if (x == y)
                result[i] = x;
            else if (x == 1)
                result[i] = y;
            else if (y == 1)
                result[i] = x;
            else
                throw std::runtime_error("incompatible or ambiguous binary broadcast");
        }
        const Shape *small = nullptr;
        if (result == a)
            small = &b;
        else if (result == b)
            small = &a;
        else
            throw std::runtime_error("two-sided broadcast has no native flat suffix mapping");
        size_t leading = 0;
        while (leading < small->size() && (*small)[leading] == 1)
            ++leading;
        const size_t suffix = small->size() - leading;
        for (size_t i = 0; i < suffix; ++i)
            if ((*small)[leading + i] != result[result.size() - suffix + i])
                throw std::runtime_error("broadcast is not a native flat suffix");
        return result;
    }
    void oneInput(const ImportedNode &node) const {
        if (node.inputs.size() != 1)
            throw std::runtime_error("requires one input");
    }
    static void spatialSize(int64_t channels, int64_t height, int64_t width) {
        const uint64_t limit = std::numeric_limits<int>::max();
        const auto h = uint64_t(dimension(height)), w = uint64_t(dimension(width));
        const auto c = uint64_t(dimension(channels));
        // Native spatial runtimes index both image planes and complete CHW buffers
        // with int. Check each product before either multiplication or allocation.
        if (h > limit / w || c > limit / (h * w))
            throw std::runtime_error("native spatial tensor exceeds integer index range");
    }
    static void paddedSpatial(const Layer &layer) {
        if (int64_t(layer.input_height) + 2LL * layer.pad_h > std::numeric_limits<int>::max() ||
            int64_t(layer.input_width) + 2LL * layer.pad_w > std::numeric_limits<int>::max())
            throw std::runtime_error("native padded spatial dimensions exceed integer range");
    }
    void spatial(Layer &l, const Shape &shape) const {
        if (shape.size() != 4 || shape[0] != 1)
            throw std::runtime_error("native spatial operators require fixed NCHW batch 1");
        l.in_channels = dimension(shape[1]);
        l.input_height = dimension(shape[2]);
        l.input_width = dimension(shape[3]);
        spatialSize(l.in_channels, l.input_height, l.input_width);
    }
    void emit(size_t index, const ImportedNode &node) {
        Layer l("onnx/node_" + std::to_string(index), "Identity", 0);
        l.output = fresh();
        Shape out;
        auto first = [&]() -> const Shape & {
            if (node.inputs.empty())
                throw std::runtime_error("missing input");
            return shapes.at(node.inputs[0]);
        };
        auto source = [&](size_t i) -> const ImportedTensor & {
            if (i >= node.inputs.size())
                throw std::runtime_error("missing initializer input");
            floatingTensor(node.inputs[i]);
            return tensors.at(node.inputs[i]);
        };
        auto unary = [&](const char *nativeType) {
            oneInput(node);
            l.type = nativeType;
            l.inputs = {native(node.inputs[0])};
            out = first();
        };
        const auto &op = node.op;
        if (op == "Gemm" || op == "MatMul") {
            if (node.inputs.size() < 2 || node.inputs.size() > (op == "Gemm" ? 3U : 2U))
                throw std::runtime_error("invalid matrix input count");
            node.allowed(op == "Gemm" ? std::initializer_list<const char *>{"alpha", "beta",
                                                                            "transA", "transB"}
                                      : std::initializer_list<const char *>{});
            const auto &a = first();
            if (a.size() < 2 || a.back() <= 0 || (op == "Gemm" && a.size() != 2))
                throw std::runtime_error("requires known trailing matrix feature dimension");
            if (op == "Gemm" && node.integer("transA", 0) != 0)
                throw std::runtime_error("Gemm transA is unsupported");
            const int64_t trans = op == "Gemm" ? node.integer("transB", 0) : 0;
            if (trans != 0 && trans != 1)
                throw std::runtime_error("invalid transB");
            const float alpha = op == "Gemm" ? node.real("alpha", 1) : 1,
                        beta = op == "Gemm" ? node.real("beta", 1) : 1;
            if (!std::isfinite(alpha) || !std::isfinite(beta))
                throw std::runtime_error("nonfinite Gemm scaling");
            if (tensors.count(node.inputs[1])) {
                const auto &b = source(1);
                if (b.shape.size() != 2)
                    throw std::runtime_error("requires rank-2 constant matrix");
                const int in = dimension(b.shape[trans ? 1 : 0]),
                          outputs = dimension(b.shape[trans ? 0 : 1]);
                if (a.back() != in)
                    throw std::runtime_error("matrix inner dimensions mismatch");
                l.type = "Linear";
                l.in_features = in;
                l.out_features = outputs;
                l.use_bias = false;
                l.inputs = {native(node.inputs[0])};
                l.weights.resize(b.values.size());
                for (int o = 0; o < outputs; ++o)
                    for (int i = 0; i < in; ++i)
                        l.weights[size_t(o) * in + i] =
                            alpha * b.values[trans ? size_t(o) * in + i : size_t(i) * outputs + o];
                if (node.inputs.size() == 3 && !node.inputs[2].empty()) {
                    const auto &bias = source(2);
                    if (!(bias.shape.empty() || bias.shape == Shape{outputs} ||
                          bias.shape == Shape{1, outputs}))
                        throw std::runtime_error("Gemm requires scalar or vector constant bias");
                    for (int i = 0; i < outputs; ++i)
                        l.weights.push_back(beta *
                                            bias.values[bias.values.size() == 1 ? 0 : size_t(i)]);
                    l.use_bias = true;
                }
                out = a;
                out.back() = outputs;
            } else {
                if (op != "MatMul")
                    throw std::runtime_error("Gemm requires constant weights");
                const auto &b = shapes.at(node.inputs[1]);
                if (a.size() != 2 || b.size() != 2 || a[1] != b[0])
                    throw std::runtime_error(
                        "dynamic MatMul requires compatible fixed rank-2 matrices");
                l.type = "MatMul";
                l.in_features = dimension(a[0]);
                l.out_features = dimension(a[1]);
                l.embed_dim = dimension(b[1]);
                l.inputs = {native(node.inputs[0]), native(node.inputs[1])};
                out = {a[0], b[1]};
            }
        } else if (op == "Add" || op == "Mul" || op == "Sub" || op == "Div") {
            node.allowed({});
            if (node.inputs.size() != 2)
                throw std::runtime_error("binary operation requires two inputs");
            const auto &a = first();
            const auto &b = shapes.at(node.inputs[1]);
            if (op == "Add")
                out = addShape(a, b);
            else {
                if (a != b)
                    throw std::runtime_error("native binary operation requires identical shapes");
                out = a;
            }
            l.type = op == "Add"   ? "Add"
                     : op == "Mul" ? "Multiply"
                     : op == "Sub" ? "Subtract"
                                   : "Divide";
            l.inputs = {native(node.inputs[0]), native(node.inputs[1])};
        } else if (op == "Conv") {
            node.allowed({"auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"});
            spatial(l, first());
            const auto &w = source(1);
            if (w.shape.size() != 4 || w.shape[1] != l.in_channels || w.shape[2] != w.shape[3] ||
                node.integer("group", 1) != 1)
                throw std::runtime_error("Conv requires group 1 and square OIHW kernels");
            if (node.inputs.size() < 2 || node.inputs.size() > 3)
                throw std::runtime_error("invalid Conv input count");
            const auto kernel = node.ints("kernel_shape", {w.shape[2], w.shape[3]});
            if (kernel != Shape{w.shape[2], w.shape[3]})
                throw std::runtime_error("Conv kernel shape disagrees with weights");
            auto stride = node.ints("strides", {1, 1}), dilation = node.ints("dilations", {1, 1}),
                 pads = node.ints("pads", {0, 0, 0, 0});
            if (stride.size() != 2 || dilation.size() != 2 || pads.size() != 4 ||
                stride[0] != stride[1] || dilation[0] != dilation[1] || pads[0] != pads[1] ||
                pads[0] != pads[2] || pads[0] != pads[3] || pads[0] < 0 ||
                pads[0] > std::numeric_limits<int>::max())
                throw std::runtime_error(
                    "Conv requires uniform stride/dilation and symmetric padding");
            if (node.string("auto_pad", "NOTSET") != "NOTSET")
                throw std::runtime_error("Conv auto_pad requires explicit pads");
            l.type = "Conv2d";
            l.kernel_size = l.kernel_h = l.kernel_w = dimension(w.shape[2]);
            l.stride = l.stride_h = l.stride_w = dimension(stride[0]);
            l.dilation = l.dilation_h = l.dilation_w = dimension(dilation[0]);
            l.padding = l.pad_h = l.pad_w = int(pads[0]);
            l.out_channels = dimension(w.shape[0]);
            paddedSpatial(l);
            if (int64_t(l.dilation) * (l.kernel_h - 1) + 1 > std::numeric_limits<int>::max())
                throw std::runtime_error("native Conv effective kernel exceeds integer range");
            spatialSize(l.in_channels, l.kernel_h, l.kernel_w);
            l.use_bias = false;
            l.weights = w.values;
            if (node.inputs.size() == 3 && !node.inputs[2].empty()) {
                const auto &b = source(2);
                if (b.shape != Shape{l.out_channels})
                    throw std::runtime_error("Conv bias shape mismatch");
                l.weights.insert(l.weights.end(), b.values.begin(), b.values.end());
                l.use_bias = true;
            }
            if (int64_t(l.input_height) + 2LL * l.pad_h - int64_t(l.dilation) * (l.kernel_h - 1) -
                        1 <
                    0 ||
                int64_t(l.input_width) + 2LL * l.pad_w - int64_t(l.dilation) * (l.kernel_w - 1) -
                        1 <
                    0)
                throw std::runtime_error("Conv kernel exceeds padded input");
            const int64_t h = (int64_t(l.input_height) + 2LL * l.pad_h -
                               int64_t(l.dilation) * (l.kernel_h - 1) - 1) /
                                  l.stride +
                              1,
                          wout = (int64_t(l.input_width) + 2LL * l.pad_w -
                                  int64_t(l.dilation) * (l.kernel_w - 1) - 1) /
                                     l.stride +
                                 1;
            l.output_height = dimension(h);
            l.output_width = dimension(wout);
            spatialSize(l.out_channels, h, wout);
            out = {1, l.out_channels, h, wout};
            l.inputs = {native(node.inputs[0])};
        } else if (op == "BatchNormalization") {
            node.allowed({"epsilon", "momentum", "training_mode", "spatial"});
            if (node.inputs.size() != 5 || node.integer("training_mode", 0) != 0 ||
                node.integer("spatial", 1) != 1)
                throw std::runtime_error("only inference BatchNormalization is supported");
            const auto &shape = first();
            if (shape.size() != 2 && shape.size() != 4)
                throw std::runtime_error("BatchNormalization requires rank 2 or NCHW rank 4");
            const int channels = dimension(shape[1]);
            l.type = shape.size() == 4 ? "BatchNorm2d" : "BatchNorm1d";
            if (shape.size() == 4)
                spatial(l, shape);
            else
                l.in_channels = channels;
            for (size_t i = 1; i < 5; ++i)
                if (source(i).shape != Shape{channels})
                    throw std::runtime_error("BatchNormalization channel tensor mismatch");
            l.weights = source(1).values;
            l.weights.insert(l.weights.end(), source(2).values.begin(), source(2).values.end());
            l.running_mean = source(3).values;
            l.running_var = source(4).values;
            l.eps = node.real("epsilon", 1e-5f);
            if (!(l.eps > 0))
                throw std::runtime_error("BatchNormalization epsilon must be positive");
            l.track_running_stats = true;
            l.affine = true;
            l.use_bias = true;
            l.inputs = {native(node.inputs[0])};
            out = shape;
        } else if (op == "MaxPool" || op == "AveragePool" || op == "GlobalAveragePool") {
            oneInput(node);
            spatial(l, first());
            l.inputs = {native(node.inputs[0])};
            if (op == "GlobalAveragePool") {
                node.allowed({});
                l.type = "GlobalAvgPool2d";
                out = {1, l.in_channels, 1, 1};
            } else {
                node.allowed({"auto_pad", "ceil_mode", "count_include_pad", "dilations",
                              "kernel_shape", "pads", "storage_order", "strides"});
                auto kernel = node.ints("kernel_shape"), stride = node.ints("strides", {1, 1}),
                     pads = node.ints("pads", {0, 0, 0, 0}),
                     dilation = node.ints("dilations", {1, 1});
                if (kernel.size() != 2 || kernel[0] != kernel[1] || stride.size() != 2 ||
                    stride[0] != stride[1] || pads.size() != 4 || pads[0] != pads[1] ||
                    pads[0] != pads[2] || pads[0] != pads[3] || pads[0] < 0 ||
                    pads[0] > std::numeric_limits<int>::max() || dilation != Shape{1, 1} ||
                    node.integer("ceil_mode", 0) != 0 || node.integer("storage_order", 0) != 0 ||
                    node.string("auto_pad", "NOTSET") != "NOTSET")
                    throw std::runtime_error("unsupported native pooling geometry");
                if (op == "AveragePool" && pads[0] != 0)
                    throw std::runtime_error("AveragePool padding is not imported: "
                                             "native denominator differs");
                l.type = op == "MaxPool" ? "MaxPool2d" : "AvgPool2d";
                l.kernel_size = l.kernel_h = l.kernel_w = dimension(kernel[0]);
                l.stride = l.stride_h = l.stride_w = dimension(stride[0]);
                l.padding = l.pad_h = l.pad_w = int(pads[0]);
                paddedSpatial(l);
                if (int64_t(l.input_height) + 2LL * l.pad_h - l.kernel_h < 0 ||
                    int64_t(l.input_width) + 2LL * l.pad_w - l.kernel_w < 0)
                    throw std::runtime_error("pool kernel exceeds padded input");
                const int64_t h = (int64_t(l.input_height) + 2LL * l.pad_h - l.kernel_h) /
                                      l.stride +
                                  1,
                              w = (int64_t(l.input_width) + 2LL * l.pad_w - l.kernel_w) / l.stride +
                                  1;
                l.output_height = dimension(h);
                l.output_width = dimension(w);
                spatialSize(l.in_channels, h, w);
                out = {1, l.in_channels, h, w};
            }
        } else if (op == "Flatten") {
            node.allowed({"axis"});
            oneInput(node);
            auto shape = first();
            int64_t axis = node.integer("axis", 1);
            if (axis < 0)
                axis += shape.size();
            if (axis < 0 || axis > int64_t(shape.size()))
                throw std::runtime_error("invalid Flatten axis");
            if (std::find(shape.begin(), shape.end(), -1) != shape.end() &&
                !(shape[0] == -1 && axis == 1))
                throw std::runtime_error("symbolic Flatten must preserve batch axis");
            auto product = [](const Shape &s, size_t a, size_t b) {
                int64_t result = 1;
                for (size_t i = a; i < b; ++i) {
                    if (s[i] < 0) {
                        if (result != 1)
                            throw std::runtime_error("Flatten symbolic dimension cannot be merged");
                        result = -1;
                    } else if (result > 0) {
                        if (result > std::numeric_limits<int>::max() / s[i])
                            throw std::runtime_error("Flatten dimension overflow");
                        result *= s[i];
                    }
                }
                return result;
            };
            out = {product(shape, 0, axis), product(shape, axis, shape.size())};
            l.type = "Flatten";
            l.inputs = {native(node.inputs[0])};
        } else if (op == "Reshape") {
            node.allowed({"allowzero"});
            if (node.inputs.size() != 2 || !tensors.count(node.inputs[1]) ||
                tensors.at(node.inputs[1]).integers.empty() || node.integer("allowzero", 0) != 0)
                throw std::runtime_error(
                    "Reshape requires a constant integer shape and allowzero=0");
            out = tensors.at(node.inputs[1]).integers;
            const auto &shape = first();
            int inferred = -1, copiedBatch = -1;
            size_t known = 1;
            for (size_t i = 0; i < out.size(); ++i) {
                if (out[i] == -1) {
                    if (inferred >= 0)
                        throw std::runtime_error("multiple inferred Reshape dimensions");
                    inferred = int(i);
                    continue;
                }
                if (out[i] == 0) {
                    if (i >= shape.size())
                        throw std::runtime_error("Reshape zero dimension outside input rank");
                    out[i] = shape[i];
                    if (out[i] < 0) {
                        if (i != 0)
                            throw std::runtime_error("symbolic Reshape must preserve batch axis");
                        copiedBatch = int(i);
                        continue;
                    }
                }
                dimension(out[i]);
                if (known > SIZE_MAX / size_t(out[i]))
                    throw std::runtime_error("Reshape product overflow");
                known *= size_t(out[i]);
            }
            if (shape.empty() || shape[0] > 0) {
                const size_t count = countOf(shape);
                if (inferred >= 0) {
                    if (!known || count % known)
                        throw std::runtime_error("Reshape count mismatch");
                    out[size_t(inferred)] = int64_t(count / known);
                    dimension(out[size_t(inferred)]);
                } else if (count != known)
                    throw std::runtime_error("Reshape count mismatch");
            } else {
                const auto perBatch = countOf(Shape(shape.begin() + 1, shape.end()));
                if (copiedBatch == 0) {
                    if (inferred >= 0) {
                        if (!known || perBatch % known)
                            throw std::runtime_error("Reshape feature count mismatch");
                        out[size_t(inferred)] = int64_t(perBatch / known);
                        dimension(out[size_t(inferred)]);
                    } else if (known != perBatch)
                        throw std::runtime_error("Reshape feature count mismatch");
                } else if (inferred != 0 || known != perBatch)
                    throw std::runtime_error("symbolic Reshape must preserve batch dimension");
            }
            l.type = "Identity";
            l.inputs = {native(node.inputs[0])};
        } else if (op == "Transpose") {
            node.allowed({"perm"});
            oneInput(node);
            const auto &shape = first();
            auto perm = node.ints("perm");
            if (perm.empty())
                for (size_t i = shape.size(); i > 0; --i)
                    perm.push_back(i - 1);
            if (perm.size() != shape.size())
                throw std::runtime_error("Transpose permutation rank mismatch");
            std::set<int64_t> seen;
            for (auto p : perm) {
                if (p < 0 || p >= int64_t(shape.size()) || !seen.insert(p).second)
                    throw std::runtime_error("invalid Transpose permutation");
                out.push_back(shape[p]);
                l.permute_dims.push_back(int(p));
            }
            for (auto d : shape)
                l.shape.push_back(dimension(d));
            l.type = "Permute";
            l.inputs = {native(node.inputs[0])};
        } else if (op == "Concat") {
            node.allowed({"axis"});
            if (node.inputs.size() < 2 || !node.attributes.count("axis"))
                throw std::runtime_error("Concat requires inputs and axis");
            out = first();
            int64_t axis = node.integer("axis", 0);
            if (axis < 0)
                axis += out.size();
            if (axis < 0 || axis >= int64_t(out.size()))
                throw std::runtime_error("invalid Concat axis");
            // Native Concat joins flat buffers. Any dimensions outside the selected
            // axis must have outer product 1, otherwise rows would be interleaved.
            for (int64_t i = 0; i < axis; ++i)
                if (out[size_t(i)] != 1)
                    throw std::runtime_error("Concat axis requires a fixed unit outer shape");
            for (const auto &input : node.inputs) {
                const auto &shape = shapes.at(input);
                if (shape.size() != out.size())
                    throw std::runtime_error("Concat rank mismatch");
                for (size_t i = 0; i < shape.size(); ++i)
                    if (i != size_t(axis) && shape[i] != out[i])
                        throw std::runtime_error("Concat shape mismatch");
                l.inputs.push_back(native(input));
            }
            int64_t extent = 0;
            for (const auto &input : node.inputs) {
                const auto d = shapes.at(input)[size_t(axis)];
                dimension(d);
                if (extent > std::numeric_limits<int>::max() - d)
                    throw std::runtime_error("Concat extent overflow");
                extent += d;
            }
            out[size_t(axis)] = extent;
            l.type = "Concat";
            l.concat_axis = int(axis);
        } else if (op == "Identity" || op == "Relu" || op == "Sigmoid" || op == "Tanh" ||
                   op == "Abs" || op == "Exp" || op == "Sin" || op == "Cos" || op == "Softplus") {
            node.allowed({});
            const auto type = op == "Relu" ? "ReLU" : op;
            unary(type.c_str());
        } else if (op == "LeakyRelu") {
            node.allowed({"alpha"});
            const float alpha = node.real("alpha", 0.01f);
            if (!(alpha > 0) || !std::isfinite(alpha))
                throw std::runtime_error("LeakyRelu alpha must be positive for the native runtime");
            unary("LeakyReLU");
            l.leaky_relu_alpha = alpha;
        } else if (op == "Softmax" || op == "LogSoftmax") {
            node.allowed({"axis"});
            oneInput(node);
            auto shape = first();
            int64_t axis = node.integer("axis", opset < 13 ? 1 : -1);
            if (axis < 0)
                axis += shape.size();
            if (shape.empty() || axis != int64_t(shape.size()) - 1)
                throw std::runtime_error("only trailing-axis Softmax/LogSoftmax supported");
            unary(op.c_str());
            l.in_features = dimension(shape.back());
            l.axis = -1;
        } else if (op == "Constant") {
            node.allowed({"value"});
            if (!node.inputs.empty() || !node.attributes.count("value"))
                throw std::runtime_error("Constant requires tensor value");
            auto a = node.attributes.at("value");
            if (num(a, 20) != 4)
                throw std::runtime_error("Constant requires tensor attribute");
            auto t = importedTensor(text(a, 5), path);
            out = t.shape;
            tensors.emplace(node.outputs[0], std::move(t));
            shapes[node.outputs[0]] = out;
            return;
        } else
            throw std::runtime_error("unsupported operator");
        l.type = LayerRegistry::normalize_type(l.type);
        l.type_enum = LayerRegistry::string_to_type(l.type);
        if (l.type_enum == LayerType::UNKNOWN)
            throw std::runtime_error("native layer not available: " + l.type);
        l.params_count = l.weights.size();
        values[node.outputs[0]] = l.output;
        shapes[node.outputs[0]] = out;
        report.push_back({{"node", node.name},
                          {"op_type", node.op},
                          {"layer", l.name},
                          {"native_type", l.type},
                          {"output_shape", out}});
        layers.push_back(std::move(l));
    }
};
ImportedGraph importGraph(const Bytes &bytes, const fs::path &path) {
    auto root = parse(bytes);
    const auto ir = num(root, 1);
    if (ir < 4 || ir > 14)
        throw std::runtime_error("ONNX: supported graph IR versions are 4 through 14");
    for (const auto &f : root)
        if (f.id == 20 || f.id == 25)
            throw std::runtime_error("ONNX: training graphs and local functions unsupported");
    ImportedGraph result;
    result.path = path;
    result.ir = ir;
    for (const auto &f : root)
        if (f.id == 8) {
            auto o = parse(f.data);
            const auto domain = text(o, 1);
            if (domain.empty() || domain == "ai.onnx") {
                if (result.opset)
                    throw std::runtime_error("ONNX: duplicate default opset");
                result.opset = int64_t(num(o, 2));
            }
        }
    if (result.opset < 7 || result.opset > 27)
        throw std::runtime_error("ONNX: supported default opsets are 7 through 27");
    const auto graph = parse(text(root, 7));
    if (graph.empty())
        throw std::runtime_error("ONNX: missing graph");
    result.name = text(graph, 2);
    std::vector<ImportedValue> inputs, outputs;
    std::vector<ImportedNode> nodes;
    std::map<std::string, Shape> declared;
    for (const auto &f : graph) {
        if (f.id == 5) {
            auto name = text(parse(f.data), 8);
            if (name.empty() || !result.tensors.emplace(name, importedTensor(f.data, path)).second)
                throw std::runtime_error("ONNX: duplicate/empty initializer");
            result.shapes[name] = result.tensors.at(name).shape;
        }
        if (f.id == 11)
            inputs.push_back(importedValue(f.data));
        if (f.id == 12)
            outputs.push_back(importedValue(f.data));
        if (f.id == 13) {
            auto v = importedValue(f.data);
            declared[v.name] = v.shape;
        }
        if (f.id == 1)
            nodes.emplace_back(f.data);
        if (f.id == 15)
            throw std::runtime_error("ONNX: sparse initializers unsupported");
    }
    inputs.erase(std::remove_if(inputs.begin(), inputs.end(),
                                [&](const auto &v) { return result.tensors.count(v.name) != 0; }),
                 inputs.end());
    if (inputs.size() != 1 || outputs.size() != 1)
        throw std::runtime_error("ONNX: requires exactly one external graph input and output");
    for (auto *value : {&inputs[0], &outputs[0]})
        if (value->dtype != 1 && value->dtype != 10 && value->dtype != 11 && value->dtype != 16)
            throw std::runtime_error("ONNX: graph input/output must be floating tensors");
    if (inputs[0].shape.empty())
        throw std::runtime_error("ONNX: missing input shape");
    for (size_t i = 1; i < inputs[0].shape.size(); ++i)
        if (inputs[0].shape[i] <= 0)
            throw std::runtime_error("ONNX: non-batch input dimensions must be fixed");
    result.input = inputs[0].name;
    result.output = outputs[0].name;
    result.shapes[result.input] = inputs[0].shape;
    result.values[result.input] = "x";
    std::set<std::string> produced;
    for (const auto &node : nodes)
        for (const auto &output : node.outputs)
            if (output == result.input || result.tensors.count(output) ||
                !produced.insert(output).second)
                throw std::runtime_error("ONNX: duplicate graph producer " + output);
    std::vector<bool> emitted(nodes.size());
    size_t remaining = nodes.size();
    while (remaining) {
        bool progress = false;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (emitted[i])
                continue;
            bool ready = true;
            for (const auto &input : nodes[i].inputs)
                if (!input.empty() && !result.shapes.count(input)) {
                    ready = false;
                    break;
                }
            if (!ready)
                continue;
            try {
                result.emit(i, nodes[i]);
            } catch (const std::exception &e) {
                throw std::runtime_error(
                    "ONNX node '" + (nodes[i].name.empty() ? std::to_string(i) : nodes[i].name) +
                    "' (" + nodes[i].op + "): " + e.what());
            }
            auto d = declared.find(nodes[i].outputs[0]);
            if (d != declared.end()) {
                const auto &inferred = result.shapes.at(d->first);
                if (d->second.size() != inferred.size())
                    throw std::runtime_error("ONNX: value-info rank mismatch");
                for (size_t j = 0; j < inferred.size(); ++j)
                    if (d->second[j] > 0 && inferred[j] > 0 && d->second[j] != inferred[j])
                        throw std::runtime_error("ONNX: value-info shape mismatch");
            }
            emitted[i] = true;
            --remaining;
            progress = true;
        }
        if (!progress)
            throw std::runtime_error("ONNX: cyclic graph or missing producer");
    }
    if (!result.shapes.count(result.output))
        throw std::runtime_error("ONNX: output has no producer");
    const auto &shape = result.shapes.at(result.output);
    if (!outputs[0].shape.empty()) {
        if (shape.size() != outputs[0].shape.size())
            throw std::runtime_error("ONNX: output rank mismatch");
        for (size_t i = 0; i < shape.size(); ++i)
            if (shape[i] > 0 && outputs[0].shape[i] > 0 && shape[i] != outputs[0].shape[i])
                throw std::runtime_error("ONNX: output shape mismatch");
    }
    result.native(result.output);
    if (result.layers.empty()) {
        Layer identity("onnx/passthrough", "Identity", 0);
        identity.inputs = {result.native(result.input)};
        identity.output = result.fresh();
        result.values[result.output] = identity.output;
        result.layers.push_back(std::move(identity));
    }
    return result;
}
} // namespace
bool save_onnx(Model &model, const std::string &path, const SaveOptions &options,
               std::string *error, const std::function<void(const std::string &)> &before_publish) {
    if (model.hasAdapters()) {
        if (error)
            *error =
                "Active LoRA/DoRA adapter: use save_adapter, or merge_adapter before saving a full checkpoint";
        return false;
    }
    try {
        if (options.save_optimizer)
            throw std::runtime_error("ONNX is inference-only; save_optimizer is unsupported");
        const auto &layers = model.getLayers();
        if (layers.empty() || layers.front().in_features <= 0)
            throw std::runtime_error("ONNX: first layer must specify in_features");
        int width = layers.front().in_features;
        const int input_width = width;
        Bytes graph = field(2, model.getModelName().empty() ? "mimir" : model.getModelName());
        std::string previous = "input";
        size_t index = 0;
        std::set<std::string> values{"input"};
        for (const auto &l : layers) {
            auto type = op(l);
            if (l.name.find("latent_up") != std::string::npos)
                throw std::runtime_error("ONNX: special latent_up Linear layout unsupported");
            if (l.activation != ActivationType::NONE || !l.shared_weights_from.empty() ||
                l.is_branch_point || l.is_merge_point)
                throw std::runtime_error(
                    "ONNX: fused activations, shared weights and branches unsupported");
            if (!l.inputs.empty() && (l.inputs.size() != 1 ||
                                      (l.inputs[0] != previous &&
                                       l.inputs[0] != (index ? layers[index - 1].name : "input") &&
                                       l.inputs[0] != (index ? layers[index - 1].output : "x"))))
                throw std::runtime_error("ONNX: only sequential inputs supported");
            std::string output = "value_" + std::to_string(index);
            if (!values.insert(output).second)
                throw std::runtime_error("ONNX: duplicate graph value");
            Bytes node = field(1, previous);
            if (type == "Gemm") {
                if (l.in_features != width || l.out_features <= 0)
                    throw std::runtime_error("ONNX: inconsistent Linear dimensions");
                size_t n = size_t(width) * l.out_features;
                if (l.getWeightsSize() != n + (l.use_bias ? l.out_features : 0))
                    throw std::runtime_error("ONNX: invalid Linear parameter count");
                auto w = "weight_" + std::to_string(index);
                if (!values.insert(w).second)
                    throw std::runtime_error("ONNX: duplicate initializer name");
                node += field(1, w);
                graph +=
                    field(5, tensor(w, {size_t(l.out_features), size_t(width)}, l.getWeights(), n));
                if (l.use_bias) {
                    auto bias = "bias_" + std::to_string(index);
                    if (!values.insert(bias).second)
                        throw std::runtime_error("ONNX: duplicate initializer name");
                    node += field(1, bias);
                    graph += field(5, tensor(bias, {size_t(l.out_features)}, l.getWeights() + n,
                                             l.out_features));
                }
                node += field(5, attr("transB", 1));
                width = l.out_features;
            } else if (l.getWeightsSize())
                throw std::runtime_error("ONNX: unexpected activation parameters");
            graph += field(1, node + field(2, output) + field(3, l.name) + field(4, type));
            previous = output;
            ++index;
        }
        graph += field(11, value("input", input_width)) + field(12, value(previous, width));
        Bytes result =
            integer(1, 8) + field(2, "mimir") + field(7, graph) + field(8, integer(2, 13));
        CheckpointFileIO::StagedFile staged(path);
        std::ofstream stream(staged.temporary, std::ios::binary);
        stream.write(result.data(), result.size());
        CheckpointFileIO::closeChecked(stream, staged.temporary);
        if (before_publish)
            before_publish(staged.temporary.string());
        staged.commit();
        return true;
    } catch (const std::exception &e) {
        if (error)
            *error = e.what();
        return false;
    }
}
bool load_onnx(Model &model, const std::string &path, const LoadOptions &options,
               std::string *error) {
    if (model.hasAdapters()) {
        if (error)
            *error =
                "Unload or merge the active LoRA/DoRA adapter before loading a full checkpoint";
        return false;
    }
    try {
        CheckpointLoadTransaction transaction(model, options);
        if (options.load_optimizer)
            throw std::runtime_error("ONNX: optimizer state unsupported");
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("ONNX: cannot open file");
        Bytes bytes{std::istreambuf_iterator<char>(input), {}};
        auto imported = importGraph(bytes, fs::path(path));
        const std::string output = imported.native(imported.output);
        const bool replacing = options.load_layer_metadata || model.getLayers().empty();
        if (!replacing) {
            auto &existing = model.getMutableLayers();
            if (existing.size() != imported.layers.size())
                throw std::runtime_error("ONNX: destination layer count mismatch");
            for (size_t i = 0; i < existing.size(); ++i) {
                const auto &a = existing[i];
                const auto &b = imported.layers[i];
                if (a.type_enum != b.type_enum || a.getWeightsSize() != b.params_count ||
                    a.in_features != b.in_features || a.out_features != b.out_features ||
                    a.in_channels != b.in_channels || a.out_channels != b.out_channels)
                    throw std::runtime_error("ONNX: destination topology mismatch");
            }
            if (!options.metadata_only)
                for (size_t i = 0; i < existing.size(); ++i)
                    std::copy(imported.layers[i].weights.begin(), imported.layers[i].weights.end(),
                              existing[i].getWeights());
        } else {
            if (options.metadata_only)
                for (auto &layer : imported.layers)
                    layer.weights.clear();
            CheckpointLoadTransaction::replaceTopology(model, std::move(imported.layers));
            if (!options.metadata_only) {
                model.allocateParams();
                for (auto &layer : model.getMutableLayers()) {
                    std::copy(layer.weights.begin(), layer.weights.end(), layer.getWeights());
                    layer.weights.clear();
                }
            }
        }
        if (options.apply_model_name)
            model.setModelName(imported.name.empty() ? fs::path(path).stem().string()
                                                     : imported.name);
        if (options.apply_model_config) {
            model.modelConfig = {{"type", "onnx"},
                                 {"dtype", "float32"},
                                 {"opset", imported.opset},
                                 {"import_report",
                                  {{"source", "onnx"},
                                   {"architecture_source", "declared_graph"},
                                   {"ir_version", imported.ir},
                                   {"opset", imported.opset},
                                   {"inference_only", true},
                                   {"input_name", imported.input},
                                   {"output_name", imported.output},
                                   {"input_shape", imported.shapes.at(imported.input)},
                                   {"output_shape", imported.shapes.at(imported.output)},
                                   {"nodes", imported.report},
                                   {"native_layer_count", model.getLayers().size()}}}};
            model.setDefaultDType("float32");
        }
        // Routing is part of the reconstructed graph, even if the caller retains
        // its unrelated model configuration fields.
        if (replacing) {
            model.modelConfig["forward_output_tensor"] = output;
            model.modelConfig["inference_output_tensor"] = output;
        }
        if (options.load_tokenizer)
            model.setHasTokenizer(false);
        if (options.load_encoder)
            model.setHasEncoder(false);
        transaction.commit();
        return true;
    } catch (const std::exception &e) {
        if (error)
            *error = e.what();
        return false;
    }
}
} // namespace Mimir::Serialization
