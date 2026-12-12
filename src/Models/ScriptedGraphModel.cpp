#include "ScriptedGraphModel.hpp"

#include "Serialization/LayerMetadata.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
using json = nlohmann::json;
using Shape = std::vector<int>;

[[noreturn]] void reject(const std::string &message) {
    throw std::invalid_argument("custom_graph: " + message);
}

size_t elements(const Shape &shape) {
    if (shape.empty())
        reject("a tensor shape cannot be empty");
    size_t count = 1;
    for (const int dimension : shape) {
        if (dimension <= 0 || count > size_t(std::numeric_limits<int>::max()) / size_t(dimension))
            reject("tensor dimensions must be positive and fit the native integer range");
        count *= size_t(dimension);
    }
    return count;
}

int integer(const json &params, const char *key, int fallback) {
    if (!params.contains(key))
        return fallback;
    const auto &value = params.at(key);
    if (!value.is_number())
        reject(std::string(key) + " must be an integer");
    // Lua/MPK can encode integral numbers as JSON doubles. Check the value
    // before conversion so fractional and overflowing dimensions still fail.
    if (value.is_number_float()) {
        const double number = value.get<double>();
        if (!std::isfinite(number) || std::floor(number) != number ||
            number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max())
            reject(std::string(key) + " must be an integer in the native range");
        return int(number);
    }
    if (value.is_number_unsigned() &&
        value.get<uint64_t>() > uint64_t(std::numeric_limits<int>::max()))
        reject(std::string(key) + " exceeds the native integer range");
    const auto number = value.get<int64_t>();
    if (number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max())
        reject(std::string(key) + " exceeds the native integer range");
    return int(number);
}

Shape readShape(const json &value) {
    if (!value.is_array())
        reject("tensor shape must be an integer array");
    Shape result;
    for (const auto &dimension : value)
        result.push_back(integer(json{{"dimension", dimension}}, "dimension", 0));
    elements(result);
    return result;
}

void requireDimension(const json &params, const char *key, int inferred) {
    if (params.contains(key) && integer(params, key, inferred) != inferred)
        reject(std::string(key) + " disagrees with the incoming tensor shape");
}

void validateMetadata(const json &params) {
    if (!params.is_object())
        reject("layer params must be an object");
    std::unordered_set<std::string> recognized{"metadata_version", "activation", "branch_type",
                                               "merge_op", "normalized_shape"};
    const auto add = [&](const auto &fields) {
        for (const auto &field : fields)
            recognized.insert(field.first);
    };
    namespace Metadata = Mimir::Serialization::LayerMetadata;
    add(Metadata::spatialIntegers());
    add(Metadata::commonIntegers());
    add(Metadata::commonFloats());
    add(Metadata::commonBooleans());
    add(Metadata::spatialVectors());
    add(Metadata::commonIntegerVectors());
    add(Metadata::commonFloatVectors());
    add(Metadata::commonStrings());
    add(Metadata::commonStringVectors());
    add(Metadata::commonSizes());
    add(Metadata::commonDTypes());
    for (auto it = params.begin(); it != params.end(); ++it)
        if (!recognized.count(it.key()))
            reject("unknown layer parameter: " + it.key());
    for (const char *key : {"activation", "branch_type", "merge_op"})
        if (params.contains(key))
            integer(params, key, 0);
    if (params.contains("metadata_version") &&
        integer(params, "metadata_version", 0) != Metadata::version)
        reject("unsupported layer metadata version");
    for (const auto &[key, member] : Metadata::spatialIntegers()) {
        (void)member;
        if (params.contains(key))
            integer(params, key, 0);
    }
    for (const auto &[key, member] : Metadata::commonIntegers()) {
        (void)member;
        if (params.contains(key))
            integer(params, key, 0);
    }
    for (const auto &[key, member] : Metadata::commonFloats()) {
        (void)member;
        if (params.contains(key) &&
            (!params.at(key).is_number() || !std::isfinite(params.at(key).get<float>())))
            reject(std::string(key) + " must be finite");
    }
    for (const auto &[key, member] : Metadata::commonBooleans()) {
        (void)member;
        if (params.contains(key) && !params.at(key).is_boolean())
            reject(std::string(key) + " must be boolean");
    }
    const auto validateVectors = [&](const auto &fields) {
        for (const auto &[key, member] : fields) {
            (void)member;
            if (!params.contains(key))
                continue;
            if (!params.at(key).is_array())
                reject(std::string(key) + " must be an integer array");
            for (const auto &value : params.at(key))
                integer(json{{"value", value}}, "value", 0);
        }
    };
    validateVectors(Metadata::spatialVectors());
    validateVectors(Metadata::commonIntegerVectors());
}

// Kernel parameters are checked before any weights or model state are created.
Shape configure(Layer &layer, const json &params, const std::vector<Shape> &inputs) {
    if (inputs.empty())
        reject("each layer requires an input tensor");
    Shape output = inputs.front();
    const bool merge = layer.type_enum == LayerType::Add ||
                       layer.type_enum == LayerType::Multiply ||
                       layer.type_enum == LayerType::Concat;
    if ((!merge && inputs.size() != 1) || (merge && inputs.size() < 2))
        reject("invalid input count for " + layer.type);
    const size_t count = elements(output);
    if (params.contains("shape") && !params.at("shape").empty() &&
        readShape(params.at("shape")) != output)
        reject("layer shape disagrees with its incoming tensor");
    layer.shape = output;
    layer.params_count = 0;
    switch (layer.type_enum) {
    case LayerType::Linear: {
        layer.in_features = integer(params, "in_features", output.back());
        layer.out_features = integer(params, "out_features", 0);
        if (layer.in_features != output.back() || layer.out_features <= 0)
            reject("Linear requires matching in_features and positive out_features");
        layer.params_count = size_t(layer.in_features) * size_t(layer.out_features) +
                             (layer.use_bias ? size_t(layer.out_features) : 0);
        output.back() = layer.out_features;
        break;
    }
    case LayerType::Conv2d: {
        const bool batch = output.size() == 4 && output[0] == 1;
        if (output.size() != 3 && !batch)
            reject("Conv2d expects CHW or NCHW with batch=1");
        const size_t offset = batch ? 1 : 0;
        requireDimension(params, "in_channels", output[offset]);
        requireDimension(params, "input_height", output[offset + 1]);
        requireDimension(params, "input_width", output[offset + 2]);
        layer.in_channels = output[offset];
        layer.input_height = output[offset + 1];
        layer.input_width = output[offset + 2];
        layer.out_channels = integer(params, "out_channels", 0);
        const auto uniform = [&](const char *scalar, const char *first, const char *second,
                                 int fallback, bool positive) {
            const int a = integer(params, first, integer(params, scalar, fallback));
            const int b = integer(params, second, integer(params, scalar, a));
            if (a != b || (params.contains(scalar) && integer(params, scalar, a) != a) ||
                (positive ? a <= 0 : a < 0))
                reject(std::string("Conv2d requires uniform valid ") + scalar);
            return a;
        };
        layer.kernel_size = layer.kernel_h = layer.kernel_w =
            uniform("kernel_size", "kernel_h", "kernel_w", 0, true);
        layer.stride = layer.stride_h = layer.stride_w =
            uniform("stride", "stride_h", "stride_w", 1, true);
        layer.padding = layer.pad_h = layer.pad_w = uniform("padding", "pad_h", "pad_w", 0, false);
        layer.dilation = layer.dilation_h = layer.dilation_w =
            uniform("dilation", "dilation_h", "dilation_w", 1, true);
        if (layer.groups != 1 || layer.out_channels <= 0)
            reject("Conv2d requires groups=1 and positive out_channels");
        const int64_t effective = int64_t(layer.dilation) * (layer.kernel_size - 1) + 1;
        const int64_t h = int64_t(layer.input_height) + 2LL * layer.padding;
        const int64_t w = int64_t(layer.input_width) + 2LL * layer.padding;
        if (effective > std::numeric_limits<int>::max() || h > std::numeric_limits<int>::max() ||
            w > std::numeric_limits<int>::max() || h < effective || w < effective)
            reject("Conv2d kernel or padded input is outside the native geometry range");
        layer.output_height = int((h - effective) / layer.stride + 1);
        layer.output_width = int((w - effective) / layer.stride + 1);
        requireDimension(params, "output_height", layer.output_height);
        requireDimension(params, "output_width", layer.output_width);
        // The native convolution indexes each filter with signed integers.
        elements({layer.in_channels, layer.kernel_size, layer.kernel_size});
        layer.params_count = size_t(layer.out_channels) * size_t(layer.in_channels) *
                                 size_t(layer.kernel_size) * size_t(layer.kernel_size) +
                             (layer.use_bias ? size_t(layer.out_channels) : 0);
        output = {layer.out_channels, layer.output_height, layer.output_width};
        if (batch)
            output.insert(output.begin(), 1);
        break;
    }
    case LayerType::LayerNorm:
    case LayerType::RMSNorm: {
        int width = integer(params, "in_features", output.back());
        if (params.contains("normalized_shape")) {
            Shape normalized;
            if (params.at("normalized_shape").is_number())
                normalized = {integer(params, "normalized_shape", 0)};
            else
                normalized = readShape(params.at("normalized_shape"));
            const size_t size = elements(normalized);
            if (normalized.size() > output.size() ||
                !std::equal(normalized.rbegin(), normalized.rend(), output.rbegin()))
                reject("normalized_shape must match the trailing tensor dimensions");
            width = int(size);
            requireDimension(params, "in_features", width);
        }
        if (width <= 0 || count % size_t(width) != 0)
            reject("normalization width does not divide the input tensor");
        if (!(layer.eps > 0))
            reject("normalization eps must be positive");
        layer.in_features = width;
        layer.params_count =
            layer.affine ? size_t(width) *
                               ((layer.type_enum == LayerType::LayerNorm && layer.use_bias) ? 2 : 1)
                         : 0;
        break;
    }
    case LayerType::Flatten:
        output = params.contains("target_shape") && !params.at("target_shape").empty()
                     ? readShape(params.at("target_shape"))
                     : Shape{int(count)};
        if (elements(output) != count)
            reject("Flatten target_shape changes the tensor size");
        layer.target_shape = output;
        break;
    case LayerType::Reshape:
    case LayerType::View:
        if (!params.contains("target_shape"))
            reject("Reshape requires target_shape");
        output = readShape(params.at("target_shape"));
        if (elements(output) != count)
            reject("Reshape target_shape changes the tensor size");
        layer.target_shape = output;
        break;
    case LayerType::Add:
    case LayerType::Multiply:
        for (const Shape &input : inputs)
            if (input != output)
                reject(layer.type +
                       " requires identical input shapes; broadcasting is not supported");
        break;
    case LayerType::Concat: {
        int axis = integer(params, "concat_axis", integer(params, "axis", 0));
        if (axis < 0)
            axis += int(output.size());
        if (axis < 0 || axis >= int(output.size()))
            reject("Concat axis is outside the tensor rank");
        // The current native Concat joins contiguous buffers, so only a join
        // with one outer row is equivalent to an axis concatenation.
        for (int d = 0; d < axis; ++d)
            if (output[size_t(d)] != 1)
                reject("Concat axis requires a flat contiguous join");
        int64_t width = 0;
        for (const Shape &input : inputs) {
            if (input.size() != output.size())
                reject("Concat inputs must have equal ranks");
            for (size_t d = 0; d < output.size(); ++d)
                if (int(d) != axis && input[d] != output[d])
                    reject("Concat non-axis dimensions differ");
            width += input[size_t(axis)];
        }
        if (width > std::numeric_limits<int>::max())
            reject("Concat output dimension overflows");
        output[size_t(axis)] = int(width);
        layer.axis = layer.concat_axis = axis;
        break;
    }
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
        if (layer.axis < 0)
            layer.axis += int(output.size());
        if (layer.axis < 0 || layer.axis >= int(output.size()))
            reject("Softmax axis is outside the tensor rank");
        break;
    case LayerType::LeakyReLU:
        if (params.contains("negative_slope") && !params.contains("leaky_relu_alpha"))
            layer.leaky_relu_alpha = layer.negative_slope;
        if (!(layer.leaky_relu_alpha > 0))
            reject("LeakyReLU requires a positive negative_slope");
        break;
    case LayerType::Dropout:
        if (layer.dropout_p < 0 || layer.dropout_p >= 1)
            reject("Dropout probability must be in [0,1)");
        break;
    case LayerType::ReLU:
    case LayerType::Tanh:
    case LayerType::Sigmoid:
    case LayerType::SiLU:
    case LayerType::GELU:
    case LayerType::Identity:
        break;
    default:
        reject("layer type has no validated scripted-graph contract: " + layer.type);
    }
    elements(output);
    if (layer.params_count > size_t(std::numeric_limits<int>::max()))
        reject("layer parameter count exceeds the native integer range");
    return output;
}
} // namespace

ScriptedGraphModel::ScriptedGraphModel(const json &descriptor) {
    if (!descriptor.is_object())
        reject("descriptor must be an object");
    json config = descriptor;
    if (descriptor.contains("config")) {
        const auto &supplied = descriptor.at("config");
        if (!supplied.is_object() && !(supplied.is_array() && supplied.empty()))
            reject("config must be an object");
        config = supplied.is_object() ? supplied : json::object();
        for (const char *key :
             {"name", "layers", "input_shape", "output_shape", "outputs", "output"})
            if (descriptor.contains(key))
                config[key] = descriptor.at(key);
    }
    const json *nodes = nullptr;
    if (config.contains("layers"))
        nodes = &config.at("layers");
    else if (config.contains("mpk") && config.at("mpk").is_object()) {
        const auto &mpk = config.at("mpk");
        if (mpk.contains("model_structure") && mpk.at("model_structure").is_object()) {
            const auto &structure = mpk.at("model_structure");
            if (structure.contains("graph") && structure.at("graph").is_object() &&
                structure.at("graph").contains("nodes"))
                nodes = &structure.at("graph").at("nodes");
        }
    }
    setModelName(config.value("name", std::string("ScriptedGraph")));
    setHasTokenizer(false);
    setHasEncoder(false);
    config["type"] = "custom_graph";
    config["use_tokenizer"] = false;
    config["use_encoder"] = false;
    if (!nodes) {
        modelConfig = std::move(config);
        return;
    } // Legacy create + apply_graph.
    // An empty Lua table has no array/object distinction.
    if (!nodes->is_array() && !(nodes->is_object() && nodes->empty()))
        reject("layers must be an array");
    if (!config.contains("input_shape"))
        reject("input_shape is required to reconstruct a scripted graph");
    const Shape input_shape = readShape(config.at("input_shape"));
    elements(input_shape);
    if (config.contains("dtype"))
        setDefaultDType(config.at("dtype").get<std::string>());
    std::unordered_map<std::string, Shape> tensors{{"x", input_shape}, {"__input__", input_shape}};
    std::unordered_set<std::string> names;
    std::vector<Layer> validated;
    json canonical = json::array();
    size_t total = 0;
    for (const auto &node : *nodes) {
        if (!node.is_object())
            reject("each layer must be an object");
        const std::string name = node.value("name", node.value("id", std::string()));
        const std::string type = LayerRegistry::normalize_type(node.value("type", std::string()));
        if (name.empty() || !names.insert(name).second)
            reject("layer names must be nonempty and unique: " + name);
        auto params = node.value("params", json::object());
        if (params.is_array() && params.empty())
            params = json::object();
        validateMetadata(params);
        Layer layer(name, type, 0);
        layer.dtype = Mimir::parse_dtype(getDefaultDType());
        layer.accumulation_dtype =
            layer.dtype == Mimir::DType::F64 ? Mimir::DType::F64 : Mimir::DType::F32;
        Mimir::Serialization::LayerMetadata::readCommon(layer, params);
        // Structural fields have exactly one authoritative location.
        layer.name = name;
        layer.type = type;
        layer.type_enum = LayerRegistry::string_to_type(type);
        if (layer.type_enum == LayerType::UNKNOWN)
            reject("unknown layer type: " + type);
        layer.inputs = node.at("inputs").get<std::vector<std::string>>();
        layer.output = node.at("output").get<std::string>();
        if (layer.output.empty() || tensors.count(layer.output))
            reject("tensor outputs must be nonempty and unique: " + layer.output);
        if (!layer.shared_weights_from.empty())
            reject("shared parameter modules are not supported by scripted graphs");
        std::vector<Shape> inputs;
        for (const auto &input : layer.inputs) {
            const auto found = tensors.find(input);
            if (found == tensors.end())
                reject("unknown or forward-referenced tensor input: " + input);
            inputs.push_back(found->second);
        }
        const Shape output = configure(layer, params, inputs);
        for (const json *metadata : std::initializer_list<const json *>{&node, &params})
            if (metadata->contains("params_count")) {
                const auto &requested = metadata->at("params_count");
                if (integer(json{{"params_count", requested}}, "params_count", -1) < 0 ||
                    size_t(integer(json{{"params_count", requested}}, "params_count", -1)) !=
                        layer.params_count)
                    reject("params_count disagrees with computed parameter dimensions for " + name);
            }
        if (total > size_t(std::numeric_limits<int>::max()) - layer.params_count)
            reject("graph parameter count exceeds the native integer range");
        total += layer.params_count;
        tensors.emplace(layer.output, output);
        json encoded = json::object();
        Mimir::Serialization::LayerMetadata::writeCommon(encoded, layer);
        encoded.erase("running_mean");
        encoded.erase("running_var");
        canonical.push_back({{"name", name},
                             {"type", type},
                             {"params", encoded},
                             {"params_count", layer.params_count},
                             {"inputs", layer.inputs},
                             {"output", layer.output}});
        validated.push_back(std::move(layer));
    }
    std::vector<std::string> outputs;
    if (config.contains("outputs"))
        outputs = config.at("outputs").get<std::vector<std::string>>();
    else if (config.contains("output"))
        outputs = {config.at("output").get<std::string>()};
    else if (config.contains("forward_output_tensor"))
        outputs = {config.at("forward_output_tensor").get<std::string>()};
    else if (!validated.empty())
        outputs = {validated.back().output};
    else
        outputs = {"x"};
    if (outputs.size() != 1 || !tensors.count(outputs.front()))
        reject("outputs must select exactly one existing tensor");
    for (const char *key : {"forward_output_tensor", "inference_output_tensor"}) {
        if (config.contains(key) && config.at(key) != outputs.front())
            reject(std::string(key) + " disagrees with outputs");
        config[key] = outputs.front();
    }
    if (config.contains("output_shape") &&
        readShape(config.at("output_shape")) != tensors.at(outputs.front()))
        reject("output_shape disagrees with the graph result");
    config["layers"] = std::move(canonical);
    config["input_shape"] = input_shape;
    config["outputs"] = outputs;
    config["output_shape"] = tensors.at(outputs.front());
    getMutableLayers() = std::move(validated);
    modelConfig = std::move(config);
}
