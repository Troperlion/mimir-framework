#pragma once

#include "../Layers.hpp"
#include "../include/json.hpp"
#include <algorithm>
#include <climits>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>

namespace Mimir::Serialization::ExternalArchitecture {
using json = nlohmann::json;
struct Binding {
    std::string weight, bias;
    bool transpose = false;
};
struct Plan {
    std::vector<Layer> layers;
    std::vector<Binding> bindings;
    json config = json::object();
    json report = json::object();
    std::string name;
};
inline void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error("SafeTensors external architecture: " + message);
}
inline std::vector<size_t> shape(const json &header, const std::string &name) {
    require(header.contains(name), "missing tensor '" + name + "'");
    const auto &tensor = header.at(name);
    require(tensor.is_object() && tensor.contains("shape"), "tensor has no shape: " + name);
    const auto dims = tensor.at("shape").get<std::vector<size_t>>();
    require(tensor.value("dtype", "") == "F32" || tensor.value("dtype", "") == "F16" ||
                tensor.value("dtype", "") == "BF16" || tensor.value("dtype", "") == "F64",
            "only floating tensors are executable parameters: " + name);
    for (size_t d : dims)
        require(d > 0 && d <= size_t(std::numeric_limits<int>::max()),
                "invalid feature dimension: " + name);
    return dims;
}
inline int positive(const json &object, const char *key, int fallback = 0) {
    const int value = object.value(key, fallback);
    require(value > 0, std::string("positive '") + key + "' required");
    return value;
}
inline std::string normalized(std::string type) {
    if (type == "Dense" || type == "Gemm" || type == "linear" || type == "dense")
        return "Linear";
    if (type == "relu")
        return "ReLU";
    if (type == "sigmoid")
        return "Sigmoid";
    if (type == "tanh")
        return "Tanh";
    if (type == "gelu" || type == "gelu_new" || type == "gelu_pytorch_tanh")
        return "GELU";
    if (type == "silu" || type == "swish")
        return "SiLU";
    if (type == "identity" || type == "linear" || type == "none")
        return "Identity";
    if (type == "Conv" || type == "Conv2D" || type == "conv2d")
        return "Conv2d";
    return LayerRegistry::normalize_type(type);
}
inline bool activation(const std::string &type) {
    return type == "Identity" || type == "ReLU" || type == "Sigmoid" || type == "Tanh" ||
           type == "GELU" || type == "SiLU";
}
inline std::string activationName(const std::string &value) {
    if (value == "none" || value == "linear" || value == "identity")
        return "Identity";
    const std::string type = normalized(value);
    require(type != "GELU" || value == "gelu_new" || value == "gelu_pytorch_tanh",
            "GELU exact/tanh semantics are ambiguous; this runtime supports the "
            "explicit gelu_pytorch_tanh or gelu_new activation");
    require(activation(type), "unsupported activation '" + value + "'");
    return type;
}
inline json document(const json &header, const std::string &path, std::string &origin) {
    const auto metadata = header.value("__metadata__", json::object());
    for (const char *key : {"architecture", "model_config", "config"}) {
        if (!metadata.contains(key))
            continue;
        origin = std::string("__metadata__.") + key;
        json value = json::parse(metadata.at(key).get<std::string>());
        require(value.is_object(), origin + " must encode an object");
        if (value.contains("layers") || value.contains("model_type") ||
            value.contains("layer_order"))
            return value;
    }
    const auto file = std::filesystem::path(path);
    for (const auto &candidate :
         {std::filesystem::path(path + ".json"), file.parent_path() / "architecture.json",
          file.parent_path() / "config.json"}) {
        if (!std::filesystem::is_regular_file(candidate))
            continue;
        std::ifstream input(candidate);
        require(bool(input), "cannot open architecture configuration: " + candidate.string());
        json value;
        input >> value;
        require(value.is_object(),
                "architecture configuration must be an object: " + candidate.string());
        origin = candidate.string();
        if (value.contains("model") && value.at("model").is_object())
            value = value.at("model");
        if (value.contains("architecture") && value.at("architecture").is_object())
            value = value.at("architecture");
        return value;
    }
    origin = "tensor_names_and_shapes";
    return json::object();
}
inline std::string namedWeight(const json &header, const std::string &base) {
    for (const auto &name :
         {base + ".weight", base + "/weight", base + ".kernel", base + "/kernel", base})
        if (header.contains(name))
            return name;
    require(false, "missing weight for layer '" + base + "'");
    return {};
}
inline std::string namedBias(const json &header, const std::string &base) {
    for (const auto &name : {base + ".bias", base + "/bias"})
        if (header.contains(name))
            return name;
    return {};
}
inline json automaticDescriptors(const json &header, const json &config) {
    std::map<std::string, std::string> weights;
    std::regex key(R"(^(.*)[./](weight|kernel)$)");
    for (auto item = header.begin(); item != header.end(); ++item) {
        if (item.key() == "__metadata__")
            continue;
        std::smatch match;
        if (std::regex_match(item.key(), match, key))
            weights.emplace(match[1], item.key());
        else if (item.key() == "weight" || item.key() == "kernel")
            weights.emplace("", item.key());
    }
    require(!weights.empty(), "no recognizable affine weights; tensor shapes "
                              "alone cannot identify the model's operations");
    for (const auto &item : weights)
        require(shape(header, item.second).size() == 2,
                "weights do not define a supported affine model; provide an "
                "explicit layer graph and geometry");
    const std::string kind = config.value("model_type", config.value("type", std::string()));
    const std::set<std::string> kinds{"mlp",   "sequential",  "linear",
                                      "dense", "feedforward", "basic_mlp"};
    if (!kind.empty())
        require(kinds.count(kind), "unsupported model_type '" + kind +
                                       "'; its internal operations cannot be inferred safely");
    std::vector<std::string> order;
    if (config.contains("layer_order")) {
        require(config.at("layer_order").is_array(), "layer_order must be an array");
        std::set<std::string> seen;
        for (const auto &value : config.at("layer_order")) {
            const auto base = value.get<std::string>();
            require(weights.count(base) && seen.insert(base).second,
                    "invalid or duplicate layer_order entry: " + base);
            order.push_back(base);
        }
        require(order.size() == weights.size(), "layer_order must cover every affine weight");
    } else if (weights.size() == 1)
        order.push_back(weights.begin()->first);
    else {
        require(kinds.count(kind), "multiple weight matrices do not reveal activations or graph "
                                   "order; provide config.json with model_type, hidden_act and "
                                   "layer_order (or an explicit layers graph)");
        std::map<unsigned long long, std::string> numbered;
        std::regex number(R"((?:^|[._/])(?:fc|linear|dense)?([0-9]+)$)");
        for (const auto &entry : weights) {
            std::smatch match;
            require(std::regex_search(entry.first, match, number),
                    "layer order is ambiguous; declare layer_order explicitly");
            const auto index = std::stoull(match[1]);
            require(numbered.emplace(index, entry.first).second,
                    "layer indices are ambiguous; declare layer_order explicitly");
        }
        for (const auto &entry : numbered)
            order.push_back(entry.second);
    }
    std::string hidden;
    for (const char *key : {"hidden_act", "activation", "activation_function"})
        if (config.contains(key)) {
            hidden = config.at(key).get<std::string>();
            break;
        }
    if (order.size() > 1)
        require(!hidden.empty(), "hidden activations are absent from weights; declare hidden_act, "
                                 "including 'none' for an affine-only chain");
    if (!hidden.empty())
        activationName(hidden);
    json result = json::array();
    for (size_t i = 0; i < order.size(); ++i) {
        const std::string &base = order[i];
        const std::string weight = weights.at(base);
        std::string bias =
            base.empty() ? (header.contains("bias") ? "bias" : "") : namedBias(header, base);
        if (order.size() == 1 && kind.empty() && bias.empty()) {
            require(
                !base.empty() &&
                    std::regex_search(
                        base,
                        std::regex(
                            R"((?:^|[._/])(linear|fc[0-9]*|dense|projection|proj|classifier|head|out)(?:$|[._/]))")),
                "a bias-free matrix can be Linear, Embedding or another operation; "
                "provide a declared layer type");
        }
        json layer = {
            {"name", base.empty() ? "linear" : base}, {"type", "Linear"}, {"weight", weight}};
        if (!bias.empty())
            layer["bias"] = bias;
        if (weight.size() >= 6 && weight.substr(weight.size() - 6) == "kernel")
            layer["weight_layout"] = "in_out";
        if (i + 1 < order.size())
            layer["activation"] = hidden;
        else if (config.contains("output_activation"))
            layer["activation"] = config.at("output_activation");
        result.push_back(std::move(layer));
    }
    return result;
}
inline Plan make(const json &header, const std::string &path) {
    Plan plan;
    std::string origin;
    const json config = document(header, path, origin);
    json descriptors =
        config.contains("layers") ? config.at("layers") : automaticDescriptors(header, config);
    require(descriptors.is_array() && !descriptors.empty(),
            "layers must be a nonempty ordered array");
    std::set<std::string> consumed, names;
    int width = 0, height = 0, spatial_width = 0, channels = 0;
    std::string previous = "x";
    for (size_t i = 0; i < descriptors.size(); ++i) {
        const auto &entry = descriptors.at(i);
        require(entry.is_object(), "layer descriptor must be an object");
        static const std::set<std::string> attributes{
            "name",   "type",        "op_type",       "class_name",   "weight",
            "kernel", "bias",        "weight_layout", "activation",   "inputs",
            "output", "in_features", "out_features",  "input_height", "input_width",
            "stride", "padding",     "dilation",      "groups",       "use_bias",
            "units",  "kernel_size", "data_format",   "approximate"};
        for (auto attr = entry.begin(); attr != entry.end(); ++attr)
            require(attributes.count(attr.key()),
                    "unsupported layer attribute '" + attr.key() + "'");
        const std::string name = entry.value("name", "external_" + std::to_string(i));
        require(name.find("latent_up") == std::string::npos,
                "reserved native latent_up layout requires a dedicated import mapping");
        require(!name.empty() && names.insert(name).second, "duplicate or empty layer name");
        const std::string type = normalized(
            entry.value("type", entry.value("op_type", entry.value("class_name", std::string()))));
        if (type == "GELU") {
            const auto declared_type = entry.value(
                "type", entry.value("op_type", entry.value("class_name", std::string())));
            require(declared_type == "gelu_new" || declared_type == "gelu_pytorch_tanh" ||
                        entry.value("approximate", std::string()) == "tanh",
                    "GELU requires an explicit tanh approximation contract");
        } else
            require(!entry.contains("approximate"), "approximate is supported only for GELU");
        if (entry.contains("inputs")) {
            const auto inputs = entry.at("inputs").get<std::vector<std::string>>();
            require(inputs.size() == 1 && (inputs[0] == previous || inputs[0] == "x"),
                    "only sequential external graphs are supported");
        }
        Layer layer(name, type, 0);
        layer.inputs = {"x"};
        layer.output = "x";
        Binding binding;
        if (type == "Linear" || type == "Conv2d") {
            binding.weight = entry.value("weight", entry.value("kernel", std::string()));
            if (binding.weight.empty())
                binding.weight = namedWeight(header, name);
            binding.bias = entry.value("bias", namedBias(header, name));
            require(consumed.insert(binding.weight).second,
                    "shared weights require an explicit supported import architecture");
            const auto dims = shape(header, binding.weight);
            size_t count = 1;
            for (size_t d : dims) {
                require(count <= SIZE_MAX / d, "parameter count overflow");
                count *= d;
            }
            if (type == "Linear") {
                require(dims.size() == 2, "Linear weight must be rank 2: " + binding.weight);
                const std::string layout =
                    entry.value("weight_layout",
                                binding.weight.size() >= 6 &&
                                        binding.weight.substr(binding.weight.size() - 6) == "kernel"
                                    ? "in_out"
                                    : "out_in");
                require(layout == "out_in" || layout == "in_out",
                        "unsupported Linear weight_layout");
                binding.transpose = layout == "in_out";
                layer.in_features = int(dims[binding.transpose ? 0 : 1]);
                layer.out_features = int(dims[binding.transpose ? 1 : 0]);
                require(width == 0 || width == layer.in_features,
                        "incompatible adjacent layer dimensions");
                require(entry.value("in_features", layer.in_features) == layer.in_features &&
                            entry.value("out_features", layer.out_features) == layer.out_features,
                        "declared Linear dimensions disagree with weights");
                require(entry.value("units", layer.out_features) == layer.out_features,
                        "declared Dense units disagree with weights");
                width = layer.out_features;
                height = spatial_width = channels = 0;
            } else {
                require(dims.size() == 4 && dims[2] == dims[3],
                        "Conv2d requires square OIHW weights");
                const auto layout = entry.value("weight_layout", "oihw");
                require(layout == "oihw" || layout == "OIHW",
                        "Conv2d requires OIHW weight_layout; incompatible layouts "
                        "must not be interpreted silently");
                require(entry.value("groups", 1) == 1,
                        "grouped Conv2d is not supported by this importer");
                require(entry.value("data_format", "channels_first") == "channels_first",
                        "Conv2d requires channels_first geometry");
                require(entry.value("kernel_size", int(dims[2])) == int(dims[2]),
                        "declared Conv2d kernel disagrees with weights");
                layer.in_channels = int(dims[1]);
                layer.out_channels = int(dims[0]);
                layer.kernel_size = layer.kernel_h = layer.kernel_w = int(dims[2]);
                layer.input_height = positive(entry, "input_height", height);
                layer.input_width = positive(entry, "input_width", spatial_width);
                require(channels == 0 || channels == layer.in_channels, "Conv2d channel mismatch");
                layer.stride = layer.stride_h = layer.stride_w = positive(entry, "stride", 1);
                layer.padding = layer.pad_h = layer.pad_w = entry.value("padding", 0);
                layer.dilation = layer.dilation_h = layer.dilation_w =
                    positive(entry, "dilation", 1);
                require(layer.padding >= 0, "negative Conv2d padding");
                // Native convolution kernels use int indexing for these intermediates.
                // Check before multiplying three dimensions or evaluating padded
                // shapes.
                const long long input_area =
                    static_cast<long long>(layer.input_height) * layer.input_width;
                require(input_area <= INT_MAX / layer.in_channels,
                        "Conv2d input indexing dimension overflow");
                const long long kernel_area =
                    static_cast<long long>(layer.kernel_size) * layer.kernel_size;
                require(kernel_area <= INT_MAX / layer.in_channels,
                        "Conv2d kernel indexing dimension overflow");
                const long long padded_height =
                    static_cast<long long>(layer.input_height) + 2LL * layer.padding;
                const long long padded_width =
                    static_cast<long long>(layer.input_width) + 2LL * layer.padding;
                require(padded_height <= INT_MAX && padded_width <= INT_MAX,
                        "Conv2d padded input dimension overflow");
                const long long kernel =
                    static_cast<long long>(layer.dilation) * (layer.kernel_size - 1) + 1;
                require(kernel <= INT_MAX, "Conv2d effective kernel dimension overflow");
                const long long h = padded_height - kernel;
                const long long w = padded_width - kernel;
                require(h >= 0 && w >= 0, "Conv2d kernel exceeds input dimensions");
                const auto oh = h / layer.stride + 1, ow = w / layer.stride + 1;
                require(oh <= INT_MAX && ow <= INT_MAX && oh * ow <= INT_MAX / layer.out_channels,
                        "Conv2d output dimension overflow");
                layer.output_height = height = int(oh);
                layer.output_width = spatial_width = int(ow);
                channels = layer.out_channels;
                width = height * spatial_width * channels;
            }
            const int bias_width = type == "Linear" ? layer.out_features : layer.out_channels;
            layer.use_bias = !binding.bias.empty();
            require(entry.value("use_bias", layer.use_bias) == layer.use_bias,
                    "declared use_bias disagrees with tensors");
            if (layer.use_bias) {
                require(consumed.insert(binding.bias).second, "duplicate parameter tensor");
                require(shape(header, binding.bias) == std::vector<size_t>{size_t(bias_width)},
                        "bias shape mismatch: " + binding.bias);
                require(count <= SIZE_MAX - size_t(bias_width), "parameter count overflow");
                count += size_t(bias_width);
            }
            layer.params_count = count;
        } else {
            require(activation(type) || type == "Flatten", "unsupported layer type '" + type + "'");
            require(!entry.contains("weight") && !entry.contains("bias"),
                    "unary layer cannot consume parameter tensors");
            layer.in_features = layer.out_features = width;
            if (type == "Flatten")
                height = spatial_width = channels = 0;
        }
        plan.layers.push_back(std::move(layer));
        plan.bindings.push_back(binding);
        if (entry.contains("activation") && type != "Identity") {
            const auto act = activationName(entry.at("activation").get<std::string>());
            if (act != "Identity") {
                const auto activation_name = name + "/activation";
                require(names.insert(activation_name).second,
                        "duplicate generated activation layer");
                Layer unary(activation_name, act, 0);
                unary.inputs = {"x"};
                unary.output = "x";
                unary.in_features = unary.out_features = width;
                plan.layers.push_back(std::move(unary));
                plan.bindings.push_back({});
            }
        }
        previous = entry.value("output", name);
    }
    for (auto item = header.begin(); item != header.end(); ++item)
        if (item.key() != "__metadata__")
            require(consumed.count(item.key()), "unconsumed tensor '" + item.key() +
                                                    "'; graph/operation detection is incomplete");
    plan.name = config.value("name", std::filesystem::path(path).stem().string());
    plan.config = config;
    plan.config["type"] = "external_safetensors";
    plan.config["forward_output_tensor"] = "x";
    plan.config["inference_output_tensor"] = "x";
    const bool declared =
        config.contains("layers") || config.contains("model_type") || config.contains("type");
    plan.report = {
        {"format", "safetensors"},
        {"source", declared ? origin : "weights_only"},
        {"configuration_source", origin},
        {"confidence", declared ? "declared" : "inferred"},
        {"assumptions", declared ? json::array()
                                 : json::array({"Affine-only interpretation: parameter-free "
                                                "operations, including final activations, "
                                                "cannot be recovered from weights."})},
        {"reconstruction",
         config.contains("layers") ? "declared_graph" : "affine_name_shape_convention"},
        {"tensor_count", consumed.size()},
        {"layer_count", plan.layers.size()},
        {"activation_inferred_from_weights", false},
        {"limitations", "SafeTensors weights do not encode arbitrary activations, branches or "
                        "operator semantics; only the declared graph or recognized affine "
                        "convention is reconstructed."}};
    plan.report["actions"] = json::array();
    for (const auto &layer : plan.layers)
        plan.report["actions"].push_back({{"name", layer.name}, {"type", layer.type}});
    plan.config["import_report"] = plan.report;
    return plan;
}
} // namespace Mimir::Serialization::ExternalArchitecture
