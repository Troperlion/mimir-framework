#include "Serialization/SafeTensorsReader.hpp"
#include "checkpoint_test_fixture.hpp"
#include "test_utils.hpp"
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
using json = nlohmann::json;
struct Tensor {
    std::string name;
    std::vector<size_t> shape;
    std::string dtype;
    std::string bytes;
};
std::string floats(std::initializer_list<float> values) {
    std::string bytes;
    for (float value : values) {
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        for (int i = 0; i < 4; ++i)
            bytes += char(bits >> (8 * i));
    }
    return bytes;
}
std::string shorts(std::initializer_list<uint16_t> values) {
    std::string bytes;
    for (uint16_t value : values) {
        bytes += char(value);
        bytes += char(value >> 8);
    }
    return bytes;
}
std::string doubles(std::initializer_list<double> values) {
    std::string bytes;
    for (double value : values) {
        uint64_t bits;
        std::memcpy(&bits, &value, 8);
        for (int i = 0; i < 8; ++i)
            bytes += char(bits >> (8 * i));
    }
    return bytes;
}
void write(const std::filesystem::path &path, const std::vector<Tensor> &tensors,
           const json &metadata = json::object()) {
    json header = json::object();
    size_t offset = 0;
    if (!metadata.empty())
        header["__metadata__"] = metadata;
    for (const auto &tensor : tensors) {
        header[tensor.name] = {{"shape", tensor.shape},
                               {"dtype", tensor.dtype},
                               {"data_offsets", {offset, offset + tensor.bytes.size()}}};
        offset += tensor.bytes.size();
    }
    std::string text = header.dump();
    while (text.size() % 8)
        text += ' ';
    std::ofstream out(path, std::ios::binary);
    const uint64_t size = text.size();
    for (int i = 0; i < 8; ++i)
        out.put(char(size >> (8 * i)));
    out << text;
    for (const auto &tensor : tensors)
        out << tensor.bytes;
}
bool same(const std::vector<float> &values, const std::vector<float> &expected) {
    if (values.size() != expected.size())
        return false;
    for (size_t i = 0; i < values.size(); ++i)
        if (std::abs(values[i] - expected[i]) > 1e-5)
            return false;
    return true;
}
} // namespace
int main() {
    using namespace CheckpointTest;
    Directory tmp;
    std::string error;
    LoadOptions options;
    options.format = CheckpointFormat::SafeTensors;
    // Foreign torch.nn.Linear state dictionary, no Mimir graph/config/assets.
    const auto linear = tmp.path / "linear.safetensors";
    write(linear, {{"weight", {2, 2}, "F32", floats({1, 2, -1, .5})},
                   {"bias", {2}, "F32", floats({.5, -.5})}});
    Model model;
    build(model); // Existing unrelated topology is replaced automatically.
    model.setDefaultDType("float16");
    TASSERT_TRUE(load_checkpoint(model, linear.string(), options, &error));
    TASSERT_TRUE(model.getLayers().size() == 1 &&
                 model.getLayers()[0].type_enum == LayerType::Linear);
    TASSERT_TRUE(same(model.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));
    TASSERT_TRUE(model.modelConfig["import_report"]["confidence"] == "inferred");
    TASSERT_TRUE(model.modelConfig["import_report"]["source"] == "weights_only");
    TASSERT_TRUE(!model.modelConfig["import_report"]["assumptions"].empty());
    TASSERT_TRUE(!model.getHasTokenizer() && !model.getHasEncoder());
    TASSERT_TRUE(model.getDefaultDType() == "float32");

    Model misleading;
    misleading.push("weight", "Constant", 1);
    misleading.allocateParams();
    TASSERT_TRUE(load_checkpoint(misleading, linear.string(), options, &error));
    TASSERT_TRUE(misleading.getLayers().size() == 1 &&
                 misleading.getLayers()[0].type_enum == LayerType::Linear);
    TASSERT_TRUE(same(misleading.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));

    // Preserving caller config must not retain an output name from the old graph.
    Model routed;
    build(routed);
    routed.modelConfig["sentinel"] = 77;
    routed.modelConfig["forward_output_tensor"] = "old_output";
    routed.modelConfig["inference_output_tensor"] = "old_output";
    auto retain_config = options;
    retain_config.apply_model_config = false;
    TASSERT_TRUE(load_checkpoint(routed, linear.string(), retain_config, &error));
    TASSERT_TRUE(routed.modelConfig["sentinel"] == 77);
    TASSERT_TRUE(same(routed.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));

    const auto native = tmp.path / "native.safetensors";
    TASSERT_TRUE(save_checkpoint(model, native.string(), saveOptions(CheckpointFormat::SafeTensors),
                                 &error));
    Model native_restored;
    TASSERT_TRUE(load_checkpoint(native_restored, native.string(), options, &error));
    TASSERT_TRUE(same(native_restored.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));

    // F16/BF16/F64 external tensors use the same validated native conversions.
    const auto f16 = tmp.path / "fp16.safetensors";
    write(f16, {{"linear.weight", {2, 2}, "F16", shorts({0x3c00, 0x4000, 0xbc00, 0x3800})},
                {"linear.bias", {2}, "F16", shorts({0x3800, 0xb800})}});
    Model reduced;
    TASSERT_TRUE(load_checkpoint(reduced, f16.string(), options, &error));
    TASSERT_TRUE(same(reduced.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));
    const auto bf16 = tmp.path / "bf16.safetensors";
    write(bf16, {{"linear.weight", {2, 2}, "BF16", shorts({0x3f80, 0x4000, 0xbf80, 0x3f00})},
                 {"linear.bias", {2}, "BF16", shorts({0x3f00, 0xbf00})}});
    TASSERT_TRUE(load_checkpoint(reduced, bf16.string(), options, &error));
    TASSERT_TRUE(same(reduced.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));
    const auto f64 = tmp.path / "fp64.safetensors";
    write(f64, {{"linear.weight", {2, 2}, "F64", doubles({1, 2, -1, .5})},
                {"linear.bias", {2}, "F64", doubles({.5, -.5})}});
    TASSERT_TRUE(load_checkpoint(reduced, f64.string(), options, &error));
    TASSERT_TRUE(same(reduced.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));

    // Metadata declares activation; numeric keys determine execution order.
    const auto mlp = tmp.path / "mlp.safetensors";
    const std::vector<Tensor> mlp_weights{{"fc2.weight", {2, 2}, "F32", floats({1, 0, 0, 1})},
                                          {"fc10.weight", {1, 2}, "F32", floats({3, 4})},
                                          {"fc10.bias", {1}, "F32", floats({1})}};
    write(mlp, mlp_weights,
          {{"config", json{{"model_type", "mlp"}, {"hidden_act", "relu"}}.dump()}});
    Model network;
    TASSERT_TRUE(load_checkpoint(network, mlp.string(), options, &error));
    TASSERT_TRUE(network.getLayers().size() == 3 && network.getLayers()[0].name == "fc2" &&
                 network.getLayers()[2].name == "fc10");
    TASSERT_TRUE(same(network.forwardPass(std::vector<float>{-1, 2}, false), {9}));
    TASSERT_TRUE(network.modelConfig["import_report"]["confidence"] == "declared");

    // Without an explicit activation contract multiple matrices are ambiguous.
    const auto ambiguous = tmp.path / "ambiguous.safetensors";
    write(ambiguous, mlp_weights);
    const auto before = weights(network);
    const auto before_config = network.modelConfig;
    TASSERT_TRUE(!load_checkpoint(network, ambiguous.string(), options, &error));
    TASSERT_TRUE(error.find("activations") != std::string::npos);
    TASSERT_TRUE(weights(network) == before && network.modelConfig == before_config);
    TASSERT_TRUE(same(network.forwardPass(std::vector<float>{-1, 2}, false), {9}));

    // The runtime's GELU is tanh-approximated; exact GELU must never silently
    // map.
    const auto exact_gelu = tmp.path / "exact-gelu.safetensors";
    write(exact_gelu, mlp_weights,
          {{"config", json{{"model_type", "mlp"}, {"hidden_act", "gelu"}}.dump()}});
    TASSERT_TRUE(!load_checkpoint(network, exact_gelu.string(), options, &error));
    TASSERT_TRUE(error.find("tanh") != std::string::npos && weights(network) == before);
    const auto tanh_gelu = tmp.path / "tanh-gelu.safetensors";
    write(tanh_gelu, mlp_weights,
          {{"config", json{{"model_type", "mlp"}, {"hidden_act", "gelu_pytorch_tanh"}}.dump()}});
    Model approximate;
    TASSERT_TRUE(load_checkpoint(approximate, tanh_gelu.string(), options, &error));
    TASSERT_TRUE(approximate.getLayers()[1].type_enum == LayerType::GELU);
    TASSERT_TRUE(same(approximate.forwardPass(std::vector<float>{0, 0}, false), {1}));

    // Unknown leftover tensors cannot disappear silently during graph inference.
    const auto extra = tmp.path / "extra.safetensors";
    write(extra, {{"linear.weight", {1, 1}, "F32", floats({1})},
                  {"linear.bias", {1}, "F32", floats({0})},
                  {"unexplained", {1}, "F32", floats({3})}});
    TASSERT_TRUE(!load_checkpoint(network, extra.string(), options, &error));
    TASSERT_TRUE(error.find("unconsumed") != std::string::npos && weights(network) == before);

    // Keras-style Dense kernel layout [in,out] and an explicit graph sidecar.
    const auto dense_dir = tmp.path / "dense";
    fs::create_directory(dense_dir);
    const auto dense = dense_dir / "model.safetensors";
    write(dense, {{"dense.kernel", {2, 2}, "F32", floats({1, -1, 2, .5})},
                  {"dense.bias", {2}, "F32", floats({.5, -.5})}});
    {
        std::ofstream config(dense_dir / "architecture.json");
        config << json{{"layers", json::array({{{"name", "dense"}, {"type", "Dense"}}})}};
    }
    Model keras;
    TASSERT_TRUE(load_checkpoint(keras, dense.string(), options, &error));
    TASSERT_TRUE(same(keras.forwardPass(std::vector<float>{2, 3}, false), {8.5, -1}));

    // Explicit Conv2d geometry and operation order, then flatten and affine.
    const auto conv_dir = tmp.path / "conv";
    fs::create_directory(conv_dir);
    const auto conv = conv_dir / "model.safetensors";
    write(conv, {{"conv.weight", {1, 1, 1, 1}, "F32", floats({2})},
                 {"conv.bias", {1}, "F32", floats({1})},
                 {"out.weight", {1, 4}, "F32", floats({1, 1, 1, 1})}});
    {
        std::ofstream config(conv_dir / "config.json");
        config << json{
            {"layers",
             json::array(
                 {{{"name", "conv"}, {"type", "Conv2d"}, {"input_height", 2}, {"input_width", 2}},
                  {{"name", "flatten"}, {"type", "Flatten"}},
                  {{"name", "out"}, {"type", "Linear"}}})}};
    }
    Model spatial;
    TASSERT_TRUE(load_checkpoint(spatial, conv.string(), options, &error));
    TASSERT_TRUE(same(spatial.forwardPass(std::vector<float>{1, 2, 3, 4}, false), {24}));

    // Tiny parameter files must not authorize geometry that overflows the native
    // kernels' int indexing, even when a large stride makes the output small.
    const auto overflow_path = tmp.path / "conv-overflow.safetensors";
    const auto spatial_before = weights(spatial);
    const auto spatial_config_before = spatial.modelConfig;
    const auto incompatible_layout = tmp.path / "conv-hwio.safetensors";
    write(incompatible_layout, {{"conv.weight", {1, 1, 1, 1}, "F32", floats({2})}},
          {{"architecture", json{{"layers", json::array({{{"name", "conv"},
                                                          {"type", "Conv2d"},
                                                          {"input_height", 2},
                                                          {"input_width", 2},
                                                          {"weight_layout", "hwio"}}})}}
                                .dump()}});
    TASSERT_TRUE(!load_checkpoint(spatial, incompatible_layout.string(), options, &error));
    TASSERT_TRUE(error.find("weight_layout") != std::string::npos);
    TASSERT_TRUE(weights(spatial) == spatial_before &&
                 spatial.modelConfig == spatial_config_before);
    const json overflow_cases = json::array({
        {{"input_height", 50000}, {"input_width", 50000}, {"stride", 50000}},
        {{"input_height", 1}, {"input_width", 1}, {"padding", std::numeric_limits<int>::max()}},
        {{"input_height", 1},
         {"input_width", 1},
         {"dilation", std::numeric_limits<int>::max()},
         {"kernel_size", 2}},
    });
    for (auto geometry : overflow_cases) {
        const int kernel = geometry.value("kernel_size", 1);
        geometry["name"] = "conv";
        geometry["type"] = "Conv2d";
        write(overflow_path,
              {{"conv.weight",
                {1, 1, size_t(kernel), size_t(kernel)},
                "F32",
                kernel == 1 ? floats({1}) : floats({1, 1, 1, 1})}},
              {{"architecture", json{{"layers", json::array({geometry})}}.dump()}});
        TASSERT_TRUE(!load_checkpoint(spatial, overflow_path.string(), options, &error));
        TASSERT_TRUE(error.find("overflow") != std::string::npos);
        TASSERT_TRUE(weights(spatial) == spatial_before &&
                     spatial.modelConfig == spatial_config_before);
        TASSERT_TRUE(same(spatial.forwardPass(std::vector<float>{1, 2, 3, 4}, false), {24}));
    }

    // Malformed data and ambiguous embedding weights are rejected
    // transactionally.
    auto truncated = bytes(linear);
    truncated.pop_back();
    const auto bad = tmp.path / "bad.safetensors";
    {
        std::ofstream out(bad, std::ios::binary);
        out.write(truncated.data(), truncated.size());
    }
    TASSERT_TRUE(!load_checkpoint(network, bad.string(), options, &error));
    TASSERT_TRUE(weights(network) == before && network.modelConfig == before_config);
    const auto embedding = tmp.path / "embedding.safetensors";
    write(embedding, {{"embedding.weight", {2, 2}, "F32", floats({1, 2, 3, 4})}});
    TASSERT_TRUE(!load_checkpoint(network, embedding.string(), options, &error));
    TASSERT_TRUE(error.find("Embedding") != std::string::npos && weights(network) == before);
    std::cout << "EXTERNAL_SAFETENSORS_AUTO_OK\n";
}
