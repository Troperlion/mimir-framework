#include "Serialization/Onnx.hpp"
#include "checkpoint_test_fixture.hpp"
#include "test_utils.hpp"
#include <cmath>
int main() {
    using namespace CheckpointTest;
    Directory tmp;
    Model original, restored;
    original.setModelName("onnx-test");
    original.push("linear", "Linear", 8);
    auto *l = original.getLayerByName("linear");
    l->in_features = 3;
    l->out_features = 2;
    l->use_bias = true;
    original.push("relu", "ReLU", 0);
    original.allocateParams();
    float v = -.4f;
    for (auto &layer : original.getMutableLayers())
        for (size_t i = 0; i < layer.getWeightsSize(); ++i)
            layer.getWeights()[i] = (v += .2f);
    auto path = tmp.path / "model.onnx";
    std::string error;
    const bool saved =
        save_checkpoint(original, path.string(), saveOptions(CheckpointFormat::Onnx), &error);
    if (!saved)
        std::cerr << error << "\n";
    TASSERT_TRUE(saved);
    TASSERT_TRUE(detect_format(path.string()) == CheckpointFormat::Onnx);
    TASSERT_TRUE(
        load_checkpoint(restored, path.string(), loadOptions(CheckpointFormat::Onnx), &error));
    TASSERT_TRUE(weights(original) == weights(restored));
    std::vector<float> input{1, 2, 3, 3, 2, 1};
    auto a = original.forwardPass(input, false), b = restored.forwardPass(input, false);
    TASSERT_TRUE(a.size() == 4 && b.size() == 4);
    for (size_t i = 0; i < a.size(); ++i)
        TASSERT_TRUE(std::abs(a[i] - b[i]) < 1e-5f);
    // Known scalar result independently checks orientation and the packed bias
    // tail.
    TASSERT_TRUE(std::abs(b[0] - 1.4f) < 1e-5f);
    TASSERT_TRUE(std::abs(b[1] - 5.2f) < 1e-5f);
    auto before = weights(restored);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << "\x3a\xff";
    TASSERT_TRUE(
        !load_checkpoint(restored, path.string(), loadOptions(CheckpointFormat::Onnx), &error));
    TASSERT_TRUE(before == weights(restored));
    original.push("unsupported", "Conv2d", 0);
    TASSERT_TRUE(!save_checkpoint(original, (tmp.path / "bad.onnx").string(),
                                  saveOptions(CheckpointFormat::Onnx), &error));
    TASSERT_TRUE(!fs::exists(tmp.path / "bad.onnx"));
    const auto preserved = bytes(path);
    TASSERT_TRUE(
        !save_checkpoint(original, path.string(), saveOptions(CheckpointFormat::Onnx), &error));
    TASSERT_TRUE(preserved == bytes(path));
    // Keep an artifact for optional external ONNX checker / Runtime verification.
    original.getMutableLayers().pop_back();
    if (const char *out = std::getenv("MIMIR_ONNX_TEST_EXPORT"))
        TASSERT_TRUE(save_checkpoint(original, out, saveOptions(CheckpointFormat::Onnx), &error));
    if (const char *external = std::getenv("MIMIR_ONNX_TEST_IMPORT")) {
        Model imported;
        TASSERT_TRUE(
            load_checkpoint(imported, external, loadOptions(CheckpointFormat::Onnx), &error));
        auto actual = imported.forwardPass(input, false);
        TASSERT_TRUE(actual.size() == b.size());
        for (size_t i = 0; i < b.size(); ++i)
            TASSERT_TRUE(std::abs(actual[i] - b[i]) < 1e-5f);
    }
    std::cout << "ONNX_ROUNDTRIP_OK\n";
}
