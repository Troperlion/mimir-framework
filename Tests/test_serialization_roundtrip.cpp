#include "test_utils.hpp"
#include "checkpoint_test_fixture.hpp"

int main() {
    using namespace CheckpointTest;
    Directory temporary;
    for (auto format : {CheckpointFormat::RawFolder, CheckpointFormat::SafeTensors}) {
        Model original, restored;
        build(original);
        build(restored, 100);
        const auto path =
            temporary.path / (format == CheckpointFormat::RawFolder ? "raw" : "model.safetensors");
        std::string error;
        TASSERT_TRUE(save_checkpoint(original, path.string(), saveOptions(format), &error));
        TASSERT_TRUE(load_checkpoint(restored, path.string(), loadOptions(format), &error));
        TASSERT_TRUE(weights(original) == weights(restored));
        TASSERT_TRUE(original.getModelName() == restored.getModelName());
        TASSERT_TRUE(restored.modelConfig["fixture_metadata"] == "preserve");
    }
    std::cout << "NATIVE_CHECKPOINT_ROUNDTRIP_OK\n";
}
