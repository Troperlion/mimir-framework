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
        const auto before = weights(restored);
        const auto config = restored.modelConfig;
        if (format == CheckpointFormat::RawFolder) {
            // Valid metadata declares a full tensor; truncate its production payload.
            const auto tensor = path / "tensors/first_weights.bin";
            TASSERT_TRUE(fs::is_regular_file(tensor));
            fs::resize_file(tensor, 1);
        } else
            fs::resize_file(path, 9);
        TASSERT_TRUE(!load_checkpoint(restored, path.string(), loadOptions(format), &error));
        TASSERT_TRUE(!error.empty());
        TASSERT_TRUE(weights(restored) == before && restored.modelConfig == config);
    }
    std::cout << "NATIVE_CHECKPOINT_CORRUPTION_REJECTED_OK\n";
}
