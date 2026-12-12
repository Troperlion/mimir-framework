#include "test_utils.hpp"
#include "checkpoint_test_fixture.hpp"

int main() {
    using namespace CheckpointTest;
    Directory temporary;
    Model model;
    build(model);
    for (auto format : {CheckpointFormat::RawFolder, CheckpointFormat::SafeTensors}) {
        const auto a =
            temporary.path / (format == CheckpointFormat::RawFolder ? "raw-a" : "a.safetensors");
        const auto b =
            temporary.path / (format == CheckpointFormat::RawFolder ? "raw-b" : "b.safetensors");
        std::string error;
        TASSERT_TRUE(save_checkpoint(model, a.string(), saveOptions(format), &error));
        TASSERT_TRUE(save_checkpoint(model, b.string(), saveOptions(format), &error));
        if (format == CheckpointFormat::RawFolder) {
            auto left = files(a), right = files(b);
            // Wall-clock creation time is metadata, not tensor determinism.
            for (auto *all : {&left, &right}) {
                auto manifest = nlohmann::json::parse(all->at("manifest.json"));
                manifest.erase("created_at");
                const auto text = manifest.dump();
                (*all)["manifest.json"] = {text.begin(), text.end()};
            }
            TASSERT_TRUE(left == right);
        } else {
            const auto left = bytes(a), right = bytes(b);
            auto unpack = [](const std::vector<char> &value) {
                uint64_t size = 0;
                for (int i = 0; i < 8; ++i)
                    size |= uint64_t(static_cast<unsigned char>(value.at(i))) << (i * 8);
                auto header = nlohmann::json::parse(value.begin() + 8, value.begin() + 8 + size);
                header["__metadata__"].erase("created_at");
                return std::make_pair(header,
                                      std::vector<char>(value.begin() + 8 + size, value.end()));
            };
            TASSERT_TRUE(unpack(left) == unpack(right));
        }
    }
    std::cout << "NATIVE_CHECKPOINT_DETERMINISTIC_OK\n";
}
