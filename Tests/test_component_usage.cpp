#include "test_utils.hpp"
#include "Model.hpp"
#include "viz/ComponentUsageTree.hpp"
#include <limits>
int main() {
    Model model;
    model.push("encoder/projection", "Linear", 4);
    model.push("decoder/projection", "Linear", 4);
    auto &layers = model.getMutableLayers();
    for (size_t i = 0; i < 2; ++i) {
        layers[i].inputs = {i == 0 ? "__input__" : "encoded"};
        layers[i].output = i == 0 ? "encoded" : "x";
        layers[i].in_features = 2;
        layers[i].out_features = 2;
        layers[i].use_bias = false;
    }
    layers[1].shared_weights_from = "encoder/projection";
    model.allocateParams();
    model.initializeWeights("xavier", 43);
    const auto initial = model.componentUsage();
    TASSERT_TRUE(initial.at("encoder").weights_bytes >= 4 * sizeof(float));
    double expected_weights = 0;
    for (const auto &block : model.layer_weight_blocks)
        expected_weights += block.use_dynamic_alloc ? block.getSize() * sizeof(float)
                                                    : block.data.capacity() * sizeof(float);
    for (const auto &layer : layers)
        expected_weights += layer.weights.capacity() * sizeof(float);
    TASSERT_TRUE(initial.at("encoder").weights_bytes + initial.at("decoder").weights_bytes ==
                 expected_weights);
    TASSERT_TRUE(initial.at("encoder").timeMs() == 0);
    model.forwardPass(std::vector<float>{1, 2}, true);
    model.backwardPass({1, 1});
    const auto usage = model.componentUsage();
    TASSERT_TRUE(layers[0].weight_block == layers[1].weight_block);
    TASSERT_TRUE(usage.at("encoder").weights_bytes + usage.at("decoder").weights_bytes ==
                 expected_weights);
    // A fused forward is attributed to its first component; the skipped
    // consumer must not receive an invented duration.
    TASSERT_TRUE(usage.at("encoder").forward_ms + usage.at("decoder").forward_ms > 0);
    TASSERT_TRUE(usage.at("encoder").backward_ms > 0 && usage.at("decoder").backward_ms > 0);
    TASSERT_TRUE(usage.at("encoder").buffers_bytes > 0 && usage.at("decoder").buffers_bytes > 0);
    const auto details = model.componentUsageDetails();
    MimirViz::ComponentUsage detail_total, root_total;
    for (const auto &entry : details)
        detail_total.add(entry.second);
    for (const auto &entry : usage)
        root_total.add(entry.second);
    TASSERT_NEAR(detail_total.timeMs(), root_total.timeMs(), 1e-8);
    TASSERT_TRUE(detail_total.memoryBytes() == root_total.memoryBytes());
    TASSERT_TRUE(details.count("encoder/encoder/projection") &&
                 details.count("decoder/decoder/projection"));
    const auto decoded_details =
        MimirViz::componentDetails(MimirViz::componentDetailMetrics(details));
    TASSERT_TRUE(decoded_details.size() == details.size());
    const auto roundtrip = MimirViz::componentUsages(MimirViz::componentUsageMetrics(usage));
    TASSERT_TRUE(roundtrip.size() == usage.size());
    TASSERT_TRUE(roundtrip.at("encoder").memoryBytes() == usage.at("encoder").memoryBytes());
    TASSERT_TRUE(MimirViz::usageFraction(1, 4) == .25 && MimirViz::usageFraction(1, 0) == 0);
    TASSERT_TRUE(MimirViz::usageFraction(std::numeric_limits<double>::quiet_NaN(), 1) == 0);
    model.forwardPass(std::vector<float>{1, 2}, false);
    TASSERT_TRUE(model.componentUsage().at("encoder").backward_ms == 0);
    std::cout << "COMPONENT_USAGE_OK\n";
}
