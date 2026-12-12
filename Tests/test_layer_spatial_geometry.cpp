#include "Model.hpp"
#include "viz/LayerSpatialGeometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace mimir::viz;
void check(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::vector<float> values(size_t count) {
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i)
        result[i] = float(i) * .01f - .4f;
    return result;
}
void verifySamples(const LayerSpatialSnapshot &snapshot, const std::vector<float> &output) {
    check(snapshot.available, "unavailable geometry: " + snapshot.reason);
    check(!snapshot.shape.empty() && snapshot.shape.size() == snapshot.axes.size(),
          "missing calibrated axes");
    check(snapshot.samples.size() <= layerSpatialSampleLimit, "sample budget exceeded");
    for (const auto &sample : snapshot.samples) {
        check(sample.index < output.size() && sample.value == output[sample.index],
              "sample does not reference actual output");
        check(sample.coordinates.size() == snapshot.shape.size(), "lost tensor coordinate");
        size_t index = 0;
        for (size_t axis = 0; axis < snapshot.shape.size(); ++axis) {
            check(sample.coordinates[axis] < snapshot.shape[axis],
                  "sample outside calibrated axis");
            index = index * snapshot.shape[axis] + sample.coordinates[axis];
        }
        check(index == sample.index, "coordinate does not match original flat index");
    }
    const auto scene = buildLayerSpatialScene(snapshot);
    check(scene.available && !scene.panels.empty() && scene.panels.size() <= layerSpatialPanelLimit,
          "missing bounded 3D facets");
    check(scene.points.size() == snapshot.samples.size(),
          "sample disappeared or moved to an unrepresented facet");
    for (const auto &point : scene.points) {
        check(point.sample_index < snapshot.samples.size() &&
                  point.panel_index < scene.panels.size(),
              "invalid point provenance");
        const auto &box = scene.panels[point.panel_index];
        for (size_t axis = 0; axis < 3; ++axis)
            check(std::isfinite(point.position[axis]) &&
                      point.position[axis] >= box.minimum[axis] &&
                      point.position[axis] <= box.maximum[axis],
                  "point outside calibrated volume");
    }
    for (const auto &panel : scene.panels) {
        const double x = double(panel.maximum[0]) - panel.minimum[0];
        const double y = double(panel.maximum[1]) - panel.minimum[1];
        const double z = double(panel.maximum[2]) - panel.minimum[2];
        check(x > 0 && y > 0 && z > 0, "zero or negative calibrated box extent");
        check(std::abs(x / y - double(scene.axis_extents[0]) / double(scene.axis_extents[1])) <
                  2e-5,
              "3D wireframe distorted the actual X/Y dimensions");
        check(std::abs(x / z - double(scene.axis_extents[0]) / double(scene.axis_extents[2])) <
                  2e-5,
              "3D wireframe distorted the actual X/Z dimensions");
    }
}
void actualConvolution(int rank) {
    Model model;
    model.modelConfig["type"] = "spatial_tip_test";
    model.push("conv", rank == 2 ? "Conv2d" : rank == 3 ? "Conv3d" : "Conv4d", 0);
    auto &layer = model.getMutableLayers().back();
    layer.in_channels = rank == 2 ? 1 : 4;
    layer.out_channels = rank == 2 ? 2 : 6;
    layer.groups = rank == 2 ? 1 : 2;
    layer.kernel_size = 1;
    layer.use_bias = false;
    if (rank == 2) {
        layer.input_height = 3;
        layer.input_width = 7;
    } else {
        layer.input_spatial_shape =
            rank == 3 ? std::vector<int>{3, 4, 7} : std::vector<int>{2, 3, 4, 7};
        layer.kernel_shape = rank == 3 ? std::vector<int>{1, 2, 3} : std::vector<int>{1, 1, 2, 3};
        layer.stride_shape = rank == 3 ? std::vector<int>{1, 1, 2} : std::vector<int>{1, 1, 1, 2};
        layer.padding_shape.assign(size_t(rank), 0);
        layer.dilation_shape = rank == 3 ? std::vector<int>{1, 2, 1} : std::vector<int>{1, 1, 2, 1};
        layer.shape = {1, layer.in_channels};
        layer.shape.insert(layer.shape.end(), layer.input_spatial_shape.begin(),
                           layer.input_spatial_shape.end());
    }
    layer.inputs = {"__input__"};
    layer.output = "x";
    layer.params_count =
        rank == 2 ? size_t(2) : RuntimeConvolutionND::checkedGeometry(layer).parameter_size;
    model.allocateParams();
    model.initializeWeights("xavier", 113);
    const size_t input_count =
        rank == 2 ? 21 : RuntimeConvolutionND::checkedGeometry(layer).input_size;
    const auto input = values(input_count);
    model.setVizTapsEnabled(true);
    model.setVizTapsLimits(16, 16);
    const auto output = model.forwardPass(input, false);
    const auto frames = model.consumeVizTaps();
    check(!frames.empty(), "native convolution has no Viz tip");
    const auto &snapshot = frames.front().spatial;
    verifySamples(snapshot, output);
    check(snapshot.spatial_rank == rank && snapshot.elements == output.size(),
          "native capture lost spatial rank or size");
    check(snapshot.axes.back() == "W" && snapshot.axes[snapshot.axes.size() - 2] == "H",
          "lost actual spatial axes");
    if (rank >= 3) {
        const auto expected = RuntimeConvolutionND::checkedGeometry(layer, input_count);
        check(snapshot.groups == 2 && snapshot.input_shape[1] == 4 && snapshot.shape[1] == 6,
              "grouped/channel metadata lost");
        for (int axis = 0; axis < rank; ++axis)
            check(snapshot.shape[size_t(axis) + 2] == size_t(expected.output[axis]) &&
                      snapshot.kernel[size_t(axis)] == expected.kernel[axis] &&
                      snapshot.stride[size_t(axis)] == expected.stride[axis] &&
                      snapshot.dilation[size_t(axis)] == expected.dilation[axis],
                  "ConvND anisotropic metadata changed");
        if (rank == 4)
            check(snapshot.axes[2] == "T" && buildLayerSpatialScene(snapshot).total_panels == 12,
                  "fourth dimension or channel/time facets were hidden");
    } else {
        check(snapshot.shape == std::vector<size_t>({1, 2, 3, 7}),
              "rectangular Conv2d feature map became a cube");
        check(buildLayerSpatialScene(snapshot).axis_names[2] == "C (logique)",
              "logical channels mislabelled as spatial depth");
    }
    auto malformed = layer;
    malformed.output_width = 1000;
    // Actual ConvND derives its output from checked kernel geometry. A forged
    // visualization-only width cannot replace that runtime evidence.
    if (rank >= 3)
        check(captureLayerSpatialGeometry(malformed, output, input_count).shape == snapshot.shape,
              "irrelevant stale width overrode checked ConvND dimensions");
    check(!captureLayerSpatialGeometry(layer, values(output.size() + 1), input_count).available,
          "mismatching output size was presented as calibrated");
}
void declaredAndLogicalAxes() {
    Layer reshape;
    reshape.type = "Reshape";
    reshape.type_enum = LayerType::Reshape;
    reshape.target_shape = {2, 3, 4};
    const auto data = values(24);
    const auto original = data;
    const auto volume = captureLayerSpatialGeometry(reshape, data);
    verifySamples(volume, data);
    check(volume.shape == std::vector<size_t>({2, 3, 4}) && volume.spatial_rank == 0,
          "declared generic dimensions relabelled as a convolution");
    Layer permute;
    permute.type = "Permute";
    permute.type_enum = LayerType::Permute;
    permute.shape = {2, 3, 4};
    permute.permute_dims = {2, 0, 1};
    const auto permuted = captureLayerSpatialGeometry(permute, data, data.size(), &volume);
    verifySamples(permuted, data);
    check(permuted.shape == std::vector<size_t>({4, 2, 3}) &&
              permuted.axes == std::vector<std::string>({"D2", "D0", "D1"}),
          "permuted axes not preserved");
    Layer relu;
    relu.type = "ReLU";
    relu.type_enum = LayerType::ReLU;
    const auto inherited = captureLayerSpatialGeometry(relu, data, data.size(), &permuted);
    verifySamples(inherited, data);
    check(inherited.shape == permuted.shape && inherited.axes == permuted.axes,
          "shape-preserving operation lost calibrated source axes");
    for (const auto type : {LayerType::Embedding, LayerType::MultiHeadAttention,
                            LayerType::CrossAttention, LayerType::SelfAttention}) {
        Layer sequence;
        sequence.type_enum = type;
        sequence.embed_dim = 4;
        sequence.seq_len = 6;
        const auto snapshot = captureLayerSpatialGeometry(sequence, data);
        verifySamples(snapshot, data);
        check(snapshot.shape == std::vector<size_t>({6, 4}) &&
                  snapshot.axes == std::vector<std::string>({"S", "E"}),
              "sequence/feature geometry unavailable");
    }
    Layer linear;
    linear.type_enum = LayerType::Linear;
    linear.in_features = 3;
    linear.out_features = 4;
    const auto matrix = captureLayerSpatialGeometry(linear, data);
    verifySamples(matrix, data);
    check(matrix.shape == std::vector<size_t>({6, 4}), "matrix output width lost");
    check(data == original, "spatial diagnostics mutated a tensor");
}
void missingMalformedAndBudgets() {
    Layer opaque;
    opaque.type = "Identity";
    opaque.type_enum = LayerType::Identity;
    check(!captureLayerSpatialGeometry(opaque, values(64)).available,
          "invented a cube from an opaque flat tensor");
    Layer invalid;
    invalid.type_enum = LayerType::Reshape;
    invalid.target_shape = {2, 3, 5};
    check(!captureLayerSpatialGeometry(invalid, values(24)).available,
          "incompatible shape accepted");
    invalid.target_shape = {-1, -1, 3};
    check(!captureLayerSpatialGeometry(invalid, values(24)).available,
          "ambiguous inferred dimensions accepted");
    invalid.target_shape = {-1, 3, 4};
    const auto inferred = captureLayerSpatialGeometry(invalid, values(24));
    check(inferred.available && inferred.shape == std::vector<size_t>({2, 3, 4}),
          "single exact inferred extent lost");
    Layer rectangle;
    rectangle.type_enum = LayerType::Conv2d;
    rectangle.in_channels = 1;
    rectangle.out_channels = 2;
    rectangle.input_height = 4;
    rectangle.input_width = 4;
    rectangle.kernel_h = 1;
    rectangle.kernel_w = 3;
    check(!captureLayerSpatialGeometry(rectangle, values(16), 16).available,
          "ambiguous rectangular legacy runtime geometry was claimed calibrated");
    Layer large;
    large.type_enum = LayerType::Reshape;
    large.target_shape = {2, 16, 8, 8, 8};
    auto data = values(16384);
    auto snapshot = captureLayerSpatialGeometry(large, data);
    verifySamples(snapshot, data);
    check(snapshot.samples.size() == layerSpatialSampleLimit && snapshot.sampled &&
              buildLayerSpatialScene(snapshot).panels.size() == 4,
          "multidimensional capture did not bound samples/facets");
    data.front() = std::numeric_limits<float>::quiet_NaN();
    data.back() = std::numeric_limits<float>::infinity();
    snapshot = captureLayerSpatialGeometry(large, data);
    verifySamples(snapshot, data);
    check(snapshot.nonfinite_samples == 2, "sampled nonfinite values not reported");
    auto damaged = snapshot;
    damaged.samples.front().coordinates[0] = 99;
    const auto filtered = buildLayerSpatialScene(damaged);
    check(filtered.points.size() + 1 == snapshot.samples.size(),
          "malformed sample coordinates entered the 3D scene");
    LayerSpatialSnapshot forged;
    forged.available = true;
    forged.elements = 1;
    forged.shape = {std::numeric_limits<size_t>::max(), 2};
    forged.axes = {"A", "B"};
    check(!buildLayerSpatialScene(forged).available, "overflowed shape entered the 3D scene");
}
}
int main() {
    try {
        actualConvolution(2);
        actualConvolution(3);
        actualConvolution(4);
        declaredAndLogicalAxes();
        missingMalformedAndBudgets();
        std::cout
            << "LAYER_SPATIAL_GEOMETRY_OK actual Conv2d/3d/4d outputs, anisotropic grouped geometry, exact samples and calibrated facets\n";
    } catch (const std::exception &error) {
        std::cerr << "LAYER_SPATIAL_GEOMETRY_FAILED: " << error.what() << '\n';
        return 1;
    }
}
