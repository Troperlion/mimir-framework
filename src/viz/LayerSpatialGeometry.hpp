#pragma once

#include "../Layers.hpp"
#include "../runtimes/ConvolutionND.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace mimir::viz {
inline constexpr size_t layerSpatialSampleLimit = 512;
inline constexpr size_t layerSpatialPanelLimit = 4;

struct LayerSpatialSample {
    size_t index = 0;
    std::vector<size_t> coordinates;
    float value = 0.f;
};
struct LayerSpatialSnapshot {
    bool available = false;
    std::string reason, layer_type, layout, source;
    std::vector<size_t> shape;
    std::vector<std::string> axes;
    std::vector<int> input_shape, kernel, stride, padding, dilation;
    int groups = 1, spatial_rank = 0;
    size_t elements = 0, nonfinite_samples = 0;
    bool sampled = false;
    std::vector<LayerSpatialSample> samples;
};
struct LayerSpatialPanel {
    std::array<float, 3> minimum{{0.f, 0.f, 0.f}}, maximum{{0.f, 0.f, 0.f}};
    std::string label;
    std::vector<size_t> fixed_coordinates;
};
struct LayerSpatialPoint {
    std::array<float, 3> position{{0.f, 0.f, 0.f}};
    size_t sample_index = 0, panel_index = 0;
};
struct LayerSpatialScene {
    bool available = false;
    std::array<std::string, 3> axis_names{{"X", "Y", "Z"}};
    std::array<size_t, 3> axis_extents{{1, 1, 1}};
    size_t total_panels = 0;
    bool sampled = false;
    std::string reason;
    std::vector<LayerSpatialPanel> panels;
    std::vector<LayerSpatialPoint> points;
};

namespace layer_spatial_detail {
inline constexpr size_t noAxis = std::numeric_limits<size_t>::max();
inline size_t product(const std::vector<size_t> &shape) {
    if (shape.empty() || shape.size() > 8)
        return 0;
    size_t count = 1;
    for (size_t dimension : shape) {
        if (!dimension || count > std::numeric_limits<size_t>::max() / dimension)
            return 0;
        count *= dimension;
    }
    return count;
}
inline size_t sampleIndex(size_t extent, size_t count, size_t ordinal) {
    if (extent <= 1 || count <= 1)
        return 0;
    const size_t denominator = count - 1, span = extent - 1;
    return ordinal * (span / denominator) + ordinal * (span % denominator) / denominator;
}
inline std::vector<size_t> coordinates(size_t index, const std::vector<size_t> &shape) {
    std::vector<size_t> result(shape.size());
    for (size_t i = shape.size(); i-- > 0;) {
        result[i] = index % shape[i];
        index /= shape[i];
    }
    return result;
}
inline bool declaredShape(const std::vector<int> &declared, size_t elements,
                          std::vector<size_t> &result) {
    if (declared.empty() || declared.size() > 8)
        return false;
    result.clear();
    size_t unknown = noAxis, known = 1;
    for (int extent : declared) {
        if (extent == -1 && unknown == noAxis) {
            unknown = result.size();
            result.push_back(1);
            continue;
        }
        if (extent <= 0 || known > std::numeric_limits<size_t>::max() / size_t(extent))
            return false;
        known *= size_t(extent);
        result.push_back(size_t(extent));
    }
    if (unknown != noAxis) {
        if (!known || elements % known || elements / known == 0)
            return false;
        result[unknown] = elements / known;
    }
    return product(result) == elements;
}
inline std::vector<std::string> genericAxes(size_t rank) {
    std::vector<std::string> axes;
    for (size_t i = 0; i < rank; ++i)
        axes.push_back("D" + std::to_string(i));
    return axes;
}
struct Domain {
    std::array<size_t, 3> axis{{noAxis, noAxis, noAxis}};
    std::vector<size_t> facets, facet_shape;
    std::array<size_t, 3> extents{{1, 1, 1}};
    size_t volume = 1, total_panels = 1;
};
inline Domain domain(const LayerSpatialSnapshot &snapshot) {
    Domain result;
    const size_t rank = snapshot.shape.size();
    if (snapshot.spatial_rank > 0 && rank >= size_t(snapshot.spatial_rank + 2)) {
        result.axis[0] = rank - 1;
        if (snapshot.spatial_rank >= 2)
            result.axis[1] = rank - 2;
        // Channels are explicitly a logical stack for 1D/2D. Volume depth is
        // the true third spatial dimension for 3D/4D convolutions.
        result.axis[2] = snapshot.spatial_rank <= 2 ? 1 : rank - 3;
    } else {
        if (rank)
            result.axis[0] = rank - 1;
        if (rank >= 2)
            result.axis[1] = rank - 2;
        if (rank >= 3)
            result.axis[2] = rank - 3;
    }
    for (size_t axis = 0; axis < 3; ++axis)
        if (result.axis[axis] != noAxis)
            result.extents[axis] = snapshot.shape[result.axis[axis]];
    result.volume = result.extents[0] * result.extents[1] * result.extents[2];
    for (size_t i = 0; i < rank; ++i) {
        if (std::find(result.axis.begin(), result.axis.end(), i) != result.axis.end())
            continue;
        result.facets.push_back(i);
        result.facet_shape.push_back(snapshot.shape[i]);
        result.total_panels *= snapshot.shape[i];
    }
    return result;
}
inline std::vector<size_t> panelCoordinates(const Domain &domain, size_t ordinal) {
    return domain.facet_shape.empty() ? std::vector<size_t>{}
                                      : coordinates(ordinal, domain.facet_shape);
}
inline void sample(LayerSpatialSnapshot &snapshot, const std::vector<float> &values, size_t limit) {
    const auto geometry = domain(snapshot);
    const size_t panels = std::min(geometry.total_panels, layerSpatialPanelLimit);
    limit = std::min(limit, layerSpatialSampleLimit);
    for (size_t panel = 0; panel < panels; ++panel) {
        const auto fixed =
            panelCoordinates(geometry, sampleIndex(geometry.total_panels, panels, panel));
        const size_t quota = limit / panels + (panel < limit % panels ? 1 : 0);
        const size_t count = std::min(geometry.volume, quota);
        for (size_t i = 0; i < count; ++i) {
            const auto dynamic =
                coordinates(sampleIndex(geometry.volume, count, i),
                            {geometry.extents[2], geometry.extents[1], geometry.extents[0]});
            std::vector<size_t> coordinate(snapshot.shape.size(), 0);
            for (size_t axis = 0; axis < 3; ++axis)
                if (geometry.axis[axis] != noAxis)
                    coordinate[geometry.axis[axis]] = dynamic[2 - axis];
            for (size_t f = 0; f < geometry.facets.size(); ++f)
                coordinate[geometry.facets[f]] = fixed[f];
            size_t index = 0;
            for (size_t axis = 0; axis < coordinate.size(); ++axis)
                index = index * snapshot.shape[axis] + coordinate[axis];
            if (index >= values.size())
                continue;
            if (!std::isfinite(values[index])) {
                ++snapshot.nonfinite_samples;
                continue;
            }
            snapshot.samples.push_back({index, std::move(coordinate), values[index]});
        }
    }
    snapshot.sampled = snapshot.samples.size() < snapshot.elements;
}
inline bool keepsShape(LayerType type) {
    switch (type) {
    case LayerType::Identity:
    case LayerType::ReLU:
    case LayerType::LeakyReLU:
    case LayerType::GELU:
    case LayerType::SiLU:
    case LayerType::Tanh:
    case LayerType::Sigmoid:
    case LayerType::Softmax:
    case LayerType::LogSoftmax:
    case LayerType::Softplus:
    case LayerType::Mish:
    case LayerType::HardSigmoid:
    case LayerType::HardSwish:
    case LayerType::SquaredReLU:
    case LayerType::Square:
    case LayerType::SqrtAbs:
    case LayerType::Exp:
    case LayerType::LogAbs:
    case LayerType::Abs:
    case LayerType::ReciprocalNoNan:
    case LayerType::Sign:
    case LayerType::Sin:
    case LayerType::Cos:
    case LayerType::BatchNorm1d:
    case LayerType::BatchNorm2d:
    case LayerType::InstanceNorm2d:
    case LayerType::GroupNorm:
    case LayerType::LayerNorm:
    case LayerType::RMSNorm:
    case LayerType::Dropout:
    case LayerType::Dropout2d:
    case LayerType::AlphaDropout:
    case LayerType::Add:
    case LayerType::Subtract:
    case LayerType::Multiply:
    case LayerType::Divide:
    case LayerType::Maximum:
    case LayerType::Minimum:
    case LayerType::Reparameterize:
        return true;
    default:
        return false;
    }
}
} // namespace layer_spatial_detail

// Called directly after this layer's completed forward, while its output is
// resident. No tensor reload, parameter scan, or additional inference is done.
inline LayerSpatialSnapshot captureLayerSpatialGeometry(const Layer &layer,
                                                        const std::vector<float> &output,
                                                        size_t input_elements = 0,
                                                        const LayerSpatialSnapshot *input = nullptr,
                                                        size_t limit = layerSpatialSampleLimit) {
    using namespace layer_spatial_detail;
    LayerSpatialSnapshot result;
    result.layer_type =
        layer.type.empty() ? LayerRegistry::type_to_string(layer.type_enum) : layer.type;
    result.elements = output.size();
    result.reason = "Dimensions de sortie non déclarées ou non vérifiées";
    if (output.empty()) {
        result.reason = "Sortie vide";
        return result;
    }
    try {
        if (layer.type_enum == LayerType::Conv3d || layer.type_enum == LayerType::Conv4d) {
            const auto geometry = RuntimeConvolutionND::checkedGeometry(layer, input_elements);
            if (geometry.output_size != output.size()) {
                result.reason = "Shape ConvND incompatible avec la sortie réelle";
                return result;
            }
            result.shape = {size_t(geometry.batch), size_t(geometry.out_channels)};
            result.input_shape = {geometry.batch, geometry.in_channels};
            result.axes = {"N", "C"};
            const std::vector<std::string> axes =
                geometry.rank == 3 ? std::vector<std::string>{"D", "H", "W"}
                                   : std::vector<std::string>{"T", "D", "H", "W"};
            for (int i = 0; i < geometry.rank; ++i) {
                result.shape.push_back(size_t(geometry.output[i]));
                result.axes.push_back(axes[size_t(i)]);
                result.input_shape.push_back(geometry.input[i]);
                result.kernel.push_back(geometry.kernel[i]);
                result.stride.push_back(geometry.stride[i]);
                result.padding.push_back(geometry.padding[i]);
                result.dilation.push_back(geometry.dilation[i]);
            }
            result.groups = geometry.groups;
            result.spatial_rank = geometry.rank;
            result.layout = geometry.rank == 3 ? "NCDHW" : "NCTDHW";
            result.source = "Géométrie ConvND vérifiée par le runtime";
        } else if (layer.type_enum == LayerType::Conv2d ||
                   layer.type_enum == LayerType::ConvTranspose2d ||
                   layer.type_enum == LayerType::DepthwiseConv2d ||
                   layer.type_enum == LayerType::Conv1d) {
            const bool one = layer.type_enum == LayerType::Conv1d;
            const bool transpose = layer.type_enum == LayerType::ConvTranspose2d;
            const bool depthwise = layer.type_enum == LayerType::DepthwiseConv2d;
            const int channels = depthwise ? layer.in_channels : layer.out_channels;
            const int height = one ? 1 : layer.input_height;
            int width = layer.input_width > 0 ? layer.input_width : (one ? layer.seq_len : 0);
            if (one && input_elements && layer.in_channels > 0 &&
                input_elements % size_t(layer.in_channels) == 0 &&
                input_elements / size_t(layer.in_channels) <=
                    size_t(std::numeric_limits<int>::max()))
                width = int(input_elements / size_t(layer.in_channels));
            if (layer.in_channels <= 0 || channels <= 0 || height <= 0 || width <= 0)
                return result;
            const size_t declared_input =
                product({size_t(layer.in_channels), size_t(height), size_t(width)});
            if (!declared_input)
                return result;
            if (input_elements && input_elements != declared_input) {
                result.reason = "Dimensions d'entrée non conformes au tenseur réel";
                return result;
            }
            // Legacy 1D/depthwise kernels use explicit H fields (or their
            // documented defaults); ordinary 2D/deconv kernels use one square
            // kernel and isotropic stride/padding. A rectangular declaration
            // must not be accepted merely because its flattened product fits.
            const bool legacy = one || depthwise;
            const int actual_kernel =
                legacy ? (layer.kernel_h > 0 ? layer.kernel_h : 3) : layer.get_kernel_h();
            const int actual_stride =
                legacy ? (layer.stride_h > 0 ? layer.stride_h : 1) : layer.get_stride_h();
            const int actual_padding =
                legacy ? (layer.pad_h >= 0 ? layer.pad_h : 0) : layer.get_pad_h();
            const int actual_dilation =
                (one || depthwise || transpose)
                    ? 1
                    : (layer.dilation_h != 1 ? layer.dilation_h : layer.dilation);
            const int declared_dilation_w =
                layer.dilation_w != 1 ? layer.dilation_w : layer.dilation;
            const bool mismatch =
                (layer.kernel_size > 0 && layer.kernel_h <= 0 &&
                 layer.kernel_size != actual_kernel) ||
                (layer.kernel_w > 0 && layer.kernel_w != actual_kernel) ||
                (layer.stride_w != 1 && layer.stride_w != actual_stride) ||
                (layer.pad_w != 0 && layer.pad_w != actual_padding) ||
                (legacy && layer.stride != 1 && layer.stride != actual_stride) ||
                (legacy && layer.padding != 0 && layer.padding != actual_padding) ||
                (!legacy && layer.get_kernel_w() != actual_kernel) ||
                (!legacy && layer.get_stride_w() != actual_stride) ||
                (!legacy && layer.get_pad_w() != actual_padding) ||
                (declared_dilation_w != actual_dilation) ||
                ((one || depthwise || transpose) &&
                 (layer.dilation != 1 || layer.dilation_h != 1)) ||
                (!depthwise && layer.groups != 1) ||
                (depthwise && layer.groups != 1 && layer.groups != layer.in_channels);
            if (mismatch) {
                result.reason = "Paramètres spatiaux ambigus pour le contrat effectif du runtime";
                return result;
            }
            const int kh = one ? 1 : actual_kernel, kw = actual_kernel;
            const int sh = one ? 1 : actual_stride, sw = actual_stride;
            const int ph = one ? 0 : actual_padding, pw = actual_padding;
            const int dh = one ? 1 : actual_dilation, dw = actual_dilation;
            if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || dh <= 0 || dw <= 0)
                return result;
            auto extent = [&](int size, int kernel, int stride, int padding,
                              int dilation) -> int64_t {
                if (transpose)
                    return (int64_t(size) - 1) * stride - 2LL * padding + kernel;
                const int64_t numerator =
                    int64_t(size) + 2LL * padding - int64_t(dilation) * (kernel - 1) - 1;
                return numerator < 0 ? -1 : numerator / stride + 1;
            };
            const int64_t out_h = extent(height, kh, sh, ph, dh),
                          out_w = extent(width, kw, sw, pw, dw);
            if (out_h <= 0 || out_w <= 0 || out_h > std::numeric_limits<int>::max() ||
                out_w > std::numeric_limits<int>::max())
                return result;
            result.shape =
                one ? std::vector<size_t>{1, size_t(channels), size_t(out_w)}
                    : std::vector<size_t>{1, size_t(channels), size_t(out_h), size_t(out_w)};
            if (product(result.shape) != output.size()) {
                result.shape.clear();
                result.reason = "Shape convolution incompatible avec la sortie réelle";
                return result;
            }
            result.axes = one ? std::vector<std::string>{"N", "C", "W"}
                              : std::vector<std::string>{"N", "C", "H", "W"};
            result.input_shape = one ? std::vector<int>{1, layer.in_channels, width}
                                     : std::vector<int>{1, layer.in_channels, height, width};
            result.kernel = one ? std::vector<int>{kw} : std::vector<int>{kh, kw};
            result.stride = one ? std::vector<int>{sw} : std::vector<int>{sh, sw};
            result.padding = one ? std::vector<int>{pw} : std::vector<int>{ph, pw};
            result.dilation = one ? std::vector<int>{dw} : std::vector<int>{dh, dw};
            result.spatial_rank = one ? 1 : 2;
            result.groups = layer.type_enum == LayerType::DepthwiseConv2d
                                ? layer.in_channels
                                : std::max(1, layer.groups);
            result.layout = one ? "NCW" : "NCHW";
            result.source = "Dimensions déclarées et taille de sortie vérifiées";
        } else if (layer.type_enum == LayerType::Permute) {
            std::vector<size_t> original;
            if (!declaredShape(layer.shape, output.size(), original) ||
                layer.permute_dims.size() != original.size())
                return result;
            std::vector<bool> used(original.size(), false);
            for (int axis : layer.permute_dims) {
                if (axis < 0 || size_t(axis) >= original.size() || used[size_t(axis)])
                    return result;
                used[size_t(axis)] = true;
                result.shape.push_back(original[size_t(axis)]);
                result.axes.push_back(input && input->available && input->shape == original
                                          ? input->axes[size_t(axis)]
                                          : "D" + std::to_string(axis));
            }
            result.layout = "axes permutés";
            result.source = "Permutation déclarée et taille réelle vérifiées";
        } else if (layer.type_enum == LayerType::Reshape || layer.type_enum == LayerType::View) {
            if (!declaredShape(layer.target_shape.empty() ? layer.shape : layer.target_shape,
                               output.size(), result.shape))
                return result;
            result.axes = genericAxes(result.shape.size());
            result.layout = "row-major";
            result.source = "Shape cible déclarée et taille réelle vérifiées";
        } else if (layer.type_enum == LayerType::Transpose) {
            if (layer.in_features <= 0 || layer.out_features <= 0)
                return result;
            result.shape = {size_t(layer.out_features), size_t(layer.in_features)};
            result.axes = {"F", "V"};
            result.layout = "matrice transposée";
            result.source = "Axes de transpose vérifiés";
        } else if (layer.type_enum == LayerType::Constant && layer.seq_len > 0 &&
                   layer.embed_dim > 0 &&
                   product({size_t(layer.seq_len), size_t(layer.embed_dim)}) == output.size()) {
            result.shape = {size_t(layer.seq_len), size_t(layer.embed_dim)};
            result.axes = {"S", "E"};
            result.layout = "requêtes × composantes";
            result.source = "Axes du paramètre constant déclarés et taille réelle vérifiée";
        } else if (layer.type_enum == LayerType::Embedding ||
                   layer.type_enum == LayerType::MultiHeadAttention ||
                   layer.type_enum == LayerType::SelfAttention ||
                   layer.type_enum == LayerType::CrossAttention ||
                   layer.type_enum == LayerType::CausalDepthwiseConv1d ||
                   layer.type_enum == LayerType::Linear) {
            const int width = layer.type_enum == LayerType::Linear ? layer.out_features
                              : layer.type_enum == LayerType::CausalDepthwiseConv1d
                                  ? layer.in_features
                                  : layer.embed_dim;
            if (width <= 0 || output.size() % size_t(width))
                return result;
            const size_t rows = output.size() / size_t(width);
            result.shape = {rows, size_t(width)};
            result.axes = {"S", "E"};
            result.layout = "séquence × composantes";
            result.source = "Largeur de sortie déclarée et nombre de composantes vérifiés";
        } else if (input && input->available && input->elements == output.size() &&
                   keepsShape(layer.type_enum)) {
            result.shape = input->shape;
            result.axes = input->axes;
            result.layout = input->layout;
            result.spatial_rank = input->spatial_rank;
            result.source = "Axes vérifiés conservés par l'opération";
        } else if (declaredShape(layer.target_shape.empty() ? layer.shape : layer.target_shape,
                                 output.size(), result.shape)) {
            result.axes = genericAxes(result.shape.size());
            result.layout = "axes déclarés";
            result.source = "Shape déclarée concordant avec la sortie réelle";
        } else
            return result;
        if (product(result.shape) != output.size() || result.axes.size() != result.shape.size()) {
            result.shape.clear();
            result.axes.clear();
            result.reason = "Dimensions incohérentes avec la sortie réelle";
            return result;
        }
        result.available = true;
        result.reason.clear();
        sample(result, output, limit);
    } catch (const std::exception &) {
        result.available = false;
        result.reason = "Géométrie non vérifiée pour ce passage";
        result.samples.clear();
    }
    return result;
}

inline LayerSpatialScene buildLayerSpatialScene(const LayerSpatialSnapshot &snapshot) {
    using namespace layer_spatial_detail;
    LayerSpatialScene result;
    result.reason = snapshot.reason;
    if (!snapshot.available || product(snapshot.shape) != snapshot.elements ||
        snapshot.axes.size() != snapshot.shape.size())
        return result;
    const auto geometry = domain(snapshot);
    result.available = true;
    result.axis_extents = geometry.extents;
    result.total_panels = geometry.total_panels;
    const size_t count = std::min(geometry.total_panels, layerSpatialPanelLimit);
    result.sampled = snapshot.sampled || count < geometry.total_panels;
    for (size_t axis = 0; axis < 3; ++axis) {
        result.axis_names[axis] =
            geometry.axis[axis] == noAxis ? "1" : snapshot.axes[geometry.axis[axis]];
        if (snapshot.spatial_rank > 0 && snapshot.spatial_rank <= 2 && axis == 2)
            result.axis_names[axis] += " (logique)";
    }
    const double scale =
        double(*std::max_element(geometry.extents.begin(), geometry.extents.end()));
    for (size_t panel = 0; panel < count; ++panel) {
        LayerSpatialPanel box;
        box.fixed_coordinates =
            panelCoordinates(geometry, sampleIndex(geometry.total_panels, count, panel));
        const float center_x = count == 1 ? 0.f : (float(panel % 2) - .5f) * 1.35f;
        const float center_y = count <= 2 ? 0.f : (.5f - float(panel / 2)) * 1.35f;
        const std::array<float, 3> center{{center_x, center_y, 0.f}};
        for (size_t axis = 0; axis < 3; ++axis) {
            const float half = float(double(geometry.extents[axis]) / scale * .5);
            box.minimum[axis] = center[axis] - half;
            box.maximum[axis] = center[axis] + half;
        }
        std::ostringstream label;
        for (size_t i = 0; i < geometry.facets.size(); ++i) {
            if (i)
                label << " · ";
            label << snapshot.axes[geometry.facets[i]] << '=' << box.fixed_coordinates[i];
        }
        if (geometry.facets.empty())
            label << "Tenseur";
        box.label = label.str();
        result.panels.push_back(std::move(box));
    }
    for (size_t i = 0; i < snapshot.samples.size(); ++i) {
        const auto &sample = snapshot.samples[i];
        if (sample.index >= snapshot.elements ||
            sample.coordinates.size() != snapshot.shape.size() || !std::isfinite(sample.value))
            continue;
        if (coordinates(sample.index, snapshot.shape) != sample.coordinates)
            continue;
        for (size_t panel = 0; panel < result.panels.size(); ++panel) {
            const auto &box = result.panels[panel];
            bool matches = true;
            for (size_t f = 0; f < geometry.facets.size(); ++f)
                matches &= sample.coordinates[geometry.facets[f]] == box.fixed_coordinates[f];
            if (!matches)
                continue;
            LayerSpatialPoint point;
            point.sample_index = i;
            point.panel_index = panel;
            for (size_t axis = 0; axis < 3; ++axis) {
                const double center = (double(box.minimum[axis]) + box.maximum[axis]) * .5;
                const double cell = geometry.axis[axis] == noAxis
                                        ? 0.
                                        : double(sample.coordinates[geometry.axis[axis]]) + .5 -
                                              double(geometry.extents[axis]) * .5;
                point.position[axis] = float(center + cell / scale);
            }
            result.points.push_back(point);
            break;
        }
    }
    return result;
}
} // namespace mimir::viz
