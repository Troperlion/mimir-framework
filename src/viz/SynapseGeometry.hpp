#pragma once

#include "LiveWeightDynamics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace mimir::viz {

// A glyph identifies one captured coefficient on its verified graph edge.
// Its position is a display coordinate, never a physical synapse location.
// Parallel kernel taps retain their actual tensor coordinates and occupy
// separate, identity-ordered positions along the same verified connection.
struct SynapseMarker {
    std::array<float, 3> position{{0.f, 0.f, 0.f}};
    float along = .5f;
    size_t source = 0, target = 0, coefficient_index = 0;
    size_t parameter_index = 0, lane_index = 0, lane_count = 1;
    std::string key, label;
    float value = 0.f;
    double delta = 0.;
    bool has_delta = false;
    std::vector<size_t> kernel_shape, kernel_coordinate;
};

struct SynapseScene {
    std::vector<SynapseMarker> markers;
    bool available = false;
    size_t skipped_invalid = 0;
    size_t omitted_links = 0;
    static constexpr size_t limit = liveWeightCoefficientLimit;
};

inline SynapseScene
buildSynapseScene(const LatentSpaceProjection &projection,
                  const std::vector<std::array<float, 3>> &displayed_positions) {
    SynapseScene result;
    if (!projection.live_weight_mode || displayed_positions.size() != projection.points.size())
        return result;
    const auto finite = [](const auto &position) {
        return std::all_of(position.begin(), position.end(),
                           [](float value) { return std::isfinite(value); });
    };
    using Edge = std::pair<std::string, std::string>;
    std::map<Edge, std::vector<size_t>> groups;
    std::set<std::tuple<size_t, size_t, size_t>> seen;
    const size_t links = std::min(projection.live_weight_links.size(), SynapseScene::limit);
    result.omitted_links = projection.live_weight_links.size() - links;
    for (size_t index = 0; index < links; ++index) {
        const auto &edge = projection.live_weight_links[index];
        if (edge.source >= projection.points.size() || edge.target >= projection.points.size() ||
            edge.coefficient_index >= projection.live_weight_coefficients.size() ||
            !finite(displayed_positions[edge.source]) ||
            !finite(displayed_positions[edge.target])) {
            ++result.skipped_invalid;
            continue;
        }
        const auto &coefficient = projection.live_weight_coefficients[edge.coefficient_index];
        if (!coefficient.mapped || coefficient.is_bias || !std::isfinite(coefficient.value)) {
            ++result.skipped_invalid;
            continue;
        }
        if (!seen.emplace(edge.source, edge.target, edge.coefficient_index).second)
            continue;
        groups[{liveWeightPointIdentity(projection.points[edge.source]),
                liveWeightPointIdentity(projection.points[edge.target])}]
            .push_back(index);
    }
    for (auto &entry : groups) {
        auto &edges = entry.second;
        std::sort(edges.begin(), edges.end(), [&](size_t first, size_t second) {
            const auto &a = projection.live_weight_coefficients[projection.live_weight_links[first]
                                                                    .coefficient_index];
            const auto &b = projection.live_weight_coefficients[projection.live_weight_links[second]
                                                                    .coefficient_index];
            return std::tie(a.key, a.parameter_index, a.label) <
                   std::tie(b.key, b.parameter_index, b.label);
        });
        for (size_t lane = 0; lane < edges.size() && result.markers.size() < SynapseScene::limit;
             ++lane) {
            const auto &edge = projection.live_weight_links[edges[lane]];
            const auto &coefficient = projection.live_weight_coefficients[edge.coefficient_index];
            SynapseMarker marker;
            marker.source = edge.source;
            marker.target = edge.target;
            marker.coefficient_index = edge.coefficient_index;
            marker.key = coefficient.key;
            marker.label = coefficient.label;
            marker.parameter_index = coefficient.parameter_index;
            marker.value = coefficient.value;
            marker.has_delta = coefficient.has_delta && std::isfinite(coefficient.delta);
            marker.delta = marker.has_delta ? coefficient.delta : 0.;
            marker.lane_index = lane;
            marker.lane_count = edges.size();
            marker.along = edges.size() == 1
                               ? .5f
                               : .3f + .4f * float(double(lane) / double(edges.size() - 1));
            bool kernel_known =
                !coefficient.kernel_shape.empty() && coefficient.kernel_shape.size() <= 4 &&
                coefficient.kernel_coordinate.size() == coefficient.kernel_shape.size();
            for (size_t axis = 0; kernel_known && axis < coefficient.kernel_shape.size(); ++axis)
                kernel_known = coefficient.kernel_shape[axis] > 0 &&
                               coefficient.kernel_coordinate[axis] < coefficient.kernel_shape[axis];
            if (kernel_known) {
                marker.kernel_shape = coefficient.kernel_shape;
                marker.kernel_coordinate = coefficient.kernel_coordinate;
            }
            for (size_t axis = 0; axis < 3; ++axis)
                marker.position[axis] = float(
                    (1. - double(marker.along)) * double(displayed_positions[edge.source][axis]) +
                    double(marker.along) * double(displayed_positions[edge.target][axis]));
            result.markers.push_back(std::move(marker));
        }
    }
    result.available = !result.markers.empty();
    return result;
}
} // namespace mimir::viz
