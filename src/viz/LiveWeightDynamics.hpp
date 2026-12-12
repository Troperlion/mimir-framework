#pragma once

#include "LatentSpaceProjection.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mimir::viz {

// This is a diagnostic embedding of sampled parameter profiles, not a spatial
// coordinate learned by the model. Raw graph anchors remain immutable. There
// is no simulation clock: equal measurements always yield equal targets.
struct LiveWeightDynamicsSignal {
    bool measured = false;
    bool from_layer = false;
    std::string scope = "none";
    size_t coefficient_count = 0, delta_count = 0;
    double mean_weight = 0., rms_weight = 0., mean_delta = 0., rms_delta = 0.;
};

struct LiveWeightDynamicsScene {
    std::vector<std::array<float, 3>> positions;
    std::vector<float> activity;
    std::vector<LiveWeightDynamicsSignal> signals;
    size_t layer_count = 0;
    bool available = false;
};

inline std::string liveWeightPointIdentity(const LatentSpacePoint &point) {
    // Array order, camera, values and capture revision are deliberately absent.
    return point.label + "\x1f" + std::to_string(point.layer) + ":" +
           std::to_string(point.neuron_node_index) + ":" + std::to_string(point.neuron_unit_index) +
           ":" +
           (point.live_weight_coefficient == std::numeric_limits<size_t>::max() ? "unit"
                                                                                : "coefficient");
}

namespace live_weight_dynamics_detail {
struct Accumulator {
    size_t count = 0, compared = 0;
    double sum = 0., squares = 0., delta_sum = 0., delta_squares = 0.;
    void add(const LiveWeightCoefficient &coefficient) {
        const double weight = coefficient.value;
        if (!std::isfinite(weight))
            return;
        ++count;
        sum += weight;
        squares += weight * weight;
        // A valid delta is the difference of two finite float parameters. An
        // imported corrupt double must not overflow RMS or move the scene.
        if (coefficient.has_delta && std::isfinite(coefficient.delta) &&
            std::abs(coefficient.delta) <= 2. * double(std::numeric_limits<float>::max())) {
            ++compared;
            delta_sum += coefficient.delta;
            delta_squares += coefficient.delta * coefficient.delta;
        }
    }
    LiveWeightDynamicsSignal signal() const {
        LiveWeightDynamicsSignal result;
        result.measured = count != 0;
        result.coefficient_count = count;
        result.delta_count = compared;
        if (count) {
            result.mean_weight = sum / double(count);
            result.rms_weight = std::sqrt(squares / double(count));
        }
        if (compared) {
            result.mean_delta = delta_sum / double(compared);
            result.rms_delta = std::sqrt(delta_squares / double(compared));
        }
        return result;
    }
};
struct LayerProfile {
    Accumulator weights;
    std::array<double, 3> center{{0., 0., 0.}};
    std::array<double, 3> glyph_center{{0., 0., 0.}};
    size_t units = 0;
    size_t glyphs = 0;
};
inline float finiteCoordinate(float value) { return std::isfinite(value) ? value : 0.f; }
inline double signedProfile(const LiveWeightDynamicsSignal &signal) {
    return signal.mean_weight / (.05 + signal.rms_weight);
}
inline double amplitude(const LiveWeightDynamicsSignal &signal) {
    // A fixed absolute scale keeps uniform parameter growth visible. Per-frame
    // normalization of all weights would otherwise hide that real change.
    return (2. / 3.14159265358979323846) * std::atan(signal.rms_weight / .1);
}
} // namespace live_weight_dynamics_detail

inline LiveWeightDynamicsScene
buildLiveWeightDynamicsScene(const LatentSpaceProjection &projection) {
    using namespace live_weight_dynamics_detail;
    LiveWeightDynamicsScene result;
    const size_t count = projection.points.size();
    result.positions.reserve(count);
    result.activity.assign(count, 0.f);
    result.signals.resize(count);
    for (const auto &point : projection.points)
        result.positions.push_back(
            {{finiteCoordinate(point.position[0]), finiteCoordinate(point.position[1]),
              finiteCoordinate(point.position[2])}});
    if (!projection.live_weight_mode || !count)
        return result;

    std::vector<Accumulator> profiles(count);
    std::map<size_t, LayerProfile> layers;
    for (size_t i = 0; i < count; ++i) {
        const auto &point = projection.points[i];
        auto &layer = layers[point.neuron_node_index];
        if (point.live_weight_coefficient != std::numeric_limits<size_t>::max()) {
            for (size_t axis = 0; axis < 3; ++axis)
                layer.glyph_center[axis] += result.positions[i][axis];
            ++layer.glyphs;
            continue;
        }
        for (size_t axis = 0; axis < 3; ++axis)
            layer.center[axis] += result.positions[i][axis];
        ++layer.units;
    }
    // Each scalar contributes at most once to a point/layer even if a malformed
    // imported capture repeats its mapping. Unverified packed storage is never
    // turned into a new connection.
    std::set<std::pair<size_t, size_t>> point_samples, layer_samples;
    auto add = [&](size_t point, size_t coefficient) {
        if (point >= count || coefficient >= projection.live_weight_coefficients.size())
            return;
        const auto &value = projection.live_weight_coefficients[coefficient];
        if (!std::isfinite(value.value))
            return;
        if (point_samples.emplace(point, coefficient).second)
            profiles[point].add(value);
        const size_t node = projection.points[point].neuron_node_index;
        if (layer_samples.emplace(node, coefficient).second)
            layers[node].weights.add(value);
    };
    struct Connection {
        size_t source, target;
        double strength;
    };
    std::vector<Connection> connections;
    std::set<std::array<size_t, 3>> verified_connections;
    for (const auto &link : projection.live_weight_links) {
        if (link.source >= count || link.target >= count ||
            link.coefficient_index >= projection.live_weight_coefficients.size())
            continue;
        const auto &coefficient = projection.live_weight_coefficients[link.coefficient_index];
        if (!coefficient.mapped || coefficient.is_bias || !std::isfinite(coefficient.value))
            continue;
        add(link.source, link.coefficient_index);
        add(link.target, link.coefficient_index);
        if (verified_connections
                .insert(std::array<size_t, 3>{{link.source, link.target, link.coefficient_index}})
                .second) {
            const double magnitude = std::abs(double(coefficient.value));
            connections.push_back({link.source, link.target, magnitude / (.05 + magnitude)});
        }
    }
    for (size_t i = 0; i < count; ++i) {
        const size_t coefficient = projection.points[i].live_weight_coefficient;
        if (coefficient < projection.live_weight_coefficients.size())
            add(i, coefficient);
    }
    // Glyph-only layers keep their own finite anchor if no topology unit was
    // captured. Missing measurements never receive a synthetic state.
    double delta_scale = 1e-8;
    for (const auto &profile : profiles) {
        const auto signal = profile.signal();
        delta_scale = std::max(delta_scale, signal.rms_delta);
    }
    for (auto &entry : layers) {
        auto &layer = entry.second;
        if (layer.units)
            for (auto &coordinate : layer.center)
                coordinate /= double(layer.units);
        else if (layer.glyphs)
            for (size_t axis = 0; axis < 3; ++axis)
                layer.center[axis] = layer.glyph_center[axis] / double(layer.glyphs);
        result.layer_count += layer.weights.count != 0;
    }
    result.available = result.layer_count != 0;
    if (!result.available)
        return result;

    for (size_t i = 0; i < count; ++i) {
        const auto &point = projection.points[i];
        const auto &layer = layers.at(point.neuron_node_index);
        const auto group = layer.weights.signal();
        auto signal = profiles[i].signal();
        if (signal.measured)
            signal.scope =
                point.live_weight_coefficient < projection.live_weight_coefficients.size()
                    ? "coefficient"
                    : "incident_coefficients";
        else if (group.measured) {
            signal = group;
            signal.from_layer = true;
            signal.scope = "layer_aggregate";
        }
        result.signals[i] = signal;
        if (!signal.measured)
            continue;
        const double delta = std::clamp(signal.mean_delta / delta_scale, -1., 1.);
        const double change = std::clamp(signal.rms_delta / delta_scale, 0., 1.);
        const double group_change = std::clamp(group.rms_delta / delta_scale, 0., 1.);
        result.activity[i] = float(change);
        const double spread = .65 + .8 * amplitude(group) + .25 * group_change;
        const double center_y = layer.center[1] * .65 + .5 * signedProfile(group);
        const double center_z = layer.center[2] * .65 + .55 * amplitude(group);
        const double y = center_y + (result.positions[i][1] - layer.center[1]) * spread +
                         .65 * (signedProfile(signal) - signedProfile(group)) + .3 * delta;
        const double z = center_z + (result.positions[i][2] - layer.center[2]) * spread +
                         .4 * (amplitude(signal) - amplitude(group)) + .45 * change;
        result.positions[i][1] = float(std::clamp(y, -4., 4.));
        result.positions[i][2] = float(std::clamp(z, -4., 4.));
    }
    const auto anchors = result.positions;
    // Bounded relaxation of only measured, verified links exposes stronger
    // couplings within the two metric axes. X remains the exact graph depth.
    // Fixed iterations make targets independent of frame rate and wall time.
    std::vector<std::array<double, 3>> sums(count);
    for (unsigned iteration = 0; iteration < 8; ++iteration) {
        std::fill(sums.begin(), sums.end(), std::array<double, 3>{{0., 0., 0.}});
        for (const auto &link : connections) {
            if (link.source == link.target || link.strength == 0.)
                continue;
            for (size_t axis = 1; axis < 3; ++axis) {
                sums[link.source][axis - 1] += link.strength * result.positions[link.target][axis];
                sums[link.target][axis - 1] += link.strength * result.positions[link.source][axis];
            }
            sums[link.source][2] += link.strength;
            sums[link.target][2] += link.strength;
        }
        for (size_t i = 0; i < count; ++i)
            if (sums[i][2] > 0.)
                for (size_t axis = 1; axis < 3; ++axis)
                    result.positions[i][axis] =
                        float(.88 * anchors[i][axis] + .12 * sums[i][axis - 1] / sums[i][2]);
    }
    return result;
}
} // namespace mimir::viz
