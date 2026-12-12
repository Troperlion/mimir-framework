#include "viz/LiveWeightDynamics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mimir::viz;

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

LatentSpaceProjection fixture() {
    LatentSpaceProjection p;
    p.live_weight_mode = true;
    p.live_weight_baseline_available = true;
    p.optimizer_step = 12;
    p.live_weight_previous_step = 8;
    for (size_t node = 0; node < 3; ++node) {
        for (size_t unit = 0; unit < 2; ++unit) {
            LatentSpacePoint point;
            point.label = "L" + std::to_string(node) + "/unit/" + std::to_string(unit);
            point.layer = int(node) - 1;
            point.neuron_node_index = node;
            point.neuron_unit_index = unit;
            point.neuron_layer_units = 2;
            point.neuron_kind = "composante";
            point.position = {{float(node) * 1.5f - 1.5f, unit ? .4f : -.4f, unit ? .2f : -.2f}};
            p.points.push_back(point);
        }
    }
    LatentSpacePoint bias;
    bias.label = "L1/dense/biais/0";
    bias.layer = 0;
    bias.neuron_node_index = 1;
    bias.neuron_kind = "biais";
    bias.live_weight_coefficient = 3;
    bias.position = {{0.f, .1f, .15f}};
    p.points.push_back(bias);
    LatentSpacePoint operation;
    operation.label = "L3/operation";
    operation.layer = 2;
    operation.neuron_node_index = 3;
    operation.neuron_is_operation = true;
    operation.neuron_kind = "opération";
    operation.position = {{2.f, 0.f, 0.f}};
    p.points.push_back(operation);

    const std::array<float, 4> values{{.25f, -.35f, .1f, -.15f}};
    const std::array<double, 4> deltas{{.02, -.01, .03, -.005}};
    for (size_t i = 0; i < values.size(); ++i) {
        LiveWeightCoefficient c;
        c.key = "dense/coefficient/" + std::to_string(i);
        c.label = c.key;
        c.parameter_index = i;
        c.value = values[i];
        c.delta = deltas[i];
        c.has_delta = true;
        c.mapped = i < 3;
        if (i == 3) {
            c.is_bias = true;
            c.point_index = 6;
        }
        p.live_weight_coefficients.push_back(c);
    }
    p.live_weight_links = {{0, 2, 0}, {1, 3, 1}, {2, 4, 2}};
    p.neuron_links = {{0, 2, 0.f, false, true}, {2, 4, 0.f, false, true}};
    return p;
}

template <class Scene> void finiteScene(const LatentSpaceProjection &p, const Scene &scene) {
    check(scene.positions.size() == p.points.size(), "derived scene lost point identities");
    check(scene.activity.size() == p.points.size(), "derived activity lost point identities");
    check(scene.signals.size() == p.points.size(), "derived signals lost point identities");
    for (size_t i = 0; i < p.points.size(); ++i) {
        check(scene.positions[i][0] == p.points[i].position[0], "deformation changed graph depth");
        for (float coordinate : scene.positions[i])
            check(std::isfinite(coordinate), "derived geometry contains nonfinite coordinates");
        check(std::isfinite(scene.activity[i]) && scene.activity[i] >= 0.f &&
                  scene.activity[i] <= 1.f,
              "activity is outside the finite normalized range");
        const auto &signal = scene.signals[i];
        check(std::isfinite(signal.mean_weight) && std::isfinite(signal.rms_weight) &&
                  std::isfinite(signal.mean_delta) && std::isfinite(signal.rms_delta),
              "derived measured signal contains nonfinite values");
        check(signal.rms_weight >= 0. && signal.rms_delta >= 0., "negative RMS measurement");
    }
}

bool differs(const std::vector<std::array<float, 3>> &a,
             const std::vector<std::array<float, 3>> &b) {
    if (a.size() != b.size())
        return true;
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t axis = 0; axis < 3; ++axis)
            if (std::abs(a[i][axis] - b[i][axis]) > 1e-6f)
                return true;
    return false;
}

void measurementsDriveGeometry() {
    const auto p = fixture();
    const auto saved = p;
    const auto scene = buildLiveWeightDynamicsScene(p);
    finiteScene(p, scene);
    check(scene.available && scene.layer_count >= 2, "measured layers are unavailable");
    const auto &isolated = scene.signals[0];
    check(isolated.measured && !isolated.from_layer && isolated.scope == "incident_coefficients" &&
              isolated.coefficient_count == 1 && isolated.delta_count == 1,
          "isolated unit did not expose its actual incident measurement scope");
    check(
        std::abs(isolated.mean_weight - .25) < 1e-6 && std::abs(isolated.rms_weight - .25) < 1e-6 &&
            std::abs(isolated.mean_delta - .02) < 1e-6 && std::abs(isolated.rms_delta - .02) < 1e-6,
        "isolated unit statistics do not match the measured coefficient");
    const auto &bias = scene.signals[6];
    check(bias.measured && bias.scope == "coefficient" && !bias.from_layer &&
              bias.coefficient_count == 1 &&
              std::abs(bias.mean_weight - p.live_weight_coefficients[3].value) < 1e-6,
          "unmapped bias lost its exact scalar measurement or invented a synapse");
    check(scene.signals[5].measured && scene.signals[5].from_layer &&
              scene.signals[5].scope == "layer_aggregate",
          "unobserved unit did not identify the layer-only scope of its profile");
    std::vector<std::array<float, 3>> anchors;
    for (const auto &point : p.points)
        anchors.push_back(point.position);
    check(differs(scene.positions, anchors), "live geometry ignored all measured weights");

    auto changed = p;
    changed.live_weight_coefficients[0].value = -.8f;
    const auto weighted = buildLiveWeightDynamicsScene(changed);
    finiteScene(changed, weighted);
    check(differs(scene.positions, weighted.positions),
          "changed measured weight did not reconfigure geometry");
    auto reversed = p;
    reversed.live_weight_coefficients[0].delta *= -1.;
    const auto descending = buildLiveWeightDynamicsScene(reversed);
    finiteScene(reversed, descending);
    check(differs(scene.positions, descending.positions),
          "signed delta did not affect derived geometry");

    auto quiet = p;
    quiet.live_weight_baseline_available = false;
    for (auto &c : quiet.live_weight_coefficients) {
        c.has_delta = false;
        c.delta = 0.;
    }
    const auto first = buildLiveWeightDynamicsScene(quiet);
    finiteScene(quiet, first);
    check(first.available && differs(first.positions, anchors),
          "first capture discarded measured weight structure");
    for (float activity : first.activity)
        check(activity == 0.f, "activity invented without a delta baseline");
    for (const auto &signal : first.signals)
        check(signal.delta_count == 0 && signal.mean_delta == 0. && signal.rms_delta == 0.,
              "first capture invented delta statistics");

    const auto again = buildLiveWeightDynamicsScene(p);
    check(again.positions == scene.positions && again.activity == scene.activity,
          "unchanged state produced autonomous motion");
    check(p.points.size() == saved.points.size() &&
              p.live_weight_links.size() == saved.live_weight_links.size() &&
              p.live_weight_coefficients.size() == saved.live_weight_coefficients.size(),
          "derived geometry mutated topology");
    for (size_t i = 0; i < p.points.size(); ++i)
        check(p.points[i].position == saved.points[i].position &&
                  p.points[i].activation_mean == saved.points[i].activation_mean &&
                  p.points[i].activation_stddev == saved.points[i].activation_stddev,
              "derived geometry mutated anchors or fabricated activations");
    for (size_t i = 0; i < p.live_weight_coefficients.size(); ++i)
        check(p.live_weight_coefficients[i].value == saved.live_weight_coefficients[i].value &&
                  p.live_weight_coefficients[i].delta == saved.live_weight_coefficients[i].delta,
              "derived geometry mutated measured coefficients");
}

void stableIdentityAndReordering() {
    const auto p = fixture();
    const auto original = buildLiveWeightDynamicsScene(p);
    auto reordered = p;
    std::reverse(reordered.points.begin(), reordered.points.end());
    const auto remap = [&](size_t index) { return p.points.size() - 1 - index; };
    for (auto &edge : reordered.live_weight_links) {
        edge.source = remap(edge.source);
        edge.target = remap(edge.target);
    }
    for (auto &edge : reordered.neuron_links) {
        edge.source = remap(edge.source);
        edge.target = remap(edge.target);
    }
    for (auto &c : reordered.live_weight_coefficients)
        if (c.point_index != std::numeric_limits<size_t>::max())
            c.point_index = remap(c.point_index);
    const auto shuffled = buildLiveWeightDynamicsScene(reordered);
    finiteScene(reordered, shuffled);
    std::map<std::string, size_t> identities;
    for (size_t i = 0; i < p.points.size(); ++i)
        check(identities.emplace(liveWeightPointIdentity(p.points[i]), i).second,
              "distinct graph units share an identity");
    for (size_t i = 0; i < reordered.points.size(); ++i) {
        const size_t prior = identities.at(liveWeightPointIdentity(reordered.points[i]));
        for (size_t axis = 0; axis < 3; ++axis)
            check(std::abs(shuffled.positions[i][axis] - original.positions[prior][axis]) < 1e-5f,
                  "array reorder changed the measured layout of a stable identity");
        check(std::abs(shuffled.activity[i] - original.activity[prior]) < 1e-6f,
              "array reorder reassigned measured activity");
    }
}

void missingInvalidAndExtremeData() {
    const auto p = fixture();
    const auto good = buildLiveWeightDynamicsScene(p);
    auto invalid = p;
    invalid.live_weight_links.push_back({9999, 2, 0});
    invalid.live_weight_links.push_back({0, 9999, 0});
    invalid.live_weight_links.push_back({0, 2, 9999});
    invalid.live_weight_links.push_back({0, 2, 3}); // A bias is not a verified synapse.
    const auto filtered = buildLiveWeightDynamicsScene(invalid);
    finiteScene(invalid, filtered);
    check(!differs(good.positions, filtered.positions),
          "invalid endpoints or unmapped bias invented a relation");

    auto empty = p;
    empty.live_weight_coefficients.clear();
    empty.live_weight_links.clear();
    const auto absent = buildLiveWeightDynamicsScene(empty);
    finiteScene(empty, absent);
    check(!absent.available, "geometry claims measurements without coefficients");
    for (size_t i = 0; i < empty.points.size(); ++i)
        check(absent.positions[i] == empty.points[i].position && absent.activity[i] == 0.f &&
                  !absent.signals[i].measured,
              "missing data fabricated geometry or measured state");

    auto nonfinite = p;
    for (auto &c : nonfinite.live_weight_coefficients) {
        c.value = std::numeric_limits<float>::quiet_NaN();
        c.delta = std::numeric_limits<double>::infinity();
    }
    const auto rejected = buildLiveWeightDynamicsScene(nonfinite);
    finiteScene(nonfinite, rejected);
    check(!rejected.available, "nonfinite parameters became measured geometry");
    for (float activity : rejected.activity)
        check(activity == 0.f, "nonfinite parameters invented activity");

    auto huge = p;
    for (size_t i = 0; i < huge.live_weight_coefficients.size(); ++i) {
        huge.live_weight_coefficients[i].value =
            (i % 2 ? -1.f : 1.f) * std::numeric_limits<float>::max();
        huge.live_weight_coefficients[i].delta =
            (i % 2 ? -1. : 1.) * std::numeric_limits<double>::max();
    }
    const auto extreme = buildLiveWeightDynamicsScene(huge);
    finiteScene(huge, extreme);
    check(extreme.available, "finite extreme coefficients were silently discarded");
    for (const auto &position : extreme.positions)
        check(std::abs(position[1]) < 32.f && std::abs(position[2]) < 32.f,
              "finite extreme values made a unit-scale graph unbounded");

    auto bad_delta = p;
    for (auto &c : bad_delta.live_weight_coefficients)
        c.delta = std::numeric_limits<double>::infinity();
    const auto no_delta = buildLiveWeightDynamicsScene(bad_delta);
    finiteScene(bad_delta, no_delta);
    check(no_delta.available, "invalid delta discarded valid measured weights");
    for (float activity : no_delta.activity)
        check(activity == 0.f, "invalid delta invented activity");
}

void otherProjectionModesRemainUntouched() {
    auto p = fixture();
    p.live_weight_mode = false;
    for (bool neurons : {false, true}) {
        p.neuron_mode = neurons;
        const auto scene = buildLiveWeightDynamicsScene(p);
        finiteScene(p, scene);
        check(!scene.available, "non-live projection claimed live-weight dynamics");
        for (size_t i = 0; i < p.points.size(); ++i)
            check(scene.positions[i] == p.points[i].position && scene.activity[i] == 0.f,
                  "PCA or neuron topology was deformed by live-weight display");
    }
    const auto empty = buildLiveWeightDynamicsScene(LatentSpaceProjection{});
    check(!empty.available && empty.positions.empty() && empty.activity.empty() &&
              empty.signals.empty(),
          "empty projection fabricated a scene");
}
} // namespace

int main() {
    try {
        measurementsDriveGeometry();
        stableIdentityAndReordering();
        missingInvalidAndExtremeData();
        otherProjectionModesRemainUntouched();
        std::cout
            << "LIVE_WEIGHT_DYNAMICS_OK measured shape, signed updates, stable identities, immutable anchors and finite bounded scene\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "LIVE_WEIGHT_DYNAMICS_FAILED: " << error.what() << '\n';
        return 1;
    }
}
