#include "viz/SynapseGeometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

using namespace mimir::viz;
static void check(bool valid, const char *message) {
    if (!valid)
        throw std::runtime_error(message);
}
static LatentSpaceProjection fixture() {
    LatentSpaceProjection p;
    p.live_weight_mode = true;
    for (size_t index = 0; index < 3; ++index) {
        LatentSpacePoint point;
        point.label = "layer/unit/" + std::to_string(index);
        point.layer = int(index);
        point.neuron_node_index = index;
        point.position = {{float(index) * 2, 0, 0}};
        p.points.push_back(point);
    }
    for (size_t index = 0; index < 5; ++index) {
        LiveWeightCoefficient c;
        c.key = "kernel/" + std::to_string(index);
        c.label = c.key;
        c.parameter_index = index;
        c.value = index == 0 ? 0.f : float(index) * -.1f;
        c.delta = .01;
        c.has_delta = true;
        c.mapped = index < 3;
        if (index < 3) {
            c.kernel_shape = {1, 3};
            c.kernel_coordinate = {0, index};
        }
        if (index == 4) {
            c.is_bias = true;
            c.mapped = true;
        }
        p.live_weight_coefficients.push_back(c);
        p.live_weight_links.push_back({0, 1, index});
    }
    p.live_weight_links.push_back({2, 1, 1});
    p.live_weight_links.push_back({0, 1, 0}); // Repeated capture edge must not duplicate a scalar.
    p.live_weight_links.push_back({100, 1, 0});
    p.live_weight_links.push_back({0, 1, 100});
    return p;
}
int main() {
    try {
        auto p = fixture();
        std::vector<std::array<float, 3>> positions;
        for (const auto &point : p.points)
            positions.push_back(point.position);
        const auto scene = buildSynapseScene(p, positions);
        check(scene.available && scene.markers.size() == 4,
              "unverified/bias/duplicate edges became synapses");
        std::map<std::string, std::array<float, 3>> anchors;
        std::vector<float> parallel;
        for (const auto &marker : scene.markers) {
            check(marker.source < 3 && marker.target < 3 && marker.coefficient_index < 3,
                  "invalid endpoint or coefficient");
            check(marker.along > 0 && marker.along < 1, "synapse is not on its connection");
            check(marker.kernel_shape == std::vector<size_t>({1, 3}) &&
                      marker.kernel_coordinate.size() == 2,
                  "exact kernel coordinates were lost");
            for (size_t axis = 0; axis < 3; ++axis)
                check(std::abs(marker.position[axis] -
                               ((1 - marker.along) * positions[marker.source][axis] +
                                marker.along * positions[marker.target][axis])) < 1e-6f,
                      "synapse coordinate is not calibrated to displayed endpoints");
            anchors[marker.key + ":" + p.points[marker.source].label] = marker.position;
            if (marker.source == 0)
                parallel.push_back(marker.position[0]);
        }
        std::sort(parallel.begin(), parallel.end());
        check(std::adjacent_find(parallel.begin(), parallel.end()) == parallel.end(),
              "parallel kernel taps overlap");
        auto changed = p;
        changed.live_weight_coefficients[0].value = 8.f;
        const auto same = buildSynapseScene(changed, positions);
        check(same.markers[0].position == scene.markers[0].position,
              "amplitude invented synapse spatial jitter");
        positions[1][1] = 2.f;
        const auto moving = buildSynapseScene(p, positions);
        check(moving.markers[0].position != scene.markers[0].position,
              "synapse did not follow displayed unit positions");
        std::reverse(changed.points.begin(), changed.points.end());
        std::reverse(changed.live_weight_links.begin(), changed.live_weight_links.end());
        std::vector<std::array<float, 3>> reordered;
        for (const auto &point : changed.points)
            reordered.push_back(point.position);
        for (auto &edge : changed.live_weight_links) {
            if (edge.source < 3)
                edge.source = 2 - edge.source;
            if (edge.target < 3)
                edge.target = 2 - edge.target;
        }
        const auto stable = buildSynapseScene(changed, reordered);
        for (const auto &marker : stable.markers)
            check(marker.position ==
                      anchors.at(marker.key + ":" + changed.points[marker.source].label),
                  "array ordering changed a stable synapse position");
        auto invalid = fixture();
        for (auto &c : invalid.live_weight_coefficients)
            c.value = std::numeric_limits<float>::quiet_NaN();
        check(!buildSynapseScene(invalid, reordered).available, "nonfinite values became synapses");
        check(!buildSynapseScene(p, {}).available,
              "incompatible displayed geometry produced synapses");
        p.live_weight_mode = false;
        check(!buildSynapseScene(p, reordered).available, "non-live mode invented synapses");
        p = fixture();
        p.live_weight_coefficients[0].kernel_coordinate = {0, 99};
        const auto unknown = buildSynapseScene(p, reordered);
        check(unknown.markers.front().kernel_shape.empty(),
              "invalid kernel coordinate claimed calibration");
        p.live_weight_links.assign(4096, {0, 1, 0});
        const auto bounded = buildSynapseScene(p, reordered);
        check(bounded.markers.size() == 1 && bounded.omitted_links == 2048,
              "synapse scene limits are not bounded");
        std::cout
            << "SYNAPSE_GEOMETRY_OK verified coordinates, distinct kernel taps, stable identity, bounded capture\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
