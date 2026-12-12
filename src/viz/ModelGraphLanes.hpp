#pragma once
#include "Graphics.hpp"
#include "MeasuredTextWrap.hpp"
#include "include/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <iomanip>
#include <string>
#include <vector>

namespace Mimir::Viz {
struct ModelGraphLanes {
    struct Edge {
        size_t from, to, rail;
    };
    std::vector<size_t> lanes;
    std::vector<Edge> edges;
    size_t columns = 1;
    static constexpr float spacing = 26.f, row = 66.f, left = 24.f, top = 32.f;
    float labelsX() const { return left + float(columns) * spacing + 24.f; }
    vizgfx::Vector2f position(size_t i) const {
        return {left + float(lanes[i]) * spacing, top + float(i) * row};
    }
};

struct ModelGraphTree {
    struct Edge {
        size_t from, to;
    };
    std::vector<size_t> depths, lanes;
    std::vector<Edge> edges;
    size_t columns = 0, rows = 0;
    float card_width = 190.f;
    float card_height = 70.f, column_gap = 80.f, top = 35.f;
    float row_gap = 40.f, left = 120.f;
    struct FusionBlock {
        size_t id = 0, level = 0, count = 0;
        float x = 0, y = 0, width = 0, height = 0;
        std::string label;
        std::vector<std::string> information;
        float header_height = 0;
    };
    std::vector<FusionBlock> fusion_blocks;
    float width() const {
        float extent = left + float(columns) * (card_width + column_gap) + 24.f;
        for (const auto &block : fusion_blocks)
            extent = std::max(extent, block.x + block.width + 24.f);
        return extent;
    }
    float height() const {
        float extent =
            top + float(rows) * card_height + (rows > 0 ? float(rows - 1) * row_gap : 0.f) + 24.f;
        for (const auto &block : fusion_blocks)
            extent = std::max(extent, block.y + block.height + 24.f);
        return extent;
    }
    vizgfx::Vector2f position(size_t i) const {
        return {left + float(depths[i]) * (card_width + column_gap) + card_width * .5f,
                this->top + float(lanes[i]) * (card_height + row_gap) + card_height * .5f};
    }
};

inline vizgfx::Color graphLaneColor(size_t lane, bool dim = false);

inline std::string graphBytes(size_t bytes) {
    static const char *units[] = {"o", "Kio", "Mio", "Gio", "Tio"};
    double value = double(bytes);
    size_t unit = 0;
    while (value >= 1024. && unit < 4) {
        value /= 1024.;
        ++unit;
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(unit ? 1 : 0) << value << " " << units[unit];
    return out.str();
}
inline std::vector<std::string> graphTextLines(const std::string &value, float width,
                                               unsigned size) {
    std::vector<std::string> lines;
    MimirViz::wrapMeasuredUtf8(
        value, width,
        [&](const std::string &part) { return float(part.size()) * float(size) * 1.05f; },
        [&](const std::string &line) { lines.push_back(line); });
    return lines;
}
inline std::string modelGraphSummary(const nlohmann::json &graph) {
    size_t parameters = 0, kernels = 0, skipped = 0, groups = 0;
    for (const auto &node : graph.at("nodes")) {
        parameters += node.value("parameters", size_t(0));
        skipped += node.value("skip", false) ? 1 : 0;
    }
    if (graph.contains("fusion_groups"))
        for (const auto &group : graph.at("fusion_groups")) {
            ++groups;
            kernels += group.value("kernel_fused", false) ? 1 : 0;
        }
    kernels = graph.value("kernel_fusion_count", kernels);
    return std::to_string(graph.at("edges").size()) + " liens | " + std::to_string(parameters) +
           " param. | " + std::to_string(groups) + " fusions (" + std::to_string(kernels) +
           " kernel" +
           (graph.value("compiled_program_fusion_count", size_t(0))
                ? ", " + std::to_string(graph.value("compiled_program_fusion_count", size_t(0))) +
                      " programmes XLA"
                : "") +
           ") | " + std::to_string(skipped) + " couches ignorees par le plan";
}

struct ModelGraphCardText {
    std::string title;
    std::vector<std::string> path, details, badges;
    float height() const {
        return 48.f + float(path.size() * 18 + details.size() * 20 + badges.size() * 18);
    }
};
inline ModelGraphCardText modelGraphCardText(const nlohmann::json &node, size_t index) {
    ModelGraphCardText result;
    const auto name = node.value("name", std::string());
    const auto slash = name.find_last_of('/');
    result.title = "#" + std::to_string(index) + "  " +
                   (slash == std::string::npos ? name : name.substr(slash + 1));
    auto wrap = [](const std::string &value, unsigned size) {
        return graphTextLines(value, 288.f, size);
    };
    // Full names remain visible, even for long unbroken registry paths.
    result.path = wrap(name, 13);
    result.details = wrap(node.value("type", std::string()) + " | " +
                              node.value("runtime", std::string("non planifie")),
                          14);
    std::string badges = "Parametres : " + node.value("parameters", nlohmann::json(0)).dump();
    if (node.value("graph_fused", false))
        badges += " | fusion";
    if (node.value("kernel_fused", false))
        badges += " | kernel";
    if (node.value("skip", false))
        badges += " | skip";
    result.badges = wrap(badges, 13);
    auto append = [&](const std::string &value) {
        const auto lines = wrap(value, 13);
        result.badges.insert(result.badges.end(), lines.begin(), lines.end());
    };
    append("E/S : " + std::to_string(node.contains("inputs") ? node["inputs"].size() : 0) +
           " entrees -> " + node.value("output", std::string("inconnue")));
    append("Shape : " + (node.contains("shape") ? node["shape"].dump() : "inconnue"));
    append("Sortie : " +
           (node.contains("bytes") ? graphBytes(node["bytes"].get<size_t>()) : "inconnue") +
           " | scratch : " +
           (node.contains("scratch_bytes") ? graphBytes(node["scratch_bytes"].get<size_t>())
                                           : "inconnu"));
    if (node.contains("fused_into"))
        append("Absorbee par couche #" + node["fused_into"].dump());
    // Put an exceptionally long leaf in the complete path instead of clipping it.
    if (result.title.size() > 17)
        result.title = "Couche #" + std::to_string(index);
    return result;
}
template <class Canvas, class Text>
inline void drawModelGraphCard(Canvas &canvas, const ModelGraphTree &layout,
                               const nlohmann::json &node, size_t index, bool selected,
                               Text &&text) {
    const auto center = layout.position(index);
    const float x = center.x - layout.card_width * .5f, y = center.y - layout.card_height * .5f;
    const auto color = graphLaneColor(layout.lanes[index]);
    vizgfx::RectangleShape card({layout.card_width, layout.card_height});
    card.setPosition({x, y});
    card.setFillColor(selected ? vizgfx::Color(43, 57, 76) : vizgfx::Color(24, 33, 46));
    card.setOutlineColor(color);
    card.setOutlineThickness(selected ? 2.f : 1.f);
    canvas.draw(card);
    vizgfx::RectangleShape stripe({4.f, layout.card_height});
    stripe.setPosition({x, y});
    stripe.setFillColor(color);
    canvas.draw(stripe);
    const auto content = modelGraphCardText(node, index);
    text(x + 16.f, y + 10.f, content.title, vizgfx::Color(240, 246, 252), 16);
    float line_y = y + 36.f;
    for (const auto &line : content.path) {
        text(x + 16.f, line_y, line, vizgfx::Color(184, 201, 219), 13);
        line_y += 18.f;
    }
    line_y += 4.f;
    for (const auto &line : content.details) {
        text(x + 16.f, line_y, line, color, 14);
        line_y += 20.f;
    }
    for (const auto &line : content.badges) {
        text(x + 16.f, line_y, line, vizgfx::Color(213, 223, 235), 13);
        line_y += 18.f;
    }
}

struct ModelGraphExportSections {
    struct Section {
        float left = 0, right = 0;
        size_t first_depth = 0, last_depth = 0;
    };
    std::vector<Section> sections;
    static constexpr size_t depths_per_section = 4;
    explicit ModelGraphExportSections(const ModelGraphTree &layout) {
        const float step = layout.card_width + layout.column_gap;
        for (size_t first = 0; first < std::max<size_t>(1, layout.columns);
             first += depths_per_section) {
            const size_t next = std::min(layout.columns, first + depths_per_section);
            const float left =
                first ? layout.left + float(first) * step - layout.column_gap * .5f : 0.f;
            const float right = next < layout.columns
                                    ? layout.left + float(next) * step - layout.column_gap * .5f
                                    : layout.width();
            sections.push_back({left, right, first, next ? next - 1 : 0});
        }
    }
    size_t sectionForNode(const ModelGraphTree &layout, size_t node) const {
        return layout.depths[node] / depths_per_section;
    }
};

inline ModelGraphTree modelGraphTree(const nlohmann::json &graph) {
    ModelGraphTree result;
    const auto &nodes = graph.at("nodes");
    result.depths.reserve(nodes.size());
    result.lanes.reserve(nodes.size());
    for (const auto &node : nodes) {
        const size_t depth = node.value("depth", size_t(0));
        const size_t lane = node.value("lane", size_t(0));
        result.card_width = 320.f;
        result.card_height =
            std::max(result.card_height, modelGraphCardText(node, result.depths.size()).height());
        result.depths.push_back(depth);
        result.lanes.push_back(lane);
        result.columns = std::max(result.columns, depth + 1);
        result.rows = std::max(result.rows, lane + 1);
    }
    for (const auto &edge : graph.at("edges")) {
        const size_t from = edge.at("from"), to = edge.at("to");
        if (from < nodes.size() && to < nodes.size())
            result.edges.push_back({from, to});
    }
    std::vector<size_t> outgoing(nodes.size()), incoming(nodes.size());
    for (const auto &edge : result.edges) {
        ++outgoing[edge.from];
        ++incoming[edge.to];
    }
    size_t max_degree = 0;
    for (size_t i = 0; i < nodes.size(); ++i)
        max_degree = std::max({max_degree, outgoing[i], incoming[i]});
    result.card_height = std::max(result.card_height, float(max_degree + 1) * 14.f);
    result.column_gap = std::max(80.f, float(max_degree + 1) * 16.f);
    const size_t long_edges = static_cast<size_t>(
        std::count_if(result.edges.begin(), result.edges.end(), [&](const auto &edge) {
            return result.depths[edge.to] > result.depths[edge.from] + 1;
        }));
    result.top += float(long_edges) * 10.f;
    if (graph.contains("fusion_groups")) {
        const auto &groups = graph.at("fusion_groups");
        std::vector<std::vector<std::string>> headers(groups.size());
        float header_height = 56.f;
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto &group = groups[i];
            std::string info = "Couches directes : " + std::to_string(group.at("layers").size()) +
                               " | Sous-groupes : " + std::to_string(group.at("children").size());
            info += " | Parent : " + (group.contains("parent") && !group["parent"].is_null()
                                          ? "#" + group["parent"].dump()
                                          : "racine");
            headers[i] = graphTextLines(info, result.card_width, 13);
            header_height = std::max(header_height, 36.f + float(headers[i].size()) * 18.f);
        }
        std::vector<size_t> levels(groups.size(), 0);
        size_t nesting = 0;
        // Groups are emitted bottom-up by the planner, so no call-stack
        // recursion (or repeated subtree traversal) is needed for deep fusions.
        for (size_t i = groups.size(); i-- > 0;) {
            for (const auto &child : groups[i].at("children")) {
                const auto id = child.get<size_t>();
                if (id < i)
                    levels[id] = levels[i] + 1;
            }
            nesting = std::max(nesting, levels[i] + 1);
        }
        result.top += float(nesting) * (header_height + 12.f);
        result.left = std::max(result.left, float(nesting) * 12.f + 24.f);
        result.row_gap = std::max(result.row_gap, float(nesting) * (header_height + 24.f) + 16.f);
        for (size_t i = 0; i < groups.size(); ++i) {
            float x = std::numeric_limits<float>::max(), y = x, right = 0, bottom = 0;
            size_t count = 0;
            auto include = [&](float bx, float by, float bw, float bh) {
                x = std::min(x, bx);
                y = std::min(y, by);
                right = std::max(right, bx + bw);
                bottom = std::max(bottom, by + bh);
            };
            for (const auto &member : groups[i].at("layers")) {
                const size_t id = member.get<size_t>();
                if (id >= nodes.size())
                    continue;
                const auto p = result.position(id);
                include(p.x - result.card_width * .5f, p.y - result.card_height * .5f,
                        result.card_width, result.card_height);
                ++count;
            }
            for (const auto &child : groups[i].at("children")) {
                const size_t id = child.get<size_t>();
                if (id >= result.fusion_blocks.size())
                    continue;
                const auto &block = result.fusion_blocks[id];
                include(block.x, block.y, block.width, block.height);
                count += block.count;
            }
            if (count == 0) {
                result.fusion_blocks.push_back({});
                continue;
            }
            std::string information;
            for (const auto &part : headers[i])
                information += part;
            const auto information_lines = graphTextLines(information, right - x, 13);
            const bool kernel = groups[i].value("kernel_fused", false);
            result.fusion_blocks.push_back({i, levels[i], count, x - 12.f, y - header_height,
                                            right - x + 24.f, bottom - y + header_height + 12.f,
                                            "Fusion #" + std::to_string(i) + " | " +
                                                std::to_string(count) + " couches" +
                                                (kernel ? " | kernel" : " | graphe"),
                                            information_lines, header_height});
        }
    }
    return result;
}

// Keep an outgoing branch's rail reserved until its destination is visited.
// This prevents skip connections from running through unrelated node markers.
inline ModelGraphLanes modelGraphLanes(const nlohmann::json &graph) {
    ModelGraphLanes result;
    const size_t count = graph.at("nodes").size(), none = std::numeric_limits<size_t>::max();
    std::vector<std::vector<size_t>> outgoing(count);
    for (const auto &e : graph.at("edges")) {
        const size_t from = e.at("from"), to = e.at("to");
        if (from < count && to < count && from < to)
            outgoing[from].push_back(to);
    }
    std::vector<size_t> tracks;
    auto freeRail = [&]() {
        const auto found = std::find(tracks.begin(), tracks.end(), none);
        if (found != tracks.end())
            return size_t(found - tracks.begin());
        tracks.push_back(none);
        return tracks.size() - 1;
    };
    for (size_t i = 0; i < count; ++i) {
        const auto found = std::find(tracks.begin(), tracks.end(), i);
        const size_t lane = found == tracks.end() ? freeRail() : size_t(found - tracks.begin());
        result.lanes.push_back(lane);
        for (auto &target : tracks)
            if (target == i)
                target = none;
        auto &children = outgoing[i];
        std::sort(children.begin(), children.end());
        children.erase(std::unique(children.begin(), children.end()), children.end());
        for (size_t j = 0; j < children.size(); ++j) {
            const size_t rail = j == 0 && tracks[lane] == none ? lane : freeRail();
            tracks[rail] = children[j];
            result.edges.push_back({i, children[j], rail});
        }
        result.columns = std::max(result.columns, tracks.size());
    }
    return result;
}

inline vizgfx::Color graphLaneColor(size_t lane, bool dim) {
    static const std::array<vizgfx::Color, 8> palette = {
        vizgfx::Color(87, 204, 190),  vizgfx::Color(172, 136, 255), vizgfx::Color(255, 184, 99),
        vizgfx::Color(99, 173, 255),  vizgfx::Color(246, 122, 160), vizgfx::Color(171, 211, 103),
        vizgfx::Color(232, 209, 105), vizgfx::Color(104, 206, 238)};
    auto color = palette[lane % palette.size()];
    if (dim) {
        color.r = uint8_t(color.r * .53f);
        color.g = uint8_t(color.g * .53f);
        color.b = uint8_t(color.b * .53f);
    }
    return color;
}

inline std::vector<vizgfx::Vector2f> modelGraphTreeEdgePath(const ModelGraphTree &layout,
                                                            const ModelGraphTree::Edge &edge) {
    const auto from = layout.position(edge.from), to = layout.position(edge.to);
    const float half = layout.card_width * .5f;
    const float source_right = from.x + half;
    const float target_left = to.x - half;
    auto is_long = [&](size_t i) {
        return layout.depths[layout.edges[i].to] > layout.depths[layout.edges[i].from] + 1;
    };
    auto edge_less = [&](size_t a, size_t b, bool source) {
        if (is_long(a) != is_long(b))
            return is_long(a);
        const auto pa = layout.position(source ? layout.edges[a].to : layout.edges[a].from);
        const auto pb = layout.position(source ? layout.edges[b].to : layout.edges[b].from);
        return pa.y == pb.y ? (source ? layout.edges[a].to < layout.edges[b].to
                                      : layout.edges[a].from < layout.edges[b].from)
                            : pa.y < pb.y;
    };
    size_t edge_index = layout.edges.size();
    for (size_t i = 0; i < layout.edges.size(); ++i)
        if (layout.edges[i].from == edge.from && layout.edges[i].to == edge.to) {
            edge_index = i;
            break;
        }
    if (edge_index == layout.edges.size())
        return {};

    std::vector<size_t> outgoing, incoming;
    for (size_t i = 0; i < layout.edges.size(); ++i) {
        if (layout.edges[i].from == edge.from)
            outgoing.push_back(i);
        if (layout.edges[i].to == edge.to)
            incoming.push_back(i);
    }
    std::sort(outgoing.begin(), outgoing.end(),
              [&](size_t a, size_t b) { return edge_less(a, b, true); });
    std::sort(incoming.begin(), incoming.end(),
              [&](size_t a, size_t b) { return edge_less(a, b, false); });
    const auto output = std::find(outgoing.begin(), outgoing.end(), edge_index);
    const auto input = std::find(incoming.begin(), incoming.end(), edge_index);
    const size_t output_rank = static_cast<size_t>(output - outgoing.begin());
    const size_t input_rank = static_cast<size_t>(input - incoming.begin());
    const float output_offset =
        (float(output_rank + 1) / float(outgoing.size() + 1) - .5f) * layout.card_height * .72f;
    const float input_offset =
        (float(input_rank + 1) / float(incoming.size() + 1) - .5f) * layout.card_height * .72f;
    const float source_y = from.y + output_offset;
    const float target_y = to.y + input_offset;
    if (layout.depths[edge.to] > layout.depths[edge.from] + 1) {
        size_t route_rank = 0;
        for (size_t i = 0; i < edge_index; ++i)
            if (layout.depths[layout.edges[i].to] > layout.depths[layout.edges[i].from] + 1)
                ++route_rank;
        float ceiling = layout.top;
        for (const auto &block : layout.fusion_blocks)
            if (block.count)
                ceiling = std::min(ceiling, block.y);
        const float track_y = ceiling - 12.f - float(route_rank) * 10.f;
        const float source_route =
            source_right + layout.column_gap * float(output_rank + 1) / float(outgoing.size() + 1);
        const float target_route =
            target_left - layout.column_gap * float(input_rank + 1) / float(incoming.size() + 1);
        return {{source_right + 1.f, source_y}, {source_route, source_y},
                {source_route, track_y},        {target_route, track_y},
                {target_route, target_y},       {target_left - 2.f, target_y}};
    }
    if (outgoing.size() == 1 && incoming.size() == 1 && source_y == target_y &&
        layout.depths[edge.to] == layout.depths[edge.from] + 1) {
        return {{source_right + 1.f, source_y}, {target_left - 2.f, target_y}};
    }
    const float gap = layout.column_gap;
    const float source_route =
        source_right + gap * float(output_rank + 1) / float(outgoing.size() + 1);
    return {{source_right + 1.f, source_y},
            {source_route, source_y},
            {source_route, target_y},
            {target_left - 2.f, target_y}};
}

// Draw outer blocks first: translucent fills and distinct outlines keep the
// original nodes, connections and nested group boundaries readable.
template <class Canvas, class Text>
inline void drawModelGraphFusionBlocks(Canvas &canvas, const ModelGraphTree &layout, Text &&text) {
    for (auto it = layout.fusion_blocks.rbegin(); it != layout.fusion_blocks.rend(); ++it) {
        const auto &block = *it;
        if (!block.count)
            continue;
        const auto color = graphLaneColor(block.level + 1);
        vizgfx::RectangleShape box({block.width, block.height});
        box.setPosition({block.x, block.y});
        box.setFillColor(vizgfx::Color(color.r, color.g, color.b, 12));
        box.setOutlineColor(color);
        box.setOutlineThickness(2.f);
        canvas.draw(box);
        vizgfx::RectangleShape header({block.width, block.header_height - 8.f});
        header.setPosition({block.x, block.y});
        header.setFillColor(vizgfx::Color(28, 40, 55));
        canvas.draw(header);
        vizgfx::RectangleShape stripe({4.f, block.header_height - 8.f});
        stripe.setPosition({block.x, block.y});
        stripe.setFillColor(color);
        canvas.draw(stripe);
        text(block.x + 12.f, block.y + 8.f, block.label, color, 15);
        for (size_t i = 0; i < block.information.size(); ++i)
            text(block.x + 12.f, block.y + 32.f + float(i) * 18.f, block.information[i],
                 vizgfx::Color(193, 209, 224), 13);
    }
}

template <class Canvas>
inline void drawModelGraphTreeEdges(Canvas &canvas, const ModelGraphTree &layout, size_t selected) {
    for (const auto &edge : layout.edges) {
        const auto path = modelGraphTreeEdgePath(layout, edge);
        const auto color =
            graphLaneColor(layout.lanes[edge.to], selected != std::numeric_limits<size_t>::max() &&
                                                      edge.from != selected && edge.to != selected);
        vizgfx::VertexArray vertices(vizgfx::PrimitiveType::LineStrip, path.size());
        for (size_t i = 0; i < path.size(); ++i) {
            vertices[i].position = path[i];
            vertices[i].color = color;
        }
        canvas.draw(vertices);
        const auto &tip = path.back();
        vizgfx::VertexArray arrow(vizgfx::PrimitiveType::LineStrip, 4);
        arrow[0].position = tip;
        arrow[1].position = {tip.x - 7.f, tip.y - 4.f};
        arrow[2].position = {tip.x - 7.f, tip.y + 4.f};
        arrow[3].position = tip;
        arrow[0].color = arrow[1].color = arrow[2].color = arrow[3].color = color;
        canvas.draw(arrow);
    }
}

inline std::vector<vizgfx::Vector2f> graphLaneCurve(const ModelGraphLanes &layout,
                                                    const ModelGraphLanes::Edge &edge) {
    const auto a = layout.position(edge.from), b = layout.position(edge.to);
    const float rail = ModelGraphLanes::left + float(edge.rail) * ModelGraphLanes::spacing;
    const float bend = std::min(24.f, (b.y - a.y) * .35f);
    std::vector<vizgfx::Vector2f> path;
    path.reserve(35);
    auto curve = [&](vizgfx::Vector2f p, vizgfx::Vector2f c1, vizgfx::Vector2f c2,
                     vizgfx::Vector2f q) {
        for (int k = 0; k <= 16; ++k) {
            const float t = float(k) / 16.f, u = 1.f - t;
            path.push_back(
                {u * u * u * p.x + 3 * u * u * t * c1.x + 3 * u * t * t * c2.x + t * t * t * q.x,
                 u * u * u * p.y + 3 * u * u * t * c1.y + 3 * u * t * t * c2.y + t * t * t * q.y});
        }
    };
    curve(a, {a.x, a.y + bend * .65f}, {rail, a.y + bend * .35f}, {rail, a.y + bend});
    curve({rail, b.y - bend}, {rail, b.y - bend * .35f}, {b.x, b.y - bend * .65f}, b);
    return path;
}

template <class Canvas>
inline void graphDisc(Canvas &canvas, vizgfx::Vector2f p, float radius, vizgfx::Color color) {
    // Horizontal chords work on every Viz backend, including the Cairo renderer.
    for (float y = -radius; y <= radius; y += 1.f) {
        const float half = std::sqrt(std::max(0.f, radius * radius - y * y));
        vizgfx::RectangleShape chord({2 * half, 1.f});
        chord.setPosition({p.x - half, p.y + y});
        chord.setFillColor(color);
        canvas.draw(chord);
    }
}

template <class Canvas>
inline void drawModelGraphLanes(Canvas &canvas, const ModelGraphLanes &layout, size_t selected,
                                float firstY, float lastY) {
    for (const auto &edge : layout.edges) {
        if (layout.position(edge.to).y < firstY || layout.position(edge.from).y > lastY)
            continue;
        const auto path = graphLaneCurve(layout, edge);
        const bool active = edge.from == selected || edge.to == selected;
        const auto color = graphLaneColor(edge.rail, !active);
        // Multiple parallel strokes retain consistent width on SFML and Cairo.
        for (int offset = -1; offset <= 1; ++offset) {
            vizgfx::VertexArray vertices(vizgfx::PrimitiveType::LineStrip, path.size());
            for (size_t i = 0; i < path.size(); ++i) {
                vertices[i].position = {path[i].x + float(offset), path[i].y};
                vertices[i].color = color;
            }
            canvas.draw(vertices);
        }
    }
    for (size_t i = 0; i < layout.lanes.size(); ++i) {
        const auto p = layout.position(i);
        if (p.y < firstY - 12 || p.y > lastY + 12)
            continue;
        if (i == selected)
            graphDisc(canvas, p, 11.f, vizgfx::Color(228, 238, 248));
        graphDisc(canvas, p, i == selected ? 8.f : 6.f, graphLaneColor(layout.lanes[i]));
        graphDisc(canvas, p, 2.f, vizgfx::Color(20, 26, 36));
    }
}
}
