#pragma once
#include "training/BBoxSupervision.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <limits>
#include <map>

namespace AnnotationFeatureOverlay {
using json = nlohmann::json;
using Color = std::array<uint8_t, 3>;
inline std::string lower(std::string s) {
    for (char &c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
inline bool spatialOutput(const std::string &label) {
    const auto s = lower(label);
    if (s.find("out_concat") != std::string::npos || s.find("out_pack") != std::string::npos ||
        s.find("/vec") != std::string::npos)
        return false;
    return s.find("resdiff_abs") != std::string::npos || s.find("recon") != std::string::npos ||
           s.find("/dec/") != std::string::npos || s.find("unpatchify") != std::string::npos ||
           s.find("/out/") != std::string::npos || s.find("/output/") != std::string::npos ||
           s.find("[st]") != std::string::npos;
}
inline void rgb(std::vector<uint8_t> &pixels, int w, int h, int channels) {
    // RGB buffers need the same validation as grayscale/RGBA: callers paint
    // w*h pixels after this conversion, including buffers received from taps.
    if (w <= 0 || h <= 0 || (channels != 1 && channels != 3 && channels != 4) ||
        size_t(w) > std::numeric_limits<size_t>::max() / size_t(h)) {
        pixels.clear();
        return;
    }
    const size_t area = size_t(w) * size_t(h);
    if (area > std::numeric_limits<size_t>::max() / size_t(std::max(3, channels)) ||
        pixels.size() != area * size_t(channels)) {
        pixels.clear();
        return;
    }
    if (channels == 3)
        return;
    std::vector<uint8_t> out(area * 3);
    for (size_t p = 0; p < area; ++p)
        for (int c = 0; c < 3; ++c)
            out[p * 3 + c] = pixels[p * channels + (channels == 1 ? 0 : c)];
    pixels = std::move(out);
}
inline void line(std::vector<uint8_t> &pixels, int w, int h, double ax, double ay, double bx,
                 double by, Color color) {
    int x = std::clamp(int(std::lround(ax * (w - 1))), 0, w - 1),
        y = std::clamp(int(std::lround(ay * (h - 1))), 0, h - 1);
    const int tx = std::clamp(int(std::lround(bx * (w - 1))), 0, w - 1),
              ty = std::clamp(int(std::lround(by * (h - 1))), 0, h - 1);
    const int dx = std::abs(tx - x), dy = -std::abs(ty - y), sx = x < tx ? 1 : -1,
              sy = y < ty ? 1 : -1;
    int error = dx + dy;
    while (true) {
        for (int c = 0; c < 3; ++c)
            pixels[(size_t(y) * w + x) * 3 + c] = color[c];
        if (x == tx && y == ty)
            break;
        const int e = 2 * error;
        if (e >= dy) {
            error += dy;
            x += sx;
        }
        if (e <= dx) {
            error += dx;
            y += sy;
        }
    }
}
inline Color color(size_t i) {
    static const Color palette[] = {{70, 220, 255},  {255, 170, 65}, {165, 255, 100},
                                    {235, 120, 245}, {255, 245, 90}, {120, 155, 255}};
    return palette[i % 6];
}
inline void skeletonMarker(std::vector<uint8_t> &pixels, int w, int h, const json &point,
                           Color tint) {
    const auto &position = point["position"];
    const double sx = std::max(1, w - 1), sy = std::max(1, h - 1), x = position[0].get<double>(),
                 y = position[1].get<double>();
    const auto kind = SkeletonAnnotation::markerKind(point);
    double angle = 0;
    if (kind != "point" && SkeletonAnnotation::hasDirection(point)) {
        const auto &d = point["direction"];
        const double ax = d["from"][0].get<double>(), ay = d["from"][1].get<double>();
        const double bx = d["to"][0].get<double>(), by = d["to"][1].get<double>();
        const double dx = (bx - ax) * sx, dy = (by - ay) * sy, length = std::hypot(dx, dy);
        // Directions are independent 2D endpoints, never inferred from a parent.
        angle = std::atan2(dy, dx);
        line(pixels, w, h, ax, ay, bx, by, tint);
        const double radius = 2;
        line(pixels, w, h, ax - radius / sx, ay - radius / sy, ax + radius / sx, ay - radius / sy,
             tint);
        line(pixels, w, h, ax + radius / sx, ay - radius / sy, ax + radius / sx, ay + radius / sy,
             tint);
        line(pixels, w, h, ax + radius / sx, ay + radius / sy, ax - radius / sx, ay + radius / sy,
             tint);
        line(pixels, w, h, ax - radius / sx, ay + radius / sy, ax - radius / sx, ay - radius / sy,
             tint);
        if (length > 0) {
            const double size = std::min(6., length * .4), ux = dx / length, uy = dy / length;
            line(pixels, w, h, bx, by, bx - (ux + uy * .55) * size / sx,
                 by - (uy - ux * .55) * size / sy, tint);
            line(pixels, w, h, bx, by, bx - (ux - uy * .55) * size / sx,
                 by - (uy + ux * .55) * size / sy, tint);
        }
    }
    const double cosine = std::cos(angle), sine = std::sin(angle);
    auto stroke = [&](double ax, double ay, double bx, double by) {
        line(pixels, w, h, x + (ax * cosine - ay * sine) / sx, y + (ax * sine + ay * cosine) / sy,
             x + (bx * cosine - by * sine) / sx, y + (bx * sine + by * cosine) / sy, tint);
    };
    if (kind == "hand") {
        stroke(-2, -3, 2, -3);
        stroke(2, -3, 2, 3);
        stroke(2, 3, -2, 3);
        stroke(-2, 3, -2, -3);
        for (int finger = -3; finger <= 3; finger += 2)
            stroke(2, finger, 5, finger);
        stroke(-1, 3, 2, 5);
    } else if (kind == "foot") {
        stroke(-4, -2, -4, 2);
        stroke(-4, 2, 2, 3);
        stroke(2, 3, 5, 1);
        stroke(5, 1, 5, -2);
        stroke(5, -2, 1, -3);
        stroke(1, -3, -4, -2);
        stroke(-2, -2, -2, 2);
    } else {
        line(pixels, w, h, x - 1. / w, y, x + 1. / w, y, tint);
        line(pixels, w, h, x, y - 1. / h, x, y + 1. / h, tint);
    }
}
inline void geometry(std::vector<uint8_t> &pixels, int w, int h, const json &annotation) {
    if (w <= 0 || h <= 0 || size_t(w) > std::numeric_limits<size_t>::max() / size_t(h) / 3 ||
        pixels.size() != size_t(w) * h * 3 || !annotation.contains("entities"))
        return;
    std::unordered_map<std::string, std::array<double, 2>> centers;
    size_t i = 0;
    for (const auto &e : annotation["entities"]) {
        const auto tint = color(i++);
        if (e.contains("bbox")) {
            const auto &b = e["bbox"];
            const double x = b[0].get<double>(), y = b[1].get<double>(), xx = b[2].get<double>(),
                         yy = b[3].get<double>();
            line(pixels, w, h, x, y, xx, y, tint);
            line(pixels, w, h, xx, y, xx, yy, tint);
            line(pixels, w, h, xx, yy, x, yy, tint);
            line(pixels, w, h, x, yy, x, y, tint);
            if (e.contains("id"))
                centers[e["id"].get<std::string>()] = {(x + xx) * .5, (y + yy) * .5};
        }
    }
    if (annotation.contains("relations"))
        for (const auto &r : annotation["relations"]) {
            const auto a = centers.find(r.value("subject", std::string())),
                       b = centers.find(r.value("object", std::string()));
            if (a != centers.end() && b != centers.end())
                line(pixels, w, h, a->second[0], a->second[1], b->second[0], b->second[1],
                     {255, 245, 90});
        }
    i = 0;
    for (const auto &e : annotation["entities"]) {
        const auto tint = color(i++);
        if (!e.contains("skeleton") || !e["skeleton"].contains("points"))
            continue;
        const auto &s = e["skeleton"];
        std::unordered_map<std::string, std::array<double, 2>> points;
        for (const auto &p : s["points"])
            if (p.contains("name") && p.contains("position") && !p["position"].is_null())
                points[p["name"].get<std::string>()] = {p["position"][0].get<double>(),
                                                        p["position"][1].get<double>()};
        auto connect = [&](const std::string &a, const std::string &b) {
            if (points.count(a) && points.count(b))
                line(pixels, w, h, points.at(a)[0], points.at(a)[1], points.at(b)[0],
                     points.at(b)[1], tint);
        };
        for (const auto &p : s["points"]) {
            if (!p.contains("name"))
                continue;
            const auto name = p["name"].get<std::string>();
            if (!points.count(name))
                continue;
            const auto v = points.at(name);
            skeletonMarker(pixels, w, h, p, tint);
            if (p.contains("parent") && p["parent"].is_string())
                connect(name, p["parent"].get<std::string>());
            if (p.contains("entities"))
                for (const auto &id : p["entities"])
                    if (centers.count(id.get<std::string>())) {
                        const auto c = centers.at(id.get<std::string>());
                        line(pixels, w, h, v[0], v[1], c[0], c[1], {255, 120, 170});
                    }
        }
        if (s.contains("edges"))
            for (const auto &edge : s["edges"])
                if (SkeletonAnnotation::hasEdgeEndpoints(edge))
                    connect(edge["from"].get<std::string>(), edge["to"].get<std::string>());
        // Same five landmark triangles as Annotor: a wireframe, not a face mask.
        std::unordered_map<std::string, std::unordered_map<std::string, const json *>> faces;
        for (const auto &p : s["points"]) {
            const auto feature = SkeletonAnnotation::facialFeature(p);
            if (feature.empty() || !p.contains("parent") || !p["parent"].is_string())
                continue;
            auto &face = faces[p["parent"].get<std::string>()];
            auto found = face.find(feature);
            if (found == face.end())
                face.emplace(feature, &p);
            else
                found->second = nullptr;
        }
        static const std::array<std::array<const char *, 3>, 5> topology = {
            {{"ear_left", "eye_left", "nose"},
             {"eye_left", "eye_right", "nose"},
             {"eye_right", "ear_right", "nose"},
             {"ear_left", "nose", "mouth"},
             {"nose", "ear_right", "mouth"}}};
        for (const auto &group : faces) {
            if (std::none_of(s["points"].begin(), s["points"].end(), [&](const json &p) {
                    return p.value("name", std::string()) == group.first;
                }))
                continue;
            for (const auto &triangle : topology) {
                std::array<std::array<double, 2>, 3> vertices{};
                bool placed = true;
                for (size_t index = 0; index < 3; ++index) {
                    const auto found = group.second.find(triangle[index]);
                    if (found == group.second.end() || !found->second ||
                        !found->second->contains("position") ||
                        (*found->second)["position"].is_null()) {
                        placed = false;
                        break;
                    }
                    const auto &p = (*found->second)["position"];
                    vertices[index] = {p[0].get<double>(), p[1].get<double>()};
                }
                if (!placed)
                    continue;
                const auto &a = vertices[0];
                const auto &b = vertices[1];
                const auto &c = vertices[2];
                if (std::abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-8)
                    continue;
                for (size_t index = 0; index < 3; ++index) {
                    const auto &from = vertices[index];
                    const auto &to = vertices[(index + 1) % 3];
                    line(pixels, w, h, from[0], from[1], to[0], to[1], tint);
                }
            }
        }
    }
}
inline std::string legend(const json &annotation) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "annotations: ";
    size_t i = 0;
    for (const auto &e : annotation["entities"]) {
        const auto tint = color(i++);
        out << e.value("id", std::string()) << " RGB(" << int(tint[0]) << "," << int(tint[1]) << ","
            << int(tint[2]) << ") ";
        if (e.contains("skeleton") && e["skeleton"].contains("points")) {
            out << "skeleton=" << e["skeleton"].value("name", std::string()) << " ";
            for (const auto &p : e["skeleton"]["points"]) {
                const auto marker = SkeletonAnnotation::markerKind(p),
                           feature = SkeletonAnnotation::facialFeature(p);
                out << p.value("name", std::string()) << " role=" << SkeletonAnnotation::role(p)
                    << " marker=" << marker;
                if (p.contains("stance"))
                    out << " stance=" << p["stance"].get<std::string>();
                if (!feature.empty())
                    out << " facial_feature=" << feature;
                if (p.contains("parent") && p["parent"].is_string())
                    out << "->" << p["parent"].get<std::string>();
                if (p.contains("entities"))
                    for (const auto &id : p["entities"])
                        out << "=>" << id.get<std::string>();
                if (marker != "point" && SkeletonAnnotation::hasDirection(p)) {
                    const auto &d = p["direction"];
                    out << " direction2d from(" << d["from"][0].get<double>() << ","
                        << d["from"][1].get<double>() << ") to(" << d["to"][0].get<double>() << ","
                        << d["to"][1].get<double>() << ")";
                    if (marker == "hand")
                        out << " wrist->fingers";
                    else if (marker == "foot")
                        out << " heel->toes";
                }
                out << "; ";
            }
            out << "coordinates=normalized_full_image_2d; left/right=character_anatomical; face_mesh=landmark_wireframe; ";
        }
    }
    if (annotation.contains("relations"))
        for (const auto &r : annotation["relations"])
            out << r.value("subject", std::string()) << " " << r.value("predicate", std::string())
                << " " << r.value("object", std::string()) << "; ";
    return out.str();
}

template <class Frame>
void decorate(std::vector<Frame> &frames, const json &annotation, const json &config, int image_w,
              int image_h) {
    if (!annotation.is_object() || !annotation.contains("entities") ||
        annotation["entities"].empty())
        return;
    SkeletonAnnotation::validate(annotation);
    // Native spatial taps may be stretched to square for presentation. Their
    // sampled vectors are resized with the pixels, so normalized coordinates
    // stay aligned even when the display aspect differs from the image.
    (void)image_w;
    (void)image_h;
    const auto annotation_legend = legend(annotation);
    std::map<std::pair<int, int>, BBoxSupervision::Weights> weight_grids;
    auto weights_for = [&](int w, int h) -> const BBoxSupervision::Weights & {
        const auto key = std::make_pair(w, h);
        const auto found = weight_grids.find(key);
        if (found != weight_grids.end())
            return found->second;
        return weight_grids
            .emplace(key, BBoxSupervision::makeWeights(
                              &annotation, w, h, 1, BBoxSupervision::Layout::HWC,
                              config.value("bbox_loss_weight", 1.f), &config))
            .first->second;
    };
    const Frame *source = nullptr;
    for (const auto &f : frames)
        if (spatialOutput(f.label) && lower(f.label).find("resdiff_abs") == std::string::npos &&
            f.w > 0 && f.h > 0 && f.tensor_sample_channels >= 2 &&
            f.tensor_values.size() == size_t(f.w) * f.h * f.tensor_sample_channels) {
            if (!source || f.tensor_sample_channels >= source->tensor_sample_channels)
                source = &f;
        }
    Frame correspondence, impact;
    bool have_diff = false;
    for (const auto &f : frames)
        if (f.label.find("resdiff_abs") != std::string::npos) {
            correspondence.w = f.w;
            correspondence.h = f.h;
            correspondence.label =
                f.label.substr(0, f.label.find("resdiff_abs")) + "annotation_features";
            have_diff = true;
            break;
        }
    if (have_diff) {
        correspondence.channels = 3;
        correspondence.pixels.assign(size_t(correspondence.w) * correspondence.h * 3, 0);
        correspondence.tensor_info =
            "Feature correspondence (cosine region prototype; not causal attribution). " +
            annotation_legend;
        if (source) {
            const int channels = source->tensor_sample_channels;
            std::vector<std::vector<double>> prototypes;
            std::vector<size_t> entity_colors;
            size_t entity_index = 0;
            for (const auto &e : annotation["entities"]) {
                const size_t index = entity_index++;
                if (!e.contains("bbox"))
                    continue;
                const auto &b = e["bbox"];
                const double bx = b[0].template get<double>(), by = b[1].template get<double>(),
                             bxx = b[2].template get<double>(), byy = b[3].template get<double>();
                std::vector<double> prototype(channels, 0);
                double count = 0;
                for (int y = 0; y < source->h; ++y)
                    for (int x = 0; x < source->w; ++x) {
                        const double px = (x + .5) / source->w, py = (y + .5) / source->h;
                        if (px < bx || px > bxx || py < by || py > byy)
                            continue;
                        for (int c = 0; c < channels; ++c) {
                            prototype[c] +=
                                source->tensor_values[(size_t(y) * source->w + x) * channels + c];
                        }
                        ++count;
                    }
                if (count == 0) {
                    const int x = std::min(
                                  source->w - 1,
                                  int((b[0].get<double>() + b[2].get<double>()) * .5 * source->w)),
                              y = std::min(
                                  source->h - 1,
                                  int((b[1].get<double>() + b[3].get<double>()) * .5 * source->h));
                    for (int c = 0; c < channels; ++c)
                        prototype[c] =
                            source->tensor_values[(size_t(y) * source->w + x) * channels + c];
                    count = 1;
                }
                double norm = 0;
                for (double &v : prototype) {
                    v /= count;
                    norm += v * v;
                }
                if (norm <= 1e-20 || !std::isfinite(norm))
                    continue;
                norm = std::sqrt(norm);
                for (double &v : prototype)
                    v /= norm;
                prototypes.push_back(std::move(prototype));
                entity_colors.push_back(index);
            }
            std::unordered_map<std::string, size_t> prototype_by_id;
            for (size_t i = 0; i < entity_colors.size(); ++i)
                if (annotation["entities"][entity_colors[i]].contains("id"))
                    prototype_by_id[annotation["entities"][entity_colors[i]]["id"]
                                        .template get<std::string>()] = i;
            std::ostringstream scores;
            scores << std::fixed << std::setprecision(3);
            if (annotation.contains("relations"))
                for (const auto &r : annotation["relations"]) {
                    const auto a = r.value("subject", std::string()),
                               b = r.value("object", std::string());
                    if (!prototype_by_id.count(a) || !prototype_by_id.count(b))
                        continue;
                    double score = 0;
                    for (int c = 0; c < channels; ++c)
                        score += prototypes[prototype_by_id.at(a)][c] *
                                 prototypes[prototype_by_id.at(b)][c];
                    scores << " region_cos(" << a << "," << b << ")=" << score;
                }
            for (const auto &e : annotation["entities"])
                if (e.contains("skeleton") && e["skeleton"].contains("points"))
                    for (const auto &p : e["skeleton"]["points"]) {
                        if (!p.contains("name") || !p.contains("position") ||
                            p["position"].is_null())
                            continue;
                        std::vector<std::string> targets;
                        if (e.contains("id"))
                            targets.push_back(e["id"].template get<std::string>());
                        if (p.contains("entities"))
                            for (const auto &id : p["entities"])
                                targets.push_back(id.template get<std::string>());
                        const int x = std::min(
                                      source->w - 1,
                                      int(p["position"][0].template get<double>() * source->w)),
                                  y = std::min(
                                      source->h - 1,
                                      int(p["position"][1].template get<double>() * source->h));
                        double norm = 0;
                        for (int c = 0; c < channels; ++c) {
                            const double v =
                                source->tensor_values[(size_t(y) * source->w + x) * channels + c];
                            norm += v * v;
                        }
                        if (norm <= 1e-20 || !std::isfinite(norm))
                            continue;
                        norm = std::sqrt(norm);
                        for (const auto &id : targets)
                            if (prototype_by_id.count(id)) {
                                double score = 0;
                                for (int c = 0; c < channels; ++c)
                                    score +=
                                        prototypes[prototype_by_id.at(id)][c] *
                                        source
                                            ->tensor_values[(size_t(y) * source->w + x) * channels +
                                                            c] /
                                        norm;
                                scores << " point_cos(" << p["name"].template get<std::string>()
                                       << "->" << id << ")=" << score;
                            }
                    }
            correspondence.tensor_info += scores.str();
            correspondence.tensor_sample_channels = 1;
            correspondence.tensor_values.assign(size_t(correspondence.w) * correspondence.h, 0);
            correspondence.tensor_info += " source=" + source->label +
                                          " sampled_channels=" + std::to_string(channels) +
                                          " valid_regions=" + std::to_string(prototypes.size());
            // Each displayed pixel refers to a sampled source vector. Evaluate
            // that vector once, then reuse the exact score/color on upscaling.
            const size_t area = size_t(source->w) * source->h;
            std::vector<uint8_t> sampled(area, 0), valid(area, 0);
            std::vector<float> sample_scores(area, 0);
            std::vector<Color> sample_colors(area);
            for (int y = 0; y < correspondence.h; ++y)
                for (int x = 0; x < correspondence.w; ++x) {
                    const int sx = std::min(source->w - 1, x * source->w / correspondence.w),
                              sy = std::min(source->h - 1, y * source->h / correspondence.h);
                    const size_t cell = size_t(sy) * source->w + sx;
                    if (!sampled[cell]) {
                        sampled[cell] = 1;
                        double norm = 0;
                        for (int c = 0; c < channels; ++c) {
                            const double v = source->tensor_values[cell * channels + c];
                            norm += v * v;
                        }
                        if (norm > 1e-20 && std::isfinite(norm) && !prototypes.empty()) {
                            norm = std::sqrt(norm);
                            double best = -2;
                            size_t winner = 0;
                            for (size_t i = 0; i < prototypes.size(); ++i) {
                                double score = 0;
                                for (int c = 0; c < channels; ++c)
                                    score += prototypes[i][c] *
                                             source->tensor_values[cell * channels + c] / norm;
                                if (score > best) {
                                    best = score;
                                    winner = i;
                                }
                            }
                            sample_scores[cell] = float(std::clamp(best, -1., 1.));
                            const auto tint = color(entity_colors[winner]);
                            const double alpha = (best + 1) * .5;
                            for (int c = 0; c < 3; ++c)
                                sample_colors[cell][c] =
                                    uint8_t(std::clamp(alpha, 0., 1.) * tint[c]);
                            valid[cell] = 1;
                        }
                    }
                    if (!valid[cell])
                        continue;
                    const size_t p = size_t(y) * correspondence.w + x;
                    correspondence.tensor_values[p] = sample_scores[cell];
                    for (int c = 0; c < 3; ++c)
                        correspondence.pixels[p * 3 + c] = sample_colors[cell][c];
                }
        } else
            correspondence.tensor_info +=
                " No aligned raw spatial features available; geometry only.";
        geometry(correspondence.pixels, correspondence.w, correspondence.h, annotation);
        impact.w = correspondence.w;
        impact.h = correspondence.h;
        impact.channels = 3;
        impact.label =
            correspondence.label.substr(0, correspondence.label.find("annotation_features")) +
            "annotation_impact";
        const auto &weights = weights_for(impact.w, impact.h);
        impact.tensor_values = weights.values.empty()
                                   ? std::vector<float>(size_t(impact.w) * impact.h, 1.f)
                                   : weights.values;
        impact.tensor_sample_channels = 1;
        impact.pixels.resize(size_t(impact.w) * impact.h * 3);
        for (size_t p = 0; p < impact.tensor_values.size(); ++p) {
            const double weight = impact.tensor_values[p];
            const double alpha = std::min(1., std::abs(weight - 1.) / (1. + std::abs(weight - 1.)));
            const Color tint = weight >= 1 ? Color{255, 130, 40} : Color{60, 155, 255};
            for (int c = 0; c < 3; ++c)
                impact.pixels[p * 3 + c] = uint8_t((1 - alpha) * 80 + alpha * tint[c]);
        }
        impact.tensor_info =
            "Regional loss weights projected on this tap grid (neutral=1; orange>1; blue<1); strength=" +
            std::to_string(weights.strength) + ". Not causal attribution. " + annotation_legend;
        geometry(impact.pixels, impact.w, impact.h, annotation);
    }
    for (auto &f : frames) {
        if (!spatialOutput(f.label) || f.w <= 0 || f.h <= 0)
            continue;
        const auto &weights = weights_for(f.w, f.h);
        auto paint = [&](std::vector<uint8_t> &pixels, int c) {
            if (pixels.empty())
                return;
            rgb(pixels, f.w, f.h, c);
            if (pixels.empty())
                return;
            for (size_t p = 0; p < weights.values.size(); ++p) {
                const double alpha =
                    .2 * std::max(0., std::min(1., double(weights.values[p]) - 1.));
                for (int k = 0; k < 3; ++k)
                    pixels[p * 3 + k] =
                        uint8_t((1 - alpha) * pixels[p * 3 + k] + alpha * Color{255, 130, 40}[k]);
            }
            geometry(pixels, f.w, f.h, annotation);
        };
        const int real_channels =
            f.pixels_real.empty() ? 0 : int(f.pixels_real.size() / (size_t(f.w) * f.h));
        paint(f.pixels, f.channels);
        paint(f.pixels_real, real_channels);
        f.channels = 3;
        f.tensor_info +=
            " " + annotation_legend +
            " orange=regional loss emphasis; bbox_loss_weight=" + std::to_string(weights.strength) +
            " (not causal attribution)";
    }
    if (have_diff) {
        const auto it = std::find_if(frames.begin(), frames.end(), [](const Frame &f) {
            return f.label.find("resdiff_abs") != std::string::npos;
        });
        const auto index = static_cast<size_t>(it - frames.begin());
        frames.insert(frames.begin() + index + 1, std::move(correspondence));
        frames.insert(frames.begin() + index + 2, std::move(impact));
    }
}
}
