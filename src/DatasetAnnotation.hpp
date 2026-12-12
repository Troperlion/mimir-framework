#pragma once

#include "include/json.hpp"
#include "training/SkeletonAnnotation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

// A partial mask carries metadata but cannot yet supervise a spatial region.
inline bool datasetAnnotationHasMaskGeometry(const nlohmann::json &mask) {
    if (!mask.is_object())
        throw std::runtime_error("Dataset annotation: mask must be an object");
    if (mask.contains("type") && (!mask["type"].is_string() || mask["type"] != "polygon"))
        throw std::runtime_error("Dataset annotation: mask type must be polygon");
    if (mask.contains("points") && !mask["points"].is_array())
        throw std::runtime_error("Dataset annotation: mask points must be an array");
    return mask.contains("type") && mask.contains("points");
}

inline std::array<double, 4> datasetAnnotationMaskBounds(const nlohmann::json &mask) {
    auto require = [](bool condition, const std::string &reason) {
        if (!condition)
            throw std::runtime_error("Dataset annotation: mask " + reason);
    };
    require(mask.is_object() && mask.value("type", std::string()) == "polygon",
            "type must be polygon");
    require(mask.contains("points") && mask["points"].is_array() && mask["points"].size() >= 3,
            "requires at least three points");
    std::array<double, 4> bounds{
        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    double twice_area = 0.0;
    const auto &points = mask["points"];
    for (size_t i = 0; i < points.size(); ++i) {
        const auto &point = points[i];
        require(point.is_array() && point.size() == 2 && point[0].is_number() &&
                    point[1].is_number(),
                "point must be [x,y]");
        const double x = point[0].get<double>(), y = point[1].get<double>();
        require(std::isfinite(x) && std::isfinite(y) && x >= 0 && x <= 1 && y >= 0 && y <= 1,
                "point outside [0,1]");
        bounds[0] = std::min(bounds[0], x);
        bounds[1] = std::min(bounds[1], y);
        bounds[2] = std::max(bounds[2], x);
        bounds[3] = std::max(bounds[3], y);
        const auto &next = points[(i + 1) % points.size()];
        require(next.is_array() && next.size() == 2 && next[0].is_number() && next[1].is_number(),
                "point must be [x,y]");
        twice_area += x * next[1].get<double>() - next[0].get<double>() * y;
    }
    require(std::isfinite(twice_area) && std::abs(twice_area) > 1e-10,
            "polygon must have non-zero area");
    return bounds;
}

// Editor bookkeeping is never a training modality (nor a cache input).
inline bool isDatasetInternalFile(const std::filesystem::path &path) {
    const auto name = path.filename().string();
    return name == ".annotation_state.json" || name == ".annotation_state.lock" ||
           name == "dataset_cache.json" || name.rfind(".annotation-tmp-", 0) == 0;
}

// A sidecar may intentionally contain no labels at all. Preserve unrelated
// legacy JSON documents as raw text modalities.
inline bool isDatasetAnnotationDocument(const nlohmann::json &document) {
    if (!document.is_object())
        return false;
    if (document.empty())
        return true;
    for (const char *key : {"image", "captions", "entities", "attributes", "relations", "identity",
                            "character", "lighting", "composition", "quality"})
        if (document.contains(key))
            return true;
    return false;
}

// Keep the complete document and raw primary caption intact. Training may prepend
// grounded subject/predicate/object triplets for text-conditioned vision models.
// Missing fields are intentional partial supervision, including an absent caption.
// Validate the values supplied without requiring the rest of the annotation.
inline std::string datasetAnnotationCaption(const nlohmann::json &a,
                                            const std::string &image_file) {
    auto require = [](bool condition, const std::string &reason) {
        if (!condition)
            throw std::runtime_error("Dataset annotation: " + reason);
    };
    require(a.is_object(), "object required");
    if (a.contains("image")) {
        require(a["image"].is_string(), "image must be a filename");
        require(a["image"].get<std::string>() ==
                    std::filesystem::path(image_file).filename().string(),
                "image filename mismatch");
    }
    std::string primary;
    if (a.contains("captions")) {
        const auto &captions = a["captions"];
        require(captions.is_object(), "captions must be an object");
        if (captions.contains("primary")) {
            require(captions["primary"].is_string(), "captions.primary must be a string");
            primary = captions["primary"].get<std::string>();
        }
        if (captions.contains("alternatives")) {
            require(captions["alternatives"].is_array(), "captions.alternatives must be an array");
            for (const auto &v : captions["alternatives"])
                require(v.is_string(), "alternative must be a string");
        }
    }
    for (const char *key : {"entities", "attributes", "relations"}) {
        if (a.contains(key))
            require(a[key].is_array(), std::string(key) + " must be an array");
    }
    std::unordered_set<std::string> ids;
    if (a.contains("entities"))
        for (const auto &e : a["entities"]) {
            require(e.is_object(), "entity must be an object");
            for (const char *key : {"id", "phrase", "role"})
                if (e.contains(key))
                    require(e[key].is_string(), std::string("invalid entity.") + key);
            if (e.contains("id") && !e["id"].get<std::string>().empty())
                require(ids.insert(e["id"].get<std::string>()).second, "duplicate entity id");
            if (e.contains("bbox")) {
                const auto &b = e["bbox"];
                require(b.is_array() && b.size() == 4, "bbox must contain four coordinates");
                for (const auto &v : b) {
                    require(v.is_number(), "bbox coordinate must be numeric");
                    const double n = v.get<double>();
                    require(std::isfinite(n) && n >= 0 && n <= 1, "bbox coordinate outside [0,1]");
                }
                require(b[0].get<double>() < b[2].get<double>() &&
                            b[1].get<double>() < b[3].get<double>(),
                        "empty or inverted bbox");
            }
            if (e.contains("mask") && datasetAnnotationHasMaskGeometry(e["mask"]))
                (void)datasetAnnotationMaskBounds(e["mask"]);
            if (e.contains("track")) {
                const auto &track = e["track"];
                require(track.is_object(), "track must be an object");
                for (const char *key : {"id", "name"})
                    if (track.contains(key))
                        require(track[key].is_string(), "invalid tracked identity");
            }
            if (e.contains("ocr")) {
                const auto &ocr = e["ocr"];
                require(ocr.is_object(), "OCR must be an object");
                for (const char *key :
                     {"text", "translation", "source_language", "target_language"})
                    if (ocr.contains(key))
                        require(ocr[key].is_string(), "invalid OCR field");
                if (ocr.contains("tags")) {
                    require(ocr["tags"].is_array(), "OCR tags must be an array");
                    for (const auto &tag : ocr["tags"])
                        require(tag.is_string(), "invalid OCR tag");
                }
            }
        }
    auto stringField = [&](const nlohmann::json &v, const char *key) {
        require(v.is_object(), "metadata must be an object");
        if (!v.contains(key))
            return std::string();
        require(v[key].is_string(), std::string("invalid ") + key);
        return v[key].get<std::string>();
    };
    if (a.contains("attributes"))
        for (const auto &v : a["attributes"]) {
            stringField(v, "entity");
            stringField(v, "property");
            stringField(v, "value");
        }
    if (a.contains("relations"))
        for (const auto &v : a["relations"]) {
            stringField(v, "subject");
            stringField(v, "object");
            stringField(v, "predicate");
        }
    if (a.contains("lighting"))
        for (const char *key : {"description", "source", "target"})
            stringField(a["lighting"], key);
    if (a.contains("composition"))
        stringField(a["composition"], "description");
    if (a.contains("identity")) {
        const auto &identity = a["identity"];
        require(identity.is_object(), "identity must be an object");
        stringField(identity, "name");
        stringField(identity, "work");
    }
    if (a.contains("character")) {
        require(a["character"].is_object(), "character must be an object");
        for (const char *key : {"species", "locomotion_category", "anatomy"})
            if (a["character"].contains(key))
                require(a["character"][key].is_string(), std::string("invalid character.") + key);
    }
    if (a.contains("quality")) {
        const auto &q = a["quality"];
        require(q.is_object(), "quality must be an object");
        for (const char *key : {"caption_verified", "relations_verified"}) {
            require(!q.contains(key) || q[key].is_boolean(), std::string("invalid quality.") + key);
        }
    }
    SkeletonAnnotation::validate(a);
    return primary;
}

// Keep masks as first-class entities while adding their derived bounds for
// consumers that still use box-based relations or rendering.
inline nlohmann::json parseDatasetAnnotation(const nlohmann::json &document,
                                             const std::string &image_file) {
    (void)datasetAnnotationCaption(document, image_file);
    nlohmann::json parsed = document;
    if (parsed.contains("entities"))
        for (auto &entity : parsed["entities"]) {
            if (entity.contains("mask") && datasetAnnotationHasMaskGeometry(entity["mask"]))
                entity["bbox"] = datasetAnnotationMaskBounds(entity["mask"]);
        }
    return parsed;
}
