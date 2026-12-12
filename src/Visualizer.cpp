#include "viz/ComponentUsageTree.hpp"
#include "viz/BrandAssets.hpp"
#include "viz/ModelMetricsTable.hpp"
#include "viz/ComponentUsage.hpp"
#include "viz/WorkbenchTheme.hpp"
#include "viz/UiPrimitives.hpp"
#include "viz/MeasuredTextWrap.hpp"
#include "viz/ReconstructionLossSelection.hpp"
#include "viz/ValidationFeedback.hpp"
#include "viz/WorkbenchLayout.hpp"
#include "viz/CommandCardLayout.hpp"
#include "viz/LatentSpaceExport.hpp"
#include "viz/OrganicNetwork.hpp"
#include "viz/LiveWeightDynamics.hpp"
#include "viz/SynapseGeometry.hpp"
#include "viz/Heatspots.hpp"
#include "Visualizer.hpp"
#include "viz/TipDetails.hpp"
#include <set>
#include "viz/DatasetBBoxBadge.hpp"
#include "viz/FeatureProbe.hpp"
#include "viz/LumenOutputRole.hpp"
#include "viz/ModelGraphLanes.hpp"
#include "viz/DrawDatasetBBoxOverlay.hpp"
#include "Model.hpp"
#include "LayerTypes.hpp"
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <unordered_map>
#include <cctype>
#include <filesystem>
#include <limits>
#include <functional>

static const char *kVizUISettingsFile = "viz_ui_settings.json";

namespace {
static inline vizgfx::FloatRect make_rect(float x, float y, float w, float h) {
    return vizgfx::FloatRect(vizgfx::Vector2f(x, y), vizgfx::Vector2f(w, h));
}

static vizgfx::Color detection_heatmap_color(float score) {
    static const std::array<vizgfx::Color, 5> heatmap = {
        vizgfx::Color(45, 70, 210), vizgfx::Color(25, 190, 235), vizgfx::Color(70, 225, 130),
        vizgfx::Color(250, 215, 55), vizgfx::Color(235, 55, 45)};
    const float scaled = std::clamp(score, 0.0f, 1.0f) * static_cast<float>(heatmap.size() - 1);
    const size_t lower = static_cast<size_t>(scaled);
    const size_t upper = std::min(lower + 1, heatmap.size() - 1);
    const float mix = scaled - static_cast<float>(lower);
    const auto channel = [mix](uint8_t from, uint8_t to) {
        return static_cast<uint8_t>(std::lround(
            static_cast<float>(from) + (static_cast<float>(to) - static_cast<float>(from)) * mix));
    };
    return vizgfx::Color(channel(heatmap[lower].r, heatmap[upper].r),
                         channel(heatmap[lower].g, heatmap[upper].g),
                         channel(heatmap[lower].b, heatmap[upper].b));
}

struct ParsedVizLabel {
    std::string raw;
    std::string path;
    std::string extra;
    std::vector<std::string> parts;

    std::string model;
    std::string layer_path;
    std::string layer_type;
    std::string tag;        // ex: DS/OUT/VAL/PRE/ACT/?
    std::string headline;   // ex: Dataset / Sortie / Validation / Prétraitement / Activations
    std::string short_text; // ex: unet2d/down_0/conv_in
};

static std::vector<std::string> split(const std::string &s, char delim) {
    std::vector<std::string> out;
    std::string cur;
    cur.reserve(s.size());
    for (const char c : s) {
        if (c == delim) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

static std::string trim(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r'))
        ++b;
    if (b >= s.size())
        return std::string();
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r'))
        --e;
    return s.substr(b, e - b);
}

static std::string clamp_text_end(const std::string &s, size_t max_chars) {
    if (max_chars == 0)
        return std::string();
    if (s.size() <= max_chars)
        return s;
    if (max_chars <= 3)
        return s.substr(0, max_chars);
    return s.substr(0, max_chars - 3) + "...";
}

static std::string format_decimal(double v, int max_decimals = 8) {
    if (!std::isfinite(v)) {
        if (std::isnan(v))
            return "nan";
        return (v > 0.0) ? "inf" : "-inf";
    }

    const double av = std::fabs(v);
    int prec = 0;
    if (av >= 1000.0)
        prec = 0;
    else if (av >= 100.0)
        prec = 1;
    else if (av >= 1.0)
        prec = 3;
    else if (av >= 0.01)
        prec = 5;
    else
        prec = std::min(max_decimals, 8);

    std::ostringstream ss;
    ss.setf(std::ios::fixed);
    ss << std::setprecision(std::max(0, prec)) << v;
    std::string s = ss.str();

    if (prec > 0) {
        while (!s.empty() && s.back() == '0')
            s.pop_back();
        if (!s.empty() && s.back() == '.')
            s.pop_back();
        if (s.empty())
            s = "0";
    }

    return s;
}

static std::string basename_like(const std::string &p) {
    if (p.empty())
        return p;
    const size_t pos = p.find_last_of("/\\");
    if (pos == std::string::npos)
        return p;
    if (pos + 1 >= p.size())
        return p;
    return p.substr(pos + 1);
}

static bool contains_part(const std::vector<std::string> &parts, const std::string &needle) {
    return std::any_of(parts.begin(), parts.end(),
                       [&](const std::string &p) { return p == needle; });
}

static std::string join_parts(const std::vector<std::string> &parts, size_t start, size_t end) {
    if (end <= start || start >= parts.size())
        return {};
    end = std::min(end, parts.size());
    std::string out;
    for (size_t i = start; i < end; ++i) {
        if (parts[i].empty())
            continue;
        if (!out.empty())
            out += "/";
        out += parts[i];
    }
    return out;
}

static bool is_norm_type_name(const std::string &t) {
    return t == "BatchNorm1d" || t == "BatchNorm2d" || t == "InstanceNorm2d" || t == "GroupNorm" ||
           t == "LayerNorm" || t == "RMSNorm";
}

static bool is_activation_type_name(const std::string &t) {
    return t == "ReLU" || t == "LeakyReLU" || t == "GELU" || t == "GEGLU" || t == "SiLU" ||
           t == "Tanh" || t == "Sigmoid" || t == "Softmax" || t == "LogSoftmax" ||
           t == "Softplus" || t == "Mish" || t == "HardSigmoid" || t == "HardSwish";
}

static bool is_attention_type_name(const std::string &t) {
    return t == "SelfAttention" || t == "CrossAttention" || t == "MultiHeadAttention";
}

static bool is_upsample_type_name(const std::string &t) {
    return t == "ConvTranspose2d" || t == "UpsampleNearest" || t == "UpsampleBilinear" ||
           t == "UpsampleBicubic" || t == "PixelShuffle";
}

static std::string short_layer_type_name(const std::string &t) {
    if (t == "Conv2d")
        return "conv";
    if (t == "Conv3d")
        return "conv3d";
    if (t == "Conv4d")
        return "conv4d";
    if (t == "ConvTranspose2d")
        return "deconv";
    if (t == "DepthwiseConv2d")
        return "dwconv";
    if (t == "GroupNorm")
        return "gn";
    if (t == "LayerNorm")
        return "ln";
    if (t == "RMSNorm")
        return "rms";
    if (t == "BatchNorm1d" || t == "BatchNorm2d")
        return "bn";
    if (t == "InstanceNorm2d")
        return "in";
    if (t == "SelfAttention")
        return "attn";
    if (t == "CrossAttention")
        return "xattn";
    if (t == "MultiHeadAttention")
        return "mha";
    if (t == "Reparameterize")
        return "reparam";
    if (t == "UpsampleNearest")
        return "up";
    if (t == "UpsampleBilinear")
        return "upbil";
    if (t == "UpsampleBicubic")
        return "upbic";
    if (t == "PixelShuffle")
        return "pix";
    if (t == "Add")
        return "add";
    if (t == "Concat")
        return "cat";
    if (t == "Permute")
        return "perm";
    if (t == "Reshape" || t == "View")
        return "shape";
    if (t == "Identity")
        return "id";
    return {};
}

static const char *heatmap_palette_name(int palette_id) {
    switch (palette_id) {
    case 1:
        return "TURBO";
    case 2:
        return "INFERNO";
    case 3:
        return "VIRIDIS";
    default:
        return "CLASSIC";
    }
}

static std::vector<uint8_t> colorize_gray_heatmap_rgb(const std::vector<uint8_t> &gray,
                                                      int palette_id) {
    std::vector<uint8_t> rgb;
    rgb.resize(gray.size() * 3ULL);
    for (size_t i = 0; i < gray.size(); ++i) {
        const float t = static_cast<float>(gray[i]) / 255.0f;

        float r = 0.0f, g = 0.0f, b = 0.0f;
        if (palette_id == 1) {
            // TURBO (approximation polynomiale compacte)
            const float x = t;
            r = 34.61f + x * (1172.33f + x * (-10793.56f +
                                              x * (33300.12f + x * (-38394.49f + x * 14825.05f))));
            g = 23.31f +
                x * (557.33f + x * (1225.33f + x * (-3574.96f + x * (1073.77f + x * 707.56f))));
            b = 27.2f +
                x * (3211.1f + x * (-15327.97f + x * (27814.0f + x * (-22569.18f + x * 6838.66f))));
        } else if (palette_id == 2) {
            // INFERNO (anchors)
            const float c0r = 20.f, c0g = 11.f, c0b = 52.f;
            const float c1r = 121.f, c1g = 28.f, c1b = 109.f;
            const float c2r = 219.f, c2g = 82.f, c2b = 59.f;
            const float c3r = 250.f, c3g = 229.f, c3b = 107.f;
            if (t < 0.33f) {
                const float u = t / 0.33f;
                r = c0r + (c1r - c0r) * u;
                g = c0g + (c1g - c0g) * u;
                b = c0b + (c1b - c0b) * u;
            } else if (t < 0.66f) {
                const float u = (t - 0.33f) / 0.33f;
                r = c1r + (c2r - c1r) * u;
                g = c1g + (c2g - c1g) * u;
                b = c1b + (c2b - c1b) * u;
            } else {
                const float u = (t - 0.66f) / 0.34f;
                r = c2r + (c3r - c2r) * u;
                g = c2g + (c3g - c2g) * u;
                b = c2b + (c3b - c2b) * u;
            }
        } else if (palette_id == 3) {
            // VIRIDIS (anchors)
            const float c0r = 68.f, c0g = 1.f, c0b = 84.f;
            const float c1r = 59.f, c1g = 82.f, c1b = 139.f;
            const float c2r = 33.f, c2g = 145.f, c2b = 140.f;
            const float c3r = 253.f, c3g = 231.f, c3b = 37.f;
            if (t < 0.33f) {
                const float u = t / 0.33f;
                r = c0r + (c1r - c0r) * u;
                g = c0g + (c1g - c0g) * u;
                b = c0b + (c1b - c0b) * u;
            } else if (t < 0.66f) {
                const float u = (t - 0.33f) / 0.33f;
                r = c1r + (c2r - c1r) * u;
                g = c1g + (c2g - c1g) * u;
                b = c1b + (c2b - c1b) * u;
            } else {
                const float u = (t - 0.66f) / 0.34f;
                r = c2r + (c3r - c2r) * u;
                g = c2g + (c3g - c2g) * u;
                b = c2b + (c3b - c2b) * u;
            }
        } else {
            // CLASSIC: froid -> neutre -> chaud
            const float neg_r = 70.0f, neg_g = 120.0f, neg_b = 210.0f;
            const float mid_r = 175.0f, mid_g = 175.0f, mid_b = 175.0f;
            const float pos_r = 220.0f, pos_g = 65.0f, pos_b = 65.0f;
            if (t < 0.5f) {
                const float u = t / 0.5f;
                r = neg_r + (mid_r - neg_r) * u;
                g = neg_g + (mid_g - neg_g) * u;
                b = neg_b + (mid_b - neg_b) * u;
            } else {
                const float u = (t - 0.5f) / 0.5f;
                r = mid_r + (pos_r - mid_r) * u;
                g = mid_g + (pos_g - mid_g) * u;
                b = mid_b + (pos_b - mid_b) * u;
            }
        }

        const size_t base = i * 3ULL;
        rgb[base + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(r)), 0, 255));
        rgb[base + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(g)), 0, 255));
        rgb[base + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(b)), 0, 255));
    }
    return rgb;
}

static std::string strip_known_block_suffixes(const std::string &s) {
    if (s == "n" || s == "norm")
        return {};
    if (s == "bot_n")
        return "bot";
    if (s == "out_n")
        return "out";
    if (s.size() >= 2 && s[0] == 'n') {
        bool all_digits = true;
        for (size_t i = 1; i < s.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits)
            return {};
    }
    const std::array<std::string, 8> suffixes = {
        std::string("_norm"), std::string("_gn"),  std::string("_ln"),   std::string("_bn"),
        std::string("_in"),   std::string("_rms"), std::string("/norm"), std::string("/n")};
    for (const auto &suffix : suffixes) {
        if (s.size() > suffix.size() && s.rfind(suffix) == s.size() - suffix.size()) {
            return s.substr(0, s.size() - suffix.size());
        }
    }
    return s;
}

static std::string canonical_path_role(const std::string &s) {
    if (s.empty())
        return {};
    if (s == "self_attn" || s == "attn")
        return "attn";
    if (s == "cross_attn")
        return "xattn";
    if (s == "multi_attn")
        return "mha";
    if (s == "lm_head" || s == "classifier")
        return "head";
    if (s == "out_proj" || s == "text_proj" || s == "img_proj")
        return "proj";
    if (s == "final_ln" || s == "final_norm")
        return "final";
    if (s == "recon_to_hwc" || s == "out_to_hwc")
        return "out";
    if (s == "recon_chw" || s == "recon" || s == "out_concat" || s == "out_pack")
        return "out";
    if (s == "tok_emb")
        return "tok";
    if (s == "meanpool")
        return "pool";

    const std::array<std::pair<const char *, const char *>, 9> suffix_roles = {{
        {"_attn", "attn"},
        {"_proj", "proj"},
        {"_head", "head"},
        {"_out", "out"},
        {"_pool", "pool"},
        {"_norm", "norm"},
        {"_gn", "gn"},
        {"_ln", "ln"},
        {"_fc", "fc"},
    }};
    for (const auto &[suffix, role] : suffix_roles) {
        const std::string suf(suffix);
        if (s.size() > suf.size() && s.rfind(suf) == s.size() - suf.size()) {
            return role;
        }
    }

    return strip_known_block_suffixes(s);
}

static std::string find_label_anchor(const std::vector<std::string> &tail_parts,
                                     const std::string &alias, const std::string &role) {
    for (size_t i = tail_parts.size(); i > 0; --i) {
        const std::string token = canonical_path_role(tail_parts[i - 1]);
        if (token.empty())
            continue;
        if (!alias.empty() && token == alias)
            continue;
        if (!role.empty() && token == role)
            continue;
        if (token == "vec" || token == "act" || token == "id")
            continue;
        return token;
    }
    return {};
}

static std::string format_block_short_text(const std::vector<std::string> &tail_parts,
                                           const std::string &tag, const std::string &alias,
                                           const std::string &layer_type,
                                           const std::string &fallback) {
    const std::string role =
        canonical_path_role(tail_parts.empty() ? std::string() : tail_parts.back());
    const std::string anchor = find_label_anchor(tail_parts, alias, role);

    if (tag == "N" && !alias.empty()) {
        return anchor.empty() ? alias : (anchor + "/" + alias);
    }
    if (tag == "AT" && !alias.empty()) {
        return anchor.empty() ? alias : (anchor + "/" + alias);
    }
    if (tag == "LAT" && !alias.empty()) {
        return anchor.empty() ? alias : (anchor + "/" + alias);
    }

    if (role == "proj" || role == "head" || role == "out" || role == "pool") {
        return anchor.empty() ? role : (anchor + "/" + role);
    }
    if (role == "final") {
        if (!alias.empty() && (alias == "ln" || alias == "gn" || alias == "bn" || alias == "rms")) {
            return std::string("final/") + alias;
        }
        return "final";
    }
    if (role == "fc") {
        return anchor.empty() ? std::string("fc") : (anchor + "/fc");
    }

    std::vector<std::string> normalized;
    normalized.reserve(tail_parts.size());
    for (const auto &part : tail_parts) {
        const std::string token = canonical_path_role(part);
        if (!token.empty())
            normalized.push_back(token);
    }
    if (!normalized.empty()) {
        const size_t keep = std::min<size_t>(3, normalized.size());
        const size_t from = normalized.size() > keep ? (normalized.size() - keep) : 0;
        return join_parts(normalized, from, normalized.size());
    }

    (void)layer_type;
    return fallback;
}

static ParsedVizLabel parse_viz_label(const std::string &label_raw) {
    static thread_local std::unordered_map<std::string, ParsedVizLabel> label_cache;
    const auto it = label_cache.find(label_raw);
    if (it != label_cache.end()) {
        return it->second;
    }

    ParsedVizLabel out;
    out.raw = label_raw;

    // Convention: une partie "chemin" peut être suivie d'extra après " | ".
    // Ex: "vae_conv/input/dataset/rgb | /path/file.png"
    const std::string s = label_raw;
    const size_t bar = s.find("|");
    if (bar != std::string::npos) {
        out.path = trim(s.substr(0, bar));
        out.extra = trim(s.substr(bar + 1));
    } else {
        out.path = trim(s);
    }
    out.parts = split(out.path, '/');
    // Supprimer les segments vides.
    out.parts.erase(std::remove_if(out.parts.begin(), out.parts.end(),
                                   [](const std::string &p) { return p.empty(); }),
                    out.parts.end());

    out.model = out.parts.empty() ? std::string() : out.parts.front();

    auto find_idx = [&](const std::string &v) -> int {
        for (size_t i = 0; i < out.parts.size(); ++i) {
            if (out.parts[i] == v)
                return static_cast<int>(i);
        }
        return -1;
    };

    const int idx_input = find_idx("input");
    const int idx_output = find_idx("output");
    const int idx_val = std::max(find_idx("validation"), find_idx("val"));
    const int idx_blocks = find_idx("blocks");
    const bool is_activation = (!out.parts.empty() && out.parts.back() == "activation");

    auto is_activation_type = [&](const std::string &t) {
        return is_activation_type_name(LayerRegistry::normalize_type(t));
    };

    // Catégorisation heuristique (labels émis par LuaScripting + viz taps Model.cpp)
    // 1) Format viz taps: <model>/blocks/<path>/<LayerType> (ou .../<LayerType>/vec)
    if (idx_blocks >= 0) {
        // Déterminer le type (dernier segment, ou avant-dernier si suffixe /vec)
        std::string t = out.parts.empty() ? std::string() : out.parts.back();
        size_t drop = 1;
        if (t == "vec") {
            drop = 2;
            if (out.parts.size() >= 2)
                t = out.parts[out.parts.size() - 2];
        }

        out.layer_type = t;

        if (is_activation_type(t)) {
            out.tag = "ACT";
            out.headline = "Activations";
        } else if (is_norm_type_name(t)) {
            out.tag = "N";
            out.headline = "Norm";
        } else if (is_attention_type_name(t)) {
            out.tag = "AT";
            out.headline = "Attention";
        } else if (is_upsample_type_name(t)) {
            out.tag = "UP";
            out.headline = "Upsample";
        } else if (t == "Reparameterize") {
            out.tag = "LAT";
            out.headline = "Latent";
        } else if (t == "Add" || t == "Concat") {
            out.tag = "RES";
            out.headline = "Fusion";
        } else {
            out.tag = "L";
            out.headline = "Layer";
        }

        // Toute entree au format <model>/blocks/<layer>/<type> correspond a
        // un vrai noeud du graphe et porte le badge uniforme (L).
        out.tag = "L";
        out.headline = "Layer";

        const size_t start = static_cast<size_t>(idx_blocks + 1);
        const size_t end = (out.parts.size() > drop) ? (out.parts.size() - drop) : start;
        out.layer_path = join_parts(out.parts, start, end);

        std::vector<std::string> tail_parts;
        for (size_t i = start; i < end; ++i)
            tail_parts.push_back(out.parts[i]);

        const std::string alias = short_layer_type_name(t);
        out.short_text = format_block_short_text(tail_parts, out.tag, alias, t,
                                                 out.layer_path.empty() ? std::string("blocks")
                                                                        : out.layer_path);
        if (out.short_text.empty())
            out.short_text = out.layer_path.empty() ? std::string("blocks") : out.layer_path;
    } else if (idx_val >= 0) {
        out.tag = "VAL";
        out.headline = "Validation";
        std::string tail;
        for (size_t i = static_cast<size_t>(idx_val + 1); i < out.parts.size(); ++i) {
            if (!tail.empty())
                tail += "/";
            tail += out.parts[i];
        }
        out.short_text = tail.empty() ? std::string("validation") : tail;
    } else if (idx_output >= 0) {
        out.tag = "OUT";
        out.headline = "Sortie";
        std::string tail;
        for (size_t i = static_cast<size_t>(idx_output + 1); i < out.parts.size(); ++i) {
            if (!tail.empty())
                tail += "/";
            tail += out.parts[i];
        }
        out.short_text = tail.empty() ? std::string("output") : tail;
    } else if (idx_input >= 0) {
        // input/dataset vs input/* (prétraitement)
        const bool is_dataset = (idx_input + 1 < static_cast<int>(out.parts.size()) &&
                                 out.parts[static_cast<size_t>(idx_input + 1)] == "dataset") ||
                                contains_part(out.parts, "dataset");
        if (is_dataset) {
            out.tag = "DS";
            out.headline = "Dataset";
        } else {
            out.tag = "PRE";
            out.headline = "Prétraitement";
        }
        std::string tail;
        for (size_t i = static_cast<size_t>(idx_input + 1); i < out.parts.size(); ++i) {
            if (!tail.empty())
                tail += "/";
            tail += out.parts[i];
        }
        out.short_text = tail.empty() ? std::string("input") : tail;
    } else if (is_activation) {
        out.tag = "ACT";
        out.headline = "Activations";
        // Format attendu: model/block/component/activation (ou + profond)
        // On enlève model + activation et on garde une queue lisible.
        const size_t n = out.parts.size();
        size_t start = 1;                    // skip model
        size_t end = (n >= 1) ? (n - 1) : 0; // drop activation
        if (end <= start) {
            out.short_text = "activation";
        } else {
            // Garder jusqu'à 3 segments de fin (plus lisible dans les vignettes)
            const size_t keep = std::min<size_t>(3, end - start);
            const size_t from = end - keep;
            std::string tail;
            for (size_t i = from; i < end; ++i) {
                if (!tail.empty())
                    tail += "/";
                tail += out.parts[i];
            }
            out.short_text = tail;
        }
    } else {
        out.tag = "?";
        out.headline = "Image";
        // fallback: garder la fin du chemin
        if (!out.parts.empty()) {
            out.short_text = out.parts.back();
        }
    }

    // Amélioration: si extra est un chemin, on garde juste le basename.
    if (!out.extra.empty()) {
        const std::string bn = basename_like(out.extra);
        if (!bn.empty() && bn.size() < out.extra.size()) {
            out.extra = bn;
        }
    }

    if (label_cache.size() > 4096) {
        label_cache.clear();
    }
    label_cache.emplace(label_raw, out);
    return out;
}

static std::string lowercase_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

static bool hidden_block_tip(const ParsedVizLabel &tip, bool hide_activation, bool hide_norm) {
    const std::string type = LayerRegistry::normalize_type(tip.layer_type);
    if (LayerRegistry::string_to_type(type) != LayerType::UNKNOWN) {
        // Canonical graph captures carry their actual layer type; names are not authoritative.
        return (hide_activation && is_activation_type_name(type)) ||
               (hide_norm && is_norm_type_name(type));
    }
    bool activation = tip.tag == "ACT", norm = tip.tag == "N" || tip.headline == "Norm";
    for (const auto &raw : tip.parts) {
        const std::string part = lowercase_ascii(raw);
        activation = activation || part == "activation" || part == "act" ||
                     is_activation_type_name(LayerRegistry::normalize_type(raw));
        const bool numbered_norm = part.size() > 4 && part.rfind("norm", 0) == 0 &&
                                   std::all_of(part.begin() + 4, part.end(),
                                               [](unsigned char c) { return std::isdigit(c); });
        norm = norm || is_norm_type_name(LayerRegistry::normalize_type(raw)) || numbered_norm ||
               part == "norm" || part == "bn" || part == "gn" || part == "ln" || part == "rms";
        for (const char *suffix : {"_norm", "_bn", "_gn", "_ln", "_rms"}) {
            const std::string ending(suffix);
            norm = norm || (part.size() > ending.size() &&
                            part.compare(part.size() - ending.size(), ending.size(), ending) == 0);
        }
    }
    return (hide_activation && activation) || (hide_norm && norm);
}

static std::string canonical_recon_loss_name(const std::string &raw_name) {
    const auto name = RuntimeLossGrad::canonical_reconstruction_loss_name(raw_name);
    if (name.empty())
        return "mse";
    if (name == "mae")
        return "l1";
    if (name == "smoothl1")
        return "huber";
    if (name == "nll_gaussian")
        return "gaussian_nll";
    return name;
}

static int recon_loss_index(const std::string &raw_name) {
    return mimir::viz::reconstructionLossIndex(raw_name);
}

static const char *recon_loss_name(int index) { return mimir::viz::reconstructionLossName(index); }

static float normalized_recon_loss(float value, const std::string &raw_name) {
    const std::string name = canonical_recon_loss_name(raw_name);
    if (name == "mse")
        return value * 0.25f;
    if (name == "l1" || name == "charbonnier")
        return value * 0.5f;
    return value;
}

static std::string display_tip_tag(const ParsedVizLabel &parsed) {
    if (parsed.tag == "VIZ")
        return "?";

    const std::string source =
        lowercase_ascii(parsed.path + " " + parsed.layer_path + " " + parsed.layer_type + " " +
                        parsed.extra + " " + parsed.headline);
    const auto contains = [&](const char *token) {
        return source.find(token) != std::string::npos;
    };

    if (parsed.tag == "DS" || contains("dataset"))
        return "DS";
    if (Mimir::Viz::isLumenModelOutput(source))
        return "ST";
    if (Mimir::Viz::lumenTipSection(source) == "Validation")
        return "VAL";
    if (!Mimir::Viz::isLumenIntermediate(source) &&
        (parsed.tag == "OUT" || contains("/output") || contains("output/") || contains("sortie") ||
         contains("diffusion_out") || contains("recon_to_hwc") || contains("out_to_hwc"))) {
        return "ST";
    }
    if (contains("/txt/") || contains("/txt_") || contains("text") || contains("token") ||
        contains("tok_emb") || contains("prompt")) {
        return "TX";
    }
    if (contains("skip"))
        return "SK";
    if (parsed.layer_type == "Concat" || contains("concat"))
        return "CC";
    if (parsed.tag == "ACT" || contains("relu") || contains("gelu") || contains("silu") ||
        contains("sigmoid") || contains("softmax") || contains("softplus") || contains("mish") ||
        contains("hardswish")) {
        return "AC";
    }
    if (parsed.tag == "N" || is_norm_type_name(parsed.layer_type) || contains("/norm") ||
        contains("groupnorm") || contains("layernorm") || contains("batchnorm") ||
        contains("instancenorm") || contains("rmsnorm")) {
        return "NM";
    }
    return "L";
}

static std::string format_tip_display_label(const ParsedVizLabel &parsed) {
    const std::string path = !parsed.layer_path.empty()
                                 ? parsed.layer_path
                                 : (!parsed.path.empty() ? parsed.path : parsed.short_text);
    std::string label = parsed.extra;
    if (label.empty() && parsed.short_text != path)
        label = parsed.short_text;

    std::string text = "[" + display_tip_tag(parsed) + "] " + path;
    if (!label.empty() && label != path)
        text += " + " + label;
    return text;
}

static vizgfx::Color color_for_tag(const std::string &tag) {
    if (tag == "DS")
        return vizgfx::Color(120, 180, 220);
    if (tag == "TX")
        return vizgfx::Color(190, 165, 235);
    if (tag == "AC")
        return vizgfx::Color(160, 160, 220);
    if (tag == "NM")
        return vizgfx::Color(120, 205, 175);
    if (tag == "SK")
        return vizgfx::Color(235, 185, 105);
    if (tag == "CC")
        return vizgfx::Color(205, 190, 120);
    if (tag == "ST")
        return vizgfx::Color(105, 205, 145);
    if (tag == "VAL")
        return vizgfx::Color(115, 194, 204);
    if (tag == "PRE")
        return vizgfx::Color(140, 200, 220);
    if (tag == "OUT")
        return vizgfx::Color(220, 160, 120);
    if (tag == "VAL")
        return vizgfx::Color(160, 220, 160);
    if (tag == "ACT")
        return vizgfx::Color(160, 160, 220);
    if (tag == "N")
        return vizgfx::Color(120, 205, 175);
    if (tag == "AT")
        return vizgfx::Color(185, 145, 230);
    if (tag == "UP")
        return vizgfx::Color(235, 170, 105);
    if (tag == "LAT")
        return vizgfx::Color(230, 125, 165);
    if (tag == "RES")
        return vizgfx::Color(205, 190, 120);
    if (tag == "L")
        return vizgfx::Color(180, 180, 200);
    if (tag == "T")
        return vizgfx::Color(180, 170, 140);
    return vizgfx::Color(140, 140, 150);
}

static int workbenchPreviewSize(const vizgfx::FloatRect &area) {
    return std::max(32, std::min({200, int(area.size.x) - 8, int(area.size.y) - 36}));
}

static void position_sprite_centered_in_box(vizgfx::Sprite &sprite, float x, float y,
                                            float box_size) {
    const auto lb = sprite.getLocalBounds();
    if (lb.size.x > 0.f && lb.size.y > 0.f) {
        const float fit = box_size / std::max(lb.size.x, lb.size.y);
        sprite.setScale({fit, fit});
    }
    const auto sc = sprite.getScale();
    const float dw = lb.size.x * sc.x;
    const float dh = lb.size.y * sc.y;
    const float ox = (box_size - dw) * 0.5f;
    const float oy = (box_size - dh) * 0.5f;
    // Ajuster avec left/top au cas où localBounds n'est pas (0,0).
    const float px = x + ox - lb.position.x * sc.x;
    const float py = y + oy - lb.position.y * sc.y;
    // Snap pixel pour éviter les artefacts d'alignement/sub-pixel dans les grilles.
    sprite.setPosition(vizgfx::Vector2f(std::round(px), std::round(py)));
}

static bool is_layer_block_preview_smoothing_candidate(const ParsedVizLabel &p, int channels) {
    if (channels != 1 && channels != 3 && channels != 4)
        return false;
    if (p.tag == "DS" || p.tag == "PRE" || p.tag == "OUT" || p.tag == "VAL" || p.tag == "ACT")
        return false;

    const std::string &path = p.layer_path;
    if (path.find("raw_in") != std::string::npos || path.find("in_reshape") != std::string::npos ||
        path.find("recon") != std::string::npos || path.find("to_hwc") != std::string::npos) {
        return false;
    }

    return true;
}

static std::vector<uint8_t> smooth_preview_pixels(const std::vector<uint8_t> &pixels, int w, int h,
                                                  int channels) {
    if (w <= 2 || h <= 2)
        return pixels;
    if (channels != 1 && channels != 3 && channels != 4)
        return pixels;

    std::vector<uint8_t> out = pixels;
    const int color_channels = (channels == 4) ? 3 : channels;

    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const size_t dst =
                (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) *
                static_cast<size_t>(channels);
            for (int cc = 0; cc < color_channels; ++cc) {
                int acc = 0;
                for (int ky = -1; ky <= 1; ++ky) {
                    for (int kx = -1; kx <= 1; ++kx) {
                        const size_t src = (static_cast<size_t>(y + ky) * static_cast<size_t>(w) +
                                            static_cast<size_t>(x + kx)) *
                                               static_cast<size_t>(channels) +
                                           static_cast<size_t>(cc);
                        acc += static_cast<int>(pixels[src]);
                    }
                }
                out[dst + static_cast<size_t>(cc)] =
                    static_cast<uint8_t>(std::clamp(acc / 9, 0, 255));
            }
            if (channels == 4) {
                out[dst + 3] = pixels[dst + 3];
            }
        }
    }

    return out;
}

static int infer_channels_from_buffer_size(const std::vector<uint8_t> &pixels, int w, int h,
                                           int preferred) {
    if (w <= 0 || h <= 0)
        return 0;
    const size_t area = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (area == 0)
        return 0;

    const size_t n = pixels.size();
    auto exact = [&](int c) -> bool { return n == area * static_cast<size_t>(c); };
    auto at_least = [&](int c) -> bool { return n >= area * static_cast<size_t>(c); };

    // 1) Correspondance exacte prioritaire.
    if (preferred == 1 || preferred == 3 || preferred == 4) {
        if (exact(preferred))
            return preferred;
    }
    if (exact(4))
        return 4;
    if (exact(3))
        return 3;
    if (exact(1))
        return 1;

    // 2) Fallback best-effort si le buffer contient plus de données que prévu.
    // Préférer d'abord le format demandé si plausible.
    if (preferred == 1 || preferred == 3 || preferred == 4) {
        if (at_least(preferred))
            return preferred;
    }
    if (at_least(4))
        return 4;
    if (at_least(3))
        return 3;
    if (at_least(1))
        return 1;
    return 0;
}

// -----------------------------------------------------------------------------
// Live tuning slider helpers (Metrics panel)
// -----------------------------------------------------------------------------
static constexpr float kLiveLRMin = 1e-7f;
static constexpr float kLiveLRMax = 1e-3f;
static constexpr int kLiveWarmupMax = 50000;

static float clamp01(float t) { return std::clamp(t, 0.0f, 1.0f); }

[[maybe_unused]] static float lr_from_t(float t) {
    const float tt = clamp01(t);
    const float logmin = std::log10(kLiveLRMin);
    const float logmax = std::log10(kLiveLRMax);
    const float v = logmin + (logmax - logmin) * tt;
    return std::pow(10.0f, v);
}

static float t_from_lr(float lr) {
    float v = lr;
    if (!std::isfinite(v))
        v = kLiveLRMin;
    v = std::clamp(v, kLiveLRMin, kLiveLRMax);
    const float logmin = std::log10(kLiveLRMin);
    const float logmax = std::log10(kLiveLRMax);
    const float lv = std::log10(v);
    const float denom = std::max(1e-6f, (logmax - logmin));
    return clamp01((lv - logmin) / denom);
}

[[maybe_unused]] static int warmup_from_t(float t) {
    const float tt = clamp01(t);
    const float v = tt * static_cast<float>(kLiveWarmupMax);
    return std::max(0, static_cast<int>(std::lround(v)));
}

static float t_from_warmup(int steps) {
    const int s = std::clamp(steps, 0, kLiveWarmupMax);
    return clamp01(static_cast<float>(s) / static_cast<float>(kLiveWarmupMax));
}

[[maybe_unused]] static float klbeta_from_t(float t) {
    return clamp01(t); // 0..1
}

static float t_from_klbeta(float beta) {
    float b = beta;
    if (!std::isfinite(b))
        b = 0.0f;
    return clamp01(b);
}

static uint64_t steady_now_ms() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

[[maybe_unused]] static bool is_live_input_char(uint32_t cp) {
    if (cp >= static_cast<uint32_t>('0') && cp <= static_cast<uint32_t>('9'))
        return true;
    return cp == static_cast<uint32_t>('.') || cp == static_cast<uint32_t>('e') ||
           cp == static_cast<uint32_t>('E') || cp == static_cast<uint32_t>('+') ||
           cp == static_cast<uint32_t>('-');
}
} // namespace

Visualizer::Visualizer(const json &config)
    : loss_log_file("checkpoints/loss_history.csv"), enabled(false), window_width(1280),
      window_height(720), window_title("FLUX Model Visualization"), fps_limit(60),
      show_generated_images(true), show_training_progress(true), show_loss_graph(true),
      graph_history_size(200), image_grid_cols(3), image_grid_rows(1), current_epoch(0),
      current_total_epochs(0), current_batch(0), current_total_batches(0), current_loss(0.0f),
      current_avg_loss(0.0f), current_lr(0.0f), current_mse(0.0f), current_kl(0.0f),
      current_wass(0.0f), current_ent(0.0f), current_mom(0.0f), current_spat(0.0f),
      current_temp(0.0f), current_timestep(0.0f), current_batch_time_ms(0), current_memory_mb(0),
      current_allocator_memory_mb(0), current_bps(0.0f), current_params(0), current_grad_norm(0.0f),
      current_grad_max(0.0f), current_opt_type(0), current_opt_step(0), current_opt_beta1(0.0f),
      current_opt_beta2(0.0f), current_opt_eps(0.0f), current_opt_weight_decay(0.0f),
      current_val_has(false), current_val_ok(false), current_val_in_progress(false),
      current_val_step(0), current_val_items(0), current_val_done(0), current_val_total(0),
      current_val_recon(0.0f), current_val_kl(0.0f), current_val_align(0.0f) {
    if (config.contains("visualization")) {
        auto viz = config["visualization"];
        enabled = viz.value("enabled", false);
        window_width = viz.value("window_width", 1280);
        window_height = viz.value("window_height", 720);
        window_title = viz.value("window_title", "FLUX Model Visualization");
        fps_limit = viz.value("fps_limit", 60);
        show_generated_images = viz.value("show_generated_images", true);
        show_training_progress = viz.value("show_training_progress", true);
        show_loss_graph = viz.value("show_loss_graph", true);
        graph_history_size = viz.value("graph_history_size", 200);
        image_grid_cols = viz.value("image_grid_cols", 3);
        image_grid_rows = viz.value("image_grid_rows", 1);

        // CSV loss: optionnel, peut être remplacé pendant le run via AsyncMonitor::setLossLogFile().
        loss_log_file = viz.value("loss_log_file", loss_log_file);

        hide_activation_blocks = viz.value("hide_activation_blocks", false);
        hide_normalisation_blocks = viz.value("hide_normalisation_blocks", false);
        show_detection_overlay_ = viz.value("show_detection_overlay", true);
        show_feature_probe_ = viz.value("show_feature_probe", false);
        architecture_path = viz.value("architecture_path", std::string());
    }
    std::cerr << "[viz] config enabled=" << enabled << " window=" << window_width << "x"
              << window_height << " title='" << window_title << "'"
              << " loss_log='" << loss_log_file << "'" << std::endl;
}

void Visualizer::setLossLogFile(const std::string &filepath) {
    if (filepath.empty())
        return;
    loss_log_file = filepath;
    std::cerr << "[viz] loss_log_file=" << loss_log_file << std::endl;
}

void Visualizer::setLossLogEnabled(bool enabled) { loss_log_enabled_ = enabled; }

Visualizer::~Visualizer() { shutdown(); }

void Visualizer::shutdown() {
    setLatentSpaceVisible(false);
    std::atomic_load(&runtime_config_)->requestModelGraph(false);
    if (loss_log_enabled_ && pending_loss_log_flush_ && !loss_log_file.empty()) {
        saveLossHistory(loss_log_file);
        pending_loss_log_flush_ = false;
    }
    if (window) {
        if (window->isOpen()) {
            window->close();
        }
        window.reset();
    }
}

bool Visualizer::initialize() {
    if (!enabled) {
        return false;
    }

    try {
        window = createVizWindow(vizgfx::Vector2u(static_cast<unsigned>(window_width),
                                                  static_cast<unsigned>(window_height)),
                                 window_title, static_cast<unsigned>(fps_limit));
        // Certains environnements laissent le contexte inactif au démarrage si la
        // fenêtre n'a pas encore reçu d'interaction: forcer l'activation.
        window->setActive(true);

        // One SVG source for the native window icon, splash and UI branding.
        logo_loaded_ = false;
        try {
            const auto brand = Mimir::Viz::mimirIconRaster();
            vizgfx::Image logo_img;
            logo_img.resize({brand.width, brand.height});
            for (unsigned y = 0; y < brand.height; ++y) {
                for (unsigned x = 0; x < brand.width; ++x) {
                    const auto *rgba = brand.rgba + (size_t(y) * brand.width + x) * 4;
                    logo_img.setPixel({x, y}, vizgfx::Color(rgba[0], rgba[1], rgba[2], rgba[3]));
                }
            }
            vizgfx::Image window_icon;
            window_icon.resize({64, 64});
            for (unsigned y = 0; y < 64; ++y)
                for (unsigned x = 0; x < 64; ++x)
                    window_icon.setPixel(
                        {x, y}, logo_img.getPixel({x * brand.width / 64, y * brand.height / 64}));
            window->setIcon(window_icon);
            if (logo_texture_.loadFromImage(logo_img)) {
                logo_texture_.setSmooth(true);
                logo_sprite_.setTexture(logo_texture_, true);
                logo_sprite_.setColor(vizgfx::Color(255, 255, 255, 220));
                logo_loaded_ = true;
                logo_clock_.restart();
            }
        } catch (...) {
            logo_loaded_ = false;
        }

        validation_reward_icon_loaded_ = validation_reward_texture_.loadFromFile(
            Mimir::Viz::resolveVizAsset("assets/viz/validation-reward.png"));
        if (validation_reward_icon_loaded_) {
            validation_reward_sprite_.setTexture(validation_reward_texture_, true);
        }
        validation_penalty_icon_loaded_ = validation_penalty_texture_.loadFromFile(
            Mimir::Viz::resolveVizAsset("assets/viz/validation-penalty.png"));
        if (validation_penalty_icon_loaded_) {
            validation_penalty_sprite_.setTexture(validation_penalty_texture_, true);
        }

        window->setFramerateLimit(fps_limit);
        syncUIView();
        first_texture_sync_done_ = false;

        // Best-effort: charger une police système pour afficher les métriques.
        // Priorité: Open Sans. Fallback: polices courantes.
        // Si indisponible, on garde un rendu sans texte.
        font_loaded = false;
        const std::vector<std::string> font_candidates = {
            // Open Sans (différentes distros)
            "/usr/share/fonts/truetype/open-sans/OpenSans-Regular.ttf",
            "/usr/share/fonts/truetype/open-sans/OpenSans.ttf",
            "/usr/share/fonts/truetype/opensans/OpenSans-Regular.ttf",
            "/usr/share/fonts/truetype/opensans/OpenSans.ttf",
            "/usr/share/fonts/truetype/google-fonts/OpenSans-Regular.ttf",
            "/usr/share/fonts/truetype/google-fonts/OpenSans/OpenSans-Regular.ttf",

            // Fallbacks fréquents
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
        };
        for (const auto &path : font_candidates) {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec))
                continue;
            if (font.openFromFile(path)) {
                font_loaded = true;
                break;
            }
        }

        std::cerr << "✓ Visualisation " << vizBackendName() << " initialisée (" << window_width
                  << "x" << window_height << ")" << std::endl;

        // Initialiser et tenter de restaurer le dernier layout sauvegardé.
        initDefaultPanelsIfNeeded();
        try {
            json settings;
            if (loadUISettings(settings)) {
                const json *chosen = nullptr;
                const char *chosen_name = nullptr;

                if (settings.contains("last")) {
                    chosen = &settings["last"];
                    chosen_name = "last";
                    std::cerr << "[viz] config enabled=" << enabled << " window=" << window_width
                              << "x" << window_height << " title='" << window_title << "'"
                              << " loss_log='" << loss_log_file << "'" << std::endl;
                } else if (settings.contains("slot1")) {
                    // Compat: certains fichiers peuvent exposer un slot nommé "slot1" au top-level.
                    chosen = &settings["slot1"];
                    chosen_name = "slot1";
                } else if (settings.contains("slots") && settings["slots"].is_object() &&
                           settings["slots"].contains("1")) {
                    std::cerr << "[viz] loss_log_file=" << loss_log_file << std::endl;
                    chosen = &settings["slots"]["1"];
                    chosen_name = "slots[1]";
                }

                std::cerr << "[viz] initialize skipped (disabled)" << std::endl;
                if (chosen && chosen->is_object()) {
                    // Appliquer la taille de fenêtre AVANT le layout (sinon clamp sur mauvaise taille).
                    try {
                        if (window && chosen->contains("window_width") &&
                            chosen->contains("window_height")) {
                            int ww = 0;
                            int hh = 0;
                            try {
                                ww = (*chosen)["window_width"].get<int>();
                                hh = (*chosen)["window_height"].get<int>();
                            } catch (...) {
                                ww = (int)(*chosen)["window_width"].get<double>();
                                hh = (int)(*chosen)["window_height"].get<double>();
                            }

                            ww = std::max(640, ww);
                            hh = std::max(480, hh);
                            window->setSize(vizgfx::Vector2u(static_cast<unsigned>(ww),
                                                             static_cast<unsigned>(hh)));
                            window_width = ww;
                            window_height = hh;
                            syncUIView();
                        }
                    } catch (...) {
                        // ignore resize errors
                    }

                    const bool ok = applyUILayout(*chosen);
                    if (ok && chosen_name) {
                        std::cerr << "✓ Layout appliqué par défaut (" << chosen_name << ")"
                                  << std::endl;
                    }
                }
            }
        } catch (...) {
        }
        return true;
    } catch (const std::exception &e) {
        std::cerr << "Erreur lors de l'initialisation Viz " << vizBackendName() << ": " << e.what()
                  << std::endl;
        return false;
    }
}

json Visualizer::serializeUILayout() const {
    json out;
    out["version"] = 2;
    out["show_generated_images"] = show_generated_images;
    out["show_training_progress"] = show_training_progress;
    out["show_loss_graph"] = show_loss_graph;
    out["show_prompt_text"] = show_prompt_text_;
    out["show_detection_overlay"] = show_detection_overlay_;
    out["show_feature_probe"] = show_feature_probe_;
    out["heatmap_palette"] = static_cast<int>(heatmap_palette_);
    out["hide_activation_blocks"] = hide_activation_blocks;
    out["hide_normalisation_blocks"] = hide_normalisation_blocks;
    out["blocks_tips_visible_limit"] = std::max(0, blocks_tips_visible_limit_);

    // Taille de fenêtre (utile pour restaurer un slot de layout)
    out["window_width"] = window_width;
    out["window_height"] = window_height;

    json panels = json::array();
    for (size_t i = 0; i < static_cast<size_t>(PanelId::Count); ++i) {
        const PanelId id = static_cast<PanelId>(i);
        const auto &p = panels_[i];
        json jp;
        jp["id"] = static_cast<int>(id);
        jp["title"] = p.title;
        jp["x"] = p.pos.x;
        jp["y"] = p.pos.y;
        jp["w"] = p.size.x;
        jp["h"] = p.size.y;
        jp["visible"] = p.visible;
        jp["allow_drag"] = p.allow_drag;
        panels.push_back(std::move(jp));
    }
    out["panels"] = std::move(panels);
    return out;
}

bool Visualizer::applyUILayout(const json &layout) {
    initDefaultPanelsIfNeeded();

    try {
        if (layout.contains("show_generated_images"))
            show_generated_images = layout["show_generated_images"].get<bool>();
        if (layout.contains("show_training_progress"))
            show_training_progress = layout["show_training_progress"].get<bool>();
        if (layout.contains("show_loss_graph"))
            show_loss_graph = layout["show_loss_graph"].get<bool>();
        if (layout.contains("show_prompt_text"))
            show_prompt_text_ = layout["show_prompt_text"].get<bool>();
        if (layout.contains("show_feature_probe"))
            show_feature_probe_ = layout["show_feature_probe"].get<bool>();
        if (layout.contains("show_detection_overlay"))
            show_detection_overlay_ = layout["show_detection_overlay"].get<bool>();
        if (layout.contains("hide_activation_blocks"))
            hide_activation_blocks = layout["hide_activation_blocks"].get<bool>();
        if (layout.contains("hide_normalisation_blocks"))
            hide_normalisation_blocks = layout["hide_normalisation_blocks"].get<bool>();
        if (layout.contains("blocks_tips_visible_limit")) {
            blocks_tips_visible_limit_ =
                std::max(0, layout["blocks_tips_visible_limit"].get<int>());
        }
        if (layout.contains("heatmap_palette")) {
            const int pid = std::clamp(layout["heatmap_palette"].get<int>(), 0, 3);
            heatmap_palette_ = static_cast<Visualizer::HeatmapPalette>(pid);
        }

        if (!layout.contains("panels") || !layout["panels"].is_array()) {
            // Layout incomplet: appliquer seulement les toggles.
            panels_[static_cast<size_t>(PanelId::Generated)].visible = show_generated_images;
            panels_[static_cast<size_t>(PanelId::Training)].visible = show_training_progress;
            panels_[static_cast<size_t>(PanelId::Graph)].visible = show_loss_graph;
            return true;
        }

        bool output_panel_loaded = false;
        for (const auto &jp : layout["panels"]) {
            if (!jp.is_object())
                continue;
            if (!jp.contains("id"))
                continue;
            const int raw_id = jp["id"].get<int>();
            if (raw_id < 0 || raw_id >= static_cast<int>(PanelId::Count))
                continue;
            const size_t idx = static_cast<size_t>(raw_id);
            auto &p = panels_[idx];
            if (raw_id == static_cast<int>(PanelId::Output))
                output_panel_loaded = true;

            if (jp.contains("title") && jp["title"].is_string())
                p.title = jp["title"].get<std::string>();
            if (jp.contains("x"))
                p.pos.x = jp["x"].get<float>();
            if (jp.contains("y"))
                p.pos.y = jp["y"].get<float>();
            if (jp.contains("w"))
                p.size.x = std::max(kPanelMinW, jp["w"].get<float>());
            if (jp.contains("h"))
                p.size.y = std::max(kPanelMinH, jp["h"].get<float>());
            if (jp.contains("visible"))
                p.visible = jp["visible"].get<bool>();
            if (jp.contains("allow_drag"))
                p.allow_drag = jp["allow_drag"].get<bool>();
        }

        if (!output_panel_loaded) {
            auto &context = panels_[static_cast<size_t>(PanelId::Context)];
            auto &output = panels_[static_cast<size_t>(PanelId::Output)];
            const float gap = 20.0f;
            const float output_width = std::clamp(context.size.x * 0.30f, kPanelMinW, 320.0f);
            context.size.x = std::max(kPanelMinW, context.size.x - output_width - gap);
            output.pos = vizgfx::Vector2f(context.pos.x + context.size.x + gap, context.pos.y);
            output.size = vizgfx::Vector2f(output_width, context.size.y);
            output.visible = true;
        }

        // Visibilité liée aux toggles (reste la source de vérité)
        panels_[static_cast<size_t>(PanelId::Generated)].visible = show_generated_images;
        panels_[static_cast<size_t>(PanelId::Training)].visible = show_training_progress;
        panels_[static_cast<size_t>(PanelId::Graph)].visible = show_loss_graph;

        clampPanelsToWindow();
        rebuildAllTextures();
        return true;
    } catch (...) {
        return false;
    }
}

bool Visualizer::loadUISettings(json &out) const {
    out = json::object();
    try {
        std::ifstream f(kVizUISettingsFile);
        if (!f)
            return false;
        f >> out;
        if (!out.is_object()) {
            out = json::object();
            return false;
        }
        return true;
    } catch (...) {
        out = json::object();
        return false;
    }
}

bool Visualizer::saveUISettings(const json &s) const {
    try {
        std::ofstream f(kVizUISettingsFile);
        if (!f)
            return false;
        f << std::setw(2) << s << std::endl;
        return true;
    } catch (...) {
        return false;
    }
}

void Visualizer::saveUILayoutToLast() {
    json settings;
    loadUISettings(settings);
    if (!settings.is_object())
        settings = json::object();
    settings["version"] = 1;
    settings["last"] = serializeUILayout();
    saveUISettings(settings);
    std::cerr << "✓ Layout sauvegardé (last) -> " << kVizUISettingsFile << std::endl;
}

void Visualizer::saveUILayoutToSlot(int slot) {
    slot = std::clamp(slot, 0, 9);
    json settings;
    loadUISettings(settings);
    if (!settings.is_object())
        settings = json::object();
    settings["version"] = 1;
    if (!settings.contains("slots") || !settings["slots"].is_object()) {
        settings["slots"] = json::object();
    }
    settings["slots"][std::to_string(slot)] = serializeUILayout();
    saveUISettings(settings);
    std::cerr << "✓ Layout sauvegardé (slot " << slot << ") -> " << kVizUISettingsFile << std::endl;
}

void Visualizer::loadUILayoutFromSlot(int slot) {
    slot = std::clamp(slot, 0, 9);
    json settings;
    if (!loadUISettings(settings)) {
        std::cerr << "⚠️  Aucun settings UI trouvé: " << kVizUISettingsFile << std::endl;
        return;
    }
    try {
        if (!settings.contains("slots") || !settings["slots"].is_object()) {
            std::cerr << "⚠️  Aucun slot dans settings UI" << std::endl;
            return;
        }
        const std::string key = std::to_string(slot);
        if (!settings["slots"].contains(key)) {
            std::cerr << "⚠️  Slot UI inexistant: " << slot << std::endl;
            return;
        }

        const json &layout = settings["slots"][key];

        // Appliquer la taille de fenêtre du slot AVANT le layout (sinon clamp sur mauvaise taille).
        try {
            if (window && layout.is_object() && layout.contains("window_width") &&
                layout.contains("window_height")) {
                int ww = 0;
                int hh = 0;
                try {
                    ww = layout["window_width"].get<int>();
                    hh = layout["window_height"].get<int>();
                } catch (...) {
                    // tolerate float/json numbers
                    ww = (int)layout["window_width"].get<double>();
                    hh = (int)layout["window_height"].get<double>();
                }

                ww = std::max(640, ww);
                hh = std::max(480, hh);
                window->setSize(
                    vizgfx::Vector2u(static_cast<unsigned>(ww), static_cast<unsigned>(hh)));
                window_width = ww;
                window_height = hh;
                syncUIView();
            }
        } catch (...) {
            // ignore resize errors
        }

        const bool ok = applyUILayout(layout);
        if (ok) {
            std::cerr << "✓ Layout chargé (slot " << slot << ")" << std::endl;
        } else {
            std::cerr << "⚠️  Échec application layout (slot " << slot << ")" << std::endl;
        }
    } catch (...) {
        std::cerr << "⚠️  Settings UI invalides" << std::endl;
    }
}

void Visualizer::syncUIView() {
    if (!window)
        return;
    // View UI en coordonnées pixels: (0..w, 0..h)
    // On la force explicitement pour éviter toute déformation au resize.
    const float ww = static_cast<float>(std::max(1, window_width));
    const float hh = static_cast<float>(std::max(1, window_height));
    vizgfx::View v(make_rect(0.f, 0.f, ww, hh));
    v.setViewport(make_rect(0.f, 0.f, 1.f, 1.f));
    window->setView(v);
}

bool Visualizer::isOpen() const { return window && window->isOpen(); }

bool Visualizer::isPanelVisible(PanelId id) const {
    return panels_[static_cast<size_t>(id)].visible;
}

void Visualizer::setPanelVisible(PanelId id, bool visible) {
    initDefaultPanelsIfNeeded();
    auto &panel = panels_[static_cast<size_t>(id)];
    panel.visible = visible;
    if (id == PanelId::Generated)
        show_generated_images = visible;
    else if (id == PanelId::Training)
        show_training_progress = visible;
    else if (id == PanelId::Graph)
        show_loss_graph = visible;
    if (visible) {
        // A closed panel may have been saved outside a subsequently smaller
        // window. Restore this panel without rearranging the other sections.
        const float width = std::max(1.f, float(window_width) - 8.f);
        const float height = std::max(1.f, float(window_height) - 8.f);
        panel.size.x = std::min(panel.size.x > 0 ? panel.size.x : kPanelMinW, width);
        panel.size.y = std::min(panel.size.y > 0 ? panel.size.y : kPanelMinH, height);
        panel.pos.x =
            std::clamp(panel.pos.x, 4.f, std::max(4.f, float(window_width) - panel.size.x - 4.f));
        panel.pos.y =
            std::clamp(panel.pos.y, 4.f, std::max(4.f, float(window_height) - panel.size.y - 4.f));
    } else {
        const bool focused = id == PanelId::Context
                                 ? focus_target_ == FocusTarget::Dataset ||
                                       focus_target_ == FocusTarget::Projection ||
                                       focus_target_ == FocusTarget::Understanding
                             : id == PanelId::Blocks    ? focus_target_ == FocusTarget::LayerBlock
                             : id == PanelId::Generated ? focus_target_ == FocusTarget::Generated
                             : id == PanelId::Output    ? focus_target_ == FocusTarget::Output
                             : id == PanelId::Training  ? focus_target_ == FocusTarget::Training
                             : id == PanelId::Metrics   ? focus_target_ == FocusTarget::Metrics
                                                        : focus_target_ == FocusTarget::Graph;
        if (focused) {
            zoom_active_ = false;
            picker_selecting_ = picker_selection_active_ = false;
        }
    }
    saveUILayoutToLast();
}

void Visualizer::openPanelManager() {
    initDefaultPanelsIfNeeded();
    panel_manager_visible_ = true;
    panel_manager_selected_ = 0;
    panel_manager_scroll_y_ = 0.f;
    dragging_panel_ = resizing_panel_ = dragging_blocks_scrollbar_ = dragging_panel_scrollbar_ =
        false;
    dragging_detection_threshold_ = dragging_latent_space_ = picker_selecting_ = false;
    live_dragging_ = LiveDragTarget::None;
    live_input_target_ = LiveInputTarget::None;
    live_input_buffer_.clear();
    blocks_tips_limit_editing_ = false;
    save_chord_armed_ = save_chord_consumed_ = false;
    layoutPanelManager(true);
    setCursor(CursorKind::Arrow);
}

void Visualizer::layoutPanelManager(bool reveal_selection) {
    const float ww = float(std::max(1, window_width)), hh = float(std::max(1, window_height));
    const float margin = std::min(12.f, std::min(ww, hh) * .05f);
    const float width = std::min(520.f, std::max(1.f, ww - 2.f * margin));
    const float height = std::min(420.f, std::max(1.f, hh - 2.f * margin));
    const float x = (ww - width) * .5f, y = (hh - height) * .5f;
    const float header = std::min(76.f, height * .28f), footer = std::min(60.f, height * .24f);
    panel_manager_body_rect_ = make_rect(x, y, width, height);
    panel_manager_close_rect_ = make_rect(x + width - 42.f, y + 12.f, 28.f, 28.f);
    panel_manager_list_rect_ = make_rect(x + 16.f, y + header, std::max(1.f, width - 32.f),
                                         std::max(1.f, height - header - footer));
    const auto &list = *panel_manager_list_rect_;
    const size_t count = static_cast<size_t>(PanelId::Count);
    panel_manager_scroll_max_ = std::max(0.f, float(count) * kPanelManagerRowHeight - list.size.y);
    if (reveal_selection && panel_manager_selected_ < count) {
        const float row_top = float(panel_manager_selected_) * kPanelManagerRowHeight;
        if (row_top < panel_manager_scroll_y_)
            panel_manager_scroll_y_ = row_top;
        if (row_top + kPanelManagerRowHeight > panel_manager_scroll_y_ + list.size.y)
            panel_manager_scroll_y_ = row_top + kPanelManagerRowHeight - list.size.y;
    }
    panel_manager_scroll_y_ = std::clamp(panel_manager_scroll_y_, 0.f, panel_manager_scroll_max_);
    for (size_t index = 0; index < count; ++index) {
        const auto row = make_rect(list.position.x,
                                   list.position.y + float(index) * kPanelManagerRowHeight -
                                       panel_manager_scroll_y_,
                                   std::max(1.f, list.size.x - 18.f), kPanelManagerRowHeight - 3.f);
        panel_manager_row_rects_[index] = row.findIntersection(list);
    }
    const float button_width = std::min(156.f, (width - 44.f) * .55f);
    const float close_width = std::min(112.f, width - 44.f - button_width);
    const float button_y = y + height - footer + 4.f;
    panel_manager_show_all_rect_ = make_rect(x + 16.f, button_y, button_width, 28.f);
    panel_manager_dismiss_rect_ =
        make_rect(x + width - 16.f - close_width, button_y, close_width, 28.f);
}

void Visualizer::renderPanelManagerOverlay() {
    if (!window || !panel_manager_visible_)
        return;
    layoutPanelManager();
    const auto old_view = window->getView();
    const float ww = float(std::max(1, window_width)), hh = float(std::max(1, window_height));
    vizgfx::View screen(make_rect(0.f, 0.f, ww, hh));
    screen.setViewport(make_rect(0.f, 0.f, 1.f, 1.f));
    window->setView(screen);
    auto text = [&](float x, float y, unsigned size, const std::string &value, vizgfx::Color color,
                    bool bold = false) {
        if (!font_loaded)
            return;
        vizgfx::Text label(font);
        label.setCharacterSize(size);
        label.setFillColor(color);
        if (bold)
            label.setStyle(vizgfx::Text::Bold);
        label.setPosition({x, y});
        label.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        window->draw(label);
    };
    const vizgfx::Color white(235, 242, 250), muted(175, 190, 208);
    vizgfx::RectangleShape shade({ww, hh});
    shade.setFillColor(vizgfx::Color(0, 0, 0, 185));
    window->draw(shade);
    const auto body = *panel_manager_body_rect_;
    vizgfx::RectangleShape card(body.size);
    card.setPosition(body.position);
    card.setFillColor(vizgfx::Color(22, 30, 43, 250));
    card.setOutlineColor(vizgfx::Color(102, 137, 174));
    card.setOutlineThickness(1.f);
    window->draw(card);
    text(body.position.x + 16.f, body.position.y + 12.f, 20, "Gérer les sections", white, true);
    text(body.position.x + 16.f, body.position.y + 46.f, 12, "Cocher une section pour l’afficher.",
         muted);
    auto button = [&](const vizgfx::FloatRect &rect, const std::string &value, bool selected) {
        vizgfx::RectangleShape shape(rect.size);
        shape.setPosition(rect.position);
        shape.setFillColor(selected ? vizgfx::Color(54, 83, 111) : vizgfx::Color(39, 54, 73));
        shape.setOutlineColor(selected ? vizgfx::Color(164, 199, 232)
                                       : vizgfx::Color(78, 105, 134));
        shape.setOutlineThickness(1.f);
        window->draw(shape);
        text(rect.position.x + 9.f, rect.position.y + 5.f, 12, value, white, true);
    };
    button(*panel_manager_close_rect_, "X", false);
    const auto list = *panel_manager_list_rect_;
    const auto rows_clip =
        make_rect(list.position.x, list.position.y, std::max(1.f, list.size.x - 18.f), list.size.y);
    vizgfx::View clipped(rows_clip);
    clipped.setViewport(make_rect(rows_clip.position.x / ww, rows_clip.position.y / hh,
                                  rows_clip.size.x / ww, rows_clip.size.y / hh));
    window->setView(clipped);
    const std::array<const char *, static_cast<size_t>(PanelId::Count)> fallback{
        {"Contexte", "Tenseurs / Layers", "Generated / Validation", "Entraînement",
         "Propriétés / Métriques", "Courbes / Loss", "Sortie"}};
    for (size_t index = 0; index < panels_.size(); ++index) {
        if (!panel_manager_row_rects_[index])
            continue;
        const float y =
            list.position.y + float(index) * kPanelManagerRowHeight - panel_manager_scroll_y_;
        vizgfx::RectangleShape row({rows_clip.size.x, kPanelManagerRowHeight - 3.f});
        row.setPosition({list.position.x, y});
        row.setFillColor(index == panel_manager_selected_ ? vizgfx::Color(43, 65, 88)
                                                          : vizgfx::Color(29, 41, 57));
        window->draw(row);
        vizgfx::RectangleShape checkbox({16.f, 16.f});
        checkbox.setPosition({list.position.x + 9.f, y + 8.f});
        checkbox.setFillColor(panels_[index].visible ? vizgfx::Color(65, 119, 151)
                                                     : vizgfx::Color(19, 28, 40));
        checkbox.setOutlineColor(vizgfx::Color(144, 177, 207));
        checkbox.setOutlineThickness(1.f);
        window->draw(checkbox);
        if (panels_[index].visible)
            text(list.position.x + 11.f, y + 5.f, 16, "×", white, true);
        text(list.position.x + 36.f, y + 7.f, 13,
             panels_[index].title.empty() ? fallback[index] : panels_[index].title, white);
    }
    window->setView(screen);
    if (panel_manager_scroll_max_ > 0) {
        const float track_x = list.position.x + list.size.x - 10.f;
        vizgfx::RectangleShape track({8.f, list.size.y});
        track.setPosition({track_x, list.position.y});
        track.setFillColor(vizgfx::Color(32, 45, 62));
        window->draw(track);
        const float thumb_h = std::min(
            list.size.y, std::max(18.f, list.size.y * list.size.y /
                                            (float(panels_.size()) * kPanelManagerRowHeight)));
        const float thumb_y = list.position.y + (list.size.y - thumb_h) * panel_manager_scroll_y_ /
                                                    panel_manager_scroll_max_;
        vizgfx::RectangleShape thumb({8.f, thumb_h});
        thumb.setPosition({track_x, thumb_y});
        thumb.setFillColor(vizgfx::Color(116, 145, 177));
        window->draw(thumb);
    }
    button(*panel_manager_show_all_rect_, "Tout afficher",
           panel_manager_selected_ == panels_.size());
    button(*panel_manager_dismiss_rect_, "Fermer", panel_manager_selected_ == panels_.size() + 1);
    text(body.position.x + 16.f, body.position.y + body.size.y - 18.f, 10,
         "↑/↓ / Tab : choisir · Espace/Entrée · Échap", muted);
    window->setView(old_view);
}

namespace {
vizgfx::Color with_alpha(vizgfx::Color c, uint8_t a) {
    c.a = a;
    return c;
}
} // namespace

vizgfx::Color Visualizer::panelAccent(PanelId id) const {
    switch (id) {
    case PanelId::Context:
        return vizgfx::Color(70, 130, 200, 255);
    case PanelId::Blocks:
        return vizgfx::Color(160, 110, 210, 255);
    case PanelId::Generated:
        return vizgfx::Color(70, 170, 170, 255);
    case PanelId::Training:
        return vizgfx::Color(90, 180, 100, 255);
    case PanelId::Metrics:
        return vizgfx::Color(210, 150, 70, 255);
    case PanelId::Graph:
        return vizgfx::Color(200, 90, 90, 255);
    case PanelId::Output:
        return vizgfx::Color(72, 190, 130, 255);
    default:
        return vizgfx::Color(140, 140, 150, 255);
    }
}

vizgfx::FloatRect Visualizer::panelRect(PanelId id) const {
    const auto &p = panels_[static_cast<size_t>(id)];
    return make_rect(p.pos.x, p.pos.y, p.size.x, p.size.y);
}

float Visualizer::panelHeaderHeight(PanelId id) const {
    const auto &p = panels_[static_cast<size_t>(id)];
    return std::min(p.size.y, id == PanelId::Blocks
                                  ? mimir::viz::blockToolbarLayout(p.pos, p.size.x).height
                                  : kPanelTitleH);
}

vizgfx::FloatRect Visualizer::panelTitleRect(PanelId id) const {
    const auto &p = panels_[static_cast<size_t>(id)];
    return make_rect(p.pos.x, p.pos.y, p.size.x, panelHeaderHeight(id));
}

vizgfx::FloatRect Visualizer::panelViewportRect(PanelId id) const {
    const auto &p = panels_[static_cast<size_t>(id)];
    const float top = p.pos.y + panelHeaderHeight(id);
    const float inner_w = std::max(0.f, p.size.x - 2.f * kPanelPad);
    const float inner_h = std::max(0.f, p.size.y - panelHeaderHeight(id) - 2.f * kPanelPad);
    return make_rect(p.pos.x + kPanelPad, top + kPanelPad, inner_w, inner_h);
}

vizgfx::FloatRect Visualizer::panelContentRect(PanelId id) const {
    auto area = panelViewportRect(id);
    // Keep the layout stable when overflow appears/disappears. The gutter is
    // outside both drawing and element hitboxes, including nested sections.
    if (id != PanelId::Graph)
        area.size.x = std::max(0.f, area.size.x - kPanelScrollbarWidth - kPanelScrollbarGap);
    return area;
}

void Visualizer::setPanelContentHeight(PanelId id, float content_height) {
    if (id == PanelId::Blocks)
        return;
    const size_t index = static_cast<size_t>(id);
    const float viewport_height = panelContentRect(id).size.y;
    panel_scroll_max_[index] = std::max(0.0f, content_height - viewport_height);
    panel_scroll_y_[index] = std::clamp(panel_scroll_y_[index], 0.0f, panel_scroll_max_[index]);
}

void Visualizer::drawPanelScrollbar(PanelId id) {
    if (!window || id == PanelId::Blocks || !isPanelVisible(id))
        return;
    const size_t index = static_cast<size_t>(id);
    panel_scroll_track_rects_[index] = make_rect(0.f, 0.f, 0.f, 0.f);
    panel_scroll_thumb_rects_[index] = make_rect(0.f, 0.f, 0.f, 0.f);
    const float scroll_max = panel_scroll_max_[index];
    if (scroll_max <= 0.0f)
        return;

    const auto area = panelViewportRect(id);
    const float track_w = std::min(kPanelScrollbarWidth, area.size.x);
    if (track_w <= 0.f || area.size.y <= 0.f)
        return;
    const float tx = area.position.x + area.size.x - track_w;
    const float ty = area.position.y;
    const float th = std::max(0.0f, area.size.y);
    const float content_height = th + scroll_max;
    const float visible_ratio =
        content_height > 1.0f ? std::clamp(th / content_height, 0.05f, 1.0f) : 1.0f;
    const float thumb_h = std::min(th, std::max(24.0f, th * visible_ratio));
    const float travel = std::max(0.0f, th - thumb_h);
    const float ratio = std::clamp(panel_scroll_y_[index] / scroll_max, 0.0f, 1.0f);
    const float thumb_y = ty + ratio * travel;

    panel_scroll_track_rects_[index] = make_rect(tx, ty, track_w, th);
    panel_scroll_thumb_rects_[index] = make_rect(tx, thumb_y, track_w, thumb_h);

    vizgfx::RectangleShape track(vizgfx::Vector2f(track_w, th));
    track.setPosition(vizgfx::Vector2f(tx, ty));
    track.setFillColor(vizgfx::Color(35, 35, 42, 220));
    window->draw(track);

    vizgfx::RectangleShape thumb(vizgfx::Vector2f(track_w, thumb_h));
    thumb.setPosition(vizgfx::Vector2f(tx, thumb_y));
    thumb.setFillColor(panel_scroll_thumb_rects_[index].contains(picker_mouse_)
                           ? vizgfx::Color(126, 151, 178)
                           : vizgfx::Color(83, 98, 119));
    window->draw(thumb);
}

vizgfx::FloatRect Visualizer::panelResizeHandleRect(PanelId id) const {
    const auto &p = panels_[static_cast<size_t>(id)];
    const float w = std::max(0.f, p.size.x);
    const float h = std::max(0.f, p.size.y);
    const float hs = std::min(kPanelResizeHandle, std::min(w, h));
    return make_rect(p.pos.x + w - hs, p.pos.y + h - hs, hs, hs);
}

vizgfx::FloatRect Visualizer::panelCloseButtonRect(PanelId id) const {
    const auto tr = panelTitleRect(id);
    const float s = std::max(10.f, std::min(18.f, tr.size.y - 4.f));
    const float x = tr.position.x + tr.size.x - s - 4.f;
    const float y = tr.position.y + (tr.size.y - s) * 0.5f;
    return make_rect(x, y, s, s);
}

std::optional<Visualizer::PanelId> Visualizer::hitTestPanel(const vizgfx::Vector2f &mouse) const {
    // Reverse of the render order: covered controls must never receive a click.
    const PanelId order[] = {PanelId::Graph,     PanelId::Metrics, PanelId::Training,
                             PanelId::Generated, PanelId::Blocks,  PanelId::Output,
                             PanelId::Context};
    for (PanelId id : order) {
        const auto &p = panels_[static_cast<size_t>(id)];
        if (isPanelVisible(id) && make_rect(p.pos.x, p.pos.y, p.size.x, p.size.y).contains(mouse))
            return id;
    }
    return std::nullopt;
}

std::optional<Visualizer::PanelId>
Visualizer::hitTestPanelTitle(const vizgfx::Vector2f &mouse) const {
    const auto id = hitTestPanel(mouse);
    if (id && panels_[static_cast<size_t>(*id)].allow_drag && panelTitleRect(*id).contains(mouse))
        return id;
    return std::nullopt;
}

std::optional<Visualizer::PanelId>
Visualizer::hitTestPanelResizeHandle(const vizgfx::Vector2f &mouse) const {
    const auto id = hitTestPanel(mouse);
    if (id && panels_[static_cast<size_t>(*id)].allow_drag &&
        panelResizeHandleRect(*id).contains(mouse))
        return id;
    return std::nullopt;
}

std::optional<Visualizer::PanelId>
Visualizer::hitTestPanelCloseButton(const vizgfx::Vector2f &mouse) const {
    const auto id = hitTestPanel(mouse);
    if (id && panelCloseButtonRect(*id).contains(mouse))
        return id;
    return std::nullopt;
}

void Visualizer::initCursorsIfNeeded() {
    if (cursors_loaded_)
        return;
    // Best-effort: certains backends peuvent refuser certains curseurs.
    cursor_arrow_ = vizgfx::Cursor::createFromSystem(vizgfx::Cursor::Type::Arrow);
    cursor_hand_ = vizgfx::Cursor::createFromSystem(vizgfx::Cursor::Type::Hand);
    cursor_cross_ = vizgfx::Cursor::createFromSystem(vizgfx::Cursor::Type::Cross);
    // Diagonal resize (NW-SE) pour handle bottom-right.
    cursor_resize_ = vizgfx::Cursor::createFromSystem(vizgfx::Cursor::Type::SizeTopLeftBottomRight);

    cursor_ok_arrow_ = cursor_arrow_.has_value();
    cursor_ok_hand_ = cursor_hand_.has_value();
    cursor_ok_cross_ = cursor_cross_.has_value();
    cursor_ok_resize_ = cursor_resize_.has_value();
    cursors_loaded_ = true;
}

void Visualizer::setCursor(CursorKind kind) {
    if (!window)
        return;
    if (cursor_kind_ == kind)
        return;
    initCursorsIfNeeded();

    const vizgfx::Cursor *c = nullptr;
    if (kind == CursorKind::Hand && cursor_ok_hand_ && cursor_hand_.has_value())
        c = &(*cursor_hand_);
    else if (kind == CursorKind::Cross && cursor_ok_cross_ && cursor_cross_.has_value())
        c = &(*cursor_cross_);
    else if (kind == CursorKind::Resize && cursor_ok_resize_ && cursor_resize_.has_value())
        c = &(*cursor_resize_);
    else if (cursor_ok_arrow_ && cursor_arrow_.has_value())
        c = &(*cursor_arrow_);

    if (c) {
        window->setMouseCursor(*c, static_cast<int>(kind));
    }
    cursor_kind_ = kind;
}

void Visualizer::clampPanelsToWindow() {
    const float min_margin = 4.f;
    for (auto &p : panels_) {
        if (p.size.x <= 0.f || p.size.y <= 0.f)
            continue;
        const float max_x =
            std::max(min_margin, static_cast<float>(window_width) - p.size.x - min_margin);
        const float max_y =
            std::max(min_margin, static_cast<float>(window_height) - p.size.y - min_margin);
        p.pos.x = std::clamp(p.pos.x, min_margin, max_x);
        p.pos.y = std::clamp(p.pos.y, min_margin, max_y);
    }
}

void Visualizer::initDefaultPanelsIfNeeded() {
    if (panels_initialized_)
        return;
    panels_initialized_ = true;

    const float margin = 6.f;
    const float right_w = std::clamp(float(window_width) * .30f, 320.f, 520.f);
    const float min_left_w = 520.f;

    const float win_w = static_cast<float>(window_width);
    const float win_h = static_cast<float>(window_height);

    const float left_w = std::clamp(win_w - right_w - 3.f * margin, min_left_w,
                                    std::max(min_left_w, win_w - 2.f * margin));
    const float right_x = margin + left_w + margin;
    const float right_safe_w = std::max(320.f, std::min(right_w, win_w - right_x - margin));

    const float usable_h = std::max(420.f, win_h - 2.f * margin);
    const float top_h = std::clamp(usable_h * .34f, 260.f, 320.f);
    const float bottom_h = std::clamp(usable_h * .25f, 140.f, 250.f);
    const float middle_h = std::max(140.f, usable_h - top_h - bottom_h - 2.f * margin);
    const float output_w = std::clamp(left_w * .34f, kPanelMinW, 320.f);
    const float context_w = std::max(kPanelMinW, left_w - output_w - margin);
    panels_[static_cast<size_t>(PanelId::Context)] =
        Panel{{margin, margin}, {context_w, top_h}, "Contexte", true, true};
    panels_[static_cast<size_t>(PanelId::Output)] =
        Panel{{margin + context_w + margin, margin}, {output_w, top_h}, "Sortie", true, true};
    panels_[static_cast<size_t>(PanelId::Blocks)] = Panel{
        {margin, margin + top_h + margin}, {left_w, middle_h}, "Tenseurs / Layers", true, true};
    panels_[static_cast<size_t>(PanelId::Generated)] =
        Panel{{margin, margin + top_h + middle_h + 2.f * margin},
              {left_w, bottom_h},
              "Generated / Validation",
              true,
              true};
    const float training_h = 90.f;
    const float graph_h = std::clamp(usable_h * .27f, 160.f, 260.f);
    panels_[static_cast<size_t>(PanelId::Training)] =
        Panel{{right_x, margin}, {right_safe_w, training_h}, "Entraînement", true, true};
    panels_[static_cast<size_t>(PanelId::Metrics)] =
        Panel{{right_x, margin + training_h + margin},
              {right_safe_w, std::max(160.f, usable_h - training_h - graph_h - 2.f * margin)},
              "Propriétés / Métriques",
              true,
              true};
    panels_[static_cast<size_t>(PanelId::Graph)] = Panel{
        {right_x, win_h - margin - graph_h}, {right_safe_w, graph_h}, "Courbes / Loss", true, true};

    clampPanelsToWindow();
}

void Visualizer::drawPanelChrome(PanelId id) {
    if (!window)
        return;
    if (!isPanelVisible(id))
        return;
    const auto &p = panels_[static_cast<size_t>(id)];
    if (p.size.x <= 1.f || p.size.y <= 1.f)
        return;

    vizgfx::RectangleShape bg(p.size);
    bg.setPosition(p.pos);
    bg.setFillColor(mimir::viz::theme::panel);
    bg.setOutlineColor(mimir::viz::theme::border);
    bg.setOutlineThickness(1);
    window->draw(bg);

    const float th = panelHeaderHeight(id);
    vizgfx::RectangleShape title(vizgfx::Vector2f(p.size.x, th));
    title.setPosition(p.pos);
    title.setFillColor(mimir::viz::theme::header);
    window->draw(title);

    if (id == PanelId::Blocks) {
        last_blocks_mode_box_.reset();
        last_blocks_smooth_box_.reset();
        last_blocks_palette_box_.reset();
        last_blocks_hide_act_box_.reset();
        last_blocks_hide_norm_box_.reset();
        last_blocks_tips_limit_box_.reset();
    }
    if (id == PanelId::Context)
        last_detection_toggle_box_.reset();
    if (id == PanelId::Output) {
        last_detection_threshold_track_.reset();
        last_detection_threshold_thumb_.reset();
    }

    if (font_loaded && !p.title.empty()) {
        vizgfx::Text t(font);
        t.setFont(font);
        t.setCharacterSize(14);
        t.setFillColor(vizgfx::Color(235, 235, 240));
        t.setPosition(vizgfx::Vector2f(p.pos.x + 8.f, p.pos.y + 2.f));
        t.setString(vizgfx::String::fromUtf8(p.title.begin(), p.title.end()));
        window->draw(t);

        // Badge de mode de rendu pour Blocks/Layers (heatmap vs réel).
        if (id == PanelId::Blocks) {
            const bool real_mode = !heatmap_mode_;
            const std::string badge = real_mode ? "REEL" : "HEATMAP";

            const vizgfx::Color badge_fill =
                real_mode ? vizgfx::Color(47, 71, 88) : vizgfx::Color(64, 58, 48);
            const vizgfx::Color badge_outline =
                real_mode ? vizgfx::Color(87, 122, 147) : vizgfx::Color(130, 111, 84);

            const bool smooth_on = smooth_layer_block_previews_;
            const std::string smooth_badge = smooth_on ? "LISSAGE ON" : "LISSAGE OFF";
            const vizgfx::Color smooth_fill =
                smooth_on ? vizgfx::Color(47, 71, 88) : vizgfx::Color(49, 56, 67);
            const vizgfx::Color smooth_outline =
                smooth_on ? vizgfx::Color(87, 122, 147) : vizgfx::Color(77, 85, 98);

            const std::string pal_badge =
                std::string("PAL ") + heatmap_palette_name(static_cast<int>(heatmap_palette_));
            const vizgfx::Color pal_fill = vizgfx::Color(54, 59, 76);
            const vizgfx::Color pal_outline = vizgfx::Color(90, 98, 126);

            const auto layout = mimir::viz::blockToolbarLayout(p.pos, p.size.x);
            const float badge_h = 18.f;
            const float mode_w = layout.controls[0].size.x, mode_x = layout.controls[0].position.x,
                        mode_y = layout.controls[0].position.y;
            const float smooth_w = layout.controls[1].size.x,
                        smooth_x = layout.controls[1].position.x,
                        smooth_y = layout.controls[1].position.y;
            const float pal_w = layout.controls[2].size.x, pal_x = layout.controls[2].position.x,
                        pal_y = layout.controls[2].position.y;
            const float filt_act_w = layout.controls[3].size.x,
                        act_x = layout.controls[3].position.x,
                        act_y = layout.controls[3].position.y;
            const float filt_norm_w = layout.controls[4].size.x,
                        norm_x = layout.controls[4].position.x,
                        norm_y = layout.controls[4].position.y;
            const float tips_w = layout.controls[5].size.x, tips_x = layout.controls[5].position.x,
                        tips_y = layout.controls[5].position.y;

            last_blocks_mode_box_ = make_rect(mode_x, mode_y, mode_w, badge_h);
            last_blocks_smooth_box_ = make_rect(smooth_x, smooth_y, smooth_w, badge_h);
            last_blocks_palette_box_ = make_rect(pal_x, pal_y, pal_w, badge_h);
            vizgfx::RectangleShape b(vizgfx::Vector2f(mode_w, badge_h));
            b.setPosition(vizgfx::Vector2f(mode_x, mode_y));
            b.setFillColor(badge_fill);
            b.setOutlineColor(badge_outline);
            b.setOutlineThickness(1.f);
            window->draw(b);

            vizgfx::Text bt(font);
            bt.setFont(font);
            bt.setCharacterSize(12);
            bt.setFillColor(vizgfx::Color(245, 245, 248));
            bt.setPosition(vizgfx::Vector2f(mode_x + 7.f, mode_y - 1.f));
            bt.setString(vizgfx::String::fromUtf8(badge.begin(), badge.end()));
            window->draw(bt);

            vizgfx::RectangleShape sb(vizgfx::Vector2f(smooth_w, badge_h));
            sb.setPosition(vizgfx::Vector2f(smooth_x, smooth_y));
            sb.setFillColor(smooth_fill);
            sb.setOutlineColor(smooth_outline);
            sb.setOutlineThickness(1.f);
            window->draw(sb);

            vizgfx::Text st(font);
            st.setFont(font);
            st.setCharacterSize(12);
            st.setFillColor(vizgfx::Color(245, 245, 248));
            st.setPosition(vizgfx::Vector2f(smooth_x + 6.f, smooth_y - 1.f));
            st.setString(vizgfx::String::fromUtf8(smooth_badge.begin(), smooth_badge.end()));
            window->draw(st);

            vizgfx::RectangleShape pb(vizgfx::Vector2f(pal_w, badge_h));
            pb.setPosition(vizgfx::Vector2f(pal_x, pal_y));
            pb.setFillColor(pal_fill);
            pb.setOutlineColor(pal_outline);
            pb.setOutlineThickness(1.f);
            window->draw(pb);

            vizgfx::Text pt(font);
            pt.setFont(font);
            pt.setCharacterSize(12);
            pt.setFillColor(vizgfx::Color(245, 245, 248));
            pt.setPosition(vizgfx::Vector2f(pal_x + 6.f, pal_y - 1.f));
            pt.setString(vizgfx::String::fromUtf8(pal_badge.begin(), pal_badge.end()));
            window->draw(pt);

            auto draw_filter_badge = [&](float x, float y, float w, const std::string &label,
                                         bool hidden, std::optional<vizgfx::FloatRect> &out_rect) {
                const vizgfx::Color fill =
                    hidden ? vizgfx::Color(49, 56, 67) : vizgfx::Color(47, 71, 88);
                const vizgfx::Color outline =
                    hidden ? vizgfx::Color(77, 85, 98) : vizgfx::Color(87, 122, 147);
                vizgfx::RectangleShape fb(vizgfx::Vector2f(w, badge_h));
                fb.setPosition(vizgfx::Vector2f(x, y));
                fb.setFillColor(fill);
                fb.setOutlineColor(outline);
                fb.setOutlineThickness(1.f);
                window->draw(fb);

                vizgfx::Text ft(font);
                ft.setFont(font);
                ft.setCharacterSize(12);
                ft.setFillColor(vizgfx::Color(245, 245, 248));
                ft.setPosition(vizgfx::Vector2f(x + 6.f, y - 1.f));
                ft.setString(vizgfx::String::fromUtf8(label.begin(), label.end()));
                window->draw(ft);

                out_rect = make_rect(x, y, w, badge_h);
            };

            draw_filter_badge(act_x, act_y, filt_act_w,
                              hide_activation_blocks ? "ACT OFF" : "ACT ON", hide_activation_blocks,
                              last_blocks_hide_act_box_);
            draw_filter_badge(norm_x, norm_y, filt_norm_w,
                              hide_normalisation_blocks ? "NORM OFF" : "NORM ON",
                              hide_normalisation_blocks, last_blocks_hide_norm_box_);

            {
                const vizgfx::Color tips_fill = blocks_tips_limit_editing_
                                                    ? vizgfx::Color(76, 98, 146, 220)
                                                    : vizgfx::Color(74, 74, 92, 220);
                const vizgfx::Color tips_outline = blocks_tips_limit_editing_
                                                       ? vizgfx::Color(166, 208, 255, 235)
                                                       : vizgfx::Color(168, 168, 188, 235);

                vizgfx::RectangleShape tb(vizgfx::Vector2f(tips_w, badge_h));
                tb.setPosition(vizgfx::Vector2f(tips_x, tips_y));
                tb.setFillColor(tips_fill);
                tb.setOutlineColor(tips_outline);
                tb.setOutlineThickness(1.f);
                window->draw(tb);

                std::string tips_value;
                if (blocks_tips_limit_editing_) {
                    tips_value = blocks_tips_limit_input_;
                } else if (blocks_tips_visible_limit_ > 0) {
                    tips_value = std::to_string(blocks_tips_visible_limit_);
                } else {
                    tips_value = "ALL";
                }
                if (tips_value.empty())
                    tips_value = "_";

                const std::string tips_badge = "TIPS " + tips_value;

                vizgfx::Text tt(font);
                tt.setFont(font);
                tt.setCharacterSize(12);
                tt.setFillColor(vizgfx::Color(245, 245, 248));
                tt.setPosition(vizgfx::Vector2f(tips_x + 6.f, tips_y - 1.f));
                tt.setString(vizgfx::String::fromUtf8(tips_badge.begin(), tips_badge.end()));
                window->draw(tt);

                last_blocks_tips_limit_box_ = make_rect(tips_x, tips_y, tips_w, badge_h);
            }
        }
        if (id == PanelId::Context) {
            const float badge_w = 76.f;
            const float badge_h = std::max(14.f, th - 8.f);
            const float badge_x = p.pos.x + std::max(8.f, p.size.x - badge_w - 28.f);
            const float badge_y = p.pos.y + (th - badge_h) * 0.5f;
            const vizgfx::Color fill = show_detection_overlay_ ? vizgfx::Color(42, 124, 86, 225)
                                                               : vizgfx::Color(49, 56, 67);
            vizgfx::RectangleShape badge_shape(vizgfx::Vector2f(badge_w, badge_h));
            badge_shape.setPosition(vizgfx::Vector2f(badge_x, badge_y));
            badge_shape.setFillColor(fill);
            badge_shape.setOutlineColor(vizgfx::Color(165, 225, 195, 235));
            badge_shape.setOutlineThickness(1.f);
            window->draw(badge_shape);

            const std::string badge_text = show_detection_overlay_ ? "BOX ON" : "BOX OFF";
            vizgfx::Text badge_label(font);
            badge_label.setCharacterSize(12);
            badge_label.setFillColor(vizgfx::Color(245, 245, 248));
            badge_label.setPosition(vizgfx::Vector2f(badge_x + 8.f, badge_y - 1.f));
            badge_label.setString(vizgfx::String::fromUtf8(badge_text.begin(), badge_text.end()));
            window->draw(badge_label);
            last_detection_toggle_box_ = make_rect(badge_x, badge_y, badge_w, badge_h);
        }
    }

    if (id == PanelId::Output) {
        const float track_x = p.pos.x + 92.0f;
        const float track_w = std::max(36.0f, p.size.x - 128.0f);
        const float track_y = p.pos.y + th * 0.5f - 2.0f;
        constexpr int heatmap_segments = 32;
        const float segment_w = track_w / static_cast<float>(heatmap_segments);
        for (int segment = 0; segment < heatmap_segments; ++segment) {
            const float score =
                (static_cast<float>(segment) + 0.5f) / static_cast<float>(heatmap_segments);
            vizgfx::RectangleShape heatmap_segment(vizgfx::Vector2f(segment_w + 0.5f, 4.0f));
            heatmap_segment.setPosition(
                vizgfx::Vector2f(track_x + segment_w * static_cast<float>(segment), track_y));
            heatmap_segment.setFillColor(detection_heatmap_color(score));
            window->draw(heatmap_segment);
        }

        const float threshold = std::clamp(detection_score_threshold_, 0.0f, 1.0f);
        const float thumb_x = track_x + track_w * threshold;
        vizgfx::RectangleShape thumb(vizgfx::Vector2f(12.f, 12.f));
        thumb.setPosition(vizgfx::Vector2f(thumb_x - 6.0f, track_y - 4.0f));
        thumb.setFillColor(vizgfx::Color(230, 250, 238, 255));
        thumb.setOutlineColor(detection_heatmap_color(threshold));
        thumb.setOutlineThickness(1.0f);
        window->draw(thumb);

        if (font_loaded) {
            const std::string confidence =
                "CONF " + std::to_string(static_cast<int>(std::lround(threshold * 100.0f))) + "%";
            vizgfx::Text text(font);
            text.setCharacterSize(11);
            text.setFillColor(vizgfx::Color(235, 245, 240));
            text.setPosition(vizgfx::Vector2f(p.pos.x + 48.0f, p.pos.y + 1.0f));
            text.setString(vizgfx::String::fromUtf8(confidence.begin(), confidence.end()));
            window->draw(text);
        }
        last_detection_threshold_track_ =
            make_rect(track_x - 4.0f, track_y - 7.0f, track_w + 8.0f, 18.0f);
        last_detection_threshold_thumb_ = make_rect(thumb_x - 8.0f, track_y - 6.0f, 16.0f, 16.0f);
    }

    // Poignée de redimensionnement (bas-droite)
    {
        const auto r = panelResizeHandleRect(id);
        vizgfx::RectangleShape h(vizgfx::Vector2f(r.size.x, r.size.y));
        h.setPosition(vizgfx::Vector2f(r.position.x, r.position.y));
        h.setFillColor(vizgfx::Color(80, 80, 95, 210));
        window->draw(h);
    }

    // Discreet close action; destructive color appears only on hover.
    {
        const auto r = panelCloseButtonRect(id);
        const bool hovered = r.contains(picker_mouse_);
        mimir::viz::ui::roundedRect(
            *window, r, hovered ? vizgfx::Color(121, 56, 64) : mimir::viz::theme::header, 3);
        vizgfx::VertexArray cross(vizgfx::PrimitiveType::LineStrip, 2);
        for (int direction : {-1, 1}) {
            const auto center =
                vizgfx::Vector2f(r.position.x + r.size.x * .5f, r.position.y + r.size.y * .5f);
            cross[0] = {{center.x - 3, center.y - 3 * direction}, vizgfx::Color(170, 182, 199)};
            cross[1] = {{center.x + 3, center.y + 3 * direction}, vizgfx::Color(170, 182, 199)};
            window->draw(cross);
        }
    }
}

// Lua-facing mailbox: no Lua VM or graphics objects cross thread boundaries.
void Visualizer::configureScript(const json &config) {
    if (!config.is_object())
        throw std::invalid_argument("Viz.configure expects an object");
    for (const char *field : {"panels", "controls"}) {
        if (!config.contains(field))
            continue;
        if (!config[field].is_array() || config[field].size() > 64)
            throw std::invalid_argument(std::string(field) + " must be an array (max 64)");
        std::unordered_set<std::string> ids;
        for (const auto &item : config[field]) {
            if (!item.is_object())
                throw std::invalid_argument("scene item must be an object");
            for (const char *key : {"x", "y", "w", "h"}) {
                if (item.contains(key) &&
                    (!item[key].is_number() || !std::isfinite(item[key].get<double>()) ||
                     std::abs(item[key].get<double>()) > 16384))
                    throw std::invalid_argument("invalid scene geometry");
            }
            for (const char *key : {"w", "h"})
                if (item.contains(key) && item[key].get<float>() <= 0)
                    throw std::invalid_argument("scene size must be positive");
            if (std::string(field) == "panels") {
                if (!item.contains("id") || !item["id"].is_number() ||
                    !std::isfinite(item["id"].get<double>()) ||
                    item["id"].get<double>() != std::floor(item["id"].get<double>()) ||
                    item["id"].get<double>() < 0 || item["id"].get<double>() >= 7)
                    throw std::invalid_argument("panel id must be 0..6");
                if (item.contains("visible") && !item["visible"].is_boolean())
                    throw std::invalid_argument("visible must be boolean");
            } else {
                if (!item.contains("id") || !item["id"].is_string() ||
                    item["id"].get<std::string>().empty() ||
                    !ids.insert(item["id"].get<std::string>()).second)
                    throw std::invalid_argument("control ids must be unique nonempty strings");
            }
            if (item.contains("title") && !item["title"].is_string())
                throw std::invalid_argument("title must be string");
            if (item.contains("label") && !item["label"].is_string())
                throw std::invalid_argument("label must be string");
        }
    }
    if (config.contains("image_size") &&
        (!config["image_size"].is_number() || !std::isfinite(config["image_size"].get<double>()) ||
         config["image_size"].get<double>() != std::floor(config["image_size"].get<double>()) ||
         config["image_size"].get<double>() < 32 || config["image_size"].get<double>() > 1024))
        throw std::invalid_argument("image_size must be 32..1024 pixels");
    if (config.contains("events") && !config["events"].is_boolean())
        throw std::invalid_argument("events must be boolean");
    if (config.contains("help") && !config["help"].is_string())
        throw std::invalid_argument("help must be string");
    std::lock_guard<std::mutex> lock(script_mutex_);
    if (!script_pending_)
        script_pending_ = json::object();
    json next = config;
    if (next.contains("panels") && script_pending_->contains("panels")) {
        json merged = (*script_pending_)["panels"];
        for (const auto &patch : next["panels"]) {
            bool found = false;
            for (auto &panel : merged)
                if (panel["id"] == patch["id"]) {
                    panel.update(patch);
                    found = true;
                    break;
                }
            if (!found)
                merged.push_back(patch);
        }
        next["panels"] = std::move(merged);
    }
    script_pending_->update(next);
}

json Visualizer::pollScriptEvents() {
    std::lock_guard<std::mutex> lock(script_mutex_);
    json result = json::array();
    result.swap(script_events_);
    return result;
}

void Visualizer::emitScriptEvent(const json &event) {
    std::lock_guard<std::mutex> lock(script_mutex_);
    if (script_events_.size() >= 256)
        script_events_.erase(script_events_.begin());
    script_events_.push_back(event);
}

void Visualizer::applyScriptScene() {
    std::optional<json> pending;
    {
        std::lock_guard<std::mutex> lock(script_mutex_);
        pending.swap(script_pending_);
    }
    if (!pending)
        return;
    initDefaultPanelsIfNeeded();
    script_scene_.update(*pending);
    if (pending->contains("panels"))
        for (const auto &item : (*pending)["panels"]) {
            auto &p = panels_[item["id"].get<size_t>()];
            p.pos = {item.value("x", p.pos.x), item.value("y", p.pos.y)};
            p.size = {item.value("w", p.size.x), item.value("h", p.size.y)};
            p.visible = item.value("visible", p.visible);
            p.title = item.value("title", p.title);
        }
    show_generated_images = panels_[2].visible;
    show_training_progress = panels_[3].visible;
    show_loss_graph = panels_[5].visible;
    emitScriptEvent({{"type", "configured"}, {"width", window_width}, {"height", window_height}});
}

void Visualizer::renderScriptControls() {
    if (!font_loaded || !script_scene_.contains("controls"))
        return;
    for (const auto &c : script_scene_["controls"]) {
        const float x = c.value("x", 12.f), y = c.value("y", 12.f);
        vizgfx::RectangleShape box({c.value("w", 150.f), c.value("h", 36.f)});
        box.setPosition({x, y});
        box.setFillColor(vizgfx::Color(37, 65, 83));
        box.setOutlineColor(vizgfx::Color(80, 180, 200));
        box.setOutlineThickness(1.f);
        mimir::viz::ui::buttonSurface(
            *window, {{x, y}, box.getSize()}, mimir::viz::theme::control,
            vizgfx::FloatRect({x, y}, box.getSize()).contains(picker_mouse_));
        vizgfx::Text t(font);
        t.setCharacterSize(14);
        t.setPosition({x + 10.f, y + 8.f});
        const auto label = c.value("label", c["id"].get<std::string>());
        t.setString(vizgfx::String::fromUtf8(label.begin(), label.end()));
        t.setFillColor(vizgfx::Color(235, 245, 250));
        window->draw(t);
    }
}

void Visualizer::renderDebugJsonDialog() {
    if (!font_loaded)
        return;
    const float width = std::max(180.f, std::min(760.f, static_cast<float>(window_width) - 40.f));
    const float left = std::max(10.f, (static_cast<float>(window_width) - width) / 2.f);
    const float top = std::max(20.f, (static_cast<float>(window_height) - 280.f) / 2.f);
    auto box = [&](float x, float y, float w, float h, vizgfx::Color color) {
        vizgfx::RectangleShape shape({w, h});
        shape.setPosition({x, y});
        shape.setFillColor(color);
        window->draw(shape);
    };
    auto text = [&](float x, float y, const std::string &value, vizgfx::Color color) {
        vizgfx::Text label(font);
        label.setCharacterSize(14);
        label.setPosition({x, y});
        label.setFillColor(color);
        const auto limit = static_cast<size_t>(std::max(1.f, (width - 32.f) / 8.5f));
        const auto shown =
            value.size() > limit ? "..." + value.substr(value.size() - limit) : value;
        label.setString(vizgfx::String::fromUtf8(shown.begin(), shown.end()));
        window->draw(label);
    };
    box(0, 0, static_cast<float>(window_width), static_cast<float>(window_height),
        vizgfx::Color(0, 0, 0, 185));
    box(left, top, width, 280.f, vizgfx::Color(22, 29, 39));
    text(left + 12, top + 12, "EXPORT DEBUGJSON", vizgfx::Color(100, 215, 210));
    text(left + 12, top + 40, "Tab : changer de champ. Entree : exporter. Esc : annuler.",
         vizgfx::Color(170, 185, 200));
    auto &form = debug_json_dialog_;
    for (int i = 0; i < 2; ++i) {
        const float y = top + 75.f + i * 40.f;
        box(left + 8, y, width - 16.f, 34.f,
            form.selected == i ? vizgfx::Color(42, 75, 95) : vizgfx::Color(30, 40, 55));
        text(left + 14, y + 7,
             (i == 0 ? "Dossier : " + form.directory : "Fichier : " + form.filename) +
                 (form.selected == i ? "_" : ""),
             vizgfx::Color(230, 240, 246));
    }
    text(left + 12, top + 175, "La saisie remplace le champ selectionne.",
         vizgfx::Color(170, 185, 200));
    text(left + 12, top + 200, "L'entrainement continue pendant la saisie.",
         vizgfx::Color(170, 185, 200));
    text(left + 12, top + 240, form.message, vizgfx::Color(245, 185, 110));
}

void Visualizer::renderModelGraphOverlay() {
    model_graph_hits_.clear();
    if (!font_loaded)
        return;
    const auto config = std::atomic_load(&runtime_config_);
    config->requestModelGraph(true); // also handles rebinding to a new model
    model_graph_display_ = config->modelGraph();
    const float width = float(window_width), height = float(window_height);
    const vizgfx::Color white(230, 240, 246), muted(160, 180, 200), accent(100, 215, 210);
    auto box = [&](float x, float y, float w, float h, vizgfx::Color color) {
        vizgfx::RectangleShape r({w, h});
        r.setPosition({x, y});
        r.setFillColor(color);
        window->draw(r);
    };
    auto text = [&](float x, float y, std::string value, vizgfx::Color color, unsigned size = 13) {
        vizgfx::Text t(font);
        t.setCharacterSize(size);
        t.setPosition({x, y});
        t.setFillColor(color);
        t.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        window->draw(t);
    };
    box(0, 0, width, height, vizgfx::Color(16, 23, 32));
    text(20, 12, "GRAPHE DU MODELE / PLANNER   [N / Esc] Fermer", accent, 17);
    text(20, 38,
         "Molette : zoom | Glisser : deplacer | R : reinitialiser | Clic : details | X : PNG",
         muted);
    if (!model_graph_display_) {
        text(20, 72, "Aucun modele attache. En attente d'un instantane du modele.", white);
        return;
    }
    const auto &graph = *model_graph_display_;
    const auto &nodes = graph.at("nodes");
    const bool planned = graph.value("planned", false);
    text(20, 64,
         "Planner : " + graph.value("mode", std::string("inconnu")) + " | " +
             (graph.value("training", false) ? "training" : "inference") +
             " | fusion : " + (graph.value("fusion", false) ? "on" : "off") +
             " | reuse : " + (graph.value("buffer_reuse", false) ? "on" : "off") +
             " | layers : " + std::to_string(nodes.size()),
         white);
    text(20, 106, Mimir::Viz::modelGraphSummary(graph), accent, 12);
    if (planned) {
        const auto &plan = graph.at("plan");
        const auto &stats = plan.at("stats");
        text(20, 86,
             "Octets : tenseurs " + stats.at("tensor_logical_bytes").dump() + " | pic (plan) " +
                 stats.at("tensor_physical_peak").dump() + " | reutilises (exec) " +
                 std::to_string(stats.value("buffer_reuse_bytes", size_t(0))) + " | transferts " +
                 stats.at("transfer_bytes").dump() + " | scratch " +
                 stats.at("scratch_peak").dump(),
             muted);
    } else
        text(20, 86, "Plan indisponible : topologie seule. Les placements ne sont pas mesures.",
             muted);
    const float top = 134.f, bottom = std::max(top + 1.f, height - 174.f);
    const float canvas_h = bottom - top, canvas_w = std::max(1.f, width - 40.f);
    model_graph_canvas_ = make_rect(20.f, top, canvas_w, canvas_h);
    const float view_h = canvas_h / model_graph_zoom_, view_w = canvas_w / model_graph_zoom_;
    const auto layout = Mimir::Viz::modelGraphTree(graph);
    const float extent_x = layout.width(), extent_y = layout.height();
    model_graph_max_x_ = std::max(0.f, extent_x - view_w);
    model_graph_max_y_ = std::max(0.f, extent_y - view_h);
    if (!model_graph_camera_changed_) {
        model_graph_x_ = std::clamp(model_graph_x_, 0.f, model_graph_max_x_);
        model_graph_y_ = std::clamp(model_graph_y_, 0.f, model_graph_max_y_);
    }
    // Wide branching graphs may place every card outside the initial viewport.
    // Keep a real node visible instead of presenting an apparently empty graph.
    bool visible_node = false;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto center = layout.position(i);
        visible_node =
            visible_node || (center.x + layout.card_width * .5f >= model_graph_x_ &&
                             center.x - layout.card_width * .5f <= model_graph_x_ + view_w &&
                             center.y + layout.card_height * .5f >= model_graph_y_ &&
                             center.y - layout.card_height * .5f <= model_graph_y_ + view_h);
    }
    if (!model_graph_camera_changed_ && !visible_node && !nodes.empty()) {
        const auto center = layout.position(std::min(model_graph_selected_, nodes.size() - 1));
        model_graph_x_ = std::clamp(center.x - view_w * .5f, 0.f, model_graph_max_x_);
        model_graph_y_ = std::clamp(center.y - view_h * .5f, 0.f, model_graph_max_y_);
    }
    const auto old = window->getView();
    vizgfx::View view(make_rect(model_graph_x_, model_graph_y_, view_w, view_h));
    view.setViewport(make_rect(20.f / std::max(1.f, width), top / std::max(1.f, height),
                               canvas_w / std::max(1.f, width), canvas_h / std::max(1.f, height)));
    window->setView(view);
    if (!nodes.empty())
        model_graph_selected_ = std::min(model_graph_selected_, nodes.size() - 1);
    Mimir::Viz::drawModelGraphFusionBlocks(*window, layout, text);
    Mimir::Viz::drawModelGraphTreeEdges(*window, layout, model_graph_selected_);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto &n = nodes[i];
        const auto center = layout.position(i);
        const float x = center.x - layout.card_width * .5f;
        const float y = center.y - layout.card_height * .5f;
        if (x + layout.card_width < model_graph_x_ || x > model_graph_x_ + view_w ||
            y + layout.card_height < model_graph_y_ || y > model_graph_y_ + view_h)
            continue;
        Mimir::Viz::drawModelGraphCard(*window, layout, n, i, i == model_graph_selected_, text);
        const auto rect = make_rect(20.f + (x - model_graph_x_) * model_graph_zoom_,
                                    top + (y - model_graph_y_) * model_graph_zoom_,
                                    layout.card_width * model_graph_zoom_,
                                    layout.card_height * model_graph_zoom_);
        if (auto hit = rect.findIntersection(model_graph_canvas_))
            model_graph_hits_.push_back({*hit, i});
    }
    window->setView(old);
    box(0, bottom, width, height - bottom, vizgfx::Color(22, 32, 44));
    text(20, bottom + 6,
         "Placement prevu par le planner ; ne constitue pas une trace des kernels executes.", muted,
         12);
    if (!nodes.empty()) {
        const auto &n = nodes[model_graph_selected_];
        text(20, bottom + 28,
             n.at("name").get<std::string>() + " : " + n.at("type").get<std::string>(), white);
        text(20, bottom + 49,
             "Entrees : " + n.at("inputs").dump() + " -> " + n.at("output").get<std::string>(),
             white, 12);
        text(20, bottom + 70,
             "Runtime : " + n.at("runtime").get<std::string>() +
                 " | capacite : " + n.at("capability").get<std::string>() +
                 " | skip : " + (n.value("skip", false) ? "oui" : "non") + " | fusion vers : " +
                 (n.contains("fused_into") ? n.at("fused_into").dump() : "aucune"),
             accent, 12);
        text(20, bottom + 91,
             "Shape : " + (n.contains("shape") ? n.at("shape").dump() : "inconnue") +
                 " | octets : " + (n.contains("bytes") ? n.at("bytes").dump() : "inconnus") +
                 " | scratch : " + std::to_string(n.value("scratch_bytes", size_t(0))),
             muted, 12);
        text(20, bottom + 113,
             "Entrees externes : " + std::to_string(graph.at("external_inputs").size()) +
                 " | mise a jour au prochain forward actif (max 2/s)",
             muted, 12);
        if (n.contains("fusion_forward_decision") &&
            n["fusion_forward_decision"].value("fused", false)) {
            const auto &choice = n["fusion_forward_decision"];
            text(20, bottom + 132,
                 "Planner fusion : " + choice.value("runtime", std::string()) +
                     " | plafond CPU : " + std::to_string(choice.value("cpu_workers", 1)),
                 accent, 11);
        } else if (!n.value("kernel_fused", false) && n.contains("forward_execution_choices")) {
            for (const auto &choice : n["forward_execution_choices"])
                if (choice.value("runtime", std::string()) == "CPU") {
                    text(20, bottom + 132,
                         "Profil CPU mesure : max " +
                             std::to_string(choice.value("cpu_workers", 1)) + " workers | " +
                             choice.value("cpu_algorithm", std::string()) + " | " +
                             std::to_string(choice.value("seconds", 0.0) * 1e6) + " us",
                         accent, 11);
                    break;
                }
        }
    } else
        text(20, bottom + 32, "Le modele ne contient aucun layer.", white);
}

void Visualizer::renderSnapshotDialog() {
    if (!snapshot_dialog_visible_ || !font_loaded)
        return;
    const float width = 460.f, height = 326.f;
    const float left = (float(window_width) - width) * .5f;
    const float top = (float(window_height) - height) * .5f;
    auto box = [&](float x, float y, float w, float h, vizgfx::Color color) {
        vizgfx::RectangleShape shape({w, h});
        shape.setPosition({x, y});
        shape.setFillColor(color);
        window->draw(shape);
    };
    auto text = [&](float x, float y, const std::string &value, vizgfx::Color color,
                    unsigned size = 14) {
        vizgfx::Text label(font);
        label.setCharacterSize(size);
        label.setPosition({x, y});
        label.setFillColor(color);
        label.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        window->draw(label);
    };
    box(0, 0, float(window_width), float(window_height), vizgfx::Color(0, 0, 0, 175));
    box(left, top, width, height, vizgfx::Color(25, 33, 45));
    vizgfx::RectangleShape border({width, height});
    border.setPosition({left, top});
    border.setFillColor(vizgfx::Color::Transparent);
    border.setOutlineColor(vizgfx::Color(100, 215, 210));
    border.setOutlineThickness(2.f);
    window->draw(border);
    text(left + 18.f, top + 14.f, "Exporter un snapshot", vizgfx::Color(100, 215, 210), 18);
    text(left + 18.f, top + 40.f, "Espace : selectionner | Entree : confirmer | Echap : annuler",
         vizgfx::Color(175, 188, 202), 11);

    struct Option {
        const char *label;
        bool *checked;
        bool available;
    };
    Option options[] = {{"Fenetre actuelle", &snapshot_include_window_, true},
                        {"Tips des couches (par categorie)", &snapshot_include_layer_tips_,
                         !layer_block_images.empty()},
                        {"Projection", &snapshot_include_projection_, has_projection_thumb_},
                        {"Sortie", &snapshot_include_output_, has_output_thumb_},
                        {"Graphe : couches et activations", &snapshot_graph_tips_, true}};
    for (size_t i = 0; i < std::size(options); ++i) {
        const float y = top + 70.f + float(i) * 34.f;
        if (snapshot_dialog_selected_ == i)
            box(left + 12.f, y - 3.f, width - 24.f, 30.f, vizgfx::Color(48, 61, 78));
        box(left + 22.f, y + 3.f, 18.f, 18.f, vizgfx::Color(38, 48, 61));
        if (*options[i].checked)
            text(left + 25.f, y, "x", vizgfx::Color(100, 215, 210), 15);
        std::string label = options[i].label;
        if (!options[i].available)
            label += " (indisponible)";
        text(left + 50.f, y, label,
             options[i].available ? vizgfx::Color(230, 237, 244) : vizgfx::Color(120, 130, 142));
    }
    const float buttons_y = top + 254.f;
    const bool confirm_selected = snapshot_dialog_selected_ == 5;
    const bool cancel_selected = snapshot_dialog_selected_ == 6;
    box(left + width - 214.f, buttons_y, 104.f, 34.f,
        confirm_selected ? vizgfx::Color(58, 116, 112) : vizgfx::Color(42, 66, 70));
    box(left + width - 100.f, buttons_y, 82.f, 34.f,
        cancel_selected ? vizgfx::Color(83, 68, 68) : vizgfx::Color(54, 51, 54));
    text(left + width - 197.f, buttons_y + 8.f, "Exporter", vizgfx::Color(238, 244, 247), 13);
    text(left + width - 87.f, buttons_y + 8.f, "Annuler", vizgfx::Color(238, 244, 247), 13);
    if (!snapshot_dialog_error_.empty())
        text(left + 18.f, top + 298.f, snapshot_dialog_error_, vizgfx::Color(255, 155, 130), 12);
}

void Visualizer::renderConfigurationOverlay() {
    config_row_rects_.clear();
    if (!font_loaded)
        return;
    const auto rows = std::atomic_load(&runtime_config_)->snapshot();
    auto &editor = config_editor_;
    if (!rows.empty())
        editor.selected = std::min(editor.selected, rows.size() - 1);
    if (editor.editing)
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].key == editor.editing_key)
                editor.selected = i;
    const float left = 20.f, top = 20.f;
    const float width = std::max(100.f, static_cast<float>(window_width) - 40.f);
    const float height = std::max(180.f, static_cast<float>(window_height) - 40.f);
    auto box = [&](float x, float y, float w, float h, vizgfx::Color color) {
        vizgfx::RectangleShape shape({w, h});
        shape.setPosition({x, y});
        shape.setFillColor(color);
        window->draw(shape);
    };
    auto text = [&](float x, float y, const std::string &value, vizgfx::Color color) {
        vizgfx::Text label(font);
        label.setCharacterSize(14);
        label.setPosition({x, y});
        label.setFillColor(color);
        const size_t limit = static_cast<size_t>(std::max(1.f, (width - 32.f) / 8.5f));
        const auto clipped =
            value.size() > limit ? value.substr(0, limit > 3 ? limit - 3 : 0) + "..." : value;
        label.setString(vizgfx::String::fromUtf8(clipped.begin(), clipped.end()));
        window->draw(label);
    };
    const vizgfx::Color white(230, 240, 246), muted(150, 163, 178), accent(100, 215, 210);
    box(0, 0, static_cast<float>(window_width), static_cast<float>(window_height),
        vizgfx::Color(0, 0, 0, 185));
    box(left, top, width, height, vizgfx::Color(22, 29, 39, 255));
    text(left + 12, top + 10, "CONFIGURATION DU MODELE    [C] Fermer   [Esc] Annuler", accent);
    text(left + 12, top + 34,
         "Fleches / molette : choisir. Entree ou clic : modifier. Entree : valider.", muted);
    text(left + 12, top + 58,
         "DIRECT : modifiable maintenant. FIXE : reconstruction / redemarrage requis.", muted);
    const size_t count = static_cast<size_t>(std::max(1.f, (height - 166.f) / 26.f));
    const size_t first = (editor.selected / count) * count;
    float y = top + 86.f;
    for (size_t i = first; i < rows.size() && i < first + count; ++i, y += 26.f) {
        const auto &e = rows[i];
        if (i == editor.selected)
            box(left + 8, y - 2, width - 16, 25, vizgfx::Color(42, 65, 84));
        std::string value = LiveModelConfig::display(e.value);
        if (e.pending)
            value += " -> " + LiveModelConfig::display(*e.pending) + " (en attente)";
        text(left + 14, y,
             (e.owner == LiveModelConfig::Owner::ReadOnly ? "FIXE   " : "DIRECT ") + e.key + " = " +
                 value,
             e.owner == LiveModelConfig::Owner::ReadOnly ? muted : white);
        config_row_rects_.push_back({make_rect(left + 8, y - 2, width - 16, 25), i});
    }
    text(left + 12, top + height - 76,
         editor.message.empty()
             ? (rows.empty() ? "Aucun modele attache" : rows[editor.selected].note)
             : editor.message,
         accent);
    text(left + 12, top + height - 50,
         editor.editing ? editor.editing_key + " > " + editor.buffer + "_"
                        : "Applique au prochain point sur du calcul.",
         white);
    text(left + 12, top + height - 26,
         std::to_string(rows.empty() ? 0 : editor.selected + 1) + "/" + std::to_string(rows.size()),
         muted);
}

void Visualizer::processEvents() {
    if (!window)
        return;

    applyScriptScene();

    // Garantir que les coordonnées UI (pixels) sont actives avant tout hit-test.
    syncUIView();
    const bool script_keyboard_capture =
        script_scene_.value("events", false) && script_scene_.value("capture_keys", false);

    auto publish_live_params = [&](bool bump_version) {
        live_lr_.store(std::clamp(live_ui_lr_, kLiveLRMin, kLiveLRMax), std::memory_order_relaxed);
        live_lr_warmup_steps_.store(std::max(0, live_ui_lr_warmup_steps_),
                                    std::memory_order_relaxed);
        live_kl_beta_.store(std::clamp(live_ui_kl_beta_, 0.0f, 1.0f), std::memory_order_relaxed);
        live_kl_warmup_steps_.store(std::max(0, live_ui_kl_warmup_steps_),
                                    std::memory_order_relaxed);
        live_kl_enabled_.store(live_ui_kl_enabled_, std::memory_order_relaxed);
        live_recon_loss_index_.store(
            std::clamp(live_ui_recon_loss_index_, 0,
                       int(mimir::viz::reconstructionLossNames.size()) - 1),
            std::memory_order_relaxed);
        if (bump_version) {
            live_params_version_.fetch_add(1, std::memory_order_relaxed);
        }
    };

    auto request_kl_weight = [&](bool mu, const std::string &value) {
        std::string error;
        return std::atomic_load(&runtime_config_)
            ->request(mu ? "kl_mu_weight" : "kl_logvar_weight", value, error);
    };
    auto split_kl_drag = [](LiveDragTarget target) {
        return target == LiveDragTarget::KLMu || target == LiveDragTarget::KLLogvar;
    };

    auto apply_live_slider_from_mouse = [&](LiveDragTarget target, const vizgfx::Vector2f &mouse) {
        auto apply_t_on_track = [&](const std::optional<vizgfx::FloatRect> &track, auto fn) {
            if (!track.has_value())
                return;
            const float denom = std::max(1.0f, track->size.x);
            const float t = clamp01((mouse.x - track->position.x) / denom);
            fn(t);
        };

        if (split_kl_drag(target)) {
            const bool mu = target == LiveDragTarget::KLMu;
            apply_t_on_track(mu ? last_live_mu_track_ : last_live_logvar_track_, [&](float t) {
                const float weight = t * 4.0f;
                if (request_kl_weight(mu, std::to_string(weight)))
                    (mu ? live_ui_kl_mu_weight_ : live_ui_kl_logvar_weight_) = weight;
            });
        } else if (target == LiveDragTarget::LR) {
            apply_t_on_track(last_live_lr_track_, [&](float t) { live_ui_lr_ = lr_from_t(t); });
        } else if (target == LiveDragTarget::LRWarmup) {
            apply_t_on_track(last_live_lrwu_track_,
                             [&](float t) { live_ui_lr_warmup_steps_ = warmup_from_t(t); });
        } else if (target == LiveDragTarget::KLBeta) {
            apply_t_on_track(last_live_klb_track_,
                             [&](float t) { live_ui_kl_beta_ = klbeta_from_t(t); });
        } else if (target == LiveDragTarget::KLWarmup) {
            apply_t_on_track(last_live_klwu_track_,
                             [&](float t) { live_ui_kl_warmup_steps_ = warmup_from_t(t); });
        }
    };

    auto apply_detection_threshold_from_mouse = [&](const vizgfx::Vector2f &mouse) {
        if (!last_detection_threshold_track_.has_value())
            return;
        const auto &track = *last_detection_threshold_track_;
        const float inner_x = track.position.x + 4.0f;
        const float inner_w = std::max(1.0f, track.size.x - 8.0f);
        detection_score_threshold_ = clamp01((mouse.x - inner_x) / inner_w);
    };

    auto trim_local = [](const std::string &s) -> std::string {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
            ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
            --b;
        return s.substr(a, b - a);
    };

    auto commit_blocks_tips_limit = [&]() {
        const std::string trimmed = trim_local(blocks_tips_limit_input_);
        if (trimmed.empty() || trimmed == "ALL" || trimmed == "all" || trimmed == "0") {
            blocks_tips_visible_limit_ = 0;
        } else {
            try {
                const int v = std::stoi(trimmed);
                blocks_tips_visible_limit_ = std::max(0, v);
            } catch (...) {
                // Entrée invalide: conserver l'ancienne valeur.
            }
        }
        blocks_tips_limit_editing_ = false;
        blocks_tips_limit_input_.clear();
        saveUILayoutToLast();
    };

    auto commit_live_input = [&]() {
        if (live_input_target_ == LiveInputTarget::None)
            return;
        const std::string trimmed = trim_local(live_input_buffer_);
        bool ok = false;

        try {
            if (live_input_target_ == LiveInputTarget::KLMu ||
                live_input_target_ == LiveInputTarget::KLLogvar) {
                ok = request_kl_weight(live_input_target_ == LiveInputTarget::KLMu, trimmed);
            } else if (live_input_target_ == LiveInputTarget::LR) {
                const float v = std::stof(trimmed);
                if (std::isfinite(v)) {
                    live_ui_lr_ = std::clamp(v, kLiveLRMin, kLiveLRMax);
                    ok = true;
                }
            } else if (live_input_target_ == LiveInputTarget::KLBeta) {
                const float v = std::stof(trimmed);
                if (std::isfinite(v)) {
                    live_ui_kl_beta_ = std::clamp(v, 0.0f, 1.0f);
                    ok = true;
                }
            } else if (live_input_target_ == LiveInputTarget::LRWarmup) {
                const int v = std::stoi(trimmed);
                live_ui_lr_warmup_steps_ = std::clamp(v, 0, kLiveWarmupMax);
                ok = true;
            } else if (live_input_target_ == LiveInputTarget::KLWarmup) {
                const int v = std::stoi(trimmed);
                live_ui_kl_warmup_steps_ = std::clamp(v, 0, kLiveWarmupMax);
                ok = true;
            }
        } catch (...) {
            ok = false;
        }

        if (ok) {
            if (live_input_target_ != LiveInputTarget::KLMu &&
                live_input_target_ != LiveInputTarget::KLLogvar) {
                live_overrides_enabled_.store(true, std::memory_order_relaxed);
                publish_live_params(true);
            }
            live_input_target_ = LiveInputTarget::None;
            live_input_buffer_.clear();
            live_input_error_until_ms_ = 0;
        } else {
            live_input_error_until_ms_ = steady_now_ms() + 900;
        }
    };

    while (const std::optional<vizgfx::Event> event_opt = window->pollEvent()) {
        const vizgfx::Event &event = *event_opt;

        if (event.is<vizgfx::Event::Closed>()) {
            emitScriptEvent({{"type", "close"}});
            setLatentSpaceVisible(false);
            window->close();
            continue;
        }

        if (const auto *resized = event.getIf<vizgfx::Event::Resized>()) {
            emitScriptEvent(
                {{"type", "resize"}, {"width", resized->size.x}, {"height", resized->size.y}});
            window_width = static_cast<int>(resized->size.x);
            window_height = static_cast<int>(resized->size.y);
            syncUIView();
            if (panel_manager_visible_)
                layoutPanelManager();
            continue;
        }

        if (panel_manager_swallow_release_) {
            // A backend may deliver TextEntered after the key that dismissed
            // the modal. Consume the whole closing gesture before returning
            // input ownership to a script or an underlying control.
            if (event.is<vizgfx::Event::TextEntered>())
                continue;
            if (event.is<vizgfx::Event::MouseButtonReleased>() ||
                event.is<vizgfx::Event::KeyReleased>()) {
                panel_manager_swallow_release_ = false;
                continue;
            }
        }
        if (event.is<vizgfx::Event::MouseButtonPressed>() || event.is<vizgfx::Event::KeyPressed>())
            panel_manager_swallow_release_ = false;
        if (panel_manager_visible_) {
            const size_t count = static_cast<size_t>(PanelId::Count);
            auto activate = [&] {
                if (panel_manager_selected_ < count) {
                    const auto id = static_cast<PanelId>(panel_manager_selected_);
                    setPanelVisible(id, !isPanelVisible(id));
                } else if (panel_manager_selected_ == count) {
                    for (size_t index = 0; index < count; ++index)
                        setPanelVisible(static_cast<PanelId>(index), true);
                } else {
                    panel_manager_visible_ = false;
                    panel_manager_swallow_release_ = true;
                }
            };
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                if (key->code == vizgfx::Keyboard::Key::Escape) {
                    panel_manager_visible_ = false;
                    panel_manager_swallow_release_ = true;
                } else if (key->code == vizgfx::Keyboard::Key::Up ||
                           (key->code == vizgfx::Keyboard::Key::Tab && key->shift)) {
                    panel_manager_selected_ = (panel_manager_selected_ + count + 1) % (count + 2);
                    layoutPanelManager(true);
                } else if (key->code == vizgfx::Keyboard::Key::Down ||
                           key->code == vizgfx::Keyboard::Key::Tab) {
                    panel_manager_selected_ = (panel_manager_selected_ + 1) % (count + 2);
                    layoutPanelManager(true);
                } else if (key->code == vizgfx::Keyboard::Key::Enter ||
                           key->code == vizgfx::Keyboard::Key::Space)
                    activate();
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                const auto point = window->mapPixelToCoords(click->position);
                if (click->button == vizgfx::Mouse::Button::Left) {
                    if ((panel_manager_close_rect_ && panel_manager_close_rect_->contains(point)) ||
                        (panel_manager_dismiss_rect_ &&
                         panel_manager_dismiss_rect_->contains(point)) ||
                        (panel_manager_body_rect_ && !panel_manager_body_rect_->contains(point))) {
                        panel_manager_visible_ = false;
                        panel_manager_swallow_release_ = true;
                    } else if (panel_manager_show_all_rect_ &&
                               panel_manager_show_all_rect_->contains(point)) {
                        panel_manager_selected_ = count;
                        activate();
                    } else
                        for (size_t index = 0; index < count; ++index) {
                            if (panel_manager_row_rects_[index] &&
                                panel_manager_row_rects_[index]->contains(point)) {
                                panel_manager_selected_ = index;
                                activate();
                                break;
                            }
                        }
                }
            } else if (const auto *wheel = event.getIf<vizgfx::Event::MouseWheelScrolled>()) {
                if (panel_manager_list_rect_ &&
                    panel_manager_list_rect_->contains(window->mapPixelToCoords(wheel->position))) {
                    panel_manager_scroll_y_ =
                        std::clamp(panel_manager_scroll_y_ - wheel->delta * kPanelManagerRowHeight,
                                   0.f, panel_manager_scroll_max_);
                    layoutPanelManager();
                }
            } else if (const auto *move = event.getIf<vizgfx::Event::MouseMoved>())
                picker_mouse_ = window->mapPixelToCoords(move->position);
            continue;
        }

        if (show_latent_space_) {
            if (latent_space_term_editing_) {
                if (const auto *release = event.getIf<vizgfx::Event::KeyReleased>())
                    if (release->code == vizgfx::Keyboard::Key::T)
                        latent_space_term_open_text_ = false;
                if (const auto *text = event.getIf<vizgfx::Event::TextEntered>()) {
                    const uint32_t c = text->unicode;
                    if (latent_space_term_open_text_) {
                        latent_space_term_open_text_ = false;
                        if (c == 't' || c == 'T')
                            continue;
                    }
                    if (c >= 32 && c != 127 && c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff) &&
                        latent_space_term_query_.size() < 128) {
                        if (c < 128)
                            latent_space_term_query_ += char(c);
                        else if (c < 2048) {
                            latent_space_term_query_ += char(0xc0 | (c >> 6));
                            latent_space_term_query_ += char(0x80 | (c & 63));
                        } else if (c < 65536) {
                            latent_space_term_query_ += char(0xe0 | (c >> 12));
                            latent_space_term_query_ += char(0x80 | ((c >> 6) & 63));
                            latent_space_term_query_ += char(0x80 | (c & 63));
                        } else {
                            latent_space_term_query_ += char(0xf0 | (c >> 18));
                            latent_space_term_query_ += char(0x80 | ((c >> 12) & 63));
                            latent_space_term_query_ += char(0x80 | ((c >> 6) & 63));
                            latent_space_term_query_ += char(0x80 | (c & 63));
                        }
                    }
                    continue;
                }
                if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                    if (key->code == vizgfx::Keyboard::Key::Enter)
                        latent_space_term_editing_ = false;
                    else if (key->code == vizgfx::Keyboard::Key::Escape) {
                        latent_space_term_editing_ = false;
                        latent_space_term_query_.clear();
                    } else if (key->code == vizgfx::Keyboard::Key::Backspace &&
                               !latent_space_term_query_.empty()) {
                        size_t index = latent_space_term_query_.size() - 1;
                        while (index > 0 &&
                               (static_cast<unsigned char>(latent_space_term_query_[index]) &
                                0xc0) == 0x80)
                            --index;
                        latent_space_term_query_.resize(index);
                    }
                    continue;
                }
            }
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                if (key->code == vizgfx::Keyboard::Key::Escape) {
                    setLatentSpaceVisible(false);
                } else if (key->code == vizgfx::Keyboard::Key::T) {
                    latent_space_term_editing_ = true;
                    latent_space_term_open_text_ = true;
                    latent_space_term_query_.clear();
                    if (const auto control = std::atomic_load(&latent_space_control_)) {
                        control->setCorrelationsEnabled(false);
                        control->setNeuronsEnabled(false);
                        control->setLiveWeightsEnabled(false);
                        control->requestSnapshot();
                    }
                } else if (key->code == vizgfx::Keyboard::Key::R) {
                    latent_space_yaw_ = -0.55f;
                    latent_space_pitch_ = 0.25f;
                    latent_space_zoom_ = 1.0f;
                    latent_space_pan_ = {};
                } else if (key->code == vizgfx::Keyboard::Key::Left ||
                           key->code == vizgfx::Keyboard::Key::Right ||
                           key->code == vizgfx::Keyboard::Key::Up ||
                           key->code == vizgfx::Keyboard::Key::Down) {
                    const float dx = key->code == vizgfx::Keyboard::Key::Left    ? -.08f
                                     : key->code == vizgfx::Keyboard::Key::Right ? .08f
                                                                                 : 0.f;
                    const float dy = key->code == vizgfx::Keyboard::Key::Up     ? -.08f
                                     : key->code == vizgfx::Keyboard::Key::Down ? .08f
                                                                                : 0.f;
                    if (key->shift) {
                        latent_space_pan_.x += dx;
                        latent_space_pan_.y += dy;
                    } else {
                        latent_space_yaw_ += dx;
                        latent_space_pitch_ = std::clamp(latent_space_pitch_ + dy, -1.35f, 1.35f);
                    }
                } else if (key->code == vizgfx::Keyboard::Key::F) {
                    if (latent_space_displayed_projection_)
                        for (const auto &point : latent_space_displayed_projection_->points) {
                            if (point.label != latent_space_selected_label_)
                                continue;
                            const bool topology =
                                latent_space_displayed_projection_->neuron_mode ||
                                latent_space_displayed_projection_->live_weight_mode;
                            const size_t index =
                                size_t(&point - latent_space_displayed_projection_->points.data());
                            const auto position = index < latent_space_displayed_positions_.size()
                                                      ? latent_space_displayed_positions_[index]
                                                  : latent_space_organic_ && topology
                                                      ? mimir::viz::organicNetworkPosition(point)
                                                      : point.position;
                            const float cy = std::cos(latent_space_yaw_),
                                        sy = std::sin(latent_space_yaw_);
                            const float cp = std::cos(latent_space_pitch_),
                                        sp = std::sin(latent_space_pitch_);
                            const float x = position[0] * cy - position[2] * sy,
                                        z = position[0] * sy + position[2] * cy;
                            const float y = position[1] * cp - z * sp,
                                        depth = position[1] * sp + z * cp;
                            const auto &canvas = last_latent_space_canvas_rect_;
                            const float scale = std::min(canvas.size.x, canvas.size.y) * .21f *
                                                latent_space_zoom_ * 4.5f /
                                                std::max(1.4f, 6.f + depth);
                            latent_space_pan_ = {-x * scale / std::max(1.f, canvas.size.x),
                                                 y * scale / std::max(1.f, canvas.size.y)};
                            break;
                        }
                } else if (key->code == vizgfx::Keyboard::Key::B) {
                    if (const auto control = std::atomic_load(&latent_space_control_)) {
                        latent_space_organic_ = true;
                        control->setLiveWeightsEnabled(true);
                        control->setRealtimeEnabled(true);
                    }
                } else if (key->code == vizgfx::Keyboard::Key::H) {
                    latent_space_heatspots_ = !latent_space_heatspots_;
                    if (latent_space_heatspots_)
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            control->setLiveWeightsEnabled(true);
                            control->setRealtimeEnabled(true);
                        }
                } else if (key->code == vizgfx::Keyboard::Key::S) {
                    latent_space_synapses_ = !latent_space_synapses_;
                    if (latent_space_synapses_)
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            control->setLiveWeightsEnabled(true);
                            control->setRealtimeEnabled(true);
                        }
                } else if (key->code == vizgfx::Keyboard::Key::O) {
                    latent_space_organic_ = !latent_space_organic_;
                } else if (key->code == vizgfx::Keyboard::Key::X) {
                    dragging_latent_space_ = false;
                    saveLatentSpaceExport();
                }
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                const auto camera_point = window->mapPixelToCoords(click->position);
                if (click->button != vizgfx::Mouse::Button::Left &&
                    last_latent_space_canvas_rect_.contains(camera_point)) {
                    dragging_latent_space_ = true;
                    panning_latent_space_ = true;
                    latent_space_last_mouse_ = latent_space_press_mouse_ = camera_point;
                }
                if (click->button == vizgfx::Mouse::Button::Left) {
                    const auto point = window->mapPixelToCoords(click->position);
                    if (last_latent_space_brain_rect_ &&
                        last_latent_space_brain_rect_->contains(point)) {
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            latent_space_organic_ = true;
                            control->setLiveWeightsEnabled(true);
                            control->setRealtimeEnabled(true);
                        }
                    } else if (last_latent_space_synapses_rect_ &&
                               last_latent_space_synapses_rect_->contains(point)) {
                        latent_space_synapses_ = !latent_space_synapses_;
                        if (latent_space_synapses_)
                            if (const auto control = std::atomic_load(&latent_space_control_)) {
                                control->setLiveWeightsEnabled(true);
                                control->setRealtimeEnabled(true);
                            }
                    } else if (last_latent_space_heatspots_rect_ &&
                               last_latent_space_heatspots_rect_->contains(point)) {
                        latent_space_heatspots_ = !latent_space_heatspots_;
                        if (latent_space_heatspots_)
                            if (const auto control = std::atomic_load(&latent_space_control_)) {
                                control->setLiveWeightsEnabled(true);
                                control->setRealtimeEnabled(true);
                            }
                    } else if (last_latent_space_organic_rect_ &&
                               last_latent_space_organic_rect_->contains(point)) {
                        latent_space_organic_ = !latent_space_organic_;
                    } else if (last_latent_space_close_rect_ &&
                               last_latent_space_close_rect_->contains(point)) {
                        setLatentSpaceVisible(false);
                    } else if (last_latent_space_export_rect_ &&
                               last_latent_space_export_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        saveLatentSpaceExport();
                    } else if (last_latent_space_realtime_rect_ &&
                               last_latent_space_realtime_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->available.load(std::memory_order_acquire))
                                control->setRealtimeEnabled(
                                    !control->realtime_enabled.load(std::memory_order_acquire));
                        }
                    } else if (last_latent_space_correlations_rect_ &&
                               last_latent_space_correlations_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->available.load(std::memory_order_acquire)) {
                                control->setCorrelationsEnabled(
                                    !control->correlations_enabled.load(std::memory_order_acquire));
                                control->requestSnapshot();
                            }
                        }
                    } else if (last_latent_space_neurons_rect_ &&
                               last_latent_space_neurons_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->available.load(std::memory_order_acquire)) {
                                control->setNeuronsEnabled(
                                    !control->neurons_enabled.load(std::memory_order_acquire));
                                control->requestSnapshot();
                            }
                        }
                    } else if (last_latent_space_live_weights_rect_ &&
                               last_latent_space_live_weights_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->available.load(std::memory_order_acquire)) {
                                control->setLiveWeightsEnabled(
                                    !control->live_weights_enabled.load(std::memory_order_acquire));
                                control->requestSnapshot();
                            }
                        }
                    } else if (last_latent_space_correlation_all_rect_ &&
                               last_latent_space_correlation_all_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->correlations_enabled.load(std::memory_order_acquire))
                                latent_space_correlation_show_all_candidates_ =
                                    !latent_space_correlation_show_all_candidates_;
                        }
                    } else if (last_latent_space_correlation_clear_rect_ &&
                               last_latent_space_correlation_clear_rect_->contains(point)) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->correlations_enabled.load(std::memory_order_acquire)) {
                                control->clearCorrelations();
                                control->requestSnapshot();
                            }
                        }
                    } else if ((last_latent_space_correlation_minus_rect_ &&
                                last_latent_space_correlation_minus_rect_->contains(point)) ||
                               (last_latent_space_correlation_plus_rect_ &&
                                last_latent_space_correlation_plus_rect_->contains(point))) {
                        dragging_latent_space_ = false;
                        if (const auto control = std::atomic_load(&latent_space_control_)) {
                            if (control->correlations_enabled.load(std::memory_order_acquire) &&
                                !latent_space_correlation_show_all_candidates_) {
                                const bool increase =
                                    last_latent_space_correlation_plus_rect_ &&
                                    last_latent_space_correlation_plus_rect_->contains(point);
                                latent_space_correlation_threshold_ =
                                    std::clamp(latent_space_correlation_threshold_ +
                                                   (increase ? 0.05f : -0.05f),
                                               0.30f, 0.95f);
                            }
                        }
                    } else if (last_latent_space_canvas_rect_.contains(point)) {
                        dragging_latent_space_ = true;
                        panning_latent_space_ = false;
                        latent_space_last_mouse_ = latent_space_press_mouse_ = point;
                    }
                }
            } else if (const auto *release = event.getIf<vizgfx::Event::MouseButtonReleased>()) {
                const auto point = window->mapPixelToCoords(release->position);
                if (dragging_latent_space_ && !panning_latent_space_ &&
                    std::abs(point.x - latent_space_press_mouse_.x) +
                            std::abs(point.y - latent_space_press_mouse_.y) <
                        4.f) {
                    latent_space_selected_label_.clear();
                    latent_space_term_query_.clear();
                    for (const auto &hit : last_latent_space_point_hits_)
                        if (hit.first.contains(point) && latent_space_displayed_projection_ &&
                            hit.second < latent_space_displayed_projection_->points.size())
                            latent_space_selected_label_ =
                                latent_space_displayed_projection_->points[hit.second].label;
                }
                dragging_latent_space_ = false;
                panning_latent_space_ = false;
            } else if (const auto *move = event.getIf<vizgfx::Event::MouseMoved>()) {
                const auto point = window->mapPixelToCoords(move->position);
                picker_mouse_ = point;
                if (dragging_latent_space_) {
                    if (panning_latent_space_) {
                        latent_space_pan_.x += (point.x - latent_space_last_mouse_.x) /
                                               std::max(1.f, last_latent_space_canvas_rect_.size.x);
                        latent_space_pan_.y += (point.y - latent_space_last_mouse_.y) /
                                               std::max(1.f, last_latent_space_canvas_rect_.size.y);
                    } else {
                        latent_space_yaw_ += (point.x - latent_space_last_mouse_.x) * 0.009f;
                        latent_space_pitch_ = std::clamp(
                            latent_space_pitch_ + (point.y - latent_space_last_mouse_.y) * 0.009f,
                            -1.35f, 1.35f);
                    }
                    latent_space_last_mouse_ = point;
                }
            } else if (const auto *wheel = event.getIf<vizgfx::Event::MouseWheelScrolled>()) {
                const auto point = window->mapPixelToCoords(wheel->position);
                const auto &canvas = last_latent_space_canvas_rect_;
                if (canvas.contains(point)) {
                    const float zoom =
                        std::clamp(latent_space_zoom_ * std::pow(1.12f, wheel->delta), .05f, 50.f);
                    const float factor = zoom / latent_space_zoom_;
                    latent_space_pan_.x =
                        factor * latent_space_pan_.x +
                        (1.f - factor) *
                            ((point.x - canvas.position.x) / std::max(1.f, canvas.size.x) - .5f);
                    latent_space_pan_.y =
                        factor * latent_space_pan_.y +
                        (1.f - factor) *
                            ((point.y - canvas.position.y) / std::max(1.f, canvas.size.y) - .5f);
                    latent_space_zoom_ = zoom;
                }
            }
            continue;
        }

        if (snapshot_dialog_visible_) {
            auto toggle_option = [&](size_t index) {
                if (index == 0)
                    snapshot_include_window_ = !snapshot_include_window_;
                else if (index == 1 && !layer_block_images.empty())
                    snapshot_include_layer_tips_ = !snapshot_include_layer_tips_;
                else if (index == 2 && has_projection_thumb_)
                    snapshot_include_projection_ = !snapshot_include_projection_;
                else if (index == 3 && has_output_thumb_)
                    snapshot_include_output_ = !snapshot_include_output_;
                else if (index == 4)
                    snapshot_graph_tips_ = !snapshot_graph_tips_;
                snapshot_dialog_error_.clear();
            };
            auto confirm_snapshot = [&]() {
                if (!snapshot_include_window_ &&
                    !(snapshot_include_layer_tips_ && !layer_block_images.empty()) &&
                    !(snapshot_include_projection_ && has_projection_thumb_) &&
                    !(snapshot_include_output_ && has_output_thumb_)) {
                    snapshot_dialog_error_ = "Selectionne au moins un element disponible.";
                    return;
                }
                snapshot_requested_ = true;
                snapshot_dialog_visible_ = false;
            };
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                if (key->code == vizgfx::Keyboard::Key::Escape) {
                    snapshot_dialog_visible_ = false;
                    snapshot_dialog_error_.clear();
                } else if (key->code == vizgfx::Keyboard::Key::Up) {
                    snapshot_dialog_selected_ = (snapshot_dialog_selected_ + 6) % 7;
                } else if (key->code == vizgfx::Keyboard::Key::Down ||
                           key->code == vizgfx::Keyboard::Key::Tab) {
                    snapshot_dialog_selected_ = (snapshot_dialog_selected_ + 1) % 7;
                } else if (key->code == vizgfx::Keyboard::Key::Space) {
                    if (snapshot_dialog_selected_ < 5)
                        toggle_option(snapshot_dialog_selected_);
                } else if (key->code == vizgfx::Keyboard::Key::Enter) {
                    if (snapshot_dialog_selected_ < 5)
                        toggle_option(snapshot_dialog_selected_);
                    else if (snapshot_dialog_selected_ == 5)
                        confirm_snapshot();
                    else
                        snapshot_dialog_visible_ = false;
                }
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                if (click->button == vizgfx::Mouse::Button::Left) {
                    const float left = (float(window_width) - 460.f) * .5f;
                    const float top = (float(window_height) - 326.f) * .5f;
                    const float x = float(click->position.x), y = float(click->position.y);
                    if (x >= left + 12.f && x <= left + 448.f && y >= top + 67.f &&
                        y < top + 237.f) {
                        const size_t option = static_cast<size_t>((y - (top + 67.f)) / 34.f);
                        if (option < 5) {
                            snapshot_dialog_selected_ = option;
                            toggle_option(option);
                        }
                    } else if (y >= top + 254.f && y <= top + 288.f && x >= left + 246.f &&
                               x <= left + 442.f) {
                        if (x < left + 360.f) {
                            snapshot_dialog_selected_ = 5;
                            confirm_snapshot();
                        } else {
                            snapshot_dialog_selected_ = 6;
                            snapshot_dialog_visible_ = false;
                        }
                    }
                }
            }
            continue;
        }

        if (debug_json_dialog_.visible) {
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                if (key->code == vizgfx::Keyboard::Key::Escape)
                    debug_json_dialog_.visible = false;
                else if (key->code == vizgfx::Keyboard::Key::Tab ||
                         key->code == vizgfx::Keyboard::Key::Up ||
                         key->code == vizgfx::Keyboard::Key::Down)
                    debug_json_dialog_.move();
                else if (key->code == vizgfx::Keyboard::Key::Enter)
                    debug_json_dialog_.submit(*std::atomic_load(&runtime_config_));
            } else if (const auto *text = event.getIf<vizgfx::Event::TextEntered>()) {
                debug_json_dialog_.text(text->unicode);
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                const float top = std::max(20.f, (static_cast<float>(window_height) - 280.f) / 2.f);
                if (click->position.y >= top + 75.f && click->position.y < top + 155.f) {
                    debug_json_dialog_.selected = click->position.y < top + 115.f ? 0 : 1;
                    debug_json_dialog_.replace = true;
                }
            }
            continue;
        }
        if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
            if (show_model_graph_) {
                if (key->code == vizgfx::Keyboard::Key::N ||
                    key->code == vizgfx::Keyboard::Key::Escape) {
                    show_model_graph_ = false;
                    model_graph_dragging_ = false;
                    std::atomic_load(&runtime_config_)->requestModelGraph(false);
                } else if (key->code == vizgfx::Keyboard::Key::Down)
                    model_graph_y_ += 100.f;
                else if (key->code == vizgfx::Keyboard::Key::Up)
                    model_graph_y_ -= 100.f;
                else if (key->code == vizgfx::Keyboard::Key::Right)
                    model_graph_x_ += 150.f;
                else if (key->code == vizgfx::Keyboard::Key::Left)
                    model_graph_x_ -= 150.f;
                else if (key->code == vizgfx::Keyboard::Key::R) {
                    model_graph_x_ = model_graph_y_ = 0.f;
                    model_graph_zoom_ = 1.f;
                    model_graph_dragging_ = false;
                    model_graph_camera_changed_ = false;
                } else if (key->code == vizgfx::Keyboard::Key::X)
                    model_graph_png_requested_ = true;
                continue;
            }
            if (!script_keyboard_capture && !show_help_overlay_ && !config_editor_.visible &&
                !zoom_active_ && live_input_target_ == LiveInputTarget::None &&
                !blocks_tips_limit_editing_ && key->code == vizgfx::Keyboard::Key::N &&
                !key->control) {
                show_model_graph_ = true;
                std::atomic_load(&runtime_config_)->requestModelGraph(true);
                continue;
            }
            if (show_help_overlay_) {
                if (key->code == vizgfx::Keyboard::Key::H ||
                    key->code == vizgfx::Keyboard::Key::Escape)
                    show_help_overlay_ = false;
                else if (key->code == vizgfx::Keyboard::Key::Up ||
                         key->code == vizgfx::Keyboard::Key::Down)
                    help_scroll_y_ = std::clamp(
                        help_scroll_y_ + (key->code == vizgfx::Keyboard::Key::Down ? 48.f : -48.f),
                        0.f, help_scroll_max_);
                continue;
            }
            if (!script_keyboard_capture && !config_editor_.editing &&
                live_input_target_ == LiveInputTarget::None && !blocks_tips_limit_editing_ &&
                key->code == vizgfx::Keyboard::Key::C && !key->control) {
                config_editor_.toggle();
                continue;
            }
        }
        if (show_model_graph_) {
            if (const auto *wheel = event.getIf<vizgfx::Event::MouseWheelScrolled>()) {
                const vizgfx::Vector2f point{float(wheel->position.x), float(wheel->position.y)};
                if (model_graph_canvas_.contains(point)) {
                    const float zoom =
                        std::clamp(model_graph_zoom_ * std::pow(1.15f, wheel->delta), .08f, 4.f);
                    model_graph_x_ += (point.x - model_graph_canvas_.position.x) *
                                      (1.f / model_graph_zoom_ - 1.f / zoom);
                    model_graph_y_ += (point.y - model_graph_canvas_.position.y) *
                                      (1.f / model_graph_zoom_ - 1.f / zoom);
                    model_graph_zoom_ = zoom;
                    model_graph_camera_changed_ = true;
                    model_graph_hits_.clear();
                }
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                const vizgfx::Vector2f point{float(click->position.x), float(click->position.y)};
                if (model_graph_canvas_.contains(point)) {
                    model_graph_dragging_ = true;
                    model_graph_last_mouse_ = point;
                    if (click->button == vizgfx::Mouse::Button::Left)
                        for (const auto &hit : model_graph_hits_)
                            if (hit.first.contains(point))
                                model_graph_selected_ = hit.second;
                }
            } else if (event.is<vizgfx::Event::MouseButtonReleased>() ||
                       event.is<vizgfx::Event::FocusLost>()) {
                model_graph_dragging_ = false;
            } else if (const auto *move = event.getIf<vizgfx::Event::MouseMoved>()) {
                if (model_graph_dragging_) {
                    const vizgfx::Vector2f point{float(move->position.x), float(move->position.y)};
                    model_graph_x_ -= (point.x - model_graph_last_mouse_.x) / model_graph_zoom_;
                    model_graph_y_ -= (point.y - model_graph_last_mouse_.y) / model_graph_zoom_;
                    model_graph_last_mouse_ = point;
                    model_graph_camera_changed_ = true;
                    model_graph_hits_.clear();
                }
            }
            continue;
        }
        if (config_editor_.visible) {
            auto config = std::atomic_load(&runtime_config_);
            const auto count = config->snapshot().size();
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
                if (key->code == vizgfx::Keyboard::Key::Escape)
                    config_editor_.cancel();
                else if (key->code == vizgfx::Keyboard::Key::Enter)
                    config_editor_.enter(*config);
                else if (key->code == vizgfx::Keyboard::Key::Up)
                    config_editor_.move(-1, count);
                else if (key->code == vizgfx::Keyboard::Key::Down ||
                         key->code == vizgfx::Keyboard::Key::Tab)
                    config_editor_.move(1, count);
                else if (key->code == vizgfx::Keyboard::Key::Left)
                    config_editor_.move(-10, count);
                else if (key->code == vizgfx::Keyboard::Key::Right)
                    config_editor_.move(10, count);
            } else if (const auto *text = event.getIf<vizgfx::Event::TextEntered>()) {
                config_editor_.text(static_cast<uint32_t>(text->unicode));
            } else if (const auto *wheel = event.getIf<vizgfx::Event::MouseWheelScrolled>()) {
                config_editor_.move(wheel->delta > 0 ? -3 : 3, count);
            } else if (const auto *click = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
                if (click->button == vizgfx::Mouse::Button::Left) {
                    const vizgfx::Vector2f mouse(static_cast<float>(click->position.x),
                                                 static_cast<float>(click->position.y));
                    for (const auto &row : config_row_rects_)
                        if (row.first.contains(mouse)) {
                            config_editor_.editing = false;
                            config_editor_.selected = row.second;
                            config_editor_.enter(*config);
                            break;
                        }
                }
            }
            continue;
        }

        if (const auto *button = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
            if (button->button == vizgfx::Mouse::Button::Right && !show_help_overlay_ &&
                !zoom_active_) {
                openPanelManager();
                continue;
            }
        }

        if (script_scene_.value("events", false)) {
            if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>())
                emitScriptEvent({{"type", "key"},
                                 {"code", static_cast<int>(key->code)},
                                 {"control", key->control},
                                 {"shift", key->shift},
                                 {"alt", key->alt}});
            if (const auto *text = event.getIf<vizgfx::Event::TextEntered>())
                emitScriptEvent(
                    {{"type", "text"}, {"unicode", static_cast<uint32_t>(text->unicode)}});
            if (const auto *move = event.getIf<vizgfx::Event::MouseMoved>())
                emitScriptEvent(
                    {{"type", "pointer_move"}, {"x", move->position.x}, {"y", move->position.y}});
            if (const auto *button = event.getIf<vizgfx::Event::MouseButtonPressed>())
                emitScriptEvent({{"type", "pointer_down"},
                                 {"x", button->position.x},
                                 {"y", button->position.y},
                                 {"button", static_cast<int>(button->button)}});
            if (const auto *button = event.getIf<vizgfx::Event::MouseButtonReleased>())
                emitScriptEvent({{"type", "pointer_up"},
                                 {"x", button->position.x},
                                 {"y", button->position.y},
                                 {"button", static_cast<int>(button->button)}});
            if (event.is<vizgfx::Event::KeyPressed>() && script_keyboard_capture) {
                continue;
            }
        }
        if (const auto *mb = event.getIf<vizgfx::Event::MouseButtonPressed>()) {
            if (show_help_overlay_) {
                if (mb->button == vizgfx::Mouse::Button::Left && help_close_rect_ &&
                    help_close_rect_->contains(window->mapPixelToCoords(mb->position)))
                    show_help_overlay_ = false;
                continue;
            }
            if (zoom_active_ && !show_help_overlay_) {
                const auto point = window->mapPixelToCoords(mb->position);
                if (mb->button == vizgfx::Mouse::Button::Right) {
                    picker_selection_active_ = picker_selecting_ = false;
                    zoom_info_scroll_ = 0.f;
                } else if (mb->button == vizgfx::Mouse::Button::Left && picker_image_clip_ &&
                           picker_image_clip_->contains(point) && picker_source_.w > 0) {
                    picker_selection_source_ = picker_source_;
                    picker_selection_raw_ = picker_source_raw_;
                    picker_anchor_x_ =
                        std::clamp(static_cast<int>((point.x - picker_image_rect_->position.x) /
                                                    picker_image_scale_),
                                   0, picker_source_.w - 1);
                    picker_anchor_y_ =
                        std::clamp(static_cast<int>((point.y - picker_image_rect_->position.y) /
                                                    picker_image_scale_),
                                   0, picker_source_.h - 1);
                    picker_selection_active_ = picker_selecting_ = true;
                    zoom_info_scroll_ = 0.f;
                    updatePickerSelection(point);
                }
                continue;
            }
            if (show_help_overlay_ || zoom_active_)
                continue;
            initDefaultPanelsIfNeeded();
            syncUIView();
            const vizgfx::Vector2f mouse = window->mapPixelToCoords(mb->position);
            const auto clicked_panel = hitTestPanel(mouse);

            if (!show_help_overlay_ && !zoom_active_ && mb->button == vizgfx::Mouse::Button::Left &&
                script_scene_.contains("controls")) {
                bool handled = false;
                for (auto it = script_scene_["controls"].rbegin();
                     it != script_scene_["controls"].rend(); ++it) {
                    const auto &c = *it;
                    if (make_rect(c.value("x", 12.f), c.value("y", 12.f), c.value("w", 150.f),
                                  c.value("h", 36.f))
                            .contains(mouse)) {
                        emitScriptEvent(
                            {{"type", "click"}, {"id", c["id"]}, {"x", mouse.x}, {"y", mouse.y}});
                        handled = true;
                        break;
                    }
                }
                if (handled)
                    continue;
            }
            if (mb->button == vizgfx::Mouse::Button::Left) {
                if (clicked_panel == PanelId::Output &&
                    ((last_detection_threshold_track_ &&
                      last_detection_threshold_track_->contains(mouse)) ||
                     (last_detection_threshold_thumb_ &&
                      last_detection_threshold_thumb_->contains(mouse)))) {
                    dragging_detection_threshold_ = true;
                    apply_detection_threshold_from_mouse(mouse);
                    continue;
                }
                const bool metrics_content_hit = clicked_panel == PanelId::Metrics &&
                                                 panelContentRect(PanelId::Metrics).contains(mouse);
                if (metrics_content_hit) {
                    bool handled = false;
                    for (const auto &hit : component_usage_hits_)
                        if (hit.first.contains(mouse)) {
                            if (!expanded_component_usage_.erase(hit.second))
                                expanded_component_usage_.insert(hit.second);
                            handled = true;
                            break;
                        }
                    if (handled)
                        continue;
                }
                if (metrics_content_hit && last_debug_json_button_rect_ &&
                    last_debug_json_button_rect_->contains(mouse)) {
                    debug_json_dialog_.open(
                        std::atomic_load(&runtime_config_)->debugJsonDirectory());
                    continue;
                }
                if (metrics_content_hit && last_pause_button_rect_ &&
                    last_pause_button_rect_->contains(mouse)) {
                    auto paused = std::atomic_load(&training_paused_);
                    paused->store(!paused->load());
                    continue;
                }
                if (metrics_content_hit && last_stop_button_rect_.has_value() &&
                    last_stop_button_rect_->contains(mouse)) {
                    requestStopTraining();
                    continue;
                }
                if (metrics_content_hit && last_skip_button_rect_ &&
                    last_skip_button_rect_->contains(mouse)) {
                    std::atomic_load(&skip_control_)->toggle();
                    continue;
                }
                if (metrics_content_hit && last_graph_report_button_rect_ &&
                    last_graph_report_button_rect_->contains(mouse)) {
                    if (const auto report = std::atomic_load(&graph_report_control_)) {
                        const auto state = report->state.load(std::memory_order_relaxed);
                        if (state == GraphReportControl::State::Ready ||
                            state == GraphReportControl::State::Complete ||
                            state == GraphReportControl::State::Failed) {
                            report->state.store(GraphReportControl::State::Running,
                                                std::memory_order_release);
                            report->setMessage("Génération du rapport en cours…");
                            report->requested.store(true, std::memory_order_release);
                        }
                    }
                    continue;
                }
                if (metrics_content_hit && last_latent_space_button_rect_ &&
                    last_latent_space_button_rect_->contains(mouse)) {
                    if (const auto control = std::atomic_load(&latent_space_control_)) {
                        const auto state = control->state.load(std::memory_order_acquire);
                        if (control->available.load(std::memory_order_acquire) &&
                            (state == mimir::viz::LatentSpaceControl::State::Ready ||
                             state == mimir::viz::LatentSpaceControl::State::Complete ||
                             state == mimir::viz::LatentSpaceControl::State::Failed)) {
                            control->requestSnapshot();
                            if (std::atomic_load(&training_paused_)->load())
                                control->setMessage(
                                    "Capture demandée; disponible à la prochaine opération du modèle");
                        }
                    }
                    setLatentSpaceVisible(true);
                    continue;
                }
                if (metrics_content_hit && last_validation_button_rect_.has_value() &&
                    last_validation_button_rect_->contains(mouse)) {
                    const bool enabled = !validation_enabled_.load(std::memory_order_relaxed);
                    validation_enabled_.store(enabled, std::memory_order_relaxed);
                    validation_control_version_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                if (metrics_content_hit && last_live_overrides_box_.has_value() &&
                    last_live_overrides_box_->contains(mouse)) {
                    const bool next = !live_overrides_enabled_.load(std::memory_order_relaxed);
                    live_overrides_enabled_.store(next, std::memory_order_relaxed);
                    publish_live_params(true);
                    continue;
                }

                if (metrics_content_hit && last_live_kl_enable_box_.has_value() &&
                    last_live_kl_enable_box_->contains(mouse)) {
                    live_ui_kl_enabled_ = !live_ui_kl_enabled_;
                    live_overrides_enabled_.store(true, std::memory_order_relaxed);
                    publish_live_params(true);
                    continue;
                }

                if (metrics_content_hit && last_live_recon_loss_box_.has_value() &&
                    last_live_recon_loss_box_->contains(mouse)) {
                    const int next = mimir::viz::nextReconstructionLoss(
                        live_ui_recon_loss_index_, 1, std::atomic_load(&runtime_config_));
                    if (next == live_ui_recon_loss_index_)
                        continue;
                    live_ui_recon_loss_index_ = next;
                    live_overrides_enabled_.store(true, std::memory_order_relaxed);
                    publish_live_params(true);
                    continue;
                }

                auto begin_live_text_edit = [&](LiveInputTarget target,
                                                const std::string &initial_value) {
                    live_input_target_ = target;
                    live_input_buffer_ = initial_value;
                    live_input_error_until_ms_ = 0;
                };

                if (metrics_content_hit && last_live_lr_value_box_.has_value() &&
                    last_live_lr_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::LR, format_decimal(live_ui_lr_, 10));
                    continue;
                }
                if (metrics_content_hit && last_live_lrwu_value_box_.has_value() &&
                    last_live_lrwu_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::LRWarmup,
                                         std::to_string(live_ui_lr_warmup_steps_));
                    continue;
                }
                if (metrics_content_hit && last_live_klb_value_box_.has_value() &&
                    last_live_klb_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::KLBeta,
                                         format_decimal(live_ui_kl_beta_, 8));
                    continue;
                }
                if (metrics_content_hit && last_live_klwu_value_box_.has_value() &&
                    last_live_klwu_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::KLWarmup,
                                         std::to_string(live_ui_kl_warmup_steps_));
                    continue;
                }

                if (metrics_content_hit && last_live_mu_value_box_ &&
                    last_live_mu_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::KLMu,
                                         format_decimal(live_ui_kl_mu_weight_, 8));
                    continue;
                }
                if (metrics_content_hit && last_live_logvar_value_box_ &&
                    last_live_logvar_value_box_->contains(mouse)) {
                    begin_live_text_edit(LiveInputTarget::KLLogvar,
                                         format_decimal(live_ui_kl_logvar_weight_, 8));
                    continue;
                }

                auto begin_live_drag_if_hit =
                    [&](LiveDragTarget target, const std::optional<vizgfx::FloatRect> &track,
                        const std::optional<vizgfx::FloatRect> &thumb) -> bool {
                    if ((thumb.has_value() && thumb->contains(mouse)) ||
                        (track.has_value() && track->contains(mouse))) {
                        live_dragging_ = target;
                        apply_live_slider_from_mouse(target, mouse);
                        if (!split_kl_drag(target)) {
                            live_overrides_enabled_.store(true, std::memory_order_relaxed);
                            publish_live_params(true);
                        }
                        return true;
                    }
                    return false;
                };

                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::KLMu, last_live_mu_track_,
                                           last_live_mu_thumb_))
                    continue;
                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::KLLogvar, last_live_logvar_track_,
                                           last_live_logvar_thumb_))
                    continue;
                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::LR, last_live_lr_track_,
                                           last_live_lr_thumb_))
                    continue;
                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::LRWarmup, last_live_lrwu_track_,
                                           last_live_lrwu_thumb_))
                    continue;
                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::KLBeta, last_live_klb_track_,
                                           last_live_klb_thumb_))
                    continue;
                if (metrics_content_hit &&
                    begin_live_drag_if_hit(LiveDragTarget::KLWarmup, last_live_klwu_track_,
                                           last_live_klwu_thumb_))
                    continue;

                if (clicked_panel == PanelId::Blocks && last_blocks_mode_box_ &&
                    last_blocks_mode_box_->contains(mouse)) {
                    heatmap_mode_ = !heatmap_mode_;
                    setLayerBlockImages(last_block_frames_);
                    continue;
                }
                if (clicked_panel == PanelId::Blocks && last_blocks_smooth_box_ &&
                    last_blocks_smooth_box_->contains(mouse)) {
                    smooth_layer_block_previews_ = !smooth_layer_block_previews_;
                    rebuildAllTextures();
                    continue;
                }
                if (clicked_panel == PanelId::Blocks && last_blocks_palette_box_ &&
                    last_blocks_palette_box_->contains(mouse)) {
                    heatmap_palette_ =
                        static_cast<HeatmapPalette>((static_cast<int>(heatmap_palette_) + 1) % 4);
                    setLayerBlockImages(last_block_frames_);
                    saveUILayoutToLast();
                    continue;
                }
                if (clicked_panel == PanelId::Blocks && last_blocks_hide_act_box_.has_value() &&
                    last_blocks_hide_act_box_->contains(mouse)) {
                    hide_activation_blocks = !hide_activation_blocks;
                    setLayerBlockImages(last_block_frames_);
                    requestResync();
                    saveUILayoutToLast();
                    continue;
                }
                if (clicked_panel == PanelId::Blocks && last_blocks_hide_norm_box_.has_value() &&
                    last_blocks_hide_norm_box_->contains(mouse)) {
                    hide_normalisation_blocks = !hide_normalisation_blocks;
                    setLayerBlockImages(last_block_frames_);
                    requestResync();
                    saveUILayoutToLast();
                    continue;
                }
                if (clicked_panel == PanelId::Blocks && last_blocks_tips_limit_box_.has_value() &&
                    last_blocks_tips_limit_box_->contains(mouse)) {
                    blocks_tips_limit_editing_ = true;
                    blocks_tips_limit_input_ = (blocks_tips_visible_limit_ > 0)
                                                   ? std::to_string(blocks_tips_visible_limit_)
                                                   : std::string();
                    continue;
                }
                if (clicked_panel == PanelId::Context && last_detection_toggle_box_.has_value() &&
                    last_detection_toggle_box_->contains(mouse)) {
                    show_detection_overlay_ = !show_detection_overlay_;
                    saveUILayoutToLast();
                    continue;
                }
                if (blocks_tips_limit_editing_) {
                    commit_blocks_tips_limit();
                }

                // Sélection directe par clic sur les vignettes de tips (panel Blocks).
                bool selected_tip = false;
                if (clicked_panel == PanelId::Blocks &&
                    panelContentRect(PanelId::Blocks).contains(mouse) &&
                    !last_block_rects_.empty()) {
                    for (int i = static_cast<int>(last_block_rects_.size()) - 1; i >= 0; --i) {
                        const auto &r = last_block_rects_[static_cast<size_t>(i)];
                        if (r.size.x <= 0.f || r.size.y <= 0.f)
                            continue;
                        if (r.contains(mouse)) {
                            focus_target_ = FocusTarget::LayerBlock;
                            focus_block_index_ = i;
                            selected_tip = true;
                            break;
                        }
                    }
                }
                if (selected_tip)
                    continue;

                bool toggled_generated_text = false;
                if (clicked_panel == PanelId::Generated &&
                    panelContentRect(PanelId::Generated).contains(mouse)) {
                    float text_y = panelContentRect(PanelId::Generated).position.y -
                                   panel_scroll_y_[static_cast<size_t>(PanelId::Generated)];
                    for (auto &item : generated_texts_) {
                        const vizgfx::Vector2f local_mouse{
                            mouse.x - panelContentRect(PanelId::Generated).position.x - 10.f,
                            mouse.y - text_y};
                        text_y += item.layout_height;
                        if (!item.reference.empty() &&
                            item.reference_toggle.contains(local_mouse)) {
                            item.reference_expanded = !item.reference_expanded;
                        } else if (!item.details.empty() &&
                                   item.details_toggle.contains(local_mouse)) {
                            item.details_expanded = !item.details_expanded;
                        } else
                            continue;
                        item.layout_width = -1.f;
                        toggled_generated_text = true;
                        break;
                    }
                }
                if (toggled_generated_text)
                    continue;

                // Sélection directe des images générées au clic.
                bool selected_generated = false;
                if (clicked_panel == PanelId::Generated &&
                    panelContentRect(PanelId::Generated).contains(mouse) &&
                    !last_generated_rects_.empty() &&
                    last_generated_rects_.size() == last_generated_indices_.size()) {
                    for (int i = static_cast<int>(last_generated_rects_.size()) - 1; i >= 0; --i) {
                        const auto &r = last_generated_rects_[static_cast<size_t>(i)];
                        if (r.size.x <= 0.f || r.size.y <= 0.f)
                            continue;
                        if (r.contains(mouse)) {
                            focus_target_ = FocusTarget::Generated;
                            focus_generated_index_ =
                                std::max(0, last_generated_indices_[static_cast<size_t>(i)]);
                            selected_generated = true;
                            break;
                        }
                    }
                }
                if (selected_generated)
                    continue;
                const std::pair<const std::optional<vizgfx::FloatRect> *, FocusTarget>
                    image_targets[] = {{&last_dataset_rect_, FocusTarget::Dataset},
                                       {&last_projection_rect_, FocusTarget::Projection},
                                       {&last_understanding_rect_, FocusTarget::Understanding},
                                       {&last_output_rect_, FocusTarget::Output}};
                bool selected_image = false;
                for (const auto &target : image_targets) {
                    const auto owner =
                        target.second == FocusTarget::Output ? PanelId::Output : PanelId::Context;
                    if (clicked_panel == owner && panelContentRect(owner).contains(mouse) &&
                        *target.first && (*target.first)->contains(mouse)) {
                        focus_target_ = target.second;
                        selected_image = true;
                        break;
                    }
                }
                if (selected_image)
                    continue;

                if (const auto close_hit = hitTestPanelCloseButton(mouse)) {
                    setPanelVisible(*close_hit, false);
                    continue;
                }

                bool panel_scroll_hit = false;
                for (size_t index = 0; index < static_cast<size_t>(PanelId::Count); ++index) {
                    const PanelId id = static_cast<PanelId>(index);
                    if (id == PanelId::Blocks || clicked_panel != id)
                        continue;
                    const auto &thumb = panel_scroll_thumb_rects_[index];
                    const auto &track = panel_scroll_track_rects_[index];
                    if (thumb.contains(mouse)) {
                        dragging_panel_scrollbar_ = true;
                        scrolled_panel_ = id;
                        panel_scroll_drag_grab_y_ = mouse.y - thumb.position.y;
                        panel_scroll_hit = true;
                        break;
                    }
                    if (track.contains(mouse)) {
                        const float thumb_h = std::max(1.0f, thumb.size.y);
                        const float ratio = clamp01((mouse.y - track.position.y - thumb_h * 0.5f) /
                                                    std::max(1.0f, track.size.y - thumb_h));
                        panel_scroll_y_[index] = ratio * panel_scroll_max_[index];
                        panel_scroll_hit = true;
                        break;
                    }
                }
                if (panel_scroll_hit)
                    continue;

                if (clicked_panel == PanelId::Blocks &&
                    last_blocks_scroll_thumb_rect_.contains(mouse)) {
                    dragging_blocks_scrollbar_ = true;
                    blocks_scroll_drag_grab_y_ =
                        mouse.y - last_blocks_scroll_thumb_rect_.position.y;
                    continue;
                }
                if (clicked_panel == PanelId::Blocks &&
                    last_blocks_scroll_track_rect_.contains(mouse)) {
                    const float thumb_h = std::max(1.0f, last_blocks_scroll_thumb_rect_.size.y);
                    const float t = clamp01(
                        (mouse.y - last_blocks_scroll_track_rect_.position.y - thumb_h * 0.5f) /
                        std::max(1.0f, last_blocks_scroll_track_rect_.size.y - thumb_h));
                    blocks_scroll_y_ = t * std::max(0.0f, blocks_scroll_max_);
                    continue;
                }

                if (const auto resize_hit = hitTestPanelResizeHandle(mouse)) {
                    resizing_panel_ = true;
                    resized_panel_ = *resize_hit;
                    resize_start_mouse_ = mouse;
                    resize_start_size_ = panels_[static_cast<size_t>(resized_panel_)].size;
                    setCursor(CursorKind::Resize);
                    continue;
                }

                if (const auto drag_hit = hitTestPanelTitle(mouse)) {
                    dragging_panel_ = true;
                    dragged_panel_ = *drag_hit;
                    const auto &p = panels_[static_cast<size_t>(dragged_panel_)];
                    drag_grab_offset_ = vizgfx::Vector2f(mouse.x - p.pos.x, mouse.y - p.pos.y);
                    setCursor(CursorKind::Hand);
                    continue;
                }
            }
            continue;
        }

        if (const auto *mm = event.getIf<vizgfx::Event::MouseMoved>()) {
            picker_mouse_ = window->mapPixelToCoords(mm->position);
            if (picker_selecting_ && zoom_active_ && !show_help_overlay_)
                updatePickerSelection(picker_mouse_);
            if (show_help_overlay_ || zoom_active_)
                continue;
            const vizgfx::Vector2f mouse = window->mapPixelToCoords(mm->position);

            if (dragging_panel_) {
                auto &p = panels_[static_cast<size_t>(dragged_panel_)];
                p.pos =
                    vizgfx::Vector2f(mouse.x - drag_grab_offset_.x, mouse.y - drag_grab_offset_.y);
                clampPanelsToWindow();
            }

            if (resizing_panel_) {
                auto &p = panels_[static_cast<size_t>(resized_panel_)];
                const float dx = mouse.x - resize_start_mouse_.x;
                const float dy = mouse.y - resize_start_mouse_.y;
                p.size.x = std::max(kPanelMinW, resize_start_size_.x + dx);
                p.size.y = std::max(kPanelMinH, resize_start_size_.y + dy);
                clampPanelsToWindow();
            }

            if (dragging_blocks_scrollbar_ && isPanelVisible(PanelId::Blocks)) {
                const float thumb_h = std::max(1.0f, last_blocks_scroll_thumb_rect_.size.y);
                const float rel = mouse.y - last_blocks_scroll_track_rect_.position.y -
                                  blocks_scroll_drag_grab_y_;
                const float denom = std::max(1.0f, last_blocks_scroll_track_rect_.size.y - thumb_h);
                const float t = clamp01(rel / denom);
                blocks_scroll_y_ = t * std::max(0.0f, blocks_scroll_max_);
            }

            if (dragging_panel_scrollbar_ && isPanelVisible(scrolled_panel_)) {
                const size_t index = static_cast<size_t>(scrolled_panel_);
                const auto &track = panel_scroll_track_rects_[index];
                const auto &thumb = panel_scroll_thumb_rects_[index];
                const float travel = std::max(1.0f, track.size.y - thumb.size.y);
                const float ratio =
                    clamp01((mouse.y - track.position.y - panel_scroll_drag_grab_y_) / travel);
                panel_scroll_y_[index] = ratio * panel_scroll_max_[index];
            }

            if (live_dragging_ != LiveDragTarget::None) {
                apply_live_slider_from_mouse(live_dragging_, mouse);
                if (!split_kl_drag(live_dragging_))
                    publish_live_params(true);
            }
            if (dragging_detection_threshold_) {
                apply_detection_threshold_from_mouse(mouse);
            }

            if (dragging_panel_) {
                setCursor(CursorKind::Hand);
            } else if (resizing_panel_ || dragging_blocks_scrollbar_ || dragging_panel_scrollbar_) {
                setCursor(CursorKind::Resize);
            } else {
                bool is_hand = false;
                if (isPanelVisible(PanelId::Blocks) &&
                    (last_blocks_scroll_thumb_rect_.contains(mouse) ||
                     last_blocks_scroll_track_rect_.contains(mouse))) {
                    is_hand = true;
                }
                if (!is_hand) {
                    for (size_t index = 0; index < static_cast<size_t>(PanelId::Count); ++index) {
                        const PanelId id = static_cast<PanelId>(index);
                        if (id == PanelId::Blocks || !isPanelVisible(id))
                            continue;
                        if (panel_scroll_thumb_rects_[index].contains(mouse) ||
                            panel_scroll_track_rects_[index].contains(mouse)) {
                            is_hand = true;
                            break;
                        }
                    }
                }
                if (!is_hand && (hitTestPanelResizeHandle(mouse).has_value() ||
                                 hitTestPanelTitle(mouse).has_value())) {
                    is_hand = true;
                }
                setCursor(is_hand ? CursorKind::Hand : CursorKind::Arrow);
            }
            continue;
        }

        if (const auto *mb_rel = event.getIf<vizgfx::Event::MouseButtonReleased>()) {
            if (mb_rel->button == vizgfx::Mouse::Button::Left) {
                if (picker_selecting_) {
                    updatePickerSelection(window->mapPixelToCoords(mb_rel->position));
                    picker_selecting_ = false;
                }
                if (dragging_panel_ || resizing_panel_ || dragging_blocks_scrollbar_ ||
                    dragging_panel_scrollbar_) {
                    saveUILayoutToLast();
                }
                dragging_panel_ = false;
                resizing_panel_ = false;
                dragging_blocks_scrollbar_ = false;
                dragging_panel_scrollbar_ = false;
                live_dragging_ = LiveDragTarget::None;
                dragging_detection_threshold_ = false;
            }
            continue;
        }

        if (const auto *txt = event.getIf<vizgfx::Event::TextEntered>()) {
            const uint32_t cp = static_cast<uint32_t>(txt->unicode);

            if (blocks_tips_limit_editing_) {
                if (cp == 8u) {
                    if (!blocks_tips_limit_input_.empty())
                        blocks_tips_limit_input_.pop_back();
                } else if (cp >= static_cast<uint32_t>('0') && cp <= static_cast<uint32_t>('9')) {
                    blocks_tips_limit_input_.push_back(static_cast<char>(cp));
                }
                continue;
            }

            if (live_input_target_ != LiveInputTarget::None) {
                if (cp == 8u) {
                    if (!live_input_buffer_.empty())
                        live_input_buffer_.pop_back();
                } else if (is_live_input_char(cp)) {
                    live_input_buffer_.push_back(static_cast<char>(cp));
                }
                continue;
            }
        }

        if (const auto *wheel = event.getIf<vizgfx::Event::MouseWheelScrolled>()) {
            if (show_help_overlay_) {
                help_scroll_y_ =
                    std::clamp(help_scroll_y_ - wheel->delta * 48.f, 0.f, help_scroll_max_);
                continue;
            }
            if (zoom_active_) {
                zoom_info_scroll_ = std::clamp(zoom_info_scroll_ - wheel->delta * 32.0f, 0.0f,
                                               zoom_info_scroll_max_);
                continue;
            }
            if (dragging_panel_ || resizing_panel_)
                continue;
            initDefaultPanelsIfNeeded();
            syncUIView();
            const vizgfx::Vector2f mouse = window->mapPixelToCoords(wheel->position);
            bool consumed_scroll = false;
            if (isPanelVisible(PanelId::Metrics) &&
                panelViewportRect(PanelId::Metrics).contains(mouse)) {
                for (size_t i = 0; i < dataset_text_section_rects_.size(); ++i) {
                    if (!dataset_text_section_rects_[i].contains(mouse))
                        continue;
                    const float previous = dataset_text_scroll_y_[i];
                    dataset_text_scroll_y_[i] =
                        std::clamp(previous - wheel->delta * kDatasetTextScrollSpeed, 0.0f,
                                   dataset_text_scroll_max_[i]);
                    consumed_scroll = std::abs(dataset_text_scroll_y_[i] - previous) > 0.01f;
                    break;
                }
            }
            if (isPanelVisible(PanelId::Blocks)) {
                const auto content = panelViewportRect(PanelId::Blocks);
                if (content.contains(mouse)) {
                    blocks_scroll_y_ -= wheel->delta * kBlocksScrollSpeed;
                    blocks_scroll_y_ =
                        std::clamp(blocks_scroll_y_, 0.0f, std::max(0.0f, blocks_scroll_max_));
                    consumed_scroll = true;
                }
            }
            if (!consumed_scroll) {
                const PanelId order[] = {PanelId::Metrics, PanelId::Training, PanelId::Output,
                                         PanelId::Generated, PanelId::Context};
                for (PanelId id : order) {
                    if (!isPanelVisible(id) || !panelViewportRect(id).contains(mouse))
                        continue;
                    const size_t index = static_cast<size_t>(id);
                    panel_scroll_y_[index] -= wheel->delta * kPanelScrollSpeed;
                    panel_scroll_y_[index] =
                        std::clamp(panel_scroll_y_[index], 0.0f, panel_scroll_max_[index]);
                    break;
                }
            }
            continue;
        }

        if (const auto *key = event.getIf<vizgfx::Event::KeyPressed>()) {
            const vizgfx::Keyboard::Key code = key->code;
            const bool ctrl = key->control;
            const bool shift = key->shift;

            if (blocks_tips_limit_editing_) {
                if (code == vizgfx::Keyboard::Key::Enter) {
                    commit_blocks_tips_limit();
                } else if (code == vizgfx::Keyboard::Key::Escape) {
                    blocks_tips_limit_editing_ = false;
                    blocks_tips_limit_input_.clear();
                }
                continue;
            }

            if (live_input_target_ != LiveInputTarget::None) {
                if (code == vizgfx::Keyboard::Key::Enter) {
                    commit_live_input();
                } else if (code == vizgfx::Keyboard::Key::Escape) {
                    live_input_target_ = LiveInputTarget::None;
                    live_input_buffer_.clear();
                    live_input_error_until_ms_ = 0;
                }
                continue;
            }

            if (code == vizgfx::Keyboard::Key::H) {
                show_help_overlay_ = true;
                help_scroll_y_ = 0.f;
            }
            if (code == vizgfx::Keyboard::Key::D)
                debug_json_dialog_.open(std::atomic_load(&runtime_config_)->debugJsonDirectory());
            if (code == vizgfx::Keyboard::Key::E) {
                snapshot_dialog_visible_ = true;
                snapshot_dialog_selected_ = 0;
                snapshot_dialog_error_.clear();
            }
            if (code == vizgfx::Keyboard::Key::G) {
                setPanelVisible(PanelId::Graph, !show_loss_graph);
            }
            if (code == vizgfx::Keyboard::Key::O) {
                setPanelVisible(PanelId::Output, !isPanelVisible(PanelId::Output));
            }
            if (code == vizgfx::Keyboard::Key::P)
                show_prompt_text_ = !show_prompt_text_;
            if (code == vizgfx::Keyboard::Key::I && zoom_active_)
                show_picker_tooltip_ = !show_picker_tooltip_;
            if (code == vizgfx::Keyboard::Key::F) {
                show_feature_probe_ = !show_feature_probe_;
                saveUILayoutToLast();
            }
            if (code == vizgfx::Keyboard::Key::B) {
                show_detection_overlay_ = !show_detection_overlay_;
                saveUILayoutToLast();
            }
            if (code == vizgfx::Keyboard::Key::A) {
                smooth_layer_block_previews_ = !smooth_layer_block_previews_;
                rebuildAllTextures();
            }
            if (code == vizgfx::Keyboard::Key::M) {
                heatmap_mode_ = !heatmap_mode_;
                setLayerBlockImages(last_block_frames_);
            }
            if (code == vizgfx::Keyboard::Key::K) {
                const int pid = (static_cast<int>(heatmap_palette_) + 1) % 4;
                heatmap_palette_ = static_cast<Visualizer::HeatmapPalette>(pid);
                setLayerBlockImages(last_block_frames_);
                saveUILayoutToLast();
            }
            if (code == vizgfx::Keyboard::Key::Z || code == vizgfx::Keyboard::Key::Enter)
                zoom_active_ = !zoom_active_;
            if (code == vizgfx::Keyboard::Key::T && zoom_active_)
                zoom_actual_size_ = !zoom_actual_size_;
            if (code == vizgfx::Keyboard::Key::Escape) {
                if (picker_selection_active_) {
                    picker_selection_active_ = picker_selecting_ = false;
                    zoom_info_scroll_ = 0.f;
                } else
                    zoom_active_ = false;
            }
            if (code == vizgfx::Keyboard::Key::R) {
                requestResync();
                rebuildAllTextures();
                architecture_loaded = false;
                arch_layer_names.clear();
                arch_tensor_outputs.clear();
                arch_tensor_sinks.clear();
            }
            if (code == vizgfx::Keyboard::Key::Tab) {
                if (focus_target_ == FocusTarget::Dataset)
                    focus_target_ = FocusTarget::Projection;
                else if (focus_target_ == FocusTarget::Projection)
                    focus_target_ = FocusTarget::Understanding;
                else if (focus_target_ == FocusTarget::Understanding)
                    focus_target_ = FocusTarget::LayerBlock;
                else if (focus_target_ == FocusTarget::LayerBlock)
                    focus_target_ = FocusTarget::Generated;
                else if (focus_target_ == FocusTarget::Generated)
                    focus_target_ = FocusTarget::Output;
                else if (focus_target_ == FocusTarget::Output)
                    focus_target_ = FocusTarget::Training;
                else if (focus_target_ == FocusTarget::Training)
                    focus_target_ = FocusTarget::Metrics;
                else if (focus_target_ == FocusTarget::Metrics)
                    focus_target_ = FocusTarget::Graph;
                else
                    focus_target_ = FocusTarget::Dataset;
            }
            if (code == vizgfx::Keyboard::Key::F1)
                focus_target_ = FocusTarget::Dataset;
            if (code == vizgfx::Keyboard::Key::F2)
                focus_target_ = FocusTarget::Projection;
            if (code == vizgfx::Keyboard::Key::F3)
                focus_target_ = FocusTarget::Understanding;
            if (code == vizgfx::Keyboard::Key::F4)
                focus_target_ = FocusTarget::LayerBlock;
            if (code == vizgfx::Keyboard::Key::F5)
                focus_target_ = FocusTarget::Generated;
            if (code == vizgfx::Keyboard::Key::F6)
                focus_target_ = FocusTarget::Output;
            if (code == vizgfx::Keyboard::Key::F7)
                focus_target_ = FocusTarget::Training;
            if (code == vizgfx::Keyboard::Key::F8)
                focus_target_ = FocusTarget::Metrics;
            if (code == vizgfx::Keyboard::Key::F9)
                focus_target_ = FocusTarget::Graph;

            if (ctrl &&
                (code == vizgfx::Keyboard::Key::Left || code == vizgfx::Keyboard::Key::Right ||
                 code == vizgfx::Keyboard::Key::Up || code == vizgfx::Keyboard::Key::Down)) {
                const int step = shift ? 128 : 64;
                const auto sz = window->getSize();
                int ww = static_cast<int>(sz.x);
                int hh = static_cast<int>(sz.y);
                if (code == vizgfx::Keyboard::Key::Left)
                    ww -= step;
                if (code == vizgfx::Keyboard::Key::Right)
                    ww += step;
                if (code == vizgfx::Keyboard::Key::Up)
                    hh -= step;
                if (code == vizgfx::Keyboard::Key::Down)
                    hh += step;
                ww = std::max(640, ww);
                hh = std::max(480, hh);
                window->setSize(
                    vizgfx::Vector2u(static_cast<unsigned>(ww), static_cast<unsigned>(hh)));
                window_width = ww;
                window_height = hh;
                syncUIView();
            } else {
                if (focus_target_ == FocusTarget::LayerBlock &&
                    (code == vizgfx::Keyboard::Key::Left || code == vizgfx::Keyboard::Key::Right)) {
                    const int n = static_cast<int>(layer_block_images.size());
                    if (n > 0) {
                        if (code == vizgfx::Keyboard::Key::Left)
                            focus_block_index_ = (focus_block_index_ - 1 + n) % n;
                        if (code == vizgfx::Keyboard::Key::Right)
                            focus_block_index_ = (focus_block_index_ + 1) % n;
                    }
                } else if (focus_target_ == FocusTarget::Generated &&
                           (code == vizgfx::Keyboard::Key::Left ||
                            code == vizgfx::Keyboard::Key::Right)) {
                    const int n = static_cast<int>(generated_images.size());
                    if (n > 0) {
                        focus_generated_index_ = std::clamp(focus_generated_index_, 0, n - 1);
                        if (code == vizgfx::Keyboard::Key::Left)
                            focus_generated_index_ = (focus_generated_index_ - 1 + n) % n;
                        if (code == vizgfx::Keyboard::Key::Right)
                            focus_generated_index_ = (focus_generated_index_ + 1) % n;
                    }
                }
            }

            if (code == vizgfx::Keyboard::Key::S) {
                save_chord_armed_ = true;
                save_chord_consumed_ = false;
                save_chord_armed_ms_ =
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count());
            }

            auto key_to_digit = [](vizgfx::Keyboard::Key k) -> int {
                if (k >= vizgfx::Keyboard::Key::Num0 && k <= vizgfx::Keyboard::Key::Num9) {
                    return static_cast<int>(k) - static_cast<int>(vizgfx::Keyboard::Key::Num0);
                }
                if (k >= vizgfx::Keyboard::Key::Numpad0 && k <= vizgfx::Keyboard::Key::Numpad9) {
                    return static_cast<int>(k) - static_cast<int>(vizgfx::Keyboard::Key::Numpad0);
                }
                return -1;
            };
            const int digit = key_to_digit(code);
            if (digit >= 0) {
                const bool s_down = window->isKeyPressed(vizgfx::Keyboard::Key::S);
                const uint64_t now_ms =
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count());
                const bool chord_active =
                    s_down || (save_chord_armed_ && (now_ms - save_chord_armed_ms_) < 800);
                initDefaultPanelsIfNeeded();
                if (chord_active) {
                    saveUILayoutToSlot(digit);
                    save_chord_consumed_ = true;
                } else {
                    loadUILayoutFromSlot(digit);
                }
            }
            continue;
        }

        if (const auto *key_rel = event.getIf<vizgfx::Event::KeyReleased>()) {
            if (key_rel->code == vizgfx::Keyboard::Key::S) {
                if (save_chord_armed_ && !save_chord_consumed_) {
                    initDefaultPanelsIfNeeded();
                    saveUILayoutToLast();
                }
                save_chord_armed_ = false;
                save_chord_consumed_ = false;
            }
            continue;
        }
    }
}

void Visualizer::requestResync() { resync_requested_.store(true, std::memory_order_relaxed); }

bool Visualizer::consumeResyncRequested() {
    return resync_requested_.exchange(false, std::memory_order_relaxed);
}

void Visualizer::requestStopTraining() {
    stop_training_requested_.store(true, std::memory_order_relaxed);
}

bool Visualizer::consumeStopTrainingRequested() {
    return stop_training_requested_.exchange(false, std::memory_order_relaxed);
}

void Visualizer::updateRuntimeValidationEnabled(bool enabled) {
    // Dès que l'utilisateur a cliqué, ne jamais écraser son choix avec l'état natif.
    if (validation_control_version_.load(std::memory_order_relaxed) == 0) {
        validation_enabled_.store(enabled, std::memory_order_relaxed);
    }
}

void Visualizer::applyValidationControl(bool enabled) {
    validation_enabled_.store(enabled, std::memory_order_relaxed);
    validation_control_version_.fetch_add(1, std::memory_order_relaxed);
}

bool Visualizer::validationEnabledSnapshot() const {
    return validation_enabled_.load(std::memory_order_relaxed);
}

uint64_t Visualizer::validationControlVersion() const {
    return validation_control_version_.load(std::memory_order_relaxed);
}

uint64_t Visualizer::liveTrainParamsVersion() const {
    return live_params_version_.load(std::memory_order_relaxed);
}

Visualizer::LiveTrainParams Visualizer::liveTrainParamsSnapshot() const {
    LiveTrainParams p;
    p.overrides_enabled = live_overrides_enabled_.load(std::memory_order_relaxed);
    p.lr = live_lr_.load(std::memory_order_relaxed);
    p.lr_warmup_steps = live_lr_warmup_steps_.load(std::memory_order_relaxed);
    p.kl_beta = live_kl_beta_.load(std::memory_order_relaxed);
    p.kl_warmup_steps = live_kl_warmup_steps_.load(std::memory_order_relaxed);
    p.kl_enabled = live_kl_enabled_.load(std::memory_order_relaxed);
    p.recon_loss = recon_loss_name(live_recon_loss_index_.load(std::memory_order_relaxed));
    p.version = live_params_version_.load(std::memory_order_relaxed);
    return p;
}

void Visualizer::applyLiveTrainParams(const LiveTrainParams &params) {
    live_overrides_enabled_.store(params.overrides_enabled, std::memory_order_relaxed);
    live_lr_.store(std::max(0.0f, params.lr), std::memory_order_relaxed);
    live_lr_warmup_steps_.store(std::max(0, params.lr_warmup_steps), std::memory_order_relaxed);
    live_kl_beta_.store(std::max(0.0f, params.kl_beta), std::memory_order_relaxed);
    live_kl_warmup_steps_.store(std::max(0, params.kl_warmup_steps), std::memory_order_relaxed);
    live_kl_enabled_.store(params.kl_enabled, std::memory_order_relaxed);
    live_recon_loss_index_.store(recon_loss_index(params.recon_loss), std::memory_order_relaxed);
    external_live_params_version_.fetch_add(1, std::memory_order_relaxed);
    live_params_version_.fetch_add(1, std::memory_order_relaxed);
}

void Visualizer::updateRuntimeTrainParams(float lr, int lr_warmup_steps, float kl_beta,
                                          int kl_warmup_steps, const std::string &recon_loss) {
    if (std::isfinite(lr))
        runtime_lr_.store(std::max(0.0f, lr), std::memory_order_relaxed);
    runtime_lr_warmup_steps_.store(std::max(0, lr_warmup_steps), std::memory_order_relaxed);
    if (std::isfinite(kl_beta))
        runtime_kl_beta_.store(std::max(0.0f, kl_beta), std::memory_order_relaxed);
    runtime_kl_warmup_steps_.store(std::max(0, kl_warmup_steps), std::memory_order_relaxed);
    runtime_recon_loss_index_.store(recon_loss_index(recon_loss), std::memory_order_relaxed);
}

void Visualizer::showValidationFeedback(ValidationFeedbackIcon icon) {
    validation_feedback_icon_.store(static_cast<int>(icon), std::memory_order_relaxed);
}

void Visualizer::update() {
    if (!enabled)
        return;
    if (!window || !window->isOpen())
        return;

    // Active la cible du backend dans le thread Viz. L'adaptateur SFML active
    // son contexte GL ; le moteur CPU des autres backends est toujours actif.
    window->setActive(true);

    // Premier frame: re-synchroniser les textures une fois la cible créée.
    if (!first_texture_sync_done_) {
        rebuildAllTextures();
        first_texture_sync_done_ = true;
    }

    // Auto-réparation: si certains blocks ont encore une texture invalide,
    // retenter un rebuild, mais jamais a chaque frame pour garder une UI fluide.
    if (has_layer_blocks && !layer_block_images.empty()) {
        bool has_invalid_block_tex = false;
        for (const auto &img : layer_block_images) {
            if (img.pixels.empty())
                continue;
            if (img.texture.getSize().x == 0 || img.texture.getSize().y == 0) {
                has_invalid_block_tex = true;
                break;
            }
        }
        if (has_invalid_block_tex) {
            const uint64_t now_ms = steady_now_ms();
            if (last_block_texture_rebuild_ms_ == 0 ||
                (now_ms - last_block_texture_rebuild_ms_) >= 250) {
                rebuildLayerBlockTextures();
                last_block_texture_rebuild_ms_ = now_ms;
            }
        }
    }

    // Refresh auto des textures (évite un reload UI)
    {
        const uint64_t now_ms =
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
        if (last_auto_texture_refresh_ms_ == 0) {
            last_auto_texture_refresh_ms_ = now_ms;
        } else if ((now_ms - last_auto_texture_refresh_ms_) >= kAutoTextureRefreshPeriodMs) {
            rebuildAllTextures();
            last_auto_texture_refresh_ms_ = now_ms;
        }
    }

    // Toujours forcer la view UI avant de rendre.
    syncUIView();

    // Best-effort: si on a raté un événement Resized, ne jamais laisser
    // window_width/window_height et la view diverger (sinon étirement).
    {
        const auto sz = window->getSize();
        const int ww = static_cast<int>(sz.x);
        const int hh = static_cast<int>(sz.y);
        if (ww > 0 && hh > 0 && (ww != window_width || hh != window_height)) {
            window_width = ww;
            window_height = hh;
            syncUIView();
            // Ne pas toucher aux panneaux: ils restent tels quels.
        }
    }

    initDefaultPanelsIfNeeded();
    // Visibilité liée aux toggles
    panels_[static_cast<size_t>(PanelId::Generated)].visible = show_generated_images;
    panels_[static_cast<size_t>(PanelId::Training)].visible = show_training_progress;
    panels_[static_cast<size_t>(PanelId::Graph)].visible = show_loss_graph;

    maybeLoadArchitecture();

    window->clear(mimir::viz::theme::background);

    renderBackground();

    if (isPanelVisible(PanelId::Context)) {
        drawPanelChrome(PanelId::Context);
        renderContextImages();
        drawPanelScrollbar(PanelId::Context);
    } else {
        last_dataset_rect_.reset();
        last_projection_rect_.reset();
        last_understanding_rect_.reset();
    }

    if (isPanelVisible(PanelId::Output)) {
        drawPanelChrome(PanelId::Output);
        renderOutputImage();
        drawPanelScrollbar(PanelId::Output);
    } else {
        last_output_rect_.reset();
    }

    if (isPanelVisible(PanelId::Blocks)) {
        drawPanelChrome(PanelId::Blocks);
        renderLayerBlocks();
    } else {
        last_block_rects_.clear();
        last_blocks_scroll_track_rect_ = make_rect(0.f, 0.f, 0.f, 0.f);
        last_blocks_scroll_thumb_rect_ = make_rect(0.f, 0.f, 0.f, 0.f);
    }

    if (show_generated_images) {
        drawPanelChrome(PanelId::Generated);
        renderGeneratedImages();
        drawPanelScrollbar(PanelId::Generated);
    }

    if (show_training_progress) {
        drawPanelChrome(PanelId::Training);
        renderTrainingProgress();
        drawPanelScrollbar(PanelId::Training);
    }

    if (isPanelVisible(PanelId::Metrics)) {
        drawPanelChrome(PanelId::Metrics);
        renderMetrics();
        drawPanelScrollbar(PanelId::Metrics);
    } else {
        last_commands_rect_.reset();
        last_debug_json_button_rect_.reset();
        last_pause_button_rect_.reset();
        last_stop_button_rect_.reset();
        last_graph_report_button_rect_.reset();
        last_latent_space_button_rect_.reset();
        last_live_overrides_box_.reset();
        last_live_kl_enable_box_.reset();
        last_live_lr_track_.reset();
        last_live_lr_thumb_.reset();
        last_live_lrwu_track_.reset();
        last_live_lrwu_thumb_.reset();
        last_live_mu_track_.reset();
        last_live_mu_thumb_.reset();
        last_live_mu_value_box_.reset();
        last_live_logvar_track_.reset();
        last_live_logvar_thumb_.reset();
        last_live_logvar_value_box_.reset();
        last_live_klb_track_.reset();
        last_live_klb_thumb_.reset();
        last_live_klwu_track_.reset();
        last_live_klwu_thumb_.reset();
    }

    if (show_loss_graph) {
        drawPanelChrome(PanelId::Graph);
        renderLossGraph();
    }

    renderFocusOutline();

    renderScriptControls();

    if (zoom_active_) {
        renderZoomOverlay();
    }
    if (show_help_overlay_) {
        renderHelpOverlay();
    }

    if (config_editor_.visible)
        renderConfigurationOverlay();
    if (show_model_graph_)
        renderModelGraphOverlay();
    if (debug_json_dialog_.visible)
        renderDebugJsonDialog();
    if (snapshot_dialog_visible_)
        renderSnapshotDialog();
    if (show_latent_space_)
        renderLatentSpaceOverlay();
    if (panel_manager_visible_)
        renderPanelManagerOverlay();

    window->display();

    if (model_graph_png_requested_) {
        saveModelGraphPng();
        model_graph_png_requested_ = false;
    }
    if (snapshot_requested_) {
        saveSnapshotPng();
        snapshot_requested_ = false;
    }
}

bool Visualizer::saveSnapshotPng() {
    if (!window || !window->isOpen())
        return false;
    try {
        const vizgfx::Vector2u base_size = window->getSize();
        const bool include_window = snapshot_include_window_;
        const vizgfx::Image base_image = include_window ? window->captureImage() : vizgfx::Image{};

        struct TipRef {
            const ImageData *image;
            std::string label, category;
        };
        std::vector<TipRef> tips;
        auto category_for = [](const std::string &label) {
            const auto lumen = Mimir::Viz::lumenTipSection(label);
            if (!lumen.empty())
                return std::string(lumen);
            std::string key = label;
            std::transform(key.begin(), key.end(), key.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (key.find("encoder") != std::string::npos || key.find("/enc") != std::string::npos)
                return std::string("Encoder");
            if (key.find("latent") != std::string::npos || key.find("/mu") != std::string::npos ||
                key.find("logvar") != std::string::npos || key.find("reparam") != std::string::npos)
                return std::string("Latent");
            if (key.find("decoder") != std::string::npos || key.find("/dec") != std::string::npos)
                return std::string("Decoder");
            if (key.find("diffusion") != std::string::npos ||
                key.find("/diff") != std::string::npos)
                return std::string("Diffusion");
            if (key.find("recon") != std::string::npos)
                return std::string("Reconstruction");
            if (key.find("output") != std::string::npos || key.find("/out") != std::string::npos)
                return std::string("Outputs");
            if (key.find("input") != std::string::npos || key.find("/in") != std::string::npos)
                return std::string("Inputs");
            return std::string("Blocks");
        };
        if (snapshot_include_layer_tips_) {
            tips.reserve(layer_block_images.size() + 2);
            for (size_t i = 0; i < layer_block_images.size(); ++i) {
                const std::string label =
                    i < layer_block_labels.size() ? layer_block_labels[i] : "tip";
                tips.push_back({&layer_block_images[i], label, category_for(label)});
            }
        }
        if (snapshot_include_projection_ && has_projection_thumb_ &&
            !projection_thumb_.pixels.empty())
            tips.push_back({&projection_thumb_, projection_label, "Projection"});
        if (snapshot_include_output_ && has_output_thumb_ && !output_thumb_.pixels.empty())
            tips.push_back({&output_thumb_, output_thumb_label_, "Outputs"});

        model_graph_display_ = std::atomic_load(&runtime_config_)->modelGraph();
        std::vector<int> tip_nodes(tips.size(), -1);
        if (snapshot_graph_tips_ && model_graph_display_) {
            const auto &nodes = model_graph_display_->at("nodes");
            for (size_t i = 0; i < tips.size(); ++i) {
                size_t best = 0;
                for (size_t n = 0; n < nodes.size(); ++n) {
                    const auto name = nodes[n].value("name", std::string());
                    const auto at = tips[i].label.find(name);
                    if (!name.empty() && name.size() > best && at != std::string::npos &&
                        (at == 0 || tips[i].label[at - 1] == '/') &&
                        (at + name.size() == tips[i].label.size() ||
                         tips[i].label[at + name.size()] == '/' ||
                         tips[i].label[at + name.size()] == ' ')) {
                        best = name.size();
                        tip_nodes[i] = int(n);
                    }
                }
                tips[i].category =
                    tip_nodes[i] < 0 ? "Sans couche associee / projections et sorties"
                                     : std::to_string(tip_nodes[i]) + " | " +
                                           nodes[tip_nodes[i]].value("name", std::string()) +
                                           " | " + nodes[tip_nodes[i]].value("type", std::string());
            }
        }
        vizgfx::Image sheet_image;
        if (!tips.empty()) {
            constexpr unsigned margin = 18, thumb = 112, cell_w = 300, label_line_h = 17;
            auto wrap_label = [&](const std::string &value, float text_width = 280.f,
                                  unsigned text_size = 13) {
                std::vector<std::string> lines;
                MimirViz::wrapMeasuredUtf8(
                    value, text_width,
                    [&](const std::string &part) {
                        if (!font_loaded)
                            return float(part.size()) * float(text_size);
                        vizgfx::Text label(font, vizgfx::String::fromUtf8(part.begin(), part.end()),
                                           text_size);
                        const auto bounds = label.getLocalBounds();
                        return bounds.position.x + bounds.size.x;
                    },
                    [&](const std::string &part) { lines.push_back(part); });
                if (lines.empty())
                    lines.emplace_back();
                return lines;
            };
            std::vector<std::vector<std::string>> wrapped_labels;
            wrapped_labels.reserve(tips.size());
            for (const auto &tip : tips) {
                auto lines = wrap_label(tip.label);
                const BlockFrame *frame = nullptr;
                for (const auto &candidate : last_block_frames_)
                    if (candidate.label == tip.label) {
                        frame = &candidate;
                        break;
                    }
                auto append = [&](const std::string &value) {
                    std::istringstream stream(value);
                    std::string part;
                    while (std::getline(stream, part)) {
                        const auto wrapped = wrap_label(part);
                        lines.insert(lines.end(), wrapped.begin(), wrapped.end());
                    }
                };
                if (frame && !frame->tensor_info.empty()) {
                    for (const auto &section : mimir::viz::decodeTipSections(frame->tensor_info)) {
                        append(section.first);
                        append(section.second);
                    }
                } else {
                    append("Informations du tenseur : indisponibles");
                    append("Pixels affiches : " + std::to_string(tip.image->w) + " x " +
                           std::to_string(tip.image->h) + " x " +
                           std::to_string(tip.image->channels));
                }
                wrapped_labels.push_back(std::move(lines));
            }
            const unsigned sheet_width =
                std::max(base_size.x, snapshot_graph_tips_ ? 1800u : 1000u);
            const unsigned graph_gutter = snapshot_graph_tips_ ? 220u : 0u;
            const unsigned columns =
                snapshot_graph_tips_ ? 1u : std::max(1u, (sheet_width - 2 * margin) / cell_w);
            std::vector<std::string> categories;
            for (const auto &tip : tips)
                if (std::find(categories.begin(), categories.end(), tip.category) ==
                    categories.end())
                    categories.push_back(tip.category);
            if (snapshot_graph_tips_ && model_graph_display_) {
                std::stable_sort(categories.begin(), categories.end(),
                                 [&](const auto &a, const auto &b) {
                                     auto id = [&](const auto &category) {
                                         for (size_t i = 0; i < tips.size(); ++i)
                                             if (tips[i].category == category && tip_nodes[i] >= 0)
                                                 return tip_nodes[i];
                                         return std::numeric_limits<int>::max();
                                     };
                                     return id(a) < id(b);
                                 });
            }
            struct Row {
                std::vector<size_t> items;
                size_t label_lines = 1;
                unsigned y = 0;
            };
            struct Group {
                std::string name;
                unsigned x = 0, y = 0, height = 0, width = 560;
                std::vector<Row> rows;
            };
            std::vector<Group> groups;
            unsigned sheet_height = 52;
            for (const auto &category : categories) {
                Group group;
                group.name = category;
                group.y = sheet_height;
                sheet_height += 30;
                std::vector<size_t> indexes;
                for (size_t i = 0; i < tips.size(); ++i)
                    if (tips[i].category == category)
                        indexes.push_back(i);
                const size_t group_columns =
                    snapshot_graph_tips_ ? std::min<size_t>(2, indexes.size()) : columns;
                if (snapshot_graph_tips_ && group_columns > 1)
                    group.width = 1120;
                for (size_t begin = 0; begin < indexes.size(); begin += group_columns) {
                    Row row;
                    row.y = sheet_height;
                    const size_t end = std::min(indexes.size(), begin + group_columns);
                    for (size_t i = begin; i < end; ++i) {
                        row.items.push_back(indexes[i]);
                        row.label_lines =
                            std::max(row.label_lines, wrapped_labels[indexes[i]].size());
                    }
                    sheet_height +=
                        thumb + 18 + static_cast<unsigned>(row.label_lines) * label_line_h + 14;
                    group.rows.push_back(std::move(row));
                }
                group.height = sheet_height - group.y;
                groups.push_back(std::move(group));
            }
            std::map<int, std::set<int>> tip_sources;
            if (snapshot_graph_tips_ && model_graph_display_) {
                std::set<int> represented;
                for (int node : tip_nodes)
                    if (node >= 0)
                        represented.insert(node);
                std::map<int, std::vector<int>> parents;
                for (const auto &edge : model_graph_display_->at("edges"))
                    parents[edge.at("to").get<int>()].push_back(edge.at("from").get<int>());
                for (int to : represented) {
                    auto pending = parents[to];
                    std::set<int> visited;
                    while (!pending.empty()) {
                        const int from = pending.back();
                        pending.pop_back();
                        if (!visited.insert(from).second)
                            continue;
                        if (represented.count(from))
                            tip_sources[to].insert(from);
                        else
                            pending.insert(pending.end(), parents[from].begin(),
                                           parents[from].end());
                    }
                }
            }
            if (snapshot_graph_tips_)
                for (auto &group : groups) {
                    const int node = tip_nodes[group.rows.front().items.front()];
                    const auto title = wrap_label(group.name, 180.f, 12);
                    std::string sources = "Depuis : ";
                    for (int from : tip_sources[node])
                        sources += "#" + std::to_string(from) + " ";
                    const auto refs = wrap_label(sources, 190.f, 12);
                    group.height = std::max(
                        group.height,
                        60u + unsigned(std::max(100.f, 12.f + float(title.size()) * 15.f)) +
                            unsigned(refs.size()) * 17u);
                }
            if (snapshot_graph_tips_) {
                unsigned y = 52, x = 0, row_height = 0;
                for (auto &group : groups) {
                    if (x && x + group.width > sheet_width) {
                        y += row_height + 24;
                        x = 0;
                        row_height = 0;
                    }
                    const unsigned old_y = group.y;
                    group.x = x;
                    group.y = y;
                    for (auto &row : group.rows)
                        row.y = y + (row.y - old_y);
                    row_height = std::max(row_height, group.height);
                    x += group.width;
                }
                y += row_height + 24;
                sheet_height = y;
            }
            // Tile tall exports to stay below GPU texture limits.
            sheet_image = vizgfx::Image({sheet_width, sheet_height}, vizgfx::Color(24, 24, 30));
            for (unsigned tile_y = 0; tile_y < sheet_height; tile_y += 2048) {
                const unsigned tile_height = std::min(2048u, sheet_height - tile_y);
                vizgfx::RenderTexture sheet(vizgfx::Vector2u(sheet_width, tile_height));
                sheet.setView(vizgfx::View(
                    make_rect(0.f, float(tile_y), float(sheet_width), float(tile_height))));
                sheet.clear(vizgfx::Color(24, 24, 30));
                if (font_loaded) {
                    vizgfx::Text title(font,
                                       snapshot_graph_tips_
                                           ? "Tips du snapshot - graphe des couches et activations"
                                           : "Tips du snapshot - informations des tenseurs",
                                       18);
                    title.setPosition({float(margin), 8.f});
                    title.setFillColor(vizgfx::Color(240, 240, 245));
                    sheet.draw(title);
                }
                auto line = [&](float x1, float y1, float x2, float y2) {
                    vizgfx::VertexArray path(vizgfx::PrimitiveType::LineStrip, 2);
                    path[0] = {{x1, y1}, vizgfx::Color(100, 180, 185)};
                    path[1] = {{x2, y2}, vizgfx::Color(100, 180, 185)};
                    sheet.draw(path);
                };
                for (const auto &group : groups) {
                    if (snapshot_graph_tips_ && !group.rows.empty()) {
                        const auto index = group.rows.front().items.front();
                        const int node = tip_nodes[index];
                        const float y = float(group.rows.front().y), gx = float(group.x + margin);
                        std::string name = node < 0 ? "Topologie indisponible" : group.name;
                        const auto lines = wrap_label(name, 180.f, 12);
                        const float card_height =
                            std::max(100.f, 12.f + float(lines.size()) * 15.f);
                        vizgfx::RectangleShape card({200.f, card_height});
                        card.setPosition({gx, y});
                        card.setFillColor(vizgfx::Color(32, 44, 58));
                        sheet.draw(card);
                        if (font_loaded)
                            for (size_t i = 0; i < lines.size(); ++i) {
                                vizgfx::Text label(
                                    font,
                                    vizgfx::String::fromUtf8(lines[i].begin(), lines[i].end()), 11);
                                label.setPosition({gx + 8.f, y + 5.f + float(i * 15)});
                                sheet.draw(label);
                            }
                        line(gx + 200.f, y + 30.f, gx + graph_gutter - 4.f, y + 30.f);
                        std::string sources = "Depuis : ";
                        for (int from : tip_sources[node])
                            sources += "#" + std::to_string(from) + " ";
                        if (tip_sources[node].empty())
                            sources += node < 0 ? "non associe" : "entree externe";
                        const auto refs = wrap_label(sources, 190.f, 12);
                        if (font_loaded)
                            for (size_t i = 0; i < refs.size(); ++i) {
                                vizgfx::Text label(font, refs[i], 12);
                                label.setPosition({gx, y + card_height + 10.f + float(i) * 17.f});
                                label.setFillColor(vizgfx::Color(150, 210, 215));
                                sheet.draw(label);
                            }
                    }
                    if (font_loaded) {
                        const std::string heading =
                            snapshot_graph_tips_ ? "Couche et activations" : group.name;
                        vizgfx::Text header(
                            font, vizgfx::String::fromUtf8(heading.begin(), heading.end()), 15);
                        header.setPosition({float(group.x + margin), float(group.y + 4)});
                        header.setFillColor(vizgfx::Color(100, 215, 210));
                        sheet.draw(header);
                    }
                    for (const auto &row : group.rows) {
                        for (size_t column = 0; column < row.items.size(); ++column) {
                            const auto &tip = tips[row.items[column]];
                            const float x = float(group.x + margin + graph_gutter +
                                                  column * cell_w),
                                        y = float(row.y);
                            vizgfx::RectangleShape frame({float(thumb + 4), float(thumb + 4)});
                            frame.setPosition({x - 2.f, y - 2.f});
                            frame.setFillColor(vizgfx::Color::Transparent);
                            frame.setOutlineColor(vizgfx::Color(150, 150, 175));
                            frame.setOutlineThickness(1.f);
                            sheet.draw(frame);
                            vizgfx::Sprite sprite(tip.image->texture);
                            sprite.setScale(tip.image->sprite.getScale());
                            position_sprite_centered_in_box(sprite, x, y, float(thumb));
                            sheet.draw(sprite);
                            if (!font_loaded)
                                continue;
                            const auto &lines = wrapped_labels[row.items[column]];
                            for (size_t line = 0; line < lines.size(); ++line) {
                                const std::string &part = lines[line];
                                vizgfx::Text label(
                                    font, vizgfx::String::fromUtf8(part.begin(), part.end()), 13);
                                label.setPosition({x, y + float(thumb + 7 + line * label_line_h)});
                                label.setFillColor(vizgfx::Color(235, 235, 240));
                                sheet.draw(label);
                            }
                        }
                    }
                }
                sheet.display();
                if (!sheet_image.copy(sheet.getTexture().copyToImage(), {0, tile_y}))
                    return false;
            }
        }
        if (!include_window && tips.empty()) {
            std::cerr << "[Viz] Echec snapshot PNG: aucun contenu selectionne n'est disponible."
                      << std::endl;
            return false;
        }
        const unsigned output_width =
            std::max(include_window ? base_size.x : 0u, sheet_image.getSize().x);
        const unsigned output_height =
            (include_window ? base_size.y : 0) + (tips.empty() ? 0 : sheet_image.getSize().y);
        vizgfx::Image snapshot({output_width, output_height}, vizgfx::Color(24, 24, 30));
        if ((include_window && !snapshot.copy(base_image, {0, 0})) ||
            (!tips.empty() && !snapshot.copy(sheet_image, {0, include_window ? base_size.y : 0}))) {
            std::cerr << "[Viz] Echec assemblage du snapshot PNG" << std::endl;
            return false;
        }

        const auto now = std::chrono::system_clock::now();
        const auto now_time = std::chrono::system_clock::to_time_t(now);
        const auto millis =
            std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() %
            1000;
        std::tm local_time{};
#ifdef _WIN32
        localtime_s(&local_time, &now_time);
#else
        localtime_r(&now_time, &local_time);
#endif
        std::ostringstream filename;
        filename << "viz_snapshot_" << std::put_time(&local_time, "%Y%m%d_%H%M%S") << '_'
                 << std::setw(3) << std::setfill('0') << millis << ".png";
        const std::filesystem::path directory("snapshots");
        std::error_code ec;
        std::filesystem::create_directories(directory, ec);
        const std::filesystem::path path = directory / filename.str();
        if (ec || !snapshot.saveToFile(path)) {
            std::cerr << "[Viz] Echec snapshot PNG: " << path.string() << std::endl;
            return false;
        }
        last_snapshot_path_ = path.string();
        std::cout << "[Viz] Snapshot PNG: " << last_snapshot_path_ << std::endl;
        return true;
    } catch (const std::exception &e) {
        std::cerr << "[Viz] Echec snapshot PNG: " << e.what() << std::endl;
        return false;
    }
}

bool Visualizer::saveModelGraphPng() {
    if (!window || !window->isOpen())
        return false;
    const auto graph = model_graph_display_;
    if (!graph) {
        std::cerr << "[Viz] Echec export PNG du graphe: aucune topologie disponible." << std::endl;
        return false;
    }
    try {
        const auto &nodes = graph->at("nodes");
        const auto layout = Mimir::Viz::modelGraphTree(*graph);
        const Mimir::Viz::ModelGraphExportSections atlas(layout);
        unsigned panel_width = 640;
        for (const auto &section : atlas.sections)
            panel_width =
                std::max(panel_width, unsigned(std::ceil(section.right - section.left + 32.f)));
        std::vector<std::vector<std::string>> headers(atlas.sections.size());
        float header_height = 0;
        for (size_t section = 0; section < atlas.sections.size(); ++section) {
            std::vector<std::string> values = {
                "Planner : " + graph->value("mode", std::string("inconnu")) + " | " +
                    (graph->value("training", false) ? "training" : "inference") + " | " +
                    std::to_string(nodes.size()) + " couches",
                Mimir::Viz::modelGraphSummary(*graph),
                "Fusion graphe : regroupement | Kernel : fusion du planner. Memoire et placements : estimations."};
            std::string links = "Liaisons inter-sections : ";
            bool linked = false;
            for (const auto &edge : layout.edges) {
                const size_t from = atlas.sectionForNode(layout, edge.from),
                             to = atlas.sectionForNode(layout, edge.to);
                if (from != to && (from == section || to == section)) {
                    links += "#" + std::to_string(edge.from) + " (S" + std::to_string(from + 1) +
                             ") -> #" + std::to_string(edge.to) + " (S" + std::to_string(to + 1) +
                             ") ; ";
                    linked = true;
                }
            }
            if (linked)
                values.push_back(links);
            for (const auto &value : values) {
                const auto lines = Mimir::Viz::graphTextLines(
                    value, std::min(1200.f, float(panel_width) - 40.f), 13);
                headers[section].insert(headers[section].end(), lines.begin(), lines.end());
            }
            header_height = std::max(header_height, 58.f + 18.f * float(headers[section].size()));
        }
        const unsigned panel_height = unsigned(std::ceil(layout.height() + header_height + 12.f));
        const unsigned columns = std::min<unsigned>(
            4,
            std::max(1u, unsigned(std::ceil(std::sqrt(float(atlas.sections.size()) *
                                                      float(panel_height) / float(panel_width))))));
        const unsigned used_columns = std::min<unsigned>(columns, unsigned(atlas.sections.size()));
        const unsigned width = used_columns * panel_width;
        const unsigned height =
            ((unsigned(atlas.sections.size()) + used_columns - 1) / used_columns) * panel_height;
        constexpr unsigned tile_width = 2048, tile_height = 2048;
        const vizgfx::Color background(16, 23, 32), white(230, 240, 246), muted(160, 180, 200),
            accent(100, 215, 210);
        vizgfx::Image image({width, height}, background);
        for (size_t section_index = 0; section_index < atlas.sections.size(); ++section_index) {
            const auto &section = atlas.sections[section_index];
            const unsigned origin_x = unsigned(section_index % used_columns) * panel_width;
            const unsigned origin_y = unsigned(section_index / used_columns) * panel_height;
            for (unsigned tile_y = 0; tile_y < panel_height; tile_y += tile_height) {
                const unsigned current_height = std::min(tile_height, panel_height - tile_y);
                for (unsigned tile_x = 0; tile_x < panel_width; tile_x += tile_width) {
                    const unsigned current_width = std::min(tile_width, panel_width - tile_x);
                    vizgfx::RenderTexture canvas({current_width, current_height});
                    canvas.clear(background);
                    auto text = [&](float x, float y, const std::string &value, vizgfx::Color color,
                                    unsigned size = 13) {
                        vizgfx::Text label(font);
                        label.setCharacterSize(size);
                        label.setPosition({x, y});
                        label.setFillColor(color);
                        label.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
                        canvas.draw(label);
                    };
                    canvas.setView(vizgfx::View(
                        make_rect(section.left + float(tile_x), float(tile_y) - header_height,
                                  float(current_width), float(current_height))));
                    if (tile_x == 0 && tile_y == 0) {
                        text(section.left + 20, -header_height + 12.f,
                             "GRAPHE DU MODELE - SECTION " + std::to_string(section_index + 1) +
                                 " / " + std::to_string(atlas.sections.size()),
                             accent, 20);
                        for (size_t i = 0; i < headers[section_index].size(); ++i)
                            text(section.left + 20, -header_height + 44.f + float(i) * 18.f,
                                 headers[section_index][i], muted, 13);
                    }
                    auto local_layout = layout;
                    local_layout.fusion_blocks.erase(
                        std::remove_if(local_layout.fusion_blocks.begin(),
                                       local_layout.fusion_blocks.end(),
                                       [&](const auto &block) {
                                           return block.x + block.width < section.left ||
                                                  block.x >= section.right;
                                       }),
                        local_layout.fusion_blocks.end());
                    Mimir::Viz::drawModelGraphFusionBlocks(
                        canvas, local_layout,
                        [&](float x, float y, const std::string &value, vizgfx::Color color,
                            unsigned size) {
                            text(std::max(section.left + 12.f, x), y, value, color, size);
                        });
                    Mimir::Viz::drawModelGraphTreeEdges(canvas, layout,
                                                        std::numeric_limits<size_t>::max());
                    for (size_t i = 0; i < nodes.size(); ++i)
                        if (atlas.sectionForNode(layout, i) == section_index)
                            Mimir::Viz::drawModelGraphCard(canvas, layout, nodes[i], i, false,
                                                           text);
                    canvas.display();
                    if (!image.copy(canvas.getTexture().copyToImage(),
                                    {origin_x + tile_x, origin_y + tile_y})) {
                        std::cerr << "[Viz] Echec assemblage des sections du graphe." << std::endl;
                        return false;
                    }
                }
            }
        }
        const auto now = std::chrono::system_clock::now();
        const auto time = std::chrono::system_clock::to_time_t(now);
        std::tm local_time{};
#ifdef _WIN32
        localtime_s(&local_time, &time);
#else
        localtime_r(&time, &local_time);
#endif
        std::ostringstream filename;
        const auto millis =
            std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() %
            1000;
        filename << "model_graph_" << std::put_time(&local_time, "%Y%m%d_%H%M%S") << '_'
                 << std::setw(3) << std::setfill('0') << millis << ".png";
        const std::filesystem::path directory("snapshots");
        std::error_code ec;
        std::filesystem::create_directories(directory, ec);
        const auto path = directory / filename.str();
        if (ec || !image.saveToFile(path)) {
            std::cerr << "[Viz] Echec export PNG du graphe: " << path.string() << std::endl;
            return false;
        }
        last_model_graph_path_ = path.string();
        std::cout << "[Viz] Graphe du modele exporte: " << path.string() << std::endl;
        return true;
    } catch (const std::exception &error) {
        std::cerr << "[Viz] Echec export PNG du graphe: " << error.what() << std::endl;
        return false;
    }
}

void Visualizer::renderFocusOutline() {
    if (!window)
        return;
    if (zoom_active_)
        return; // le zoom a déjà sa propre emphase

    // Ne pas afficher si le panneau associé est fermé
    if (focus_target_ == FocusTarget::LayerBlock) {
        if (!isPanelVisible(PanelId::Blocks))
            return;
    } else if (focus_target_ == FocusTarget::Generated) {
        if (!isPanelVisible(PanelId::Generated))
            return;
    } else if (focus_target_ == FocusTarget::Output) {
        if (!isPanelVisible(PanelId::Output))
            return;
    } else if (focus_target_ == FocusTarget::Training) {
        if (!isPanelVisible(PanelId::Training))
            return;
    } else if (focus_target_ == FocusTarget::Metrics) {
        if (!isPanelVisible(PanelId::Metrics))
            return;
    } else if (focus_target_ == FocusTarget::Graph) {
        if (!isPanelVisible(PanelId::Graph))
            return;
    } else {
        if (!isPanelVisible(PanelId::Context))
            return;
    }

    std::optional<vizgfx::FloatRect> r;
    bool focus_whole_panel = false;
    if (focus_target_ == FocusTarget::Dataset) {
        r = last_dataset_rect_;
    } else if (focus_target_ == FocusTarget::Projection) {
        r = last_projection_rect_;
    } else if (focus_target_ == FocusTarget::Understanding) {
        r = last_understanding_rect_;
    } else if (focus_target_ == FocusTarget::LayerBlock) {
        if (!last_block_rects_.empty()) {
            const int n = static_cast<int>(last_block_rects_.size());
            const int idx = (n > 0) ? std::clamp(focus_block_index_, 0, n - 1) : 0;
            if (idx >= 0 && idx < n)
                r = last_block_rects_[static_cast<size_t>(idx)];
        }
    } else if (focus_target_ == FocusTarget::Generated) {
        if (!last_generated_rects_.empty() &&
            last_generated_rects_.size() == last_generated_indices_.size()) {
            // Retrouver la rect correspondant à l'index sélectionné
            for (size_t i = 0; i < last_generated_indices_.size(); ++i) {
                if (last_generated_indices_[i] == focus_generated_index_) {
                    r = last_generated_rects_[i];
                    break;
                }
            }
            // Fallback: clamp sur la première rect visible
            if (!r.has_value() && !last_generated_rects_.empty()) {
                r = last_generated_rects_.front();
            }
        }
    } else if (focus_target_ == FocusTarget::Output) {
        r = last_output_rect_;
    } else if (focus_target_ == FocusTarget::Training) {
        r = panelRect(PanelId::Training);
        focus_whole_panel = true;
    } else if (focus_target_ == FocusTarget::Metrics) {
        r = panelRect(PanelId::Metrics);
        focus_whole_panel = true;
    } else if (focus_target_ == FocusTarget::Graph) {
        r = panelRect(PanelId::Graph);
        focus_whole_panel = true;
    }

    if (!r.has_value())
        return;
    if (r->size.x <= 0.f || r->size.y <= 0.f)
        return;

    // Accent selon la zone focusée
    vizgfx::Color col = vizgfx::Color(245, 245, 250, 230);
    if (focus_target_ == FocusTarget::LayerBlock) {
        col = with_alpha(panelAccent(PanelId::Blocks), 235);
    } else if (focus_target_ == FocusTarget::Generated) {
        col = with_alpha(panelAccent(PanelId::Generated), 235);
    } else if (focus_target_ == FocusTarget::Output) {
        col = with_alpha(panelAccent(PanelId::Output), 235);
    } else if (focus_target_ == FocusTarget::Training) {
        col = with_alpha(panelAccent(PanelId::Training), 235);
    } else if (focus_target_ == FocusTarget::Metrics) {
        col = with_alpha(panelAccent(PanelId::Metrics), 235);
    } else if (focus_target_ == FocusTarget::Graph) {
        col = with_alpha(panelAccent(PanelId::Graph), 235);
    } else {
        col = with_alpha(panelAccent(PanelId::Context), 235);
    }

    PanelId focus_panel = PanelId::Context;
    if (focus_target_ == FocusTarget::LayerBlock)
        focus_panel = PanelId::Blocks;
    else if (focus_target_ == FocusTarget::Generated)
        focus_panel = PanelId::Generated;
    else if (focus_target_ == FocusTarget::Output)
        focus_panel = PanelId::Output;
    else if (focus_target_ == FocusTarget::Training)
        focus_panel = PanelId::Training;
    else if (focus_target_ == FocusTarget::Metrics)
        focus_panel = PanelId::Metrics;
    else if (focus_target_ == FocusTarget::Graph)
        focus_panel = PanelId::Graph;

    if (focus_whole_panel) {
        vizgfx::RectangleShape outline(vizgfx::Vector2f(r->size.x, r->size.y));
        outline.setPosition(r->position);
        outline.setFillColor(vizgfx::Color::Transparent);
        outline.setOutlineColor(col);
        outline.setOutlineThickness(3);
        window->draw(outline);
        return;
    }
    const auto area = panelContentRect(focus_panel);
    const vizgfx::FloatRect clip =
        make_rect(area.position.x, area.position.y, area.size.x, area.size.y);
    if (!clip.findIntersection(*r).has_value())
        return;

    const vizgfx::View old_view = window->getView();
    const float ww = static_cast<float>(std::max(1, window_width));
    const float hh = static_cast<float>(std::max(1, window_height));
    vizgfx::View view(clip);
    view.setViewport(
        make_rect(area.position.x / ww, area.position.y / hh, area.size.x / ww, area.size.y / hh));
    window->setView(view);
    vizgfx::RectangleShape outline(vizgfx::Vector2f(r->size.x, r->size.y));
    outline.setPosition(vizgfx::Vector2f(r->position.x, r->position.y));
    outline.setFillColor(vizgfx::Color::Transparent);
    outline.setOutlineColor(col);
    outline.setOutlineThickness(3);
    window->draw(outline);
    window->setView(old_view);
}

void Visualizer::rebuildAllTextures() {
    auto rebuild_one = [&](ImageData &img) {
        if (img.w <= 0 || img.h <= 0 || img.display_size <= 0)
            return;
        if (img.channels != 1 && img.channels != 3 && img.channels != 4)
            return;
        if (img.pixels.empty())
            return;
        createImageTexture(img, img.w, img.h, img.channels, img.display_size);
    };

    if (has_dataset_image)
        rebuild_one(dataset_image);
    if (has_projection_image)
        rebuild_one(projection_image);
    if (has_projection_thumb_)
        rebuild_one(projection_thumb_);
    if (has_understanding_image)
        rebuild_one(understanding_image);
    for (auto &img : generated_images)
        rebuild_one(img);
    if (has_output_thumb_) {
        rebuild_one(output_image_);
        rebuild_one(output_thumb_);
    }
    for (size_t i = 0; i < layer_block_images.size(); ++i) {
        const std::string label =
            (i < layer_block_labels.size()) ? layer_block_labels[i] : std::string();
        createLayerBlockTexture(layer_block_images[i], label);
    }
}

void Visualizer::renderHelpOverlay() {
    if (!window)
        return;
    help_row_rects_.clear();
    const float ww = static_cast<float>(std::max(1, window_width));
    const float hh = static_cast<float>(std::max(1, window_height));
    const float margin = ww < 600.f ? 12.f : 24.f;
    const float cw = std::min(1080.f, std::max(1.f, ww - 2.f * margin));
    const float ch = std::min(900.f, std::max(1.f, hh - 2.f * margin));
    const float cx = (ww - cw) * 0.5f, cy = (hh - ch) * 0.5f;
    const vizgfx::Color white(235, 242, 250), muted(175, 190, 208), accent(90, 210, 220);
    vizgfx::RectangleShape shade({ww, hh});
    shade.setFillColor(vizgfx::Color(0, 0, 0, 190));
    window->draw(shade);
    vizgfx::RectangleShape card({cw, ch});
    card.setPosition({cx, cy});
    card.setFillColor(vizgfx::Color(22, 30, 43, 250));
    card.setOutlineThickness(1.f);
    card.setOutlineColor(vizgfx::Color(65, 95, 120));
    window->draw(card);
    auto text = [&](float x, float y, unsigned size, const std::string &value, vizgfx::Color color,
                    bool bold = false) {
        if (!font_loaded)
            return;
        vizgfx::Text t(font);
        t.setCharacterSize(size);
        t.setFillColor(color);
        if (bold)
            t.setStyle(vizgfx::Text::Bold);
        t.setPosition({x, y});
        t.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        window->draw(t);
    };
    text(cx + 20.f, cy + 14.f, 22, "Guide de la Viz", white, true);
    text(cx + 20.f, cy + 48.f, 14, std::string("Raccourcis et commandes  |  ") + vizBackendName(),
         muted);
    help_close_rect_ = make_rect(cx + cw - 48.f, cy + 12.f, 28.f, 28.f);
    vizgfx::RectangleShape close(help_close_rect_->size);
    close.setPosition(help_close_rect_->position);
    close.setFillColor(vizgfx::Color(70, 85, 105));
    window->draw(close);
    text(help_close_rect_->position.x + 8.f, help_close_rect_->position.y + 4.f, 16, "X", white,
         true);
    const float body_x = cx + 20.f, body_y = cy + 82.f;
    const bool compact_footer = cw < 620.f;
    const float body_w = std::max(1.f, cw - 40.f),
                body_h = std::max(1.f, ch - (compact_footer ? 150.f : 124.f));
    help_body_rect_ = make_rect(body_x, body_y, body_w, body_h);
    help_columns_ = body_w >= 860.f ? 2 : 1;
    const float column_gap = 32.f;
    const float column_w = (body_w - (help_columns_ - 1) * column_gap) / help_columns_;
    const bool stacked = column_w < 360.f;
    const float key_w = stacked ? column_w : 136.f;
    const float description_w = stacked ? column_w : std::max(1.f, column_w - key_w - 12.f);
    if (!font_loaded)
        return;
    struct Section {
        std::string title;
        std::vector<std::pair<std::string, std::string>> rows;
    };
    const std::vector<Section> sections = {
        {"Navigation",
         {{"Tab", "Parcourir les éléments sélectionnables."},
          {"F1 / F2 / F3", "Dataset / Projection / Understanding."},
          {"F4 / F5 / F6", "Blocks / Generated / Sortie."},
          {"F7 / F8 / F9", "Training / Metrics / Loss."},
          {"G / P / B", "Afficher ou masquer le graphe, le prompt et les boîtes."}}},
        {"Zoom et inspection des tenseurs",
         {{"Z / Entrée", "Agrandir l’élément sélectionné."},
          {"T", "Basculer en taille réelle 1:1."},
          {"I", "Afficher ou masquer l’info-bulle du picker."},
          {"F", "Picker : sections de features, canaux actifs et detections surlignees."},
          {"Gauche / Droite", "Parcourir les tips ou les images."},
          {"Survol", "Lire la valeur brute et son indice dans la cellule encadrée."},
          {"Glisser", "Sélectionner une zone et analyser ses valeurs capturées."},
          {"Molette", "Parcourir les informations et les valeurs sélectionnés."},
          {"Clic droit / Esc", "Effacer la sélection. Esc ferme le zoom si elle est vide."}}},
        {"Commandes et configuration",
         {{"Commandes",
           "En haut de Metrics : Play/Pause, Stop, Validation, Skips, Live/Native, KL et Recon."},
          {"Play / Pause", "Suspendre ou reprendre entre deux étapes de calcul."},
          {"C", "Ouvrir ou fermer la configuration du modèle."},
          {"N / X", "Graphe nodal du modele / exporter le graphe en PNG."},
          {"D / DebugJSON",
           "Choisir le dossier et le fichier dans la boite modale, puis exporter."},
          {"Entrée / Esc", "Valider une édition ou l'annuler."},
          {"Reglages", "Cliquer sur une valeur pour la saisir, ou utiliser les curseurs."}}},
        {"Affichage des blocs",
         {{"M / K / A", "Changer le rendu Heatmap/Reel, la palette et le lissage."},
          {"ACT / NORM", "Afficher ou masquer les activations et normalisations."},
          {"TIPS", "Limiter les vignettes : Entrée valide, vide signifie ALL."},
          {"R", "Resynchroniser les textures et les informations d'architecture."}}},
        {"Panneaux et export",
         {{"Titre / Poignée", "Glisser pour déplacer ou redimensionner un panneau."},
          {"[X]", "Masquer un panneau ; le rouvrir par clic droit."},
          {"Clic droit",
           "Gérer les sections dans la vue principale, même si tous les panneaux sont masqués."},
          {"S", "Mémoriser la disposition."},
          {"S + 0-9", "Sauvegarder un slot de disposition."},
          {"0-9", "Charger un slot de disposition."},
          {"Ctrl + fleches", "Modifier la taille de la fenêtre."},
          {"E", "Choisir les éléments à exporter dans un snapshot PNG."}}},
        {"Contrôles du script",
         {{"Viz.configure", "Définir les panneaux et les boutons du script."},
          {"Viz.poll_events", "Recevoir les événements du script."},
          {"Aide du script",
           script_scene_.value(
               "help",
               std::string("Les contrôles du script apparaissent au-dessus des panneaux."))}}}};
    auto wrap = [&](const std::string &value, float width, unsigned size) {
        std::vector<std::string> lines;
        std::istringstream words(value);
        std::string word, line;
        vizgfx::Text measure(font);
        measure.setCharacterSize(size);
        while (words >> word) {
            const std::string candidate = line.empty() ? word : line + " " + word;
            measure.setString(vizgfx::String::fromUtf8(candidate.begin(), candidate.end()));
            if (!line.empty() && measure.getLocalBounds().size.x > width) {
                lines.push_back(line);
                line = word;
            } else
                line = candidate;
            // Break oversized tokens at UTF-8 character boundaries as well.
            measure.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
            if (measure.getLocalBounds().size.x > width) {
                std::string chunk;
                for (size_t i = 0; i < line.size();) {
                    const unsigned char lead = static_cast<unsigned char>(line[i]);
                    const size_t count =
                        (lead & 0x80) == 0
                            ? 1
                            : ((lead & 0xE0) == 0xC0 ? 2 : ((lead & 0xF0) == 0xE0 ? 3 : 4));
                    const auto character = line.substr(i, std::min(count, line.size() - i));
                    const auto next = chunk + character;
                    measure.setString(vizgfx::String::fromUtf8(next.begin(), next.end()));
                    if (!chunk.empty() && measure.getLocalBounds().size.x > width) {
                        lines.push_back(chunk);
                        chunk = character;
                    } else
                        chunk = next;
                    i += character.size();
                }
                line = chunk;
            }
        }
        if (!line.empty())
            lines.push_back(line);
        if (lines.empty())
            lines.push_back("");
        return lines;
    };
    const vizgfx::View saved_view = window->getView();
    vizgfx::View clipped(*help_body_rect_);
    clipped.setViewport(make_rect(body_x / ww, body_y / hh, body_w / ww, body_h / hh));
    window->setView(clipped);
    float max_height = 0.f;
    for (int column = 0; column < help_columns_; ++column) {
        const float x = body_x + column * (column_w + column_gap);
        float y = body_y - help_scroll_y_;
        const size_t first = help_columns_ == 1 ? 0 : column * 3;
        const size_t end = help_columns_ == 1 ? sections.size() : first + 3;
        for (size_t index = first; index < end; ++index) {
            for (const auto &line : wrap(sections[index].title, column_w, 16)) {
                text(x, y, 16, line, accent, true);
                y += 24.f;
            }
            y += 8.f;
            for (const auto &item : sections[index].rows) {
                const auto key_lines = wrap(item.first, key_w, 14);
                const auto lines = wrap(item.second, description_w, 14);
                const float height = stacked ? 22.f * (key_lines.size() + lines.size())
                                             : 22.f * std::max(key_lines.size(), lines.size());
                help_row_rects_.push_back(make_rect(x, y, column_w, height));
                for (size_t line = 0; line < key_lines.size(); ++line)
                    text(x, y + line * 22.f, 14, key_lines[line], white, true);
                const float dx = stacked ? x : x + key_w + 12.f;
                const float dy = stacked ? y + key_lines.size() * 22.f : y;
                for (size_t line = 0; line < lines.size(); ++line)
                    text(dx, dy + line * 22.f, 14, lines[line], muted);
                y += height + 10.f;
            }
            y += 16.f;
        }
        max_height = std::max(max_height, y + help_scroll_y_ - body_y);
    }
    window->setView(saved_view);
    help_scroll_max_ = std::max(0.f, max_height - body_h);
    help_scroll_y_ = std::clamp(help_scroll_y_, 0.f, help_scroll_max_);
    if (compact_footer) {
        text(cx + 20.f, cy + ch - 52.f, 13, "H / Esc : fermer", muted);
        text(cx + 20.f, cy + ch - 28.f, 13, "Molette / Haut / Bas : défiler", muted);
    } else
        text(cx + 20.f, cy + ch - 28.f, 13, "H / Esc : fermer   |   Molette / Haut / Bas : défiler",
             muted);
    if (help_scroll_max_ > 0.f) {
        const float ratio = body_h / std::max(body_h, max_height);
        const float thumb_h = std::max(20.f, body_h * ratio);
        vizgfx::RectangleShape track({3.f, body_h});
        track.setPosition({cx + cw - 10.f, body_y});
        track.setFillColor(vizgfx::Color(55, 70, 90));
        window->draw(track);
        vizgfx::RectangleShape thumb({3.f, thumb_h});
        thumb.setPosition(
            {cx + cw - 10.f, body_y + (body_h - thumb_h) * help_scroll_y_ / help_scroll_max_});
        thumb.setFillColor(accent);
        window->draw(thumb);
    }
}

void Visualizer::updatePickerSelection(vizgfx::Vector2f point) {
    if (!picker_image_rect_ || !picker_image_clip_ || picker_image_scale_ <= 0.f)
        return;
    point.x = std::clamp(point.x, picker_image_clip_->position.x,
                         picker_image_clip_->position.x + picker_image_clip_->size.x - 0.001f);
    point.y = std::clamp(point.y, picker_image_clip_->position.y,
                         picker_image_clip_->position.y + picker_image_clip_->size.y - 0.001f);
    picker_end_x_ = std::clamp(
        static_cast<int>((point.x - picker_image_rect_->position.x) / picker_image_scale_), 0,
        picker_selection_source_.w - 1);
    picker_end_y_ = std::clamp(
        static_cast<int>((point.y - picker_image_rect_->position.y) / picker_image_scale_), 0,
        picker_selection_source_.h - 1);
    picker_selection_summary_ = TensorSelection::analyze(
        picker_selection_source_.tensor_values, picker_selection_source_.tensor_indices,
        picker_selection_source_.w, picker_selection_source_.h,
        picker_selection_source_.tensor_sample_channels, picker_anchor_x_, picker_anchor_y_,
        picker_end_x_, picker_end_y_);
}

void Visualizer::renderLayerSpatialTip(const mimir::viz::LayerSpatialSnapshot &spatial,
                                       const vizgfx::FloatRect &bounds,
                                       const vizgfx::FloatRect &clip, vizgfx::Color accent) {
    const auto scene = mimir::viz::buildLayerSpatialScene(spatial);
    if (!scene.available || scene.panels.empty())
        return;
    const auto visible = bounds.findIntersection(clip);
    if (!visible || visible->size.x <= 0.f || visible->size.y <= 0.f)
        return;
    last_layer_spatial_tip_rect_ = bounds;
    const auto old_view = window->getView();
    vizgfx::View viewport(*visible);
    viewport.setViewport(make_rect(visible->position.x / float(std::max(1, window_width)),
                                   visible->position.y / float(std::max(1, window_height)),
                                   visible->size.x / float(std::max(1, window_width)),
                                   visible->size.y / float(std::max(1, window_height))));
    window->setView(viewport);
    vizgfx::RectangleShape background(bounds.size);
    background.setPosition(bounds.position);
    background.setFillColor(vizgfx::Color(13, 18, 28));
    background.setOutlineColor(vizgfx::Color(70, 88, 112));
    background.setOutlineThickness(1.f);
    window->draw(background);
    const auto isometric = [](const std::array<float, 3> &p) {
        return vizgfx::Vector2f{.8660254f * p[0] - .5f * p[2], -.76f * p[1] + .28f * (p[0] + p[2])};
    };
    std::array<float, 2> minimum{
        {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()}},
        maximum{{-minimum[0], -minimum[1]}};
    for (const auto &panel : scene.panels)
        for (unsigned corner = 0; corner < 8; ++corner) {
            std::array<float, 3> position;
            for (size_t axis = 0; axis < 3; ++axis)
                position[axis] =
                    (corner & (1u << axis)) ? panel.maximum[axis] : panel.minimum[axis];
            const auto p = isometric(position);
            minimum[0] = std::min(minimum[0], p.x);
            minimum[1] = std::min(minimum[1], p.y);
            maximum[0] = std::max(maximum[0], p.x);
            maximum[1] = std::max(maximum[1], p.y);
        }
    const float scale = std::min((bounds.size.x - 28.f) / std::max(.01f, maximum[0] - minimum[0]),
                                 (bounds.size.y - 38.f) / std::max(.01f, maximum[1] - minimum[1]));
    const auto project = [&](const std::array<float, 3> &position) {
        const auto p = isometric(position);
        return vizgfx::Vector2f{bounds.position.x + bounds.size.x * .5f +
                                    (p.x - (minimum[0] + maximum[0]) * .5f) * scale,
                                bounds.position.y + bounds.size.y * .5f +
                                    (p.y - (minimum[1] + maximum[1]) * .5f) * scale};
    };
    const auto line = [&](vizgfx::Vector2f a, vizgfx::Vector2f b, vizgfx::Color color) {
        vizgfx::VertexArray vertices(vizgfx::PrimitiveType::LineStrip, 2);
        vertices[0].position = a;
        vertices[1].position = b;
        vertices[0].color = vertices[1].color = color;
        window->draw(vertices);
    };
    for (const auto &panel : scene.panels) {
        for (unsigned corner = 0; corner < 8; ++corner)
            for (unsigned axis = 0; axis < 3; ++axis)
                if (!(corner & (1u << axis))) {
                    std::array<float, 3> a, b;
                    for (size_t dimension = 0; dimension < 3; ++dimension)
                        a[dimension] = b[dimension] = (corner & (1u << dimension))
                                                          ? panel.maximum[dimension]
                                                          : panel.minimum[dimension];
                    b[axis] = panel.maximum[axis];
                    line(project(a), project(b), vizgfx::Color(116, 148, 182, 150));
                }
    }
    double amplitude = 0.;
    for (const auto &sample : spatial.samples)
        if (std::isfinite(sample.value))
            amplitude = std::max(amplitude, std::abs(double(sample.value)));
    for (const auto &point : scene.points) {
        if (point.sample_index >= spatial.samples.size())
            continue;
        const auto &sample = spatial.samples[point.sample_index];
        if (!std::isfinite(sample.value))
            continue;
        const auto p = project(point.position);
        const float value =
            amplitude > 0. ? float(std::abs(double(sample.value)) / amplitude) : 0.f;
        const auto alpha = uint8_t(90.f + 165.f * std::sqrt(value));
        const auto color = sample.value > 0.f   ? vizgfx::Color(239, 116, 99, alpha)
                           : sample.value < 0.f ? vizgfx::Color(94, 167, 235, alpha)
                                                : vizgfx::Color(150, 160, 177, 120);
        vizgfx::RectangleShape marker({3.5f, 3.5f});
        marker.setPosition({p.x - 1.75f, p.y - 1.75f});
        marker.setFillColor(color);
        window->draw(marker);
        const auto hit = make_rect(p.x - 4.f, p.y - 4.f, 8.f, 8.f);
        if (visible->contains(p))
            last_layer_spatial_tip_hits_.push_back({hit, point.sample_index});
    }
    if (font_loaded) {
        vizgfx::Text caption(font);
        caption.setCharacterSize(10);
        caption.setFillColor(accent);
        const std::string axes =
            scene.axis_names[0] + " × " + scene.axis_names[1] + " × " + scene.axis_names[2];
        caption.setString(vizgfx::String::fromUtf8(axes.begin(), axes.end()));
        caption.setPosition({bounds.position.x + 8.f, bounds.position.y + 5.f});
        window->draw(caption);
    }
    window->setView(old_view);
}

void Visualizer::renderZoomOverlay() {
    last_picker_text_.clear();
    last_picker_rect_.reset();
    last_layer_spatial_tip_rect_.reset();
    last_layer_spatial_tip_hits_.clear();
    last_layer_spatial_tip_text_.clear();
    picker_image_rect_.reset();
    picker_image_clip_.reset();
    picker_selection_rect_.reset();
    if (!window)
        return;

    std::optional<PanelId> zoomed_panel;
    if (focus_target_ == FocusTarget::Training)
        zoomed_panel = PanelId::Training;
    else if (focus_target_ == FocusTarget::Metrics)
        zoomed_panel = PanelId::Metrics;
    else if (focus_target_ == FocusTarget::Graph)
        zoomed_panel = PanelId::Graph;

    if (zoomed_panel.has_value()) {
        picker_selection_active_ = picker_selecting_ = false;
        vizgfx::RectangleShape overlay(
            vizgfx::Vector2f(static_cast<float>(window_width), static_cast<float>(window_height)));
        overlay.setPosition(vizgfx::Vector2f(0.0f, 0.0f));
        overlay.setFillColor(vizgfx::Color(0, 0, 0, 220));
        window->draw(overlay);

        const size_t panel_index = static_cast<size_t>(*zoomed_panel);
        const Panel saved_panel = panels_[panel_index];
        const float saved_scroll_y = panel_scroll_y_[panel_index];
        const float saved_scroll_max = panel_scroll_max_[panel_index];
        const vizgfx::FloatRect saved_scroll_track = panel_scroll_track_rects_[panel_index];
        const vizgfx::FloatRect saved_scroll_thumb = panel_scroll_thumb_rects_[panel_index];
        const float pad = 28.0f;
        auto &panel = panels_[panel_index];
        panel.pos = vizgfx::Vector2f(pad, pad);
        panel.size =
            vizgfx::Vector2f(std::max(kPanelMinW, static_cast<float>(window_width) - 2.0f * pad),
                             std::max(kPanelMinH, static_cast<float>(window_height) - 2.0f * pad));
        panel.visible = true;

        drawPanelChrome(*zoomed_panel);
        if (*zoomed_panel == PanelId::Training)
            renderTrainingProgress();
        else if (*zoomed_panel == PanelId::Metrics)
            renderMetrics();
        else
            renderLossGraph();
        drawPanelScrollbar(*zoomed_panel);

        panels_[panel_index] = saved_panel;
        panel_scroll_y_[panel_index] = saved_scroll_y;
        panel_scroll_max_[panel_index] = saved_scroll_max;
        panel_scroll_track_rects_[panel_index] = saved_scroll_track;
        panel_scroll_thumb_rects_[panel_index] = saved_scroll_thumb;
        return;
    }

    const ImageData *img = nullptr;
    std::string label;
    if (focus_target_ == FocusTarget::Dataset && has_dataset_image) {
        img = &dataset_image;
        label = dataset_label.empty() ? std::string("dataset") : dataset_label;
    } else if (focus_target_ == FocusTarget::Projection && has_projection_image) {
        img = &projection_image;
        label = projection_label.empty() ? std::string("projection") : projection_label;
    } else if (focus_target_ == FocusTarget::Understanding && has_understanding_image) {
        img = &understanding_image;
        label = understanding_label.empty() ? std::string("understanding") : understanding_label;
    } else if (focus_target_ == FocusTarget::LayerBlock && !layer_block_images.empty()) {
        const int n = static_cast<int>(layer_block_images.size());
        const int idx = (n > 0) ? std::clamp(focus_block_index_, 0, n - 1) : 0;
        img = &layer_block_images[static_cast<size_t>(idx)];
        if (idx >= 0 && idx < static_cast<int>(layer_block_labels.size())) {
            label = layer_block_labels[static_cast<size_t>(idx)];
        }
    } else if (focus_target_ == FocusTarget::Generated && !generated_images.empty()) {
        const int n = static_cast<int>(generated_images.size());
        const int idx = (n > 0) ? std::clamp(focus_generated_index_, 0, n - 1) : 0;
        img = &generated_images[static_cast<size_t>(idx)];
        label = img->prompt.empty() ? std::string("generated")
                                    : (std::string("generated | ") + img->prompt);
    } else if (focus_target_ == FocusTarget::Output && has_output_thumb_) {
        img = &output_image_;
        label = output_thumb_label_.empty() ? std::string("sortie") : output_thumb_label_;
    }

    if (!img) {
        picker_selection_active_ = picker_selecting_ = false;
        return;
    }
    const auto ts = img->texture.getSize();
    if (ts.x == 0 || ts.y == 0)
        return;

    const BlockFrame *selected_frame = nullptr;
    for (const auto &frame : last_block_frames_)
        if (frame.label == label) {
            selected_frame = &frame;
            break;
        }

    const ParsedVizLabel parsed = parse_viz_label(label);
    const std::string display_tag = display_tip_tag(parsed);
    const vizgfx::Color accent = color_for_tag(display_tag);

    uint8_t pixel_min = 0;
    uint8_t pixel_max = 0;
    double pixel_mean = 0.0;
    double pixel_stddev = 0.0;
    double nonzero_ratio = 0.0;
    if (!img->pixels.empty()) {
        const size_t stride = std::max<size_t>(1, img->pixels.size() / 200000ULL);
        uint8_t min_value = 255;
        uint8_t max_value = 0;
        size_t sample_count = 0;
        size_t nonzero_count = 0;
        double sum = 0.0;
        double sum_squared = 0.0;
        for (size_t index = 0; index < img->pixels.size(); index += stride) {
            const uint8_t value = img->pixels[index];
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
            sum += static_cast<double>(value);
            sum_squared += static_cast<double>(value) * static_cast<double>(value);
            if (value != 0)
                ++nonzero_count;
            ++sample_count;
        }
        if (sample_count > 0) {
            pixel_min = min_value;
            pixel_max = max_value;
            pixel_mean = sum / static_cast<double>(sample_count);
            const double variance = std::max(0.0, sum_squared / static_cast<double>(sample_count) -
                                                      pixel_mean * pixel_mean);
            pixel_stddev = std::sqrt(variance);
            nonzero_ratio =
                100.0 * static_cast<double>(nonzero_count) / static_cast<double>(sample_count);
        }
    }

    vizgfx::RectangleShape bg(
        vizgfx::Vector2f(static_cast<float>(window_width), static_cast<float>(window_height)));
    bg.setPosition(vizgfx::Vector2f(0, 0));
    bg.setFillColor(vizgfx::Color(8, 9, 12, 238));
    window->draw(bg);

    const float pad = 28.0f;
    const float gap = 22.0f;
    const float sidebar_w = std::clamp(static_cast<float>(window_width) * 0.40f, 360.0f, 520.0f);
    const float image_area_w =
        std::max(120.0f, static_cast<float>(window_width) - 2.0f * pad - gap - sidebar_w);
    const float image_area_h = std::max(120.0f, static_cast<float>(window_height) - 2.0f * pad);
    const float box = std::min(image_area_w, image_area_h);

    vizgfx::Sprite spr(img->texture);
    const float sx = box / std::max(1.0f, static_cast<float>(ts.x));
    const float sy = box / std::max(1.0f, static_cast<float>(ts.y));
    const float sc = zoom_actual_size_ ? 1.0f : std::min(sx, sy);
    spr.setScale(vizgfx::Vector2f(sc, sc));

    const float dw = static_cast<float>(ts.x) * sc;
    const float dh = static_cast<float>(ts.y) * sc;
    const float image_x = pad + (image_area_w - dw) * 0.5f;
    const float image_y = pad + (image_area_h - dh) * 0.5f;
    picker_image_rect_ = make_rect(image_x, image_y, dw, dh);
    picker_image_clip_ =
        picker_image_rect_->findIntersection(make_rect(pad, pad, image_area_w, image_area_h));
    picker_image_scale_ = sc;
    if (selected_frame && selected_frame->tensor_sample_channels > 0 &&
        !selected_frame->tensor_values.empty()) {
        picker_source_ = *selected_frame;
        picker_source_raw_ = true;
    } else {
        picker_source_ = {};
        picker_source_.w = img->w;
        picker_source_.h = img->h;
        picker_source_.label = label;
        picker_source_.tensor_sample_channels = img->channels;
        picker_source_.tensor_values.assign(img->pixels.begin(), img->pixels.end());
        picker_source_raw_ = false;
    }
    if (picker_selection_active_ &&
        (picker_selection_source_.label != label || picker_selection_source_.w != img->w ||
         picker_selection_source_.h != img->h)) {
        picker_selection_active_ = picker_selecting_ = false;
        zoom_info_scroll_ = 0.f;
    }

    vizgfx::RectangleShape image_frame(vizgfx::Vector2f(dw + 8.0f, dh + 8.0f));
    image_frame.setPosition(vizgfx::Vector2f(image_x - 4.0f, image_y - 4.0f));
    image_frame.setFillColor(vizgfx::Color(15, 16, 20, 255));
    image_frame.setOutlineColor(with_alpha(accent, 230));
    image_frame.setOutlineThickness(2.0f);
    window->draw(image_frame);

    spr.setPosition(vizgfx::Vector2f(image_x, image_y));
    window->draw(spr);
    if (focus_target_ == FocusTarget::Dataset && show_detection_overlay_) {
        DatasetBBoxOverlay::draw(*window, dataset_boxes_, image_x, image_y, dw, dh);
    }

    const float zoom_box_x = pad + (image_area_w - box) * 0.5f;
    const float zoom_box_y = pad + (image_area_h - box) * 0.5f;
    if (focus_target_ == FocusTarget::Dataset) {
        renderDetectionOverlay(*img, zoom_box_x, zoom_box_y, box, DetectionTarget::Dataset);
    } else if (focus_target_ == FocusTarget::Output ||
               (focus_target_ == FocusTarget::Generated && img->prompt == output_image_.prompt &&
                img->w == output_image_.w && img->h == output_image_.h)) {
        renderDetectionOverlay(*img, zoom_box_x, zoom_box_y, box, DetectionTarget::Output);
    }

    const float sidebar_x = pad + image_area_w + gap;
    const float sidebar_h = image_area_h;
    vizgfx::RectangleShape sidebar(vizgfx::Vector2f(sidebar_w, sidebar_h));
    sidebar.setPosition(vizgfx::Vector2f(sidebar_x, pad));
    sidebar.setFillColor(vizgfx::Color(20, 22, 28, 250));
    sidebar.setOutlineColor(with_alpha(accent, 190));
    sidebar.setOutlineThickness(2.0f);
    window->draw(sidebar);

    vizgfx::RectangleShape accent_bar(vizgfx::Vector2f(6.0f, sidebar_h));
    accent_bar.setPosition(vizgfx::Vector2f(sidebar_x, pad));
    accent_bar.setFillColor(accent);
    window->draw(accent_bar);

    if (picker_selection_active_) {
        const auto &selection = picker_selection_summary_;
        const float x = image_x + selection.x0 * sc, y = image_y + selection.y0 * sc;
        const float w = (selection.x1 - selection.x0 + 1) * sc,
                    h = (selection.y1 - selection.y0 + 1) * sc;
        picker_selection_rect_ = make_rect(x, y, w, h);
        if (const auto clipped = picker_selection_rect_->findIntersection(
                make_rect(pad, pad, image_area_w, image_area_h))) {
            vizgfx::RectangleShape region(clipped->size);
            region.setPosition(clipped->position);
            region.setFillColor(vizgfx::Color(90, 225, 255, 45));
            region.setOutlineColor(vizgfx::Color(100, 235, 255));
            region.setOutlineThickness(2.f);
            window->draw(region);
        }
        if (font_loaded) {
            float yrow = pad + 16.f - zoom_info_scroll_;
            const size_t chars = static_cast<size_t>(std::max(12.f, (sidebar_w - 40.f) / 7.2f));
            auto row = [&](const std::string &line, bool heading = false) {
                if (yrow >= pad + 8.f && yrow + 20.f < pad + sidebar_h - 8.f) {
                    vizgfx::Text text(font);
                    text.setCharacterSize(heading ? 15 : 13);
                    text.setFillColor(heading ? vizgfx::Color(100, 235, 255)
                                              : vizgfx::Color(225, 230, 240));
                    text.setPosition({sidebar_x + 20.f, yrow});
                    text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
                    window->draw(text);
                }
                yrow += 24.f;
            };
            auto wrapped_row = [&](std::string line) {
                while (line.size() > chars) {
                    size_t split = line.rfind(' ', chars);
                    if (split == std::string::npos || split == 0)
                        split = chars;
                    if (split < line.size()) {
                        while (split > 0 &&
                               (static_cast<unsigned char>(line[split]) & 0xc0u) == 0x80u)
                            --split;
                        if (split == 0) {
                            split = 1;
                            while (split < line.size() &&
                                   (static_cast<unsigned char>(line[split]) & 0xc0u) == 0x80u)
                                ++split;
                        }
                    }
                    row(line.substr(0, split));
                    line.erase(0, split);
                    const size_t first = line.find_first_not_of(' ');
                    line = first == std::string::npos ? std::string() : line.substr(first);
                }
                if (!line.empty())
                    row(line);
            };
            auto numeric = [](double value) {
                std::ostringstream text;
                text << std::setprecision(9) << value;
                return text.str();
            };
            const bool vector_preview =
                picker_selection_source_.label.find("/vec") != std::string::npos;
            row("SELECTION / ANALYSE", true);
            row(picker_selection_raw_ ? "Tenseur : capture figee"
                                      : "Pixels affiches uint8 : capture figee");
            wrapped_row("Source : " + picker_selection_source_.label);
            if (!picker_selection_source_.tensor_info.empty()) {
                for (const auto &section :
                     mimir::viz::decodeTipSections(picker_selection_source_.tensor_info)) {
                    wrapped_row(section.first);
                    wrapped_row(section.second);
                }
            }
            if (picker_selection_raw_) {
                row(vector_preview ? "Vecteur 1D projete sur une grille de preview"
                                   : "Carte d'activations spatiale");
                row(vector_preview ? "Index source = dimension du vecteur"
                                   : "Index source = position originale");
                row("Activations brutes, avant colorisation");
                if (!vector_preview)
                    row("Valeurs par position : plusieurs canaux possibles");
            }
            row("Glisser : selectionner | Clic droit / Esc : effacer");
            row("Molette : parcourir toutes les valeurs");
            row("Zone [" + std::to_string(selection.x0) + "," + std::to_string(selection.y0) +
                "] -> [" + std::to_string(selection.x1) + "," + std::to_string(selection.y1) + "]");
            row("Canaux captures : " +
                std::to_string(picker_selection_source_.tensor_sample_channels));
            row("Valeurs uniques : " + std::to_string(selection.values.size()));
            row("Finies : " + std::to_string(selection.finite) +
                " | zeros : " + std::to_string(selection.zeros));
            row("Positives : " + std::to_string(selection.positive) +
                " | negatives : " + std::to_string(selection.negative));
            row("NaN : " + std::to_string(selection.nan) +
                " | Inf : " + std::to_string(selection.inf));
            row("Min : " + (selection.finite ? numeric(selection.min) : "--") +
                " | Max : " + (selection.finite ? numeric(selection.max) : "--"));
            row("Moyenne : " + (selection.finite ? numeric(selection.mean) : "--"));
            row("Ecart-type : " + (selection.finite ? numeric(selection.stddev) : "--"));
            row("Norme L2 (valeurs finies) : " + numeric(selection.l2));
            if (picker_selection_raw_) {
                row("ACTIVATIONS SAILLANTES (dans la selection)", true);
                for (const auto &entry : TensorSelection::strongest(selection, 5))
                    row(std::string(vector_preview ? "dim [" : "index source [") +
                        std::to_string(entry.first) + "] = " + numeric(entry.second));
                if (vector_preview)
                    row("Sans labels/metadonnees associes, ne pas inferer un concept.");
            }
            row("INDICES / VALEURS", true);
            for (const auto &entry : selection.values) {
                if (yrow >= pad + 8.f && yrow + 20.f < pad + sidebar_h - 8.f)
                    row("[" + std::to_string(entry.first) + "] = " + numeric(entry.second));
                else
                    yrow += 24.f;
            }
            zoom_info_scroll_max_ =
                std::max(0.f, yrow + zoom_info_scroll_ - (pad + sidebar_h) + 16.f);
        }
        return;
    }
    if (!font_loaded)
        return;

    const float text_x = sidebar_x + 20.0f;
    const float text_w = std::max(120.0f, sidebar_w - 40.0f);
    const float key_column_w = std::clamp(text_w * 0.30f, 104.0f, 132.0f);
    float text_y = pad + 16.0f - zoom_info_scroll_;
    auto visible_row = [&](float height) {
        return text_y >= pad + 8.0f && text_y + height < pad + sidebar_h - 8.0f;
    };

    auto wrap_text = [&](const std::string &value, unsigned size, float width, bool bold) {
        std::vector<std::string> lines;
        auto measure = [&](const std::string &candidate) {
            vizgfx::Text probe(font);
            probe.setCharacterSize(size);
            if (bold)
                probe.setStyle(vizgfx::Text::Bold);
            probe.setString(vizgfx::String::fromUtf8(candidate.begin(), candidate.end()));
            return probe.getLocalBounds().size.x;
        };
        auto append_long_word = [&](const std::string &word, std::string &line) {
            for (size_t offset = 0; offset < word.size();) {
                const unsigned char lead = static_cast<unsigned char>(word[offset]);
                size_t codepoint_bytes =
                    lead < 0x80
                        ? 1
                        : ((lead & 0xe0) == 0xc0
                               ? 2
                               : ((lead & 0xf0) == 0xe0 ? 3 : ((lead & 0xf8) == 0xf0 ? 4 : 1)));
                if (offset + codepoint_bytes > word.size())
                    codepoint_bytes = 1;
                const std::string codepoint = word.substr(offset, codepoint_bytes);
                if (!line.empty() && measure(line + codepoint) > width) {
                    lines.push_back(std::move(line));
                    line.clear();
                }
                if (line.empty() && measure(codepoint) > width)
                    lines.push_back(codepoint);
                else
                    line += codepoint;
                offset += codepoint_bytes;
            }
        };

        std::istringstream paragraphs(value);
        std::string paragraph;
        bool had_paragraph = false;
        while (std::getline(paragraphs, paragraph)) {
            had_paragraph = true;
            std::istringstream words(paragraph);
            std::string word, line;
            while (words >> word) {
                const std::string candidate = line.empty() ? word : line + " " + word;
                if (measure(candidate) <= width) {
                    line = candidate;
                    continue;
                }
                if (!line.empty()) {
                    lines.push_back(std::move(line));
                    line.clear();
                }
                if (measure(word) <= width)
                    line = word;
                else
                    append_long_word(word, line);
            }
            if (!line.empty())
                lines.push_back(std::move(line));
            else if (paragraph.empty())
                lines.emplace_back();
        }
        if (!had_paragraph)
            lines.emplace_back();
        return lines;
    };

    auto draw_text = [&](const std::string &value, unsigned size, vizgfx::Color color,
                         bool bold = false) {
        const auto lines = wrap_text(value, size, text_w, bold);
        for (const auto &line : lines) {
            vizgfx::Text text(font);
            text.setCharacterSize(size);
            text.setFillColor(color);
            if (bold)
                text.setStyle(vizgfx::Text::Bold);
            text.setPosition(vizgfx::Vector2f(text_x, text_y));
            text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
            if (visible_row(static_cast<float>(size) + 5.0f))
                window->draw(text);
            text_y += static_cast<float>(size) + 5.0f;
        }
    };

    auto draw_section = [&](const std::string &title) {
        text_y += 4.0f;
        vizgfx::RectangleShape rule(vizgfx::Vector2f(text_w, 1.0f));
        rule.setPosition(vizgfx::Vector2f(text_x, text_y));
        rule.setFillColor(with_alpha(accent, 120));
        if (visible_row(1.0f))
            window->draw(rule);
        text_y += 5.0f;
        draw_text(title, 12, with_alpha(accent, 255), true);
    };

    auto draw_value = [&](const std::string &key, const std::string &value) {
        vizgfx::Text key_text(font);
        key_text.setCharacterSize(11);
        key_text.setStyle(vizgfx::Text::Bold);
        key_text.setFillColor(with_alpha(accent, 210));
        key_text.setPosition(vizgfx::Vector2f(text_x, text_y));
        key_text.setString(vizgfx::String::fromUtf8(key.begin(), key.end()));
        const float value_offset = std::max(key_column_w, key_text.getLocalBounds().size.x + 12.f);
        const float value_width = std::max(40.0f, text_w - value_offset);
        const auto lines = wrap_text(value, 12, value_width, false);
        if (visible_row(20.0f))
            window->draw(key_text);
        for (const auto &line : lines) {
            vizgfx::Text value_text(font);
            value_text.setCharacterSize(12);
            value_text.setFillColor(vizgfx::Color(220, 224, 232));
            value_text.setPosition(vizgfx::Vector2f(text_x + value_offset, text_y - 1.0f));
            value_text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
            if (visible_row(20.0f))
                window->draw(value_text);
            text_y += 20.0f;
        }
    };

    auto draw_tensor_subsection = [&](const std::string &heading, const std::string &value) {
        const float card_top = text_y;
        const float content_x = text_x + 12.0f;
        const float content_w = std::max(60.0f, text_w - 24.0f);
        const auto heading_lines = wrap_text(heading, 11, content_w, true);
        const auto value_lines =
            value.empty() ? std::vector<std::string>{} : wrap_text(value, 12, content_w, false);
        constexpr float top_pad = 7.0f;
        constexpr float heading_line_h = 15.0f;
        constexpr float value_line_h = 17.0f;
        constexpr float heading_value_gap = 3.0f;
        constexpr float bottom_pad = 7.0f;
        const float card_h = top_pad + heading_lines.size() * heading_line_h + heading_value_gap +
                             value_lines.size() * value_line_h + bottom_pad;

        // The text panel scrolls by row. Clip each subsection's background to
        // the panel viewport so a tall context/prediction never paints over
        // the fixed window chrome while it is being scrolled.
        const float viewport_top = pad + 8.0f;
        const float viewport_bottom = pad + sidebar_h - 8.0f;
        const float visible_top = std::max(card_top, viewport_top);
        const float visible_bottom = std::min(card_top + card_h, viewport_bottom);
        if (visible_bottom > visible_top) {
            vizgfx::RectangleShape card(vizgfx::Vector2f(text_w, visible_bottom - visible_top));
            card.setPosition(vizgfx::Vector2f(text_x, visible_top));
            card.setFillColor(vizgfx::Color(27, 29, 37, 255));
            card.setOutlineColor(with_alpha(accent, 65));
            card.setOutlineThickness(1.0f);
            window->draw(card);

            vizgfx::RectangleShape rail(vizgfx::Vector2f(3.0f, visible_bottom - visible_top));
            rail.setPosition(vizgfx::Vector2f(text_x, visible_top));
            rail.setFillColor(with_alpha(accent, 210));
            window->draw(rail);
        }

        float row_y = card_top + top_pad;
        for (const auto &line : heading_lines) {
            vizgfx::Text text(font);
            text.setCharacterSize(11);
            text.setStyle(vizgfx::Text::Bold);
            text.setFillColor(with_alpha(accent, 255));
            text.setPosition(vizgfx::Vector2f(content_x, row_y));
            text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
            if (row_y >= viewport_top && row_y + heading_line_h < viewport_bottom)
                window->draw(text);
            row_y += heading_line_h;
        }
        row_y += heading_value_gap;
        for (const auto &line : value_lines) {
            vizgfx::Text text(font);
            text.setCharacterSize(12);
            text.setFillColor(vizgfx::Color(232, 235, 242));
            text.setPosition(vizgfx::Vector2f(content_x, row_y - 1.0f));
            text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
            if (row_y >= viewport_top && row_y + value_line_h < viewport_bottom)
                window->draw(text);
            row_y += value_line_h;
        }
        text_y = card_top + card_h + 5.0f;
    };

    draw_text("[" + display_tag + "]  TIP INSPECTOR", 18, accent, true);
    draw_text("Molette : défiler les statistiques complètes", 11, vizgfx::Color(164, 174, 190));
    draw_text(parsed.path.empty() ? std::string("tip") : parsed.path, 14,
              vizgfx::Color(245, 245, 248), true);
    if (!parsed.extra.empty()) {
        draw_text(parsed.extra, 12, vizgfx::Color(164, 174, 190));
    }

    draw_section("INFO");
    draw_value("type", parsed.layer_type.empty() ? parsed.headline : parsed.layer_type);
    draw_value("model", parsed.model.empty() ? std::string("visualizer") : parsed.model);
    draw_value("source", display_tag == "?" ? std::string("synthetic") : std::string("model"));

    if (selected_frame) {
        const auto &spatial = selected_frame->spatial;
        const bool spatial_layer = spatial.spatial_rank > 0 || spatial.shape.size() >= 2 ||
                                   spatial.layer_type.find("Conv") != std::string::npos;
        if (spatial_layer) {
            draw_section("COMPOSITION DL EN 3D");
            const auto scene = mimir::viz::buildLayerSpatialScene(spatial);
            std::ostringstream dimensions;
            for (size_t axis = 0; axis < spatial.shape.size(); ++axis)
                dimensions << (axis ? " × " : "")
                           << (axis < spatial.axes.size() ? spatial.axes[axis]
                                                          : "D" + std::to_string(axis))
                           << '=' << spatial.shape[axis];
            last_layer_spatial_tip_text_ =
                spatial.layer_type + " · " + spatial.layout + " · " + dimensions.str();
            if (!scene.available) {
                last_layer_spatial_tip_text_ +=
                    " · " + (spatial.reason.empty() ? scene.reason : spatial.reason);
                draw_text("Géométrie indisponible : " +
                              (spatial.reason.empty() ? scene.reason : spatial.reason),
                          11, vizgfx::Color(215, 184, 132));
            } else {
                draw_text(dimensions.str(), 11, vizgfx::Color(218, 230, 242), true);
                const auto bounds = make_rect(text_x, text_y, text_w, 190.f);
                renderLayerSpatialTip(spatial, bounds,
                                      make_rect(text_x, pad + 8.f, text_w, sidebar_h - 16.f),
                                      accent);
                text_y += 196.f;
                for (const auto &panel : scene.panels)
                    draw_text(panel.label, 10, vizgfx::Color(169, 189, 212));
                std::ostringstream samples;
                samples << scene.points.size() << " valeurs exactes · " << scene.panels.size()
                        << '/' << scene.total_panels << " facettes"
                        << (spatial.sampled || scene.sampled ? " · échantillonné" : "");
                draw_text(samples.str(), 10, vizgfx::Color(169, 189, 212));
                last_layer_spatial_tip_text_ += " · " + samples.str();
                const auto dimensions_string = [](const std::vector<int> &extents) {
                    std::string value;
                    for (int extent : extents)
                        value += (value.empty() ? "" : "×") + std::to_string(extent);
                    return value;
                };
                if (!spatial.input_shape.empty())
                    draw_value("entrée", dimensions_string(spatial.input_shape));
                if (!spatial.kernel.empty()) {
                    draw_value("noyau", dimensions_string(spatial.kernel));
                    draw_value("stride", dimensions_string(spatial.stride));
                    draw_value("padding", dimensions_string(spatial.padding));
                    draw_value("dilation", dimensions_string(spatial.dilation));
                    draw_value("groupes", std::to_string(spatial.groups));
                }
                draw_text(
                    "Axes à échelle commune ; canaux et tranches supplémentaires explicitement séparés.",
                    10, vizgfx::Color(169, 189, 212));
                draw_text("Source : " + spatial.source, 10, vizgfx::Color(169, 189, 212));
                std::string inspected =
                    "Survolez les points 3D pour lire indice, coordonnées et valeur capturée.";
                for (const auto &hit : last_layer_spatial_tip_hits_)
                    if (hit.first.contains(picker_mouse_) && hit.second < spatial.samples.size()) {
                        const auto &sample = spatial.samples[hit.second];
                        std::ostringstream value;
                        value << '[' << sample.index << "] (";
                        for (size_t axis = 0; axis < sample.coordinates.size(); ++axis)
                            value << (axis ? "," : "") << sample.coordinates[axis];
                        value << ") = " << std::setprecision(8) << sample.value;
                        inspected = value.str();
                        break;
                    }
                draw_text(inspected, 10, vizgfx::Color(218, 230, 242));
                last_layer_spatial_tip_text_ += " · " + inspected;
            }
        }
    }

    if (selected_frame && !selected_frame->tensor_info.empty()) {
        draw_section("STATISTIQUES DU TENSEUR");
        for (const auto &section : mimir::viz::decodeTipSections(selected_frame->tensor_info))
            draw_tensor_subsection(section.first, section.second);
    }
    // Structured templates own their metrics. Generic image/training summaries
    // remain available on ordinary tensor tips and the main Metrics panel.
    const bool template_details =
        selected_frame && selected_frame->tensor_info.rfind("@mimir-tip-sections-v1\n", 0) == 0;
    if (!template_details) {
        draw_section("STATISTIQUES DES PIXELS AFFICHES");
        draw_value("shape", std::to_string(img->w) + " x " + std::to_string(img->h) + " x " +
                                std::to_string(img->channels));
        draw_value("bytes", std::to_string(img->pixels.size()));
        draw_value("range", std::to_string(pixel_min) + " .. " + std::to_string(pixel_max));
        draw_value("mean / sd",
                   format_decimal(pixel_mean, 4) + " / " + format_decimal(pixel_stddev, 4));
        draw_value("non-zero", format_decimal(nonzero_ratio, 3) + "%");

        if (heatmap_mode_ && selected_frame) {
            draw_section("LEGENDE HEATMAP");
            if (selected_frame->heatmap_kind == 1) {
                draw_text("Bleu: negatif | gris: zero | rouge: positif", 11,
                          vizgfx::Color(220, 224, 232));
                draw_text("Moyenne des canaux; luminosite = energie", 11,
                          vizgfx::Color(220, 224, 232));
                draw_text("Sombre: faible | clair: forte (normalisee)", 11,
                          vizgfx::Color(220, 224, 232));
                const vizgfx::Color colors[] = {vizgfx::Color(70, 120, 210),
                                                vizgfx::Color(175, 175, 175),
                                                vizgfx::Color(220, 65, 65)};
                for (int i = 0; i < 3; ++i) {
                    vizgfx::RectangleShape swatch(vizgfx::Vector2f(text_w / 3, 12));
                    swatch.setPosition(vizgfx::Vector2f(text_x + i * text_w / 3, text_y));
                    swatch.setFillColor(colors[i]);
                    if (visible_row(16))
                        window->draw(swatch);
                }
                text_y += 18;
            } else if (selected_frame->channels == 1) {
                draw_text(std::string("Palette: ") +
                              heatmap_palette_name(static_cast<int>(heatmap_palette_)),
                          11, vizgfx::Color(220, 224, 232));
                std::vector<uint8_t> levels(256);
                for (int i = 0; i < 256; ++i)
                    levels[i] = static_cast<uint8_t>(i);
                const auto colors =
                    colorize_gray_heatmap_rgb(levels, static_cast<int>(heatmap_palette_));
                for (int i = 0; i < 256; ++i) {
                    vizgfx::RectangleShape swatch(vizgfx::Vector2f(text_w / 256 + 1, 12));
                    swatch.setPosition(vizgfx::Vector2f(text_x + i * text_w / 256, text_y));
                    swatch.setFillColor(
                        vizgfx::Color(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]));
                    if (visible_row(16))
                        window->draw(swatch);
                }
                text_y += 18;
                draw_text("0: faible <--- intensite affichee ---> 255: forte", 11,
                          vizgfx::Color(220, 224, 232));
            } else {
                draw_text("Image RGB: couleurs des canaux, sans palette", 11,
                          vizgfx::Color(220, 224, 232));
            }
        }
        draw_section("TRAINING (GLOBAL ACTUEL)");
        draw_value("epoch", std::to_string(current_epoch) + " / " +
                                std::to_string(std::max(1, current_total_epochs)));
        draw_value("batch", std::to_string(current_batch) + " / " +
                                std::to_string(std::max(1, current_total_batches)));
        draw_value("loss / avg",
                   format_decimal(current_loss, 8) + " / " + format_decimal(current_avg_loss, 8));
        const std::string recon_name = canonical_recon_loss_name(current_recon_loss_type);
        draw_value(recon_name, format_decimal(current_mse, 8));
        draw_value("recon norm",
                   format_decimal(normalized_recon_loss(current_mse, current_recon_loss_type), 8));
        draw_value("lr", format_decimal(current_lr, 10));
        draw_value("time / grad", format_decimal(current_timestep, 6) + " / " +
                                      format_decimal(current_grad_norm, 6));
        const auto &gd = current_gradient_diagnostics_;
        const bool finite_gradients = gd.samples > gd.nonfinite;
        draw_value("clip_rate", gd.samples ? format_decimal(gd.clip_rate, 2) + " %" : "n/a");
        draw_value("grad_norm median / p95", finite_gradients
                                                 ? format_decimal(gd.grad_norm_median, 6) + " / " +
                                                       format_decimal(gd.grad_norm_p95, 6)
                                                 : "n/a");
        draw_value("grad_norm unclipped_max",
                   finite_gradients ? format_decimal(gd.grad_norm_unclipped_max, 6) : "n/a");
        draw_value("pre-clip window", std::to_string(gd.samples) + " / 256 updates; nonfinite=" +
                                          std::to_string(gd.nonfinite));
        draw_value("perf", std::to_string(current_batch_time_ms) + " ms / " +
                               std::to_string(current_memory_mb) + " MB RSS / " +
                               std::to_string(current_allocator_memory_mb) + " MB allocator");
        draw_value("optimiseur", optimizerTypeName(static_cast<OptimizerType>(current_opt_type)));
        draw_value("optim step", std::to_string(current_opt_step));
    }
    draw_text(show_picker_tooltip_ ? "I: info-bulle ON" : "I: info-bulle OFF", 11,
              vizgfx::Color(164, 174, 190));
    draw_text(show_feature_probe_ ? "F: features ON | Molette: defiler"
                                  : "F: features OFF | Molette: defiler",
              11, vizgfx::Color(164, 174, 190));
    zoom_info_scroll_max_ = std::max(0.0f, text_y + zoom_info_scroll_ - (pad + sidebar_h) + 16.0f);
    zoom_info_scroll_ = std::min(zoom_info_scroll_, zoom_info_scroll_max_);
    if (picker_mouse_.x >= pad && picker_mouse_.x < pad + image_area_w && picker_mouse_.y >= pad &&
        picker_mouse_.y < pad + image_area_h && picker_mouse_.x >= image_x &&
        picker_mouse_.y >= image_y && picker_mouse_.x < image_x + dw &&
        picker_mouse_.y < image_y + dh && sc > 0.f) {
        const int px =
            std::clamp(static_cast<int>((picker_mouse_.x - image_x) / sc), 0, img->w - 1);
        const int py =
            std::clamp(static_cast<int>((picker_mouse_.y - image_y) / sc), 0, img->h - 1);
        // Highlight the exact preview cell sampled by the picker at either zoom scale.
        const float cell_x = image_x + px * sc, cell_y = image_y + py * sc;
        last_picker_rect_ = make_rect(cell_x, cell_y, sc, sc);
        vizgfx::RectangleShape scan_cell({sc, sc});
        scan_cell.setPosition({cell_x, cell_y});
        scan_cell.setFillColor(vizgfx::Color(90, 225, 255, 35));
        scan_cell.setOutlineColor(vizgfx::Color(5, 12, 20, 230));
        scan_cell.setOutlineThickness(3.f);
        window->draw(scan_cell);
        scan_cell.setOutlineColor(vizgfx::Color(100, 235, 255, 255));
        scan_cell.setOutlineThickness(1.f);
        window->draw(scan_cell);
        const float cx = cell_x + sc * 0.5f, cy = cell_y + sc * 0.5f;
        vizgfx::RectangleShape horizontal({18.f, 1.f});
        horizontal.setPosition({cx - 9.f, cy});
        horizontal.setFillColor(vizgfx::Color(100, 235, 255));
        window->draw(horizontal);
        vizgfx::RectangleShape vertical({1.f, 18.f});
        vertical.setPosition({cx, cy - 9.f});
        vertical.setFillColor(vizgfx::Color(100, 235, 255));
        window->draw(vertical);
        std::ostringstream value;
        value << "(" << px << ", " << py << ")" << std::setprecision(9);
        int lines = 1;
        const size_t tc =
            selected_frame
                ? static_cast<size_t>(std::max(0, selected_frame->tensor_sample_channels))
                : 0;
        const size_t base = (static_cast<size_t>(py) * img->w + px) * tc;
        if (selected_frame && tc && base + tc <= selected_frame->tensor_values.size()) {
            for (size_t c = 0; c < tc; ++c) {
                value << "\n["
                      << (base + c < selected_frame->tensor_indices.size()
                              ? selected_frame->tensor_indices[base + c]
                              : base + c)
                      << "] = " << selected_frame->tensor_values[base + c];
                ++lines;
            }
        } else {
            value << "\nPixel affiche (uint8)";
            ++lines;
            const size_t base_pixel = (static_cast<size_t>(py) * img->w + px) * img->channels;
            for (int c = 0; c < img->channels && base_pixel + c < img->pixels.size(); ++c)
                value << " " << static_cast<int>(img->pixels[base_pixel + c]);
        }
        if (show_feature_probe_) {
            value << "\nFeatures [F]";
            ++lines;
            const auto probe =
                selected_frame && label.find("/vec") == std::string::npos
                    ? FeatureProbe::analyze(selected_frame->tensor_values, img->w, img->h,
                                            selected_frame->tensor_sample_channels, px, py)
                    : FeatureProbe::Result{};
            if (!probe.cells.empty()) {
                // Merge adjacent cells into runs to keep draw calls bounded by rows/sections.
                for (size_t i = 0; i < probe.cells.size();) {
                    const size_t first = probe.cells[i];
                    size_t last = first;
                    while (++i < probe.cells.size() && probe.cells[i] == last + 1 &&
                           probe.cells[i] / img->w == first / img->w)
                        last = probe.cells[i];
                    vizgfx::RectangleShape glow({float(last - first + 1) * sc, sc});
                    glow.setPosition({image_x + float(first % img->w) * sc,
                                      image_y + float(first / img->w) * sc});
                    glow.setFillColor(vizgfx::Color(255, 235, 100, 85));
                    window->draw(glow);
                }
                value << "\nSection similaire : " << probe.cells.size() << " cellules";
                ++lines;
                value << "\nCosinus >= 0.85 (activations)";
                ++lines;
                for (const auto &channel : probe.channels) {
                    value << "\nCanal " << channel.first << " : " << channel.second;
                    ++lines;
                }
            } else {
                value << "\nFeatures spatiales indisponibles";
                ++lines;
            }
            const bool dataset = focus_target_ == FocusTarget::Dataset;
            const bool output =
                focus_target_ == FocusTarget::Output ||
                (focus_target_ == FocusTarget::Generated && img->prompt == output_image_.prompt &&
                 img->w == output_image_.w && img->h == output_image_.h);
            const bool aligned = (dataset && (detection_target_ == DetectionTarget::Dataset ||
                                              detection_target_ == DetectionTarget::Both)) ||
                                 (output && (detection_target_ == DetectionTarget::Output ||
                                             detection_target_ == DetectionTarget::Both));
            size_t hits = 0;
            if (aligned)
                for (const auto &d : detections_) {
                    if (!std::isfinite(d.score) || d.score < detection_score_threshold_)
                        continue;
                    const float nx = (px + .5f) / img->w, ny = (py + .5f) / img->h;
                    if (nx < d.x1 || nx > d.x2 || ny < d.y1 || ny > d.y2)
                        continue;
                    vizgfx::RectangleShape glow({(d.x2 - d.x1) * dw, (d.y2 - d.y1) * dh});
                    glow.setPosition({image_x + d.x1 * dw, image_y + d.y1 * dh});
                    glow.setFillColor(vizgfx::Color(100, 255, 180, 65));
                    glow.setOutlineColor(vizgfx::Color(150, 255, 200));
                    glow.setOutlineThickness(2.f);
                    window->draw(glow);
                    if (hits++ < 4) {
                        value << "\nDetecte : "
                              << (d.label.empty() ? "classe " + std::to_string(d.class_id)
                                                  : d.label)
                              << " " << std::fixed << std::setprecision(1) << d.score * 100.f
                              << "%";
                        ++lines;
                    }
                }
            if (hits > 4) {
                value << "\n+ " << hits - 4 << " detections";
                ++lines;
            }
        }
        last_picker_text_ = value.str();
        if (!show_picker_tooltip_) {
            last_picker_text_.clear();
            return;
        }
        const float bw = show_feature_probe_ ? 360.f : 270.f,
                    bh = static_cast<float>(lines * 17 + 14);
        const float bx = std::clamp(picker_mouse_.x + 16.f, 0.f,
                                    std::max(0.f, static_cast<float>(window_width) - bw));
        const float by = std::clamp(picker_mouse_.y + 16.f, 0.f,
                                    std::max(0.f, static_cast<float>(window_height) - bh));
        vizgfx::RectangleShape bubble({bw, bh});
        bubble.setPosition({bx, by});
        bubble.setFillColor(vizgfx::Color(15, 20, 28, 245));
        bubble.setOutlineColor(accent);
        bubble.setOutlineThickness(1.f);
        window->draw(bubble);
        std::istringstream rows(value.str());
        std::string row;
        float row_y = by + 5.f;
        while (std::getline(rows, row)) {
            vizgfx::Text text(font);
            text.setCharacterSize(13);
            text.setPosition({bx + 7.f, row_y});
            text.setFillColor(vizgfx::Color::White);
            text.setString(row);
            window->draw(text);
            row_y += 17.f;
        }
    }
}

void Visualizer::maybeLoadArchitecture() {
    if (architecture_loaded)
        return;
    if (architecture_path.empty())
        return;

    const uint64_t now_ms =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count());

    // Éviter de spammer le FS si le fichier n'existe pas encore.
    if (arch_last_check_ms != 0 && (now_ms - arch_last_check_ms) < 1000) {
        return;
    }
    arch_last_check_ms = now_ms;

    std::ifstream f(architecture_path);
    if (!f.is_open()) {
        return;
    }

    try {
        json j;
        f >> j;
        if (!j.contains("layers") || !j["layers"].is_array()) {
            return;
        }

        std::unordered_set<std::string> inputs;
        arch_layer_names.clear();
        arch_tensor_outputs.clear();
        arch_tensor_sinks.clear();

        for (const auto &layer : j["layers"]) {
            if (layer.contains("name") && layer["name"].is_string()) {
                arch_layer_names.insert(layer["name"].get<std::string>());
            }
            if (layer.contains("output") && layer["output"].is_string()) {
                arch_tensor_outputs.insert(layer["output"].get<std::string>());
            }
            if (layer.contains("inputs") && layer["inputs"].is_array()) {
                for (const auto &in : layer["inputs"]) {
                    if (in.is_string())
                        inputs.insert(in.get<std::string>());
                }
            }
        }

        // Sinks = outputs jamais réutilisés comme input
        for (const auto &out : arch_tensor_outputs) {
            if (inputs.find(out) == inputs.end()) {
                arch_tensor_sinks.insert(out);
            }
        }

        architecture_loaded = !arch_layer_names.empty();
        if (architecture_loaded) {
            std::cerr << "✓ Visualizer: architecture chargée: " << arch_layer_names.size()
                      << " layers (" << arch_tensor_sinks.size() << " sinks)" << std::endl;
        }
    } catch (...) {
        // Best-effort: on retentera plus tard.
    }
}

void Visualizer::addGeneratedImage(const std::vector<uint8_t> &image, const std::string &prompt) {
    // Legacy wrapper: on infère un carré grayscale.
    int img_size = static_cast<int>(std::sqrt(static_cast<double>(image.size())));
    addGeneratedImage(image, img_size, img_size, 1, prompt);
}

void Visualizer::addGeneratedImage(const std::vector<uint8_t> &image, int w, int h, int channels,
                                   const std::string &prompt, bool validation) {
    if (!enabled)
        return;

    int iw = w;
    int ih = h;
    int ic = channels;

    if (ic != 1 && ic != 3 && ic != 4) {
        // Best-effort: tenter de déduire les canaux si possible.
        ic = 0;
    }
    if (iw <= 0 || ih <= 0 || ic == 0) {
        // Best-effort: inférer un carré (grayscale ou RGB selon la taille).
        const size_t n = image.size();
        const int s1 = static_cast<int>(std::sqrt(static_cast<double>(n)));
        const int s3 = static_cast<int>(std::sqrt(static_cast<double>(n / 3)));
        if ((size_t)(s3 * s3 * 3) == n) {
            iw = s3;
            ih = s3;
            ic = 3;
        } else if ((size_t)(s1 * s1) == n) {
            iw = s1;
            ih = s1;
            ic = 1;
        }
    }

    if (iw <= 0 || ih <= 0 || (ic != 1 && ic != 3 && ic != 4)) {
        return;
    }
    const size_t expected =
        static_cast<size_t>(iw) * static_cast<size_t>(ih) * static_cast<size_t>(ic);
    if (image.size() < expected) {
        return;
    }

    ImageData img_data;
    img_data.pixels = image;
    img_data.prompt = prompt;
    img_data.w = iw;
    img_data.h = ih;
    img_data.channels = ic;
    img_data.display_size = 200;
    createImageTexture(img_data, iw, ih, ic, 200);

    if (validation) {
        generated_images.insert(generated_images.begin() + validation_image_count_,
                                std::move(img_data));
        ++validation_image_count_;
    } else {
        generated_images.push_back(std::move(img_data));
    }

    // Validation originals/results belong only to Generated; retain the completed training output.
    if (validation)
        return;

    output_image_.pixels = image;
    output_image_.prompt = prompt;
    output_image_.w = iw;
    output_image_.h = ih;
    output_image_.channels = ic;
    output_image_.display_size = 200;
    createImageTexture(output_image_, iw, ih, ic, 200);

    // Conserver une vignette 120px pour Blocks/Layers.
    output_thumb_.pixels = image;
    output_thumb_.prompt = prompt;
    output_thumb_.w = iw;
    output_thumb_.h = ih;
    output_thumb_.channels = ic;
    output_thumb_.display_size = 120;
    createImageTexture(output_thumb_, iw, ih, ic, 120);
    has_output_thumb_ = true;
    output_thumb_label_ = std::string("mimir/output | ") + prompt;

    const size_t max_images = static_cast<size_t>(std::max(1, image_grid_cols * image_grid_rows));
    if (generated_images.size() - validation_image_count_ > max_images) {
        generated_images.erase(generated_images.begin() + validation_image_count_);
    }
}

void Visualizer::addGeneratedText(const std::string &prompt, const std::string &generation,
                                  const std::string &reference, const std::string &details,
                                  bool validation) {
    if (!enabled)
        return;
    generated_texts_.push_back({prompt, generation, reference, details, validation, {}});
    if (generated_texts_.size() > 16)
        generated_texts_.erase(generated_texts_.begin());
}

void Visualizer::beginValidationImages() {
    generated_texts_.erase(
        std::remove_if(generated_texts_.begin(), generated_texts_.end(),
                       [](const GeneratedText &text) { return text.validation; }),
        generated_texts_.end());
    generated_images.erase(generated_images.begin(),
                           generated_images.begin() + validation_image_count_);
    validation_image_count_ = 0;
    focus_generated_index_ = 0;
    last_generated_rects_.clear();
    last_generated_indices_.clear();
    panel_scroll_y_[static_cast<size_t>(PanelId::Generated)] = 0.f;
}

void Visualizer::setDatasetImage(const std::vector<uint8_t> &pixels, int w, int h, int channels,
                                 const std::string &label, bool bbox_supervision,
                                 const DatasetBBoxOverlay::Boxes &boxes) {
    if (!enabled)
        return;
    if (w <= 0 || h <= 0)
        return;
    if (channels != 1 && channels != 3 && channels != 4)
        return;

    dataset_image.pixels = pixels;
    dataset_image.prompt = label;
    dataset_label = label;
    dataset_bbox_supervision_ = bbox_supervision;
    dataset_boxes_ = boxes;
    dataset_image.w = w;
    dataset_image.h = h;
    dataset_image.channels = channels;
    dataset_image.display_size = 200;
    createImageTexture(dataset_image, w, h, channels, 200);
    has_dataset_image = true;
}

void Visualizer::setDatasetText(const std::string &raw_text, const std::string &tags,
                                const std::string &tokenized, const std::string &encoded) {
    if (!enabled)
        return;
    std::string *current[] = {&dataset_text_raw, &dataset_text_tags, &dataset_text_tokens,
                              &dataset_text_encoded};
    const std::string *incoming[] = {&raw_text, &tags, &tokenized, &encoded};
    for (size_t i = 0; i < static_cast<size_t>(DatasetTextSection::Count); ++i) {
        if (*current[i] == *incoming[i])
            continue;
        *current[i] = *incoming[i];
        dataset_text_layouts_[i].width = -1.f;
        dataset_text_scroll_y_[i] = 0.f;
    }
    has_dataset_text = (!dataset_text_raw.empty() || !dataset_text_tags.empty() ||
                        !dataset_text_tokens.empty() || !dataset_text_encoded.empty());
}

void Visualizer::setProjectionImage(const std::vector<uint8_t> &pixels, int w, int h, int channels,
                                    const std::string &label) {
    if (!enabled)
        return;
    if (w <= 0 || h <= 0)
        return;
    if (channels != 1 && channels != 3 && channels != 4)
        return;

    projection_image.pixels = pixels;
    projection_image.prompt = label;
    projection_label = label;
    projection_image.w = w;
    projection_image.h = h;
    projection_image.channels = channels;
    projection_image.display_size = 200;
    createImageTexture(projection_image, w, h, channels, 200);
    has_projection_image = true;

    projection_thumb_.pixels = pixels;
    projection_thumb_.prompt = label;
    projection_thumb_.w = w;
    projection_thumb_.h = h;
    projection_thumb_.channels = channels;
    projection_thumb_.display_size = 120;
    createImageTexture(projection_thumb_, w, h, channels, 120);
    has_projection_thumb_ = true;
}

void Visualizer::setUnderstandingImage(const std::vector<uint8_t> &pixels, int w, int h,
                                       int channels, const std::string &label) {
    if (!enabled)
        return;
    if (w <= 0 || h <= 0)
        return;
    if (channels != 1 && channels != 3 && channels != 4)
        return;

    understanding_image.pixels = pixels;
    understanding_image.prompt = label;
    understanding_label = label;
    understanding_image.w = w;
    understanding_image.h = h;
    understanding_image.channels = channels;
    understanding_image.display_size = 200;
    createImageTexture(understanding_image, w, h, channels, 200);
    has_understanding_image = true;
}

void Visualizer::setDetections(const std::vector<Detection> &detections, DetectionTarget target) {
    detections_ = detections;
    detection_target_ = target;
}

void Visualizer::setDetectionOverlayEnabled(bool enabled) { show_detection_overlay_ = enabled; }

void Visualizer::setDetectionScoreThreshold(float threshold) {
    detection_score_threshold_ = std::clamp(threshold, 0.0f, 1.0f);
}

void Visualizer::setLayerBlockImages(const std::vector<BlockFrame> &frames) {
    if (!enabled)
        return;
    if (&frames != &last_block_frames_)
        last_block_frames_ = frames;

    layer_block_images.clear();
    layer_block_labels.clear();
    has_layer_blocks = false;

    if (frames.empty()) {
        has_projection_image = has_projection_thumb_ = has_understanding_image = false;
        return;
    }
    const BlockFrame *embedding = nullptr;
    const BlockFrame *context = nullptr;
    for (const auto &frame : frames) {
        const std::string name = lowercase_ascii(frame.label);
        if (name.find("token_embedding") != std::string::npos ||
            name.find("conditioning/tokens") != std::string::npos)
            embedding = &frame;
        if (name.find("lumen/text/") != std::string::npos ||
            name.find("conditioning/text") != std::string::npos)
            context = &frame;
    }
    if (embedding)
        setProjectionImage(embedding->pixels, embedding->w, embedding->h, embedding->channels,
                           embedding->label);
    if (context)
        setUnderstandingImage(context->pixels, context->w, context->h, context->channels,
                              context->label);

    // L'entraînement publie généralement la sortie du modèle comme viz tap et non
    // via addGeneratedImage(). Promouvoir le dernier tap [ST] image-compatible
    // vers le panneau Sortie, sans utiliser les vecteurs de packing finaux.
    const bool explicit_lumen_output =
        std::any_of(frames.begin(), frames.end(), [](const BlockFrame &frame) {
            return Mimir::Viz::isLumenModelOutput(frame.label);
        });
    for (auto it = frames.rbegin(); it != frames.rend(); ++it) {
        const BlockFrame &frame = *it;
        if (explicit_lumen_output && !Mimir::Viz::isLumenModelOutput(frame.label))
            continue;
        if (frame.w <= 0 || frame.h <= 0 || frame.pixels.empty())
            continue;
        const ParsedVizLabel parsed = parse_viz_label(frame.label);
        if (display_tip_tag(parsed) != "ST")
            continue;

        const std::string source =
            lowercase_ascii(parsed.path + " " + parsed.layer_path + " " + parsed.extra);
        if (source.find("out_concat") != std::string::npos ||
            source.find("out_pack") != std::string::npos) {
            continue;
        }

        const std::vector<uint8_t> &output_pixels =
            frame.pixels_real.empty() ? frame.pixels : frame.pixels_real;
        const int channels =
            infer_channels_from_buffer_size(output_pixels, frame.w, frame.h, frame.channels);
        if (channels != 1 && channels != 3 && channels != 4)
            continue;

        output_image_.pixels = output_pixels;
        output_image_.prompt = frame.label;
        output_image_.w = frame.w;
        output_image_.h = frame.h;
        output_image_.channels = channels;
        output_image_.display_size = 200;
        createImageTexture(output_image_, frame.w, frame.h, channels, 200);

        output_thumb_.pixels = output_pixels;
        output_thumb_.prompt = frame.label;
        output_thumb_.w = frame.w;
        output_thumb_.h = frame.h;
        output_thumb_.channels = channels;
        output_thumb_.display_size = 120;
        createImageTexture(output_thumb_, frame.w, frame.h, channels, 120);
        has_output_thumb_ = true;
        output_thumb_label_ = frame.label;
        break;
    }

    layer_block_images.reserve(frames.size());
    layer_block_labels.reserve(frames.size());

    for (const auto &f : frames) {
        if (f.w <= 0 || f.h <= 0)
            continue;
        if (f.pixels.empty())
            continue;

        // Inference robuste des canaux pour éviter les textures décalées
        // quand les métadonnées (channels) ne collent pas au buffer.
        const int heat_channels = infer_channels_from_buffer_size(f.pixels, f.w, f.h, f.channels);
        const int real_channels =
            f.pixels_real.empty() ? 0 : infer_channels_from_buffer_size(f.pixels_real, f.w, f.h, 1);
        if (heat_channels != 1 && heat_channels != 3 && heat_channels != 4)
            continue;

        const auto p = parse_viz_label(f.label);

        // PS (user): ne pas afficher les blocs d'activation.
        const bool exhaustive_model_layer =
            !p.model.empty() && p.tag == "L" && f.label.find("/blocks/") != std::string::npos;
        if (hidden_block_tip(p, hide_activation_blocks, hide_normalisation_blocks))
            continue;

        // PS (user): ne pas afficher la validation dans Blocks/Layers.
        // Best-effort: tag heuristique + substring explicite.
        if (p.tag == "VAL" || f.label.find("/validation") != std::string::npos ||
            f.label.find("/val/") != std::string::npos) {
            continue;
        }

        // Le vecteur packé final (ex: recon||mu||logvar) n'est pas un tip image utile.
        // L'afficher comme pseudo-image carrée produit un bruit trompeur dans Outputs.
        if (!exhaustive_model_layer && f.label.find("/vec") != std::string::npos &&
            (p.layer_path.find("out_concat") != std::string::npos ||
             p.layer_path.find("out_pack") != std::string::npos)) {
            continue;
        }

        // Les concat de packing final (ex: recon||z||logvar) ne sont pas des images
        // stables à afficher: elles provoquent des artefacts visuels (répétitions/décalage).
        if (!exhaustive_model_layer && (p.layer_path.find("out_concat") != std::string::npos ||
                                        p.layer_path.find("out_pack") != std::string::npos)) {
            continue;
        }

        ImageData img;
        img.prompt = f.label;
        img.w = f.w;
        img.h = f.h;
        img.display_size = 120;

        if (!heatmap_mode_ && !f.pixels_real.empty()) {
            // Mode réel: respecter les canaux réellement présents dans pixels_real
            // (certaines sources peuvent fournir du RGB/RGBA et pas uniquement du 1 canal).
            if (real_channels == 1 || real_channels == 3 || real_channels == 4) {
                img.pixels = f.pixels_real;
                img.channels = real_channels;
                img.pixels_alt = f.pixels;
                img.channels_alt = heat_channels;
            } else {
                // Buffer real invalide/incomplet: fallback heatmap pour éviter les artefacts.
                img.pixels = f.pixels;
                img.channels = heat_channels;
                img.pixels_alt = f.pixels_real;
                img.channels_alt = (real_channels == 1 || real_channels == 3 || real_channels == 4)
                                       ? real_channels
                                       : 1;
            }
        } else {
            // Mode heatmap (par défaut) ou pas de version naturelle
            img.pixels = f.pixels;
            img.channels = heat_channels;
            img.pixels_alt = f.pixels_real;
            img.channels_alt = (real_channels == 1 || real_channels == 3 || real_channels == 4)
                                   ? real_channels
                                   : 1;

            const bool identity_layer = LayerRegistry::normalize_type(p.layer_type) == "Identity";
            if (heatmap_mode_ && !identity_layer) {
                const std::vector<uint8_t> source = img.pixels;
                const int source_channels = img.channels;
                const size_t pixel_count = source.size() / static_cast<size_t>(source_channels);
                std::vector<uint8_t> gray(pixel_count);
                if (source_channels == 1) {
                    gray = source;
                    img.pixels_alt = source;
                    img.channels_alt = 1;
                } else {
                    for (size_t i = 0; i < pixel_count; ++i) {
                        const size_t offset = i * static_cast<size_t>(source_channels);
                        const unsigned r = source[offset], g = source[offset + 1],
                                       b = source[offset + 2];
                        gray[i] = static_cast<uint8_t>((77u * r + 150u * g + 29u * b) >> 8);
                    }
                    if (f.pixels_real.empty()) {
                        img.pixels_alt = source;
                        img.channels_alt = source_channels;
                    }
                }
                img.pixels = colorize_gray_heatmap_rgb(gray, static_cast<int>(heatmap_palette_));
                img.channels = 3;
            }
        }

        // Même les tenseurs scalaires utilisent un buffer RGB en mode réel.
        // Répéter un canal ne prétend pas inventer une couleur absente du tenseur.
        if (!heatmap_mode_ && img.channels == 1) {
            std::vector<uint8_t> rgb(img.pixels.size() * 3);
            for (size_t i = 0; i < img.pixels.size(); ++i)
                rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = img.pixels[i];
            img.pixels = std::move(rgb);
            img.channels = 3;
        }
        createLayerBlockTexture(img, f.label);
        layer_block_images.push_back(std::move(img));
        layer_block_labels.push_back(f.label);
    }

    has_layer_blocks = !layer_block_images.empty();
}

void Visualizer::rebuildLayerBlockTextures() {
    for (size_t i = 0; i < layer_block_images.size(); ++i) {
        const std::string label =
            (i < layer_block_labels.size()) ? layer_block_labels[i] : std::string();
        createLayerBlockTexture(layer_block_images[i], label);
    }
}

void Visualizer::createLayerBlockTexture(ImageData &img, const std::string &label) {
    if (img.w <= 0 || img.h <= 0 || img.display_size <= 0)
        return;
    if (img.channels != 1 && img.channels != 3 && img.channels != 4)
        return;
    if (img.pixels.empty())
        return;

    const ParsedVizLabel p = parse_viz_label(label);
    const bool smooth_preview =
        smooth_layer_block_previews_ && is_layer_block_preview_smoothing_candidate(p, img.channels);

    if (!smooth_preview) {
        createImageTexture(img, img.w, img.h, img.channels, img.display_size);
        return;
    }

    ImageData tmp = img;
    tmp.pixels = smooth_preview_pixels(img.pixels, img.w, img.h, img.channels);
    createImageTexture(tmp, tmp.w, tmp.h, tmp.channels, tmp.display_size);
    img.texture = std::move(tmp.texture);
    img.sprite = tmp.sprite;
    img.sprite.setTexture(img.texture, true);
}

void Visualizer::updateMetrics(int epoch, int batch, float loss, float lr, float mse, float kl,
                               float wass, float ent, float mom, float spat, float temp,
                               float timestep, int total_epochs, int total_batches, float avg_loss,
                               int batch_time_ms, size_t memory_mb, double allocator_memory_mb,
                               float bps, size_t params, float grad_norm, float grad_max,
                               int opt_type, int opt_step, float opt_beta1, float opt_beta2,
                               float opt_eps, float opt_weight_decay, bool val_has, bool val_ok,
                               int val_step, int val_items, float val_recon, float val_kl,
                               float val_align, const std::string &recon_loss_type,
                               bool val_in_progress, int val_done, int val_total,
                               float kl_beta_effective, const std::string &val_feedback,
                               const DetectionMetrics *detection_metrics) {
    current_epoch = epoch;
    current_total_epochs = total_epochs;
    current_batch = batch;
    current_total_batches = total_batches;
    current_loss = loss;
    current_avg_loss = avg_loss;
    current_lr = lr;
    current_mse = mse;
    current_recon_loss_type = recon_loss_type;
    current_kl = kl;
    current_wass = wass;
    current_ent = ent;
    current_mom = mom;
    current_spat = spat;
    current_temp = temp;
    current_timestep = timestep;
    current_batch_time_ms = batch_time_ms;
    current_memory_mb = memory_mb;
    current_allocator_memory_mb = allocator_memory_mb;
    current_bps = bps;
    current_params = params;
    current_grad_norm = grad_norm;
    if (auto config = std::atomic_load(&runtime_config_))
        current_gradient_diagnostics_ = config->gradient_diagnostics.snapshot();
    current_grad_max = grad_max;
    current_opt_type = opt_type;
    current_opt_step = opt_step;
    current_opt_beta1 = opt_beta1;
    current_opt_beta2 = opt_beta2;
    current_opt_eps = opt_eps;
    current_opt_weight_decay = opt_weight_decay;

    current_kl_beta_effective = kl_beta_effective;

    current_val_has = val_has;
    current_val_ok = val_ok;
    current_val_in_progress = val_in_progress;
    current_val_step = val_step;
    current_val_items = val_items;
    current_val_done = std::max(0, val_done);
    current_val_total = std::max(0, val_total);
    current_val_recon = val_recon;
    current_val_kl = val_kl;
    current_val_align = val_align;
    current_val_feedback =
        val_in_progress ? std::string() : Mimir::Viz::normalizeValidationFeedback(val_feedback);
    const auto feedback_display = Mimir::Viz::validationFeedbackDisplay(
        val_in_progress, val_has, val_ok, current_val_feedback);
    showValidationFeedback(static_cast<ValidationFeedbackIcon>(feedback_display.icon));
    current_detection_metrics_ = detection_metrics ? *detection_metrics : DetectionMetrics{};

    if (!has_loss_stats_) {
        has_loss_stats_ = true;
        loss_min_ = loss;
        loss_max_ = loss;
    } else {
        loss_min_ = std::min(loss_min_, loss);
        loss_max_ = std::max(loss_max_, loss);
    }

    // Créer un record complet avec toutes les métriques
    LossRecord record;
    record.step = full_loss_history.size();
    record.epoch = epoch;
    record.total_epochs = total_epochs;
    record.batch = batch;
    record.total_batches = total_batches;
    record.loss = loss;
    record.avg_loss = avg_loss;
    record.lr = lr;
    record.batch_time_ms = batch_time_ms;
    record.bps = bps;
    record.memory_mb = memory_mb;
    record.allocator_memory_mb = allocator_memory_mb;
    record.params = params;
    record.mse = mse;
    record.kl_divergence = kl;
    record.kl_beta_effective = kl_beta_effective;
    record.wasserstein = wass;
    record.entropy_diff = ent;
    record.moment_mismatch = mom;
    record.spatial_coherence = spat;
    record.temporal_consistency = temp;
    record.timestep = timestep;
    record.grad_norm = grad_norm;
    record.grad_max = grad_max;
    record.opt_type = opt_type;
    record.opt_step = opt_step;
    record.opt_beta1 = opt_beta1;
    record.opt_beta2 = opt_beta2;
    record.opt_eps = opt_eps;
    record.opt_weight_decay = opt_weight_decay;
    // Métriques de validation : renseignées à la fin de chaque validation.
    // val_recon = loss primaire (img-space MSE pour DDPM, recon loss pour VAE).
    // val_kl    = second indicateur (eps-space MSE pour DDPM, KL pour VAE).
    // val_* reste affiché après la validation. Ne sérialiser toutefois qu'une
    // seule ligne par step de validation, pas une copie à chaque tick train.
    const bool new_validation =
        val_has && !val_in_progress && val_step >= 0 && val_step != last_recorded_validation_step_;
    record.is_val = new_validation;
    record.val_loss = new_validation ? val_recon : 0.f;
    record.val_mse = new_validation ? val_kl : 0.f;
    record.val_step_id = new_validation ? val_step : -1;
    record.val_feedback = new_validation ? current_val_feedback : std::string();
    if (new_validation)
        last_recorded_validation_step_ = val_step;
    full_loss_history.push_back(record);

    // Flush CSV throttle: eviter une ecriture disque a chaque metric tick.
    pending_loss_log_flush_ = true;
    const uint64_t now_ms = steady_now_ms();
    if (loss_log_enabled_ && !loss_log_file.empty() &&
        (last_loss_log_flush_ms_ == 0 || (now_ms - last_loss_log_flush_ms_) >= 1000)) {
        saveLossHistory(loss_log_file);
        last_loss_log_flush_ms_ = now_ms;
        pending_loss_log_flush_ = false;
    }
}

void Visualizer::setModelMetricText(const std::map<std::string, std::string> &text) {
    current_model_metric_text_ = text;
}

void Visualizer::setModelMetrics(const std::map<std::string, double> &metrics) {
    current_model_metrics_ = metrics;
}

void Visualizer::setMetricsHistory(const std::vector<MetricsRecord> &records, size_t offset) {
    offset = std::min(offset, full_loss_history.size());
    full_loss_history.resize(offset); // Remove updateMetrics' provisional UI record.
    full_loss_history.insert(full_loss_history.end(), records.begin(), records.end());
    if (offset == 0)
        has_loss_stats_ = false;
    for (const auto &record : records) {
        if (!has_loss_stats_) {
            loss_min_ = loss_max_ = record.loss;
            has_loss_stats_ = true;
        } else {
            loss_min_ = std::min(loss_min_, record.loss);
            loss_max_ = std::max(loss_max_, record.loss);
        }
        if (record.is_val)
            last_recorded_validation_step_ = record.val_step_id;
    }
    loss_history.clear();
    const size_t visible =
        std::min(full_loss_history.size(), static_cast<size_t>(graph_history_size));
    for (size_t i = full_loss_history.size() - visible; i < full_loss_history.size(); ++i)
        loss_history.push_back(full_loss_history[i].loss);
}

void Visualizer::addLossPoint(float loss) {
    loss_history.push_back(loss);
    if (loss_history.size() > static_cast<size_t>(graph_history_size)) {
        loss_history.pop_front();
    }

    // NE PAS ajouter à full_loss_history ici - c'est déjà fait par updateMetrics()
    // Cette fonction ne fait que mettre à jour le graphique visuel
}

void Visualizer::clearImages() {
    generated_texts_.clear();
    generated_images.clear();
    validation_image_count_ = 0;
    detections_.clear();
    has_output_thumb_ = false;
    output_image_.pixels.clear();
    output_thumb_.pixels.clear();
    output_thumb_label_.clear();
}

void Visualizer::setEnabled(bool en) { enabled = en; }

bool Visualizer::isEnabled() const { return enabled; }

// Méthodes privées de rendu

void Visualizer::renderBackground() {
    // Grille de fond subtile
    vizgfx::RectangleShape line(vizgfx::Vector2f(1, window_height));
    line.setFillColor(vizgfx::Color(40, 40, 45, 100));

    for (int x = 0; x < window_width; x += 50) {
        line.setPosition(vizgfx::Vector2f(x, 0));
        window->draw(line);
    }

    line.setSize(vizgfx::Vector2f(window_width, 1));
    for (int y = 0; y < window_height; y += 50) {
        line.setPosition(vizgfx::Vector2f(0, y));
        window->draw(line);
    }

    // Splash logo au lancement
    if (logo_loaded_) {
        const float t = logo_clock_.getElapsedTime().asSeconds();
        if (t >= 0.0f && t < logo_splash_seconds_) {
            const auto lb = logo_sprite_.getLocalBounds();
            const float iw = std::max(1.0f, lb.size.x);
            const float ih = std::max(1.0f, lb.size.y);
            const float desired =
                std::min<float>(std::min<float>(window_width, window_height) * 0.35f, 320.0f);
            const float scale = desired / std::max(iw, ih);
            logo_sprite_.setScale(vizgfx::Vector2f(scale, scale));
            logo_sprite_.setOrigin(
                vizgfx::Vector2f(lb.position.x + iw * 0.5f, lb.position.y + ih * 0.5f));
            logo_sprite_.setPosition(vizgfx::Vector2f(window_width * 0.5f, window_height * 0.5f));
            window->draw(logo_sprite_);
        }
    }
}

void Visualizer::renderContextImages() {
    // Affiche (si disponibles) l'image du dataset + la projection associée.
    const auto area = panelContentRect(PanelId::Context);
    const int img_display_size = workbenchPreviewSize(area);
    const int margin = 16;
    const int start_x = static_cast<int>(area.position.x);
    const int label_h = 20;
    const int item_count = static_cast<int>(has_dataset_image) +
                           static_cast<int>(has_projection_image) +
                           static_cast<int>(has_understanding_image);
    const int cols =
        std::max(1, static_cast<int>((area.size.x + margin) / (img_display_size + margin)));
    const int rows = item_count > 0 ? (item_count + cols - 1) / cols : 0;
    setPanelContentHeight(PanelId::Context,
                          static_cast<float>(rows * (img_display_size + label_h + margin)));
    const int start_y =
        static_cast<int>(area.position.y - panel_scroll_y_[static_cast<size_t>(PanelId::Context)]);

    // Clip au contenu du panneau (overflow: clip)
    const vizgfx::View old_view = window->getView();
    struct ViewGuard {
        VizWindow *w;
        vizgfx::View v;
        ~ViewGuard() {
            if (w)
                w->setView(v);
        }
    } guard{window.get(), old_view};
    {
        const float ww = static_cast<float>(std::max(1, window_width));
        const float hh = static_cast<float>(std::max(1, window_height));

        const float left = std::clamp(area.position.x, 0.0f, ww);
        const float top = std::clamp(area.position.y, 0.0f, hh);
        const float right = std::clamp(area.position.x + area.size.x, 0.0f, ww);
        const float bottom = std::clamp(area.position.y + area.size.y, 0.0f, hh);
        const float w = std::max(0.0f, right - left);
        const float h = std::max(0.0f, bottom - top);

        if (w > 0.0f && h > 0.0f) {
            vizgfx::View v(make_rect(left, top, w, h));
            v.setViewport(make_rect(left / ww, top / hh, w / ww, h / hh));
            window->setView(v);
        }
    }

    auto toSfUtf8 = [](const std::string &s) -> vizgfx::String {
        return vizgfx::String::fromUtf8(s.begin(), s.end());
    };

    auto drawPanel = [&](int x, int y, ImageData &img, const std::string &label_text,
                         vizgfx::Color outline) -> vizgfx::FloatRect {
        // Cadre
        vizgfx::RectangleShape frame(vizgfx::Vector2f(img_display_size + 4, img_display_size + 4));
        frame.setPosition(vizgfx::Vector2f(x - 2, y - 2));
        frame.setFillColor(vizgfx::Color::Transparent);
        frame.setOutlineColor(outline);
        frame.setOutlineThickness(2);
        window->draw(frame);

        const vizgfx::FloatRect frame_rect = make_rect(
            static_cast<float>(x - 2), static_cast<float>(y - 2),
            static_cast<float>(img_display_size + 4), static_cast<float>(img_display_size + 4));

        // Image
        position_sprite_centered_in_box(img.sprite, static_cast<float>(x), static_cast<float>(y),
                                        static_cast<float>(img_display_size));
        window->draw(img.sprite);
        if (&img == &dataset_image) {
            renderDetectionOverlay(img, static_cast<float>(x), static_cast<float>(y),
                                   static_cast<float>(img_display_size), DetectionTarget::Dataset);
            mimir::viz::drawDatasetBBoxBadge(*window, static_cast<float>(x), static_cast<float>(y),
                                             static_cast<float>(img_display_size),
                                             dataset_bbox_supervision_);
        }

        // Label bar
        vizgfx::RectangleShape label(vizgfx::Vector2f(img_display_size, label_h));
        label.setPosition(
            vizgfx::Vector2f(static_cast<float>(x), static_cast<float>(y + img_display_size + 5)));
        label.setFillColor(vizgfx::Color(50, 50, 60, 200));
        window->draw(label);

        if (font_loaded) {
            vizgfx::Text t(font);
            t.setFont(font);
            t.setCharacterSize(14);
            t.setFillColor(vizgfx::Color(230, 230, 235));
            t.setPosition(vizgfx::Vector2f(static_cast<float>(x + 6),
                                           static_cast<float>(y + img_display_size + 3)));
            t.setString(toSfUtf8(label_text));
            window->draw(t);
        }

        return frame_rect;
    };

    auto apply_arch_hint = [&](ParsedVizLabel &p) {
        if (!architecture_loaded)
            return;
        if (!p.path.empty()) {
            if (arch_tensor_sinks.find(p.path) != arch_tensor_sinks.end()) {
                p.tag = "OUT";
                p.headline = "Sortie";
                p.short_text = p.path;
            } else if (arch_layer_names.find(p.path) != arch_layer_names.end()) {
                p.tag = "L";
                p.headline = "Layer";
                // enlever le préfixe modèle
                if (!p.model.empty() && p.path.rfind(p.model + "/", 0) == 0) {
                    p.short_text = p.path.substr(p.model.size() + 1);
                } else {
                    p.short_text = p.path;
                }
            } else if (arch_tensor_outputs.find(p.path) != arch_tensor_outputs.end()) {
                p.tag = "T";
                p.headline = "Tensor";
                p.short_text = p.path;
            }
        }
    };

    int x = start_x;
    int y = start_y;
    auto advance = [&]() {
        x += img_display_size + margin;
        if (x + img_display_size > static_cast<int>(area.position.x + area.size.x)) {
            x = start_x;
            y += img_display_size + label_h + margin;
        }
    };

    if (has_dataset_image) {
        auto p = parse_viz_label(dataset_label.empty() ? std::string("dataset") : dataset_label);
        apply_arch_hint(p);
        p.tag = "DS";
        const std::string display_tag = display_tip_tag(p);
        last_dataset_rect_ =
            drawPanel(x, y, dataset_image, clamp_text_end(format_tip_display_label(p), 44),
                      color_for_tag(display_tag));
        advance();
    }
    if (has_projection_image) {
        auto p = parse_viz_label(projection_label.empty() ? std::string("projection")
                                                          : projection_label);
        apply_arch_hint(p);
        const std::string display_tag = display_tip_tag(p);
        last_projection_rect_ =
            drawPanel(x, y, projection_image, clamp_text_end(format_tip_display_label(p), 44),
                      color_for_tag(display_tag));
        advance();
    }
    if (has_understanding_image) {
        auto p = parse_viz_label(understanding_label.empty() ? std::string("understanding")
                                                             : understanding_label);
        apply_arch_hint(p);
        const std::string display_tag = display_tip_tag(p);
        last_understanding_rect_ =
            drawPanel(x, y, understanding_image, clamp_text_end(format_tip_display_label(p), 44),
                      color_for_tag(display_tag));
    }
}

void Visualizer::renderOutputImage() {
    const auto area = panelContentRect(PanelId::Output);
    const int image_size = workbenchPreviewSize(area);
    const int label_height = 20;
    const int margin = 16;
    const float content_height =
        has_output_thumb_ ? static_cast<float>(image_size + label_height + margin) : 0.0f;
    setPanelContentHeight(PanelId::Output, content_height);
    if (!has_output_thumb_ || output_thumb_.pixels.empty())
        return;

    const float x = area.position.x;
    const float y = area.position.y - panel_scroll_y_[static_cast<size_t>(PanelId::Output)];
    const vizgfx::View old_view = window->getView();
    {
        const float window_w = static_cast<float>(std::max(1, window_width));
        const float window_h = static_cast<float>(std::max(1, window_height));
        const float left = std::clamp(area.position.x, 0.0f, window_w);
        const float top = std::clamp(area.position.y, 0.0f, window_h);
        const float right = std::clamp(area.position.x + area.size.x, 0.0f, window_w);
        const float bottom = std::clamp(area.position.y + area.size.y, 0.0f, window_h);
        const float width = std::max(0.0f, right - left);
        const float height = std::max(0.0f, bottom - top);
        if (width > 0.0f && height > 0.0f) {
            vizgfx::View view(make_rect(left, top, width, height));
            view.setViewport(
                make_rect(left / window_w, top / window_h, width / window_w, height / window_h));
            window->setView(view);
        }
    }

    vizgfx::RectangleShape frame(vizgfx::Vector2f(image_size + 4.0f, image_size + 4.0f));
    frame.setPosition(vizgfx::Vector2f(x - 2.0f, y - 2.0f));
    frame.setFillColor(vizgfx::Color::Transparent);
    frame.setOutlineColor(panelAccent(PanelId::Output));
    frame.setOutlineThickness(2.0f);
    window->draw(frame);
    last_output_rect_ = make_rect(x - 2.0f, y - 2.0f, image_size + 4.0f, image_size + 4.0f);

    position_sprite_centered_in_box(output_image_.sprite, x, y, static_cast<float>(image_size));
    window->draw(output_image_.sprite);
    renderDetectionOverlay(output_image_, x, y, static_cast<float>(image_size),
                           DetectionTarget::Output);

    vizgfx::RectangleShape label(
        vizgfx::Vector2f(static_cast<float>(image_size), static_cast<float>(label_height)));
    label.setPosition(vizgfx::Vector2f(x, y + image_size + 5.0f));
    label.setFillColor(vizgfx::Color(50, 50, 60, 200));
    window->draw(label);

    if (font_loaded) {
        const ParsedVizLabel parsed = parse_viz_label(
            output_thumb_label_.empty() ? std::string("mimir/output") : output_thumb_label_);
        const std::string text = clamp_text_end(format_tip_display_label(parsed), 28);
        vizgfx::Text title(font);
        title.setCharacterSize(14);
        title.setFillColor(vizgfx::Color(230, 230, 235));
        title.setPosition(vizgfx::Vector2f(x + 6.0f, y + image_size + 3.0f));
        title.setString(vizgfx::String::fromUtf8(text.begin(), text.end()));
        window->draw(title);
    }

    window->setView(old_view);
}

void Visualizer::renderDetectionOverlay(const ImageData &image, float x, float y, float box_size,
                                        DetectionTarget rendered_target) {
    if (!show_detection_overlay_ || detections_.empty() || image.w <= 0 || image.h <= 0)
        return;
    if (detection_target_ != DetectionTarget::Both && detection_target_ != rendered_target)
        return;

    const float scale =
        std::min(box_size / static_cast<float>(image.w), box_size / static_cast<float>(image.h));
    const float draw_w = static_cast<float>(image.w) * scale;
    const float draw_h = static_cast<float>(image.h) * scale;
    const float image_x = x + (box_size - draw_w) * 0.5f;
    const float image_y = y + (box_size - draw_h) * 0.5f;
    static const std::array<vizgfx::Color, 6> colors = {
        vizgfx::Color(72, 220, 145),  vizgfx::Color(255, 190, 70),  vizgfx::Color(90, 190, 255),
        vizgfx::Color(245, 105, 130), vizgfx::Color(190, 125, 255), vizgfx::Color(235, 235, 90)};

    for (const Detection &detection : detections_) {
        if (detection.score >= 0.0f && detection.score < detection_score_threshold_)
            continue;
        const size_t color_index =
            detection.class_id >= 0 ? static_cast<size_t>(detection.class_id) % colors.size() : 0;
        const vizgfx::Color color = detection.score >= 0.0f
                                        ? detection_heatmap_color(detection.score)
                                        : colors[color_index];
        const float left = image_x + detection.x1 * draw_w;
        const float top = image_y + detection.y1 * draw_h;
        const float width = (detection.x2 - detection.x1) * draw_w;
        const float height = (detection.y2 - detection.y1) * draw_h;
        vizgfx::RectangleShape outline(vizgfx::Vector2f(width, height));
        outline.setPosition(vizgfx::Vector2f(left, top));
        outline.setFillColor(vizgfx::Color::Transparent);
        outline.setOutlineColor(color);
        outline.setOutlineThickness(2.0f);
        window->draw(outline);

        if (!font_loaded)
            continue;
        std::string text = detection.label;
        if (text.empty() && detection.class_id >= 0)
            text = "class " + std::to_string(detection.class_id);
        if (detection.score >= 0.0f) {
            if (!text.empty())
                text += " ";
            text += std::to_string(static_cast<int>(std::lround(detection.score * 100.0f))) + "%";
        }
        if (text.empty())
            continue;
        const float label_w =
            std::min(draw_w, std::max(54.0f, 8.0f * static_cast<float>(text.size()) + 14.0f));
        const float label_h = 22.0f;
        const float label_x = std::clamp(left, image_x, image_x + draw_w - label_w);
        const float label_y = std::max(image_y, top - label_h);
        vizgfx::RectangleShape label_bg(vizgfx::Vector2f(label_w, label_h));
        label_bg.setPosition(vizgfx::Vector2f(label_x, label_y));
        label_bg.setFillColor(vizgfx::Color(12, 14, 18, 238));
        label_bg.setOutlineColor(color);
        label_bg.setOutlineThickness(2.0f);
        window->draw(label_bg);
        vizgfx::Text label(font);
        label.setCharacterSize(13);
        label.setStyle(vizgfx::Text::Bold);
        label.setFillColor(vizgfx::Color(248, 248, 250));
        label.setPosition(vizgfx::Vector2f(label_x + 6.0f, label_y));
        const std::string clipped =
            clamp_text_end(text, static_cast<size_t>(std::max(1.0f, (label_w - 12.0f) / 8.0f)));
        label.setString(vizgfx::String::fromUtf8(clipped.begin(), clipped.end()));
        window->draw(label);
    }
}

void Visualizer::renderLayerBlocks() {
    const bool has_blocks = (has_layer_blocks && !layer_block_images.empty());

    const int blocks_count = has_blocks ? static_cast<int>(layer_block_images.size()) : 0;
    if (blocks_count <= 0)
        return;

    last_block_rects_.clear();

    const int thumb = 120;
    const int margin = 14;
    const auto area = panelContentRect(PanelId::Blocks);
    const int start_x = static_cast<int>(area.position.x);
    const int start_y = static_cast<int>(area.position.y);

    const int label_h = 18;
    const int section_h = 22;
    const int section_gap = 8;
    const int max_cols = std::max(1, static_cast<int>(area.size.x) / (thumb + margin));
    const int cell_h = thumb + label_h + margin;

    // Focus rectangles doivent correspondre aux vrais blocks (index = layer_block_images idx).
    last_block_rects_.assign(static_cast<size_t>(std::max(0, blocks_count)),
                             make_rect(0.f, 0.f, 0.f, 0.f));

    // Clip au contenu du panneau (évite de dessiner en dehors de la zone visible pendant le scroll)
    const vizgfx::View old_view = window->getView();
    {
        const float ww = static_cast<float>(std::max(1, window_width));
        const float hh = static_cast<float>(std::max(1, window_height));

        // Clamp à la partie visible dans la fenêtre (le panneau peut être resizé hors écran)
        const float left = std::clamp(area.position.x, 0.0f, ww);
        const float top = std::clamp(area.position.y, 0.0f, hh);
        const float right = std::clamp(area.position.x + area.size.x, 0.0f, ww);
        const float bottom = std::clamp(area.position.y + area.size.y, 0.0f, hh);
        const float w = std::max(0.0f, right - left);
        const float h = std::max(0.0f, bottom - top);

        if (w > 0.0f && h > 0.0f) {
            vizgfx::View v(make_rect(left, top, w, h));
            v.setViewport(make_rect(left / ww, top / hh, w / ww, h / hh));
            window->setView(v);
        }
    }

    auto apply_arch_hint = [&](ParsedVizLabel &p) {
        if (!architecture_loaded)
            return;
        if (!p.path.empty()) {
            if (arch_tensor_sinks.find(p.path) != arch_tensor_sinks.end()) {
                p.tag = "OUT";
                p.headline = "Sortie";
                p.short_text = p.path;
            } else if (arch_layer_names.find(p.path) != arch_layer_names.end()) {
                p.tag = "L";
                p.headline = "Layer";
                // Enlever le préfixe "model/" si présent (plus lisible en vignette)
                if (!p.model.empty() && p.path.rfind(p.model + "/", 0) == 0) {
                    p.short_text = p.path.substr(p.model.size() + 1);
                } else {
                    p.short_text = p.path;
                }
            } else if (arch_tensor_outputs.find(p.path) != arch_tensor_outputs.end()) {
                p.tag = "T";
                p.headline = "Tensor";
                p.short_text = p.path;
            }
        }
    };

    struct BlockPanelEntry {
        bool is_header = false;
        int block_index = -1;
        ImageData *img = nullptr;
        ParsedVizLabel parsed;
        std::string section;
    };

    auto starts_with = [](const std::string &s, const std::string &prefix) {
        return s.rfind(prefix, 0) == 0;
    };

    auto section_color = [&](const std::string &section) -> vizgfx::Color {
        if (section == "Inputs")
            return vizgfx::Color(110, 145, 205, 210);
        if (section == "Text / Cond")
            return vizgfx::Color(122, 188, 142, 210);
        if (section == "UNet")
            return vizgfx::Color(104, 164, 216, 210);
        if (section == "VAE")
            return vizgfx::Color(214, 126, 166, 210);
        if (section == "VAE / Encoder")
            return vizgfx::Color(112, 174, 212, 210);
        if (section == "VAE / Latent")
            return vizgfx::Color(214, 106, 172, 210);
        if (section == "VAE / Decoder")
            return vizgfx::Color(233, 152, 92, 210);
        if (section == "Diffusion")
            return vizgfx::Color(146, 136, 222, 210);
        if (section == "Reconstruction")
            return vizgfx::Color(226, 162, 106, 210);
        if (section == "Validation")
            return vizgfx::Color(115, 194, 204, 210);
        if (section == "ConditioningEncoder")
            return vizgfx::Color(96, 168, 214, 210);
        if (section == "Down Blocks")
            return vizgfx::Color(88, 176, 198, 210);
        if (section == "Bottleneck")
            return vizgfx::Color(160, 118, 220, 210);
        if (section == "Backbone")
            return vizgfx::Color(132, 132, 218, 210);
        if (section == "Up Blocks")
            return vizgfx::Color(232, 170, 102, 210);
        if (section == "Latent")
            return vizgfx::Color(214, 106, 172, 210);
        if (section == "Decoder")
            return vizgfx::Color(233, 152, 92, 210);
        if (section == "Heads")
            return vizgfx::Color(206, 196, 110, 210);
        if (section == "Outputs")
            return vizgfx::Color(188, 188, 120, 210);
        return vizgfx::Color(100, 100, 112, 210);
    };

    auto section_for = [&](const ParsedVizLabel &p) -> std::string {
        const auto lumen_section =
            Mimir::Viz::lumenTipSection(p.path + " " + p.layer_path + " " + p.extra);
        if (!lumen_section.empty())
            return std::string(lumen_section);
        const std::string lp = !p.layer_path.empty() ? p.layer_path : p.short_text;
        if (lp.empty())
            return "Blocks";

        const auto parts = split(lp, '/');
        const std::string first = parts.empty() ? std::string() : parts.front();
        const std::string last = parts.empty() ? std::string() : parts.back();

        bool has_latent_exact = false;
        bool has_latent_prefix = false;
        bool has_latent_substr = false;

        bool has_text_substr = false;
        bool has_text_exact = false;

        bool has_input_exact = false;
        bool has_input_prefix = false;

        bool has_encoder_exact_or_prefix = false;
        bool has_decoder_exact_or_prefix = false;
        bool has_down_prefix = false;
        bool has_up_prefix = false;

        bool has_bottleneck_exact = false;
        bool has_bottleneck_prefix = false;
        bool has_bottleneck_substr = false;

        bool has_backbone_exact = false;
        bool has_backbone_prefix = false;

        bool has_head_exact = false;
        bool has_head_prefix = false;
        bool has_head_substr = false;

        bool has_output_exact = false;
        bool has_output_prefix = false;
        bool has_output_substr = false;

        bool has_diff_exact = false;
        bool has_diff_prefix = false;
        bool has_diff_substr = false;

        bool has_unet_exact = false;
        bool has_unet_substr = false;
        bool has_vae_exact = false;
        bool has_vae_substr = false;
        bool has_diffusion_exact = false;
        bool has_diffusion_substr = false;
        bool has_recon_exact = false;
        bool has_recon_substr = false;

        for (const auto &part : parts) {
            if (part == "mu" || part == "logvar" || part == "latent" || part == "z")
                has_latent_exact = true;
            if (starts_with(part, "mu") || starts_with(part, "logvar") ||
                starts_with(part, "latent") || starts_with(part, "reparam"))
                has_latent_prefix = true;
            if (part.find("latent") != std::string::npos ||
                part.find("logvar") != std::string::npos ||
                part.find("reparam") != std::string::npos)
                has_latent_substr = true;

            if (part == "tok_emb" || part == "meanpool" || part == "pool" || part == "add_pos" ||
                part == "text_proj")
                has_text_exact = true;
            if (part.find("text") != std::string::npos || part.find("token") != std::string::npos ||
                part.find("prompt") != std::string::npos ||
                part.find("context") != std::string::npos ||
                part.find("embed") != std::string::npos || part.find("cond") != std::string::npos) {
                has_text_substr = true;
            }

            if (part == "input" || part == "in" || part == "raw_in" || part == "raw_z" ||
                part == "in_vec" || part == "in_hwc" || part == "in_chw" || part == "init")
                has_input_exact = true;
            if (starts_with(part, "input") || starts_with(part, "raw_") || starts_with(part, "in_"))
                has_input_prefix = true;

            if (part == "encoder" || starts_with(part, "enc") || starts_with(part, "encoder"))
                has_encoder_exact_or_prefix = true;
            if (part == "decoder" || starts_with(part, "dec") || starts_with(part, "decoder"))
                has_decoder_exact_or_prefix = true;
            if (starts_with(part, "down"))
                has_down_prefix = true;
            if (starts_with(part, "up"))
                has_up_prefix = true;

            if (part == "mid" || part == "bottleneck" || part == "bridge")
                has_bottleneck_exact = true;
            if (starts_with(part, "mid") || starts_with(part, "bot") ||
                starts_with(part, "bottleneck") || starts_with(part, "bridge"))
                has_bottleneck_prefix = true;
            if (part.find("bot_") != std::string::npos || part.find("mid_") != std::string::npos)
                has_bottleneck_substr = true;

            if (part == "unet" || part == "transformer" || part == "transformer_block" ||
                part == "backbone" || part == "trunk" || part == "layers" || part == "blocks")
                has_backbone_exact = true;
            if (starts_with(part, "unet") || starts_with(part, "transformer") ||
                starts_with(part, "block") || starts_with(part, "layer"))
                has_backbone_prefix = true;

            if (part == "head" || part == "lm_head" || part == "classifier" || part == "proj" ||
                part == "out_proj" || part == "text_proj")
                has_head_exact = true;
            if (starts_with(part, "head") || starts_with(part, "proj") ||
                starts_with(part, "final_"))
                has_head_prefix = true;
            if (part.find("_head") != std::string::npos || part.find("_proj") != std::string::npos)
                has_head_substr = true;

            if (part == "out" || part == "output" || part == "out_pack" || part == "out_concat" ||
                part == "recon" || part == "recon_chw" || part == "recon_to_hwc" ||
                part == "out_to_hwc" || part == "final") {
                has_output_exact = true;
            }
            if (starts_with(part, "out") || starts_with(part, "output") ||
                starts_with(part, "recon"))
                has_output_prefix = true;
            if (part.find("recon") != std::string::npos ||
                part.find("to_hwc") != std::string::npos ||
                part.find("out_concat") != std::string::npos ||
                part.find("out_pack") != std::string::npos) {
                has_output_substr = true;
            }

            if (part == "diff" || part == "err" || part == "resdiff" || part == "resdiff_abs") {
                has_diff_exact = true;
            }
            if (starts_with(part, "diff") || starts_with(part, "err") ||
                starts_with(part, "resdiff")) {
                has_diff_prefix = true;
            }
            if (part.find("diff") != std::string::npos || part.find("err") != std::string::npos) {
                has_diff_substr = true;
            }

            if (part == "unet" || part == "unet2d")
                has_unet_exact = true;
            if (part.find("unet") != std::string::npos)
                has_unet_substr = true;

            if (part == "vae" || part == "vae_conv" || part == "vae_text")
                has_vae_exact = true;
            if (part.find("vae") != std::string::npos ||
                part.find("decoder") != std::string::npos ||
                part.find("encoder") != std::string::npos) {
                has_vae_substr = true;
            }

            if (part == "diffusion" || part == "ddpm")
                has_diffusion_exact = true;
            if (part.find("diffusion") != std::string::npos ||
                part.find("ddpm") != std::string::npos ||
                part.find("denoise") != std::string::npos ||
                part.find("noise") != std::string::npos) {
                has_diffusion_substr = true;
            }

            if (part == "recon" || part == "reconstruction")
                has_recon_exact = true;
            if (part.find("recon") != std::string::npos ||
                part.find("resdiff") != std::string::npos) {
                has_recon_substr = true;
            }
        }

        const bool is_latent =
            p.tag == "LAT" || has_latent_exact || has_latent_prefix || has_latent_substr;
        const bool is_text_cond = has_text_substr || has_text_exact;
        const bool is_input = has_input_exact || has_input_prefix;
        const bool is_encoder = first == "enc" || has_encoder_exact_or_prefix;
        const bool is_decoder = first == "dec" || has_decoder_exact_or_prefix;
        const bool is_down = has_down_prefix;
        const bool is_up = has_up_prefix;
        const bool is_bottleneck =
            has_bottleneck_exact || has_bottleneck_prefix || has_bottleneck_substr;
        const bool is_backbone = has_backbone_exact || has_backbone_prefix;
        const bool is_head = has_head_exact || has_head_prefix || has_head_substr;
        const bool is_diff = has_diff_exact || has_diff_prefix || has_diff_substr;
        const bool is_output = p.tag == "OUT" || has_output_exact || has_output_prefix ||
                               has_output_substr || is_diff || last == "tanh";
        const bool is_unet = has_unet_exact || has_unet_substr;
        const bool is_vae = has_vae_exact || has_vae_substr;
        const bool is_diffusion = has_diffusion_exact || has_diffusion_substr;
        const bool is_recon = has_recon_exact || has_recon_substr;

        if (is_recon)
            return "Reconstruction";
        if (is_diffusion)
            return "Diffusion";
        if (is_unet)
            return "UNet";
        if (is_vae) {
            if (is_latent)
                return "VAE / Latent";
            if (is_encoder)
                return "VAE / Encoder";
            if (is_decoder)
                return "VAE / Decoder";
            return "VAE";
        }

        if (is_latent) {
            return "Latent";
        }
        if (is_text_cond) {
            return "Text / Cond";
        }
        if (is_input && !is_encoder && !is_decoder && !is_backbone) {
            return "Inputs";
        }
        if (is_bottleneck) {
            return "Bottleneck";
        }
        if (is_output)
            return "Outputs";
        if (is_encoder)
            return is_down ? "Down Blocks" : "ConditioningEncoder";
        if (is_down)
            return "Down Blocks";
        if (is_backbone && !is_up)
            return "Backbone";
        if (is_up)
            return "Up Blocks";
        if (is_decoder)
            return "Decoder";
        if (is_head && !is_output)
            return "Heads";
        if (is_input)
            return "Inputs";
        return "Blocks";
    };

    std::vector<BlockPanelEntry> entries;
    entries.reserve(static_cast<size_t>(blocks_count + 8));
    std::string current_section;

    auto push_header = [&](const std::string &section) {
        if (section.empty() || section == current_section)
            return;
        current_section = section;
        BlockPanelEntry h;
        h.is_header = true;
        h.section = section;
        entries.push_back(std::move(h));
    };

    for (int bi = 0; bi < blocks_count; ++bi) {
        const std::string parsed_label =
            (bi >= 0 && bi < static_cast<int>(layer_block_labels.size()))
                ? layer_block_labels[static_cast<size_t>(bi)]
                : std::string();
        ParsedVizLabel parsed = parse_viz_label(parsed_label);
        apply_arch_hint(parsed);
        const std::string section =
            parsed.path.find("annotation_") != std::string::npos && !entries.empty()
                ? entries.back().section
                : section_for(parsed);
        push_header(section);

        BlockPanelEntry e;
        e.block_index = bi;
        e.img = &layer_block_images[static_cast<size_t>(bi)];
        e.parsed = std::move(parsed);
        e.section = section;
        entries.push_back(std::move(e));
    }

    // Règle UX: si une vignette "diff" existe, placer une vignette "recon"
    // immédiatement avant (dans la même section) pour comparaison visuelle directe.
    auto to_lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    };
    auto entry_key = [&](const BlockPanelEntry &e) -> std::string {
        return to_lower(e.parsed.layer_path + " " + e.parsed.path + " " + e.parsed.short_text);
    };
    auto is_diff_entry = [&](const BlockPanelEntry &e) -> bool {
        if (e.is_header)
            return false;
        const std::string k = entry_key(e);
        if (k.find("annotation_") != std::string::npos)
            return false;
        return k.find("resdiff") != std::string::npos || k.find("/diff") != std::string::npos ||
               k.find("diff_") != std::string::npos || k.find(" err/") != std::string::npos;
    };
    auto is_recon_entry = [&](const BlockPanelEntry &e) -> bool {
        if (e.is_header)
            return false;
        const std::string k = entry_key(e);
        return (k.find("recon") != std::string::npos) && (k.find("resdiff") == std::string::npos);
    };

    for (size_t i = 0; i < entries.size(); ++i) {
        if (!is_diff_entry(entries[i]))
            continue;
        const std::string section = entries[i].section;

        // Déjà juste avant ?
        if (i > 0 && !entries[i - 1].is_header && entries[i - 1].section == section &&
            is_recon_entry(entries[i - 1])) {
            continue;
        }

        // Chercher d'abord un recon dans la même section avant diff.
        size_t recon_idx = entries.size();
        for (size_t j = 0; j < i; ++j) {
            if (entries[j].is_header)
                continue;
            if (entries[j].section != section)
                continue;
            if (is_recon_entry(entries[j]))
                recon_idx = j;
        }

        // Sinon, chercher après diff dans la même section.
        if (recon_idx == entries.size()) {
            for (size_t j = i + 1; j < entries.size(); ++j) {
                if (entries[j].is_header)
                    continue;
                if (entries[j].section != section)
                    continue;
                if (is_recon_entry(entries[j])) {
                    recon_idx = j;
                    break;
                }
            }
        }

        if (recon_idx == entries.size() || recon_idx == i)
            continue;

        BlockPanelEntry recon = std::move(entries[recon_idx]);
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(recon_idx));
        if (recon_idx < i) {
            --i;
        }
        entries.insert(entries.begin() + static_cast<std::ptrdiff_t>(i), std::move(recon));
    }

    // Lumen's forward and validation frames arrive in computation order. Gather
    // each section once, retaining original block indices and annotation order.
    const bool lumen_sections =
        std::any_of(entries.begin(), entries.end(), [](const BlockPanelEntry &entry) {
            return !entry.is_header &&
                   !Mimir::Viz::lumenTipSection(entry.parsed.path + " " + entry.parsed.layer_path +
                                                " " + entry.parsed.extra)
                        .empty();
        });
    if (lumen_sections) {
        std::vector<std::string> sections = {
            "Inputs",       "Text / Cond",   "Diffusion",      "Latent",  "VAE / Encoder",
            "VAE / Latent", "VAE / Decoder", "Reconstruction", "Outputs", "Validation"};
        for (const auto &entry : entries)
            if (!entry.is_header &&
                std::find(sections.begin(), sections.end(), entry.section) == sections.end())
                sections.push_back(entry.section);
        std::vector<BlockPanelEntry> grouped;
        grouped.reserve(entries.size());
        for (const auto &section : sections) {
            bool header_added = false;
            for (auto &entry : entries) {
                if (entry.is_header || entry.section != section)
                    continue;
                if (!header_added) {
                    BlockPanelEntry header;
                    header.is_header = true;
                    header.section = section;
                    grouped.push_back(std::move(header));
                    header_added = true;
                }
                grouped.push_back(std::move(entry));
            }
        }
        entries = std::move(grouped);
    }

    if (blocks_tips_visible_limit_ > 0) {
        int remaining = blocks_tips_visible_limit_;
        std::vector<BlockPanelEntry> limited;
        limited.reserve(entries.size());

        std::optional<BlockPanelEntry> pending_header;
        for (const auto &entry : entries) {
            if (entry.is_header) {
                pending_header = entry;
                continue;
            }

            const bool keep = remaining > 0;
            if (!keep)
                continue;

            if (pending_header.has_value()) {
                limited.push_back(*pending_header);
                pending_header.reset();
            }

            limited.push_back(entry);
            --remaining;
        }

        entries.swap(limited);
    }

    if (entries.empty())
        return;

    std::vector<vizgfx::Vector2f> entry_positions;
    entry_positions.reserve(entries.size());

    int layout_col = 0;
    int layout_y = start_y;
    for (const auto &entry : entries) {
        if (entry.is_header) {
            if (layout_col != 0) {
                layout_col = 0;
                layout_y += cell_h;
            }
            entry_positions.emplace_back(static_cast<float>(start_x), static_cast<float>(layout_y));
            layout_y += section_h + section_gap;
        } else {
            const int x = start_x + layout_col * (thumb + margin);
            entry_positions.emplace_back(static_cast<float>(x), static_cast<float>(layout_y));
            layout_col += 1;
            if (layout_col >= max_cols) {
                layout_col = 0;
                layout_y += cell_h;
            }
        }
    }

    const float content_h =
        static_cast<float>((layout_y - start_y) + ((layout_col != 0) ? cell_h : 0));

    // PS (user): MAJ en temps réel des scrollers avec les valeurs runtime.
    // Ici: si le runtime ajoute/retire des items, on conserve la position relative
    // tant que l'utilisateur n'est pas en train de drag.
    const float prev_max = blocks_scroll_max_;
    const float prev_y = blocks_scroll_y_;

    blocks_scroll_max_ = std::max(0.0f, content_h - area.size.y);
    if (!dragging_blocks_scrollbar_ && prev_max > 1e-6f) {
        const float t = std::clamp(prev_y / prev_max, 0.0f, 1.0f);
        blocks_scroll_y_ = t * blocks_scroll_max_;
    }
    blocks_scroll_y_ = std::clamp(blocks_scroll_y_, 0.0f, std::max(0.0f, blocks_scroll_max_));

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto &entry = entries[i];
        const int x = static_cast<int>(std::lround(entry_positions[i].x));
        const int base_y = static_cast<int>(std::lround(entry_positions[i].y));
        const int y = base_y - static_cast<int>(std::lround((double)blocks_scroll_y_));

        if (entry.is_header) {
            if ((y - section_h) > static_cast<int>(area.position.y + area.size.y))
                continue;
            if ((y + section_h + section_gap) < static_cast<int>(area.position.y))
                continue;

            const float bar_w = std::max(80.0f, area.size.x - 12.0f);
            vizgfx::RectangleShape bar(vizgfx::Vector2f(bar_w, static_cast<float>(section_h)));
            bar.setPosition(vizgfx::Vector2f(static_cast<float>(start_x), static_cast<float>(y)));
            bar.setFillColor(vizgfx::Color(28, 30, 38, 220));
            bar.setOutlineColor(section_color(entry.section));
            bar.setOutlineThickness(1.0f);
            window->draw(bar);

            vizgfx::RectangleShape accent(vizgfx::Vector2f(8.0f, static_cast<float>(section_h)));
            accent.setPosition(
                vizgfx::Vector2f(static_cast<float>(start_x), static_cast<float>(y)));
            accent.setFillColor(section_color(entry.section));
            window->draw(accent);

            if (font_loaded) {
                vizgfx::Text t(font);
                t.setFont(font);
                t.setCharacterSize(13);
                t.setStyle(vizgfx::Text::Bold);
                t.setFillColor(vizgfx::Color(236, 236, 240));
                t.setPosition(
                    vizgfx::Vector2f(static_cast<float>(start_x + 14), static_cast<float>(y + 2)));
                t.setString(vizgfx::String::fromUtf8(entry.section.begin(), entry.section.end()));
                window->draw(t);
            }
            continue;
        }

        if (!entry.img)
            continue;

        // Cull (best-effort) pour limiter les draws
        if ((y - cell_h) > static_cast<int>(area.position.y + area.size.y))
            continue;
        if ((y + 2 * cell_h) < static_cast<int>(area.position.y))
            continue;

        ParsedVizLabel display_parsed = entry.parsed;
        if (entry.section.rfind("VAE / ", 0) == 0) {
            if (display_parsed.layer_path.rfind("vae_conv/", 0) == 0) {
                display_parsed.layer_path.erase(0, std::string("vae_conv/").size());
            }

            const std::string extra_lower = lowercase_ascii(display_parsed.extra);
            if (extra_lower.rfind("encoder/", 0) == 0 || extra_lower.rfind("latent/", 0) == 0 ||
                extra_lower.rfind("decoder/", 0) == 0) {
                display_parsed.extra.clear();
            }
        }
        if (entry_key(entry).find("annotation_") != std::string::npos)
            display_parsed.tag = "VIZ";
        const std::string use_tag = display_tip_tag(display_parsed);

        // Frame
        vizgfx::RectangleShape frame(vizgfx::Vector2f(thumb + 4, thumb + 4));
        frame.setPosition(vizgfx::Vector2f(static_cast<float>(x - 2), static_cast<float>(y - 2)));
        frame.setFillColor(vizgfx::Color::Transparent);
        frame.setOutlineColor(color_for_tag(use_tag));
        frame.setOutlineThickness(1);
        window->draw(frame);

        const int bi = entry.block_index;
        if (bi >= 0 && bi < blocks_count) {
            last_block_rects_[static_cast<size_t>(bi)] =
                make_rect(static_cast<float>(x - 2), static_cast<float>(y - 2),
                          static_cast<float>(thumb + 4), static_cast<float>(thumb + 4));
        }

        position_sprite_centered_in_box(entry.img->sprite, static_cast<float>(x),
                                        static_cast<float>(y), static_cast<float>(thumb));
        window->draw(entry.img->sprite);
        if (font_loaded && bi >= 0 && size_t(bi) < layer_block_labels.size() &&
            std::any_of(last_block_frames_.begin(), last_block_frames_.end(),
                        [&](const BlockFrame &candidate) {
                            return candidate.label == layer_block_labels[size_t(bi)] &&
                                   candidate.spatial.available;
                        })) {
            vizgfx::RectangleShape badge({27.f, 16.f});
            badge.setPosition({float(x + thumb - 29), float(y + 3)});
            badge.setFillColor(vizgfx::Color(69, 55, 99, 240));
            badge.setOutlineColor(vizgfx::Color(179, 149, 228));
            badge.setOutlineThickness(1.f);
            window->draw(badge);
            vizgfx::Text caption(font);
            caption.setCharacterSize(11);
            caption.setStyle(vizgfx::Text::Bold);
            caption.setFillColor(vizgfx::Color(236, 221, 255));
            caption.setPosition({float(x + thumb - 24), float(y + 3)});
            caption.setString("3D");
            window->draw(caption);
        }

        vizgfx::RectangleShape label(
            vizgfx::Vector2f(static_cast<float>(thumb), static_cast<float>(label_h)));
        label.setPosition(
            vizgfx::Vector2f(static_cast<float>(x), static_cast<float>(y + thumb + 3)));
        label.setFillColor(vizgfx::Color(50, 50, 60, 200));
        window->draw(label);

        if (font_loaded) {
            vizgfx::Text t(font);
            t.setFont(font);
            t.setCharacterSize(12);
            t.setFillColor(vizgfx::Color(230, 230, 235));
            t.setPosition(
                vizgfx::Vector2f(static_cast<float>(x + 4), static_cast<float>(y + thumb + 1)));

            std::string text = format_tip_display_label(display_parsed);
            const auto name = entry_key(entry);
            if (name.find("annotation_features") != std::string::npos)
                text = "Features / liens";
            else if (name.find("annotation_impact") != std::string::npos)
                text = "Poids spatiaux";
            else if (name.find("resdiff_abs") != std::string::npos)
                text = "resdiff_abs";
            text = clamp_text_end(text, 18);
            t.setString(vizgfx::String::fromUtf8(text.begin(), text.end()));
            window->draw(t);
        }
    }

    // Restore view
    window->setView(old_view);

    // Scrollbar (slicer) cliquable (dessiné dans l'UI normale, hors view clipping)
    // NB: rects en coordonnées UI (pixels)
    last_blocks_scroll_track_rect_ = make_rect(0.f, 0.f, 0.f, 0.f);
    last_blocks_scroll_thumb_rect_ = make_rect(0.f, 0.f, 0.f, 0.f);
    if (blocks_scroll_max_ > 0.0f) {
        const auto viewport = panelViewportRect(PanelId::Blocks);
        const float track_w = std::min(kPanelScrollbarWidth, viewport.size.x);
        const float tx = viewport.position.x + viewport.size.x - track_w;
        const float ty = viewport.position.y;
        const float th = std::max(0.0f, viewport.size.y);
        if (track_w <= 0.f || th <= 0.f)
            return;
        last_blocks_scroll_track_rect_ = make_rect(tx, ty, track_w, th);

        const float content_h2 = area.size.y + blocks_scroll_max_;
        const float visible_ratio =
            (content_h2 > 1.0f) ? std::clamp(area.size.y / content_h2, 0.05f, 1.0f) : 1.0f;
        const float thumb_h = std::min(th, std::max(24.0f, th * visible_ratio));
        const float denom = std::max(0.0f, th - thumb_h);
        const float t = (blocks_scroll_max_ > 0.0f)
                            ? std::clamp(blocks_scroll_y_ / blocks_scroll_max_, 0.0f, 1.0f)
                            : 0.0f;
        const float thumb_y = ty + t * denom;
        last_blocks_scroll_thumb_rect_ = make_rect(tx, thumb_y, track_w, thumb_h);

        vizgfx::RectangleShape track(vizgfx::Vector2f(track_w, th));
        track.setPosition(vizgfx::Vector2f(tx, ty));
        track.setFillColor(vizgfx::Color(35, 35, 42, 200));
        window->draw(track);

        vizgfx::RectangleShape thumb(vizgfx::Vector2f(track_w, thumb_h));
        thumb.setPosition(vizgfx::Vector2f(tx, thumb_y));
        thumb.setFillColor(vizgfx::Color(90, 90, 110, 220));
        window->draw(thumb);
    }
}

void Visualizer::renderGeneratedImages() {
    if (generated_images.empty() && generated_texts_.empty()) {
        setPanelContentHeight(PanelId::Generated, 0.0f);
        last_generated_rects_.clear();
        last_generated_indices_.clear();
        return;
    }

    const auto area = panelContentRect(PanelId::Generated);

    const int img_display_size = script_scene_.value("image_size", workbenchPreviewSize(area));
    const int margin = 20;
    const int start_x = static_cast<int>(area.position.x);
    const int start_y = static_cast<int>(area.position.y -
                                         panel_scroll_y_[static_cast<size_t>(PanelId::Generated)]);

    const int cell_w = img_display_size + margin;
    const int cell_h = img_display_size + margin + 26;
    const int cols = std::max(1, static_cast<int>(area.size.x) / std::max(1, cell_w));
    const size_t n = generated_images.size();
    const size_t start_idx = 0;
    const int content_rows = std::max(
        1, static_cast<int>((n + static_cast<size_t>(cols) - 1) / static_cast<size_t>(cols)));

    last_generated_rects_.clear();
    last_generated_indices_.clear();
    last_generated_rects_.reserve(n);
    last_generated_indices_.reserve(n);

    // Clip au contenu du panneau (overflow: clip)
    const vizgfx::View old_view = window->getView();
    {
        const float ww = static_cast<float>(std::max(1, window_width));
        const float hh = static_cast<float>(std::max(1, window_height));

        const float left = std::clamp(area.position.x, 0.0f, ww);
        const float top = std::clamp(area.position.y, 0.0f, hh);
        const float right = std::clamp(area.position.x + area.size.x, 0.0f, ww);
        const float bottom = std::clamp(area.position.y + area.size.y, 0.0f, hh);
        const float w = std::max(0.0f, right - left);
        const float h = std::max(0.0f, bottom - top);

        if (w > 0.0f && h > 0.0f) {
            vizgfx::View v(make_rect(left, top, w, h));
            v.setViewport(make_rect(left / ww, top / hh, w / ww, h / hh));
            window->setView(v);
        }
    }

    float text_height = 0.f;
    if (font_loaded) {
        const float width = std::max(32.f, std::min(900.f, area.size.x - 40.f));
        for (auto &item : generated_texts_) {
            if (item.layout_width != width) {
                item.lines.clear();
                item.layout_height = 0.f;
                item.layout_width = width;
                item.layout_stage = item.layout_cursor = 0;
                item.layout_paragraph_end = size_t(-1);
                item.layout_complete = false;
                item.reference_toggle = {};
                item.details_toggle = {};
            }
            if (!item.layout_complete) {
                struct Section {
                    const std::string *value;
                    unsigned size;
                    vizgfx::Color color;
                    float before, after;
                    int toggle = 0;
                };
                const bool report = item.prompt == "Bilan fixe du pré-entraînement";
                const std::string heading = report            ? "Bilan de validation"
                                            : item.validation ? "Validation"
                                                              : "Génération";
                const std::string prompt_label = "Prompt",
                                  response_label = report ? "Mesures" : "Réponse du modèle";
                const std::string reference_button =
                    item.reference_expanded ? "[-] Masquer la référence" : "[+] Voir la référence";
                const std::string details_button = item.details_expanded
                                                       ? "[-] Masquer les paramètres"
                                                       : "[+] Paramètres de génération";
                const vizgfx::Color muted(175, 185, 200), accent(120, 200, 255);
                std::vector<Section> sections{{&heading, 18, accent, 0, 14}};
                if (!report) {
                    sections.push_back({&prompt_label, 13, muted, 0, 6});
                    sections.push_back({&item.prompt, 15, vizgfx::Color(225, 230, 240), 0, 14});
                }
                sections.push_back({&response_label, 13, muted, 8, 6});
                sections.push_back({&item.generation, 16, vizgfx::Color(180, 245, 195), 0, 18});
                if (!item.reference.empty()) {
                    sections.push_back({&reference_button, 14, accent, 0, 6, 1});
                    if (item.reference_expanded)
                        sections.push_back(
                            {&item.reference, 15, vizgfx::Color(195, 200, 210), 0, 6});
                }
                if (!item.details.empty()) {
                    sections.push_back({&details_button, 14, accent, 0, 6, 2});
                    if (item.details_expanded)
                        sections.push_back({&item.details, 13, muted, 0, 6});
                }
                vizgfx::Text measurement(font);
                size_t budget = 64;
                while (item.layout_stage < sections.size() && budget) {
                    const auto &section = sections[item.layout_stage];
                    if (item.layout_cursor == 0) {
                        item.layout_height += section.before;
                        const vizgfx::FloatRect toggle{{0.f, item.layout_height}, {width, 26.f}};
                        if (section.toggle == 1)
                            item.reference_toggle = toggle;
                        if (section.toggle == 2)
                            item.details_toggle = toggle;
                    }
                    measurement.setCharacterSize(section.size);
                    item.layout_cursor = MimirViz::wrapMeasuredUtf8Page(
                        *section.value, width,
                        [&](const std::string &line) {
                            measurement.setString(
                                vizgfx::String::fromUtf8(line.begin(), line.end()));
                            return measurement.getLocalBounds().size.x;
                        },
                        [&](std::string line) {
                            item.lines.push_back(
                                {std::move(line), section.size, section.color, item.layout_height});
                            item.layout_height += float(section.size + 5);
                            --budget;
                        },
                        item.layout_cursor, budget, &item.layout_paragraph_end);
                    if (item.layout_cursor >= section.value->size()) {
                        item.layout_height += section.after;
                        ++item.layout_stage;
                        item.layout_cursor = 0;
                        item.layout_paragraph_end = size_t(-1);
                    }
                }
                if (item.layout_stage == sections.size()) {
                    item.layout_height += 16.f;
                    item.layout_complete = true;
                }
            }
            const float item_y = float(start_y) + text_height;
            if (item_y + item.layout_height >= area.position.y &&
                item_y <= area.position.y + area.size.y) {
                vizgfx::Text text(font);
                // Cached lines are ordered: locate the visible range without
                // drawing or measuring the rest of a long validation reference.
                auto first = std::lower_bound(item.lines.begin(), item.lines.end(),
                                              area.position.y - item_y - 24.f,
                                              [](const auto &line, float y) { return line.y < y; });
                for (auto line = first; line != item.lines.end(); ++line) {
                    const float y = item_y + line->y;
                    if (y > area.position.y + area.size.y)
                        break;
                    text.setCharacterSize(line->size);
                    text.setFillColor(line->color);
                    text.setString(vizgfx::String::fromUtf8(line->text.begin(), line->text.end()));
                    text.setPosition({float(start_x + 10), y});
                    window->draw(text);
                }
            }
            text_height += item.layout_height;
        }
    }
    setPanelContentHeight(PanelId::Generated,
                          text_height + (n ? float(content_rows * cell_h) : 0.f));
    for (size_t i = 0; i < n; ++i) {
        auto &img = generated_images[start_idx + i];

        int col = static_cast<int>(i % static_cast<size_t>(cols));
        int row = static_cast<int>(i / static_cast<size_t>(cols));

        int x = start_x + col * cell_w;
        int y = start_y + static_cast<int>(text_height) + row * cell_h;

        // Cadre
        vizgfx::RectangleShape frame(vizgfx::Vector2f(img_display_size + 4, img_display_size + 4));
        frame.setPosition(vizgfx::Vector2f(x - 2, y - 2));
        frame.setFillColor(vizgfx::Color::Transparent);
        frame.setOutlineColor(vizgfx::Color(100, 150, 200));
        frame.setOutlineThickness(2);
        window->draw(frame);

        last_generated_rects_.push_back(make_rect(
            static_cast<float>(x - 2), static_cast<float>(y - 2),
            static_cast<float>(img_display_size + 4), static_cast<float>(img_display_size + 4)));
        last_generated_indices_.push_back(static_cast<int>(start_idx + i));

        // Fit to the script-selected preview size (texture sizes may differ).
        const auto bounds = img.sprite.getLocalBounds();
        if (bounds.size.x > 0.f && bounds.size.y > 0.f) {
            const float scale =
                std::min(img_display_size / bounds.size.x, img_display_size / bounds.size.y);
            img.sprite.setScale({scale, scale});
        }
        position_sprite_centered_in_box(img.sprite, static_cast<float>(x), static_cast<float>(y),
                                        static_cast<float>(img_display_size));
        window->draw(img.sprite);

        // Caption remains readable beneath each source/result preview.
        vizgfx::RectangleShape label(vizgfx::Vector2f(img_display_size, 20));
        label.setPosition(vizgfx::Vector2f(x, y + img_display_size + 5));
        label.setFillColor(vizgfx::Color(50, 50, 60, 200));
        window->draw(label);
        if (font_loaded) {
            vizgfx::Text caption(font);
            caption.setCharacterSize(12);
            caption.setFillColor(vizgfx::Color(230, 240, 248));
            caption.setPosition(
                {static_cast<float>(x + 4), static_cast<float>(y + img_display_size + 7)});
            const std::string value = clamp_text_end(img.prompt, std::max(8, img_display_size / 8));
            caption.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
            window->draw(caption);
        }
    }

    window->setView(old_view);
}

void Visualizer::renderTrainingProgress() {
    const auto area = panelContentRect(PanelId::Training);
    setPanelContentHeight(PanelId::Training, 52.0f);
    const int bar_x = static_cast<int>(area.position.x);
    const int bar_width = std::max(10, static_cast<int>(area.size.x));
    const int global_h = std::clamp(static_cast<int>(area.size.y * 0.34f), 14, 24);
    const int batch_h = std::clamp(static_cast<int>(area.size.y * 0.22f), 10, 16);
    const int gap = 8;
    const int stack_h = global_h + gap + batch_h;
    const int global_y = static_cast<int>(
        area.position.y + std::max(0.0f, (area.size.y - static_cast<float>(stack_h)) * 0.5f));
    const int batch_y = global_y + global_h + gap;

    const bool has_epoch_info = (current_total_epochs > 0);
    const bool has_batch_info = (current_total_batches > 0);

    const int total_epochs = std::max(1, current_total_epochs);
    const int total_batches = std::max(1, current_total_batches);

    const int epoch_index = std::clamp(current_epoch - 1, 0, std::max(0, total_epochs - 1));
    const int batch_done = std::clamp(current_batch, 0, total_batches);

    const float batch_target =
        has_batch_info
            ? std::clamp(static_cast<float>(batch_done) / static_cast<float>(total_batches), 0.0f,
                         1.0f)
            : 0.0f;
    const float global_target = has_epoch_info
                                    ? std::clamp((static_cast<float>(epoch_index) + batch_target) /
                                                     static_cast<float>(total_epochs),
                                                 0.0f, 1.0f)
                                    : 0.0f;

    // Lissage visuel (monotone local) pour éviter les sauts d'affichage.
    const auto smooth_to = [](float current, float target, float alpha) {
        if (!std::isfinite(current))
            current = target;
        if (target + 0.25f < current)
            return target; // reset rapide si run repart de plus bas
        const float v = current + (target - current) * alpha;
        return (std::fabs(v - target) < 1e-4f) ? target : v;
    };

    progress_epoch_display_ = smooth_to(progress_epoch_display_, global_target, 0.24f);
    progress_batch_display_ = smooth_to(progress_batch_display_, batch_target, 0.30f);

    const auto batch_speed_color = [&](int batch_ms) -> vizgfx::Color {
        // 0 = rapide (vert), 1 = lent (rouge)
        const float lo = 20.0f;
        const float hi = 2000.0f;
        const float t =
            std::clamp((static_cast<float>(std::max(0, batch_ms)) - lo) / (hi - lo), 0.0f, 1.0f);

        const float fast_r = 124.0f, fast_g = 218.0f, fast_b = 120.0f;
        const float slow_r = 226.0f, slow_g = 116.0f, slow_b = 92.0f;

        const auto mix = [&](float a, float b) -> uint8_t {
            return static_cast<uint8_t>(
                std::clamp(static_cast<int>(std::lround(a + (b - a) * t)), 0, 255));
        };

        return vizgfx::Color(mix(fast_r, slow_r), mix(fast_g, slow_g), mix(fast_b, slow_b), 245);
    };

    // Barre globale (epochs)
    vizgfx::RectangleShape progress_bg(
        vizgfx::Vector2f(static_cast<float>(bar_width), static_cast<float>(global_h)));
    progress_bg.setPosition(
        vizgfx::Vector2f(static_cast<float>(bar_x), static_cast<float>(global_y)));
    progress_bg.setFillColor(vizgfx::Color(50, 50, 60, 230));
    progress_bg.setOutlineColor(vizgfx::Color(88, 88, 102, 235));
    progress_bg.setOutlineThickness(1.5f);
    window->draw(progress_bg);

    const float epoch_w = static_cast<float>(bar_width) * progress_epoch_display_;
    if (epoch_w > 0.0f) {
        vizgfx::RectangleShape progress_bar(
            vizgfx::Vector2f(epoch_w, static_cast<float>(global_h)));
        progress_bar.setPosition(
            vizgfx::Vector2f(static_cast<float>(bar_x), static_cast<float>(global_y)));
        progress_bar.setFillColor(vizgfx::Color(96, 184, 112, 240));
        window->draw(progress_bar);
    }

    // Barre batch (courant) sous la barre globale.
    vizgfx::RectangleShape batch_bg(
        vizgfx::Vector2f(static_cast<float>(bar_width), static_cast<float>(batch_h)));
    batch_bg.setPosition(vizgfx::Vector2f(static_cast<float>(bar_x), static_cast<float>(batch_y)));
    batch_bg.setFillColor(vizgfx::Color(42, 42, 52, 230));
    batch_bg.setOutlineColor(vizgfx::Color(78, 78, 94, 220));
    batch_bg.setOutlineThickness(1.0f);
    window->draw(batch_bg);

    if (has_batch_info) {
        const float batch_w = static_cast<float>(bar_width) * progress_batch_display_;
        if (batch_w > 0.0f) {
            vizgfx::RectangleShape batch_fg(vizgfx::Vector2f(batch_w, static_cast<float>(batch_h)));
            batch_fg.setPosition(
                vizgfx::Vector2f(static_cast<float>(bar_x), static_cast<float>(batch_y)));
            batch_fg.setFillColor(batch_speed_color(current_batch_time_ms));
            window->draw(batch_fg);
        }
    }

    // Fallback visuel si l'info d'epoch est absente: bande animée discrète.
    if (!has_epoch_info) {
        const uint64_t t = steady_now_ms();
        const float phase = static_cast<float>((t % 1600ULL) / 1600.0);
        const float seg_w = std::max(24.0f, static_cast<float>(bar_width) * 0.18f);
        const float x =
            static_cast<float>(bar_x) + (static_cast<float>(bar_width) + seg_w) * phase - seg_w;
        vizgfx::RectangleShape ind(vizgfx::Vector2f(seg_w, static_cast<float>(global_h)));
        ind.setPosition(vizgfx::Vector2f(x, static_cast<float>(global_y)));
        ind.setFillColor(vizgfx::Color(110, 165, 215, 120));
        window->draw(ind);
    }

    if (font_loaded) {
        int pct = static_cast<int>(std::lround(progress_epoch_display_ * 100.0f));
        pct = std::clamp(pct, 0, 100);
        std::string txt_global;
        if (has_epoch_info) {
            txt_global = std::to_string(pct) + "%";
        } else {
            txt_global = "Initialisation";
        }

        vizgfx::Text tg(font);
        tg.setFont(font);
        tg.setCharacterSize(12);
        tg.setFillColor(vizgfx::Color(235, 235, 240));
        tg.setString(vizgfx::String::fromUtf8(txt_global.begin(), txt_global.end()));
        const auto bg = tg.getLocalBounds();
        const float txg = static_cast<float>(bar_x) +
                          (static_cast<float>(bar_width) - bg.size.x) * 0.5f - bg.position.x;
        const float tyg = static_cast<float>(global_y) +
                          (static_cast<float>(global_h) - bg.size.y) * 0.5f - bg.position.y - 1.0f;
        tg.setPosition(vizgfx::Vector2f(std::round(txg), std::round(tyg)));
        window->draw(tg);

        std::string txt_batch;
        if (has_batch_info) {
            const int bpct =
                std::clamp(static_cast<int>(std::lround(progress_batch_display_ * 100.0f)), 0, 100);
            txt_batch = "batch " + std::to_string(bpct) + "%";
        } else {
            txt_batch = "batch --";
        }
        vizgfx::Text tb(font);
        tb.setFont(font);
        tb.setCharacterSize(11);
        tb.setFillColor(vizgfx::Color(220, 228, 210));
        tb.setString(vizgfx::String::fromUtf8(txt_batch.begin(), txt_batch.end()));
        const auto bb = tb.getLocalBounds();
        const float txb = static_cast<float>(bar_x) +
                          (static_cast<float>(bar_width) - bb.size.x) * 0.5f - bb.position.x;
        const float tyb = static_cast<float>(batch_y) +
                          (static_cast<float>(batch_h) - bb.size.y) * 0.5f - bb.position.y - 1.0f;
        tb.setPosition(vizgfx::Vector2f(std::round(txb), std::round(tyb)));
        window->draw(tb);
    }
}

void Visualizer::renderLossGraph() {
    if (!window)
        return;

    const bool have_full = !full_loss_history.empty();
    if (!have_full && loss_history.empty())
        return;

    const auto area = panelContentRect(PanelId::Graph);
    const int graph_x = static_cast<int>(area.position.x);
    const int graph_y = static_cast<int>(area.position.y);
    const int graph_width = std::max(120, static_cast<int>(area.size.x));
    const int graph_height = std::max(120, static_cast<int>(area.size.y));

    // Fond du graphique
    vizgfx::RectangleShape graph_bg(
        vizgfx::Vector2f(static_cast<float>(graph_width), static_cast<float>(graph_height)));
    graph_bg.setPosition(
        vizgfx::Vector2f(static_cast<float>(graph_x), static_cast<float>(graph_y)));
    graph_bg.setFillColor(mimir::viz::theme::background);
    graph_bg.setOutlineColor(vizgfx::Color(100, 100, 120));
    graph_bg.setOutlineThickness(1);
    window->draw(graph_bg);

    // Zone de plot (padding pour l'échelle)
    const float pad_l = font_loaded ? 54.f : 10.f;
    const float pad_r = 10.f;
    const float pad_t = font_loaded ? 8.f : 10.f;
    const float pad_b = font_loaded ? 22.f : 10.f;
    const float plot_x = static_cast<float>(graph_x) + pad_l;
    const float plot_y = static_cast<float>(graph_y) + pad_t;
    const float plot_w = std::max(10.f, static_cast<float>(graph_width) - pad_l - pad_r);
    const float plot_h = std::max(10.f, static_cast<float>(graph_height) - pad_t - pad_b);

    // Min/Max pour normalisation (full history par défaut)
    float min_loss = 0.0f;
    float max_loss = 1.0f;
    if (have_full && has_loss_stats_) {
        min_loss = loss_min_;
        max_loss = loss_max_;
    } else {
        // fallback: calculer sur l'historique glissant
        min_loss = *std::min_element(loss_history.begin(), loss_history.end());
        max_loss = *std::max_element(loss_history.begin(), loss_history.end());
    }
    float range = max_loss - min_loss;
    if (!(range > 0.0f))
        range = 1.0f;

    // Grille + échelle Y
    const int ticks = 5;
    for (int i = 0; i < ticks; ++i) {
        const float t =
            (ticks <= 1) ? 0.f : (static_cast<float>(i) / static_cast<float>(ticks - 1));
        const float y = plot_y + (1.f - t) * plot_h;

        vizgfx::RectangleShape grid(vizgfx::Vector2f(plot_w, 1.f));
        grid.setPosition(vizgfx::Vector2f(plot_x, y));
        grid.setFillColor(vizgfx::Color(70, 70, 80, (i == 0 || i == ticks - 1) ? 120 : 70));
        window->draw(grid);

        if (font_loaded) {
            const float v = min_loss + t * range;
            std::ostringstream ss;
            ss << std::fixed << std::setprecision(4) << v;
            const std::string label = ss.str();
            vizgfx::Text txt(font);
            txt.setFont(font);
            txt.setCharacterSize(12);
            txt.setFillColor(vizgfx::Color(220, 220, 228));
            txt.setPosition(vizgfx::Vector2f(static_cast<float>(graph_x) + 6.f, y - 8.f));
            txt.setString(vizgfx::String::fromUtf8(label.begin(), label.end()));
            window->draw(txt);
        }
    }

    // Données à tracer: historique complet (non-glissant)
    const size_t n_total = have_full ? full_loss_history.size() : loss_history.size();
    if (n_total < 2)
        return;

    // Downsample: un point par pixel (approx) sur l'axe X
    const size_t max_points = static_cast<size_t>(std::max(2.f, plot_w));
    const size_t n_draw = std::min(n_total, max_points);

    auto loss_at = [&](size_t idx) -> float {
        if (have_full)
            return full_loss_history[idx].loss;
        return loss_history[idx];
    };

    vizgfx::VertexArray line(vizgfx::PrimitiveType::LineStrip, n_draw);
    for (size_t i = 0; i < n_draw; ++i) {
        const size_t idx = (n_draw <= 1) ? 0 : (i * (n_total - 1)) / (n_draw - 1);
        const float loss = loss_at(idx);
        const float x = plot_x + (static_cast<float>(i) / static_cast<float>(n_draw - 1)) * plot_w;
        const float normalized = (loss - min_loss) / range;
        const float y = plot_y + (1.f - std::clamp(normalized, 0.f, 1.f)) * plot_h;

        line[i].position = vizgfx::Vector2f(x, y);
        line[i].color = getLossColor(loss);
    }
    window->draw(line);

    // Labels X (début/fin) + info
    if (font_loaded) {
        const size_t start_step = 0;
        const size_t end_step = (n_total > 0) ? (n_total - 1) : 0;
        auto drawSmall = [&](float x, float y, const std::string &s) {
            vizgfx::Text t(font);
            t.setFont(font);
            t.setCharacterSize(12);
            t.setFillColor(vizgfx::Color(220, 220, 228));
            t.setPosition(vizgfx::Vector2f(x, y));
            t.setString(vizgfx::String::fromUtf8(s.begin(), s.end()));
            window->draw(t);
        };

        drawSmall(plot_x, plot_y + plot_h + 4.f, std::to_string(start_step));
        const std::string end_s = std::to_string(end_step);
        drawSmall(plot_x + plot_w - 8.f * static_cast<float>(end_s.size()), plot_y + plot_h + 4.f,
                  end_s);

        // Titre court / rappel
        std::ostringstream ss;
        ss << "steps=" << n_total;
        ss << "  min=" << std::fixed << std::setprecision(4) << min_loss;
        ss << "  max=" << std::fixed << std::setprecision(4) << max_loss;
        drawSmall(plot_x, static_cast<float>(graph_y) - 16.f, ss.str());
    }
}

void Visualizer::updateLiveWeightDisplay(
    const std::shared_ptr<const mimir::viz::LatentSpaceProjection> &projection, bool realtime,
    double now) {
    if (!projection || !projection->live_weight_mode)
        return;
    constexpr double duration = .25;
    const auto previous_positions = latent_space_live_weight_positions_;
    bool new_target = false;
    if (projection != latent_space_live_weight_projection_) {
        auto scene = mimir::viz::buildLiveWeightDynamicsScene(*projection);
        const auto &positions = scene.positions;
        const auto previous = latent_space_live_weight_projection_;
        const bool compatible = previous && projection->live_weight_baseline_available &&
                                projection->optimizer_step >= previous->optimizer_step &&
                                previous->generation == projection->generation &&
                                previous->live_weight_epoch == projection->live_weight_epoch &&
                                previous->model_name == projection->model_name &&
                                previous->architecture == projection->architecture;
        std::unordered_map<std::string, size_t> old_indices;
        if (compatible)
            for (size_t i = 0; i < latent_space_live_weight_labels_.size(); ++i)
                old_indices.emplace(latent_space_live_weight_labels_[i], i);
        std::vector<std::array<float, 3>> from, current;
        from.reserve(positions.size());
        current.reserve(positions.size());
        std::vector<std::string> labels;
        labels.reserve(positions.size());
        new_target = !compatible || positions.size() != latent_space_live_weight_targets_.size();
        for (size_t i = 0; i < positions.size(); ++i) {
            const auto label = mimir::viz::liveWeightPointIdentity(projection->points[i]);
            labels.push_back(label);
            const auto old = old_indices.find(label);
            if (old == old_indices.end() ||
                old->second >= latent_space_live_weight_positions_.size()) {
                from.push_back(positions[i]);
                current.push_back(positions[i]);
                new_target = true;
            } else {
                const size_t index = old->second;
                from.push_back(latent_space_live_weight_from_[index]);
                current.push_back(latent_space_live_weight_positions_[index]);
                if (positions[i] != latent_space_live_weight_targets_[index])
                    new_target = true;
            }
        }
        if (new_target) {
            // A new capture starts at the coordinates actually seen. Newly
            // sampled identities start at their own measured target.
            from = current;
            latent_space_live_weight_elapsed_ = realtime && compatible ? 0. : duration;
        }
        latent_space_live_weight_projection_ = projection;
        latent_space_live_weight_labels_ = std::move(labels);
        latent_space_live_weight_from_ = std::move(from);
        latent_space_live_weight_positions_ = std::move(current);
        latent_space_live_weight_targets_ = positions;
        latent_space_live_weight_scene_ = std::move(scene);
    }
    // Stopping realtime freezes the current transition. Resuming does not
    // integrate wall time spent paused; equal targets never restart motion.
    if (!new_target && realtime && latent_space_live_weight_was_realtime_)
        latent_space_live_weight_elapsed_ = std::min(
            duration, latent_space_live_weight_elapsed_ +
                          std::clamp(now - latent_space_live_weight_last_time_, 0., duration));
    const float t = float(std::clamp(latent_space_live_weight_elapsed_ / duration, 0., 1.));
    const float eased = t * t * (3.f - 2.f * t);
    if (realtime || new_target)
        for (size_t i = 0; i < latent_space_live_weight_positions_.size(); ++i)
            for (size_t axis = 0; axis < 3; ++axis)
                latent_space_live_weight_positions_[i][axis] =
                    t == 1.f ? latent_space_live_weight_targets_[i][axis]
                             : latent_space_live_weight_from_[i][axis] +
                                   eased * (latent_space_live_weight_targets_[i][axis] -
                                            latent_space_live_weight_from_[i][axis]);
    if (latent_space_live_weight_positions_ != previous_positions)
        ++latent_space_live_weight_geometry_revision_;
    latent_space_live_weight_was_realtime_ = realtime;
    latent_space_live_weight_last_time_ = now;
}

bool Visualizer::saveLatentSpaceExport() {
    const auto snapshot = latent_space_displayed_projection_;
    const auto control = std::atomic_load(&latent_space_control_);
    if (!window || !window->isOpen() || !show_latent_space_ || !snapshot ||
        snapshot->points.empty() || !control ||
        snapshot->generation != control->generation.load(std::memory_order_acquire) ||
        snapshot->correlation_mode !=
            control->correlations_enabled.load(std::memory_order_acquire) ||
        snapshot->neuron_mode != control->neurons_enabled.load(std::memory_order_acquire) ||
        snapshot->live_weight_mode !=
            control->live_weights_enabled.load(std::memory_order_acquire) ||
        (snapshot->correlation_mode &&
         snapshot->correlation_epoch !=
             control->correlation_epoch.load(std::memory_order_acquire)) ||
        (snapshot->live_weight_mode &&
         snapshot->live_weight_epoch !=
             control->correlation_epoch.load(std::memory_order_acquire)) ||
        (snapshot->correlation_mode && !snapshot->correlation_ready)) {
        latent_space_export_status_ =
            "Export indisponible : attendre un graphe affiché pour le mode courant.";
        return false;
    }
    std::filesystem::path pending;
    try {
        mimir::viz::LatentSpaceExportView view;
        view.organic = latent_space_displayed_organic_;
        view.heatspots = latent_space_displayed_heatspots_;
        view.synapses = latent_space_displayed_synapses_;
        view.yaw = latent_space_displayed_yaw_;
        view.pitch = latent_space_displayed_pitch_;
        view.pan_x = latent_space_displayed_pan_.x;
        view.pan_y = latent_space_displayed_pan_.y;
        view.zoom = latent_space_displayed_zoom_;
        view.correlation_threshold = latent_space_displayed_threshold_;
        view.correlation_show_all_candidates = latent_space_displayed_correlation_all_candidates_;
        view.width = latent_space_displayed_canvas_width_;
        view.height = latent_space_displayed_canvas_height_;
        view.displayed_positions = latent_space_displayed_positions_;
        if (snapshot->correlation_mode)
            view.correlation_collected_observations =
                latent_space_displayed_correlation_observations_;
        const auto document = mimir::viz::latentSpaceExportDocument(*snapshot, view);
        const auto html = mimir::viz::latentSpaceExportHtml(document);
        const auto bounds = latent_space_displayed_bounds_;

        // Re-render the immutable displayed frame, not the next realtime
        // projection or a possibly swapped desktop backbuffer. The normal 3D
        // renderer is shared with the export, including styles and legends.
        class ExportWindow final : public VizWindow {
            vizgfx::RenderTexture canvas_;

          public:
            explicit ExportWindow(vizgfx::Vector2u size) : canvas_(size) {}
            bool isOpen() const override { return true; }
            void close() override {}
            bool setActive(bool = true) override { return true; }
            void setIcon(const vizgfx::Image &) override {}
            void setFramerateLimit(unsigned) override {}
            void setSize(vizgfx::Vector2u size) override { (void)canvas_.resize(size); }
            vizgfx::Vector2u getSize() const override { return canvas_.getSize(); }
            void setView(const vizgfx::View &value) override { canvas_.setView(value); }
            const vizgfx::View &getView() const override { return canvas_.getView(); }
            vizgfx::Vector2f mapPixelToCoords(vizgfx::Vector2i value) const override {
                return {static_cast<float>(value.x), static_cast<float>(value.y)};
            }
            void setMouseCursor(const vizgfx::Cursor &, int) override {}
            bool isKeyPressed(vizgfx::Keyboard::Key) const override { return false; }
            std::optional<vizgfx::Event> pollEvent() override { return {}; }
            void clear(const vizgfx::Color &color) override { canvas_.clear(color); }
            void display() override { canvas_.display(); }
            vizgfx::Image captureImage() const override {
                return canvas_.getTexture().copyToImage();
            }

          protected:
            vizgfx::RenderTarget &renderTarget() override { return canvas_; }
        };
        vizgfx::Image image;
        {
            auto offscreen = std::make_unique<ExportWindow>(latent_space_displayed_window_size_);
            std::unique_ptr<VizWindow> original;
            const int old_width = window_width, old_height = window_height;
            const float old_yaw = latent_space_yaw_, old_pitch = latent_space_pitch_,
                        old_zoom = latent_space_zoom_;
            const auto old_pan = latent_space_pan_;
            const float old_threshold = latent_space_correlation_threshold_;
            const bool old_all_candidates = latent_space_correlation_show_all_candidates_;
            const auto old_mouse = picker_mouse_;
            const auto old_status = latent_space_export_status_;
            struct Restore {
                std::function<void()> action;
                ~Restore() { action(); }
            } restore{[&] {
                if (!original)
                    return;
                window = std::move(original);
                window_width = old_width;
                window_height = old_height;
                latent_space_yaw_ = old_yaw;
                latent_space_pitch_ = old_pitch;
                latent_space_zoom_ = old_zoom;
                latent_space_pan_ = old_pan;
                latent_space_correlation_threshold_ = old_threshold;
                picker_mouse_ = old_mouse;
                latent_space_correlation_show_all_candidates_ = old_all_candidates;
                latent_space_export_status_ = old_status;
                latent_space_export_rendering_ = false;
                window->setActive(true);
            }};
            original = std::move(window);
            window = std::move(offscreen);
            window_width = static_cast<int>(latent_space_displayed_window_size_.x);
            window_height = static_cast<int>(latent_space_displayed_window_size_.y);
            latent_space_yaw_ = latent_space_displayed_yaw_;
            latent_space_pitch_ = latent_space_displayed_pitch_;
            latent_space_pan_ = latent_space_displayed_pan_;
            latent_space_zoom_ = latent_space_displayed_zoom_;
            latent_space_correlation_threshold_ = latent_space_displayed_threshold_;
            latent_space_correlation_show_all_candidates_ =
                latent_space_displayed_correlation_all_candidates_;
            latent_space_export_status_ = latent_space_displayed_export_status_;
            picker_mouse_ = {-100.f, -100.f};
            latent_space_export_rendering_ = true;
            window->clear(vizgfx::Color(12, 14, 18));
            renderLatentSpaceOverlay();
            window->display();
            image = window->captureImage();
        }
        const auto size = image.getSize();
        const unsigned left =
            static_cast<unsigned>(std::clamp(bounds.position.x, 0.f, float(size.x)));
        const unsigned top =
            static_cast<unsigned>(std::clamp(bounds.position.y, 0.f, float(size.y)));
        const unsigned width =
            std::min(static_cast<unsigned>(std::max(0.f, bounds.size.x)), size.x - left);
        const unsigned height =
            std::min(static_cast<unsigned>(std::max(0.f, bounds.size.y)), size.y - top);
        if (!width || !height)
            throw std::runtime_error("dimensions de capture vides");
        vizgfx::Image cropped({width, height}, vizgfx::Color(12, 14, 18));
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x)
                cropped.setPixel({x, y}, image.getPixel({left + x, top + y}));

        const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
        const std::string prefix = "graph_3d_" + document.at("mode").get<std::string>() + "_step_" +
                                   std::to_string(snapshot->optimizer_step) + "_" +
                                   std::to_string(stamp);
        const std::filesystem::path parent = "exports";
        std::filesystem::create_directories(parent);
        std::filesystem::path destination;
        for (size_t suffix = 0; suffix < 1000; ++suffix) {
            const std::string name = prefix + (suffix ? "_" + std::to_string(suffix) : "");
            destination = parent / name;
            const auto candidate = parent / ("." + name + ".pending");
            if (!std::filesystem::exists(destination) &&
                std::filesystem::create_directory(candidate)) {
                pending = candidate;
                break;
            }
        }
        if (pending.empty())
            throw std::runtime_error("impossible de créer un dossier d'export unique");
        auto write = [&](const char *filename, const std::string &contents) {
            std::ofstream stream(pending / filename, std::ios::binary | std::ios::trunc);
            stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
            stream.close();
            if (!stream)
                throw std::runtime_error(std::string("écriture impossible : ") + filename);
        };
        write("graph.json", document.dump(2));
        write("graph.html", html);
        if (!cropped.saveToFile(pending / "vue.png"))
            throw std::runtime_error("écriture impossible : vue.png");
        std::filesystem::rename(pending, destination);
        pending.clear();
        last_latent_space_export_path_ = (destination / "graph.html").string();
        latent_space_export_status_ = "Export 3D : " + last_latent_space_export_path_;
        std::cout << "[Viz] Export 3D : " << last_latent_space_export_path_ << std::endl;
        return true;
    } catch (const std::exception &error) {
        if (!pending.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(pending, ignored);
        }
        latent_space_export_status_ = "Échec de l'export 3D : " + std::string(error.what());
        std::cerr << "[Viz] " << latent_space_export_status_ << std::endl;
        return false;
    }
}

void Visualizer::setLatentSpaceVisible(bool visible) {
    show_latent_space_ = visible;
    if (!visible) {
        latent_space_term_editing_ = latent_space_term_open_text_ = false;
        dragging_latent_space_ = false;
        panning_latent_space_ = false;
        latent_space_displayed_projection_.reset();
        latent_space_displayed_positions_.clear();
        last_latent_space_export_rect_.reset();
        last_latent_space_realtime_rect_.reset();
        last_latent_space_correlations_rect_.reset();
        last_latent_space_neurons_rect_.reset();
        last_latent_space_live_weights_rect_.reset();
        last_latent_space_correlation_clear_rect_.reset();
        last_latent_space_correlation_minus_rect_.reset();
        last_latent_space_correlation_plus_rect_.reset();
        last_latent_space_correlation_all_rect_.reset();
        last_latent_space_correlation_edge_hits_.clear();
        last_latent_space_neuron_edge_hits_.clear();
        last_latent_space_live_weight_edge_hits_.clear();
    }
    if (const auto control = std::atomic_load(&latent_space_control_))
        control->setViewActive(visible);
}

void Visualizer::renderLatentSpaceOverlay() {
    if (!window)
        return;
    const float screen_w = static_cast<float>(std::max(1, window_width));
    const float screen_h = static_cast<float>(std::max(1, window_height));
    const vizgfx::View old_view = window->getView();
    vizgfx::View screen_view(make_rect(0.f, 0.f, screen_w, screen_h));
    screen_view.setViewport(make_rect(0.f, 0.f, 1.f, 1.f));
    window->setView(screen_view);

    vizgfx::RectangleShape dim({screen_w, screen_h});
    dim.setFillColor(vizgfx::Color(4, 6, 12, 205));
    window->draw(dim);

    const float panel_w = std::max(240.f, std::min(1120.f, screen_w - 32.f));
    const float panel_h = std::max(240.f, std::min(820.f, screen_h - 32.f));
    const float left = (screen_w - panel_w) * 0.5f;
    const float top = (screen_h - panel_h) * 0.5f;
    vizgfx::RectangleShape panel({panel_w, panel_h});
    panel.setPosition({left, top});
    panel.setFillColor(vizgfx::Color(20, 24, 33, 250));
    panel.setOutlineColor(vizgfx::Color(173, 135, 220));
    panel.setOutlineThickness(2.f);
    window->draw(panel);

    last_latent_space_close_rect_ = make_rect(left + panel_w - 46.f, top + 12.f, 32.f, 26.f);
    vizgfx::RectangleShape close_button(last_latent_space_close_rect_->size);
    close_button.setPosition(last_latent_space_close_rect_->position);
    close_button.setFillColor(vizgfx::Color(82, 52, 62));
    close_button.setOutlineColor(vizgfx::Color(133, 100, 138));
    close_button.setOutlineThickness(1.f);
    window->draw(close_button);

    auto draw_text = [&](const std::string &value, float x, float y, unsigned size,
                         vizgfx::Color color, bool bold = false) {
        if (!font_loaded)
            return;
        vizgfx::Text text(font);
        text.setCharacterSize(size);
        text.setStyle(bold ? vizgfx::Text::Bold : vizgfx::Text::Regular);
        text.setFillColor(color);
        text.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        text.setPosition({x, y});
        window->draw(text);
    };
    auto wrap_text = [&](const std::string &value, float width, unsigned size) {
        std::vector<std::string> lines;
        std::string line;
        auto measure = [&](const std::string &candidate) {
            if (!font_loaded)
                return static_cast<float>(candidate.size()) * size * 0.6f;
            vizgfx::Text probe(font);
            probe.setCharacterSize(size);
            probe.setString(vizgfx::String::fromUtf8(candidate.begin(), candidate.end()));
            return probe.getLocalBounds().size.x;
        };
        std::istringstream paragraphs(value);
        std::string paragraph;
        while (std::getline(paragraphs, paragraph)) {
            std::istringstream words(paragraph);
            std::string word;
            while (words >> word) {
                const std::string candidate = line.empty() ? word : line + " " + word;
                if (measure(candidate) <= width) {
                    line = candidate;
                    continue;
                }
                if (!line.empty()) {
                    lines.push_back(std::move(line));
                    line.clear();
                }
                if (measure(word) <= width) {
                    line = word;
                    continue;
                }
                // Split long layer/tensor names only at UTF-8 boundaries.
                for (size_t offset = 0; offset < word.size();) {
                    const auto lead = static_cast<unsigned char>(word[offset]);
                    size_t bytes = lead < 0x80             ? 1
                                   : (lead & 0xe0) == 0xc0 ? 2
                                   : (lead & 0xf0) == 0xe0 ? 3
                                                           : 4;
                    bytes = std::min(bytes, word.size() - offset);
                    const std::string character = word.substr(offset, bytes);
                    if (!line.empty() && measure(line + character) > width) {
                        lines.push_back(std::move(line));
                        line.clear();
                    }
                    line += character;
                    offset += bytes;
                }
            }
            if (!line.empty()) {
                lines.push_back(std::move(line));
                line.clear();
            } else if (paragraph.empty())
                lines.emplace_back();
        }
        if (!line.empty() || lines.empty())
            lines.push_back(std::move(line));
        return lines;
    };
    auto draw_wrapped = [&](const std::string &value, float x, float y, float width, unsigned size,
                            vizgfx::Color color, bool bold = false) {
        const auto lines = wrap_text(value, width, size);
        for (const auto &line : lines) {
            draw_text(line, x, y, size, color, bold);
            y += static_cast<float>(size + 4);
        }
        return static_cast<float>(lines.size() * (size + 4));
    };
    const auto control = std::atomic_load(&latent_space_control_);
    const bool correlations =
        latent_space_export_rendering_
            ? latent_space_displayed_projection_->correlation_mode
            : control && control->correlations_enabled.load(std::memory_order_acquire);
    const bool neurons = latent_space_export_rendering_
                             ? latent_space_displayed_projection_->neuron_mode
                             : control && control->neurons_enabled.load(std::memory_order_acquire);
    const bool live_weights =
        latent_space_export_rendering_
            ? latent_space_displayed_projection_->live_weight_mode
            : control && control->live_weights_enabled.load(std::memory_order_acquire);
    const bool topology = neurons || live_weights;
    const auto latest_projection = latent_space_export_rendering_
                                       ? latent_space_displayed_projection_
                                   : control ? control->projectionSnapshot()
                                             : nullptr;
    // A mode switch must never relabel a preceding projection as a different diagnostic.
    const auto projection = latest_projection &&
                                    latest_projection->correlation_mode == correlations &&
                                    latest_projection->neuron_mode == neurons &&
                                    latest_projection->live_weight_mode == live_weights
                                ? latest_projection
                                : nullptr;
    const bool show_all_candidates = latent_space_correlation_show_all_candidates_;
    const std::vector<mimir::viz::LatentCorrelationEdge> empty_correlation_edges;
    const auto &correlation_edges =
        projection ? mimir::viz::correlationEdgesForDisplay(*projection, show_all_candidates)
                   : empty_correlation_edges;
    const auto identity =
        control ? control->modelIdentitySnapshot() : std::pair<std::string, std::string>{};
    const std::string model_name =
        projection && !projection->model_name.empty() ? projection->model_name : identity.first;
    const std::string architecture = projection && !projection->architecture.empty()
                                         ? projection->architecture
                                         : identity.second;
    std::string model_label = model_name.empty() ? architecture : model_name;
    if (!architecture.empty() && architecture != model_label)
        model_label += " (" + architecture + ")";
    draw_text("Projection 3D : " +
                  (model_label.empty() ? std::string("modèle courant") : model_label),
              left + 20.f, top + 13.f, 18, vizgfx::Color(205, 177, 244), true);
    if (projection && !latent_space_term_query_.empty()) {
        latent_space_selected_label_.clear();
        for (const auto &point : projection->points)
            if (point.token.id >= 0 &&
                (point.token.term.find(latent_space_term_query_) != std::string::npos ||
                 std::to_string(point.token.id) == latent_space_term_query_)) {
                latent_space_selected_label_ = point.label;
                break;
            }
    }
    draw_text(
        latent_space_term_editing_ ? "Terme capturé : " + latent_space_term_query_ +
                                         "_ · Entrée : choisir · Échap : annuler"
        : !latent_space_term_query_.empty()
            ? "Terme capturé : " + latent_space_term_query_ +
                  (latent_space_selected_label_.empty() ? " · aucun terme correspondant"
                                                        : " · F : centrer") +
                  " · T : changer · R : reset"
            : "T : terme · clic / F : centrer · droit/milieu : déplacer · glisser : tourner · molette : zoom · R : reset",
        left + 20.f, top + 42.f, 12, vizgfx::Color(188, 198, 213));

    last_latent_space_realtime_rect_ = make_rect(left + 20.f, top + 64.f, 142.f, 24.f);
    const bool realtime =
        latent_space_export_rendering_
            ? latent_space_displayed_realtime_
            : control && control->realtime_enabled.load(std::memory_order_acquire);
    const double capture_now =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!latent_space_export_rendering_ && live_weights && projection)
        updateLiveWeightDisplay(projection, realtime, capture_now);
    const bool live_weight_metrics =
        live_weights && projection && latent_space_live_weight_scene_.available;
    const bool realtime_available =
        latent_space_export_rendering_
            ? latent_space_displayed_available_
            : control && control->available.load(std::memory_order_acquire);
    const size_t collected_observations =
        latent_space_export_rendering_ ? latent_space_displayed_correlation_observations_
        : control ? control->correlation_observations.load(std::memory_order_acquire)
                  : 0;
    vizgfx::RectangleShape realtime_box({16.f, 16.f});
    realtime_box.setPosition({left + 21.f, top + 68.f});
    realtime_box.setFillColor(realtime ? vizgfx::Color(66, 114, 146) : vizgfx::Color(31, 38, 50));
    realtime_box.setOutlineColor(realtime_available ? vizgfx::Color(153, 180, 211)
                                                    : vizgfx::Color(83, 91, 105));
    realtime_box.setOutlineThickness(1.f);
    window->draw(realtime_box);
    if (realtime)
        draw_text("×", left + 23.f, top + 64.f, 17, vizgfx::Color(228, 241, 249), true);
    draw_text("Temps réel", left + 45.f, top + 66.f, 12,
              realtime_available ? vizgfx::Color(214, 225, 238) : vizgfx::Color(123, 134, 151),
              true);
    draw_text("Selon les étapes du modèle", left + 178.f, top + 68.f, 11,
              vizgfx::Color(157, 177, 199));

    float controls_x = left + 20.f, controls_y = top + 92.f;
    auto control_rect = [&](float width) {
        if (controls_x > left + 20.f && controls_x + width > left + panel_w - 20.f) {
            controls_x = left + 20.f;
            controls_y += 28.f;
        }
        const auto rect = make_rect(controls_x, controls_y, width, 24.f);
        controls_x += width + 8.f;
        return rect;
    };
    last_latent_space_correlations_rect_ = control_rect(208.f);
    const auto correlation_box = *last_latent_space_correlations_rect_;
    vizgfx::RectangleShape correlation_check({16.f, 16.f});
    correlation_check.setPosition(
        {correlation_box.position.x + 1.f, correlation_box.position.y + 4.f});
    correlation_check.setFillColor(correlations ? vizgfx::Color(66, 114, 146)
                                                : vizgfx::Color(31, 38, 50));
    correlation_check.setOutlineColor(realtime_available ? vizgfx::Color(153, 180, 211)
                                                         : vizgfx::Color(83, 91, 105));
    correlation_check.setOutlineThickness(1.f);
    window->draw(correlation_check);
    if (correlations)
        draw_text("×", correlation_box.position.x + 3.f, correlation_box.position.y, 17,
                  vizgfx::Color(228, 241, 249), true);
    draw_text("Corrélations du corpus", correlation_box.position.x + 25.f,
              correlation_box.position.y + 2.f, 12,
              realtime_available ? vizgfx::Color(214, 225, 238) : vizgfx::Color(123, 134, 151),
              true);
    last_latent_space_neurons_rect_ = control_rect(222.f);
    const auto neuron_box = *last_latent_space_neurons_rect_;
    vizgfx::RectangleShape neuron_check({16.f, 16.f});
    neuron_check.setPosition({neuron_box.position.x + 1.f, neuron_box.position.y + 4.f});
    neuron_check.setFillColor(neurons ? vizgfx::Color(66, 114, 146) : vizgfx::Color(31, 38, 50));
    neuron_check.setOutlineColor(realtime_available ? vizgfx::Color(153, 180, 211)
                                                    : vizgfx::Color(83, 91, 105));
    neuron_check.setOutlineThickness(1.f);
    window->draw(neuron_check);
    if (neurons)
        draw_text("×", neuron_box.position.x + 3.f, neuron_box.position.y, 17,
                  vizgfx::Color(228, 241, 249), true);
    draw_text("Répartition des neurones", neuron_box.position.x + 25.f, neuron_box.position.y + 2.f,
              12, realtime_available ? vizgfx::Color(214, 225, 238) : vizgfx::Color(123, 134, 151),
              true);
    last_latent_space_live_weights_rect_ = control_rect(184.f);
    const auto live_weights_box = *last_latent_space_live_weights_rect_;
    vizgfx::RectangleShape live_weights_check({16.f, 16.f});
    live_weights_check.setPosition(
        {live_weights_box.position.x + 1.f, live_weights_box.position.y + 4.f});
    live_weights_check.setFillColor(live_weights ? vizgfx::Color(66, 114, 146)
                                                 : vizgfx::Color(31, 38, 50));
    live_weights_check.setOutlineColor(realtime_available ? vizgfx::Color(153, 180, 211)
                                                          : vizgfx::Color(83, 91, 105));
    live_weights_check.setOutlineThickness(1.f);
    window->draw(live_weights_check);
    if (live_weights)
        draw_text("×", live_weights_box.position.x + 3.f, live_weights_box.position.y, 17,
                  vizgfx::Color(228, 241, 249), true);
    draw_text(
        "Poids actifs (DL)", live_weights_box.position.x + 25.f, live_weights_box.position.y + 2.f,
        12, realtime_available ? vizgfx::Color(214, 225, 238) : vizgfx::Color(123, 134, 151), true);
    last_latent_space_correlation_all_rect_ = control_rect(230.f);
    const auto all_candidates_box = *last_latent_space_correlation_all_rect_;
    vizgfx::RectangleShape all_candidates_check({16.f, 16.f});
    all_candidates_check.setPosition(
        {all_candidates_box.position.x + 1.f, all_candidates_box.position.y + 4.f});
    all_candidates_check.setFillColor(show_all_candidates && correlations
                                          ? vizgfx::Color(66, 114, 146)
                                          : vizgfx::Color(31, 38, 50));
    all_candidates_check.setOutlineColor(correlations ? vizgfx::Color(153, 180, 211)
                                                      : vizgfx::Color(83, 91, 105));
    all_candidates_check.setOutlineThickness(1.f);
    window->draw(all_candidates_check);
    if (show_all_candidates)
        draw_text("×", all_candidates_box.position.x + 3.f, all_candidates_box.position.y, 17,
                  correlations ? vizgfx::Color(228, 241, 249) : vizgfx::Color(83, 91, 105), true);
    draw_text("Tous les candidats valides", all_candidates_box.position.x + 25.f,
              all_candidates_box.position.y + 2.f, 12,
              correlations ? vizgfx::Color(214, 225, 238) : vizgfx::Color(123, 134, 151), true);
    const auto threshold_rect = control_rect(82.f);
    std::ostringstream threshold_label;
    threshold_label << "|r| ≥ " << std::fixed << std::setprecision(2)
                    << (show_all_candidates
                            ? float(mimir::viz::LatentCorrelationWindow::min_edge_correlation)
                            : latent_space_correlation_threshold_);
    draw_text(threshold_label.str(), threshold_rect.position.x, threshold_rect.position.y + 3.f, 12,
              correlations && !show_all_candidates ? vizgfx::Color(214, 225, 238)
                                                   : vizgfx::Color(123, 134, 151));
    auto draw_control_button = [&](const vizgfx::FloatRect &rect, const std::string &label,
                                   bool enabled = true) {
        enabled = enabled && correlations;
        vizgfx::RectangleShape button(rect.size);
        button.setPosition(rect.position);
        button.setFillColor(enabled ? vizgfx::Color(43, 64, 83) : vizgfx::Color(31, 38, 50));
        button.setOutlineColor(enabled ? vizgfx::Color(109, 141, 169) : vizgfx::Color(65, 75, 89));
        button.setOutlineThickness(1.f);
        window->draw(button);
        draw_text(label, rect.position.x + 8.f, rect.position.y + 3.f, 12,
                  enabled ? vizgfx::Color(223, 233, 244) : vizgfx::Color(123, 134, 151), true);
    };
    last_latent_space_correlation_minus_rect_ = control_rect(26.f);
    last_latent_space_correlation_plus_rect_ = control_rect(26.f);
    last_latent_space_correlation_clear_rect_ = control_rect(72.f);
    draw_control_button(*last_latent_space_correlation_minus_rect_, "−", !show_all_candidates);
    draw_control_button(*last_latent_space_correlation_plus_rect_, "+", !show_all_candidates);
    draw_control_button(*last_latent_space_correlation_clear_rect_, "Effacer");

    const bool organic =
        latent_space_export_rendering_ ? latent_space_displayed_organic_ : latent_space_organic_;
    last_latent_space_organic_rect_ = control_rect(160.f);
    vizgfx::RectangleShape organic_button(last_latent_space_organic_rect_->size);
    organic_button.setPosition(last_latent_space_organic_rect_->position);
    organic_button.setFillColor(organic ? vizgfx::Color(55, 100, 83) : vizgfx::Color(31, 38, 50));
    window->draw(organic_button);
    draw_text(std::string(organic ? "✓ " : "") + "Organique [O]",
              last_latent_space_organic_rect_->position.x + 6.f,
              last_latent_space_organic_rect_->position.y + 3.f, 12, vizgfx::Color(223, 233, 244));
    last_latent_space_brain_rect_ = control_rect(156.f);
    vizgfx::RectangleShape brain_button(last_latent_space_brain_rect_->size);
    brain_button.setPosition(last_latent_space_brain_rect_->position);
    brain_button.setFillColor(organic && live_weights ? vizgfx::Color(55, 100, 83)
                                                      : vizgfx::Color(31, 38, 50));
    window->draw(brain_button);
    draw_text("Réseau vivant [B]", last_latent_space_brain_rect_->position.x + 6.f,
              last_latent_space_brain_rect_->position.y + 3.f, 12, vizgfx::Color(223, 233, 244));
    const bool heatspots = latent_space_export_rendering_ ? latent_space_displayed_heatspots_
                                                          : latent_space_heatspots_;
    const bool synapses =
        latent_space_export_rendering_ ? latent_space_displayed_synapses_ : latent_space_synapses_;
    last_latent_space_synapses_rect_ = control_rect(156.f);
    vizgfx::RectangleShape synapse_button(last_latent_space_synapses_rect_->size);
    synapse_button.setPosition(last_latent_space_synapses_rect_->position);
    synapse_button.setFillColor(synapses ? vizgfx::Color(68, 91, 125) : vizgfx::Color(31, 38, 50));
    window->draw(synapse_button);
    draw_text(std::string(synapses ? "✓ " : "") + "Synapses [S]",
              last_latent_space_synapses_rect_->position.x + 6.f,
              last_latent_space_synapses_rect_->position.y + 3.f, 12, vizgfx::Color(223, 233, 244));
    last_latent_space_heatspots_rect_ = control_rect(156.f);
    vizgfx::RectangleShape heatspot_button(last_latent_space_heatspots_rect_->size);
    heatspot_button.setPosition(last_latent_space_heatspots_rect_->position);
    heatspot_button.setFillColor(heatspots ? vizgfx::Color(125, 64, 40)
                                           : vizgfx::Color(31, 38, 50));
    window->draw(heatspot_button);
    draw_text(std::string(heatspots ? "✓ " : "") + "Heatspots [H]",
              last_latent_space_heatspots_rect_->position.x + 6.f,
              last_latent_space_heatspots_rect_->position.y + 3.f, 12,
              vizgfx::Color(223, 233, 244));
    last_latent_space_export_rect_ = control_rect(132.f);
    const bool export_available = projection && !projection->points.empty() &&
                                  (!projection->correlation_mode || projection->correlation_ready);
    if (!latent_space_export_rendering_ && export_available &&
        latent_space_export_status_.rfind("Export indisponible", 0) == 0)
        latent_space_export_status_.clear();
    vizgfx::RectangleShape export_button(last_latent_space_export_rect_->size);
    export_button.setPosition(last_latent_space_export_rect_->position);
    export_button.setFillColor(export_available ? vizgfx::Color(42, 91, 115)
                                                : vizgfx::Color(31, 38, 50));
    export_button.setOutlineColor(export_available ? vizgfx::Color(109, 166, 184)
                                                   : vizgfx::Color(65, 75, 89));
    export_button.setOutlineThickness(1.f);
    window->draw(export_button);
    draw_text("Exporter 3D [X]", last_latent_space_export_rect_->position.x + 8.f,
              last_latent_space_export_rect_->position.y + 3.f, 12,
              export_available ? vizgfx::Color(223, 233, 244) : vizgfx::Color(123, 134, 151), true);
    if (!latent_space_export_status_.empty()) {
        controls_y += 28.f;
        const float height = draw_wrapped(latent_space_export_status_, left + 20.f, controls_y,
                                          panel_w - 40.f, 11, vizgfx::Color(166, 207, 224));
        controls_y += std::max(0.f, height - 24.f);
    }

    const std::array<std::pair<mimir::viz::LatentVectorGroup, std::string>, 13> legend{
        {{mimir::viz::LatentVectorGroup::TokenEmbedding, "Tokens"},
         {mimir::viz::LatentVectorGroup::AttentionWeight, "Attention"},
         {mimir::viz::LatentVectorGroup::FeedForwardWeight, "MLP"},
         {mimir::viz::LatentVectorGroup::LatentDownWeight, "Latent down"},
         {mimir::viz::LatentVectorGroup::LatentUpWeight, "Latent up"},
         {mimir::viz::LatentVectorGroup::NormWeight, "Normes"},
         {mimir::viz::LatentVectorGroup::SequenceActivation, "Positions"},
         {mimir::viz::LatentVectorGroup::ParameterWeight, "Paramètres"},
         {mimir::viz::LatentVectorGroup::ConvolutionWeight, "Convolutions"},
         {mimir::viz::LatentVectorGroup::RecurrentWeight, "Récurrent"},
         {mimir::viz::LatentVectorGroup::OutputWeight, "Sortie"},
         {mimir::viz::LatentVectorGroup::LayerActivation, "Activations"},
         {mimir::viz::LatentVectorGroup::LatentActivation, "Latent"}}};
    std::vector<std::pair<mimir::viz::LatentVectorGroup, std::string>> visible_legend;
    size_t legend_rows = 1;
    float legend_width = 0.f;
    if (projection && !correlations && !topology)
        for (const auto &item : legend) {
            if (std::none_of(projection->points.begin(), projection->points.end(),
                             [&](const auto &point) { return point.group == item.first; }))
                continue;
            const float width = item.second.size() * 7.f + 35.f;
            if (legend_width > 0.f && legend_width + width > panel_w - 44.f) {
                ++legend_rows;
                legend_width = 0.f;
            }
            visible_legend.push_back(item);
            legend_width += width;
        }
    const float extra_legend_height = 16.f * static_cast<float>(legend_rows - 1);

    size_t live_positive = 0, live_negative = 0, live_zero = 0, live_changed = 0, live_compared = 0,
           live_unmapped = 0;
    double live_max_abs = 0., live_max_delta = 0.;
    if (projection && live_weights)
        for (const auto &coefficient : projection->live_weight_coefficients) {
            if (!std::isfinite(coefficient.value))
                continue;
            if (coefficient.value > 0.f)
                ++live_positive;
            else if (coefficient.value < 0.f)
                ++live_negative;
            else
                ++live_zero;
            live_max_abs = std::max(live_max_abs, std::abs(static_cast<double>(coefficient.value)));
            if (!coefficient.mapped)
                ++live_unmapped;
            if (coefficient.has_delta && std::isfinite(coefficient.delta)) {
                ++live_compared;
                if (coefficient.delta != 0.)
                    ++live_changed;
                live_max_delta = std::max(live_max_delta, std::abs(coefficient.delta));
            }
        }
    std::vector<std::string> neuron_footer;
    float neuron_footer_height = 16.f;
    if (neurons) {
        neuron_footer.push_back("X : profondeur du graphe · Y/Z : grille des unités par couche");
        std::ostringstream counts;
        counts << (projection ? projection->neuron_total_layers : 0) << " couches et entrées · "
               << (projection ? projection->neuron_total_units : 0) << " unités connues · "
               << (projection ? projection->points.size() : 0) << " points affichés · "
               << (projection ? projection->neuron_links.size() : 0) << " liens de flux affichés";
        neuron_footer.push_back(counts.str());
        std::ostringstream coverage;
        coverage << "Pas optimiseur " << (projection ? projection->optimizer_step : 0) << " · "
                 << (projection ? projection->neuron_unknown_layers : 0)
                 << " couches de dimension inconnue · "
                 << (projection && projection->neuron_sampling ? "échantillonnage actif"
                                                               : "unités non sous-échantillonnées");
        neuron_footer.push_back(coverage.str());
        neuron_footer.push_back(
            "Couleurs : couches · cyan clair : entrées · contour jaune : canaux · gris : opérations et flux structurels agrégés.");
        neuron_footer.push_back(
            "Disposition du graphe, sans coordonnées physiques ou sémantiques apprises. Les liens gris ne représentent pas les forces des synapses.");
        for (const auto &line : neuron_footer)
            neuron_footer_height +=
                static_cast<float>(wrap_text(line, panel_w - 44.f, 11).size() * 15 + 4);
    }
    std::vector<std::string> live_weight_footer;
    float live_weight_footer_height = 16.f;
    if (live_weights) {
        live_weight_footer.push_back(
            live_weight_metrics
                ? "Structure mesurée · X : profondeur · Y : profil des poids · Z : amplitude / variation"
                : "Structure seule : aucun coefficient associé disponible · X : profondeur · Y/Z : grille des unités");
        std::ostringstream counts;
        counts << (projection ? projection->neuron_total_layers : 0) << " couches et entrées · "
               << (projection ? projection->live_weight_coefficients.size() : 0) << '/'
               << (projection ? projection->live_weight_total_parameters : 0)
               << " coefficients capturés · "
               << (projection ? projection->live_weight_links.size() : 0) << " liens pondérés · "
               << live_unmapped << " coefficients sans liaison neuronale établie";
        live_weight_footer.push_back(counts.str());
        std::ostringstream steps;
        steps << "Pas optimiseur " << (projection ? projection->optimizer_step : 0);
        if (projection && projection->live_weight_baseline_available)
            steps << " · variations depuis le pas " << projection->live_weight_previous_step;
        else
            steps << " · première capture : référence de variation indisponible";
        steps << " · " << live_changed << '/' << live_compared
              << " coefficients comparés ont changé";
        live_weight_footer.push_back(steps.str());
        std::ostringstream signs;
        signs << "Positifs " << live_positive << " · négatifs " << live_negative << " · nuls "
              << live_zero << " · non finis exclus "
              << (projection ? projection->live_weight_nonfinite : 0) << " · couches indisponibles "
              << (projection ? projection->live_weight_skipped_layers : 0)
              << " · couches partageant des poids "
              << (projection ? projection->live_weight_shared_layers : 0);
        live_weight_footer.push_back(signs.str());
        if (heatspots)
            live_weight_footer.push_back(
                "Heatspots : bleu/vert → jaune → rouge · pics locaux des variations |Δw| relatives; les zones faibles ne s’additionnent pas. Aucun point chaud sans variation mesurée.");
        if (synapses)
            live_weight_footer.push_back(
                "Synapses : marqueurs à contour violet sur les liaisons vérifiées ; chaque repère identifie un coefficient. Les biais restent des paramètres locaux.");
        live_weight_footer.push_back(
            "La forme suit les coefficients capturés et leurs variations ; transitions lissées entre captures. Sans mesure, le placement reste structurel.");
        if (organic)
            live_weight_footer.push_back(
                "Style organique : ramifications décoratives · halos : variations mesurées des poids, pas des décharges biologiques.");
        live_weight_footer.push_back(
            "Cyan : w > 0 · orange : w < 0 · gris : w = 0 · épaisseur et lumière : |w| · halo jaune : variation mesurée Δw ≠ 0.");
        live_weight_footer.push_back(
            std::string(realtime
                            ? "Actualisation active, captures espacées d’au moins 250 ms. "
                            : "Vue figée ; activez Temps réel ou actualisez depuis Pilotage. ") +
            (projection && projection->live_weight_sampled ? "Échantillonnage actif. " : "") +
            "Liens gris : flux entre couches ; les poids décrivent des paramètres, pas les activations d’un forward.");
        for (const auto &line : live_weight_footer)
            live_weight_footer_height +=
                static_cast<float>(wrap_text(line, panel_w - 44.f, 11).size() * 15 + 4);
    }
    const float canvas_top = controls_y + 32.f;
    const float footer_height = correlations   ? 182.f
                                : live_weights ? live_weight_footer_height
                                : neurons      ? neuron_footer_height
                                               : 104.f + extra_legend_height;
    last_latent_space_canvas_rect_ =
        make_rect(left + 20.f, canvas_top, panel_w - 40.f,
                  std::max(40.f, top + panel_h - canvas_top - footer_height));
    vizgfx::RectangleShape canvas(last_latent_space_canvas_rect_.size);
    canvas.setPosition(last_latent_space_canvas_rect_.position);
    canvas.setFillColor(vizgfx::Color(13, 17, 25));
    canvas.setOutlineColor(vizgfx::Color(62, 72, 90));
    canvas.setOutlineThickness(1.f);
    window->draw(canvas);
    last_latent_space_point_hits_.clear();
    last_latent_space_synapse_hits_.clear();
    last_latent_space_correlation_edge_hits_.clear();
    last_latent_space_neuron_edge_hits_.clear();
    last_latent_space_live_weight_edge_hits_.clear();

    auto live_weight_color = [&](float value) {
        const double relative =
            live_max_abs > 0. ? std::sqrt(std::abs(static_cast<double>(value)) / live_max_abs) : 0.;
        const auto alpha = static_cast<uint8_t>(65. + 175. * std::clamp(relative, 0., 1.));
        return value > 0.f   ? vizgfx::Color(75, 208, 235, alpha)
               : value < 0.f ? vizgfx::Color(246, 150, 76, alpha)
                             : vizgfx::Color(142, 151, 167, 120);
    };
    const auto group_color = [](mimir::viz::LatentVectorGroup group) {
        switch (group) {
        case mimir::viz::LatentVectorGroup::TokenEmbedding:
            return vizgfx::Color(67, 202, 220);
        case mimir::viz::LatentVectorGroup::AttentionWeight:
            return vizgfx::Color(242, 170, 78);
        case mimir::viz::LatentVectorGroup::FeedForwardWeight:
            return vizgfx::Color(235, 112, 97);
        case mimir::viz::LatentVectorGroup::LatentDownWeight:
            return vizgfx::Color(174, 120, 231);
        case mimir::viz::LatentVectorGroup::LatentUpWeight:
            return vizgfx::Color(227, 107, 190);
        case mimir::viz::LatentVectorGroup::NormWeight:
            return vizgfx::Color(136, 166, 245);
        case mimir::viz::LatentVectorGroup::SequenceActivation:
            return vizgfx::Color(103, 218, 133);
        case mimir::viz::LatentVectorGroup::ParameterWeight:
            return vizgfx::Color(190, 193, 214);
        case mimir::viz::LatentVectorGroup::ConvolutionWeight:
            return vizgfx::Color(241, 191, 85);
        case mimir::viz::LatentVectorGroup::RecurrentWeight:
            return vizgfx::Color(112, 185, 227);
        case mimir::viz::LatentVectorGroup::OutputWeight:
            return vizgfx::Color(234, 136, 190);
        case mimir::viz::LatentVectorGroup::LayerActivation:
            return vizgfx::Color(123, 213, 165);
        case mimir::viz::LatentVectorGroup::LatentActivation:
            return vizgfx::Color(185, 149, 239);
        }
        return vizgfx::Color(220, 220, 220);
    };

    size_t hovered_index = std::numeric_limits<size_t>::max();
    size_t hovered_synapse = std::numeric_limits<size_t>::max();
    mimir::viz::SynapseScene synapse_scene;
    size_t hovered_edge_index = std::numeric_limits<size_t>::max();
    int hovered_edge_kind = 0; // 1: Pearson, 2: routing, 3: learned coefficient.
    float hovered_distance = 100.f;
    std::vector<std::array<float, 3>> frame_positions;
    uint64_t frame_geometry_revision = 0;
    if (projection && !projection->points.empty() &&
        (!correlations || projection->correlation_ready)) {
        const auto &canvas_rect = last_latent_space_canvas_rect_;
        const auto clip_rect = make_rect(canvas_rect.position.x + 1.f, canvas_rect.position.y + 1.f,
                                         std::max(1.f, canvas_rect.size.x - 2.f),
                                         std::max(1.f, canvas_rect.size.y - 2.f));
        vizgfx::View canvas_view(clip_rect);
        canvas_view.setViewport(
            make_rect(clip_rect.position.x / screen_w, clip_rect.position.y / screen_h,
                      clip_rect.size.x / screen_w, clip_rect.size.y / screen_h));
        window->setView(canvas_view);
        const float cy = std::cos(latent_space_yaw_);
        const float sy = std::sin(latent_space_yaw_);
        const float cp = std::cos(latent_space_pitch_);
        const float sp = std::sin(latent_space_pitch_);
        const float center_x = last_latent_space_canvas_rect_.position.x +
                               last_latent_space_canvas_rect_.size.x * (0.5f + latent_space_pan_.x);
        const float center_y = last_latent_space_canvas_rect_.position.y +
                               last_latent_space_canvas_rect_.size.y * (0.5f + latent_space_pan_.y);
        const float base_scale =
            std::min(last_latent_space_canvas_rect_.size.x, last_latent_space_canvas_rect_.size.y) *
            0.21f * latent_space_zoom_;
        struct ScreenPoint {
            float x;
            float y;
            float depth;
        };
        std::vector<ScreenPoint> screen_points;
        screen_points.reserve(projection->points.size());
        auto transform = [&](const std::array<float, 3> &point) {
            const float x = point[0] * cy - point[2] * sy;
            const float z = point[0] * sy + point[2] * cy;
            const float y = point[1] * cp - z * sp;
            const float depth = point[1] * sp + z * cp;
            const float perspective = 4.5f / std::max(1.4f, 6.0f + depth);
            return ScreenPoint{center_x + x * base_scale * perspective,
                               center_y - y * base_scale * perspective, depth};
        };
        auto draw_axis = [&](std::array<float, 3> endpoint, vizgfx::Color color,
                             const std::string &label) {
            const auto origin = transform({{0.f, 0.f, 0.f}});
            const auto end = transform(endpoint);
            vizgfx::VertexArray axis(vizgfx::PrimitiveType::LineStrip, 2);
            axis[0].position = {origin.x, origin.y};
            axis[0].color = color;
            axis[1].position = {end.x, end.y};
            axis[1].color = color;
            window->draw(axis);
            draw_text(label, end.x + 5.f, end.y - 8.f, 11, color, true);
        };
        draw_axis({{2.8f, 0.f, 0.f}}, vizgfx::Color(230, 105, 105),
                  topology ? "Profondeur" : "PC1");
        draw_axis({{0.f, 2.8f, 0.f}}, vizgfx::Color(105, 215, 135),
                  live_weight_metrics ? "Profil poids"
                  : topology          ? "Unités Y"
                                      : "PC2");
        draw_axis({{0.f, 0.f, 2.8f}}, vizgfx::Color(105, 160, 235),
                  live_weight_metrics ? "Amplitude / Δ"
                  : topology          ? "Unités Z"
                                      : "PC3");

        const double organic_now = capture_now;
        if (!latent_space_export_rendering_ && projection != latent_space_displayed_projection_)
            latent_space_organic_capture_time_ = organic_now;
        const float organic_age =
            static_cast<float>(organic_now - latent_space_organic_capture_time_);
        const bool animate_plasticity = organic && live_weights && realtime &&
                                        !latent_space_export_rendering_ && organic_age >= 0.f &&
                                        organic_age < 1.f;
        size_t organic_pulses = 0;
        const auto organic_scene = (organic || heatspots)
                                       ? mimir::viz::buildOrganicNetworkScene(*projection)
                                       : mimir::viz::OrganicNetworkScene{};
        if (live_weights) {
            frame_positions = latent_space_export_rendering_ ? latent_space_displayed_positions_
                                                             : latent_space_live_weight_positions_;
            frame_geometry_revision = latent_space_export_rendering_
                                          ? latent_space_displayed_geometry_revision_
                                          : latent_space_live_weight_geometry_revision_;
        } else {
            frame_positions.reserve(projection->points.size());
            for (size_t i = 0; i < projection->points.size(); ++i)
                frame_positions.push_back(organic ? organic_scene.positions[i]
                                                  : projection->points[i].position);
        }
        for (const auto &position : frame_positions)
            screen_points.push_back(transform(position));
        if (synapses && live_weights)
            synapse_scene = mimir::viz::buildSynapseScene(*projection, frame_positions);
        if (heatspots && live_weights) {
            const std::array<float, 7> key{{latent_space_yaw_, latent_space_pitch_,
                                            latent_space_zoom_, clip_rect.size.x, clip_rect.size.y,
                                            latent_space_pan_.x, latent_space_pan_.y}};
            bool ready = true;
            if (projection != latent_space_heatspot_cached_projection_ ||
                key != latent_space_heatspot_cache_key_ ||
                organic != latent_space_heatspot_cached_organic_ ||
                frame_geometry_revision != latent_space_heatspot_cached_geometry_revision_) {
                std::vector<mimir::viz::HeatspotSample> samples;
                samples.reserve(screen_points.size());
                for (size_t i = 0; i < screen_points.size(); ++i)
                    if (organic_scene.plasticity[i] > 0.f)
                        samples.push_back(
                            {(screen_points[i].x - clip_rect.position.x) / clip_rect.size.x,
                             (screen_points[i].y - clip_rect.position.y) / clip_rect.size.y,
                             organic_scene.plasticity[i]});
                const auto map = mimir::viz::buildHeatspots(samples);
                vizgfx::Image image({map.width, map.height}, vizgfx::Color(0, 0, 0, 0));
                for (unsigned y = 0; y < map.height; ++y)
                    for (unsigned x = 0; x < map.width; ++x) {
                        const auto c = mimir::viz::heatspotColor(map.values[y * map.width + x]);
                        image.setPixel({x, y}, vizgfx::Color(c[0], c[1], c[2], c[3]));
                    }
                ready = latent_space_heatspot_texture_.loadFromImage(image);
                if (ready) {
                    latent_space_heatspot_texture_.setSmooth(true);
                    latent_space_heatspot_cached_projection_ = projection;
                    latent_space_heatspot_cache_key_ = key;
                    latent_space_heatspot_cached_geometry_revision_ = frame_geometry_revision;
                    latent_space_heatspot_cached_organic_ = organic;
                }
            }
            if (ready) {
                vizgfx::Sprite sprite(latent_space_heatspot_texture_);
                sprite.setPosition(clip_rect.position);
                sprite.setScale({clip_rect.size.x / mimir::viz::HeatspotMap::width,
                                 clip_rect.size.y / mimir::viz::HeatspotMap::height});
                window->draw(sprite);
            }
        }
        float closest_edge_distance = 25.f;
        std::vector<vizgfx::Vertex> network_strokes;
        auto append_stroke_vertex = [&](vizgfx::Vector2f position, vizgfx::Color color) {
            vizgfx::Vertex vertex;
            vertex.position = position;
            vertex.color = color;
            network_strokes.push_back(vertex);
        };
        auto clip_link_segment = [&](vizgfx::Vector2f &start, vizgfx::Vector2f &end) {
            if (!std::isfinite(start.x) || !std::isfinite(start.y) || !std::isfinite(end.x) ||
                !std::isfinite(end.y))
                return false;
            const auto original_start = start;
            const float dx = end.x - start.x, dy = end.y - start.y;
            float enter = 0.f, leave = 1.f;
            auto clip = [&](float p, float q) {
                if (std::abs(p) < 1e-8f)
                    return q >= 0.f;
                const float ratio = q / p;
                if (p < 0.f) {
                    if (ratio > leave)
                        return false;
                    enter = std::max(enter, ratio);
                } else {
                    if (ratio < enter)
                        return false;
                    leave = std::min(leave, ratio);
                }
                return true;
            };
            if (!clip(-dx, start.x - clip_rect.position.x) ||
                !clip(dx, clip_rect.position.x + clip_rect.size.x - start.x) ||
                !clip(-dy, start.y - clip_rect.position.y) ||
                !clip(dy, clip_rect.position.y + clip_rect.size.y - start.y))
                return false;
            start = {original_start.x + enter * dx, original_start.y + enter * dy};
            end = {original_start.x + leave * dx, original_start.y + leave * dy};
            return true;
        };
        auto draw_link = [&](size_t index, size_t source, size_t target, vizgfx::Color color,
                             std::vector<LatentSpaceEdgeHit> &hits, float thickness = 1.f,
                             float glow = 0.f) {
            if (source >= screen_points.size() || target >= screen_points.size())
                return;
            const auto &first = screen_points[source];
            const auto &second = screen_points[target];
            // Keep drawing and hover segments inside the canvas, even when
            // both endpoints have left it after a zoom or camera rotation.
            vizgfx::Vector2f start{first.x, first.y}, end{second.x, second.y};
            if (!clip_link_segment(start, end))
                return;
            const bool curved =
                organic && !(synapses && &hits == &last_latent_space_live_weight_edge_hits_);
            auto stroke = [&](vizgfx::Color stroke_color, float width) {
                const float sx = end.x - start.x, sy = end.y - start.y;
                const float length = std::sqrt(sx * sx + sy * sy);
                const float nx = length > 1e-6f ? -sy / length : 0.f;
                const float ny = length > 1e-6f ? sx / length : 0.f;
                const int strokes =
                    std::max(1, static_cast<int>(std::ceil(std::clamp(width, 1.f, 7.f))));
                // Parallel line strips work with every Viz graphics adapter.
                for (int offset = 0; offset < strokes; ++offset) {
                    const float distance = float(offset) - float(strokes - 1) * .5f;
                    vizgfx::Vector2f stroke_start{start.x + nx * distance, start.y + ny * distance};
                    vizgfx::Vector2f stroke_end{end.x + nx * distance, end.y + ny * distance};
                    if (!clip_link_segment(stroke_start, stroke_end))
                        continue;
                    if (!network_strokes.empty()) {
                        // Zero-length color changes isolate consecutive strokes.
                        // The connector itself has zero alpha at both ends.
                        const auto previous_end = network_strokes.back().position;
                        append_stroke_vertex(previous_end, vizgfx::Color(0, 0, 0, 0));
                        append_stroke_vertex(stroke_start, vizgfx::Color(0, 0, 0, 0));
                    }
                    append_stroke_vertex(stroke_start, stroke_color);
                    if (curved) {
                        const float bend = std::min(24.f, length * .14f);
                        for (int part = 1; part < 12; ++part) {
                            const float t = float(part) / 12.f;
                            append_stroke_vertex(
                                {stroke_start.x + (stroke_end.x - stroke_start.x) * t +
                                     nx * bend * (4.f * t * (1.f - t)),
                                 stroke_start.y + (stroke_end.y - stroke_start.y) * t +
                                     ny * bend * (4.f * t * (1.f - t))},
                                stroke_color);
                        }
                    }
                    append_stroke_vertex(stroke_end, stroke_color);
                }
            };
            if (glow > 0.f)
                stroke(
                    vizgfx::Color(255, 224, 111,
                                  static_cast<uint8_t>(70.f + 90.f * std::clamp(glow, 0.f, 1.f))),
                    thickness + 2.f);
            stroke(color, thickness);
            const auto original_start = start;
            const float edge_dx = end.x - start.x, edge_dy = end.y - start.y;
            const float edge_length = std::hypot(edge_dx, edge_dy);
            const float bend = curved ? std::min(24.f, edge_length * .14f) : 0.f;
            const int parts = curved ? 12 : 1;
            for (int part = 1; part <= parts; ++part) {
                const float t = float(part) / float(parts), curve = 4.f * t * (1.f - t) * bend;
                end = {original_start.x + edge_dx * t -
                           (edge_length > 0.f ? edge_dy / edge_length : 0.f) * curve,
                       original_start.y + edge_dy * t +
                           (edge_length > 0.f ? edge_dx / edge_length : 0.f) * curve};
                hits.push_back({start, end, index});
                if (clip_rect.contains(picker_mouse_)) {
                    const float sx = end.x - start.x, sy = end.y - start.y;
                    const float length = sx * sx + sy * sy;
                    const float along = length > 1e-8f
                                            ? std::clamp(((picker_mouse_.x - start.x) * sx +
                                                          (picker_mouse_.y - start.y) * sy) /
                                                             length,
                                                         0.f, 1.f)
                                            : 0.f;
                    const float hx = picker_mouse_.x - start.x - along * sx;
                    const float hy = picker_mouse_.y - start.y - along * sy;
                    const float distance = hx * hx + hy * hy;
                    if (distance <= closest_edge_distance) {
                        closest_edge_distance = distance;
                        hovered_edge_index = index;
                        hovered_edge_kind = &hits == &last_latent_space_live_weight_edge_hits_ ? 3
                                            : &hits == &last_latent_space_neuron_edge_hits_    ? 2
                                                                                               : 1;
                    }
                }
                start = end;
            }
        };
        if (!topology && !correlations)
            for (size_t source = 0; source < projection->points.size(); ++source) {
                const auto &point = projection->points[source];
                const auto &start_point = screen_points[source];
                const bool inspect = point.label == latent_space_selected_label_ ||
                                     (clip_rect.contains(picker_mouse_) &&
                                      std::hypot(start_point.x - picker_mouse_.x,
                                                 start_point.y - picker_mouse_.y) < 10.f);
                if (!inspect || point.token.id < 0)
                    continue;
                for (const auto &neighbor : point.token.neighbors) {
                    if (neighbor.point >= screen_points.size())
                        continue;
                    const auto &target = screen_points[neighbor.point];
                    vizgfx::Vector2f first{start_point.x, start_point.y}, last{target.x, target.y};
                    if (!clip_link_segment(first, last))
                        continue;
                    vizgfx::VertexArray line(vizgfx::PrimitiveType::LineStrip, 2);
                    line[0].position = first;
                    line[1].position = last;
                    line[0].color = line[1].color = vizgfx::Color(116, 214, 238, 195);
                    window->draw(line);
                    std::ostringstream relation;
                    relation << projection->points[neighbor.point].token.term
                             << " cos=" << std::fixed << std::setprecision(2) << neighbor.cosine;
                    draw_text(relation.str(), last.x + 7.f, last.y - 10.f, 11,
                              vizgfx::Color(180, 235, 247));
                }
            }
        if (correlations) {
            for (size_t index = 0; index < correlation_edges.size(); ++index) {
                const auto &edge = correlation_edges[index];
                if (!mimir::viz::correlationEdgeVisible(edge, show_all_candidates,
                                                        latent_space_correlation_threshold_))
                    continue;
                const auto alpha =
                    static_cast<uint8_t>(90.f + 150.f * std::min(1.f, std::abs(edge.correlation)));
                draw_link(index, edge.source, edge.target,
                          edge.correlation >= 0.f ? vizgfx::Color(75, 208, 222, alpha)
                                                  : vizgfx::Color(244, 161, 85, alpha),
                          last_latent_space_correlation_edge_hits_);
            }
        } else if (topology) {
            for (size_t index = 0; index < projection->neuron_links.size(); ++index) {
                const auto &edge = projection->neuron_links[index];
                if (edge.weighted && !std::isfinite(edge.weight))
                    continue;
                const auto color = !edge.weighted       ? vizgfx::Color(144, 160, 182, 100)
                                   : edge.weight >= 0.f ? vizgfx::Color(75, 208, 222, 175)
                                                        : vizgfx::Color(244, 161, 85, 175);
                draw_link(index, edge.source, edge.target, color,
                          last_latent_space_neuron_edge_hits_);
            }
            if (live_weights)
                for (size_t index = 0; index < projection->live_weight_links.size(); ++index) {
                    const auto &edge = projection->live_weight_links[index];
                    if (edge.coefficient_index >= projection->live_weight_coefficients.size())
                        continue;
                    const auto &coefficient =
                        projection->live_weight_coefficients[edge.coefficient_index];
                    if (!std::isfinite(coefficient.value))
                        continue;
                    const double amplitude =
                        live_max_abs > 0.
                            ? std::sqrt(std::abs(static_cast<double>(coefficient.value)) /
                                        live_max_abs)
                            : 0.;
                    const float change =
                        coefficient.has_delta && std::isfinite(coefficient.delta) &&
                                coefficient.delta != 0. && live_max_delta > 0.
                            ? static_cast<float>(
                                  std::sqrt(std::abs(coefficient.delta) / live_max_delta))
                            : 0.f;
                    draw_link(index, edge.source, edge.target, live_weight_color(coefficient.value),
                              last_latent_space_live_weight_edge_hits_,
                              1.f + 3.f * static_cast<float>(amplitude), change);
                    if (animate_plasticity && !synapses && change > 0.f && organic_pulses < 512 &&
                        edge.source < screen_points.size() && edge.target < screen_points.size()) {
                        const auto &a = screen_points[edge.source];
                        const auto &b = screen_points[edge.target];
                        const float dx = b.x - a.x, dy = b.y - a.y, length = std::hypot(dx, dy);
                        const float t = organic_age, bend = std::min(24.f, length * .14f),
                                    curve = 4.f * t * (1.f - t) * bend;
                        const float x = a.x + dx * t - (length > 0.f ? dy / length : 0.f) * curve;
                        const float y = a.y + dy * t + (length > 0.f ? dx / length : 0.f) * curve;
                        vizgfx::Vector2f start{x - 2.f, y}, end{x + 2.f, y};
                        if (clip_link_segment(start, end)) {
                            if (!network_strokes.empty())
                                append_stroke_vertex(network_strokes.back().position,
                                                     vizgfx::Color(0, 0, 0, 0));
                            append_stroke_vertex(start, vizgfx::Color(0, 0, 0, 0));
                            const auto color = vizgfx::Color(
                                255, 240, 185, static_cast<uint8_t>(100.f + 155.f * change));
                            append_stroke_vertex(start, color);
                            append_stroke_vertex(end, color);
                            append_stroke_vertex(end, vizgfx::Color(0, 0, 0, 0));
                            ++organic_pulses;
                        }
                    }
                }
        }
        if (organic && topology) {
            // Bounded decorative geometry, batched with the existing link strokes.
            const size_t stride = std::max<size_t>(1, (projection->points.size() + 1023) / 1024);
            for (size_t i = 0; i < projection->points.size(); i += stride) {
                const auto &point = projection->points[i];
                if (point.neuron_is_operation ||
                    point.live_weight_coefficient != std::numeric_limits<size_t>::max())
                    continue;
                const auto center = screen_points[i];
                for (unsigned branch = 0; branch < 4; ++branch) {
                    const auto tip = transform(
                        mimir::viz::organicDendriteTip(point, frame_positions[i], branch));
                    vizgfx::Vector2f a{center.x, center.y}, b{tip.x, tip.y};
                    if (!clip_link_segment(a, b))
                        continue;
                    if (!network_strokes.empty())
                        append_stroke_vertex(network_strokes.back().position,
                                             vizgfx::Color(0, 0, 0, 0));
                    append_stroke_vertex(a, vizgfx::Color(0, 0, 0, 0));
                    append_stroke_vertex(a, vizgfx::Color(128, 190, 220, 105));
                    append_stroke_vertex(b, vizgfx::Color(128, 190, 220, 35));
                    append_stroke_vertex(b, vizgfx::Color(0, 0, 0, 0));
                }
            }
        }
        if (!network_strokes.empty()) {
            vizgfx::VertexArray batch(vizgfx::PrimitiveType::LineStrip, network_strokes.size());
            for (size_t index = 0; index < network_strokes.size(); ++index)
                batch[index] = network_strokes[index];
            window->draw(batch);
        }
        // Each activation tensor has its own sequence. Joining positions from
        // different layers or from an input/output pair would invent a path.
        std::map<std::string, std::vector<size_t>> sequence_paths;
        for (size_t index = 0; index < projection->points.size(); ++index) {
            const auto &point = projection->points[index];
            if (correlations || topology ||
                point.group != mimir::viz::LatentVectorGroup::SequenceActivation ||
                point.sequence_position < 0)
                continue;
            const auto position_suffix = point.label.rfind(" position ");
            if (position_suffix == std::string::npos)
                continue;
            sequence_paths[std::to_string(point.layer) + ":" +
                           point.label.substr(0, position_suffix)]
                .push_back(index);
        }
        for (auto &entry : sequence_paths) {
            auto &sequence_order = entry.second;
            std::sort(sequence_order.begin(), sequence_order.end(), [&](size_t a, size_t b) {
                return projection->points[a].sequence_position <
                       projection->points[b].sequence_position;
            });
            if (sequence_order.size() < 2)
                continue;
            const size_t subdivisions = organic ? 12 : 1;
            vizgfx::VertexArray path(vizgfx::PrimitiveType::LineStrip,
                                     (sequence_order.size() - 1) * subdivisions + 1);
            size_t vertex = 0;
            const auto &first = screen_points[sequence_order.front()];
            path[vertex].position = {first.x, first.y};
            path[vertex++].color = vizgfx::Color(93, 183, 122, 175);
            for (size_t index = 1; index < sequence_order.size(); ++index) {
                const auto &a = screen_points[sequence_order[index - 1]];
                const auto &b = screen_points[sequence_order[index]];
                const float dx = b.x - a.x, dy = b.y - a.y, length = std::hypot(dx, dy);
                const float bend = organic ? std::min(24.f, length * .14f) : 0.f;
                for (size_t part = 1; part <= subdivisions; ++part) {
                    const float t = float(part) / float(subdivisions),
                                curve = 4.f * t * (1.f - t) * bend;
                    path[vertex].position = {
                        a.x + dx * t - (length > 0.f ? dy / length : 0.f) * curve,
                        a.y + dy * t + (length > 0.f ? dx / length : 0.f) * curve};
                    path[vertex++].color = vizgfx::Color(93, 183, 122, 175);
                }
            }
            window->draw(path);
        }

        last_latent_space_point_hits_.reserve(projection->points.size());
        for (size_t index = 0; index < projection->points.size(); ++index) {
            const auto &point = projection->points[index];
            const auto &screen_point = screen_points[index];
            if (!clip_rect.contains(vizgfx::Vector2f{screen_point.x, screen_point.y}))
                continue;
            const float marker_size =
                topology ? (point.neuron_is_operation ? 9.f : 6.f)
                : point.group == mimir::viz::LatentVectorGroup::SequenceActivation ? 9.f
                                                                                   : 7.f;
            vizgfx::RectangleShape marker({marker_size, marker_size});
            marker.setPosition(
                {screen_point.x - marker_size * 0.5f, screen_point.y - marker_size * 0.5f});
            if (live_weights &&
                point.live_weight_coefficient < projection->live_weight_coefficients.size()) {
                const auto &coefficient =
                    projection->live_weight_coefficients[point.live_weight_coefficient];
                if (!std::isfinite(coefficient.value))
                    continue;
                marker.setFillColor(live_weight_color(coefficient.value));
                if (coefficient.has_delta && std::isfinite(coefficient.delta) &&
                    coefficient.delta != 0.) {
                    marker.setOutlineColor(vizgfx::Color(255, 224, 111));
                    marker.setOutlineThickness(1.5f);
                }
            } else if (topology) {
                static const std::array<vizgfx::Color, 8> layer_colors{
                    {vizgfx::Color(112, 185, 227), vizgfx::Color(193, 143, 232),
                     vizgfx::Color(123, 213, 165), vizgfx::Color(235, 159, 111),
                     vizgfx::Color(234, 138, 183), vizgfx::Color(153, 170, 240),
                     vizgfx::Color(218, 203, 112), vizgfx::Color(102, 211, 208)}};
                marker.setFillColor(
                    point.neuron_is_operation ? vizgfx::Color(67, 75, 91)
                    : point.layer < 0
                        ? vizgfx::Color(175, 230, 239)
                        : layer_colors[static_cast<size_t>(point.layer) % layer_colors.size()]);
                if (point.neuron_is_operation ||
                    point.neuron_kind.find("canal") != std::string::npos ||
                    point.neuron_kind.find("canaux") != std::string::npos) {
                    marker.setOutlineColor(point.neuron_is_operation ? vizgfx::Color(185, 191, 205)
                                                                     : vizgfx::Color(241, 191, 85));
                    marker.setOutlineThickness(1.f);
                }
            } else
                marker.setFillColor(group_color(point.group));
            if (point.label == latent_space_selected_label_) {
                marker.setOutlineColor(vizgfx::Color(255, 236, 138));
                marker.setOutlineThickness(2.5f);
                if (!point.token.term.empty())
                    draw_text(point.token.term, screen_point.x + 9.f, screen_point.y - 20.f, 12,
                              vizgfx::Color(255, 236, 138), true);
            }
            if (organic) {
                auto disc = [&](float radius, vizgfx::Color color) {
                    const int rows = int(std::floor(radius));
                    vizgfx::VertexArray stripes(vizgfx::PrimitiveType::LineStrip,
                                                size_t(2 * rows + 1) * 4);
                    for (int row = -rows; row <= rows; ++row) {
                        const float half =
                            std::sqrt(std::max(0.f, radius * radius - float(row * row)));
                        const size_t offset = size_t(row + rows) * 4;
                        stripes[offset].position = stripes[offset + 1].position = {
                            screen_point.x - half, screen_point.y + float(row)};
                        stripes[offset + 2].position = stripes[offset + 3].position = {
                            screen_point.x + half, screen_point.y + float(row)};
                        stripes[offset].color = stripes[offset + 3].color =
                            vizgfx::Color(0, 0, 0, 0);
                        stripes[offset + 1].color = stripes[offset + 2].color = color;
                    }
                    window->draw(stripes);
                };
                const float plasticity = organic_scene.plasticity[index];
                if (plasticity > 0.f) {
                    disc(marker_size * (1.1f + .5f * plasticity),
                         vizgfx::Color(255, 210, 95,
                                       static_cast<uint8_t>(25.f + 50.f * plasticity)));
                    disc(marker_size * .85f,
                         vizgfx::Color(255, 225, 140,
                                       static_cast<uint8_t>(45.f + 80.f * plasticity)));
                }
                if (marker.getOutlineThickness() > 0.f)
                    disc(marker_size * .65f + marker.getOutlineThickness(),
                         marker.getOutlineColor());
                disc(marker_size * .65f, marker.getFillColor());
                disc(marker_size * .20f, vizgfx::Color(235, 245, 255, 190));
            } else
                window->draw(marker);
            const float hit_left = std::max(clip_rect.position.x, screen_point.x - 7.f);
            const float hit_top = std::max(clip_rect.position.y, screen_point.y - 7.f);
            const float hit_right =
                std::min(clip_rect.position.x + clip_rect.size.x, screen_point.x + 7.f);
            const float hit_bottom =
                std::min(clip_rect.position.y + clip_rect.size.y, screen_point.y + 7.f);
            const auto hitbox =
                make_rect(hit_left, hit_top, hit_right - hit_left, hit_bottom - hit_top);
            last_latent_space_point_hits_.push_back({hitbox, index});
            const float dx = picker_mouse_.x - screen_point.x;
            const float dy = picker_mouse_.y - screen_point.y;
            const float distance = dx * dx + dy * dy;
            if (hitbox.contains(picker_mouse_) && distance <= hovered_distance) {
                hovered_distance = distance;
                hovered_index = index;
            }
        }

        if (synapses && live_weights) {
            for (size_t index = 0; index < synapse_scene.markers.size(); ++index) {
                const auto &synapse = synapse_scene.markers[index];
                if (synapse.source >= screen_points.size() ||
                    synapse.target >= screen_points.size())
                    continue;
                const auto projected = transform(synapse.position);
                const vizgfx::Vector2f center{projected.x, projected.y};
                if (!clip_rect.contains(center))
                    continue;
                vizgfx::RectangleShape marker({6.f, 6.f});
                marker.setPosition({center.x - 3.f, center.y - 3.f});
                const auto color = live_weight_color(synapse.value);
                marker.setFillColor(vizgfx::Color(color.r, color.g, color.b, 250));
                marker.setOutlineColor(vizgfx::Color(230, 174, 255));
                marker.setOutlineThickness(1.5f);
                window->draw(marker);
                const auto hit =
                    make_rect(std::max(clip_rect.position.x, center.x - 6.f),
                              std::max(clip_rect.position.y, center.y - 6.f),
                              std::min(clip_rect.position.x + clip_rect.size.x, center.x + 6.f) -
                                  std::max(clip_rect.position.x, center.x - 6.f),
                              std::min(clip_rect.position.y + clip_rect.size.y, center.y + 6.f) -
                                  std::max(clip_rect.position.y, center.y - 6.f));
                last_latent_space_synapse_hits_.push_back({hit, index});
                if (hit.contains(picker_mouse_))
                    hovered_synapse = index;
            }
        }

        // Footer and hover cards belong to the overlay, outside the plot clip.
        window->setView(screen_view);

        std::ostringstream axes;
        if (live_weight_metrics)
            axes << "X : profondeur · Y : profil des poids · Z : amplitude / variation";
        else if (topology)
            axes << "X : profondeur du graphe · Y/Z : grille des unités par couche";
        else
            axes << "ACP : PC1 " << std::fixed << std::setprecision(1)
                 << projection->explained_variance_percent[0] << "%  |  PC2 "
                 << projection->explained_variance_percent[1] << "%  |  PC3 "
                 << projection->explained_variance_percent[2] << "%";
        if (!topology)
            draw_text(axes.str(), left + 22.f,
                      correlations ? canvas_top + last_latent_space_canvas_rect_.size.y + 10.f
                                   : top + panel_h - 94.f - extra_legend_height,
                      12, vizgfx::Color(208, 215, 228), true);

        float legend_x = left + 22.f;
        float legend_y = top + panel_h - 70.f - extra_legend_height;
        for (const auto &item : visible_legend) {
            const float width = item.second.size() * 7.f + 35.f;
            if (legend_x > left + 22.f && legend_x + width > left + panel_w - 22.f) {
                legend_x = left + 22.f;
                legend_y += 16.f;
            }
            vizgfx::RectangleShape swatch({9.f, 9.f});
            swatch.setPosition({legend_x, legend_y + 3.f});
            swatch.setFillColor(group_color(item.first));
            window->draw(swatch);
            draw_text(item.second, legend_x + 14.f, legend_y, 11, vizgfx::Color(204, 211, 223));
            legend_x += width;
        }

        if (!correlations && !topology) {
            std::ostringstream details;
            details << "Pas optimiseur " << projection->optimizer_step << "  ·  "
                    << projection->points.size()
                    << " vecteurs  ·  largeur ACP=" << projection->feature_dimension
                    << "  ·  rang=" << projection->effective_rank;
            if (projection->d_model > 0)
                details << "  ·  d_model=" << projection->d_model;
            if (projection->latent_dim > 0)
                details << "  ·  latent=" << projection->latent_dim;
            if (projection->sequence_length > 0)
                details << "  ·  positions=" << projection->sequence_length;
            draw_text(details.str(), left + 22.f, top + panel_h - 47.f, 11,
                      vizgfx::Color(169, 185, 205));
            draw_wrapped(
                "ACP structurelle : vecteurs normalisés, complétés par zéro; les distances ne mesurent pas la compréhension.",
                left + 22.f, top + panel_h - 27.f, panel_w - 44.f, 11,
                vizgfx::Color(151, 164, 183));
        }

    } else {
        const std::string message =
            projection && correlations && !projection->correlation_status.empty()
                ? projection->correlation_status
            : control ? control->messageSnapshot()
                      : "La projection n'est pas configurée pour ce modèle.";
        const float message_y = canvas_top + last_latent_space_canvas_rect_.size.y * .35f;
        const float message_h = draw_wrapped(
            message.empty() ? correlations ? "Collecte des activations sur les contextes parcourus…"
                              : live_weights ? "En attente des poids du modèle courant…"
                              : neurons
                                  ? "En attente de la capture du réseau du modèle…"
                                  : "En attente d'une opération du modèle pour capturer les poids…"
                            : message,
            left + 30.f, message_y, panel_w - 60.f, 14, vizgfx::Color(216, 220, 230), true);
        draw_wrapped(
            correlations
                ? "Au moins 8 observations et 2 composantes variables sont nécessaires. Gardez la vue ouverte pendant les étapes du modèle."
            : live_weights
                ? "Les poids seront capturés après une opération du modèle, puis après les mises à jour d’optimiseur."
            : neurons
                ? "Le réseau apparaîtra dès le prochain point sûr du modèle, sans forward supplémentaire."
                : "La projection apparaîtra dès que la capture des paramètres sera terminée.",
            left + 30.f, message_y + message_h + 10.f, panel_w - 60.f, 12,
            vizgfx::Color(165, 176, 194));
    }

    if (correlations) {
        float footer_y = canvas_top + last_latent_space_canvas_rect_.size.y + 32.f;
        const float footer_width = panel_w - 44.f;
        draw_text("r > 0 : coactivation", left + 22.f, footer_y, 11, vizgfx::Color(75, 208, 222),
                  true);
        draw_text("r < 0 : variation opposée", left + 192.f, footer_y, 11,
                  vizgfx::Color(244, 161, 85), true);
        footer_y += 21.f;
        std::ostringstream observations;
        observations << "Graphe : " << (projection ? projection->correlation_observations : 0)
                     << " observations · collecte : " << collected_observations << '/'
                     << (projection ? projection->correlation_window : 128) << " · "
                     << (projection ? projection->points.size() : 0) << " composantes · "
                     << last_latent_space_correlation_edge_hits_.size() << " liens visibles";
        if (projection)
            observations << '/' << projection->correlation_edge_candidates << " candidats";
        observations << (show_all_candidates ? " · tous les candidats valides (|r| ≥ 0,30)"
                                             : " · sélection des 512 plus forts, filtrée au seuil");
        footer_y += draw_wrapped(observations.str(), left + 22.f, footer_y, footer_width, 11,
                                 vizgfx::Color(195, 210, 228));
        if (projection) {
            std::ostringstream provenance;
            provenance << "Fenêtre : " << projection->correlation_training_observations
                       << " entraînement + " << projection->correlation_inference_observations
                       << " inférence · pas " << projection->correlation_first_step << "–"
                       << projection->correlation_last_step << " · "
                       << projection->correlation_constant_features
                       << " composantes constantes exclues";
            footer_y += draw_wrapped(provenance.str(), left + 22.f, footer_y, footer_width, 11,
                                     vizgfx::Color(169, 185, 205));
        }
        footer_y += draw_wrapped(
            realtime
                ? "Collecte et actualisation actives pendant les opérations du modèle."
                : "Collecte active; graphe figé après sa première projection. Actualisez depuis Pilotage ou activez Temps réel.",
            left + 22.f, footer_y + 2.f, footer_width, 11, vizgfx::Color(169, 185, 205));
        draw_wrapped(
            "Liens : Pearson avant ACP sur les contextes visités, avec des poids pouvant évoluer. Ces corrélations ne prouvent pas une compréhension sémantique.",
            left + 22.f, footer_y + 6.f, footer_width, 11, vizgfx::Color(151, 164, 183));
    } else if (topology) {
        float footer_y = canvas_top + last_latent_space_canvas_rect_.size.y + 8.f;
        const auto &footer = live_weights ? live_weight_footer : neuron_footer;
        for (size_t index = 0; index < footer.size(); ++index) {
            footer_y += draw_wrapped(footer[index], left + 22.f, footer_y, panel_w - 44.f, 11,
                                     index == 0 ? vizgfx::Color(208, 215, 228)
                                                : vizgfx::Color(169, 185, 205),
                                     index == 0) +
                        4.f;
        }
    }

    if (projection && !latent_space_selected_label_.empty())
        for (size_t index = 0; index < projection->points.size(); ++index)
            if (projection->points[index].label == latent_space_selected_label_) {
                hovered_index = index;
                break;
            }
    if (projection &&
        (hovered_synapse < synapse_scene.markers.size() ||
         hovered_index < projection->points.size() ||
         (correlations && hovered_edge_index < correlation_edges.size()) ||
         (topology && hovered_edge_kind == 2 &&
          hovered_edge_index < projection->neuron_links.size()) ||
         (live_weights && hovered_edge_kind == 3 &&
          hovered_edge_index < projection->live_weight_links.size())) &&
        font_loaded) {
        std::ostringstream tip;
        auto describe_coefficient = [&](const auto &coefficient) {
            tip << coefficient.label << "\nCoefficient exact : offset "
                << coefficient.parameter_index << " · " << (coefficient.is_bias ? "biais" : "poids")
                << "\nw=" << std::showpos << std::setprecision(9) << coefficient.value
                << std::noshowpos;
            if (coefficient.has_delta && std::isfinite(coefficient.delta))
                tip << " · Δw=" << std::showpos << std::setprecision(9) << coefficient.delta
                    << std::noshowpos << "\nVariation entre les pas "
                    << projection->live_weight_previous_step << " et "
                    << projection->optimizer_step;
            else
                tip << "\nVariation indisponible : aucune capture de référence compatible.";
            if (!coefficient.mapped)
                tip << "\nCoefficient local : correspondance entre neurones non établie.";
        };
        if (hovered_synapse < synapse_scene.markers.size()) {
            const auto &synapse = synapse_scene.markers[hovered_synapse];
            tip << "SYNAPSE · coefficient échantillonné sur sa liaison vérifiée\n";
            if (synapse.coefficient_index < projection->live_weight_coefficients.size())
                describe_coefficient(
                    projection->live_weight_coefficients[synapse.coefficient_index]);
            tip << "\n"
                << projection->points[synapse.source].label << "\n→ "
                << projection->points[synapse.target].label;
            tip << "\nPosition sur liaison : " << std::fixed << std::setprecision(3)
                << synapse.along;
            tip << " · repère " << synapse.lane_index + 1 << '/' << synapse.lane_count;
            if (!synapse.kernel_coordinate.empty()) {
                tip << "\nCoordonnée réelle du noyau [";
                for (size_t axis = 0; axis < synapse.kernel_coordinate.size(); ++axis)
                    tip << (axis ? ", " : "") << synapse.kernel_coordinate[axis];
                tip << "] / [";
                for (size_t axis = 0; axis < synapse.kernel_shape.size(); ++axis)
                    tip << (axis ? ", " : "") << synapse.kernel_shape[axis];
                tip << "]";
            }
            tip << "\nPosition diagnostique dérivée du lien ; aucune nouvelle connexion créée.";
        } else if (hovered_index < projection->points.size()) {
            const auto &point = projection->points[hovered_index];
            if (live_weights &&
                point.live_weight_coefficient < projection->live_weight_coefficients.size()) {
                describe_coefficient(
                    projection->live_weight_coefficients[point.live_weight_coefficient]);
            } else if (topology) {
                tip << point.label << "\n";
                tip << "Type : " << point.neuron_kind;
                if (point.neuron_is_operation)
                    tip << " · nœud d’opération, sans nombre d’unités connu";
                else
                    tip << " · unité " << point.neuron_unit_index << " / "
                        << point.neuron_layer_units;
                if (point.layer >= 0)
                    tip << "\nCouche " << point.layer;
                else
                    tip << "\nEntrée du réseau";
                tip << (live_weights
                            ? "\nPosition : profil des poids et variation mesurée, à profondeur du graphe conservée."
                            : "\nPosition : profondeur du graphe et grille locale à la couche.");
            } else if (correlations) {
                tip << point.label << "\n";
                tip << mimir::viz::latentVectorGroupName(point.group);
                tip << " · composante=" << point.feature_index << "\nMoyenne=" << std::fixed
                    << std::setprecision(5) << point.activation_mean
                    << " · écart-type=" << point.activation_stddev;
                if (!point.pooling.empty())
                    tip << "\nAgrégation : " << point.pooling;
                std::vector<std::pair<float, size_t>> neighbors;
                for (const auto &edge : correlation_edges) {
                    if (!mimir::viz::correlationEdgeVisible(edge, show_all_candidates,
                                                            latent_space_correlation_threshold_))
                        continue;
                    if (edge.source == hovered_index && edge.target < projection->points.size())
                        neighbors.push_back({edge.correlation, edge.target});
                    else if (edge.target == hovered_index &&
                             edge.source < projection->points.size())
                        neighbors.push_back({edge.correlation, edge.source});
                }
                std::sort(neighbors.begin(), neighbors.end(), [](const auto &a, const auto &b) {
                    return std::abs(a.first) > std::abs(b.first);
                });
                if (neighbors.empty())
                    tip << "\nAucun voisin au seuil affiché.";
                for (size_t index = 0; index < std::min<size_t>(3, neighbors.size()); ++index)
                    tip << "\nr=" << std::showpos << std::setprecision(4) << neighbors[index].first
                        << std::noshowpos << " : "
                        << projection->points[neighbors[index].second].label;
                if (neighbors.size() > 3)
                    tip << "\n"
                        << neighbors.size() << " voisins au total; trois plus forts affichés.";
            } else {
                tip << point.label << "\n";
                tip << mimir::viz::latentVectorGroupName(point.group);
                tip << " · norme=" << std::fixed << std::setprecision(4) << point.vector_norm;
                tip << " · dimension=" << point.original_dimension;
                if (point.sampled_dimension < point.original_dimension)
                    tip << " · plage=" << point.feature_offset << ':'
                        << point.feature_offset + point.sampled_dimension;
                if (point.layer >= 0)
                    tip << " · bloc=" << point.layer;
                if (point.sequence_position >= 0)
                    tip << " · position=" << point.sequence_position;
                if (point.token.id >= 0) {
                    tip << "\nTerme : " << point.token.term << " · token #" << point.token.id;
                    tip << "\nVecteur [";
                    for (size_t k = 0; k < point.token.components.size(); ++k)
                        tip << (k ? ", " : "") << point.token.components[k];
                    tip << (point.sampled_dimension > point.token.components.size() ? ", …]" : "]");
                    if (point.token.energy_defined)
                        tip << "\nH énergie (fenêtre)=" << point.token.energy_entropy_bits
                            << " bits · dimensions effectives="
                            << std::exp2(point.token.energy_entropy_bits);
                    else
                        tip << "\nH énergie indisponible : vecteur nul";
                    if (point.token.prediction_entropy_bits >= 0.f)
                        tip << "\nH prochain token (T=1)=" << point.token.prediction_entropy_bits
                            << " bits";
                    tip << "\nVoisins capturés de cette couche (avant ACP) :";
                    for (const auto &neighbor : point.token.neighbors)
                        if (neighbor.point < projection->points.size()) {
                            tip << "\n"
                                << projection->points[neighbor.point].token.term
                                << " · cos=" << neighbor.cosine;
                            if (neighbor.pearson_defined)
                                tip << " · r composantes=" << neighbor.pearson;
                        }
                    tip << "\nProximité apprise, pas une preuve de sens. H énergie : pᵢ=vᵢ²/Σv².";
                }
            }
            if (live_weights && hovered_index < frame_positions.size()) {
                if (hovered_index < latent_space_live_weight_scene_.signals.size()) {
                    const auto &signal = latent_space_live_weight_scene_.signals[hovered_index];
                    if (signal.measured) {
                        tip << "\nProfil "
                            << (signal.from_layer               ? "agrégé de la couche"
                                : signal.scope == "coefficient" ? "du coefficient"
                                                                : "des coefficients incidents")
                            << " : " << signal.coefficient_count
                            << " coefficients capturés\nMoyenne=" << std::scientific
                            << std::setprecision(4) << signal.mean_weight
                            << " · RMS=" << signal.rms_weight;
                        if (signal.delta_count)
                            tip << "\nΔ moyen=" << signal.mean_delta
                                << " · RMS Δ=" << signal.rms_delta << " · " << signal.delta_count
                                << " coefficients comparés";
                        else
                            tip << "\nVariation non mesurée : référence indisponible.";
                    } else
                        tip << "\nAucun coefficient associé capturé : placement structurel.";
                }
                const auto &position = frame_positions[hovered_index];
                tip << "\nCoordonnées affichées : " << std::fixed << std::setprecision(3)
                    << position[0] << ", " << position[1] << ", " << position[2];
            }
        } else if (live_weights && hovered_edge_kind == 3) {
            const auto &edge = projection->live_weight_links[hovered_edge_index];
            if (edge.coefficient_index < projection->live_weight_coefficients.size())
                describe_coefficient(projection->live_weight_coefficients[edge.coefficient_index]);
            if (edge.source < projection->points.size() && edge.target < projection->points.size())
                tip << "\n"
                    << projection->points[edge.source].label << "\n→ "
                    << projection->points[edge.target].label;
        } else if (topology) {
            const auto &edge = projection->neuron_links[hovered_edge_index];
            if (edge.source < projection->points.size() && edge.target < projection->points.size())
                tip << projection->points[edge.source].label << "\n→ "
                    << projection->points[edge.target].label;
            if (edge.weighted)
                tip << "\nPoids exact=" << std::showpos << std::setprecision(6) << edge.weight
                    << std::noshowpos;
            else
                tip << "\nLien structurel de flux entre couches.";
            if (edge.aggregated)
                tip << "\nLiaison agrégée entre unités échantillonnées, pas une synapse individuelle.";
        } else {
            const auto &edge = correlation_edges[hovered_edge_index];
            tip << projection->points[edge.source].label << "\n↔ "
                << projection->points[edge.target].label << "\nPearson r=" << std::showpos
                << std::fixed << std::setprecision(5) << edge.correlation << std::noshowpos << " · "
                << projection->correlation_observations << " observations, avant ACP";
        }
        const float tip_w = std::min(panel_w - 48.f, 620.f);
        unsigned tip_size = 11;
        auto tip_lines = wrap_text(tip.str(), tip_w - 16.f, tip_size);
        while (tip_size > 8 && tip_lines.size() * (tip_size + 4) + 12.f > panel_h - 100.f) {
            --tip_size;
            tip_lines = wrap_text(tip.str(), tip_w - 16.f, tip_size);
        }
        const float tip_h = static_cast<float>(tip_lines.size() * (tip_size + 4)) + 12.f;
        const float tip_x =
            std::clamp(picker_mouse_.x + 14.f, left + 12.f, left + panel_w - tip_w - 12.f);
        const float tip_y = std::clamp(picker_mouse_.y + 12.f, top + 62.f,
                                       std::max(top + 62.f, top + panel_h - tip_h - 12.f));
        vizgfx::RectangleShape tooltip({tip_w, tip_h});
        tooltip.setPosition({tip_x, tip_y});
        tooltip.setFillColor(vizgfx::Color(37, 41, 54, 245));
        tooltip.setOutlineColor(vizgfx::Color(130, 112, 166));
        tooltip.setOutlineThickness(1.f);
        window->draw(tooltip);
        draw_wrapped(tip.str(), tip_x + 8.f, tip_y + 6.f, tip_w - 16.f, tip_size,
                     vizgfx::Color(235, 235, 243));
    }

    draw_text("×", last_latent_space_close_rect_->position.x + 10.f,
              last_latent_space_close_rect_->position.y + 3.f, 18, vizgfx::Color(240, 222, 230),
              true);
    if (!latent_space_export_rendering_) {
        latent_space_displayed_projection_ = export_available ? projection : nullptr;
        latent_space_displayed_positions_ = std::move(frame_positions);
        latent_space_displayed_geometry_revision_ = frame_geometry_revision;
        latent_space_displayed_organic_ = organic;
        latent_space_displayed_heatspots_ = heatspots;
        latent_space_displayed_synapses_ = synapses;
        latent_space_displayed_pan_ = latent_space_pan_;
        latent_space_displayed_yaw_ = latent_space_yaw_;
        latent_space_displayed_pitch_ = latent_space_pitch_;
        latent_space_displayed_zoom_ = latent_space_zoom_;
        latent_space_displayed_threshold_ = latent_space_correlation_threshold_;
        latent_space_displayed_correlation_all_candidates_ = show_all_candidates;
        latent_space_displayed_realtime_ = realtime;
        latent_space_displayed_available_ = realtime_available;
        latent_space_displayed_correlation_observations_ = collected_observations;
        latent_space_displayed_export_status_ = latent_space_export_status_;
        latent_space_displayed_canvas_width_ =
            static_cast<unsigned>(std::ceil(last_latent_space_canvas_rect_.size.x));
        latent_space_displayed_canvas_height_ =
            static_cast<unsigned>(std::ceil(last_latent_space_canvas_rect_.size.y));
        latent_space_displayed_window_size_ = {static_cast<unsigned>(screen_w),
                                               static_cast<unsigned>(screen_h)};
        const float x = std::max(0.f, std::floor(left - 2.f)),
                    y = std::max(0.f, std::floor(top - 2.f));
        const float right = std::min(screen_w, std::ceil(left + panel_w + 2.f));
        const float bottom = std::min(screen_h, std::ceil(top + panel_h + 2.f));
        latent_space_displayed_bounds_ =
            make_rect(x, y, std::max(0.f, right - x), std::max(0.f, bottom - y));
    }
    window->setView(old_view);
}

void Visualizer::renderMetrics() {
    component_usage_hits_.clear();
    // Affichage des métriques textuelles (simulé avec rectangles colorés)
    const auto area = panelContentRect(PanelId::Metrics);
    const int panel_w = std::max(120, static_cast<int>(area.size.x));
    int metrics_x = static_cast<int>(area.position.x);
    int metrics_y =
        static_cast<int>(area.position.y - panel_scroll_y_[static_cast<size_t>(PanelId::Metrics)]);
    int line_height = 25;

    const vizgfx::View old_view = window->getView();
    {
        const float ww = static_cast<float>(std::max(1, window_width));
        const float hh = static_cast<float>(std::max(1, window_height));
        const float left = std::clamp(area.position.x, 0.0f, ww);
        const float top = std::clamp(area.position.y, 0.0f, hh);
        const float right = std::clamp(area.position.x + area.size.x, 0.0f, ww);
        const float bottom = std::clamp(area.position.y + area.size.y, 0.0f, hh);
        const float width = std::max(0.0f, right - left);
        const float height = std::max(0.0f, bottom - top);
        if (width > 0.0f && height > 0.0f) {
            vizgfx::View view(make_rect(left, top, width, height));
            view.setViewport(make_rect(left / ww, top / hh, width / ww, height / hh));
            window->setView(view);
        }
    }
    float metrics_content_height = 4.0f * static_cast<float>(line_height) + 20.0f;

    // Keep validation state beside the controls rather than beneath the long
    // model-metrics table. The image is backed by the actual feedback result.
    const auto explicit_feedback_icon = static_cast<ValidationFeedbackIcon>(
        validation_feedback_icon_.load(std::memory_order_relaxed));
    const std::string banner_feedback =
        explicit_feedback_icon == ValidationFeedbackIcon::Reward    ? "reward"
        : explicit_feedback_icon == ValidationFeedbackIcon::Penalty ? "penalty"
                                                                    : current_val_feedback;
    const auto validation_display = Mimir::Viz::validationFeedbackDisplay(
        current_val_in_progress, current_val_has, current_val_ok, banner_feedback);
    vizgfx::Color feedback_color(145, 155, 175);
    switch (validation_display.tone) {
    case Mimir::Viz::ValidationFeedbackTone::Progress:
        feedback_color = vizgfx::Color(90, 190, 245);
        break;
    case Mimir::Viz::ValidationFeedbackTone::Reward:
        feedback_color = vizgfx::Color(70, 215, 125);
        break;
    case Mimir::Viz::ValidationFeedbackTone::Penalty:
    case Mimir::Viz::ValidationFeedbackTone::Failure:
        feedback_color = vizgfx::Color(245, 100, 100);
        break;
    case Mimir::Viz::ValidationFeedbackTone::Watch:
        feedback_color = vizgfx::Color(235, 185, 80);
        break;
    default:
        break;
    }
    validation_feedback_rect_ = make_rect(float(metrics_x), float(metrics_y), float(panel_w), 58.f);
    validation_feedback_label_ = validation_display.label;
    vizgfx::RectangleShape feedback_background(validation_feedback_rect_.size);
    feedback_background.setPosition(validation_feedback_rect_.position);
    feedback_background.setFillColor(vizgfx::Color(29, 34, 44));
    feedback_background.setOutlineColor(feedback_color);
    feedback_background.setOutlineThickness(1.f);
    window->draw(feedback_background);
    vizgfx::Sprite *banner_sprite = nullptr;
    if (validation_display.icon == 1 && explicit_feedback_icon == ValidationFeedbackIcon::Reward &&
        validation_reward_icon_loaded_)
        banner_sprite = &validation_reward_sprite_;
    if (validation_display.icon == 2 && explicit_feedback_icon == ValidationFeedbackIcon::Penalty &&
        validation_penalty_icon_loaded_)
        banner_sprite = &validation_penalty_sprite_;
    const float banner_icon_size = std::clamp(float(panel_w) * .16f, 24.f, 48.f);
    if (banner_sprite) {
        const auto bounds = banner_sprite->getLocalBounds();
        const float scale = banner_icon_size / std::max({1.f, bounds.size.x, bounds.size.y});
        banner_sprite->setScale({scale, scale});
        banner_sprite->setPosition(
            {float(metrics_x) + 5.f + (banner_icon_size - bounds.size.x * scale) * .5f,
             float(metrics_y) + 5.f + (banner_icon_size - bounds.size.y * scale) * .5f});
        window->draw(*banner_sprite);
    } else {
        vizgfx::RectangleShape marker({4.f, 44.f});
        marker.setPosition({float(metrics_x) + 7.f, float(metrics_y) + 7.f});
        marker.setFillColor(feedback_color);
        window->draw(marker);
    }
    if (font_loaded) {
        const float text_x = float(metrics_x) + (banner_sprite ? banner_icon_size + 12.f : 19.f);
        const unsigned title_size = panel_w < 240 ? 12 : 14;
        std::string title = validation_display.label;
        if (panel_w < 280) {
            if (validation_display.tone == Mimir::Viz::ValidationFeedbackTone::Reward)
                title = "Récompense";
            else if (validation_display.tone == Mimir::Viz::ValidationFeedbackTone::Penalty)
                title = "Pénalité";
            else if (current_val_in_progress)
                title = "Validation";
        }
        vizgfx::Text state(font);
        state.setCharacterSize(title_size);
        state.setStyle(vizgfx::Text::Bold);
        state.setFillColor(feedback_color);
        state.setString(vizgfx::String::fromUtf8(title.begin(), title.end()));
        state.setPosition({text_x, float(metrics_y) + 7.f});
        window->draw(state);
        std::string detail = current_val_step > 0 ? "Step " + std::to_string(current_val_step)
                                                  : "Suivi des validations";
        if (current_val_in_progress && current_val_total > 0)
            detail += "  " + std::to_string(std::clamp(current_val_done, 0, current_val_total)) +
                      "/" + std::to_string(current_val_total);
        else if (!current_val_in_progress && current_val_has && current_val_items > 0)
            detail += "  " + std::to_string(current_val_items) + " items";
        state.setCharacterSize(11);
        state.setStyle(vizgfx::Text::Regular);
        state.setFillColor(vizgfx::Color(195, 205, 220));
        state.setString(vizgfx::String::fromUtf8(detail.begin(), detail.end()));
        state.setPosition({text_x, float(metrics_y) + 33.f});
        window->draw(state);
    }
    if (logo_loaded_) {
        auto brand = logo_sprite_;
        brand.setOrigin({0.f, 0.f});
        const auto bounds = brand.getLocalBounds();
        const float scale = 22.f / std::max({1.f, bounds.size.x, bounds.size.y});
        brand.setScale({scale, scale});
        brand.setPosition({float(metrics_x + panel_w) - 27.f, float(metrics_y) + 30.f});
        window->draw(brand);
    }
    metrics_y += 66;
    metrics_content_height += 66.f;

    // Bouton stop: hitbox recalculée à chaque frame.
    last_debug_json_button_rect_.reset();
    last_pause_button_rect_.reset();
    last_stop_button_rect_.reset();
    last_validation_button_rect_.reset();
    last_skip_button_rect_.reset();
    last_graph_report_button_rect_.reset();
    last_latent_space_button_rect_.reset();

    // Live tuning controls: hitboxes recalculées à chaque frame.
    last_live_lr_track_.reset();
    last_live_lr_thumb_.reset();
    last_live_lrwu_track_.reset();
    last_live_lrwu_thumb_.reset();
    last_live_mu_track_.reset();
    last_live_mu_thumb_.reset();
    last_live_mu_value_box_.reset();
    last_live_logvar_track_.reset();
    last_live_logvar_thumb_.reset();
    last_live_logvar_value_box_.reset();
    last_live_klb_track_.reset();
    last_live_klb_thumb_.reset();
    last_live_klwu_track_.reset();
    last_live_klwu_thumb_.reset();
    last_live_lr_value_box_.reset();
    last_live_lrwu_value_box_.reset();
    last_live_klb_value_box_.reset();
    last_live_klwu_value_box_.reset();
    last_live_recon_loss_box_.reset();
    last_live_kl_enable_box_.reset();
    last_live_overrides_box_.reset();
    for (auto &rect : dataset_text_section_rects_)
        rect = make_rect(0.f, 0.f, 0.f, 0.f);
    for (auto &rect : dataset_text_content_rects_)
        rect = make_rect(0.f, 0.f, 0.f, 0.f);
    for (auto &rect : dataset_text_scroll_track_rects_)
        rect = make_rect(0.f, 0.f, 0.f, 0.f);

    // Synchronize once before measuring the labels, using the same live-control
    // state as the sliders and buttons rendered below.
    if (font_loaded) {
        const uint64_t external_version =
            external_live_params_version_.load(std::memory_order_relaxed);
        if (external_version != live_ui_external_version_) {
            live_ui_lr_ =
                std::clamp(live_lr_.load(std::memory_order_relaxed), kLiveLRMin, kLiveLRMax);
            live_ui_lr_warmup_steps_ = live_lr_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_beta_ =
                std::clamp(live_kl_beta_.load(std::memory_order_relaxed), 0.0f, 1.0f);
            live_ui_kl_warmup_steps_ = live_kl_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_enabled_ = live_kl_enabled_.load(std::memory_order_relaxed);
            live_ui_recon_loss_index_ = live_recon_loss_index_.load(std::memory_order_relaxed);
            live_ui_external_version_ = external_version;
            live_ui_inited_ = true;
        }
        if (!live_ui_inited_) {
            live_ui_lr_ =
                std::clamp(runtime_lr_.load(std::memory_order_relaxed), kLiveLRMin, kLiveLRMax);
            live_ui_lr_warmup_steps_ = runtime_lr_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_beta_ =
                std::clamp(runtime_kl_beta_.load(std::memory_order_relaxed), 0.0f, 1.0f);
            live_ui_kl_warmup_steps_ = runtime_kl_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_enabled_ = (live_ui_kl_beta_ > 0.0f);
            live_ui_recon_loss_index_ = runtime_recon_loss_index_.load(std::memory_order_relaxed);

            // Démarre en mode NATIVE: aucun override tant que l'utilisateur n'interagit pas.
            live_overrides_enabled_.store(false, std::memory_order_relaxed);
            live_lr_.store(live_ui_lr_, std::memory_order_relaxed);
            live_lr_warmup_steps_.store(live_ui_lr_warmup_steps_, std::memory_order_relaxed);
            live_kl_beta_.store(live_ui_kl_beta_, std::memory_order_relaxed);
            live_kl_warmup_steps_.store(live_ui_kl_warmup_steps_, std::memory_order_relaxed);
            live_kl_enabled_.store(live_ui_kl_enabled_, std::memory_order_relaxed);
            live_recon_loss_index_.store(live_ui_recon_loss_index_, std::memory_order_relaxed);
            // Ne pas bump la version: on ne veut pas changer le training sans interaction.
            live_ui_inited_ = true;
        }

        // PS (user): MAJ en temps réel des scrollers (sliders) avec les valeurs runtime associées.
        // En mode NATIVE, refléter current_lr/current_kl_beta_effective tant qu'on ne drag pas.
        if (!live_overrides_enabled_.load(std::memory_order_relaxed) &&
            live_dragging_ == LiveDragTarget::None && live_input_target_ == LiveInputTarget::None) {
            live_ui_lr_ =
                std::clamp(runtime_lr_.load(std::memory_order_relaxed), kLiveLRMin, kLiveLRMax);
            live_ui_lr_warmup_steps_ = runtime_lr_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_beta_ =
                std::clamp(runtime_kl_beta_.load(std::memory_order_relaxed), 0.0f, 1.0f);
            live_ui_kl_warmup_steps_ = runtime_kl_warmup_steps_.load(std::memory_order_relaxed);
            live_ui_kl_enabled_ = (live_ui_kl_beta_ > 0.0f);
            live_ui_recon_loss_index_ = runtime_recon_loss_index_.load(std::memory_order_relaxed);
        }
    }
    const bool live_on_rt = live_overrides_enabled_.load(std::memory_order_relaxed);
    const bool paused = std::atomic_load(&training_paused_)->load();
    const bool validation_on = validation_enabled_.load();
    const auto skips = std::atomic_load(&skip_control_);
    const bool skips_available = skips->available.load();
    const bool skips_on = skips_available && skips->enabled.load();
    const auto report_control = std::atomic_load(&graph_report_control_);
    const auto report_state = report_control ? report_control->state.load(std::memory_order_relaxed)
                                             : GraphReportControl::State::Unavailable;
    const auto latent_control = std::atomic_load(&latent_space_control_);
    const auto latent_state = latent_control ? latent_control->state.load(std::memory_order_acquire)
                                             : mimir::viz::LatentSpaceControl::State::Unavailable;
    const std::array<std::string, 10> command_labels{
        {paused ? "Reprendre" : "Mettre en pause",
         stop_training_requested_.load() ? "Arrêt demandé" : "Arrêter",
         validation_on ? "Validation : oui" : "Validation : non",
         !skips_available ? "Skip : indisponible" : (skips_on ? "Skip : oui" : "Skip : non"),
         live_on_rt ? "Réglages : manuels" : "Réglages : auto",
         live_ui_kl_enabled_ ? "KL : oui" : "KL : non",
         std::string("Perte : ") + recon_loss_name(live_ui_recon_loss_index_), "Exporter JSON [D]",
         report_state == GraphReportControl::State::Unavailable ? "Rapport : indisponible"
         : report_state == GraphReportControl::State::Running   ? "Génération du rapport…"
         : report_state == GraphReportControl::State::Complete  ? "Régénérer le rapport HTML"
         : report_state == GraphReportControl::State::Failed    ? "Réessayer le rapport"
                                                                : "Générer le rapport HTML",
         latent_state == mimir::viz::LatentSpaceControl::State::Unavailable
             ? "Projection 3D : indisponible"
         : latent_state == mimir::viz::LatentSpaceControl::State::Requested
             ? "Projection 3D : demandée"
         : latent_state == mimir::viz::LatentSpaceControl::State::Capturing
             ? (latent_control->correlations_enabled.load(std::memory_order_acquire)
                    ? "Capture des activations…"
                    : "Capture des poids…")
         : latent_state == mimir::viz::LatentSpaceControl::State::Projecting
             ? "Calcul de la projection…"
         : latent_state == mimir::viz::LatentSpaceControl::State::Complete
             ? "Afficher / actualiser le nuage 3D"
         : latent_state == mimir::viz::LatentSpaceControl::State::Failed
             ? "Réessayer la projection 3D"
             : "Générer la projection 3D"}};
    const std::string primary_hint = paused ? "Entraînement en pause" : "Entraînement en cours";
    std::string command_status = std::atomic_load(&runtime_config_)->debugJsonStatus();
    if (latent_control && latent_state != mimir::viz::LatentSpaceControl::State::Unavailable) {
        const std::string message = latent_control->messageSnapshot();
        if (!message.empty())
            command_status = message;
    } else if (report_control && report_state != GraphReportControl::State::Unavailable) {
        const std::string message = report_control->messageSnapshot();
        if (!message.empty())
            command_status = message;
    }
    auto measure_command_text = [&](const std::string &value, unsigned size, bool bold) {
        if (!font_loaded) {
            // Without a font, reserve a conservative full-em width per code point.
            std::size_t characters = 0;
            for (unsigned char character : value)
                if ((character & 0xc0) != 0x80)
                    ++characters;
            return static_cast<float>(characters) * static_cast<float>(size) * 1.1f;
        }
        vizgfx::Text probe(font);
        probe.setCharacterSize(size);
        probe.setStyle(bold ? vizgfx::Text::Bold : vizgfx::Text::Regular);
        probe.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
        return probe.getLocalBounds().size.x;
    };
    const auto command_layout =
        mimir::viz::makeCommandCardLayout(static_cast<float>(panel_w), command_labels, primary_hint,
                                          command_status, measure_command_text);
    const float command_y = static_cast<float>(metrics_y);
    const float command_height = command_layout.height;
    last_commands_rect_ = make_rect(static_cast<float>(metrics_x), command_y,
                                    static_cast<float>(panel_w), command_height);
    vizgfx::RectangleShape command_card({static_cast<float>(panel_w), command_height});
    command_card.setPosition({static_cast<float>(metrics_x), command_y});
    command_card.setFillColor(mimir::viz::theme::header);
    command_card.setOutlineColor(vizgfx::Color(59, 68, 82));
    command_card.setOutlineThickness(1.f);
    window->draw(command_card);
    if (font_loaded) {
        vizgfx::Text title(font);
        title.setCharacterSize(14);
        title.setStyle(vizgfx::Text::Bold);
        title.setPosition({static_cast<float>(metrics_x) + 8.f, command_y + 5.f});
        title.setFillColor(mimir::viz::theme::text);
        title.setString("Pilotage");
        window->draw(title);
    }
    auto drawCommand = [&](int index, vizgfx::Color color,
                           std::optional<vizgfx::FloatRect> &hitbox) {
        const bool primary = index == 0;
        const auto &layout = command_layout.buttons[static_cast<std::size_t>(index)];
        const float bw = layout.bounds.width, bh = layout.bounds.height;
        const float bx = static_cast<float>(metrics_x) + layout.bounds.x;
        const float by = command_y + layout.bounds.y;
        hitbox = make_rect(bx, by, bw, bh);
        const bool hovered = hitbox->contains(picker_mouse_) && !show_help_overlay_ &&
                             !zoom_active_ && !config_editor_.visible;
        const auto fill =
            primary
                ? color
                : (index == 1 ? vizgfx::Color(78, 43, 49)
                              : ((index == 8 || index == 9) ? color : mimir::viz::theme::control));
        mimir::viz::ui::buttonSurface(*window, *hitbox, fill, hovered);
        if (!primary && index >= 2 && index <= 5)
            mimir::viz::ui::roundedRect(*window, {{bx + 3.f, by + 8.f}, {3.f, bh - 16.f}}, color,
                                        1.f);
        if (primary) {
            const float icon_y = by + (bh - 18.f) * .5f;
            if (paused) {
                for (int i = 0; i < 10; ++i) {
                    vizgfx::RectangleShape stroke({1.f, float(18 - 2 * std::abs(i - 1))});
                    stroke.setPosition({bx + 15.f + i, icon_y + std::abs(i - 1)});
                    stroke.setFillColor(vizgfx::Color::White);
                    window->draw(stroke);
                }
            } else {
                for (float dx : {15.f, 23.f}) {
                    vizgfx::RectangleShape bar({4.f, 16.f});
                    bar.setPosition({bx + dx, icon_y + 1.f});
                    bar.setFillColor(vizgfx::Color::White);
                    window->draw(bar);
                }
            }
        }
        if (font_loaded) {
            vizgfx::Text text(font);
            text.setCharacterSize(layout.text_size);
            text.setStyle(vizgfx::Text::Bold);
            text.setFillColor(mimir::viz::theme::text);
            auto drawLine = [&](const std::string &line, float x, float y) {
                text.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
                const auto bounds = text.getLocalBounds();
                text.setPosition({x - bounds.position.x, y - bounds.position.y});
                window->draw(text);
            };
            for (std::size_t line = 0; line < layout.lines.size(); ++line)
                drawLine(layout.lines[line], bx + layout.text_x,
                         by + layout.text_y + line * layout.line_height);
            if (primary) {
                text.setCharacterSize(10);
                text.setStyle(vizgfx::Text::Regular);
                text.setFillColor(vizgfx::Color(198, 218, 239));
                for (std::size_t line = 0; line < command_layout.primary_hint_lines.size(); ++line)
                    drawLine(command_layout.primary_hint_lines[line], bx + layout.text_x,
                             command_y + command_layout.primary_hint_y + line * 12.f);
            }
        }
    };
    drawCommand(0, paused ? vizgfx::Color(35, 145, 95) : vizgfx::Color(40, 110, 170),
                last_pause_button_rect_);
    drawCommand(1, vizgfx::Color(155, 55, 55), last_stop_button_rect_);
    drawCommand(2, validation_on ? vizgfx::Color(35, 115, 75) : vizgfx::Color(65, 75, 85),
                last_validation_button_rect_);
    drawCommand(3, skips_on ? vizgfx::Color(35, 115, 75) : vizgfx::Color(65, 75, 85),
                last_skip_button_rect_);
    drawCommand(7, vizgfx::Color(65, 95, 155), last_debug_json_button_rect_);
    drawCommand(8, vizgfx::Color(55, 125, 105), last_graph_report_button_rect_);
    const vizgfx::Color latent_button_color =
        latent_state == mimir::viz::LatentSpaceControl::State::Unavailable
            ? vizgfx::Color(65, 75, 85)
        : latent_state == mimir::viz::LatentSpaceControl::State::Failed
            ? vizgfx::Color(145, 75, 65)
            : vizgfx::Color(75, 105, 155);
    drawCommand(9, latent_button_color, last_latent_space_button_rect_);
    if (font_loaded) {
        vizgfx::Text text(font);
        text.setCharacterSize(11);
        text.setFillColor(report_state == GraphReportControl::State::Failed
                              ? vizgfx::Color(240, 145, 135)
                              : vizgfx::Color(145, 215, 235));
        for (std::size_t line = 0; line < command_layout.status_lines.size(); ++line) {
            const auto &value = command_layout.status_lines[line];
            text.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
            const auto bounds = text.getLocalBounds();
            text.setPosition({static_cast<float>(metrics_x) + 8.f - bounds.position.x,
                              command_y + command_layout.status_y +
                                  line * command_layout.status_line_height - bounds.position.y});
            window->draw(text);
        }
    }
    metrics_y += static_cast<int>(command_height) + 28;
    metrics_content_height += command_height + 28.f;

    auto drawMetricBox = [&](int y_offset, vizgfx::Color color) {
        vizgfx::RectangleShape box(vizgfx::Vector2f(static_cast<float>(panel_w), 20));
        box.setPosition(vizgfx::Vector2f(metrics_x, metrics_y + y_offset));
        box.setFillColor(vizgfx::Color(38, 43, 52));
        window->draw(box);
        vizgfx::RectangleShape marker({3.f, 20.f});
        marker.setPosition(box.getPosition());
        marker.setFillColor(color);
        window->draw(marker);
    };

    // Epoch (bleu)
    drawMetricBox(0, vizgfx::Color(50, 100, 180, 200));

    // Batch (vert)
    drawMetricBox(line_height, vizgfx::Color(50, 150, 80, 200));

    // Loss (orange/rouge selon valeur)
    vizgfx::Color loss_color =
        current_loss > 100.0f ? vizgfx::Color(200, 80, 50, 200) : vizgfx::Color(180, 140, 50, 200);
    drawMetricBox(line_height * 2, loss_color);

    // Learning rate (violet)
    drawMetricBox(line_height * 3, vizgfx::Color(140, 80, 180, 200));

    // Texte best-effort
    if (font_loaded) {
        auto drawText = [&](int y_offset, const std::string &s) {
            vizgfx::Text t(font);
            t.setFont(font);
            t.setCharacterSize(14);
            t.setFillColor(vizgfx::Color(230, 230, 235));
            t.setPosition(vizgfx::Vector2f(static_cast<float>(metrics_x + 6),
                                           static_cast<float>(metrics_y + y_offset - 2)));
            t.setString(vizgfx::String::fromUtf8(s.begin(), s.end()));
            window->draw(t);
        };

        auto drawSection = [&](int y_offset, const std::string &title, vizgfx::Color color) {
            vizgfx::RectangleShape bar(vizgfx::Vector2f(static_cast<float>(panel_w), 18.f));
            bar.setPosition(vizgfx::Vector2f(static_cast<float>(metrics_x),
                                             static_cast<float>(metrics_y + y_offset)));
            bar.setFillColor(vizgfx::Color(color.r, color.g, color.b, 75));
            window->draw(bar);
            vizgfx::Text t(font);
            t.setCharacterSize(11);
            t.setStyle(vizgfx::Text::Bold);
            t.setFillColor(color);
            t.setPosition(vizgfx::Vector2f(static_cast<float>(metrics_x + 6),
                                           static_cast<float>(metrics_y + y_offset + 1)));
            t.setString(vizgfx::String::fromUtf8(title.begin(), title.end()));
            window->draw(t);
        };

        auto drawTag = [&](float x, float y, const std::string &label, vizgfx::Color color) {
            const float w = std::max(48.f, 8.f * static_cast<float>(label.size()) + 12.f);
            vizgfx::RectangleShape box(vizgfx::Vector2f(w, 18.f));
            box.setPosition(vizgfx::Vector2f(x, y));
            box.setFillColor(vizgfx::Color(color.r, color.g, color.b, 95));
            box.setOutlineColor(vizgfx::Color(color.r, color.g, color.b, 220));
            box.setOutlineThickness(1.f);
            window->draw(box);
            vizgfx::Text t(font);
            t.setCharacterSize(11);
            t.setFillColor(vizgfx::Color(245, 245, 248));
            t.setPosition(vizgfx::Vector2f(x + 6.f, y + 1.f));
            t.setString(label);
            window->draw(t);
        };

        auto drawTableRow = [&](int y_offset, const std::string &label, const std::string &value,
                                vizgfx::Color accent) {
            vizgfx::RectangleShape row(vizgfx::Vector2f(static_cast<float>(panel_w), 21.f));
            row.setPosition(vizgfx::Vector2f(static_cast<float>(metrics_x),
                                             static_cast<float>(metrics_y + y_offset - 2)));
            row.setFillColor(vizgfx::Color(48, 48, 48));
            window->draw(row);
            vizgfx::RectangleShape mark(vizgfx::Vector2f(3.f, 21.f));
            mark.setPosition(row.getPosition());
            mark.setFillColor(accent);
            window->draw(mark);
            vizgfx::Text key(font);
            key.setCharacterSize(12);
            key.setStyle(vizgfx::Text::Bold);
            key.setFillColor(accent);
            key.setPosition(vizgfx::Vector2f(static_cast<float>(metrics_x + 8),
                                             static_cast<float>(metrics_y + y_offset)));
            key.setString(vizgfx::String::fromUtf8(label.begin(), label.end()));
            window->draw(key);
            vizgfx::Text val(font);
            val.setCharacterSize(12);
            val.setFillColor(vizgfx::Color(228, 231, 238));
            val.setPosition(vizgfx::Vector2f(
                static_cast<float>(metrics_x) + std::max(112.f, key.getLocalBounds().size.x + 20.f),
                static_cast<float>(metrics_y + y_offset)));
            val.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
            window->draw(val);
        };

        drawText(0, "Epoch " + std::to_string(current_epoch) + "/" +
                        std::to_string(std::max(1, current_total_epochs)));
        drawText(line_height, "Batch " + std::to_string(current_batch) + "/" +
                                  std::to_string(std::max(1, current_total_batches)));
        {
            if (current_detection_metrics_.enabled) {
                drawText(line_height * 2, "Loss=" + format_decimal(current_loss, 8) +
                                              " avg=" + format_decimal(current_avg_loss, 8));
            } else if (current_model_metrics_.count("cross_entropy")) {
                const auto metric = [this](const char *name) {
                    const auto it = current_model_metrics_.find(name);
                    return it == current_model_metrics_.end() ? std::string("n/a")
                                                              : format_decimal(it->second, 5);
                };
                drawText(line_height * 2, "Loss=" + format_decimal(current_loss, 8) +
                                              " avg=" + format_decimal(current_avg_loss, 8) +
                                              " CE=" + metric("cross_entropy") +
                                              " PPL=" + metric("perplexity") +
                                              " top1=" + metric("next_token_accuracy_pct") + "%");
            } else {
                const std::string recon_name = canonical_recon_loss_name(current_recon_loss_type);
                const float recon_normalized =
                    normalized_recon_loss(current_mse, current_recon_loss_type);
                drawText(line_height * 2, "Loss=" + format_decimal(current_loss, 8) +
                                              " avg=" + format_decimal(current_avg_loss, 8) + " " +
                                              recon_name +
                                              "_norm=" + format_decimal(recon_normalized, 8) +
                                              " ent=" + format_decimal(current_ent, 8));
            }
        }
        {
            drawText(line_height * 3, "LR=" + format_decimal(current_lr, 10));
        }

        // -------------------------
        // Live tuning controls
        // -------------------------
        const int live_y0 = line_height * 4 + 30;
        const int live_row_h = 42;
        const int label_w = 82;
        const int value_w = 110;
        const float track_h = 10.f;
        const float thumb_w = 10.f;
        const float thumb_h = 16.f;
        bool split_kl_available = false;
        for (const auto &entry : std::atomic_load(&runtime_config_)->snapshot()) {
            if (entry.key == "kl_mu_weight" || entry.key == "kl_logvar_weight") {
                split_kl_available = true;
                const float value = entry.pending.value_or(entry.value).get<float>();
                (entry.key == "kl_mu_weight" ? live_ui_kl_mu_weight_ : live_ui_kl_logvar_weight_) =
                    value;
            }
        }
        const int rows = split_kl_available ? 6 : 4;

        auto drawSliderRow = [&](int row, const std::string &label, float t,
                                 const std::string &value, LiveInputTarget input_target,
                                 const std::string &min_label, const std::string &max_label,
                                 std::optional<vizgfx::FloatRect> &out_track,
                                 std::optional<vizgfx::FloatRect> &out_thumb,
                                 std::optional<vizgfx::FloatRect> &out_value_box) {
            const float y = static_cast<float>(metrics_y + live_y0 + row * live_row_h);
            const float x0 = static_cast<float>(metrics_x + 6);
            const float x_track = static_cast<float>(metrics_x + label_w);
            const float x_value = static_cast<float>(metrics_x + panel_w - value_w - 6);
            const float w_track = std::max(20.f, x_value - x_track - 10.f);

            // Label
            {
                vizgfx::Text tt(font);
                tt.setFont(font);
                tt.setCharacterSize(13);
                tt.setFillColor(vizgfx::Color(225, 225, 235));
                tt.setPosition(vizgfx::Vector2f(x0, y - 2.f));
                tt.setString(vizgfx::String::fromUtf8(label.begin(), label.end()));
                window->draw(tt);
            }

            // Track
            const float tt = clamp01(t);
            const float track_y = y + 7.f;
            vizgfx::RectangleShape track(vizgfx::Vector2f(w_track, track_h));
            track.setPosition(vizgfx::Vector2f(x_track, track_y));
            track.setFillColor(vizgfx::Color(55, 55, 60, 210));
            track.setOutlineColor(vizgfx::Color(90, 90, 95, 220));
            track.setOutlineThickness(1);
            window->draw(track);

            vizgfx::RectangleShape fill(vizgfx::Vector2f(w_track * tt, track_h));
            fill.setPosition(vizgfx::Vector2f(x_track, track_y));
            fill.setFillColor(vizgfx::Color(90, 140, 200, 220));
            window->draw(fill);

            // Graduation: 5 repères visibles pour guider le réglage.
            for (int gi = 0; gi <= 4; ++gi) {
                const float gt = static_cast<float>(gi) / 4.0f;
                const float gx = x_track + gt * w_track;
                vizgfx::RectangleShape tick(vizgfx::Vector2f(1.0f, 5.0f));
                tick.setPosition(vizgfx::Vector2f(gx, track_y + track_h + 1.0f));
                tick.setFillColor(vizgfx::Color(145, 145, 160, 210));
                window->draw(tick);
            }

            if (font_loaded) {
                vizgfx::Text tmin(font);
                tmin.setFont(font);
                tmin.setCharacterSize(10);
                tmin.setFillColor(vizgfx::Color(178, 178, 190));
                tmin.setPosition(vizgfx::Vector2f(x_track, track_y + track_h + 7.0f));
                tmin.setString(vizgfx::String::fromUtf8(min_label.begin(), min_label.end()));
                window->draw(tmin);

                vizgfx::Text tmax(font);
                tmax.setFont(font);
                tmax.setCharacterSize(10);
                tmax.setFillColor(vizgfx::Color(178, 178, 190));
                tmax.setPosition(vizgfx::Vector2f(x_track + w_track -
                                                      8.0f * static_cast<float>(max_label.size()),
                                                  track_y + track_h + 7.0f));
                tmax.setString(vizgfx::String::fromUtf8(max_label.begin(), max_label.end()));
                window->draw(tmax);
            }

            const float thumb_x = x_track + w_track * tt - thumb_w * 0.5f;
            vizgfx::RectangleShape thumb(vizgfx::Vector2f(thumb_w, thumb_h));
            thumb.setPosition(vizgfx::Vector2f(thumb_x, track_y + track_h * 0.5f - thumb_h * 0.5f));
            thumb.setFillColor(vizgfx::Color(210, 210, 220, 235));
            thumb.setOutlineColor(vizgfx::Color(30, 30, 30, 220));
            thumb.setOutlineThickness(1);
            window->draw(thumb);

            out_track = make_rect(x_track, track_y, w_track, track_h);
            out_thumb = make_rect(thumb.getPosition().x, thumb.getPosition().y, thumb_w, thumb_h);

            // Cellule de saisie valeur (clic pour éditer)
            {
                const bool editing = (live_input_target_ == input_target);
                const bool invalid = editing && (live_input_error_until_ms_ > steady_now_ms());
                const float vb_h = 18.0f;
                const float vb_y = y + 1.0f;

                vizgfx::RectangleShape vb(vizgfx::Vector2f(static_cast<float>(value_w), vb_h));
                vb.setPosition(vizgfx::Vector2f(x_value, vb_y));
                vb.setFillColor(editing ? vizgfx::Color(44, 58, 74, 225)
                                        : vizgfx::Color(34, 36, 44, 215));
                vb.setOutlineColor(invalid ? vizgfx::Color(230, 110, 110, 235)
                                           : vizgfx::Color(98, 104, 120, 225));
                vb.setOutlineThickness(1.0f);
                window->draw(vb);

                out_value_box = make_rect(x_value, vb_y, static_cast<float>(value_w), vb_h);

                vizgfx::Text tt(font);
                tt.setFont(font);
                tt.setCharacterSize(13);
                tt.setFillColor(vizgfx::Color(225, 225, 235));
                tt.setPosition(vizgfx::Vector2f(x_value + 4.0f, y - 1.f));

                std::string shown = editing ? live_input_buffer_ : value;
                if (editing)
                    shown += "_";
                tt.setString(vizgfx::String::fromUtf8(shown.begin(), shown.end()));
                window->draw(tt);
            }
        };

        drawCommand(4, live_on_rt ? vizgfx::Color(35, 115, 75) : vizgfx::Color(65, 75, 85),
                    last_live_overrides_box_);
        drawCommand(5, live_ui_kl_enabled_ ? vizgfx::Color(35, 115, 75) : vizgfx::Color(65, 75, 85),
                    last_live_kl_enable_box_);
        drawCommand(6, vizgfx::Color(80, 70, 125), last_live_recon_loss_box_);
        drawSection(line_height * 4 + 6, "Reglages", vizgfx::Color(150, 190, 235));

        // LR (log scale)
        {
            drawSliderRow(0, "LR", t_from_lr(live_ui_lr_), format_decimal(live_ui_lr_, 10),
                          LiveInputTarget::LR, "1e-7", "1e-3", last_live_lr_track_,
                          last_live_lr_thumb_, last_live_lr_value_box_);
        }

        // LR warmup
        {
            const int warmup_total = std::max(0, live_ui_lr_warmup_steps_);
            const int warmup_done = std::min(std::max(0, current_opt_step), warmup_total);
            const bool native_progress = !live_on_rt && warmup_total > 0;
            drawSliderRow(
                1, "LR wu",
                native_progress ? static_cast<float>(warmup_done) / static_cast<float>(warmup_total)
                                : t_from_warmup(live_ui_lr_warmup_steps_),
                native_progress ? std::to_string(warmup_done) + "/" + std::to_string(warmup_total)
                                : std::to_string(live_ui_lr_warmup_steps_) + " steps",
                LiveInputTarget::LRWarmup, "0", "5e4", last_live_lrwu_track_, last_live_lrwu_thumb_,
                last_live_lrwu_value_box_);
        }

        // KL beta
        {
            drawSliderRow(2, "KL beta", t_from_klbeta(live_ui_kl_beta_),
                          format_decimal(live_ui_kl_beta_, 8), LiveInputTarget::KLBeta, "0", "1",
                          last_live_klb_track_, last_live_klb_thumb_, last_live_klb_value_box_);
        }

        // KL warmup
        {
            const int warmup_total = std::max(0, live_ui_kl_warmup_steps_);
            const int warmup_done = std::min(std::max(0, current_opt_step), warmup_total);
            const bool native_progress = !live_on_rt && warmup_total > 0;
            drawSliderRow(
                3, "KL wu",
                native_progress ? static_cast<float>(warmup_done) / static_cast<float>(warmup_total)
                                : t_from_warmup(live_ui_kl_warmup_steps_),
                native_progress ? std::to_string(warmup_done) + "/" + std::to_string(warmup_total)
                                : std::to_string(live_ui_kl_warmup_steps_) + " steps",
                LiveInputTarget::KLWarmup, "0", "5e4", last_live_klwu_track_, last_live_klwu_thumb_,
                last_live_klwu_value_box_);
        }

        if (split_kl_available) {
            drawSliderRow(4, "MU x", live_ui_kl_mu_weight_ / 4.f,
                          format_decimal(live_ui_kl_mu_weight_, 8), LiveInputTarget::KLMu,
                          "0 (off)", "4", last_live_mu_track_, last_live_mu_thumb_,
                          last_live_mu_value_box_);
            drawSliderRow(5, "Logvar x", live_ui_kl_logvar_weight_ / 4.f,
                          format_decimal(live_ui_kl_logvar_weight_, 8), LiveInputTarget::KLLogvar,
                          "0 (off)", "4", last_live_logvar_track_, last_live_logvar_thumb_,
                          last_live_logvar_value_box_);
        }

        int extra_y = live_y0 + rows * live_row_h + 26;
        if (current_detection_metrics_.enabled) {
            drawSection(extra_y - 22, "DÉTECTION", vizgfx::Color(235, 135, 90));
            drawTableRow(extra_y, "LOSSES",
                         "obj=" + format_decimal(current_detection_metrics_.object_loss, 8) +
                             "  box=" + format_decimal(current_detection_metrics_.box_loss, 8) +
                             "  cls=" + format_decimal(current_detection_metrics_.class_loss, 8),
                         vizgfx::Color(235, 155, 90));
            drawTableRow(extra_y + line_height, "TARGETS",
                         "positive_cells=" +
                             std::to_string(current_detection_metrics_.positive_cells),
                         vizgfx::Color(120, 205, 170));
            extra_y += 2 * line_height + 24;
        }
        drawSection(extra_y - 22, "RUNTIME / OPTIMIZER", vizgfx::Color(180, 145, 235));
        {
            std::string s;
            const auto cross_entropy = current_model_metrics_.find("cross_entropy");
            if (cross_entropy != current_model_metrics_.end()) {
                const auto metric = [this](const char *name) {
                    const auto it = current_model_metrics_.find(name);
                    return it == current_model_metrics_.end() ? std::string("n/a")
                                                              : format_decimal(it->second, 6);
                };
                s = "objective=cross_entropy  value=" + format_decimal(cross_entropy->second, 8) +
                    "  perplexity=" + metric("perplexity") +
                    "  next_token_accuracy_pct=" + metric("next_token_accuracy_pct");
            } else {
                const std::string recon_name = canonical_recon_loss_name(current_recon_loss_type);
                s = "t=" + format_decimal(current_timestep, 8) + "  " + recon_name + "=" +
                    format_decimal(current_mse, 8) + "  norm=" +
                    format_decimal(normalized_recon_loss(current_mse, current_recon_loss_type), 8);
            }
            drawTableRow(extra_y, "SIGNAL", s, vizgfx::Color(105, 190, 230));
        }

        if (current_kl_beta_effective > 0.0f) {
            drawTableRow(extra_y + line_height, "KL",
                         "beta_eff=" + format_decimal(current_kl_beta_effective, 8) +
                             "  kl=" + format_decimal(current_kl, 8),
                         vizgfx::Color(205, 125, 230));
            extra_y += line_height;
        }
        drawTableRow(extra_y + line_height, "GRAD",
                     "norm=" + format_decimal(current_grad_norm, 8) +
                         "  max=" + format_decimal(current_grad_max, 8),
                     vizgfx::Color(235, 155, 80));
        const auto &gd = current_gradient_diagnostics_;
        const bool finite_gradients = gd.samples > gd.nonfinite;
        drawTableRow(extra_y + 2 * line_height, "clip_rate",
                     (gd.samples ? format_decimal(gd.clip_rate, 2) + " %" : "n/a") +
                         "  n=" + std::to_string(gd.samples) + "/256 updates (pre-clip)" +
                         (gd.nonfinite ? "  nonfinite=" + std::to_string(gd.nonfinite) : ""),
                     vizgfx::Color(235, 155, 80));
        drawTableRow(extra_y + 3 * line_height, "grad_norm median / p95",
                     finite_gradients ? format_decimal(gd.grad_norm_median, 8) + " / " +
                                            format_decimal(gd.grad_norm_p95, 8)
                                      : "n/a",
                     vizgfx::Color(235, 155, 80));
        drawTableRow(extra_y + 4 * line_height, "grad_norm unclipped_max",
                     finite_gradients ? format_decimal(gd.grad_norm_unclipped_max, 8) : "n/a",
                     vizgfx::Color(235, 155, 80));
        drawTableRow(extra_y + 5 * line_height, "PERF",
                     std::to_string(current_batch_time_ms) +
                         "ms  bps=" + format_decimal(current_bps, 8),
                     vizgfx::Color(90, 205, 155));
        drawTableRow(extra_y + 6 * line_height, "MEM",
                     std::to_string(current_memory_mb) +
                         "MB RSS  alloc=" + std::to_string(current_allocator_memory_mb) +
                         "MB  params=" + std::to_string(current_params),
                     vizgfx::Color(105, 165, 235));
        drawTableRow(extra_y + 7 * line_height, "OPT",
                     std::string(optimizerTypeName(static_cast<OptimizerType>(current_opt_type))) +
                         "  step=" + std::to_string(current_opt_step) +
                         "  wd=" + format_decimal(current_opt_weight_decay, 10),
                     vizgfx::Color(215, 180, 80));

        int validation_header_y = extra_y + 8 * line_height;
        const auto components = MimirViz::componentUsages(current_model_metrics_);
        if (!components.empty()) {
            drawSection(validation_header_y, "CHARGE DES COMPOSANTS", vizgfx::Color(120, 195, 220));
            int row_y = validation_header_y + 24;
            vizgfx::Text label(font);
            label.setCharacterSize(11);
            double total_ms = 0, total_bytes = 0;
            for (const auto &entry : components) {
                total_ms += entry.second.timeMs();
                total_bytes += entry.second.memoryBytes();
            }
            float usage_indent = 0;
            auto text = [&](int y, const std::string &value) {
                label.setString(vizgfx::String::fromUtf8(value.begin(), value.end()));
                label.setPosition({float(metrics_x) + 10.f + usage_indent, float(metrics_y + y)});
                label.setFillColor(vizgfx::Color(235, 238, 241));
                window->draw(label);
            };
            auto wrapped = [&](int y, const std::string &value) {
                MimirViz::wrapMeasuredUtf8(
                    value, std::max(1.f, float(panel_w) - 20.f - usage_indent),
                    [&](const std::string &part) {
                        label.setString(vizgfx::String::fromUtf8(part.begin(), part.end()));
                        return label.getLocalBounds().size.x;
                    },
                    [&](const std::string &part) {
                        text(y, part);
                        y += 15;
                    });
                return y;
            };
            auto bar = [&](int y, double fraction, const std::string &value, vizgfx::Color colour) {
                const float width = std::max(1.f, float(panel_w) - 20.f - usage_indent);
                vizgfx::RectangleShape background({width, 17.f});
                background.setPosition(
                    {float(metrics_x) + 8.f + usage_indent, float(metrics_y + y)});
                background.setFillColor(vizgfx::Color(45, 48, 54));
                window->draw(background);
                vizgfx::RectangleShape fill({width * float(fraction), 17.f});
                fill.setPosition(background.getPosition());
                fill.setFillColor(colour);
                window->draw(fill);
                text(y + 1, value);
            };
            std::map<std::string, MimirViz::UsageTreeNode> trees;
            for (const auto &entry : components)
                if (expanded_component_usage_.count(entry.first)) {
                    trees = MimirViz::componentUsageTree(
                        components, MimirViz::componentDetails(current_model_metrics_));
                    break;
                }
            std::function<void(const MimirViz::UsageTreeNode &, const MimirViz::ComponentUsage &,
                               unsigned)>
                draw_node;
            draw_node = [&](const auto &node, const auto &parent, unsigned depth) {
                usage_indent = std::min(float(depth) * 14.f, std::max(0.f, float(panel_w) * .4f));
                const int start = row_y;
                const bool open = expanded_component_usage_.count(node.id) != 0;
                row_y = wrapped(row_y, (node.children.empty() ? "  " : (open ? "[-] " : "[+] ")) +
                                           node.label);
                row_y += 2;
                const auto time = MimirViz::usageFraction(node.usage.timeMs(), parent.timeMs());
                const auto memory =
                    MimirViz::usageFraction(node.usage.memoryBytes(), parent.memoryBytes());
                bar(row_y, time,
                    "Calcul / parent : " + format_decimal(time * 100, 1) + " % | " +
                        format_decimal(node.usage.timeMs(), 2) + " ms",
                    vizgfx::Color(45, 115, 145));
                row_y += 20;
                bar(row_y, memory,
                    "Memoire / parent : " + format_decimal(memory * 100, 1) + " % | " +
                        format_decimal(node.usage.memoryBytes() / 1048576., 2) + " Mio",
                    vizgfx::Color(80, 85, 145));
                row_y += 24;
                if (!node.children.empty()) {
                    component_usage_hits_.push_back(
                        {make_rect(float(metrics_x) + 8.f + usage_indent, float(metrics_y + start),
                                   std::max(1.f, float(panel_w) - 20.f - usage_indent),
                                   float(row_y - start)),
                         node.id});
                    if (open)
                        for (const auto &child : node.children)
                            draw_node(child.second, node.usage, depth + 1);
                }
            };
            for (const auto &[name, usage] : components) {
                usage_indent = 0;
                const int start = row_y;
                const bool open = expanded_component_usage_.count(name) != 0;
                row_y = wrapped(row_y, std::string(open ? "[-] " : "[+] ") + name);
                row_y += 2;
                const auto time = MimirViz::usageFraction(usage.timeMs(), total_ms);
                const auto memory = MimirViz::usageFraction(usage.memoryBytes(), total_bytes);
                bar(row_y, time,
                    "Calcul : " + format_decimal(time * 100, 1) + " % | " +
                        format_decimal(usage.timeMs(), 2) + " ms",
                    vizgfx::Color(45, 115, 145));
                row_y += 20;
                bar(row_y, memory,
                    "Memoire suivie : " + format_decimal(memory * 100, 1) + " % | " +
                        format_decimal(usage.memoryBytes() / 1048576., 2) + " Mio",
                    vizgfx::Color(80, 85, 145));
                row_y += 24;
                component_usage_hits_.push_back(
                    {make_rect(float(metrics_x) + 8.f, float(metrics_y + start),
                               std::max(1.f, float(panel_w) - 20.f), float(row_y - start)),
                     name});
                if (open) {
                    const auto &branch = MimirViz::componentTreeBranch(trees.at(name));
                    if (branch.children.empty())
                        row_y = wrapped(row_y, "Aucun detail de bloc recu.");
                    else
                        for (const auto &child : branch.children)
                            draw_node(child.second, usage, 1);
                }
            }
            usage_indent = 0;
            row_y = wrapped(row_y, "Cliquer une barre ou un bloc : deplier / replier.");
            row_y = wrapped(row_y, "Part FWD+BWD mesuree ; poids + buffers CPU suivis.");
            row_y = wrapped(row_y, "Hors RSS, VRAM, poids pages, scratch et optimiseur.") + 9;
            validation_header_y = row_y;
        }
        if (!current_model_metrics_.empty() || !current_model_metric_text_.empty()) {
            drawSection(validation_header_y, "MÉTRIQUES DU MODÈLE", vizgfx::Color(180, 145, 235));
            int metric_y = validation_header_y + 22;
            vizgfx::Text key(font), val(font);
            key.setCharacterSize(12);
            key.setStyle(vizgfx::Text::Bold);
            val.setCharacterSize(12);
            auto measureKey = [&](const std::string &text) {
                key.setString(vizgfx::String::fromUtf8(text.begin(), text.end()));
                return key.getLocalBounds().size.x;
            };
            auto measureValue = [&](const std::string &text) {
                val.setString(vizgfx::String::fromUtf8(text.begin(), text.end()));
                return val.getLocalBounds().size.x;
            };
            float key_width = 112.f;
            for (const auto &[name, value] : current_model_metrics_)
                if (name.rfind("component_usage", 0) != 0)
                    key_width = std::max(key_width, measureKey(name));
            for (const auto &[name, value] : current_model_metric_text_)
                key_width = std::max(key_width, measureKey(name));
            auto drawModelRow = [&](const std::string &name, const std::string &value) {
                const auto layout = MimirViz::layoutMetricsTableRow(
                    name, value, float(panel_w), key_width, measureKey, measureValue);
                vizgfx::RectangleShape row({float(panel_w), layout.height});
                row.setPosition({float(metrics_x), float(metrics_y + metric_y - 2)});
                row.setFillColor(vizgfx::Color(48, 48, 48));
                window->draw(row);
                vizgfx::RectangleShape mark({3.f, layout.height});
                mark.setPosition(row.getPosition());
                mark.setFillColor(vizgfx::Color(150, 190, 235));
                window->draw(mark);
                key.setFillColor(vizgfx::Color(150, 190, 235));
                val.setFillColor(vizgfx::Color(228, 231, 238));
                for (size_t i = 0; i < layout.keys.size(); ++i) {
                    key.setString(
                        vizgfx::String::fromUtf8(layout.keys[i].begin(), layout.keys[i].end()));
                    key.setPosition(
                        {float(metrics_x) + 8.f, float(metrics_y + metric_y) + 15.f * i});
                    window->draw(key);
                }
                for (size_t i = 0; i < layout.values.size(); ++i) {
                    val.setString(
                        vizgfx::String::fromUtf8(layout.values[i].begin(), layout.values[i].end()));
                    val.setPosition({float(metrics_x) + layout.value_x,
                                     float(metrics_y + metric_y) + 15.f * i});
                    window->draw(val);
                }
                metric_y += int(std::ceil(layout.height)) + 3;
            };
            // Show the effective dataset template before numerical training metrics.
            for (const auto &name :
                 {"Template dataset", "Mode du template", "Profil dataset", "Format dataset",
                  "Balises du template", "Rôles du template"}) {
                const auto found = current_model_metric_text_.find(name);
                if (found != current_model_metric_text_.end())
                    drawModelRow(found->first, found->second);
            }
            for (const auto &[name, value] : current_model_metrics_) {
                if (name.rfind("component_usage", 0) == 0)
                    continue;
                std::string text = format_decimal(value, 8);
                if (std::isfinite(value) && value != 0.0 &&
                    (std::abs(value) < 1e-6 || std::abs(value) >= 1e8)) {
                    std::ostringstream precise;
                    precise << std::setprecision(7) << std::defaultfloat << value;
                    text = precise.str();
                }
                drawModelRow(name, text);
            }
            validation_header_y = metric_y + 4;
        }
        int after_validation_y = validation_header_y + 3 * line_height;
        metrics_content_height =
            66.f + command_height + 28.f + static_cast<float>(after_validation_y + 20);

        {
            const int validation_status_y = validation_header_y + 22;
            const int validation_result_y = validation_status_y + line_height;
            std::string s;
            if (current_val_in_progress) {
                s = "Val: EN COURS";
                if (current_val_step > 0)
                    s += " @" + std::to_string(current_val_step);
                if (current_val_total > 0) {
                    s += " " + std::to_string(std::clamp(current_val_done, 0, current_val_total)) +
                         "/" + std::to_string(current_val_total);
                } else if (current_val_done > 0) {
                    s += " done=" + std::to_string(current_val_done);
                }
            } else if (!current_val_has) {
                s = "Val: —";
            } else {
                s = "Val@" + std::to_string(current_val_step) + " " +
                    (current_val_ok ? "OK" : "FAIL") +
                    " items=" + std::to_string(current_val_items);
            }
            drawSection(validation_header_y, "VALIDATION", vizgfx::Color(100, 190, 235));
            drawTableRow(validation_status_y, "STATUS", s, vizgfx::Color(100, 190, 235));

            if (current_val_has && !current_val_in_progress && !current_val_feedback.empty()) {
                vizgfx::Color tag_color(145, 150, 165);
                if (current_val_feedback == "reward")
                    tag_color = vizgfx::Color(65, 205, 115);
                else if (current_val_feedback == "penalty")
                    tag_color = vizgfx::Color(235, 85, 85);
                else if (current_val_feedback == "plateau")
                    tag_color = vizgfx::Color(225, 175, 65);
                else if (current_val_feedback == "kl_collapse" ||
                         current_val_feedback == "kl_excess")
                    tag_color = vizgfx::Color(205, 105, 225);
                drawTag(static_cast<float>(metrics_x + std::max(120, panel_w - 130)),
                        static_cast<float>(metrics_y + validation_status_y), current_val_feedback,
                        tag_color);
            }

            // Afficher les métriques de validation dès qu'on en a (même partiellement).
            if (current_val_has || current_val_in_progress) {
                std::ostringstream ss;
                if (current_detection_metrics_.enabled &&
                    current_detection_metrics_.validation_has) {
                    ss << "P=" << format_decimal(current_detection_metrics_.precision * 100.0f, 2)
                       << "%  R=" << format_decimal(current_detection_metrics_.recall * 100.0f, 2)
                       << "%  F1=" << format_decimal(current_detection_metrics_.f1 * 100.0f, 2)
                       << "%  IoU="
                       << format_decimal(current_detection_metrics_.mean_iou * 100.0f, 2) << "%";
                } else if (current_model_metrics_.count("last_validation_cross_entropy")) {
                    const auto metric = [this](const char *name) {
                        const auto it = current_model_metrics_.find(name);
                        return it == current_model_metrics_.end() ? std::string("n/a")
                                                                  : format_decimal(it->second, 6);
                    };
                    ss << "val CE=" << metric("last_validation_cross_entropy")
                       << "  PPL=" << metric("last_validation_perplexity")
                       << "  top1=" << metric("last_validation_next_token_accuracy_pct")
                       << "%  tokens=" << metric("last_validation_active_tokens");
                } else {
                    ss << "val recon=" << format_decimal(current_val_recon, 8)
                       << " kl=" << format_decimal(current_val_kl, 8);
                    if (std::fabs(current_val_align) > 1e-9f) {
                        ss << " align=" << format_decimal(current_val_align, 8);
                    }
                }
                drawTableRow(validation_result_y, "RESULT", ss.str(), vizgfx::Color(115, 210, 160));
                if (current_detection_metrics_.enabled &&
                    current_detection_metrics_.validation_has) {
                    drawTableRow(
                        validation_result_y + line_height, "MATCHES",
                        "TP=" + std::to_string(current_detection_metrics_.true_positive) +
                            "  FP=" + std::to_string(current_detection_metrics_.false_positive) +
                            "  FN=" + std::to_string(current_detection_metrics_.false_negative),
                        vizgfx::Color(120, 190, 235));
                    after_validation_y += line_height;
                    metrics_content_height =
                        66.f + command_height + 28.f + static_cast<float>(after_validation_y + 20);
                }
            }
        }

        // Texte dataset : cartes indépendantes avec clipping et scroll interne.
        if (show_prompt_text_ && has_dataset_text) {
            int y = after_validation_y;
            drawSection(y, "PROMPT / TOKENIZER / ENCODER", vizgfx::Color(100, 205, 190));
            y += 24;

            struct TextCard {
                const char *title;
                const std::string *value;
                vizgfx::Color color;
                DatasetTextSection section;
            };
            const TextCard cards[] = {
                {"PROMPT", &dataset_text_raw, vizgfx::Color(100, 190, 235),
                 DatasetTextSection::Prompt},
                {"TAGS", &dataset_text_tags, vizgfx::Color(100, 215, 145),
                 DatasetTextSection::Tags},
                {"TOKENS", &dataset_text_tokens, vizgfx::Color(225, 175, 70),
                 DatasetTextSection::Tokens},
                {dataset_text_tags.rfind("CausalLM", 0) == 0
                     ? (dataset_text_tags.find("autorégressive") != std::string::npos
                            ? "SORTIE / GÉNÉRATION"
                            : "SORTIE TOP-1 / PASSAGE")
                     : "ENCODER",
                 &dataset_text_encoded, vizgfx::Color(190, 125, 230), DatasetTextSection::Encoder},
            };
            const int card_h = 104;
            const int title_h = 22;
            const int inner_pad = 7;
            const int inner_gutter = 12;
            const int text_line_h = 18;

            for (const auto &card : cards) {
                if (!card.value || card.value->empty())
                    continue;
                const size_t index = static_cast<size_t>(card.section);
                const float card_x = static_cast<float>(metrics_x);
                const float card_y = static_cast<float>(metrics_y + y);
                const float card_w = static_cast<float>(panel_w);

                vizgfx::RectangleShape background(
                    vizgfx::Vector2f(card_w, static_cast<float>(card_h)));
                background.setPosition(vizgfx::Vector2f(card_x, card_y));
                background.setFillColor(vizgfx::Color(24, 28, 36, 220));
                background.setOutlineColor(
                    vizgfx::Color(card.color.r, card.color.g, card.color.b, 165));
                background.setOutlineThickness(1.f);
                window->draw(background);

                vizgfx::RectangleShape title_bg(
                    vizgfx::Vector2f(card_w, static_cast<float>(title_h)));
                title_bg.setPosition(vizgfx::Vector2f(card_x, card_y));
                title_bg.setFillColor(vizgfx::Color(card.color.r, card.color.g, card.color.b, 72));
                window->draw(title_bg);
                vizgfx::Text title(font);
                title.setCharacterSize(11);
                title.setStyle(vizgfx::Text::Bold);
                title.setFillColor(card.color);
                title.setPosition(vizgfx::Vector2f(card_x + 7.f, card_y + 2.f));
                const auto &card_layout = dataset_text_layouts_[index];
                title.setString(std::string(card.title) +
                                (card_layout.width >= 0.f && card_layout.cursor < card.value->size()
                                     ? "  (chargement...)"
                                     : ""));
                window->draw(title);

                const auto text_area =
                    make_rect(card_x + inner_pad, card_y + title_h + inner_pad,
                              std::max(0.f, card_w - 2 * inner_pad - inner_gutter),
                              static_cast<float>(card_h - title_h - 2 * inner_pad));
                dataset_text_content_rects_[index] = text_area;
                auto &layout = dataset_text_layouts_[index];
                const float width = std::max(1.f, text_area.size.x - 2.f);
                if (layout.width != width) {
                    layout.lines.clear();
                    layout.cursor = 0;
                    layout.paragraph_end = size_t(-1);
                    layout.width = width;
                }
                if (layout.cursor < card.value->size()) {
                    vizgfx::Text probe(font);
                    probe.setCharacterSize(12);
                    layout.cursor = MimirViz::wrapMeasuredUtf8Page(
                        *card.value, width,
                        [&](const std::string &line) {
                            probe.setString(vizgfx::String::fromUtf8(line.begin(), line.end()));
                            const auto bounds = probe.getLocalBounds();
                            return bounds.position.x + bounds.size.x;
                        },
                        [&](std::string line) { layout.lines.push_back(std::move(line)); },
                        layout.cursor, 64, &layout.paragraph_end);
                }
                const auto &lines = layout.lines;
                const float content_h = static_cast<float>(lines.size() * text_line_h);
                const float viewport_h = text_area.size.y;
                dataset_text_scroll_max_[index] = std::max(0.f, content_h - viewport_h);
                dataset_text_scroll_y_[index] =
                    std::clamp(dataset_text_scroll_y_[index], 0.f, dataset_text_scroll_max_[index]);
                dataset_text_section_rects_[index] =
                    make_rect(card_x, card_y + static_cast<float>(title_h), card_w,
                              static_cast<float>(card_h - title_h));

                // View dédiée : seul le corps de cette carte est clippé.
                const vizgfx::View metrics_view = window->getView();
                const float ww = static_cast<float>(std::max(1, window_width));
                const float hh = static_cast<float>(std::max(1, window_height));
                const float clip_left = std::max({0.f, area.position.x, text_area.position.x});
                const float clip_right = std::min(
                    {ww, area.position.x + area.size.x, text_area.position.x + text_area.size.x});
                const float clip_top = std::max({0.f, area.position.y, text_area.position.y});
                const float clip_bottom = std::min(
                    {hh, area.position.y + area.size.y, text_area.position.y + text_area.size.y});
                if (clip_right > clip_left && clip_bottom > clip_top) {
                    vizgfx::View clip_view(make_rect(clip_left, clip_top, clip_right - clip_left,
                                                     clip_bottom - clip_top));
                    clip_view.setViewport(make_rect(clip_left / ww, clip_top / hh,
                                                    (clip_right - clip_left) / ww,
                                                    (clip_bottom - clip_top) / hh));
                    window->setView(clip_view);
                    const float text_y = text_area.position.y - dataset_text_scroll_y_[index];
                    const size_t first = std::min(
                        lines.size(),
                        size_t(std::max(0.f, std::floor((clip_top - text_y) / text_line_h))));
                    const size_t last = std::min(
                        lines.size(),
                        first + size_t(std::ceil((clip_bottom - clip_top) / text_line_h)) + 2);
                    vizgfx::Text text(font);
                    text.setCharacterSize(12);
                    text.setFillColor(vizgfx::Color(225, 229, 237));
                    for (size_t line = first; line < last; ++line) {
                        text.setPosition(
                            {text_area.position.x + 1.f, text_y + float(line * text_line_h)});
                        text.setString(
                            vizgfx::String::fromUtf8(lines[line].begin(), lines[line].end()));
                        window->draw(text);
                    }
                    window->setView(metrics_view);
                }

                // Scrollbar interne toujours visible si le contenu déborde.
                if (dataset_text_scroll_max_[index] > 0.f) {
                    const float track_x = card_x + card_w - 5.f;
                    const float track_y = text_area.position.y;
                    const float track_h = text_area.size.y;
                    dataset_text_scroll_track_rects_[index] =
                        make_rect(track_x, track_y, 3.f, track_h);
                    vizgfx::RectangleShape track(vizgfx::Vector2f(3.f, track_h));
                    track.setPosition(vizgfx::Vector2f(track_x, track_y));
                    track.setFillColor(vizgfx::Color(65, 70, 82, 210));
                    window->draw(track);
                    const float ratio = viewport_h / std::max(viewport_h, content_h);
                    const float thumb_h = std::min(track_h, std::max(14.f, track_h * ratio));
                    const float progress =
                        dataset_text_scroll_y_[index] / dataset_text_scroll_max_[index];
                    vizgfx::RectangleShape thumb(vizgfx::Vector2f(3.f, thumb_h));
                    thumb.setPosition(
                        vizgfx::Vector2f(track_x, track_y + progress * (track_h - thumb_h)));
                    thumb.setFillColor(card.color);
                    window->draw(thumb);
                }
                y += card_h + 8;
            }
            metrics_content_height =
                std::max(metrics_content_height,
                         66.f + command_height + 28.f + static_cast<float>(y + line_height));
        }
    }
    setPanelContentHeight(PanelId::Metrics, metrics_content_height);
    window->setView(old_view);
}

void Visualizer::createImageTexture(ImageData &img_data, int w, int h, int channels,
                                    int display_size) {
    // Créer une image graphique à partir des pixels (grayscale/RGB/RGBA).
    if (w <= 0 || h <= 0)
        return;
    if (channels != 1 && channels != 3 && channels != 4)
        return;

    if (window && window->isOpen()) {
        // Upload texture garanti avec contexte actif (évite textures noires selon WM/driver).
        window->setActive(true);
    }

    img_data.w = w;
    img_data.h = h;
    img_data.channels = channels;
    img_data.display_size = display_size;

    vizgfx::Image sfml_image;
    sfml_image.resize(vizgfx::Vector2u(static_cast<unsigned>(w), static_cast<unsigned>(h)));

    // Si la taille ne colle pas exactement aux canaux annoncés, tenter une correction
    // best-effort pour éviter des previews noires au premier rendu.
    const size_t area = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t declared_stride = static_cast<size_t>(channels);
    const size_t expected_declared = area * declared_stride;
    if (img_data.pixels.size() != expected_declared) {
        const size_t n = img_data.pixels.size();
        if (n == area * 4ULL)
            channels = 4;
        else if (n == area * 3ULL)
            channels = 3;
        else if (n == area)
            channels = 1;
        img_data.channels = channels;
    }

    const size_t stride = static_cast<size_t>(channels);
    const size_t expected = area * stride;
    const size_t n = std::min(expected, img_data.pixels.size());

    auto at = [&](size_t idx) -> uint8_t { return (idx < n) ? img_data.pixels[idx] : 0; };

    bool force_opaque_alpha = false;
    if (channels == 4) {
        bool any_alpha = false;
        for (size_t i = 3; i < n; i += 4) {
            if (img_data.pixels[i] != 0) {
                any_alpha = true;
                break;
            }
        }
        force_opaque_alpha = !any_alpha;
    }

    for (int yy = 0; yy < h; ++yy) {
        for (int xx = 0; xx < w; ++xx) {
            const size_t base =
                (static_cast<size_t>(yy) * static_cast<size_t>(w) + static_cast<size_t>(xx)) *
                stride;
            vizgfx::Color c;
            if (channels == 1) {
                const uint8_t g = at(base);
                c = vizgfx::Color(g, g, g, 255);
            } else if (channels == 3) {
                c = vizgfx::Color(at(base + 0), at(base + 1), at(base + 2), 255);
            } else {
                c = vizgfx::Color(at(base + 0), at(base + 1), at(base + 2),
                                  force_opaque_alpha ? 255 : at(base + 3));
            }
            sfml_image.setPixel(
                vizgfx::Vector2u(static_cast<unsigned int>(static_cast<unsigned>(xx)),
                                 static_cast<unsigned int>(static_cast<unsigned>(yy))),
                c);
        }
    }

    bool loaded = img_data.texture.loadFromImage(sfml_image);
    if (!loaded) {
        // Fallback: downscale agressif puis retry (utile si la texture dépasse les limites GPU/driver).
        const unsigned max_tex = vizgfx::Texture::getMaximumSize();
        const unsigned src_w = static_cast<unsigned>(std::max(1, w));
        const unsigned src_h = static_cast<unsigned>(std::max(1, h));

        const unsigned hard_cap = std::max(64u, std::min(1024u, max_tex > 0 ? max_tex : 1024u));
        const unsigned dw = std::max(1u, std::min(src_w, hard_cap));
        const unsigned dh = std::max(1u, std::min(src_h, hard_cap));

        if (dw != src_w || dh != src_h) {
            vizgfx::Image down;
            down.resize(vizgfx::Vector2u(dw, dh));
            for (unsigned yy = 0; yy < dh; ++yy) {
                const unsigned sy = (yy * src_h) / dh;
                for (unsigned xx = 0; xx < dw; ++xx) {
                    const unsigned sx = (xx * src_w) / dw;
                    down.setPixel(
                        vizgfx::Vector2u(static_cast<unsigned int>(xx),
                                         static_cast<unsigned int>(yy)),
                        sfml_image.getPixel(vizgfx::Vector2u(static_cast<unsigned int>(sx),
                                                             static_cast<unsigned int>(sy))));
                }
            }
            loaded = img_data.texture.loadFromImage(down);
        }
    }

    if (!loaded) {
        return;
    }

    img_data.texture.setSmooth(true);
    img_data.sprite.setTexture(img_data.texture, true);

    // Mettre à l'échelle pour affichage (fit-to-square)
    const float sx = static_cast<float>(display_size) / static_cast<float>(w);
    const float sy = static_cast<float>(display_size) / static_cast<float>(h);
    const float scale = std::min(sx, sy);
    img_data.sprite.setScale(vizgfx::Vector2f(scale, scale));
}

vizgfx::Color Visualizer::getLossColor(float loss) {
    // Gradient vert -> jaune -> rouge basé sur la loss
    if (loss < 50.0f) {
        return vizgfx::Color(100, 200, 100); // Vert
    } else if (loss < 150.0f) {
        return vizgfx::Color(200, 200, 100); // Jaune
    } else {
        return vizgfx::Color(200, 100, 100); // Rouge
    }
}

void Visualizer::saveLossHistory(const std::string &filepath) const {
    if (!MetricsCsv::write(filepath, full_loss_history))
        std::cerr << "Erreur: impossible d'ouvrir " << filepath << " pour écriture" << std::endl;
}
