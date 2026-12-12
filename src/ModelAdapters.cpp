#include "Model.hpp"
#include "runtimes/ConvolutionND.hpp"
#include "runtimes/HybridAttentionGeometry.hpp"
#include "runtimes/DistributedRuntime.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "runtimes/optimizers/OptimizerDispatch.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

namespace {
using Adapter = Mimir::Adapters::LowRankAdapter;

struct Matrix {
    std::string component;
    size_t offset, rows, cols;
    bool transposed = false;
};

size_t product(size_t a, size_t b) {
    if (!a || !b || a > std::numeric_limits<size_t>::max() / sizeof(float) / b) {
        throw std::invalid_argument("Invalid adapter dimensions");
    }
    return a * b;
}

size_t positive(int x) {
    if (x <= 0) {
        throw std::invalid_argument("Adapter dimensions must be positive");
    }
    return size_t(x);
}

std::vector<Matrix> matrices(const Layer &l) {
    switch (l.type_enum) {
    case LayerType::Linear:
        return {{"weight", 0, positive(l.out_features), positive(l.in_features)}};
    case LayerType::Embedding:
    case LayerType::EmbeddingBag:
        return {{"weight", 0, positive(l.vocab_size), positive(l.embed_dim)}};
    case LayerType::Conv1d:
        if (l.groups != 1) {
            throw std::invalid_argument("Grouped Conv1d adapters unsupported");
        }
        return {{"weight", 0, positive(l.out_channels),
                 product(positive(l.in_channels), positive(l.get_kernel_h()))}};
    case LayerType::Conv2d: {
        if (l.groups != 1 || (l.kernel_w > 0 && l.kernel_w != l.get_kernel_h())) {
            throw std::invalid_argument("Grouped or rectangular Conv2d adapters unsupported");
        }
        const auto k = positive(l.get_kernel_h());
        return {{"weight", 0, positive(l.out_channels),
                 product(positive(l.in_channels), product(k, k))}};
    }
    case LayerType::DepthwiseConv2d: {
        const auto k = positive(l.get_kernel_h());
        return {{"weight", 0, positive(l.in_channels), product(k, k)}};
    }
    case LayerType::Conv3d:
    case LayerType::Conv4d: {
        const auto g = RuntimeConvolutionND::checkedGeometry(l);
        return {{"weight", 0, size_t(g.out_channels),
                 product(size_t(g.in_per_group), g.kernel_spatial)}};
    }
    case LayerType::SelfAttention:
    case LayerType::MultiHeadAttention: {
        const auto d = positive(l.embed_dim);
        size_t kv = d;
        const bool gqa = l.type_enum == LayerType::MultiHeadAttention && l.num_kv_heads > 0 &&
                         l.rope_theta > 0.f;
        if (gqa) {
            const auto heads = positive(l.num_heads), kh = positive(l.num_kv_heads);
            if (d % heads || heads % kh) {
                throw std::invalid_argument("Invalid GQA adapter geometry");
            }
            kv = product(kh, d / heads);
        }
        const auto qs = product(d, d), ks = product(kv, d);
        return {{"q_proj", 0, d, d},
                {"k_proj", qs, kv, d},
                {"v_proj", qs + ks, kv, d},
                {"o_proj", qs + 2 * ks, d, d, !gqa}};
    }
    case LayerType::CrossAttention: {
        const auto d = positive(l.embed_dim > 0 ? l.embed_dim : l.head_dim * l.num_heads),
                   kv = l.in_features > 0 ? size_t(l.in_features) : d;
        const auto qs = product(d, d), ks = product(kv, 2 * d);
        // Legacy cross-attention stores [in,out] and interleaves K/V columns.
        return {{"q_proj", 0, d, d, true},
                {"kv_proj", qs, 2 * d, kv, true},
                {"o_proj", qs + ks, d, d, true}};
    }
    case LayerType::GatedDeltaNet:
    case LayerType::GatedQueryAttention: {
        const auto g = RuntimeHybridAttention::geometry(l);
        const auto d = size_t(g.model);
        if (l.type_enum == LayerType::GatedDeltaNet) {
            return {{"qkv_proj", g.qkv, g.mix_width, d},
                    {"z_proj", g.z, g.value_width, d},
                    {"beta_proj", g.beta, size_t(g.heads), d},
                    {"alpha_proj", g.alpha, size_t(g.heads), d},
                    {"o_proj", g.out, d, g.value_width}};
        }
        return {{"q_proj", g.qkv, g.q_width, d},
                {"z_proj", g.z, g.q_width, d},
                {"k_proj", g.beta, g.kv_width, d},
                {"v_proj", g.alpha, g.kv_width, d},
                {"o_proj", g.out, d, g.q_width}};
    }
    default:
        return {};
    }
}

const Layer &findLayer(const Model &m, const std::string &n) {
    const Layer *result = nullptr;
    for (const auto &l : m.getLayers()) {
        if (l.name == n) {
            if (result) {
                throw std::invalid_argument("Duplicate layer: " + n);
            }
            result = &l;
        }
    }
    if (!result) {
        throw std::invalid_argument("Missing adapter layer: " + n);
    }
    return *result;
}

bool matches(const std::string &n, const std::string &s) {
    return n == s || (n.size() > s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0 &&
                      (n[n.size() - s.size() - 1] == '/' || n[n.size() - s.size() - 1] == '.'));
}

bool frozen(const Model &m, const Layer &l) {
    if (!m.modelConfig.contains("frozen_layer_prefixes")) {
        return false;
    }
    const auto &ps = m.modelConfig.at("frozen_layer_prefixes");
    if (!ps.is_array()) {
        throw std::invalid_argument("frozen_layer_prefixes must be an array");
    }
    for (const auto &p : ps) {
        if (p.is_string()) {
            const auto &s = p.get_ref<const std::string &>();
            if (!s.empty() && l.name.rfind(s, 0) == 0) {
                return true;
            }
        }
    }
    return false;
}

void noDistributed() {
    const auto &d = Mimir::DistributedRuntime::instance();
    if (d.initialized() && d.worldSize() > 1) {
        throw std::invalid_argument("Adapters currently require a single process");
    }
}

bool finite(const std::vector<float> &v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

struct Parameter {
    std::string name;
    const std::vector<float> *values;
};

std::vector<Parameter> parameters(const std::vector<Adapter> &as) {
    std::vector<Parameter> out;
    for (const auto &a : as) {
        const auto p = "@adapter/" + a.layer_name + "/" + a.component + "/";
        out.push_back({p + "A", &a.a});
        out.push_back({p + "B", &a.b});
        if (a.dora) {
            out.push_back({p + "magnitude", &a.magnitude});
        }
    }
    return out;
}

size_t integral(const json &v, const char *name, bool zero = false) {
    // Lua numbers arrive through luaTableToJson as floating JSON values even
    // when mathematically integral. Retain exact handling for JSON integers.
    if (v.is_number_integer()) {
        if (!v.is_number_unsigned() && v.get<int64_t>() < 0) {
            throw std::invalid_argument(std::string("Invalid adapter ") + name);
        }
        const auto n = v.get<uint64_t>();
        if ((!zero && !n) || n > std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument(std::string("Invalid adapter ") + name);
        }
        return size_t(n);
    }
    if (!v.is_number_float()) {
        throw std::invalid_argument(std::string("Adapter ") + name + " must be an integer");
    }
    const double n = v.get<double>();
    if (!std::isfinite(n) || std::floor(n) != n || n < 0 || (!zero && n == 0) ||
        static_cast<long double>(n) >
            static_cast<long double>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument(std::string("Invalid adapter ") + name);
    }
    return static_cast<size_t>(n);
}
}

void Model::validateAdapterTopology() const {
    if (!hasAdapters()) {
        return;
    }
    noDistributed();
    for (const auto &a : low_rank_adapters_) {
        const auto &l = findLayer(*this, a.layer_name);
        if (!l.weight_block || !l.shared_weights_from.empty() || frozen(*this, l)) {
            throw std::invalid_argument("Adapter layer unavailable, tied or frozen: " + l.name);
        }
        const auto ms = matrices(l);
        const auto count = product(a.rows, a.cols);
        if (std::none_of(ms.begin(), ms.end(),
                         [&](const Matrix &m) {
                             return m.component == a.component && m.offset == a.offset &&
                                    m.rows == a.rows && m.cols == a.cols &&
                                    m.transposed == a.transposed;
                         }) ||
            a.offset > l.getWeightsSize() || count > l.getWeightsSize() - a.offset) {
            throw std::invalid_argument("Adapter topology changed: " + l.name);
        }
    }
}

void Model::createAdapters(const json &options) {
    if (hasAdapters()) {
        throw std::invalid_argument("Clear the active adapter set first");
    }
    if (!options.is_object()) {
        throw std::invalid_argument("Adapter options must be an object");
    }
    for (const auto &x : options.items()) {
        if (x.key() != "type" && x.key() != "rank" && x.key() != "alpha" && x.key() != "seed" &&
            x.key() != "target_modules") {
            throw std::invalid_argument("Unknown adapter option: " + x.key());
        }
    }
    const auto type = options.value("type", std::string("lora"));
    if (type != "lora" && type != "dora") {
        throw std::invalid_argument("Adapter type must be lora or dora");
    }
    const size_t rank = options.contains("rank") ? integral(options.at("rank"), "rank") : 4;
    const float alpha = options.value("alpha", 4.f);
    if (!std::isfinite(alpha) || alpha <= 0.f) {
        throw std::invalid_argument("Adapter alpha must be positive and finite");
    }
    const auto seed = options.contains("seed") ? integral(options.at("seed"), "seed", true) : 42;
    if (seed > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Adapter seed exceeds uint32");
    }
    std::vector<std::string> selectors;
    if (options.contains("target_modules")) {
        if (!options.at("target_modules").is_array() || options.at("target_modules").empty()) {
            throw std::invalid_argument("target_modules must be a nonempty array");
        }
        for (const auto &x : options.at("target_modules")) {
            if (!x.is_string() || x.get_ref<const std::string &>().empty()) {
                throw std::invalid_argument("Adapter selector must be a nonempty string");
            }
            selectors.push_back(x.get<std::string>());
        }
    }
    std::vector<bool> matched(selectors.size(), false);
    std::vector<Adapter> states;
    std::mt19937 rng(static_cast<uint32_t>(seed));
    for (const auto &l : layers) {
        if (selectors.empty() && (!l.shared_weights_from.empty() || frozen(*this, l))) {
            continue;
        }
        for (const auto &m : matrices(l)) {
            bool selected = selectors.empty();
            for (size_t i = 0; i < selectors.size(); ++i) {
                if (matches(l.name, selectors[i]) ||
                    matches(l.name + "/" + m.component, selectors[i])) {
                    selected = true;
                    matched[i] = true;
                }
            }
            if (!selected) {
                continue;
            }
            if (!l.shared_weights_from.empty()) {
                throw std::invalid_argument("Cannot adapt tied alias " + l.name +
                                            "; select its weight owner " + l.shared_weights_from);
            }
            if (!l.weight_block || frozen(*this, l)) {
                throw std::invalid_argument("Cannot adapt unallocated or frozen layer: " + l.name);
            }
            const auto count = product(m.rows, m.cols);
            if (m.offset > l.getWeightsSize() || count > l.getWeightsSize() - m.offset) {
                throw std::invalid_argument("Adapter matrix exceeds layer: " + l.name);
            }
            Adapter a;
            a.layer_name = l.name;
            a.component = m.component;
            a.offset = m.offset;
            a.rows = m.rows;
            a.cols = m.cols;
            a.rank = rank;
            a.alpha = alpha;
            a.dora = type == "dora";
            a.transposed = m.transposed;
            a.base.assign(l.getWeights() + m.offset, l.getWeights() + m.offset + count);
            a.a.resize(product(rank, m.cols));
            a.b.assign(product(m.rows, rank), 0.f);
            std::normal_distribution<float> distribution(0.f, 1.f / std::sqrt(float(m.cols)));
            for (auto &x : a.a) {
                x = distribution(rng);
            }
            if (a.dora) {
                for (size_t row = 0; row < m.rows; ++row) {
                    double square = 0.;
                    for (size_t col = 0; col < m.cols; ++col) {
                        const double x =
                            a.base[m.transposed ? col * m.rows + row : row * m.cols + col];
                        square += x * x;
                    }
                    a.magnitude.push_back(float(std::max(std::sqrt(square), 1e-12)));
                }
            }
            states.push_back(std::move(a));
        }
    }
    for (size_t i = 0; i < matched.size(); ++i) {
        if (!matched[i]) {
            throw std::invalid_argument("Adapter selector matches no supported matrix: " +
                                        selectors[i]);
        }
    }
    installAdapters(std::move(states));
}

void Model::installAdapters(std::vector<Adapter> states) {
    if (hasAdapters()) {
        throw std::invalid_argument("Clear the active adapter set first");
    }
    if (parametersFrozen()) {
        throw std::invalid_argument("Model parameters are frozen");
    }
    noDistributed();
    if (!Mimir::dtype_is_floating(Mimir::parse_dtype(getDefaultDType()))) {
        throw std::invalid_argument("Adapters require a floating-point model");
    }
    if (states.empty()) {
        throw std::invalid_argument("No adapter matrices selected");
    }
    std::set<std::pair<std::string, std::string>> names;
    std::map<std::string, std::vector<float>> composed;
    std::map<std::string, std::vector<std::pair<size_t, size_t>>> ranges;
    for (auto &a : states) {
        const auto &l = findLayer(*this, a.layer_name);
        if (a.dora != states[0].dora) {
            throw std::invalid_argument("An adapter set must use one type consistently");
        }
        if (!l.shared_weights_from.empty()) {
            throw std::invalid_argument("Cannot adapt tied alias " + l.name +
                                        "; select its weight owner " + l.shared_weights_from);
        }
        if (!l.weight_block || frozen(*this, l)) {
            throw std::invalid_argument("Cannot adapt unallocated or frozen layer: " + l.name);
        }
        if (!Mimir::dtype_is_floating(l.dtype)) {
            throw std::invalid_argument("Adapter weights must be floating point: " + l.name);
        }
        const auto count = product(a.rows, a.cols);
        if (a.offset > l.getWeightsSize() || count > l.getWeightsSize() - a.offset) {
            throw std::invalid_argument("Adapter matrix exceeds layer");
        }
        const auto ms = matrices(l);
        if (std::none_of(ms.begin(), ms.end(), [&](const Matrix &m) {
                return m.component == a.component && m.offset == a.offset && m.rows == a.rows &&
                       m.cols == a.cols && m.transposed == a.transposed;
            })) {
            throw std::invalid_argument("Adapter component layout mismatch");
        }
        if (!names.emplace(a.layer_name, a.component).second) {
            throw std::invalid_argument("Duplicate adapter component");
        }
        for (const auto &r : ranges[l.name]) {
            if (a.offset < r.second && a.offset + count > r.first) {
                throw std::invalid_argument("Overlapping adapter matrices");
            }
        }
        ranges[l.name].push_back({a.offset, a.offset + count});
        if (a.base.size() != count ||
            !std::equal(a.base.begin(), a.base.end(), l.getWeights() + a.offset) ||
            !finite(a.base) || !finite(a.a) || !finite(a.b) || !finite(a.magnitude)) {
            throw std::invalid_argument("Adapter base mismatch or non-finite parameters");
        }
        auto [it, inserted] = composed.try_emplace(l.name);
        if (inserted) {
            it->second.assign(l.getWeights(), l.getWeights() + l.getWeightsSize());
        }
        a.compose(it->second.data());
        a.grad_a.clear();
        a.grad_b.clear();
        a.grad_magnitude.clear();
    }
    for (const auto &e : composed) {
        auto *l = getLayerByName(e.first);
        std::copy(e.second.begin(), e.second.end(), l->getWeights());
        l->weight_block->releaseStreamedPages();
    }
    low_rank_adapters_ = std::move(states);
    for (auto &l : layers) {
        l.grad_weights.clear();
        l.grad_bias.clear();
    }
    clearSerializedOptimizer();
    invalidateGraphCaches();
}

void Model::clearAdapters(bool merge) {
    if (!hasAdapters()) {
        return;
    }
    validateAdapterTopology();
    if (parametersFrozen()) {
        throw std::invalid_argument("Unfreeze the model before clearing or merging adapters");
    }
    if (!merge) {
        for (const auto &a : low_rank_adapters_) {
            auto *l = getLayerByName(a.layer_name);
            std::copy(a.base.begin(), a.base.end(), l->getWeights() + a.offset);
            l->weight_block->releaseStreamedPages();
        }
    }
    low_rank_adapters_.clear();
    for (auto &l : layers) {
        l.grad_weights.clear();
        l.grad_bias.clear();
    }
    clearSerializedOptimizer();
    invalidateGraphCaches();
}

json Model::adapterInfo() const {
    json out = {{"active", hasAdapters()},
                {"type", hasAdapters() ? (low_rank_adapters_[0].dora ? "dora" : "lora") : "none"},
                {"base_params", totalParamCount()},
                {"trainable_params", 0},
                {"modules", json::array()}};
    size_t count = 0;
    for (const auto &a : low_rank_adapters_) {
        count += a.a.size() + a.b.size() + a.magnitude.size();
        out["modules"].push_back({{"layer", a.layer_name},
                                  {"component", a.component},
                                  {"type", a.dora ? "dora" : "lora"},
                                  {"rank", a.rank},
                                  {"alpha", a.alpha},
                                  {"rows", a.rows},
                                  {"cols", a.cols},
                                  {"offset", a.offset},
                                  {"layout", a.transposed ? "in_out" : "out_in"}});
    }
    out["trainable_params"] = count;
    return out;
}

Optimizer Model::adapterOptimizerSnapshot(const Optimizer &source) const {
    validateAdapterTopology();
    Optimizer opt = source;
    if (source.mv_by_param_ptr.empty()) {
        Optimizer validate = source;
        restoreAdapterOptimizerState(validate);
        return opt;
    }
    if (!source.m.empty() || !source.v.empty() || !source.parameter_layout.empty()) {
        throw std::invalid_argument("Mixed flat and live adapter optimizer state");
    }
    opt.m.clear();
    opt.v.clear();
    opt.parameter_layout.clear();
    std::set<std::uintptr_t> known;
    size_t offset = 0;
    for (const auto &p : parameters(low_rank_adapters_)) {
        const auto key = reinterpret_cast<std::uintptr_t>(p.values->data());
        known.insert(key);
        const auto it = source.mv_by_param_ptr.find(key);
        if (it == source.mv_by_param_ptr.end()) {
            continue;
        }
        const auto n = p.values->size();
        const auto &b = it->second;
        if ((opt.usesFirstMoment() && b.m.size() != n) ||
            (opt.usesSecondMoment() && b.v.size() != n)) {
            throw std::invalid_argument("Adapter optimizer moment size mismatch");
        }
        if (!opt.usesFirstMoment() && !opt.usesSecondMoment()) {
            continue;
        }
        opt.parameter_layout.push_back({p.name, offset, n});
        offset += n;
        if (opt.usesFirstMoment()) {
            opt.m.insert(opt.m.end(), b.m.begin(), b.m.end());
        }
        if (opt.usesSecondMoment()) {
            opt.v.insert(opt.v.end(), b.v.begin(), b.v.end());
        }
    }
    for (const auto &b : source.mv_by_param_ptr) {
        if (!known.count(b.first)) {
            throw std::invalid_argument("Optimizer contains base or detached state");
        }
    }
    opt.mv_by_param_ptr.clear();
    return opt;
}

void Model::restoreAdapterOptimizerState(Optimizer &opt) const {
    validateAdapterTopology();
    std::map<std::string, const std::vector<float> *> by_name;
    std::map<std::uintptr_t, size_t> by_pointer;
    for (const auto &p : parameters(low_rank_adapters_)) {
        by_name.emplace(p.name, p.values);
        by_pointer.emplace(reinterpret_cast<std::uintptr_t>(p.values->data()), p.values->size());
    }
    if (!opt.mv_by_param_ptr.empty()) {
        if (!opt.m.empty() || !opt.v.empty() || !opt.parameter_layout.empty()) {
            throw std::invalid_argument("Mixed flat and live adapter optimizer state");
        }
        for (const auto &b : opt.mv_by_param_ptr) {
            const auto it = by_pointer.find(b.first);
            if (it == by_pointer.end() ||
                (opt.usesFirstMoment() && b.second.m.size() != it->second) ||
                (opt.usesSecondMoment() && b.second.v.size() != it->second)) {
                throw std::invalid_argument("Incompatible base or detached optimizer state");
            }
        }
        return;
    }
    if (opt.m.empty() && opt.v.empty() && opt.parameter_layout.empty()) {
        return;
    }
    size_t total = 0;
    std::set<std::string> names;
    for (const auto &e : opt.parameter_layout) {
        const auto it = by_name.find(e.name);
        if (it == by_name.end() || e.offset != total || e.size != it->second->size() ||
            !names.insert(e.name).second || e.size > std::numeric_limits<size_t>::max() - total) {
            throw std::invalid_argument("Adapter optimizer layout mismatch");
        }
        total += e.size;
    }
    if (opt.m.size() != (opt.usesFirstMoment() ? total : 0) ||
        opt.v.size() != (opt.usesSecondMoment() ? total : 0) || !finite(opt.m) || !finite(opt.v)) {
        throw std::invalid_argument("Missing or invalid adapter moments");
    }
    for (const auto &e : opt.parameter_layout) {
        auto &b = opt.ensureMomentsFor(by_name.at(e.name)->data(), e.size);
        if (opt.usesFirstMoment()) {
            std::copy_n(opt.m.begin() + e.offset, e.size, b.m.begin());
        }
        if (opt.usesSecondMoment()) {
            std::copy_n(opt.v.begin() + e.offset, e.size, b.v.begin());
        }
    }
    opt.m.clear();
    opt.v.clear();
    opt.parameter_layout.clear();
}

void Model::adapterOptimizerStep(Optimizer &opt, float learning_rate) {
    if (!std::isfinite(learning_rate)) {
        throw std::invalid_argument("Adapter learning rate must be finite");
    }
    validateAdapterTopology();
    noDistributed();
    applyRuntimeOptimizerConfiguration(opt);
    publishRuntimeConfiguration(&opt);
    if (!std::isfinite(opt.eps) || opt.eps <= 0.f) {
        opt.eps = 1e-8f;
    }
    restoreAdapterOptimizerState(opt);
    std::vector<bool> active(low_rank_adapters_.size(), false);
    double sum = 0.;
    for (size_t i = 0; i < low_rank_adapters_.size(); ++i) {
        auto &a = low_rank_adapters_[i];
        const auto *l = getLayerByName(a.layer_name);
        if (l->grad_weights.empty()) {
            continue;
        }
        if (l->grad_weights.size() != l->getWeightsSize()) {
            throw std::invalid_argument("Adapter dense gradient shape mismatch");
        }
        a.differentiate(l->grad_weights.data());
        active[i] = true;
        for (const auto *values : {&a.grad_a, &a.grad_b, &a.grad_magnitude}) {
            for (float x : *values) {
                if (!std::isfinite(x)) {
                    throw std::runtime_error("Non-finite adapter gradient");
                }
                sum += double(x) * x;
            }
        }
    }
    const double norm = std::sqrt(sum);
    const float clip = modelConfig.value("grad_clip_norm", modelConfig.value("clip_norm", 0.f));
    const bool clipped = std::isfinite(clip) && clip > 0.f && norm > clip;
    if (clipped) {
        for (auto &a : low_rank_adapters_) {
            for (auto *g : {&a.grad_a, &a.grad_b, &a.grad_magnitude}) {
                for (auto &x : *g) {
                    x *= float(clip / norm);
                }
            }
        }
    }
    float effective = learning_rate;
    if (opt.warmup_steps > 0 || opt.decay_strategy != LRDecayStrategy::NONE) {
        effective = opt.getCurrentLR() * (learning_rate / std::max(1e-12f, opt.initial_lr));
    }
    if (!std::isfinite(effective)) {
        throw std::invalid_argument("Scheduled adapter learning rate must be finite");
    }
    last_applied_learning_rate_ = effective;
    ++opt.step;
    auto update = [&](std::vector<float> &v, const std::vector<float> &g) {
        if (v.empty()) {
            return;
        }
        Optimizer::MomentBlock *b = nullptr;
        if (opt.type != OptimizerType::SGD) {
            b = &opt.ensureMomentsFor(v.data(), v.size());
        }
        RuntimeOptimizerRequest r{&opt,
                                  effective,
                                  v.data(),
                                  g.data(),
                                  b && !b->m.empty() ? b->m.data() : nullptr,
                                  b && !b->v.empty() ? b->v.data() : nullptr,
                                  v.size()};
        if (!RuntimeRouter::instance().dispatchOptimizer(r)) {
            throw std::runtime_error("No runtime completed adapter optimizer update");
        }
    };
    for (size_t i = 0; i < low_rank_adapters_.size(); ++i) {
        if (active[i]) {
            auto &a = low_rank_adapters_[i];
            update(a.a, a.grad_a);
            update(a.b, a.grad_b);
            update(a.magnitude, a.grad_magnitude);
        }
    }
    for (const auto &a : low_rank_adapters_) {
        auto *l = getLayerByName(a.layer_name);
        a.compose(l->getWeights());
        l->weight_block->releaseStreamedPages();
    }
    clearKVCache();
    if (runtime_config_->gradient_diagnostics.requested()) {
        runtime_config_->gradient_diagnostics.record(norm, clipped);
    }
    captureRequestedLatentSpace(opt.step);
}
