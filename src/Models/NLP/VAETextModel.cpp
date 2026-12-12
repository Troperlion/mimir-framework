#include "VAETextModel.hpp"
#include "CausalValidationReward.hpp"
#include "runtimes/losses/LossDispatch.hpp"
#include "Planning/ExecutionCalibration.hpp"
#include <limits>

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <numeric>

namespace {
VAETextModel::Config normalizedTextConfig(VAETextModel::Config cfg) {
    if (cfg.text_context_version < 1 || cfg.text_context_version > 3)
        throw std::invalid_argument("VAEText: text_context_version must be 1, 2 or 3");
    if (cfg.text_context_version == 1 || !cfg.contextual_encoding) {
        cfg.text_context_version = 1;
        cfg.contextual_encoding = false;
    }
    return cfg;
}

bool structuredTextLatents(const VAETextModel::Config &cfg) {
    return cfg.contextual_encoding && cfg.text_context_version >= 3;
}

void textNorm(Model &model, const std::string &name, const std::string &input,
              const std::string &output, int dimension) {
    model.push(name, "LayerNorm", size_t(2) * dimension);
    auto *layer = model.getLayerByName(name);
    layer->inputs = {input};
    layer->output = output;
    layer->in_features = dimension;
    layer->affine = true;
    layer->use_bias = true;
    layer->eps = 1e-5f;
}

void textQueries(Model &model, const std::string &name, const std::string &output, int length,
                 int dimension) {
    model.push(name, "Constant", size_t(length) * dimension);
    auto *layer = model.getLayerByName(name);
    layer->output = output;
    layer->seq_len = length;
    layer->embed_dim = dimension;
    layer->trainable_parameter = true;
}

void textCrossAttention(Model &model, const std::string &name, const std::string &query,
                        const std::string &memory, const std::string &output, int dimension,
                        int heads) {
    model.push(name, "CrossAttention", size_t(4) * dimension * dimension + dimension);
    auto *layer = model.getLayerByName(name);
    layer->inputs = {query, memory};
    layer->output = output;
    layer->embed_dim = dimension;
    layer->in_features = dimension;
    layer->num_heads = heads;
    layer->causal = false;
    layer->use_bias = true;
}

void textAdd(Model &model, const std::string &name, const std::string &first,
             const std::string &second, const std::string &output) {
    model.push(name, "Add", 0);
    auto *layer = model.getLayerByName(name);
    layer->inputs = {first, second};
    layer->output = output;
}

// Positional queries attend exclusively to the sampled posterior. The source
// embeddings never bypass z, including when the standalone decoder is used.
void structuredDecoderInput(Model &model, int sequence, int dimension, int heads) {
    textQueries(model, "vae_text/dec/position", "vae_text/dec/queries", sequence, dimension);
    textNorm(model, "vae_text/dec/query_norm", "vae_text/dec/queries",
             "vae_text/dec/normalized_queries", dimension);
    textNorm(model, "vae_text/dec/latent_norm", "vae_text/z", "vae_text/dec/latent_memory",
             dimension);
    textCrossAttention(model, "vae_text/dec/init", "vae_text/dec/normalized_queries",
                       "vae_text/dec/latent_memory", "vae_text/dec/attended", dimension, heads);
    textAdd(model, "vae_text/dec/add_position", "vae_text/dec/queries", "vae_text/dec/attended",
            "vae_text/dec/h0");
}

std::string structuredDecoderContext(Model &model, const std::string &prefix, int dimension,
                                     int heads) {
    textNorm(model, prefix + "/cross_norm", prefix + "/res1", prefix + "/cross_queries", dimension);
    textCrossAttention(model, prefix + "/cross_attention", prefix + "/cross_queries",
                       "vae_text/dec/latent_memory", prefix + "/cross_out", dimension, heads);
    textAdd(model, prefix + "/add_cross", prefix + "/res1", prefix + "/cross_out",
            prefix + "/res_context");
    return prefix + "/res_context";
}
}

VAETextModel::VAETextModel() {
    setModelName("VAETextModel");
    setHasEncoder(false);
}

std::optional<Model::TrainStepResult> VAETextModel::trainStep(const TrainStepRequest &request) {
    if (!request.optimizer) {
        return std::nullopt;
    }
    const auto text_it = request.int_inputs.find("text_ids");
    if (text_it == request.int_inputs.end() || !text_it->second) {
        return std::nullopt;
    }

    static const std::vector<float> empty_input;
    const std::vector<float> *input = &empty_input;
    if (const auto it = request.float_inputs.find("__input__");
        it != request.float_inputs.end() && it->second) {
        input = it->second;
    } else if (const auto it = request.float_inputs.find("image");
               it != request.float_inputs.end() && it->second) {
        input = it->second;
    }

    clean_training_ids_ = *text_it->second;
    try {
        const auto probes = modelConfig.value("correlation_train", json::array());
        const float correlation_weight = modelConfig.value("correlation_weight", 0.1f);
        if (!std::isfinite(correlation_weight) || correlation_weight < 0)
            throw std::invalid_argument("VAEText: invalid correlation_weight");
        const bool correlate = !probes.empty() && correlation_weight > 0;
        if (correlate) {
            if (cfg_.dropout != 0.f)
                throw std::invalid_argument("VAEText: correlation training requires dropout=0");
            (void)correlationPass(probes); // Reject invalid annotations before changing gradients.
            if (request.mode == TrainStepMode::Optimize)
                zeroGradients();
        }
        auto result = vae_training_.trainText(
            *this, *input, *text_it->second, request.target, request.loss_weights,
            *request.optimizer, request.learning_rate,
            correlate ? TrainStepMode::Accumulate : request.mode,
            request.mode == TrainStepMode::Optimize ? 1.f : request.grad_scale);
        if (correlate) {
            const float scale = request.mode == TrainStepMode::Accumulate &&
                                        std::isfinite(request.grad_scale) && request.grad_scale > 0
                                    ? request.grad_scale
                                    : 1.f;
            const auto report = correlationPass(probes, true, correlation_weight * scale);
            result.metrics["correlation_loss"] = report.at("loss").get<float>();
            result.loss += correlation_weight * result.metrics["correlation_loss"];
            double norm_squared = 0.;
            result.grad_max_abs = 0.f;
            for (const auto &layer : getLayers())
                for (float gradient : layer.grad_weights) {
                    norm_squared += double(gradient) * gradient;
                    result.grad_max_abs = std::max(result.grad_max_abs, std::abs(gradient));
                }
            result.grad_norm = float(std::sqrt(norm_squared));
            if (request.mode == TrainStepMode::Optimize)
                optimizerStep(*request.optimizer, request.learning_rate);
        }
        size_t active_tokens = 0, unknown_tokens = 0;
        const auto &tokenizer = getTokenizer();
        for (int id : clean_training_ids_) {
            if (id == cfg_.padding_idx || id == tokenizer.getBosId() || id == tokenizer.getEosId())
                continue;
            ++active_tokens;
            unknown_tokens += id == tokenizer.getUnkId();
        }
        result.metrics["input_tokens"] = float(active_tokens);
        result.metrics["input_unk_tokens"] = float(unknown_tokens);
        result.metrics["input_unk_ratio"] =
            active_tokens ? float(unknown_tokens) / float(active_tokens) : 0.f;
        clean_training_ids_.clear();
        return result;
    } catch (...) {
        clean_training_ids_.clear();
        throw;
    }
}

bool VAETextModel::usesBpeTokenization() const {
    const auto mode = modelConfig.is_null()
                          ? std::string("words")
                          : modelConfig.value("text_tokenization", std::string("words"));
    if (mode != "words" && mode != "bpe")
        throw std::invalid_argument("VAEText: text_tokenization must be words or bpe");
    if (mode == "bpe" && !getTokenizer().isBPEEnabled())
        throw std::invalid_argument(
            "VAEText: bpe tokenization requires a BPE-enabled checkpoint tokenizer");
    return mode == "bpe";
}

void VAETextModel::clearPromptCache() const {
    prompt_cache_.clear();
    prompt_cache_bytes_ = 0;
    prompt_cache_tokenizer_revision_ = getTokenizer().revision();
    prompt_cache_tokenization_ = modelConfig.is_null()
                                     ? std::string("words")
                                     : modelConfig.value("text_tokenization", std::string("words"));
}

VAETextModel::PromptCacheStats VAETextModel::promptCacheStats() const {
    if (prompt_cache_tokenizer_revision_ != getTokenizer().revision() ||
        prompt_cache_tokenization_ !=
            (modelConfig.is_null() ? std::string("words")
                                   : modelConfig.value("text_tokenization", std::string("words"))))
        clearPromptCache();
    return {prompt_cache_hits_, prompt_cache_misses_, prompt_cache_.size(), prompt_cache_bytes_};
}

std::vector<int> VAETextModel::encodePrompt(const std::string &prompt) const {
    const auto &tokenizer = getTokenizer();
    const bool use_bpe = usesBpeTokenization();
    if (prompt_cache_tokenizer_revision_ != tokenizer.revision() ||
        prompt_cache_tokenization_ !=
            (modelConfig.is_null() ? std::string("words")
                                   : modelConfig.value("text_tokenization", std::string("words"))))
        clearPromptCache();
    if (tokenizer.getVocabSize() > size_t(cfg_.vocab_size))
        throw std::invalid_argument("VAEText: tokenizer exceeds model vocabulary");
    for (auto entry = prompt_cache_.begin(); entry != prompt_cache_.end(); ++entry) {
        if (entry->prompt != prompt)
            continue;
        ++prompt_cache_hits_;
        prompt_cache_.splice(prompt_cache_.begin(), prompt_cache_, entry);
        return prompt_cache_.front().ids;
    }
    ++prompt_cache_misses_;
    if (prompt.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::invalid_argument("VAEText: empty prompt");
    // Stop after one token beyond the model window. Large texts must not build
    // a complete split-token array merely to discover they do not fit.
    auto ids = tokenizer.tokenizeLimited(prompt, size_t(cfg_.seq_len) + 1, use_bpe);
    if (ids.empty())
        throw std::invalid_argument("VAEText: prompt has no tokens");
    if (ids.size() > size_t(cfg_.seq_len))
        throw std::invalid_argument("VAEText: prompt exceeds seq_len; split it into windows");
    for (int id : ids)
        if (id < 0 || id >= cfg_.vocab_size)
            throw std::invalid_argument("VAEText: prompt token outside vocabulary");
    ids.resize(size_t(cfg_.seq_len), cfg_.padding_idx);
    const size_t id_bytes = ids.size() * sizeof(int);
    if (id_bytes <= prompt_cache_max_bytes_ &&
        prompt.size() <= prompt_cache_max_bytes_ - id_bytes) {
        const size_t bytes = prompt.size() + id_bytes;
        while (!prompt_cache_.empty() && (prompt_cache_.size() >= prompt_cache_max_entries_ ||
                                          prompt_cache_bytes_ > prompt_cache_max_bytes_ - bytes)) {
            const auto &old = prompt_cache_.back();
            prompt_cache_bytes_ -= old.prompt.size() + old.ids.size() * sizeof(int);
            prompt_cache_.pop_back();
        }
        prompt_cache_.push_front({prompt, ids});
        prompt_cache_bytes_ += bytes;
    }
    return ids;
}

VAETextModel::PromptLogitsView VAETextModel::promptLogitsView(const std::string &prompt) {
    const auto &packed = forwardPassNamedView({}, {{"text_ids", encodePrompt(prompt)}}, false);
    const size_t count = size_t(cfg_.seq_len) * size_t(cfg_.vocab_size);
    if (packed.size() < count)
        throw std::runtime_error("VAEText: missing logits");
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(packed[i]))
            throw std::runtime_error("VAEText: non-finite prompt logits");
    return {packed.data(), count};
}

std::vector<float> VAETextModel::promptLogits(const std::string &prompt) {
    const auto logits = promptLogitsView(prompt);
    return {logits.data, logits.data + logits.size};
}

json VAETextModel::promptTopK(const std::string &prompt, size_t top_k) {
    const size_t vocabulary = size_t(cfg_.vocab_size);
    if (!top_k || top_k > vocabulary)
        throw std::invalid_argument("VAEText: top_k must be between 1 and vocab_size");
    const auto logits = promptLogitsView(prompt);
    json result = {{"seq_len", cfg_.seq_len},
                   {"vocab_size", cfg_.vocab_size},
                   {"layout", "position_major_top_k"},
                   {"task", "reconstruction"},
                   {"top_k", top_k},
                   {"positions", json::array()}};
    std::vector<size_t> indices(vocabulary);
    std::vector<int> reconstruction;
    reconstruction.reserve(size_t(cfg_.seq_len));
    for (size_t position = 0; position < size_t(cfg_.seq_len); ++position) {
        const float *row = logits.data + position * vocabulary;
        std::iota(indices.begin(), indices.end(), size_t(0));
        std::partial_sort(
            indices.begin(), indices.begin() + top_k, indices.end(),
            [row](size_t a, size_t b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
        json ids = json::array(), values = json::array();
        for (size_t i = 0; i < top_k; ++i) {
            ids.push_back(indices[i]);
            values.push_back(row[indices[i]]);
        }
        reconstruction.push_back(int(indices.front()));
        result["positions"].push_back(
            {{"token_ids", std::move(ids)}, {"logits", std::move(values)}});
    }
    result["reconstruction_ids"] = reconstruction;
    result["reconstruction"] = getTokenizer().decode(reconstruction);
    return result;
}

json VAETextModel::correlationPass(const json &probes, bool training, float weight) {
    // Annotation prechecks run before training; do not benchmark an entire
    // inference graph just to validate its triplets. Cached routes still apply.
    Mimir::Planning::Calibration::PassBudgetScope calibration_budget(true, !training);
    if (!probes.is_array() || !std::isfinite(weight) || weight < 0)
        throw std::invalid_argument("VAEText: invalid correlation probes/weight");
    // Correlation branches must not replace the reconstruction preview in Viz.
    struct CaptureGuard {
        json &config;
        bool existed;
        json previous;
        explicit CaptureGuard(json &value)
            : config(value), existed(value.contains("viz_taps_suppressed")),
              previous(value.value("viz_taps_suppressed", json(false))) {
            config["viz_taps_suppressed"] = true;
        }
        ~CaptureGuard() {
            if (existed)
                config["viz_taps_suppressed"] = previous;
            else
                config.erase("viz_taps_suppressed");
        }
    } capture_guard(modelConfig);
    const float margin = modelConfig.value("correlation_margin", 0.2f);
    if (!std::isfinite(margin) || margin <= 0 || margin > 2)
        throw std::invalid_argument("VAEText: correlation_margin must be in (0,2]");
    if (training && cfg_.dropout != 0.f)
        throw std::invalid_argument("VAEText: correlation training requires dropout=0");
    struct Probe {
        std::string kind;
        std::vector<int> ids[3];
    };
    std::vector<Probe> prepared;
    // Validate the complete set before any backward or optimizer operation.
    for (const auto &item : probes) {
        Probe probe;
        probe.kind = item.at("kind").get<std::string>();
        if (probe.kind != "concept" && probe.kind != "theme")
            throw std::invalid_argument("VAEText: probe kind must be concept or theme");
        int i = 0;
        for (const char *key : {"anchor", "positive", "negative"})
            probe.ids[i++] = encodePrompt(item.at(key).get<std::string>());
        if (probe.ids[0] == probe.ids[1] || probe.ids[0] == probe.ids[2] ||
            probe.ids[1] == probe.ids[2])
            throw std::invalid_argument("VAEText: correlation texts must encode differently");
        prepared.push_back(std::move(probe));
    }
    json report = {{"evaluation_only", !training},
                   {"objective", "supervised_cosine_triplet"},
                   {"items", prepared.size()},
                   {"samples", json::array()}};
    const size_t offset = size_t(cfg_.seq_len) * size_t(cfg_.vocab_size);
    const size_t dimension = size_t(cfg_.latent_tokens) * size_t(cfg_.d_model);
    double total = 0;
    for (const auto &probe : prepared) {
        std::vector<float> unit[3];
        double norm[3];
        for (int branch = 0; branch < 3; ++branch) {
            const auto &output =
                forwardPassNamedView({}, {{"text_ids", probe.ids[branch]}}, training);
            if (output.size() < offset + dimension)
                throw std::runtime_error("VAEText: missing mu");
            unit[branch].assign(output.begin() + offset, output.begin() + offset + dimension);
            double sum = 1e-12;
            for (float value : unit[branch]) {
                if (!std::isfinite(value))
                    throw std::runtime_error("VAEText: non-finite correlation latent");
                sum += double(value) * value;
            }
            norm[branch] = std::sqrt(sum);
            for (float &value : unit[branch])
                value /= norm[branch];
        }
        double positive = 0, negative = 0;
        for (size_t i = 0; i < dimension; ++i) {
            positive += double(unit[0][i]) * unit[1][i];
            negative += double(unit[0][i]) * unit[2][i];
        }
        const double loss = std::max(0., double(margin) - positive + negative);
        total += loss;
        report["samples"].push_back({{"kind", probe.kind},
                                     {"positive_cosine", positive},
                                     {"negative_cosine", negative},
                                     {"margin_satisfied", positive - negative >= margin},
                                     {"loss", loss}});
        if (training && loss > 0 && weight > 0) {
            for (int branch = 0; branch < 3; ++branch) {
                // Recompute each branch so backward uses its own activation cache.
                const auto &output =
                    forwardPassNamedView({}, {{"text_ids", probe.ids[branch]}}, training);
                std::vector<float> gradient(output.size(), 0.f);
                for (size_t i = 0; i < dimension; ++i) {
                    double derivative;
                    if (branch == 0)
                        derivative = unit[2][i] - unit[1][i] + (positive - negative) * unit[0][i];
                    else if (branch == 1)
                        derivative = -unit[0][i] + positive * unit[1][i];
                    else
                        derivative = unit[0][i] - negative * unit[2][i];
                    gradient[offset + i] =
                        float(weight * derivative / (norm[branch] * prepared.size()));
                }
                backwardPass(gradient);
            }
        }
    }
    report["loss"] = prepared.empty() ? 0. : total / prepared.size();
    return report;
}

VAETextModel::ValidationResult VAETextModel::evaluateReconstruction(const std::vector<int> &ids) {
    if (ids.size() != size_t(cfg_.seq_len))
        throw std::invalid_argument("VAEText validation: IDs must match seq_len");
    const size_t vocabulary = size_t(cfg_.vocab_size), logits_size = ids.size() * vocabulary;
    size_t active = 0;
    for (int id : ids) {
        if (id < 0 || size_t(id) >= vocabulary)
            throw std::invalid_argument("VAEText validation: token outside vocabulary");
        active += id != cfg_.padding_idx;
    }
    if (!active)
        throw std::invalid_argument("VAEText validation: no non-padding tokens");
    // Deterministic posterior mean, clean input, no masking/backward/optimizer.
    const auto &prediction = forwardPassNamedView({}, {{"text_ids", ids}}, false);
    const size_t latent = size_t(cfg_.latent_tokens) * size_t(cfg_.d_model);
    if (prediction.size() < logits_size + 2 * latent)
        throw std::runtime_error("VAEText validation: invalid output pack");
    ValidationResult result;
    result.tokens = active;
    const auto ce = RuntimeLossGrad::text_cross_entropy(
        prediction.data(), prediction.size(), ids, cfg_.seq_len, cfg_.vocab_size, cfg_.padding_idx);
    result.cross_entropy = ce.loss;
    result.perplexity = std::exp(std::min(20., result.cross_entropy));
    const Mimir::CausalValidationReward::Weights weights{
        modelConfig.value("validation_reward_correct", 1.),
        modelConfig.value("validation_penalty_incorrect", 1.),
        modelConfig.value("validation_penalty_repetition", 1.),
        modelConfig.value("validation_penalty_empty", 1.)};
    Mimir::CausalValidationReward rewards(weights);
    std::vector<int> reference, reconstruction, content;
    for (size_t position = 0; position < ids.size(); ++position) {
        if (ids[position] == cfg_.padding_idx)
            continue;
        const auto first = prediction.begin() + position * vocabulary;
        for (auto value = first; value != first + vocabulary; ++value)
            if (!std::isfinite(*value))
                throw std::runtime_error("VAEText validation: non-finite logits");
        const int token = int(std::max_element(first, first + vocabulary) - first);
        const bool correct = token == ids[position];
        result.correct_tokens += correct;
        rewards.recordProbe(correct);
        reference.push_back(ids[position]);
        reconstruction.push_back(token);
        if (token != cfg_.padding_idx &&
            !getTokenizer().isSpecialToken(getTokenizer().getTokenById(token)))
            content.push_back(token);
    }
    rewards.recordGeneration(content);
    result.reward = rewards.report();
    result.reference = getTokenizer().decode(reference);
    result.reconstruction = getTokenizer().decode(reconstruction);
    result.token_accuracy_pct = 100. * double(result.correct_tokens) / double(active);
    const double minimum = modelConfig.value("logvar_clip_min", -6.),
                 maximum = modelConfig.value("logvar_clip_max", 2.);
    if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum)
        throw std::invalid_argument("VAEText validation: invalid logvar bounds");
    for (size_t i = 0; i < latent; ++i) {
        const double mu = prediction[logits_size + i];
        const double raw = prediction[logits_size + latent + i];
        if (!std::isfinite(mu) || !std::isfinite(raw))
            throw std::runtime_error("VAEText validation: non-finite posterior");
        const double logvar = std::clamp(raw, minimum, maximum);
        result.kl += 0.5 * (mu * mu + std::expm1(logvar) - logvar);
    }
    result.kl /= double(std::max<size_t>(1, latent));
    const int content_dim = modelConfig.value("content_dim", 0);
    if (content_dim > 0) {
        if (size_t(content_dim) != vocabulary ||
            prediction.size() < logits_size + 2 * latent + vocabulary)
            throw std::runtime_error("VAEText validation: invalid content head");
        const size_t offset = prediction.size() - vocabulary;
        const float maximum = *std::max_element(prediction.begin() + offset, prediction.end());
        double sum = 0.;
        for (size_t token = 0; token < vocabulary; ++token) {
            if (!std::isfinite(prediction[offset + token]))
                throw std::runtime_error("VAEText validation: non-finite content logits");
            sum += std::exp(double(prediction[offset + token] - maximum));
        }
        for (int token : ids)
            if (token != cfg_.padding_idx)
                result.content_ce +=
                    double(maximum) + std::log(sum) - prediction[offset + size_t(token)];
        result.content_ce /= double(active);
        result.has_content = true;
    }
    if (!std::isfinite(result.cross_entropy) || !std::isfinite(result.kl))
        throw std::runtime_error("VAEText validation: non-finite metrics");
    return result;
}

void VAETextModel::buildFromConfig(const Config &cfg) {
    cfg_ = normalizedTextConfig(cfg);
    clearPromptCache();
    buildInto(*this, cfg_);
}

void VAETextModel::buildInto(Model &model, const Config &requested) {
    const Config cfg = normalizedTextConfig(requested);
    model.getMutableLayers().clear();
    model.setModelName("VAETextModel");
    model.modelConfig["type"] = "vae_text";

    const int vocab = std::max(2, cfg.vocab_size);
    const int pad_id = std::max(0, cfg.padding_idx);

    const int seq_len = std::max(1, cfg.seq_len);
    const int d_model = std::max(8, cfg.d_model);

    const int layers = std::max(0, cfg.num_layers);
    const int heads = std::max(1, cfg.num_heads);
    const int mlp_hidden = std::max(16, cfg.mlp_hidden);

    const int latent_tokens = std::max(1, cfg.latent_tokens);
    const int latent_dim = std::max(1, latent_tokens * d_model);

    const int proj_dim = std::max(1, cfg.proj_dim);
    const int sem_dim = cfg.enable_context_heads ? std::max(1, cfg.context_semantic_dim) : 0;
    const int them_dim = cfg.enable_context_heads ? std::max(1, cfg.context_thematic_dim) : 0;
    const int dialog_dim = cfg.enable_context_heads ? std::max(1, cfg.context_dialog_dim) : 0;

    model.modelConfig["task"] = "vae_text";
    model.modelConfig["vocab_size"] = vocab;
    model.modelConfig["padding_idx"] = pad_id;
    model.modelConfig["seq_len"] = seq_len;
    model.modelConfig["d_model"] = d_model;
    model.modelConfig["num_layers"] = layers;
    model.modelConfig["num_heads"] = heads;
    model.modelConfig["mlp_hidden"] = mlp_hidden;
    model.modelConfig["latent_tokens"] = latent_tokens;
    model.modelConfig["latent_dim"] = latent_dim;
    model.modelConfig["proj_dim"] = proj_dim;
    model.modelConfig["decoder_causal"] = cfg.decoder_causal;
    model.modelConfig["contextual_encoding"] = cfg.contextual_encoding;
    model.modelConfig["encoder_causal"] = cfg.encoder_causal;
    model.modelConfig["text_context_version"] =
        cfg.contextual_encoding ? std::max(2, cfg.text_context_version) : 1;
    model.modelConfig["tokenizer_integrated"] = cfg.tokenizer_integrated;
    model.modelConfig["enable_conditional_encoder"] = cfg.enable_conditional_encoder;
    model.modelConfig["enable_context_heads"] = cfg.enable_context_heads;
    model.modelConfig["context_semantic_dim"] = sem_dim;
    model.modelConfig["context_thematic_dim"] = them_dim;
    model.modelConfig["context_dialog_dim"] = dialog_dim;
    model.modelConfig["stochastic_latent"] = cfg.stochastic_latent;
    model.modelConfig["dropout"] = cfg.dropout;

    // Reconstruction as token logits (seq_len * vocab)
    const int logits_dim = seq_len * vocab;
    const int context_tail = sem_dim + them_dim + dialog_dim;
    model.modelConfig["image_dim"] = logits_dim;
    model.modelConfig["target_tensor"] = "vae_text/target"; // kept for optional alignment heads
    model.modelConfig["output_dim"] = logits_dim + 2 * latent_dim + 2 * proj_dim + context_tail +
                                      (cfg.contextual_encoding ? vocab : 0);
    model.modelConfig["content_dim"] = cfg.contextual_encoding ? vocab : 0;

    // ---------------------------------------------------------------------
    // text_ids -> embedding
    // ---------------------------------------------------------------------
    model.push("vae_text/tok_emb", "Embedding",
               static_cast<size_t>(vocab) * static_cast<size_t>(d_model));
    if (auto *E = model.getLayerByName("vae_text/tok_emb")) {
        E->inputs = {"text_ids"};
        E->output = "vae_text/tok_emb_out";
        E->vocab_size = vocab;
        E->embed_dim = d_model;
        E->padding_idx = pad_id;
        E->seq_len = seq_len;
    }

    // Target tap (token embeddings) for optional alignment heads
    model.push("vae_text/target_id", "Identity", 0);
    if (auto *L = model.getLayerByName("vae_text/target_id")) {
        L->inputs = {"vae_text/tok_emb_out"};
        L->output = "vae_text/target";
    }

    std::string h = "vae_text/tok_emb_out";

    if (cfg.contextual_encoding) {
        // Learned positions make role/order changes visible even with bidirectional attention.
        model.push("vae_text/enc/position", "Constant", size_t(seq_len) * d_model);
        auto *position = model.getLayerByName("vae_text/enc/position");
        position->output = "vae_text/enc/positions";
        position->seq_len = seq_len;
        position->embed_dim = d_model;
        position->trainable_parameter = true;
        model.push("vae_text/enc/add_position", "Add", 0);
        auto *add = model.getLayerByName("vae_text/enc/add_position");
        add->inputs = {h, "vae_text/enc/positions"};
        add->output = "vae_text/enc/positioned";
        h = add->output;
    }

    const size_t attn_params =
        static_cast<size_t>(4) * static_cast<size_t>(d_model) * static_cast<size_t>(d_model);

    // ---------------------------------------------------------------------
    // Mini Transformer encoder on token embeddings
    // ---------------------------------------------------------------------
    for (int i = 0; i < layers; ++i) {
        const std::string p = "vae_text/enc/block" + std::to_string(i + 1);

        model.push(p + "/ln1", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln1")) {
            L->inputs = {h};
            L->output = p + "/ln1_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/self_attn", "MultiHeadAttention", attn_params);
        if (auto *L = model.getLayerByName(p + "/self_attn")) {
            L->inputs = {p + "/ln1_out"};
            L->output = p + "/self_attn_out";
            L->seq_len = seq_len;
            L->embed_dim = d_model;
            L->num_heads = heads;
            L->causal = cfg.contextual_encoding ? cfg.encoder_causal : cfg.decoder_causal;
        }

        model.push(p + "/add1", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add1")) {
            L->inputs = {h, p + "/self_attn_out"};
            L->output = p + "/res1";
        }

        model.push(p + "/ln2", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln2")) {
            L->inputs = {p + "/res1"};
            L->output = p + "/ln2_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/mlp_fc1", "Linear",
                   static_cast<size_t>(d_model) * static_cast<size_t>(mlp_hidden) +
                       static_cast<size_t>(mlp_hidden));
        if (auto *L = model.getLayerByName(p + "/mlp_fc1")) {
            L->inputs = {p + "/ln2_out"};
            L->output = p + "/mlp_h";
            L->seq_len = seq_len;
            L->in_features = d_model;
            L->out_features = mlp_hidden;
            L->use_bias = true;
        }

        model.push(p + "/mlp_act", "GELU", 0);
        if (auto *L = model.getLayerByName(p + "/mlp_act")) {
            L->inputs = {p + "/mlp_h"};
            L->output = p + "/mlp_h_act";
        }

        model.push(p + "/mlp_fc2", "Linear",
                   static_cast<size_t>(mlp_hidden) * static_cast<size_t>(d_model) +
                       static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/mlp_fc2")) {
            L->inputs = {p + "/mlp_h_act"};
            L->output = p + "/mlp_out";
            L->seq_len = seq_len;
            L->in_features = mlp_hidden;
            L->out_features = d_model;
            L->use_bias = true;
        }

        model.push(p + "/add2", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add2")) {
            L->inputs = {p + "/res1", p + "/mlp_out"};
            L->output = p + "/out";
        }

        h = p + "/out";
    }

    // ---------------------------------------------------------------------
    // Pool tokens -> d_model, then mu/logvar -> z
    // ---------------------------------------------------------------------
    model.push("vae_text/enc/pool", "TokenMeanPool", 0);
    if (auto *P = model.getLayerByName("vae_text/enc/pool")) {
        P->inputs = {h};
        P->output = "vae_text/enc/pooled";
        P->seq_len = seq_len;
        P->embed_dim = d_model;
    }

    std::string posterior_input = "vae_text/enc/pooled";
    int posterior_features = latent_dim;
    if (structuredTextLatents(cfg)) {
        // Each learned query retains its own ordered context vector. A single
        // mean-pooled d-vector no longer has to encode the entire sequence.
        textNorm(model, "vae_text/enc/resampler/memory_norm", h, "vae_text/enc/resampler/memory",
                 d_model);
        textQueries(model, "vae_text/enc/resampler/queries", "vae_text/enc/resampler/queries",
                    latent_tokens, d_model);
        textNorm(model, "vae_text/enc/resampler/query_norm", "vae_text/enc/resampler/queries",
                 "vae_text/enc/resampler/normalized_queries", d_model);
        textCrossAttention(model, "vae_text/enc/resampler/cross_attention",
                           "vae_text/enc/resampler/normalized_queries",
                           "vae_text/enc/resampler/memory", "vae_text/enc/resampler/attended",
                           d_model, heads);
        textAdd(model, "vae_text/enc/resampler/add", "vae_text/enc/resampler/queries",
                "vae_text/enc/resampler/attended", "vae_text/enc/resampler/context");
        textNorm(model, "vae_text/enc/resampler/norm", "vae_text/enc/resampler/context",
                 "vae_text/enc/resampler/states", d_model);
        posterior_input = "vae_text/enc/resampler/states";
        posterior_features = d_model;
    }

    model.push("vae_text/mu", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(posterior_features) +
                   static_cast<size_t>(posterior_features));
    if (auto *L = model.getLayerByName("vae_text/mu")) {
        L->inputs = {posterior_input};
        L->output = "vae_text/mu";
        L->in_features = d_model;
        L->out_features = posterior_features;
        if (structuredTextLatents(cfg))
            L->seq_len = latent_tokens;
        L->use_bias = true;
    }

    model.push("vae_text/logvar", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(posterior_features) +
                   static_cast<size_t>(posterior_features));
    if (auto *L = model.getLayerByName("vae_text/logvar")) {
        L->inputs = {posterior_input};
        L->output = "vae_text/logvar";
        L->in_features = d_model;
        L->out_features = posterior_features;
        if (structuredTextLatents(cfg))
            L->seq_len = latent_tokens;
        L->use_bias = true;
    }

    model.push("vae_text/reparam", "Reparameterize", 0);
    if (auto *R = model.getLayerByName("vae_text/reparam")) {
        R->inputs = {"vae_text/mu", "vae_text/logvar"};
        R->output = "vae_text/z";
    }

    // ---------------------------------------------------------------------
    // Decoder: z -> token states -> transformer -> logits
    // ---------------------------------------------------------------------
    const int tok_dim = seq_len * d_model;
    if (structuredTextLatents(cfg)) {
        structuredDecoderInput(model, seq_len, d_model, heads);
    } else {
        model.push("vae_text/dec/init", "Linear",
                   static_cast<size_t>(latent_dim) * static_cast<size_t>(tok_dim) +
                       static_cast<size_t>(tok_dim));
        if (auto *L = model.getLayerByName("vae_text/dec/init")) {
            L->inputs = {"vae_text/z"};
            L->output = "vae_text/dec/h0";
            L->in_features = latent_dim;
            L->out_features = tok_dim;
            L->use_bias = true;
        }
    }

    std::string dh = "vae_text/dec/h0";
    for (int i = 0; i < layers; ++i) {
        const std::string p = "vae_text/dec/block" + std::to_string(i + 1);

        model.push(p + "/ln1", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln1")) {
            L->inputs = {dh};
            L->output = p + "/ln1_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/self_attn", "MultiHeadAttention", attn_params);
        if (auto *L = model.getLayerByName(p + "/self_attn")) {
            L->inputs = {p + "/ln1_out"};
            L->output = p + "/self_attn_out";
            L->seq_len = seq_len;
            L->embed_dim = d_model;
            L->num_heads = heads;
            L->causal = cfg.contextual_encoding ? cfg.decoder_causal : false;
        }

        model.push(p + "/add1", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add1")) {
            L->inputs = {dh, p + "/self_attn_out"};
            L->output = p + "/res1";
        }

        const std::string context_residual =
            structuredTextLatents(cfg) ? structuredDecoderContext(model, p, d_model, heads)
                                       : p + "/res1";
        model.push(p + "/ln2", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln2")) {
            L->inputs = {context_residual};
            L->output = p + "/ln2_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/mlp_fc1", "Linear",
                   static_cast<size_t>(d_model) * static_cast<size_t>(mlp_hidden) +
                       static_cast<size_t>(mlp_hidden));
        if (auto *L = model.getLayerByName(p + "/mlp_fc1")) {
            L->inputs = {p + "/ln2_out"};
            L->output = p + "/mlp_h";
            L->seq_len = seq_len;
            L->in_features = d_model;
            L->out_features = mlp_hidden;
            L->use_bias = true;
        }

        model.push(p + "/mlp_act", "GELU", 0);
        if (auto *L = model.getLayerByName(p + "/mlp_act")) {
            L->inputs = {p + "/mlp_h"};
            L->output = p + "/mlp_h_act";
        }

        model.push(p + "/mlp_fc2", "Linear",
                   static_cast<size_t>(mlp_hidden) * static_cast<size_t>(d_model) +
                       static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/mlp_fc2")) {
            L->inputs = {p + "/mlp_h_act"};
            L->output = p + "/mlp_out";
            L->seq_len = seq_len;
            L->in_features = mlp_hidden;
            L->out_features = d_model;
            L->use_bias = true;
        }

        model.push(p + "/add2", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add2")) {
            L->inputs = {context_residual, p + "/mlp_out"};
            L->output = p + "/out";
        }

        dh = p + "/out";
    }

    if (structuredTextLatents(cfg)) {
        textNorm(model, "vae_text/dec/final_norm", dh, "vae_text/dec/normalized_states", d_model);
        dh = "vae_text/dec/normalized_states";
    }
    model.push("vae_text/dec/lm_head", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(vocab) +
                   static_cast<size_t>(vocab));
    if (auto *L = model.getLayerByName("vae_text/dec/lm_head")) {
        L->inputs = {dh};
        L->output = "vae_text/logits";
        L->seq_len = seq_len;
        L->in_features = d_model;
        L->out_features = vocab;
        L->use_bias = true;
    }

    // ---------------------------------------------------------------------
    // Projections for alignment (optional loss)
    // ---------------------------------------------------------------------
    model.push("vae_text/dec/pool", "TokenMeanPool", 0);
    if (auto *P = model.getLayerByName("vae_text/dec/pool")) {
        P->inputs = {dh};
        P->output = "vae_text/dec/pooled";
        P->seq_len = seq_len;
        P->embed_dim = d_model;
    }

    model.push("vae_text/img_proj", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(proj_dim) +
                   static_cast<size_t>(proj_dim));
    if (auto *L = model.getLayerByName("vae_text/img_proj")) {
        L->inputs = {"vae_text/dec/pooled"};
        L->output = "vae_text/img_proj";
        L->in_features = d_model;
        L->out_features = proj_dim;
        L->use_bias = true;
    }

    model.push("vae_text/tgt_pool", "TokenMeanPool", 0);
    if (auto *P = model.getLayerByName("vae_text/tgt_pool")) {
        P->inputs = {"vae_text/target"};
        P->output = "vae_text/tgt_pooled";
        P->seq_len = seq_len;
        P->embed_dim = d_model;
    }

    model.push("vae_text/text_proj", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(proj_dim) +
                   static_cast<size_t>(proj_dim));
    if (auto *L = model.getLayerByName("vae_text/text_proj")) {
        L->inputs = {"vae_text/tgt_pooled"};
        L->output = "vae_text/text_proj";
        L->in_features = d_model;
        L->out_features = proj_dim;
        L->use_bias = true;
    }

    if (cfg.enable_conditional_encoder) {
        model.push("vae_text/cond/enc_proj", "Linear",
                   static_cast<size_t>(d_model) * static_cast<size_t>(proj_dim) +
                       static_cast<size_t>(proj_dim));
        if (auto *L = model.getLayerByName("vae_text/cond/enc_proj")) {
            L->inputs = {"vae_text/enc/pooled"};
            L->output = "vae_text/cond/enc_proj";
            L->in_features = d_model;
            L->out_features = proj_dim;
            L->use_bias = true;
        }

        model.push("vae_text/cond/tgt_proj", "Linear",
                   static_cast<size_t>(d_model) * static_cast<size_t>(proj_dim) +
                       static_cast<size_t>(proj_dim));
        if (auto *L = model.getLayerByName("vae_text/cond/tgt_proj")) {
            L->inputs = {"vae_text/tgt_pooled"};
            L->output = "vae_text/cond/tgt_proj";
            L->in_features = d_model;
            L->out_features = proj_dim;
            L->use_bias = true;
        }

        model.push("vae_text/cond/corr", "Multiply", 0);
        if (auto *L = model.getLayerByName("vae_text/cond/corr")) {
            L->inputs = {"vae_text/cond/enc_proj", "vae_text/cond/tgt_proj"};
            L->output = "vae_text/cond/corr";
        }
    }

    if (cfg.enable_context_heads) {
        const std::string ctx_src =
            cfg.contextual_encoding
                ? "vae_text/img_proj"
                : (cfg.enable_conditional_encoder ? "vae_text/cond/corr" : "vae_text/text_proj");

        model.push("vae_text/context/semantic", "Linear",
                   static_cast<size_t>(proj_dim) * static_cast<size_t>(sem_dim) +
                       static_cast<size_t>(sem_dim));
        if (auto *L = model.getLayerByName("vae_text/context/semantic")) {
            L->inputs = {ctx_src};
            L->output = "vae_text/context/semantic";
            L->in_features = proj_dim;
            L->out_features = sem_dim;
            L->use_bias = true;
        }

        model.push("vae_text/context/thematic", "Linear",
                   static_cast<size_t>(proj_dim) * static_cast<size_t>(them_dim) +
                       static_cast<size_t>(them_dim));
        if (auto *L = model.getLayerByName("vae_text/context/thematic")) {
            L->inputs = {ctx_src};
            L->output = "vae_text/context/thematic";
            L->in_features = proj_dim;
            L->out_features = them_dim;
            L->use_bias = true;
        }

        model.push("vae_text/context/dialog", "Linear",
                   static_cast<size_t>(proj_dim) * static_cast<size_t>(dialog_dim) +
                       static_cast<size_t>(dialog_dim));
        if (auto *L = model.getLayerByName("vae_text/context/dialog")) {
            L->inputs = {ctx_src};
            L->output = "vae_text/context/dialog";
            L->in_features = proj_dim;
            L->out_features = dialog_dim;
            L->use_bias = true;
        }
    }

    if (cfg.contextual_encoding) {
        model.push("vae_text/content/pool", "TokenMeanPool", 0);
        auto *pool = model.getLayerByName("vae_text/content/pool");
        pool->inputs = {"vae_text/mu"};
        pool->output = "vae_text/content/latent";
        pool->seq_len = latent_tokens;
        pool->embed_dim = d_model;
        model.push("vae_text/content/head", "Linear", size_t(d_model) * vocab + vocab);
        auto *head = model.getLayerByName("vae_text/content/head");
        head->inputs = {"vae_text/content/latent"};
        head->output = "vae_text/content/logits";
        head->in_features = d_model;
        head->out_features = vocab;
        head->use_bias = true;
    }

    // ---------------------------------------------------------------------
    // Pack output: logits || mu || logvar || img_proj || text_proj
    // ---------------------------------------------------------------------
    model.push("vae_text/out_pack", "Concat", 0);
    if (auto *L = model.getLayerByName("vae_text/out_pack")) {
        L->inputs = {"vae_text/logits", "vae_text/mu", "vae_text/logvar", "vae_text/img_proj",
                     "vae_text/text_proj"};
        if (cfg.enable_context_heads) {
            L->inputs.push_back("vae_text/context/semantic");
            L->inputs.push_back("vae_text/context/thematic");
            L->inputs.push_back("vae_text/context/dialog");
        }
        if (cfg.contextual_encoding)
            L->inputs.push_back("vae_text/content/logits");
        L->output = "x";
        L->concat_axis = 0;
    }
}

void VAETextModel::buildDecoderInto(Model &model, const Config &requested) {
    const Config cfg = normalizedTextConfig(requested);
    model.getMutableLayers().clear();
    model.setModelName("VAETextModel");
    model.modelConfig["type"] = "vae_text_decode";

    const int vocab = std::max(2, cfg.vocab_size);
    const int seq_len = std::max(1, cfg.seq_len);
    const int d_model = std::max(8, cfg.d_model);

    const int layers = std::max(0, cfg.num_layers);
    const int heads = std::max(1, cfg.num_heads);
    const int mlp_hidden = std::max(16, cfg.mlp_hidden);

    const int latent_tokens = std::max(1, cfg.latent_tokens);
    const int latent_dim = std::max(1, latent_tokens * d_model);

    model.modelConfig["task"] = "vae_text_decoder";
    model.modelConfig["vocab_size"] = vocab;
    model.modelConfig["seq_len"] = seq_len;
    model.modelConfig["d_model"] = d_model;
    model.modelConfig["num_layers"] = layers;
    model.modelConfig["num_heads"] = heads;
    model.modelConfig["mlp_hidden"] = mlp_hidden;
    model.modelConfig["latent_tokens"] = latent_tokens;
    model.modelConfig["latent_dim"] = latent_dim;
    model.modelConfig["decoder_causal"] = cfg.decoder_causal;
    model.modelConfig["text_context_version"] = cfg.text_context_version;
    model.modelConfig["contextual_encoding"] = cfg.contextual_encoding;

    const int logits_dim = seq_len * vocab;
    model.modelConfig["input_dim"] = latent_dim;
    model.modelConfig["image_dim"] = logits_dim;
    model.modelConfig["output_dim"] = logits_dim;

    const size_t attn_params =
        static_cast<size_t>(4) * static_cast<size_t>(d_model) * static_cast<size_t>(d_model);

    // Input latent vector -> vae_text/z
    model.push("vae_text/raw_z", "Identity", 0);
    if (auto *L = model.getLayerByName("vae_text/raw_z")) {
        L->inputs = {"__input__"};
        L->output = "vae_text/z";
    }

    // Decoder: z -> token states -> transformer -> logits
    const int tok_dim = seq_len * d_model;
    if (structuredTextLatents(cfg)) {
        structuredDecoderInput(model, seq_len, d_model, heads);
    } else {
        model.push("vae_text/dec/init", "Linear",
                   static_cast<size_t>(latent_dim) * static_cast<size_t>(tok_dim) +
                       static_cast<size_t>(tok_dim));
        if (auto *L = model.getLayerByName("vae_text/dec/init")) {
            L->inputs = {"vae_text/z"};
            L->output = "vae_text/dec/h0";
            L->in_features = latent_dim;
            L->out_features = tok_dim;
            L->use_bias = true;
        }
    }

    std::string dh = "vae_text/dec/h0";
    for (int i = 0; i < layers; ++i) {
        const std::string p = "vae_text/dec/block" + std::to_string(i + 1);

        model.push(p + "/ln1", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln1")) {
            L->inputs = {dh};
            L->output = p + "/ln1_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/self_attn", "MultiHeadAttention", attn_params);
        if (auto *L = model.getLayerByName(p + "/self_attn")) {
            L->inputs = {p + "/ln1_out"};
            L->output = p + "/self_attn_out";
            L->seq_len = seq_len;
            L->embed_dim = d_model;
            L->num_heads = heads;
            L->causal = cfg.decoder_causal;
        }

        model.push(p + "/add1", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add1")) {
            L->inputs = {dh, p + "/self_attn_out"};
            L->output = p + "/res1";
        }

        const std::string context_residual =
            structuredTextLatents(cfg) ? structuredDecoderContext(model, p, d_model, heads)
                                       : p + "/res1";
        model.push(p + "/ln2", "LayerNorm", static_cast<size_t>(2) * static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/ln2")) {
            L->inputs = {context_residual};
            L->output = p + "/ln2_out";
            L->affine = true;
            L->use_bias = true;
            L->eps = 1e-5f;
            L->in_features = d_model;
        }

        model.push(p + "/mlp_fc1", "Linear",
                   static_cast<size_t>(d_model) * static_cast<size_t>(mlp_hidden) +
                       static_cast<size_t>(mlp_hidden));
        if (auto *L = model.getLayerByName(p + "/mlp_fc1")) {
            L->inputs = {p + "/ln2_out"};
            L->output = p + "/mlp_h";
            L->seq_len = seq_len;
            L->in_features = d_model;
            L->out_features = mlp_hidden;
            L->use_bias = true;
        }

        model.push(p + "/mlp_act", "GELU", 0);
        if (auto *L = model.getLayerByName(p + "/mlp_act")) {
            L->inputs = {p + "/mlp_h"};
            L->output = p + "/mlp_h_act";
        }

        model.push(p + "/mlp_fc2", "Linear",
                   static_cast<size_t>(mlp_hidden) * static_cast<size_t>(d_model) +
                       static_cast<size_t>(d_model));
        if (auto *L = model.getLayerByName(p + "/mlp_fc2")) {
            L->inputs = {p + "/mlp_h_act"};
            L->output = p + "/mlp_out";
            L->seq_len = seq_len;
            L->in_features = mlp_hidden;
            L->out_features = d_model;
            L->use_bias = true;
        }

        model.push(p + "/add2", "Add", 0);
        if (auto *L = model.getLayerByName(p + "/add2")) {
            L->inputs = {context_residual, p + "/mlp_out"};
            L->output = p + "/out";
        }

        dh = p + "/out";
    }

    if (structuredTextLatents(cfg)) {
        textNorm(model, "vae_text/dec/final_norm", dh, "vae_text/dec/normalized_states", d_model);
        dh = "vae_text/dec/normalized_states";
    }
    model.push("vae_text/dec/lm_head", "Linear",
               static_cast<size_t>(d_model) * static_cast<size_t>(vocab) +
                   static_cast<size_t>(vocab));
    if (auto *L = model.getLayerByName("vae_text/dec/lm_head")) {
        L->inputs = {dh};
        L->output = "x";
        L->seq_len = seq_len;
        L->in_features = d_model;
        L->out_features = vocab;
        L->use_bias = true;
    }
}

bool VAETextModel::InitVizTips() {
    clearVizTipsRegistry();
    registerVizTip("vae_text/tok_emb", "Texte / embeddings des tokens");
    registerVizTip("vae_text/enc/add_position", "Contexte / contenu et position");
    for (int i = 1; i <= modelConfig.value("num_layers", 0); ++i) {
        registerVizTip("vae_text/enc/block" + std::to_string(i) + "/add2",
                       "Contexte / bloc " + std::to_string(i));
    }
    registerVizTip("vae_text/enc/pool", "Contexte / synthèse des tokens");
    registerVizTip("vae_text/enc/resampler/cross_attention",
                   "Contexte / tokens latents structurés");
    registerVizTip("vae_text/enc/resampler/queries", "Contexte / requêtes des tokens latents");
    registerVizTip("vae_text/mu", "Latent / moyenne utilisée par Lumen");
    registerVizTip("vae_text/logvar", "Latent / log-variance");
    registerVizTip("vae_text/reparam", "Latent / échantillon pour reconstruction");
    registerVizTip("vae_text/dec/init", "Décodeur / reconstruction depuis le latent");
    registerVizTip("vae_text/dec/position", "Décodeur / requêtes de position");
    for (int i = 1; i <= modelConfig.value("num_layers", 0); ++i)
        registerVizTip("vae_text/dec/block" + std::to_string(i) + "/cross_attention",
                       "Décodeur / lecture du latent " + std::to_string(i));
    registerVizTip("vae_text/dec/lm_head", "Texte / logits de reconstruction");
    registerVizTip("vae_text/content/head", "Contenu / vocabulaire prédit depuis mu");
    registerVizTip("vae_text/context/semantic", "Auxiliaire / empreinte lexicale");
    registerVizTip("vae_text/context/thematic", "Auxiliaire / empreinte des bigrammes");
    registerVizTip("vae_text/context/dialog", "Auxiliaire / empreinte lexicale secondaire");
    return true;
}

bool VAETextModel::UpdateVizTips(const Layer &layer, VizFrame &frame) {
    const bool registered = Model::UpdateVizTips(layer, frame);
    if (layer.name.rfind("vae_text/", 0) != 0)
        return registered;
    if (!registered)
        frame.label += " | VAEText";
    frame.tensor_info += " | seq_len=" + std::to_string(modelConfig.value("seq_len", 0)) +
                         " d_model=" + std::to_string(modelConfig.value("d_model", 0));
    if (layer.name == "vae_text/mu")
        frame.tensor_info += " | déterministe, conditionnement Lumen";
    if (layer.name.rfind("vae_text/context/", 0) == 0)
        frame.tensor_info += " | cible: empreinte de tokens; aucune annotation sémantique externe";
    return true;
}

const std::vector<float> &VAETextModel::forwardPassNamedView(
    const std::unordered_map<std::string, std::vector<float>> &floats,
    const std::unordered_map<std::string, std::vector<int>> &ints, bool training) {
    const auto &output = Model::forwardPassNamedView(floats, ints, training);
    if (!isVizTapsEnabled() || modelConfig.value("viz_taps_suppressed", false))
        return output;
    auto ids = ints.find("seq");
    if (ids == ints.end())
        ids = ints.find("text_ids");
    const int vocab = modelConfig.value("vocab_size", 0);
    const int sequence = modelConfig.value("seq_len", 0);
    if (ids == ints.end() || vocab < 2 || sequence < 1 || output.size() < size_t(vocab) * sequence)
        return output;
    const size_t count = std::min({ids->second.size(), size_t(sequence), size_t(128)});
    if (!count)
        return output;
    const int pad = modelConfig.value("padding_idx", 0);
    std::vector<int> input_ids, encoded_ids, reconstructed;
    const auto &clean = training && clean_training_ids_.size() == ids->second.size()
                            ? clean_training_ids_
                            : ids->second;
    VizFrame frame;
    frame.label = "Texte / entrée et reconstruction";
    frame.w = int(std::min(count, size_t(std::max(1, getVizTapsMaxSide()))));
    frame.h = int((count + size_t(frame.w) - 1) / size_t(frame.w));
    frame.channels = 3;
    frame.pixels.assign(size_t(frame.w) * frame.h * 3, 0);
    frame.tensor_sample_channels = 1;
    size_t correct = 0, valid = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto begin = output.begin() + i * size_t(vocab);
        const auto best = std::max_element(begin, begin + vocab);
        const int token = int(best - begin);
        const int expected = clean[i];
        if (expected != pad) {
            input_ids.push_back(expected);
            encoded_ids.push_back(ids->second[i]);
            reconstructed.push_back(token);
            ++valid;
            correct += token == expected;
            frame.pixels[i * 3] = token == expected ? 40 : 220;
            frame.pixels[i * 3 + 1] = token == expected ? 200 : 60;
            frame.pixels[i * 3 + 2] = 50;
        }
        frame.tensor_values.push_back(*best);
        frame.tensor_indices.push_back(i * size_t(vocab) + size_t(token));
    }
    frame.tensor_info = "Texte reçu: " + getTokenizer().decode(input_ids) +
                        "\nEntrée encodeur: " + getTokenizer().decode(encoded_ids) +
                        "\nReconstruction: " + getTokenizer().decode(reconstructed) +
                        "\nTokens reconstruits correctement: " + std::to_string(correct) + "/" +
                        std::to_string(valid) +
                        " | vert=identique, rouge=différent; aperçu limité à 128 tokens";
    addVizTapFrame(std::move(frame));
    return output;
}
