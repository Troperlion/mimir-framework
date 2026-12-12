#include "runtimes/HybridAttentionGeometry.hpp"
#include "CausalLMModel.hpp"
#include "CausalValidationReward.hpp"
#include "CausalReinforcementPolicy.hpp"
#include "CausalSequenceReward.hpp"
#include "CausalCorpusSampling.hpp"
#include "../../Sha256.hpp"
#include "CausalControlTemplate.hpp"
#include "CausalTokenPolicy.hpp"
#include "../../viz/TipDetails.hpp"
#include "runtimes/losses/LossDispatch.hpp"
#include "DatasetIndex.hpp"
#include "TokenizerScanProgress.hpp"
#include "TokenizerScanWorkers.hpp"
#include "TokenizerMemoryBudget.hpp"
#include "TokenizerPreparationCache.hpp"
#include "TokenizerCountsSpool.hpp"
#include <chrono>
#include <deque>
#include <array>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {
size_t checkedMul(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error("CausalLMModel: parameter count overflow");
    }
    return a * b;
}

RuntimeLossGrad::LossWithGrad causalCrossEntropy(const std::vector<float> &logits,
                                                 const std::vector<int> &targets,
                                                 const std::vector<int> &mask, int seq_len,
                                                 int vocab_size) {
    std::vector<int> labels(targets.size(), -1);
    for (size_t position = 0; position < targets.size(); ++position) {
        if (!mask[position])
            continue;
        if (targets[position] < 0 || targets[position] >= vocab_size)
            throw std::invalid_argument("CausalLMModel: target id outside model vocabulary");
        labels[position] = targets[position];
    }
    // The supervision mask is authoritative, including for PAD/EOS targets.
    // -1 labels are ignored and normalization uses only active positions.
    return RuntimeLossGrad::text_cross_entropy(logits.data(), logits.size(), labels, seq_len,
                                               vocab_size, -1);
}

int defaultCausalLatentDim(int model_dim) {
    if (model_dim < 2)
        return 0;
    return std::max(1, std::min(128, model_dim / 2));
}

const std::vector<std::string> &causalControlTokens() {
    static const std::vector<std::string> tokens = {
        "<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<REFLECT>", "<ASSISTANT>", "<FINAL>"};
    return tokens;
}

bool hasCausalControlTokens(const Tokenizer &tokenizer) {
    return std::all_of(causalControlTokens().begin(), causalControlTokens().end(),
                       [&](const std::string &token) {
                           return tokenizer.hasToken(token) && tokenizer.isSpecialToken(token);
                       });
}

void replaceAll(std::string &text, const std::string &from, const std::string &to) {
    if (from.empty())
        return;
    size_t position = 0;
    while ((position = text.find(from, position)) != std::string::npos) {
        text.replace(position, from.size(), to);
        position += to.size();
    }
}

void markQuotedPassage(std::string &text) {
    const std::vector<std::string> openings = {"Passage : «", "Passage: «", "Passage «"};
    for (const auto &opening : openings) {
        const size_t position = text.find(opening);
        if (position == std::string::npos)
            continue;
        text.replace(position, opening.size(), "<CONTEXT>");
        const size_t closing = text.find("»", position + std::string("<CONTEXT>").size());
        if (closing != std::string::npos)
            text.replace(closing, std::string("»").size(), "</CONTEXT>");
        return;
    }
}

std::string formatCausalPrompt(std::string text, bool use_control_tokens,
                               bool use_system_prompt = true) {
    if (!use_control_tokens)
        return text;

    for (const auto &labels : {std::pair<std::string, std::string>{"Système:", "<SYSTEM>"},
                               {"Système :", "<SYSTEM>"},
                               {"System:", "<SYSTEM>"},
                               {"Utilisateur:", "<USER>"},
                               {"Utilisateur :", "<USER>"},
                               {"User:", "<USER>"},
                               {"Assistante:", "<ASSISTANT>"},
                               {"Assistante :", "<ASSISTANT>"},
                               {"Assistant:", "<ASSISTANT>"}})
        replaceAll(text, labels.first, labels.second);
    markQuotedPassage(text);

    const std::string reflection_guidance =
        "Lis les balises de rôle et le contexte. Examine l'intention, les contraintes et les ambiguïtés; "
        "vérifie la cohérence et distingue les faits fournis des incertitudes. La réponse finale suit <FINAL>.\n";
    const size_t system_position = text.find("<SYSTEM>");
    if (use_system_prompt && system_position == std::string::npos)
        text = "<SYSTEM>" + reflection_guidance + text;
    else if (use_system_prompt)
        text.insert(system_position + std::string("<SYSTEM>").size(), reflection_guidance);

    const size_t assistant_position = text.rfind("<ASSISTANT>");
    if (assistant_position != std::string::npos) {
        const size_t preceding = text.rfind("<REFLECT>", assistant_position);
        if (preceding == std::string::npos)
            text.insert(assistant_position, "<REFLECT>\n");
    }
    return text;
}

std::vector<int> removeResponseMarkers(std::vector<int> ids, const Tokenizer &tokenizer) {
    if (!ids.empty() && tokenizer.getTokenById(ids.front()) == "<FINAL>")
        ids.erase(ids.begin());
    const int eos_id = tokenizer.getEosId();
    while (!ids.empty() && ids.back() == eos_id)
        ids.pop_back();
    return ids;
}

std::string trimText(std::string text);
std::string findAssistantMarker(const std::string &text, size_t *position);

std::string trainingMarker(const std::string &text, const json &config, size_t *position) {
    const auto control = Mimir::CausalControlTemplate::fromModel(config);
    if (!control.declared)
        return findAssistantMarker(text, position);
    const auto marker = control.token(control.mode == "reflection" ? "reflect" : "assistant");
    *position = marker.empty() ? std::string::npos : text.rfind(marker);
    if (*position == std::string::npos && control.mode == "dialogue")
        return findAssistantMarker(text, position);
    return marker;
}

std::string trainingAnswer(const std::string &answer, const json &config) {
    const auto control = Mimir::CausalControlTemplate::fromModel(config);
    if (!control.declared)
        return "<FINAL> " + answer;
    if (control.mode == "reflection") {
        const auto final = control.token("final");
        const auto position = answer.find(final);
        if (position == std::string::npos ||
            trimText(answer.substr(position + final.size())).empty())
            throw std::runtime_error(
                "reflection record requires a final marker and nonempty final answer");
        return answer;
    }
    const auto final = control.token("final");
    const auto reflect = control.token("reflect");
    const auto reflection_position = reflect.empty() ? std::string::npos : answer.find(reflect);
    const auto final_position = final.empty() ? std::string::npos : answer.find(final);
    if (reflection_position != std::string::npos) {
        if (!control.allows("assistant", reflect) ||
            (!final.empty() &&
             (final_position == std::string::npos || final_position < reflection_position)))
            throw std::runtime_error(
                "Dialogue completion violates declared reflection/final order");
        return answer;
    }
    return final.empty() || final_position != std::string::npos ? answer : final + " " + answer;
}

std::string trainingPlain(const std::string &text, const json &config) {
    const auto control = Mimir::CausalControlTemplate::fromModel(config);
    return control.declared && control.mode == "plain" ? text
                                                       : "<CONTEXT>" + text + "</CONTEXT><FINAL>";
}

std::vector<int> controlResponse(std::vector<int> ids, const Tokenizer &tokenizer,
                                 const json &config, bool started_reflection = false) {
    const auto control = Mimir::CausalControlTemplate::fromModel(config);
    if (!control.declared)
        return removeResponseMarkers(std::move(ids), tokenizer);
    const auto final = control.token("final"), reflect = control.token("reflect");
    auto final_position = ids.end();
    bool reflecting = control.mode == "reflection";
    for (auto it = ids.begin(); it != ids.end(); ++it) {
        const auto marker = tokenizer.getTokenById(*it);
        if (!reflect.empty() && marker == reflect)
            reflecting = true;
        if (!final.empty() && marker == final) {
            final_position = it;
            break;
        }
    }
    if (final_position != ids.end())
        ids.erase(ids.begin(), final_position + 1);
    else if (control.mode == "dialogue") {
        const auto assistant = control.token("assistant");
        auto boundary = std::find_if(ids.begin(), ids.end(), [&](int id) {
            return tokenizer.getTokenById(id) == assistant;
        });
        if (boundary != ids.end())
            ids.erase(ids.begin(), boundary + 1);
        else if (reflecting || started_reflection)
            ids.clear();
    } else if (reflecting)
        ids.clear();
    while (!ids.empty() && ids.back() == tokenizer.getEosId())
        ids.pop_back();
    return ids;
}

std::string controlUserPrompt(const std::string &text, const Mimir::CausalControlTemplate &control,
                              bool thinking = false) {
    if (control.mode == "plain")
        return text;
    if (control.mode == "reflection")
        return text + "\n" + control.token("reflect");
    if (thinking && control.reflectionBeforeAssistant())
        return control.token("user") + text + "\n" + control.token("reflect");
    return control.token("user") + text + "\n" +
           (control.reflectionBeforeAssistant() ? control.token("reflect") + "\n" : "") +
           control.token("assistant");
}

std::string controlSystemPrompt(const std::string &text,
                                const Mimir::CausalControlTemplate &control, bool enabled) {
    return !enabled || control.token("system").empty() ? std::string{}
                                                       : control.token("system") + text + "\n";
}

void configureLinear(Model &model, const std::string &name, const std::string &input,
                     const std::string &output, int in_features, int out_features, int seq_len) {
    model.push(name, "Linear",
               checkedMul(static_cast<size_t>(in_features), static_cast<size_t>(out_features)));
    auto *layer = model.getLayerByName(name);
    layer->inputs = {input};
    layer->output = output;
    layer->in_features = in_features;
    layer->out_features = out_features;
    layer->seq_len = seq_len;
    layer->use_bias = false;
}

std::string trimText(std::string text) {
    const auto not_space = [](unsigned char value) { return !std::isspace(value); };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

std::string joinUnique(const std::vector<std::string> &values, size_t limit) {
    std::vector<std::string> unique;
    std::unordered_set<std::string> seen;
    for (const auto &value : values) {
        if (value.empty() || !seen.insert(value).second)
            continue;
        unique.push_back(value);
        if (unique.size() >= limit)
            break;
    }
    std::ostringstream out;
    for (size_t index = 0; index < unique.size(); ++index) {
        if (index)
            out << ", ";
        out << unique[index];
    }
    return unique.empty() ? std::string("aucun") : out.str();
}

std::string findAssistantMarker(const std::string &text, size_t *position = nullptr) {
    std::string lowered = text;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    const std::vector<std::string> markers = {"assistante:", "assistant:", "<assistant>"};
    size_t best = std::string::npos;
    std::string found;
    for (const auto &marker : markers) {
        const size_t candidate = lowered.rfind(marker);
        if (candidate != std::string::npos && (best == std::string::npos || candidate > best)) {
            best = candidate;
            found = text.substr(candidate, marker.size());
        }
    }
    if (position)
        *position = best;
    return found;
}

bool isWordLikeToken(const std::string &token) {
    for (unsigned char value : token) {
        if (std::isalnum(value) || value >= 128)
            return true;
    }
    return false;
}

void appendTokenSequence(std::vector<int> &tokens, std::vector<uint8_t> &target_mask,
                         const std::vector<int> &sequence, bool target) {
    for (int token_id : sequence) {
        tokens.push_back(token_id);
        target_mask.push_back(target ? 1u : 0u);
    }
}

std::vector<int> removeBoundaryTokens(std::vector<int> ids, int bos_id, int eos_id) {
    if (!ids.empty() && ids.front() == bos_id)
        ids.erase(ids.begin());
    if (!ids.empty() && ids.back() == eos_id)
        ids.pop_back();
    return ids;
}
} // namespace

CausalLMModel::CausalLMModel() {
    setModelName("CausalLMModel");
    setHasEncoder(false);
}

void CausalLMModel::buildFromConfig(const Config &cfg) {
    cfg_ = cfg;
    if (cfg_.latent_dim < 0)
        cfg_.latent_dim = defaultCausalLatentDim(cfg_.d_model);
    buildInto(*this, cfg_);
}

std::string CausalLMModel::formatTrainingPrompt(const std::string &prompt) const {
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    if (!control.declared)
        return formatCausalPrompt(decorateContext(prompt), true);
    if (control.mode != "dialogue")
        return prompt;
    std::string result = prompt;
    for (const auto &role :
         {std::string("system"), std::string("user"), std::string("assistant")}) {
        const auto marker = control.token(role);
        if (marker.empty())
            continue;
        if (role == "system") {
            replaceAll(result, "Système:", marker);
            replaceAll(result, "System:", marker);
        }
        if (role == "user") {
            replaceAll(result, "Utilisateur:", marker);
            replaceAll(result, "User:", marker);
        }
        if (role == "assistant") {
            replaceAll(result, "Assistante:", marker);
            replaceAll(result, "Assistant:", marker);
        }
    }
    // Simultaneous canonical substitution avoids reinterpreting custom markers.
    const auto original = result;
    result.clear();
    for (size_t position = 0; position < original.size();) {
        bool replaced = false;
        for (const auto &entry : Mimir::CausalControlTemplate::canonical()) {
            const auto marker = control.token(entry.first);
            if (!marker.empty() &&
                original.compare(position, entry.second.size(), entry.second) == 0) {
                result += marker;
                position += entry.second.size();
                replaced = true;
                break;
            }
        }
        if (!replaced)
            result += original[position++];
    }
    if (control.reflectionBeforeAssistant()) {
        const auto assistant = result.rfind(control.token("assistant"));
        if (assistant != std::string::npos) {
            const auto reflection = result.rfind(control.token("reflect"), assistant);
            const auto user = result.rfind(control.token("user"), assistant);
            if (reflection == std::string::npos || (user != std::string::npos && reflection < user))
                result.insert(assistant, control.token("reflect") + "\n");
        }
    }
    return result;
}

std::string CausalLMModel::decorateContext(const std::string &prompt) const {
    const Tokenizer::TextUnderstanding analysis = getTokenizer().analyzeText(prompt);
    const auto keywords = getTokenizer().extractKeywords(prompt, 8);
    const auto frequencies = getTokenizer().getTokenFrequencies(prompt);

    std::vector<std::pair<std::string, int>> frequent(frequencies.begin(), frequencies.end());
    std::sort(frequent.begin(), frequent.end(), [](const auto &left, const auto &right) {
        if (left.second != right.second)
            return left.second > right.second;
        return left.first < right.first;
    });

    std::vector<std::pair<std::string, float>> sentiments(analysis.sentiment.begin(),
                                                          analysis.sentiment.end());
    std::sort(sentiments.begin(), sentiments.end(),
              [](const auto &left, const auto &right) { return left.first < right.first; });

    std::ostringstream features;
    features << "Repères du tokenizer: sujet="
             << (analysis.mainSubject.empty() ? "aucun" : analysis.mainSubject)
             << "; entités=" << joinUnique(analysis.entities, 8)
             << "; actions=" << joinUnique(analysis.actions, 8)
             << "; modificateurs=" << joinUnique(analysis.modifiers, 8)
             << "; contexte=" << (analysis.context.empty() ? "général" : analysis.context)
             << "; complexité=" << analysis.complexity << "; mots-clés=" << joinUnique(keywords, 8)
             << "; fréquences=";
    if (frequent.empty()) {
        features << "aucune";
    } else {
        const size_t count = std::min<size_t>(6, frequent.size());
        for (size_t index = 0; index < count; ++index) {
            if (index)
                features << ", ";
            features << frequent[index].first << "=" << frequent[index].second;
        }
    }
    features << "; sentiment=";
    if (sentiments.empty()) {
        features << "neutre";
    } else {
        const size_t count = std::min<size_t>(8, sentiments.size());
        for (size_t index = 0; index < count; ++index) {
            if (index)
                features << ", ";
            features << sentiments[index].first << "=" << std::fixed << std::setprecision(2)
                     << sentiments[index].second;
        }
    }
    features << "; relations=";
    if (analysis.relations.empty()) {
        features << "aucune";
    } else {
        const size_t count = std::min<size_t>(8, analysis.relations.size());
        for (size_t index = 0; index < count; ++index) {
            if (index)
                features << ", ";
            features << analysis.relations[index].first << "→" << analysis.relations[index].second;
        }
    }

    size_t marker_position = std::string::npos;
    const std::string marker = findAssistantMarker(prompt, &marker_position);
    if (marker_position == std::string::npos)
        return prompt + "\n" + features.str();
    return prompt.substr(0, marker_position) + "\n" + features.str() + "\n" +
           prompt.substr(marker_position);
}

std::vector<int> CausalLMModel::tokenizeContent(const std::string &text) const {
    const Tokenizer &tokenizer = getTokenizer();
    std::vector<int> ids = removeBoundaryTokens(tokenizer.tokenizeBPE(text), tokenizer.getBosId(),
                                                tokenizer.getEosId());
    const int unk_id = tokenizer.getUnkId();
    if (unk_id >= 0 && std::find(ids.begin(), ids.end(), unk_id) != ids.end()) {
        throw std::runtime_error(
            "CausalLMModel: tokenizer produced <UNK>; the corpus/BPE vocabulary does not cover this text");
    }
    return ids;
}

struct CausalLMModel::IndexedCorpusState {
    struct Cursor {
        size_t file = 0;
        uintmax_t offset = 0;
    };
    Mimir::DatasetIndex::Manifest manifest;
    Cursor start, next;
    size_t block_bytes = 256 * 1024;
    size_t block_ordinal = 0;
    int sampler_version = 1;
    uint64_t sampling_seed = 0;
    std::map<std::string, std::filesystem::file_time_type> verified;

    void verify(const Mimir::DatasetIndex::File &file) {
        const auto stamp = std::filesystem::last_write_time(file.path);
        if (std::filesystem::file_size(file.path) != file.bytes)
            throw std::runtime_error("CausalLM: indexed shard size changed");
        const auto cached = verified.find(file.path.string());
        if (cached != verified.end() && cached->second == stamp)
            return;
        std::ifstream in(file.path, std::ios::binary);
        if (!in)
            throw std::runtime_error("CausalLM: cannot open indexed shard");
        SHA256 hash;
        hash.init();
        std::array<char, 1024 * 1024> buffer;
        std::optional<TokenizerScanProgress> progress;
        if (file.bytes >= 16 * 1024 * 1024)
            progress.emplace(file.bytes, 1, "dataset intégrité");
        uintmax_t read_bytes = 0;
        while (in) {
            in.read(buffer.data(), buffer.size());
            if (in.gcount()) {
                hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                            static_cast<unsigned>(in.gcount()));
                read_bytes += static_cast<uintmax_t>(in.gcount());
                if (progress)
                    progress->update(read_bytes, 0);
            }
        }
        if (!in.eof())
            throw std::runtime_error("CausalLM: error hashing indexed shard");
        unsigned char digest[SHA256::DIGEST_SIZE];
        hash.final(digest);
        std::ostringstream hex;
        hex << std::hex << std::setfill('0');
        for (auto value : digest)
            hex << std::setw(2) << unsigned(value);
        if (hex.str() != file.checksum || std::filesystem::last_write_time(file.path) != stamp)
            throw std::runtime_error("CausalLM: indexed shard SHA-256 mismatch: " +
                                     file.path.string());
        if (progress)
            progress->finish();
        verified[file.path.string()] = stamp;
    }
    Cursor sample(const std::string &split, size_t ordinal, uint64_t seed, size_t budget) {
        const auto &files = manifest.splits.at(split);
        std::vector<uint64_t> sizes;
        for (const auto &file : files)
            sizes.push_back(file.bytes);
        const auto location = Mimir::CausalCorpusSampling::select(sizes, ordinal, seed, budget);
        Cursor cursor{location.file, location.offset};
        if (!cursor.offset)
            return cursor;
        const auto &file = files[cursor.file];
        verify(file);
        std::ifstream in(file.path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(cursor.offset - 1));
        char previous = 0, current = 0;
        if (!in.get(previous))
            throw std::runtime_error("CausalLM: cannot align sampled block");
        const bool dialogue = manifest.format == "causal_dialogue_v1";
        if (!dialogue && std::isspace(static_cast<unsigned char>(previous)))
            return cursor;
        const size_t limit = dialogue ? 1024 * 1024 : 4096;
        for (size_t skipped = 0; skipped < limit && in.get(current); ++skipped) {
            ++cursor.offset;
            if (cursor.offset >= file.bytes)
                break;
            if (dialogue ? previous == '\n' && current == '\n'
                         : std::isspace(static_cast<unsigned char>(current)))
                return cursor;
            previous = current;
        }
        // A short final record or a single oversized word has no forward
        // boundary. Its beginning is a valid bounded fallback, never mid-UTF8.
        cursor.offset = 0;
        return cursor;
    }
    std::string read(const std::string &split, Cursor &cursor, size_t budget) {
        const auto &files = manifest.splits.at(split);
        if (files.empty())
            return {};
        if (cursor.file >= files.size() || cursor.offset >= files[cursor.file].bytes)
            throw std::runtime_error("CausalLM: invalid resumed dataset cursor");
        const auto &file = files[cursor.file];
        verify(file);
        std::ifstream in(file.path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(cursor.offset));
        const size_t count =
            static_cast<size_t>(std::min<uintmax_t>(budget, file.bytes - cursor.offset));
        std::string result(count, '\0');
        in.read(result.data(), count);
        if (static_cast<size_t>(in.gcount()) != count)
            throw std::runtime_error("CausalLM: incomplete shard read");
        const bool dialogue = manifest.format == "causal_dialogue_v1";
        auto boundary = [&]() {
            if (dialogue)
                return result.size() >= 2 && result.compare(result.size() - 2, 2, "\n\n") == 0;
            return !result.empty() && std::isspace(static_cast<unsigned char>(result.back()));
        };
        const size_t tail_limit = dialogue ? 1024 * 1024 : 4096;
        size_t tail = 0;
        while (!boundary() && cursor.offset + result.size() < file.bytes) {
            if (tail++ >= tail_limit)
                throw std::runtime_error("CausalLM: dataset record exceeds bounded streaming tail");
            char c;
            if (!in.get(c))
                throw std::runtime_error("CausalLM: incomplete record read");
            result += c;
        }
        if (std::filesystem::last_write_time(file.path) != verified.at(file.path.string()) ||
            std::filesystem::file_size(file.path) != file.bytes)
            throw std::runtime_error("CausalLM: shard changed while reading a block");
        cursor.offset += result.size();
        if (cursor.offset == file.bytes) {
            cursor.file = (cursor.file + 1) % files.size();
            cursor.offset = 0;
        }
        return result;
    }
};

std::vector<int> CausalLMModel::tokenizeCorpusContent(const std::string &text) {
    if (!indexed_corpus_)
        return tokenizeContent(text);
    auto ids = removeBoundaryTokens(getTokenizer().tokenizeBPE(text), getTokenizer().getBosId(),
                                    getTokenizer().getEosId());
    corpus_unknown_tokens_ += std::count(ids.begin(), ids.end(), getTokenizer().getUnkId());
    return ids;
}

void CausalLMModel::rebuildTrainingSpans(const std::vector<std::pair<size_t, size_t>> &boundaries) {
    training_spans_.clear();
    size_t cumulative = 0;
    for (const auto &boundary : boundaries) {
        size_t begin = boundary.first + 1, end = boundary.second;
        while (begin < end && !training_target_mask_[begin])
            ++begin;
        while (end > begin && !training_target_mask_[end - 1])
            --end;
        if (begin == end)
            continue;
        for (size_t i = begin; i < end; ++i)
            if (!training_target_mask_[i])
                throw std::logic_error("CausalLM: discontinuous supervision span");
        cumulative += end - begin;
        training_spans_.push_back({boundary.first, boundary.second, begin, end, cumulative});
    }
    std::vector<uint8_t>().swap(training_target_mask_);
    modelConfig["training_target_index_bytes"] = training_spans_.capacity() * sizeof(TrainingSpan);
    modelConfig["training_target_tokens"] = cumulative;
    modelConfig["resident_corpus_bytes"] = training_tokens_.capacity() * sizeof(int) +
                                           training_spans_.capacity() * sizeof(TrainingSpan);
}

void CausalLMModel::loadIndexedBlock(const std::string &text) {
    training_tokens_.clear();
    training_target_mask_.clear();
    corpus_unknown_tokens_ = 0;
    std::vector<std::pair<size_t, size_t>> boundaries;
    const int bos = getTokenizer().getBosId(), eos = getTokenizer().getEosId();
    const bool dialogue = indexed_corpus_->manifest.format == "causal_dialogue_v1";
    auto append = [&](const std::string &paragraph) {
        if (trimText(paragraph).empty())
            return;
        const size_t begin = training_tokens_.size();
        training_tokens_.push_back(bos);
        training_target_mask_.push_back(0);
        if (dialogue) {
            size_t position = std::string::npos;
            const auto marker = trainingMarker(paragraph, modelConfig, &position);
            if (position == std::string::npos ||
                trimText(paragraph.substr(position + marker.size())).empty())
                throw std::runtime_error("CausalLM: malformed dialogue record in indexed block");
            const auto prompt = tokenizeCorpusContent(
                formatTrainingPrompt(trimText(paragraph.substr(0, position)) + "\n" + marker));
            appendTokenSequence(training_tokens_, training_target_mask_, prompt, false);
            const auto answer = tokenizeCorpusContent(
                trainingAnswer(trimText(paragraph.substr(position + marker.size())), modelConfig));
            appendTokenSequence(training_tokens_, training_target_mask_, answer, true);
        } else {
            const auto tokens = tokenizeCorpusContent(trainingPlain(paragraph, modelConfig));
            appendTokenSequence(training_tokens_, training_target_mask_, tokens, true);
        }
        training_tokens_.push_back(eos);
        training_target_mask_.push_back(1);
        boundaries.emplace_back(begin, training_tokens_.size());
    };
    if (dialogue) {
        std::istringstream lines(text);
        std::string line, paragraph;
        while (std::getline(lines, line)) {
            if (trimText(line).empty()) {
                append(paragraph);
                paragraph.clear();
            } else {
                if (!paragraph.empty())
                    paragraph += '\n';
                paragraph += line;
            }
        }
        append(paragraph);
    } else
        append(text);
    rebuildTrainingSpans(boundaries);
    if (training_spans_.empty())
        throw std::runtime_error("CausalLM: empty indexed training block");
    modelConfig["training_tokens"] = training_tokens_.size();
    modelConfig["training_samples"] = training_spans_.size();
    modelConfig["dataset_samples"] = training_spans_.size();
    modelConfig["dataset_unknown_tokens"] = corpus_unknown_tokens_;
    modelConfig["dataset_unknown_ratio"] =
        double(corpus_unknown_tokens_) / std::max<size_t>(1, training_tokens_.size());
    modelConfig["dataset_stream"] = {
        {"file", indexed_corpus_->start.file},
        {"offset", indexed_corpus_->start.offset},
        {"next_file", indexed_corpus_->next.file},
        {"next_offset", indexed_corpus_->next.offset},
        {"block_bytes", indexed_corpus_->block_bytes},
        {"steps_per_block", modelConfig.value("dataset_steps_per_block", size_t{64})},
        {"sampler_version", indexed_corpus_->sampler_version}};
    if (indexed_corpus_->sampler_version == 2)
        modelConfig["dataset_stream"]["block_ordinal"] = indexed_corpus_->block_ordinal;
}

void CausalLMModel::advanceIndexedBlock(size_t optimizer_step) {
    indexed_corpus_->block_ordinal =
        optimizer_step / modelConfig.value("dataset_steps_per_block", size_t{64});
    indexed_corpus_->start =
        indexed_corpus_->sampler_version == 2
            ? indexed_corpus_->sample("train", indexed_corpus_->block_ordinal,
                                      indexed_corpus_->sampling_seed, indexed_corpus_->block_bytes)
            : indexed_corpus_->next;
    indexed_corpus_->next = indexed_corpus_->start;
    const auto text =
        indexed_corpus_->read("train", indexed_corpus_->next, indexed_corpus_->block_bytes);
    loadIndexedBlock(text);
}

void CausalLMModel::prepareIndexedTrainingCorpus(const std::string &path,
                                                 const std::string &profile, size_t capacity,
                                                 int merges, const std::string &tokenizer_path,
                                                 int seed) {
    const auto manifest = Mimir::DatasetIndex::load(path, profile);
    if (!manifest)
        throw std::runtime_error("CausalLM: dataset index required");
    struct TokenizerIndexScope {
        std::string &index;
        std::string previous;
        TokenizerIndexScope(std::string &value, const std::string &path)
            : index(value), previous(value) {
            index = path;
        }
        ~TokenizerIndexScope() { index = previous; }
    } tokenizer_index_scope(tokenizer_scan_index_, manifest->path.string());
    const auto control = Mimir::CausalControlTemplate::fromIndex(
        manifest->path.string(), manifest->metadata, manifest->profile, manifest->identity);
    if (control.declared)
        modelConfig["control_template"] = control.json();
    else
        modelConfig.erase("control_template");
    if (manifest->format == "annotated_images_v1")
        throw std::runtime_error(
            "CausalLM: image profiles require a vision model; select a text/dialogue profile");
    // A profile transition keeps strict tokenizer checks in prepareTrainingCorpus,
    // but starts this dataset at its beginning instead of restoring an old cursor.
    const bool resume = modelConfig.value("resume", false) &&
                        !modelConfig.value("dataset_profile_transition", false);
    const bool changed_index =
        resume && modelConfig.value("dataset_index_identity", std::string{}) != manifest->identity;
    const bool forced_dataset_resume =
        changed_index && modelConfig.value("dataset_force_resume", false);
    if (changed_index && !forced_dataset_resume)
        throw std::runtime_error(
            "CausalLM: resumed dataset index/profile differs from checkpoint; pass --force to accept the new index and restart its cursor");
    modelConfig["dataset_forced_resume"] = forced_dataset_resume;
    modelConfig["tokenizer_scan_index_identity"] = manifest->identity;
    modelConfig["tokenizer_scan_profile"] = manifest->profile;
    const bool streaming =
        modelConfig.value("dataset_streaming", !resume || modelConfig.contains("dataset_stream"));
    const bool validate = modelConfig.value("validate_every_steps", 100) > 0 &&
                          modelConfig.value("validate_items", 8) > 0;
    modelConfig["corpus_format"] = manifest->format;
    modelConfig["dataset_streaming"] = streaming;
    if (!streaming) {
        indexed_corpus_.reset();
        const auto train =
            Mimir::DatasetIndex::readSplit(*manifest, "train", manifest->max_corpus_bytes);
        const auto validation = validate
                                    ? Mimir::DatasetIndex::readSplit(*manifest, "validation",
                                                                     manifest->max_validation_bytes)
                                    : std::string{};
        if (!validation.empty())
            modelConfig["validate_holdout"] = false;
        prepareTrainingCorpus(train, capacity, merges, tokenizer_path, seed, false);
        if (!validation.empty())
            setExternalValidationCorpus(validation, manifest->format == "causal_dialogue_v1",
                                        std::max(1, modelConfig.value("validate_items", 8)));
    } else {
        const size_t bytes = modelConfig.value("dataset_block_bytes", size_t{256 * 1024});
        const int saved_sampler =
            resume ? modelConfig.at("dataset_stream").value("sampler_version", 1) : 2;
        const std::string sampling =
            modelConfig.value("dataset_sampling", saved_sampler == 1 ? std::string("sequential")
                                                                     : std::string("stratified"));
        if (sampling != "sequential" && sampling != "stratified")
            throw std::invalid_argument("dataset_sampling must be sequential or stratified");
        const int sampler = sampling == "stratified" ? 2 : 1;
        const bool migrate =
            resume && modelConfig.value("dataset_sampling_transition_requested", false);
        if (resume && saved_sampler != 1 && saved_sampler != 2)
            throw std::runtime_error("CausalLM: unsupported streaming sampler version");
        if (resume && saved_sampler != sampler && !migrate)
            throw std::runtime_error(
                "CausalLM: sampling changed; explicitly request --dataset-sampling");
        const size_t steps = modelConfig.value("dataset_steps_per_block", size_t{16});
        if (bytes < 1024 || bytes > 16 * 1024 * 1024 || !steps || steps > 1000000)
            throw std::invalid_argument(
                "CausalLM: streaming block bytes must be 1024..16777216 and steps per block must be 1..1000000");
        if (resume && !migrate &&
            (modelConfig.at("dataset_stream").at("block_bytes").get<size_t>() != bytes ||
             modelConfig.at("dataset_stream").at("steps_per_block").get<size_t>() != steps))
            throw std::runtime_error("CausalLM: resumed streaming block size changed");
        indexed_corpus_ = std::make_shared<IndexedCorpusState>();
        indexed_corpus_->manifest = *manifest;
        indexed_corpus_->block_bytes = bytes;
        indexed_corpus_->sampler_version = sampler;
        indexed_corpus_->sampling_seed = static_cast<uint32_t>(seed);
        indexed_corpus_->block_ordinal = resume
                                             ? modelConfig.value("training_state", json::object())
                                                       .value("global_step", size_t{0}) /
                                                   steps
                                             : 0;
        modelConfig["dataset_sampling"] = sampling;
        if (resume && !forced_dataset_resume && !migrate) {
            const auto &cursor = modelConfig.at("dataset_stream");
            indexed_corpus_->start = {cursor.at("file").get<size_t>(),
                                      cursor.at("offset").get<uintmax_t>()};
            indexed_corpus_->block_ordinal =
                cursor.value("block_ordinal", indexed_corpus_->block_ordinal);
        } else if (sampler == 2) {
            indexed_corpus_->start = indexed_corpus_->sample(
                "train", indexed_corpus_->block_ordinal, indexed_corpus_->sampling_seed, bytes);
        }
        if (migrate)
            modelConfig["dataset_sampling_transition"] = {
                {"from_version", saved_sampler},
                {"to_version", sampler},
                {"global_step", modelConfig.value("training_state", json::object())
                                    .value("global_step", size_t{0})}};
        modelConfig["dataset_sampling_transition_requested"] = false;
        indexed_corpus_->next = indexed_corpus_->start;
        auto bootstrap_cursor = indexed_corpus_->start;
        // Resident training bootstrap only. Indexed BPE waits for the complete
        // dataset frequency scan below; no full-corpus token cache.
        const bool reusable_tokenizer =
            !tokenizer_path.empty() && std::filesystem::is_regular_file(tokenizer_path);
        const auto bootstrap = indexed_corpus_->read(
            "train", bootstrap_cursor,
            resume || reusable_tokenizer ? bytes : std::max<size_t>(bytes, 1024 * 1024));
        modelConfig["validate_holdout"] = false;
        modelConfig["dataset_steps_per_block"] = steps;
        modelConfig["dataset_block_bytes"] = bytes;
        prepareTrainingCorpus(bootstrap, capacity, merges, tokenizer_path, seed, false);
        validation_sequences_.clear();
        auto current = indexed_corpus_->start;
        const auto text = indexed_corpus_->read("train", current, bytes);
        indexed_corpus_->next = current;
        loadIndexedBlock(text);
        modelConfig["validation_samples"] = 0;
        modelConfig["validation_tokens"] = 0;
        modelConfig["validation_source"] = "none";
        modelConfig["validation_holdout"] = false;
        if (validate && !manifest->splits.at("validation").empty()) {
            const std::string validation_sampling = modelConfig.value(
                "validation_sampling", resume ? std::string("prefix") : std::string("stratified"));
            if (validation_sampling != "prefix" && validation_sampling != "stratified")
                throw std::invalid_argument("validation_sampling must be prefix or stratified");
            modelConfig["validation_sampling"] = validation_sampling;
            const size_t items = std::max(1, modelConfig.value("validate_items", 8));
            const size_t budget =
                std::min<size_t>(manifest->max_validation_bytes,
                                 std::max<size_t>(1024, size_t(cfg_.seq_len) * 16 * items));
            const auto unknown_before = corpus_unknown_tokens_;
            if (validation_sampling == "prefix") {
                IndexedCorpusState::Cursor cursor;
                const auto validation = indexed_corpus_->read("validation", cursor, budget);
                setExternalValidationCorpus(validation, manifest->format == "causal_dialogue_v1",
                                            items);
            } else {
                std::vector<ValidationSequence> sequences;
                std::set<std::pair<size_t, uintmax_t>> visited;
                json cursors = json::array();
                size_t loaded = 0;
                const size_t per_item = std::max<size_t>(1, budget / items);
                // Fixed seed independent of training seed/step: comparisons use
                // the same held-out fragments throughout the run and on resume.
                for (size_t item = 0; item < items && sequences.size() < items && loaded < budget;
                     ++item) {
                    const size_t bytes_left = std::min(per_item, budget - loaded);
                    auto cursor =
                        indexed_corpus_->sample("validation", item, 0x56414c32u, bytes_left);
                    if (!visited.emplace(cursor.file, cursor.offset).second)
                        continue;
                    const auto start = cursor;
                    const auto validation = indexed_corpus_->read("validation", cursor, bytes_left);
                    loaded += validation.size();
                    setExternalValidationCorpus(validation,
                                                manifest->format == "causal_dialogue_v1",
                                                items - sequences.size());
                    for (auto &sequence : validation_sequences_)
                        sequences.push_back(std::move(sequence));
                    cursors.push_back({{"file", start.file},
                                       {"offset", start.offset},
                                       {"bytes", validation.size()}});
                }
                validation_sequences_ = std::move(sequences);
                size_t targets = 0;
                for (const auto &sequence : validation_sequences_)
                    targets += sequence.tokens.size() - sequence.target_begin;
                modelConfig["validation_samples"] = validation_sequences_.size();
                modelConfig["validation_holdout_items"] = validation_sequences_.size();
                modelConfig["validation_tokens"] = targets;
                modelConfig["validation_sample_cursors"] = std::move(cursors);
                modelConfig["validation_loaded_bytes"] = loaded;
            }
            modelConfig["validation_unknown_tokens"] = corpus_unknown_tokens_ - unknown_before;
        }
    }
    uintmax_t total_bytes = 0;
    for (const auto &file : manifest->splits.at("train"))
        total_bytes += file.bytes;
    modelConfig["dataset_total_bytes"] = total_bytes;
    modelConfig["dataset_train_shards"] = manifest->splits.at("train").size();
    modelConfig["dataset_sample_scope"] = streaming ? "resident_block" : "full_profile";
    modelConfig["dataset_index"] = manifest->path.string();
    modelConfig["dataset_profile"] = manifest->profile;
    modelConfig["dataset_index_identity"] = manifest->identity;
    modelConfig["dataset_routing"] = manifest->metadata;
    modelConfig["dataset_profile_transition"] = false;
}

void CausalLMModel::prepareTrainingCorpus(const std::string &corpus, size_t vocab_capacity,
                                          int bpe_merges, const std::string &tokenizer_path,
                                          int seed, bool persist_tokenizer) {
    if (vocab_capacity < 16) {
        throw std::invalid_argument("CausalLMModel: tokenizer capacity must be at least 16");
    }
    if (bpe_merges <= 0) {
        throw std::invalid_argument("CausalLMModel: BPE merge count must be positive");
    }
    if (!layer_weight_blocks.empty()) {
        throw std::logic_error("CausalLMModel: prepare the corpus before allocating parameters");
    }
    if (corpus.empty())
        throw std::invalid_argument("CausalLMModel: training corpus is empty");

    const bool strict_resume = modelConfig.value("resume", false);
    const bool append_vocab = strict_resume && modelConfig.value("dataset_force_resume", false);
    modelConfig["dataset_append_only_vocab"] = false;

    const bool validation_requested = modelConfig.value("validate_every_steps", 100) > 0 &&
                                      modelConfig.value("validate_items", 8) > 0;
    const bool validation_holdout =
        validation_requested && modelConfig.value("validate_holdout", true);
    const int configured_holdout_items =
        std::max(0, modelConfig.value("validate_holdout_items", 0));
    const double configured_holdout_fraction = modelConfig.value("validate_holdout_frac", 0.1);
    if (!std::isfinite(configured_holdout_fraction) || configured_holdout_fraction < 0.0 ||
        configured_holdout_fraction >= 1.0) {
        throw std::invalid_argument(
            "CausalLMModel: validate_holdout_frac must be finite and in [0, 1)");
    }

    // Cache identity keeps the original request, even when a completed BPE
    // tokenizer grew beyond it. The fresh model uses the actual vocabulary.
    const size_t requested_vocab_capacity = vocab_capacity;
    Tokenizer prepared_tokenizer(vocab_capacity);
    bool loaded_tokenizer = false;
    if (!tokenizer_path.empty()) {
        std::error_code path_error;
        const bool tokenizer_exists = std::filesystem::exists(tokenizer_path, path_error);
        if (path_error) {
            throw std::runtime_error("CausalLMModel: cannot inspect tokenizer " + tokenizer_path +
                                     ": " + path_error.message());
        }
        if (tokenizer_exists) {
            std::ifstream input(tokenizer_path, std::ios::binary);
            if (!input) {
                throw std::runtime_error("CausalLMModel: cannot read tokenizer: " + tokenizer_path);
            }
            json serialized;
            try {
                input >> serialized;
            } catch (const std::exception &error) {
                throw std::runtime_error("CausalLMModel: invalid tokenizer JSON " + tokenizer_path +
                                         ": " + error.what());
            }
            if (!serialized.is_object() ||
                (!serialized.contains("vocab") && !serialized.contains("id2token"))) {
                throw std::runtime_error("CausalLMModel: tokenizer JSON has no vocabulary: " +
                                         tokenizer_path);
            }
            prepared_tokenizer.from_json(serialized);
            if (prepared_tokenizer.getVocabSize() < 7) {
                throw std::runtime_error("CausalLMModel: tokenizer has no usable vocabulary: " +
                                         tokenizer_path);
            }
            if (prepared_tokenizer.getVocabSize() > vocab_capacity) {
                if (strict_resume) {
                    throw std::runtime_error(
                        "CausalLMModel: checkpoint tokenizer exceeds the configured vocabulary capacity");
                }
                std::cout << "[causal_lm] tokenizer existant réutilisé: vocab="
                          << prepared_tokenizer.getVocabSize()
                          << " > capacité demandée=" << vocab_capacity
                          << "; modèle neuf adapté au vocabulaire sauvegardé." << std::endl;
                vocab_capacity = std::max(vocab_capacity, prepared_tokenizer.getMaxVocab());
            }
            {
                const int special_ids[] = {
                    prepared_tokenizer.getPadId(), prepared_tokenizer.getUnkId(),
                    prepared_tokenizer.getSeqId(), prepared_tokenizer.getModId(),
                    prepared_tokenizer.getMagId(), prepared_tokenizer.getBosId(),
                    prepared_tokenizer.getEosId()};
                for (const int id : special_ids) {
                    if (id < 0 || static_cast<size_t>(id) >= prepared_tokenizer.getVocabSize()) {
                        throw std::runtime_error(
                            "CausalLMModel: tokenizer has an invalid special-token id: " +
                            tokenizer_path);
                    }
                }
                if (prepared_tokenizer.getPadId() != cfg_.padding_idx) {
                    throw std::runtime_error(
                        "CausalLMModel: tokenizer PAD id differs from model padding_idx");
                }
                loaded_tokenizer = true;
            }
        }
    }
    if (strict_resume && !loaded_tokenizer) {
        throw std::runtime_error(
            "CausalLMModel: resume requires the tokenizer saved with the checkpoint");
    }
    if (!loaded_tokenizer)
        prepared_tokenizer = Tokenizer(vocab_capacity);
    prepared_tokenizer.setMaxVocab(vocab_capacity);
    prepared_tokenizer.setMaxSequenceLength(cfg_.seq_len);
    const size_t loaded_vocab_size = prepared_tokenizer.getVocabSize();
    if (append_vocab && loaded_tokenizer && tokenizer_scan_index_.empty()) {
        // Bounded scan of TRAIN only. No pair statistics, BPE fitting or holdout
        // vocabulary leakage. Carry incomplete words across I/O boundaries.
        auto feed = [&](std::string &pending, bool final) {
            const auto boundary = final ? pending.size() : pending.find_last_of(" \t\r\n");
            if (boundary == std::string::npos) {
                if (pending.size() > 16 * 1024 * 1024)
                    throw std::runtime_error(
                        "CausalLM: token exceeds bounded append-only scan buffer");
                return;
            }
            const size_t count = final ? boundary : boundary + 1;
            prepared_tokenizer.appendMissingTokens(pending.substr(0, count));
            pending.erase(0, count);
        };
        if (indexed_corpus_) {
            const auto &files = indexed_corpus_->manifest.splits.at("train");
            for (size_t index = 0; index < files.size(); ++index) {
                const auto &file = files[index];
                std::cout << "[causal_lm] --force vocab scan " << index + 1 << "/" << files.size()
                          << " " << file.path.string() << std::endl;
                const auto stamp = std::filesystem::last_write_time(file.path);
                std::ifstream input(file.path, std::ios::binary);
                if (!input)
                    throw std::runtime_error("CausalLM: cannot open append-only vocabulary shard");
                SHA256 hash;
                hash.init();
                std::array<char, 256 * 1024> buffer;
                std::string pending;
                uintmax_t bytes = 0;
                while (input) {
                    input.read(buffer.data(), buffer.size());
                    const auto count = input.gcount();
                    if (!count)
                        break;
                    hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                                static_cast<unsigned>(count));
                    bytes += static_cast<uintmax_t>(count);
                    pending.append(buffer.data(), static_cast<size_t>(count));
                    feed(pending, false);
                }
                if (!input.eof())
                    throw std::runtime_error("CausalLM: append-only vocabulary read failed");
                feed(pending, true);
                unsigned char digest[SHA256::DIGEST_SIZE];
                hash.final(digest);
                std::ostringstream hex;
                hex << std::hex << std::setfill('0');
                for (auto value : digest)
                    hex << std::setw(2) << unsigned(value);
                if (bytes != file.bytes || hex.str() != file.checksum ||
                    std::filesystem::last_write_time(file.path) != stamp)
                    throw std::runtime_error(
                        "CausalLM: append-only vocabulary shard checksum/size changed");
                indexed_corpus_->verified[file.path.string()] = stamp;
            }
        } else {
            std::string pending;
            for (size_t offset = 0; offset < corpus.size(); offset += 256 * 1024) {
                pending.append(corpus, offset,
                               std::min<size_t>(256 * 1024, corpus.size() - offset));
                feed(pending, false);
            }
            feed(pending, true);
        }
        vocab_capacity = prepared_tokenizer.getMaxVocab();
        modelConfig["tokenizer_appended_tokens"] =
            prepared_tokenizer.getVocabSize() - loaded_vocab_size;
        modelConfig["dataset_previous_vocab_size"] = loaded_vocab_size;
        modelConfig["dataset_append_only_vocab"] =
            prepared_tokenizer.getVocabSize() > loaded_vocab_size;
    } else
        modelConfig["tokenizer_appended_tokens"] = 0;
    setTokenizer(prepared_tokenizer);
    Tokenizer &tokenizer = getMutableTokenizer();
    const bool append_controls = append_vocab || !tokenizer_scan_index_.empty() ||
                                 modelConfig.value("dataset_profile_transition", false);
    const auto declared_control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    const auto &required_controls =
        declared_control.declared ? declared_control.tokens : causalControlTokens();
    const size_t before_control_tokens = tokenizer.getVocabSize();
    bool control_tokens_updated = false;
    for (const auto &token : required_controls) {
        control_tokens_updated = control_tokens_updated || !tokenizer.isSpecialToken(token);
        if (append_controls && !tokenizer.hasToken(token) &&
            tokenizer.getVocabSize() >= tokenizer.getMaxVocab())
            tokenizer.setMaxVocab(tokenizer.getVocabSize() + required_controls.size());
        tokenizer.addSpecialToken(token);
    }
    modelConfig["tokenizer_control_updated"] = control_tokens_updated;
    if (strict_resume && !append_controls && tokenizer.getVocabSize() != before_control_tokens) {
        throw std::runtime_error(
            "CausalLMModel: checkpoint tokenizer is missing required causal control tokens");
    }
    if (!std::all_of(required_controls.begin(), required_controls.end(), [&](const auto &marker) {
            return tokenizer.hasToken(marker) && tokenizer.isSpecialToken(marker);
        })) {
        throw std::runtime_error(
            "CausalLMModel: vocabulary capacity cannot hold the required dialogue control tokens");
    }
    if (append_controls) {
        vocab_capacity = tokenizer.getMaxVocab();
        modelConfig["dataset_previous_vocab_size"] = loaded_vocab_size;
        modelConfig["tokenizer_appended_tokens"] = tokenizer.getVocabSize() - loaded_vocab_size;
        modelConfig["dataset_append_only_vocab"] = tokenizer.getVocabSize() > loaded_vocab_size;
    }

    struct SampleText {
        std::string prompt;
        std::string answer;
    };
    std::vector<SampleText> samples;
    std::string paragraph;
    auto consume_paragraph = [&](const std::string &text) {
        const std::string cleaned = trimText(text);
        if (cleaned.empty())
            return;
        size_t marker_position = std::string::npos;
        const std::string marker = trainingMarker(cleaned, modelConfig, &marker_position);
        if (marker_position == std::string::npos)
            return;
        const std::string prefix = trimText(cleaned.substr(0, marker_position));
        const std::string answer = trimText(cleaned.substr(marker_position + marker.size()));
        if ((prefix.empty() && declared_control.mode != "reflection") || answer.empty())
            return;
        samples.push_back({prefix + "\n" + marker, answer});
    };
    std::istringstream corpus_lines(corpus);
    std::string line;
    while (std::getline(corpus_lines, line)) {
        if (trimText(line).empty()) {
            consume_paragraph(paragraph);
            paragraph.clear();
            continue;
        }
        if (!paragraph.empty())
            paragraph.push_back('\n');
        paragraph += line;
    }
    consume_paragraph(paragraph);
    if (modelConfig.value("corpus_format", std::string{}) == "plain_utf8")
        samples.clear();

    std::vector<std::string> bpe_corpus;
    bpe_corpus.push_back(corpus);
    std::vector<std::string> decorated_prompts;
    decorated_prompts.reserve(samples.size());
    for (const auto &sample : samples) {
        decorated_prompts.push_back(formatTrainingPrompt(sample.prompt));
        bpe_corpus.push_back(decorated_prompts.back());
    }

    // Preserve punctuation and control symbols, while letting BPE own ordinary
    // words and subwords. This keeps the output vocabulary trainable end-to-end.
    for (const auto &text : bpe_corpus) {
        if (strict_resume)
            break;
        for (const auto &raw_token : tokenizer.splitTokens(text)) {
            const std::string token = tokenizer.normalizeToken(raw_token);
            if (!token.empty() && !isWordLikeToken(token))
                tokenizer.addToken(token);
        }
    }
    bool needs_bpe_update = !loaded_tokenizer;
    if (loaded_tokenizer && !indexed_corpus_ && tokenizer_scan_index_.empty()) {
        const int unk_id = tokenizer.getUnkId();
        for (const auto &text : bpe_corpus) {
            const auto ids = tokenizer.tokenizeBPE(text);
            if (std::find(ids.begin(), ids.end(), unk_id) != ids.end()) {
                needs_bpe_update = true;
                break;
            }
        }
    }
    if (strict_resume && needs_bpe_update) {
        throw std::runtime_error(
            "CausalLMModel: checkpoint tokenizer cannot encode this corpus without <UNK>; "
            "resume requires the original corpus and frozen BPE vocabulary");
    }
    if (needs_bpe_update && tokenizer_scan_index_.empty()) {
        std::string cache_path = modelConfig.value("tokenizer_cache_path", std::string{});
        if (cache_path.empty()) {
            const auto directory = modelConfig.value("checkpoint_dir", std::string{});
            if (!directory.empty())
                cache_path =
                    (std::filesystem::path(directory) / "tokenizer-preparation.buffer").string();
            else if (!tokenizer_path.empty())
                cache_path = tokenizer_path + ".preparation.buffer";
        }
        if (!modelConfig.value("tokenizer_cache_enabled", true))
            cache_path.clear();
        const int rank = modelConfig.value("tokenizer_cache_rank", 0);
        if (!cache_path.empty() && rank)
            cache_path += ".rank" + std::to_string(rank);
        TokenizerPreparationCache cache(cache_path);
        json corpus_hashes = json::array();
        for (const auto &text : bpe_corpus)
            corpus_hashes.push_back(sha256(text));
        const auto identity = sha256(json{
            {"version", 1},
            {"corpus", corpus_hashes},
            {"tokenizer", tokenizer.to_json()},
            {"merges", bpe_merges},
            {"seq_len", cfg_.seq_len}}.dump());
        json saved;
        Tokenizer::BPECounts counts;
        std::string reason;
        size_t completed = 0;
        bool ready = false;
        const bool restored = cache.load(identity, saved, counts, reason);
        modelConfig["tokenizer_cache_resumed"] = restored;
        modelConfig["tokenizer_cache_file"] = cache_path;
        if (restored) {
            completed = saved.at("bpe_completed").get<size_t>();
            ready = saved.at("phase") == "ready";
            if (completed > static_cast<size_t>(std::max(0, bpe_merges)))
                throw std::runtime_error("CausalLM: inconsistent tokenizer BPE cursor");
            tokenizer.from_json(saved.at("tokenizer"));
            std::cout << "[causal_lm] tokenizer tampon repris: BPE=" << completed << " "
                      << cache_path << std::endl;
        } else {
            if (!reason.empty())
                std::cerr << "[causal_lm] tokenizer tampon ignoré: " << reason << std::endl;
            for (const auto &text : bpe_corpus)
                tokenizer.countBPEText(text, counts);
            cache.save({{"identity", identity}, {"phase", "bpe"}, {"bpe_completed", 0}}, tokenizer,
                       counts);
        }
        const double interval = modelConfig.value("tokenizer_cache_seconds", 30.0);
        if (!std::isfinite(interval) || interval < 0)
            throw std::invalid_argument("CausalLM: invalid tokenizer_cache_seconds");
        auto previous = std::chrono::steady_clock::now();
        if (!ready)
            tokenizer.learnBPEFromCounts(
                counts, bpe_merges - static_cast<int>(completed), false,
                modelConfig.value("bpe_threads", modelConfig.value("tokenizer_threads", 0)),
                [&](size_t learned, bool done) {
                    const auto now = std::chrono::steady_clock::now();
                    if (done || std::chrono::duration<double>(now - previous).count() >= interval) {
                        cache.save({{"identity", identity},
                                    {"phase", done ? "ready" : "bpe"},
                                    {"bpe_completed", completed + learned}},
                                   tokenizer, counts);
                        previous = std::chrono::steady_clock::now();
                    }
                });
    }
    if (!tokenizer_scan_index_.empty()) {
        // Vocabulary coverage is dataset-wide; training routing stays profile-local.
        // Existing IDs and BPE ranks are immutable during this streaming pass.
        std::ifstream index_input(tokenizer_scan_index_);
        json document;
        index_input >> document;
        if (sha256(document.dump() +
                   "\nprofile=" + modelConfig.at("tokenizer_scan_profile").get<std::string>()) !=
            modelConfig.at("tokenizer_scan_index_identity").get<std::string>())
            throw std::runtime_error("CausalLM: dataset index changed before tokenizer scan");
        std::map<std::filesystem::path, Mimir::DatasetIndex::File> files;
        for (const auto &profile : document.at("profiles")) {
            const auto format = profile.at("format").get<std::string>();
            if (format == "annotated_images_v1")
                continue;
            if (format != "plain_utf8" && format != "causal_dialogue_v1")
                throw std::runtime_error(
                    "CausalLM: unsupported format in tokenizer dataset scan: " + format);
            for (const auto &split : profile.at("splits"))
                for (const auto &entry : split) {
                    auto file = Mimir::DatasetIndex::resolveFile(tokenizer_scan_index_, entry);
                    const auto identity = std::filesystem::canonical(file.path);
                    auto found = files.find(identity);
                    if (found != files.end() && (found->second.bytes != file.bytes ||
                                                 found->second.checksum != file.checksum))
                        throw std::runtime_error(
                            "CausalLM: conflicting metadata for shared tokenizer document");
                    files.emplace(identity, std::move(file));
                }
        }
        uintmax_t total_bytes = 0, read_bytes = 0;
        for (const auto &entry : files)
            total_bytes += entry.second.bytes;
        std::cout << "[causal_lm] tokenizer: full dataset scan, all profiles/splits; "
                  << files.size() << " unique documents, " << total_bytes
                  << " bytes; existing IDs/BPE preserved" << std::endl;
        const int requested_threads = modelConfig.value("tokenizer_threads", 0);
        if (requested_threads < 0 || requested_threads > 64)
            throw std::invalid_argument("CausalLM: tokenizer_threads must be 0 (auto) or 1..64");
        const size_t scan_threads = TokenizerMemoryBudget::workers(
            requested_threads ? static_cast<size_t>(requested_threads)
                              : std::max<size_t>(1, std::thread::hardware_concurrency()));
        modelConfig["tokenizer_scan_threads"] = scan_threads;
        modelConfig["tokenizer_scan_block_bytes"] = TokenizerMemoryBudget::scan_block_bytes;
        modelConfig["tokenizer_scan_max_jobs"] = TokenizerMemoryBudget::max_scan_jobs;
        modelConfig["tokenizer_scan_max_input_bytes"] = TokenizerMemoryBudget::max_scan_input_bytes;
        std::cout << "[causal_lm] tokenizer workers=" << scan_threads
                  << " (requested=" << requested_threads
                  << ") ; low-memory queue: <=8 jobs, 64 KiB blocks, 1 MiB queued input"
                  << std::endl;
        // Construct lazily: a resumed BPE/ready phase needs no scan workers.
        std::unique_ptr<TokenizerScanWorkers> workers;
        std::deque<std::future<TokenizerScanWorkers::Result>> jobs;
        Tokenizer::BPECounts full_counts;
        std::string cache_path = modelConfig.value("tokenizer_cache_path", std::string{});
        if (cache_path.empty()) {
            const auto directory = modelConfig.value("checkpoint_dir", std::string{});
            if (!directory.empty())
                cache_path =
                    (std::filesystem::path(directory) / "tokenizer-preparation.buffer").string();
            else if (!tokenizer_path.empty())
                cache_path = tokenizer_path + ".preparation.buffer";
        }
        if (!modelConfig.value("tokenizer_cache_enabled", true))
            cache_path.clear();
        const int cache_rank = modelConfig.value("tokenizer_cache_rank", 0);
        if (!cache_path.empty() && cache_rank)
            cache_path += ".rank" + std::to_string(cache_rank);
        TokenizerPreparationCache cache(cache_path);
        const double cache_seconds = modelConfig.value("tokenizer_cache_seconds", 30.0);
        if (!std::isfinite(cache_seconds) || cache_seconds < 0)
            throw std::invalid_argument(
                "CausalLM: tokenizer_cache_seconds must be finite and >= 0");
        json file_signature = json::array();
        for (const auto &entry : files)
            file_signature.push_back(
                {entry.first.string(), entry.second.bytes,
                 std::filesystem::file_size(entry.second.path), entry.second.checksum,
                 std::filesystem::last_write_time(entry.second.path).time_since_epoch().count()});
        auto tokenizer_identity = [](const Tokenizer &value) {
            auto serialized = value.to_json();
            serialized.erase("maxVocab");
            return sha256(serialized.dump());
        };
        const auto source_tokenizer_identity = tokenizer_identity(tokenizer);
        json cache_context = {{"version", 2},
                              {"index", document},
                              {"files", file_signature},
                              {"capacity", requested_vocab_capacity},
                              {"merges", bpe_merges},
                              {"seq_len", cfg_.seq_len}};
        const auto ready_identity = sha256(cache_context.dump());
        cache_context["corpus"] = sha256(corpus);
        const auto cache_identity = sha256(cache_context.dump());
        json cached_state;
        std::string cache_reason;
        size_t resume_file = 0, bpe_completed = 0, distinct_tokens = 0;
        uintmax_t resume_offset = 0;
        std::string cache_phase = "scan";
        bool cache_restored = cache.load(cache_identity, cached_state, full_counts, cache_reason,
                                         needs_bpe_update ? std::string{} : ready_identity);
        if (cache_restored && !((cached_state.value("input_tokenizer_hash", std::string{}) ==
                                     source_tokenizer_identity &&
                                 cached_state.value("fit_bpe", false) == needs_bpe_update) ||
                                (cached_state.value("phase", std::string{}) == "ready" &&
                                 cached_state.value("result_tokenizer_hash", std::string{}) ==
                                     source_tokenizer_identity))) {
            cache_restored = false;
            cache_reason = "source tokenizer changed";
            cached_state = nullptr;
            full_counts.clear();
        }
        bool reuse_loaded_without_scan = false;
        if (cache_restored) {
            resume_file = cached_state.at("file").get<size_t>();
            resume_offset = cached_state.at("offset").get<uintmax_t>();
            bpe_completed = cached_state.at("bpe_completed").get<size_t>();
            cache_phase = cached_state.at("phase").get<std::string>();
            distinct_tokens = cached_state.value("distinct_tokens", size_t{0});
            reuse_loaded_without_scan =
                loaded_tokenizer && !needs_bpe_update && !cached_state.value("scan_verified", true);
            if (resume_file > files.size() ||
                bpe_completed > static_cast<size_t>(std::max(0, bpe_merges)) ||
                (cache_phase != "scan" && cache_phase != "bpe" && cache_phase != "ready") ||
                (cache_phase != "scan" && (resume_file != files.size() || resume_offset)))
                throw std::runtime_error("CausalLM: inconsistent tokenizer preparation cursor");
            tokenizer.from_json(cached_state.at("tokenizer"));
            modelConfig["tokenizer_cache_resumed"] = true;
            std::cout << "[causal_lm] tokenizer tampon repris: phase=" << cache_phase
                      << " documents=" << resume_file << " offset=" << resume_offset
                      << " BPE=" << bpe_completed << " " << cache_path << std::endl;
        } else {
            modelConfig["tokenizer_cache_resumed"] = false;
            if (loaded_tokenizer && !needs_bpe_update && !append_vocab) {
                // A preparation cache is optional for an already saved tokenizer.
                // Never rebuild it merely because its old cache was overwritten,
                // removed, or describes different bootstrap text/parameters.
                reuse_loaded_without_scan = true;
                resume_file = files.size();
                cache_phase = "ready";
                std::cout
                    << "[causal_lm] tokenizer existant réutilisé sans nouvelle étude BPE ni scan de vocabulaire"
                    << std::endl;
            } else if (!cache_reason.empty())
                std::cerr << "[causal_lm] tokenizer tampon ignoré: " << cache_reason << std::endl;
        }
        modelConfig["tokenizer_scan_skipped"] = reuse_loaded_without_scan;
        modelConfig["tokenizer_cache_file"] = cache_path;
        std::unique_ptr<TokenizerCountsSpool> counts_spool;
        if (cache.enabled() && needs_bpe_update && cache_phase != "ready") {
            counts_spool = std::make_unique<TokenizerCountsSpool>(
                cache_path + ".counts",
                cache_restored ? cached_state.at("journal_bytes").get<uint64_t>() : 0);
            std::cout
                << "[causal_lm] tokenizer: comptages déchargés sur disque; blocs terminés libérés de la RAM"
                << std::endl;
        }
        auto last_checkpoint = std::chrono::steady_clock::now();
        auto checkpoint = [&](size_t file, uintmax_t offset, const std::string &phase,
                              size_t merges, bool force) {
            if (!cache.enabled())
                return;
            const auto now = std::chrono::steady_clock::now();
            if (!force &&
                std::chrono::duration<double>(now - last_checkpoint).count() < cache_seconds)
                return;
            if (counts_spool)
                counts_spool->sync();
            cache.save({{"identity", cache_identity},
                        {"file", file},
                        {"offset", offset},
                        {"ready_identity", ready_identity},
                        {"phase", phase},
                        {"bpe_completed", merges},
                        {"fit_bpe", needs_bpe_update},
                        {"journal_bytes", counts_spool ? counts_spool->position() : 0},
                        {"distinct_tokens", distinct_tokens},
                        {"scan_verified", !reuse_loaded_without_scan},
                        {"input_tokenizer_hash", source_tokenizer_identity},
                        {"result_tokenizer_hash",
                         phase == "ready" ? tokenizer_identity(tokenizer) : std::string{}}},
                       tokenizer, {});
            last_checkpoint = std::chrono::steady_clock::now();
            std::cout << "[causal_lm] tokenizer tampon sauvegardé: phase=" << phase
                      << " documents=" << file << " offset=" << offset << " BPE=" << merges
                      << std::endl;
        };
        if (cached_state.is_null() && cache_phase == "scan")
            checkpoint(0, 0, "scan", 0, true);
        TokenizerScanProgress progress(total_bytes, files.size());
        size_t file_index = 0;
        uintmax_t processed_bytes = 0;
        size_t queued_input_bytes = 0;
        auto collect = [&] {
            auto result = jobs.front().get();
            jobs.pop_front();
            queued_input_bytes -= result.bytes;
            if (needs_bpe_update) {
                if (counts_spool)
                    counts_spool->append(result.counts);
                else
                    for (const auto &entry : result.counts)
                        full_counts[entry.first] += entry.second;
            } else
                tokenizer.appendNormalizedTokens(result.words);
            processed_bytes += result.bytes;
            progress.update(processed_bytes, file_index - 1);
            checkpoint(file_index - 1, processed_bytes - read_bytes, "scan", 0, false);
        };
        for (const auto &entry : files) {
            const auto &file = entry.second;
            const auto stamp = std::filesystem::last_write_time(file.path);
            ++file_index;
            if (!reuse_loaded_without_scan)
                std::cout << "[causal_lm] tokenizer dataset scan " << file_index << "/"
                          << files.size() << " " << file.path.string()
                          << (file_index <= resume_file ? " [tampon]" : "") << std::endl;
            if (file_index <= resume_file) {
                read_bytes += file.bytes;
                processed_bytes += file.bytes;
                // Only a matching durable scan proves file integrity. Reusing
                // a tokenizer alone leaves normal dataset verification enabled.
                if (indexed_corpus_ && cache_restored && !reuse_loaded_without_scan)
                    indexed_corpus_->verified[file.path.string()] = stamp;
                progress.update(processed_bytes, file_index);
                continue;
            }
            const uintmax_t skip = file_index == resume_file + 1 ? resume_offset : 0;
            if (skip > file.bytes)
                throw std::runtime_error("CausalLM: tokenizer resume offset exceeds document");
            std::ifstream input(file.path, std::ios::binary);
            if (!input)
                throw std::runtime_error("CausalLM: cannot open tokenizer document: " +
                                         file.path.string());
            SHA256 hash;
            hash.init();
            std::array<char, TokenizerMemoryBudget::scan_block_bytes> buffer;
            std::string pending;
            uintmax_t bytes = 0;
            // Rehash the prefix for full-file integrity, without tokenizing or
            // counting it again. Snapshots always end on a complete text chunk.
            while (bytes < skip) {
                const auto wanted =
                    static_cast<std::streamsize>(std::min<uintmax_t>(buffer.size(), skip - bytes));
                input.read(buffer.data(), wanted);
                if (input.gcount() != wanted)
                    throw std::runtime_error("CausalLM: truncated tokenizer resume prefix");
                hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                            static_cast<unsigned>(wanted));
                bytes += wanted;
            }
            processed_bytes += skip;
            auto feed = [&](bool final) {
                const auto boundary = final ? pending.size() : pending.find_last_of(" \t\r\n");
                if (boundary == std::string::npos) {
                    if (pending.size() > 16 * 1024 * 1024)
                        throw std::runtime_error(
                            "CausalLM: token exceeds bounded dataset vocabulary buffer");
                    return;
                }
                const auto count = final ? boundary : boundary + 1;
                if (!count)
                    return;
                const size_t max_jobs =
                    std::min(TokenizerMemoryBudget::max_scan_jobs, scan_threads * 2);
                while (!jobs.empty() &&
                       (jobs.size() >= max_jobs ||
                        queued_input_bytes + count > TokenizerMemoryBudget::max_scan_input_bytes))
                    collect();
                if (!workers)
                    workers = std::make_unique<TokenizerScanWorkers>(tokenizer, needs_bpe_update,
                                                                     scan_threads);
                jobs.push_back(workers->submit(pending.substr(0, count)));
                queued_input_bytes += count;
                pending.erase(0, count);
                if (jobs.size() >= max_jobs ||
                    queued_input_bytes >= TokenizerMemoryBudget::max_scan_input_bytes)
                    collect();
            };
            while (input) {
                input.read(buffer.data(), buffer.size());
                const auto count = input.gcount();
                if (!count)
                    break;
                hash.update(reinterpret_cast<const unsigned char *>(buffer.data()),
                            static_cast<unsigned>(count));
                bytes += static_cast<uintmax_t>(count);
                pending.append(buffer.data(), static_cast<size_t>(count));
                feed(false);
            }
            if (!input.eof())
                throw std::runtime_error("CausalLM: tokenizer document read failed");
            feed(true);
            while (!jobs.empty())
                collect();
            unsigned char digest[SHA256::DIGEST_SIZE];
            hash.final(digest);
            std::ostringstream hex;
            hex << std::hex << std::setfill('0');
            for (auto value : digest)
                hex << std::setw(2) << unsigned(value);
            if (bytes != file.bytes || hex.str() != file.checksum ||
                std::filesystem::last_write_time(file.path) != stamp)
                throw std::runtime_error("CausalLM: tokenizer document checksum/size changed: " +
                                         file.path.string());
            read_bytes += bytes;
            if (indexed_corpus_)
                indexed_corpus_->verified[file.path.string()] = stamp;
            checkpoint(file_index, 0, "scan", 0, file_index == files.size());
        }
        std::ifstream current_index(tokenizer_scan_index_);
        json current_document;
        current_index >> current_document;
        if (current_document != document)
            throw std::runtime_error("CausalLM: dataset index changed during tokenizer scan");
        progress.finish();
        workers.reset(); // Join workers and destroy their tokenizer snapshot before BPE.
        jobs.clear();
        TokenizerMemoryBudget::releaseUnusedHeap();
        std::cout << "[causal_lm] tokenizer: workers du scan libérés avant BPE" << std::endl;
        if (!reuse_loaded_without_scan)
            std::cout
                << "[causal_lm] tokenizer: découverte complète vérifiée avant étude BPE / entraînement"
                << std::endl;
        if (needs_bpe_update && cache_phase != "ready") {
            // Count derived prompts too, but only after all indexed documents have
            // been counted and verified. No sampled-only BPE for indexed datasets.
            if (cache_phase == "scan")
                for (const auto &text : decorated_prompts) {
                    if (counts_spool) {
                        Tokenizer::BPECounts counts;
                        tokenizer.countBPEText(text, counts);
                        counts_spool->append(counts);
                    } else
                        tokenizer.countBPEText(text, full_counts);
                }
            int bpe_threads = modelConfig.value("bpe_threads", static_cast<int>(scan_threads));
            if (bpe_threads < 0 || bpe_threads > 64)
                throw std::invalid_argument("BPE threads must be 0 (auto) or 1..64");
            bpe_threads = static_cast<int>(TokenizerMemoryBudget::workers(
                bpe_threads ? size_t(bpe_threads)
                            : std::max<size_t>(1, std::thread::hardware_concurrency())));
            checkpoint(files.size(), 0, "bpe", bpe_completed, true);
            if (counts_spool) {
                std::cout
                    << "[causal_lm] tokenizer: BPE sur disque; reprise réduction/préparation/indexation/fusions ; validations groupées à ~1 s / 64 blocs"
                    << std::endl;
                // The disk learner owns its intermediate tokenizer/cursors in one
                // transaction. Keep the parent at its starting BPE snapshot until
                // done, so a crash cannot pair a newer tokenizer with older words.
                const auto initial_merge_count = tokenizer.getBPEMergeCount();
                distinct_tokens = tokenizer.learnBPEFromSpool(
                    *counts_spool, cache_path + ".bpe.sqlite", cache_identity,
                    bpe_merges - static_cast<int>(bpe_completed), bpe_threads);
                checkpoint(files.size(), 0, "ready",
                           bpe_completed + tokenizer.getBPEMergeCount() - initial_merge_count,
                           true);
            } else {
                distinct_tokens = full_counts.size();
                tokenizer.learnBPEFromCounts(
                    full_counts, bpe_merges - static_cast<int>(bpe_completed), true, bpe_threads,
                    [&](size_t learned, bool complete) {
                        if (!learned && !complete) {
                            full_counts.clear();
                            full_counts.rehash(0);
                        }
                        checkpoint(files.size(), 0, complete ? "ready" : "bpe",
                                   bpe_completed + learned, complete);
                    });
            }
            modelConfig["tokenizer_bpe_threads"] = bpe_threads;
            modelConfig["tokenizer_bpe_scope"] = "all_profiles_all_splits";
            modelConfig["tokenizer_bpe_distinct_tokens"] = distinct_tokens;
            if (counts_spool)
                counts_spool->discard();
        }
        if (!needs_bpe_update)
            checkpoint(files.size(), 0, "ready", 0, true);
        if (needs_bpe_update && cache_phase == "ready") {
            modelConfig["tokenizer_bpe_threads"] = TokenizerMemoryBudget::workers(size_t(
                std::max(1, modelConfig.value("bpe_threads", static_cast<int>(scan_threads)))));
            modelConfig["tokenizer_bpe_scope"] = "all_profiles_all_splits";
            modelConfig["tokenizer_bpe_distinct_tokens"] =
                cached_state.value("distinct_tokens", size_t{0});
        }
        if (cache.enabled() && needs_bpe_update) {
            // Ready is durable before removing any intermediate state. This also
            // cleans a previous run killed immediately after its ready commit.
            std::error_code ec;
            for (const auto &suffix :
                 {".counts", ".counts.merge0", ".counts.merge1", ".counts.reduction",
                  ".counts.reduction.tmp", ".counts.reduction.lock", ".bpe.sqlite",
                  ".bpe.sqlite-wal", ".bpe.sqlite-shm"})
                std::filesystem::remove(cache_path + suffix, ec);
        }
        vocab_capacity = tokenizer.getMaxVocab();
        modelConfig["tokenizer_scan_scope"] =
            reuse_loaded_without_scan ? "existing_tokenizer" : "all_profiles_all_splits";
        modelConfig["tokenizer_scan_documents"] = files.size();
        modelConfig["tokenizer_scan_bytes"] = reuse_loaded_without_scan ? 0 : read_bytes;
        modelConfig["dataset_previous_vocab_size"] = loaded_vocab_size;
        modelConfig["tokenizer_appended_tokens"] =
            loaded_tokenizer ? tokenizer.getVocabSize() - loaded_vocab_size : 0;
        modelConfig["dataset_append_only_vocab"] =
            loaded_tokenizer && tokenizer.getVocabSize() > loaded_vocab_size;
    }
    if (strict_resume && !append_controls && tokenizer.getVocabSize() != loaded_vocab_size) {
        throw std::runtime_error(
            "CausalLMModel: tokenizer vocabulary changed while preparing a resumed run");
    }
    tokenizer.setMaxSequenceLength(cfg_.seq_len);

    training_tokens_.clear();
    training_target_mask_.clear();
    training_spans_.clear();
    std::vector<std::pair<size_t, size_t>> training_boundaries;
    validation_sequences_.clear();
    const int bos_id = tokenizer.getBosId();
    const int eos_id = tokenizer.getEosId();
    const int unk_id = tokenizer.getUnkId();
    auto encode_content = [&](const std::string &text) {
        std::vector<int> ids = tokenizeCorpusContent(text);
        for (int id : ids) {
            if (id == unk_id && !indexed_corpus_) {
                throw std::runtime_error(
                    "CausalLMModel: tokenizer BPE left <UNK> in the prepared corpus; "
                    "increase vocab_size or add the missing character coverage");
            }
        }
        return ids;
    };
    auto append_training_segment = [&](const std::vector<int> &ids, bool target) {
        appendTokenSequence(training_tokens_, training_target_mask_, ids, target);
    };
    size_t training_sample_count = 0;
    size_t heldout_sample_count = 0;
    bool token_split_used = false;

    if (samples.empty()) {
        // A plain-text corpus has no dialogue/sample boundaries. Reserve its
        // final token span, retaining the preceding text as causal context.
        const std::vector<int> content = encode_content(trainingPlain(corpus, modelConfig));
        const bool split_tokens = validation_holdout && content.size() >= 2;
        size_t train_content_end = content.size();
        size_t validation_target_begin = 1;
        if (split_tokens) {
            size_t heldout = static_cast<size_t>(
                std::ceil(static_cast<double>(content.size()) * configured_holdout_fraction));
            heldout = std::clamp<size_t>(heldout, 1, content.size() - 1);
            train_content_end = content.size() - heldout;
            validation_target_begin = 1 + train_content_end;
        }

        std::vector<int> train_sequence;
        train_sequence.reserve(train_content_end + 2);
        train_sequence.push_back(bos_id);
        train_sequence.insert(train_sequence.end(), content.begin(),
                              content.begin() + static_cast<std::ptrdiff_t>(train_content_end));
        train_sequence.push_back(eos_id);
        training_tokens_.insert(training_tokens_.end(), train_sequence.begin(),
                                train_sequence.end());
        training_target_mask_.insert(training_target_mask_.end(), train_sequence.size(), 0u);
        for (size_t position = 1; position <= train_content_end; ++position)
            training_target_mask_[training_target_mask_.size() - train_sequence.size() + position] =
                1u;
        // When a token holdout is present, do not teach EOS immediately after
        // the training prefix: the real continuation belongs to validation.
        if (!split_tokens)
            training_target_mask_.back() = 1u;

        ValidationSequence validation;
        validation.tokens.reserve(content.size() + 2);
        validation.tokens.push_back(bos_id);
        validation.tokens.insert(validation.tokens.end(), content.begin(), content.end());
        validation.tokens.push_back(eos_id);
        validation.target_begin = validation_holdout ? validation_target_begin : 1;
        validation_sequences_.push_back(std::move(validation));
        training_boundaries.emplace_back(0, training_tokens_.size());
        training_sample_count = 1;
        token_split_used = split_tokens;
    } else {
        std::vector<uint8_t> is_validation(samples.size(), 0u);
        if (validation_holdout && samples.size() >= 2) {
            std::vector<size_t> indices(samples.size());
            std::iota(indices.begin(), indices.end(), 0);
            std::mt19937 split_rng(static_cast<uint32_t>(seed));
            std::shuffle(indices.begin(), indices.end(), split_rng);
            heldout_sample_count =
                configured_holdout_items > 0
                    ? static_cast<size_t>(configured_holdout_items)
                    : static_cast<size_t>(std::ceil(static_cast<double>(samples.size()) *
                                                    configured_holdout_fraction));
            heldout_sample_count = std::clamp<size_t>(heldout_sample_count, 1, samples.size() - 1);
            for (size_t index = 0; index < heldout_sample_count; ++index)
                is_validation[indices[index]] = 1u;
        }

        for (size_t index = 0; index < samples.size(); ++index) {
            const std::vector<int> prompt_ids = encode_content(decorated_prompts[index]);
            const std::vector<int> completion_ids =
                encode_content(trainingAnswer(samples[index].answer, modelConfig));
            std::vector<int> full_sequence;
            full_sequence.reserve(1 + prompt_ids.size() + completion_ids.size() + 1);
            full_sequence.push_back(bos_id);
            full_sequence.insert(full_sequence.end(), prompt_ids.begin(), prompt_ids.end());
            const size_t completion_begin = full_sequence.size();
            full_sequence.insert(full_sequence.end(), completion_ids.begin(), completion_ids.end());
            full_sequence.push_back(eos_id);

            bool partial_holdout = false;
            size_t train_completion_end = completion_ids.size();
            size_t validation_target_begin = completion_begin;
            if (validation_holdout && samples.size() == 1 && completion_ids.size() >= 2) {
                size_t heldout = static_cast<size_t>(std::ceil(
                    static_cast<double>(completion_ids.size()) * configured_holdout_fraction));
                heldout = std::clamp<size_t>(heldout, 1, completion_ids.size() - 1);
                train_completion_end = completion_ids.size() - heldout;
                validation_target_begin = completion_begin + train_completion_end;
                partial_holdout = true;
                token_split_used = true;
            }

            const bool include_validation =
                !validation_holdout || is_validation[index] || samples.size() == 1;
            if (include_validation) {
                ValidationSequence validation;
                validation.tokens = full_sequence;
                validation.target_begin =
                    validation_holdout ? validation_target_begin : completion_begin;
                validation_sequences_.push_back(std::move(validation));
            }

            if (is_validation[index])
                continue;

            const size_t sequence_start = training_tokens_.size();
            training_tokens_.push_back(bos_id);
            training_target_mask_.push_back(0u);
            append_training_segment(prompt_ids, false);
            if (partial_holdout) {
                std::vector<int> training_completion(
                    completion_ids.begin(),
                    completion_ids.begin() + static_cast<std::ptrdiff_t>(train_completion_end));
                append_training_segment(training_completion, true);
                training_tokens_.push_back(eos_id);
                training_target_mask_.push_back(0u);
            } else {
                append_training_segment(completion_ids, true);
                training_tokens_.push_back(eos_id);
                training_target_mask_.push_back(1u);
            }
            if (training_tokens_.size() <= sequence_start)
                throw std::logic_error("CausalLMModel: empty encoded training sample");
            training_boundaries.emplace_back(sequence_start, training_tokens_.size());
        }
        training_sample_count = samples.size() - heldout_sample_count;

        if (!validation_holdout) {
            // This explicit opt-out measures fit on the training dialogues.
            // Mark the source in checkpoint/UI metadata so it is not mistaken
            // for an independent holdout score.
            heldout_sample_count = 0;
        } else if (samples.size() == 1 && !token_split_used) {
            // A one-token answer cannot be split without leaving no supervised
            // continuation in training; retain it and report train-set validation.
            validation_sequences_.front().target_begin =
                1 + encode_content(decorated_prompts.front()).size();
        }
        if (samples.size() == 1)
            training_sample_count = 1;
    }
    if (training_tokens_.size() <= static_cast<size_t>(cfg_.seq_len)) {
        throw std::invalid_argument(
            "CausalLMModel: corpus must contain more tokens than seq_len after BPE");
    }
    rebuildTrainingSpans(training_boundaries);
    if (training_spans_.empty()) {
        throw std::invalid_argument("CausalLMModel: corpus produced no target tokens");
    }

    const int effective_vocab = static_cast<int>(tokenizer.getVocabSize());
    if (effective_vocab < 2 || static_cast<size_t>(effective_vocab) > vocab_capacity) {
        throw std::runtime_error("CausalLMModel: prepared tokenizer vocabulary is invalid");
    }
    const json previous_config = modelConfig;
    cfg_.vocab_size = effective_vocab;
    buildInto(*this, cfg_);
    for (auto it = previous_config.begin(); it != previous_config.end(); ++it) {
        if (!modelConfig.contains(it.key()))
            modelConfig[it.key()] = it.value();
    }
    modelConfig["vocab_size"] = effective_vocab;
    modelConfig["output_dim"] = cfg_.seq_len * effective_vocab;
    modelConfig["tokenizer_capacity"] = vocab_capacity;
    modelConfig["tokenizer_bpe_merges"] = tokenizer.getBPEMergeCount();
    modelConfig["tokenizer_reused"] =
        loaded_tokenizer && !needs_bpe_update &&
        (append_controls || tokenizer.getVocabSize() == loaded_vocab_size);
    modelConfig["tokenizer_bpe_updated"] = needs_bpe_update;
    modelConfig["tokenizer_updated"] = !loaded_tokenizer || needs_bpe_update ||
                                       tokenizer.getVocabSize() != loaded_vocab_size ||
                                       control_tokens_updated;
    const size_t validation_target_tokens =
        std::accumulate(validation_sequences_.begin(), validation_sequences_.end(), size_t{0},
                        [](size_t total, const ValidationSequence &sequence) {
                            return total + (sequence.target_begin < sequence.tokens.size()
                                                ? sequence.tokens.size() - sequence.target_begin
                                                : 0);
                        });
    modelConfig["dataset_samples"] = samples.empty() ? 1 : samples.size();
    modelConfig["training_samples"] = training_sample_count;
    modelConfig["training_tokens"] = training_tokens_.size();
    modelConfig["validation_samples"] = validation_sequences_.size();
    modelConfig["validation_tokens"] = validation_target_tokens;
    const bool has_independent_holdout =
        validation_holdout &&
        (samples.empty() ? token_split_used : (samples.size() >= 2 || token_split_used));
    modelConfig["validation_holdout"] = has_independent_holdout;
    modelConfig["validation_source"] =
        has_independent_holdout ? (samples.size() == 1 ? "token_holdout" : "holdout") : "training";
    modelConfig["validation_holdout_fraction"] = configured_holdout_fraction;
    modelConfig["validation_holdout_items"] = configured_holdout_items;
    if (!tokenizer_path.empty())
        modelConfig["tokenizer_path"] = tokenizer_path;
    setHasTokenizer(true);
    training_rng_.seed(static_cast<uint32_t>(seed));
    training_corpus_prepared_ = true;

    if (persist_tokenizer && modelConfig.value("tokenizer_updated", false))
        savePreparedTokenizer(tokenizer_path);
}

void CausalLMModel::setExternalValidationCorpus(const std::string &corpus, bool dialogue,
                                                size_t max_items) {
    if (!training_corpus_prepared_ || corpus.empty() || max_items == 0)
        throw std::invalid_argument(
            "CausalLMModel: external validation requires a prepared training corpus and nonempty validation data");
    std::vector<ValidationSequence> sequences;
    auto append = [&](const std::string &text) {
        if (sequences.size() >= max_items || trimText(text).empty())
            return;
        ValidationSequence sequence;
        sequence.tokens.push_back(getTokenizer().getBosId());
        if (dialogue) {
            size_t position = std::string::npos;
            const auto marker = trainingMarker(text, modelConfig, &position);
            if (position == std::string::npos ||
                trimText(text.substr(position + marker.size())).empty())
                throw std::runtime_error(
                    "CausalLMModel: invalid dialogue in indexed validation split");
            const auto prompt = tokenizeCorpusContent(
                formatTrainingPrompt(trimText(text.substr(0, position)) + "\n" + marker));
            sequence.tokens.insert(sequence.tokens.end(), prompt.begin(), prompt.end());
            sequence.target_begin = sequence.tokens.size();
            const auto answer = tokenizeCorpusContent(
                trainingAnswer(trimText(text.substr(position + marker.size())), modelConfig));
            sequence.tokens.insert(sequence.tokens.end(), answer.begin(), answer.end());
        } else {
            const auto tokens = tokenizeCorpusContent(trainingPlain(text, modelConfig));
            sequence.target_begin = 1;
            sequence.tokens.insert(sequence.tokens.end(), tokens.begin(), tokens.end());
        }
        sequence.tokens.push_back(getTokenizer().getEosId());
        sequences.push_back(std::move(sequence));
    };
    if (dialogue) {
        std::istringstream lines(corpus);
        std::string paragraph, line;
        while (std::getline(lines, line) && sequences.size() < max_items) {
            if (trimText(line).empty()) {
                append(paragraph);
                paragraph.clear();
            } else {
                if (!paragraph.empty())
                    paragraph += '\n';
                paragraph += line;
            }
        }
        append(paragraph);
    } else
        append(corpus);
    if (sequences.empty())
        throw std::runtime_error("CausalLMModel: indexed validation split has no usable samples");
    size_t targets = 0;
    for (const auto &sequence : sequences)
        targets += sequence.tokens.size() - sequence.target_begin;
    validation_sequences_ = std::move(sequences);
    modelConfig["validation_samples"] = validation_sequences_.size();
    modelConfig["validation_tokens"] = targets;
    modelConfig["validation_holdout"] = true;
    modelConfig["validation_source"] = "dataset_index";
    modelConfig["validation_holdout_fraction"] = 0.0;
    modelConfig["validation_holdout_items"] = validation_sequences_.size();
}

void CausalLMModel::savePreparedTokenizer(const std::string &tokenizer_path) {
    if (tokenizer_path.empty())
        return;
    const std::filesystem::path output_path(tokenizer_path);
    std::error_code error;
    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path(), error);
        if (error) {
            throw std::runtime_error("CausalLMModel: cannot create tokenizer directory: " +
                                     error.message());
        }
    }
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output)
        throw std::runtime_error("CausalLMModel: cannot write tokenizer: " + tokenizer_path);
    output << getTokenizer().to_json().dump(2) << '\n';
    if (!output)
        throw std::runtime_error("CausalLMModel: tokenizer write failed: " + tokenizer_path);
    modelConfig["tokenizer_path"] = tokenizer_path;
}

std::optional<Model::TrainStepResult> CausalLMModel::trainStep(const TrainStepRequest &request) {
    return trainStepImpl(request, true);
}

std::optional<Model::TrainStepResult>
CausalLMModel::trainStepImpl(const TrainStepRequest &request, bool collect_gradient_statistics) {
    const auto input_it = request.int_inputs.find("__input__");
    const auto target_it = request.int_inputs.find("target_ids");
    const auto mask_it = request.int_inputs.find("target_mask");
    if (input_it == request.int_inputs.end() || !input_it->second ||
        target_it == request.int_inputs.end() || !target_it->second ||
        mask_it == request.int_inputs.end() || !mask_it->second || !request.optimizer) {
        return std::nullopt;
    }
    const auto &input = *input_it->second;
    const auto &targets = *target_it->second;
    const auto &mask = *mask_it->second;
    const size_t seq_len = static_cast<size_t>(cfg_.seq_len);
    const size_t vocab_size = static_cast<size_t>(cfg_.vocab_size);
    if (input.size() != seq_len || targets.size() != seq_len || mask.size() != seq_len) {
        throw std::invalid_argument(
            "CausalLMModel::trainStep: input, target and mask must match seq_len");
    }
    size_t active = 0;
    for (size_t index = 0; index < seq_len; ++index) {
        if (mask[index])
            ++active;
        if (input[index] < 0 || static_cast<size_t>(input[index]) >= vocab_size ||
            targets[index] < 0 || static_cast<size_t>(targets[index]) >= vocab_size) {
            throw std::invalid_argument(
                "CausalLMModel::trainStep: token id outside model vocabulary");
        }
    }
    if (active == 0)
        throw std::invalid_argument("CausalLMModel::trainStep: sample has no target tokens");

    applyRuntimeConfiguration(request.optimizer);
    if (request.mode == TrainStepMode::Optimize)
        zeroGradients();
    // Keep supervision metadata in the pending named inputs so the Viz tap can
    // report predictions only for the positions that contribute to this loss.
    // The graph itself consumes only __input__; the extra tensors are telemetry.
    const std::unordered_map<std::string, std::vector<int>> int_inputs = {
        {"__input__", input}, {"target_ids", targets}, {"target_mask", mask}};
    const auto &logits = forwardPassNamedView({}, int_inputs, true);
    if (logits.size() != seq_len * vocab_size) {
        throw std::runtime_error("CausalLMModel::trainStep: output logits have an invalid shape");
    }

    double top_two_margin_sum = 0.0;
    size_t correct_next_tokens = 0;
    for (size_t position = 0; position < seq_len; ++position) {
        if (!mask[position])
            continue;
        const size_t offset = position * vocab_size;
        float maximum = -std::numeric_limits<float>::infinity();
        float second_maximum = -std::numeric_limits<float>::infinity();
        size_t top_token = 0;
        for (size_t token = 0; token < vocab_size; ++token) {
            const float value = logits[offset + token];
            if (value > maximum) {
                second_maximum = maximum;
                maximum = value;
                top_token = token;
            } else if (value > second_maximum) {
                second_maximum = value;
            }
        }
        if (top_token == static_cast<size_t>(targets[position]))
            ++correct_next_tokens;
        top_two_margin_sum += static_cast<double>(maximum) - second_maximum;
    }
    auto reconstruction = causalCrossEntropy(logits, targets, mask, cfg_.seq_len, cfg_.vocab_size);
    auto &gradient = reconstruction.grad;
    if (request.grad_scale != 1.0f) {
        for (float &value : gradient)
            value *= request.grad_scale;
    }
    backwardPass(gradient);

    TrainStepResult result;
    result.loss = static_cast<float>(reconstruction.loss);
    result.metrics["cross_entropy"] = result.loss;
    result.metrics["perplexity"] = static_cast<float>(std::exp(std::min(result.loss, 20.0f)));
    result.metrics["active_tokens"] = static_cast<float>(active);
    result.metrics["correct_next_tokens"] = static_cast<float>(correct_next_tokens);
    result.metrics["next_token_accuracy_pct"] = static_cast<float>(
        100.0 * static_cast<double>(correct_next_tokens) / static_cast<double>(active));
    result.metrics["mean_top1_top2_logit_margin"] =
        static_cast<float>(top_two_margin_sum / static_cast<double>(active));
    if (collect_gradient_statistics) {
        double norm_squared = 0.0;
        for (const auto &layer : getLayers()) {
            for (float value : layer.grad_weights) {
                if (!std::isfinite(value))
                    throw std::runtime_error("CausalLMModel: non-finite gradient");
                norm_squared += static_cast<double>(value) * value;
                result.grad_max_abs = std::max(result.grad_max_abs, std::abs(value));
            }
            for (float value : layer.grad_bias) {
                if (!std::isfinite(value))
                    throw std::runtime_error("CausalLMModel: non-finite gradient");
                norm_squared += static_cast<double>(value) * value;
                result.grad_max_abs = std::max(result.grad_max_abs, std::abs(value));
            }
        }
        result.grad_norm = static_cast<float>(std::sqrt(norm_squared));
    }
    if (request.mode == TrainStepMode::Optimize) {
        if (!std::isfinite(request.learning_rate) || request.learning_rate <= 0.0f) {
            throw std::invalid_argument(
                "CausalLMModel::trainStep: learning rate must be positive and finite");
        }
        optimizerStep(*request.optimizer, request.learning_rate);
    }
    return result;
}

CausalLMModel::ValidationResult CausalLMModel::evaluateValidation(size_t max_items) {
    if (validation_sequences_.empty())
        throw std::logic_error("CausalLMModel: validation set is empty");
    if (cfg_.seq_len < 2 || cfg_.vocab_size < 2)
        throw std::logic_error("CausalLMModel: invalid dimensions for validation");

    struct ValidationScope {
        bool &flag;
        bool previous;
        explicit ValidationScope(bool &value) : flag(value), previous(value) { flag = true; }
        ~ValidationScope() { flag = previous; }
    } validation_scope(validating_);
    ValidationResult result;
    const size_t sequence_length = static_cast<size_t>(cfg_.seq_len);
    const size_t vocab_size = static_cast<size_t>(cfg_.vocab_size);
    const size_t selected_items = max_items == 0
                                      ? validation_sequences_.size()
                                      : std::min(max_items, validation_sequences_.size());
    const size_t stride = std::max<size_t>(1, sequence_length / 2);
    const size_t context_tokens = sequence_length - stride;
    const int padding_id = getTokenizer().getPadId();
    double loss_sum = 0.0;
    size_t correct_tokens = 0;

    for (size_t item = 0; item < selected_items; ++item) {
        const ValidationSequence &sequence = validation_sequences_[item];
        if (sequence.tokens.size() < 2 || sequence.target_begin == 0 ||
            sequence.target_begin >= sequence.tokens.size())
            continue;

        ++result.items;
        size_t chunk_begin = sequence.target_begin;
        while (chunk_begin < sequence.tokens.size()) {
            const size_t chunk_end = std::min(sequence.tokens.size(), chunk_begin + stride);
            const size_t first_input =
                chunk_begin > context_tokens + 1 ? chunk_begin - context_tokens - 1 : 0;
            std::vector<int> input(sequence_length, padding_id);
            std::vector<int> targets(sequence_length, padding_id);
            std::vector<int> mask(sequence_length, 0);
            for (size_t position = 0; position < sequence_length; ++position) {
                const size_t input_position = first_input + position;
                if (input_position >= sequence.tokens.size())
                    continue;
                input[position] = sequence.tokens[input_position];
                const size_t target_position = input_position + 1;
                if (target_position >= sequence.tokens.size())
                    continue;
                targets[position] = sequence.tokens[target_position];
                if (target_position >= chunk_begin && target_position < chunk_end)
                    mask[position] = 1;
            }

            const std::unordered_map<std::string, std::vector<int>> inputs = {{"__input__", input}};
            const std::vector<float> &logits = forwardPassNamedView({}, inputs, false);
            if (logits.size() != sequence_length * vocab_size)
                throw std::runtime_error(
                    "CausalLMModel validation: output logits have an invalid shape");

            const size_t active_before_chunk = result.active_tokens;
            for (size_t position = 0; position < sequence_length; ++position) {
                if (!mask[position])
                    continue;
                const int target_id = targets[position];
                if (target_id < 0 || static_cast<size_t>(target_id) >= vocab_size)
                    throw std::runtime_error(
                        "CausalLMModel validation: target id outside model vocabulary");
                const size_t offset = position * vocab_size;
                float maximum = -std::numeric_limits<float>::infinity();
                size_t top_token = 0;
                for (size_t token = 0; token < vocab_size; ++token) {
                    const float value = logits[offset + token];
                    if (!std::isfinite(value))
                        throw std::runtime_error("CausalLMModel validation: non-finite logit");
                    if (value > maximum) {
                        maximum = value;
                        top_token = token;
                    }
                }
                if (top_token == static_cast<size_t>(target_id))
                    ++correct_tokens;
                ++result.active_tokens;
            }
            const size_t active_in_chunk = result.active_tokens - active_before_chunk;
            if (active_in_chunk > 0) {
                const auto reconstruction =
                    causalCrossEntropy(logits, targets, mask, cfg_.seq_len, cfg_.vocab_size);
                // Runtime CE is a mean. Weight chunks by their supervised token
                // count so short final chunks do not bias validation metrics.
                loss_sum += reconstruction.loss * static_cast<double>(active_in_chunk);
            }
            chunk_begin = chunk_end;
        }
    }

    if (result.active_tokens == 0 || result.items == 0)
        throw std::runtime_error("CausalLMModel: validation set contains no target tokens");
    result.cross_entropy = loss_sum / static_cast<double>(result.active_tokens);
    result.perplexity = std::exp(std::min(result.cross_entropy, 20.0));
    result.next_token_accuracy_pct =
        100.0 * static_cast<double>(correct_tokens) / static_cast<double>(result.active_tokens);
    json report = {
        {"source", modelConfig.value("validation_source", std::string("unknown"))},
        {"cross_entropy", result.cross_entropy},
        {"perplexity", result.perplexity},
        {"next_token_accuracy_pct", result.next_token_accuracy_pct},
        {"probes", json::array()},
        {"generations", json::array()},
        {"probe_scoring", "mean_answer_token_log_likelihood"},
        {"version", 2},
        {"items", result.items},
        {"active_tokens", result.active_tokens},
        {"sampling", modelConfig.value("validation_sampling", std::string("prefix"))},
        {"sample_cursors", modelConfig.value("validation_sample_cursors", json::array())}};
    std::ostringstream summary;
    summary << "CE validation : " << result.cross_entropy << " | perplexité : " << result.perplexity
            << " | top-1 : " << result.next_token_accuracy_pct << "%\n";
    summary << "Source : " << report["source"].get<std::string>()
            << " (indépendance et doublons du corpus à contrôler).\n";
    const Mimir::CausalValidationReward::Weights reward_weights{
        modelConfig.value("validation_reward_correct", 1.0),
        modelConfig.value("validation_penalty_incorrect", 1.0),
        modelConfig.value("validation_penalty_repetition", 1.0),
        modelConfig.value("validation_penalty_empty", 1.0)};
    Mimir::CausalValidationReward rewards(reward_weights);
    // Fixed candidate completions work before instruction tuning. Scores are
    // mean answer-token log likelihoods, never letter-token or prompt losses.
    std::map<std::string, std::pair<size_t, size_t>> categories;
    size_t skipped = 0;
    const auto probe_tokens = [&](const std::string &text) {
        return removeBoundaryTokens(getTokenizer().tokenizeBPE(text), getTokenizer().getBosId(),
                                    getTokenizer().getEosId());
    };
    std::map<std::string, double> chance_sums;
    const auto probes = modelConfig.value("validation_probes_enabled", true)
                            ? modelConfig.value("validation_probes", json::array())
                            : json::array();
    if (!probes.is_array())
        throw std::invalid_argument("validation_probes must be an array");
    for (const auto &probe : probes) {
        const auto category = probe.at("category").get<std::string>();
        if (category != "knowledge" && category != "reformulation" && category != "concept" &&
            category != "generalization" && category != "memorization")
            throw std::invalid_argument("invalid validation probe category: " + category);
        const auto prompt = probe_tokens(probe.at("prompt").get<std::string>());
        const auto choices = probe.at("choices").get<std::vector<std::string>>();
        const int expected = probe.at("answer").get<int>();
        if (choices.size() < 2 || expected < 0 || size_t(expected) >= choices.size())
            throw std::invalid_argument(
                "validation probe requires >=2 choices and a zero-based answer");
        std::vector<double> scores;
        bool usable = !prompt.empty();
        for (const auto &choice : choices) {
            auto answer = probe_tokens(choice);
            std::vector<int> ids{getTokenizer().getBosId()};
            ids.insert(ids.end(), prompt.begin(), prompt.end());
            const size_t answer_begin = ids.size();
            ids.insert(ids.end(), answer.begin(), answer.end());
            if (answer.empty() || ids.size() - 1 > sequence_length ||
                std::find(ids.begin(), ids.end(), getTokenizer().getUnkId()) != ids.end()) {
                usable = false;
                break;
            }
            std::vector<int> input(ids.begin(), ids.end() - 1);
            input.resize(sequence_length, padding_id);
            const auto &logits = forwardPassNamedView({}, {{"__input__", input}}, false);
            if (logits.size() != sequence_length * vocab_size)
                throw std::runtime_error("invalid probe logits shape");
            double score = 0.;
            for (size_t position = answer_begin; position < ids.size(); ++position) {
                const size_t offset = (position - 1) * vocab_size;
                const auto first = logits.begin() + offset;
                const float maximum = *std::max_element(first, first + vocab_size);
                double sum = 0.;
                for (size_t token = 0; token < vocab_size; ++token)
                    sum += std::exp(double(logits[offset + token] - maximum));
                score += double(logits[offset + size_t(ids[position])]) - maximum - std::log(sum);
            }
            score /= double(answer.size());
            if (!std::isfinite(score))
                throw std::runtime_error("non-finite validation probe score");
            scores.push_back(score);
        }
        json row = {{"id", probe.at("id")},
                    {"category", category},
                    {"expected", expected},
                    {"prompt", probe.at("prompt")},
                    {"choices", choices}};
        if (!usable) {
            ++skipped;
            row["status"] = "skipped_window_or_unknown_tokens";
            rewards.recordIgnored();
            row["reward"] = 0.;
            row["penalty"] = 0.;
            row["net_reward"] = 0.;
        } else {
            const size_t predicted =
                std::max_element(scores.begin(), scores.end()) - scores.begin();
            const bool correct = predicted == size_t(expected);
            rewards.recordProbe(correct);
            row["reward"] = correct ? reward_weights.correct : 0.;
            row["penalty"] = correct ? 0. : reward_weights.incorrect;
            row["net_reward"] = correct ? reward_weights.correct : -reward_weights.incorrect;
            auto &counts = categories[category];
            ++counts.second;
            counts.first += correct;
            chance_sums[category] += 100.0 / double(choices.size());
            row["status"] = "scored";
            row["predicted"] = predicted;
            row["correct"] = correct;
            row["mean_log_likelihoods"] = scores;
        }
        report["probes"].push_back(std::move(row));
    }
    const std::map<std::string, std::string> category_names = {
        {"knowledge", "Connaissances"},
        {"reformulation", "Reformulations"},
        {"concept", "Concepts (contexte fourni)"},
        {"generalization", "Transfert (contexte fourni)"},
        {"memorization", "Mémorisation"}};
    for (const auto &[category, counts] : categories) {
        const float accuracy = 100.f * float(counts.first) / float(counts.second);
        result.learning_metrics["validation_probe_" + category + "_accuracy_pct"] = accuracy;
        result.learning_metrics["validation_probe_" + category + "_items"] = float(counts.second);
        result.learning_metrics["validation_probe_" + category + "_chance_pct"] =
            float(chance_sums[category] / counts.second);
        summary << category_names.at(category) << " : " << counts.first << "/" << counts.second
                << " (" << accuracy << "%, hasard " << chance_sums[category] / counts.second
                << "%)\n";
    }
    result.learning_metrics["validation_probe_skipped_items"] = float(skipped);
    report["probe_skipped_items"] = skipped;
    if (probes.empty())
        summary << "Batterie de connaissances/concepts désactivée ou absente.\n";
    summary
        << "Tests ignorés (fenêtre/vocabulaire) : " << skipped << "\n"
        << "Scores sur cette batterie uniquement ; adapter les faits au corpus.\n"
        << "Concept/transfert avec contexte fourni ; ce ne sont pas des preuves de connaissances mémorisées.\n";
    size_t repeated_bigrams = 0, bigrams = 0, prefix_matches = 0, reference_tokens = 0;
    if (modelConfig.value("validation_generate_preview", true)) {
        const size_t previews =
            std::min(selected_items, static_cast<size_t>(std::clamp(
                                         modelConfig.value("validation_preview_items", 2), 0, 8)));
        for (size_t item = 0; item < previews; ++item) {
            const auto &source = validation_sequences_[item];
            if (!source.target_begin || source.target_begin >= source.tokens.size())
                continue;
            // Raw documents previously generated from BOS alone. Supply a fixed
            // prefix, leaving a nonempty reference to compare at every validation.
            const size_t split =
                source.target_begin == 1
                    ? std::min(source.tokens.size() - 1,
                               std::max<size_t>(
                                   1, std::min(sequence_length / 2, source.tokens.size() / 2)))
                    : source.target_begin;
            const size_t begin = split > sequence_length ? split - sequence_length : 0;
            std::vector<int> prompt(source.tokens.begin() + begin, source.tokens.begin() + split);
            GenerationOptions options;
            options.temperature = 0.0f;
            options.max_new_tokens =
                std::clamp(modelConfig.value("validation_preview_tokens", 48), 1, 256);
            std::vector<int> effective_prompt;
            options.token_trace = [&](bool input, const std::vector<int> &ids) {
                if (input)
                    effective_prompt = ids;
            };
            const auto output = generateFromTokenContext(prompt, options);
            std::vector<int> content;
            for (int id : output)
                if (!Mimir::isCausalControlToken(getTokenizer(), id))
                    content.push_back(id);
            const auto generation_assessment = rewards.recordGeneration(content);
            std::set<std::pair<int, int>> seen;
            for (size_t i = 1; i < output.size(); ++i) {
                ++bigrams;
                if (!seen.emplace(output[i - 1], output[i]).second)
                    ++repeated_bigrams;
            }
            const size_t comparable = std::min(output.size(), source.tokens.size() - split);
            size_t prefix = 0;
            while (prefix < comparable && output[prefix] == source.tokens[split + prefix])
                ++prefix;
            prefix_matches += prefix;
            reference_tokens += comparable;
            TextPreview preview;
            preview.validation = true;
            preview.prompt = getTokenizer().decode(effective_prompt);
            preview.generation = getTokenizer().decode(output);
            preview.reference = getTokenizer().decode(
                std::vector<int>(source.tokens.begin() + split, source.tokens.end()));
            preview.details =
                "Validation : génération autorégressive gloutonne, temperature=0, max_new_tokens=" +
                std::to_string(options.max_new_tokens) +
                (begin ? " ; contexte tronqué à la fenêtre du modèle" : "");
            report["generations"].push_back(
                {{"prompt", preview.prompt},
                 {"generation", preview.generation},
                 {"reference_prefix",
                  getTokenizer().decode(std::vector<int>(
                      source.tokens.begin() + split,
                      source.tokens.begin() +
                          std::min(source.tokens.size(), split + size_t(options.max_new_tokens))))},
                 {"reference_total_tokens", source.tokens.size() - split},
                 {"max_new_tokens", options.max_new_tokens},
                 {"temperature", 0},
                 {"reward_assessment", generation_assessment}});
            if (isVizTapsEnabled())
                text_previews_.push_back(std::move(preview));
        }
    }
    result.learning_metrics["validation_generation_items"] = float(report["generations"].size());
    result.learning_metrics["validation_generated_bigrams"] = float(bigrams);
    result.learning_metrics["validation_reference_comparable_tokens"] = float(reference_tokens);
    if (bigrams)
        result.learning_metrics["validation_repeated_bigram_pct"] =
            100.f * float(repeated_bigrams) / float(bigrams);
    if (reference_tokens)
        result.learning_metrics["validation_reference_prefix_match_pct"] =
            100.f * float(prefix_matches) / float(reference_tokens);
    const auto reward_report = rewards.report();
    report["reward_assessment"] = reward_report;
    result.learning_metrics["validation_reward_score_available"] =
        reward_report.at("available").get<bool>() ? 1.f : 0.f;
    if (reward_report.at("available").get<bool>()) {
        result.learning_metrics["validation_reward_score"] = reward_report.at("score").get<float>();
        result.learning_metrics["validation_reward_mean"] =
            reward_report.at("reward_mean").get<float>();
        result.learning_metrics["validation_penalty_incorrect_mean"] =
            reward_report.at("incorrect_penalty_mean").get<float>();
        result.learning_metrics["validation_penalty_repetition_mean"] =
            reward_report.at("repetition_penalty_mean").get<float>();
        result.learning_metrics["validation_penalty_empty_mean"] =
            reward_report.at("empty_penalty_mean").get<float>();
        summary << "Récompenses : +" << reward_report.at("reward_mean") << " | erreurs : -"
                << reward_report.at("incorrect_penalty_mean") << " | répétitions : -"
                << reward_report.at("repetition_penalty_mean") << " | vides : -"
                << reward_report.at("empty_penalty_mean")
                << "\nScore de validation : " << reward_report.at("score") << "\n";
    } else
        summary << "Score récompenses/pénalités : non mesuré.\n";
    summary << "Barème d’évaluation uniquement ; aucune mise à jour des poids.\n";
    report["learning_metrics"] = result.learning_metrics;
    for (const auto &name :
         {"validation_repeated_bigram_pct", "validation_reference_prefix_match_pct"}) {
        const auto value = result.learning_metrics.find(name);
        if (value != result.learning_metrics.end())
            summary << (std::string(name) == "validation_repeated_bigram_pct"
                            ? "Bigrammes répétés"
                            : "Préfixe exact de la référence")
                    << " : " << value->second << "%\n";
    }
    if (!categories.count("memorization"))
        summary << "Mémorisation : non mesurée (ajouter des passages connus du corpus).\n";
    summary << "Accord avec la suite de référence ≠ mémorisation du corpus d’entraînement.";
    modelConfig["validation_learning_report"] = report;
    if (isVizTapsEnabled())
        text_previews_.insert(
            text_previews_.begin(),
            {"Bilan fixe du pré-entraînement", summary.str(),
             "Les tests ne servent pas à entraîner les poids. La batterie générique n’est pas une mesure de couverture de votre dataset.",
             "Choix par vraisemblance moyenne des tokens de réponse ; génération gloutonne fixe.",
             true});
    return result;
}

std::vector<CausalLMModel::ReinforcementExample>
CausalLMModel::prepareReinforcementExamples() const {
    const auto examples = modelConfig.value("rl_examples", json::array());
    if (!examples.is_array() || examples.empty())
        throw std::invalid_argument("RL requires a nonempty rl_examples training array");
    std::set<std::vector<int>> validation_prompts;
    const auto validation = modelConfig.value("validation_probes", json::array());
    for (const auto &probe : validation)
        validation_prompts.insert(
            removeBoundaryTokens(getTokenizer().tokenizeBPE(probe.at("prompt").get<std::string>()),
                                 getTokenizer().getBosId(), getTokenizer().getEosId()));
    std::vector<ReinforcementExample> result;
    std::set<std::string> ids;
    for (const auto &item : examples) {
        ReinforcementExample example;
        example.id = item.at("id").get<std::string>();
        example.prompt = item.at("prompt").get<std::string>();
        const bool free = modelConfig.value("rl_mode", std::string("choice")) == "free";
        if (free && item.contains("reference"))
            example.choices = {item.at("reference").get<std::string>()};
        else
            example.choices = item.at("choices").get<std::vector<std::string>>();
        const int answer = free && item.contains("reference") ? 0 : item.at("answer").get<int>();
        if (example.id.empty() || !ids.insert(example.id).second || answer < 0 ||
            size_t(answer) >= example.choices.size() || example.choices.size() < (free ? 1u : 2u) ||
            example.choices.size() > 8 ||
            std::set<std::string>(example.choices.begin(), example.choices.end()).size() !=
                example.choices.size())
            throw std::invalid_argument("invalid RL training example: " + example.id);
        if (item.contains("split") && item.at("split") != "train")
            throw std::invalid_argument("RL examples must come from the training split: " +
                                        example.id);
        example.answer = size_t(answer);
        example.prompt_tokens = tokenizeContent(example.prompt);
        if (example.prompt_tokens.empty() || validation_prompts.count(example.prompt_tokens))
            throw std::invalid_argument("RL prompt empty or overlaps the validation battery: " +
                                        example.id);
        for (const auto &choice : example.choices) {
            auto tokens = tokenizeContent(choice);
            tokens.push_back(getTokenizer().getEosId());
            if (example.prompt_tokens.size() + tokens.size() > size_t(cfg_.seq_len))
                throw std::invalid_argument("RL example exceeds training window: " + example.id);
            example.answers.push_back(std::move(tokens));
        }
        if (free) {
            std::vector<int> content;
            for (int token : example.answers[example.answer])
                if (!Mimir::isCausalControlToken(getTokenizer(), token))
                    content.push_back(token);
            const size_t budget = std::min(size_t(modelConfig.value("rl_max_new_tokens", 16)),
                                           size_t(cfg_.seq_len) - example.prompt_tokens.size());
            if (content.empty() || content.size() > budget)
                throw std::invalid_argument(
                    "free RL reference empty or longer than generation budget: " + example.id);
        }
        result.push_back(std::move(example));
    }
    return result;
}

Model::TrainStepResult CausalLMModel::freeReinforcementStep(const ReinforcementExample &example,
                                                            Optimizer &optimizer,
                                                            float learning_rate, int seed) {
    const size_t length = size_t(cfg_.seq_len), vocabulary = size_t(cfg_.vocab_size);
    const int eos = getTokenizer().getEosId(), pad = getTokenizer().getPadId();
    const double scale = modelConfig.value("rl_scale", 0.1);
    const bool accuracy_first = modelConfig.value("rl_accuracy_first", false);
    const double reference_weight =
        accuracy_first ? modelConfig.value("rl_reference_weight", 1.) : 0.;
    if (!std::isfinite(reference_weight) || reference_weight < 0. || reference_weight > 10.)
        throw std::invalid_argument("rl_reference_weight must be finite in [0,10]");
    const std::string algorithm =
        accuracy_first ? "reinforce_free_accuracy_v2" : "reinforce_free_v1";
    const Mimir::CausalValidationReward::Weights weights{
        modelConfig.value("rl_reward_correct", 1.), modelConfig.value("rl_penalty_incorrect", 1.),
        modelConfig.value("rl_penalty_repetition", 1.), modelConfig.value("rl_penalty_empty", 1.)};
    std::vector<size_t> allowed;
    for (size_t token = 0; token < vocabulary; ++token)
        if (int(token) == eos || (token < getTokenizer().getVocabSize() &&
                                  !Mimir::isCausalControlToken(getTokenizer(), int(token))))
            allowed.push_back(token);
    if (allowed.size() < 2)
        throw std::runtime_error("free RL requires EOS and content tokens");
    std::vector<int> reference;
    for (int token : example.answers[example.answer])
        if (!Mimir::isCausalControlToken(getTokenizer(), token))
            reference.push_back(token);
    const size_t budget = std::min(size_t(modelConfig.value("rl_max_new_tokens", 16)),
                                   length - example.prompt_tokens.size());
    auto begin_context = [&] {
        std::vector<int> ids{getTokenizer().getBosId()};
        ids.insert(ids.end(), example.prompt_tokens.begin(), example.prompt_tokens.end());
        return ids;
    };
    auto probabilities = [&](const std::vector<float> &logits, size_t row) {
        if (logits.size() != length * vocabulary)
            throw std::runtime_error("free RL logits shape mismatch");
        double maximum = -std::numeric_limits<double>::infinity();
        for (size_t token : allowed) {
            if (!std::isfinite(logits[row * vocabulary + token]))
                throw std::runtime_error("free RL non-finite logits");
            maximum = std::max(maximum, double(logits[row * vocabulary + token]));
        }
        std::vector<double> p;
        double sum = 0.;
        for (size_t token : allowed) {
            p.push_back(std::exp(double(logits[row * vocabulary + token]) - maximum));
            sum += p.back();
        }
        for (double &value : p)
            value /= sum;
        return p;
    };
    // Self-critical baseline is independent of the sampled trajectory.
    auto greedy_context = begin_context();
    std::vector<int> greedy;
    for (size_t step = 0; step < budget; ++step) {
        auto input = greedy_context;
        input.resize(length, pad);
        const auto &logits = forwardPassNamedView({}, {{"__input__", input}}, false);
        const auto p = probabilities(logits, greedy_context.size() - 1);
        const int token = int(allowed[size_t(std::max_element(p.begin(), p.end()) - p.begin())]);
        if (token == eos)
            break;
        greedy.push_back(token);
        greedy_context.push_back(token);
    }
    const auto baseline = Mimir::causalSequenceReward(greedy, reference, weights);
    std::seed_seq sequence{uint32_t(seed), uint32_t(optimizer.step),
                           uint32_t(uint64_t(optimizer.step) >> 32), 0x46524545u};
    std::mt19937 rng(sequence);
    auto context = begin_context();
    std::vector<int> sampled, sampled_with_eos;
    std::vector<std::vector<float>> summed_weights(getLayers().size()),
        summed_bias(getLayers().size());
    std::vector<double> token_log_probabilities;
    double log_probability = 0., entropy = 0.;
    // Each token is sampled and differentiated in the SAME training forward.
    // Sum -grad(log p(token)) first; multiply by the detached sequence advantage
    // only after the reward is known. This avoids stochastic-policy replay drift.
    for (size_t step = 0; step < budget; ++step) {
        auto input = context;
        input.resize(length, pad);
        zeroGradients();
        const auto &logits = forwardPassNamedView({}, {{"__input__", input}}, true);
        const size_t row = context.size() - 1;
        const auto p = probabilities(logits, row);
        std::discrete_distribution<size_t> distribution(p.begin(), p.end());
        const size_t action = distribution(rng);
        const int token = int(allowed[action]);
        const double token_log_probability = std::log(p[action]);
        token_log_probabilities.push_back(token_log_probability);
        log_probability += token_log_probability;
        std::vector<float> gradient(length * vocabulary, 0.f);
        for (size_t i = 0; i < allowed.size(); ++i) {
            gradient[row * vocabulary + allowed[i]] = float(p[i] - (i == action ? 1. : 0.));
            if (p[i] > 0.)
                entropy -= p[i] * std::log(p[i]);
        }
        backwardPass(gradient);
        for (size_t layer = 0; layer < getLayers().size(); ++layer) {
            auto accumulate = [](std::vector<float> &sum, const std::vector<float> &values) {
                if (sum.empty())
                    sum.resize(values.size(), 0.f);
                if (sum.size() != values.size())
                    throw std::runtime_error("free RL gradient layout mismatch");
                for (size_t i = 0; i < values.size(); ++i)
                    sum[i] += values[i];
            };
            accumulate(summed_weights[layer], getLayers()[layer].grad_weights);
            accumulate(summed_bias[layer], getLayers()[layer].grad_bias);
        }
        sampled_with_eos.push_back(token);
        if (token == eos)
            break;
        sampled.push_back(token);
        context.push_back(token);
    }
    const auto assessment = Mimir::causalSequenceReward(sampled, reference, weights);
    const double reward = assessment.at("reward").get<double>();
    const double baseline_reward = baseline.at("reward").get<double>();
    const double raw_advantage = reward - baseline_reward;
    const double advantage =
        accuracy_first ? Mimir::causalAccuracyFirstAdvantage(assessment, baseline) : raw_advantage;
    zeroGradients();
    double reference_loss = 0.;
    if (reference_weight > 0.) {
        // Teacher forcing on the training reference (including EOS), masked so
        // that prompt tokens never become targets. One shared optimizer update.
        auto input = begin_context();
        const auto &answer = example.answers[example.answer];
        input.insert(input.end(), answer.begin(), answer.end());
        input.resize(length, pad);
        std::vector<int> targets(length, pad), mask(length, 0);
        for (size_t index = 0; index < answer.size(); ++index) {
            const size_t row = example.prompt_tokens.size() + index;
            targets[row] = answer[index];
            mask[row] = 1;
        }
        const auto &logits = forwardPassNamedView({}, {{"__input__", input}}, true);
        auto ce = causalCrossEntropy(logits, targets, mask, int(length), int(vocabulary));
        reference_loss = ce.loss;
        for (auto &value : ce.grad)
            value *= float(reference_weight);
        backwardPass(ce.grad);
    }
    TrainStepResult result;
    double norm = 0.;
    for (size_t layer = 0; layer < getMutableLayers().size(); ++layer) {
        auto assign = [&](std::vector<float> &target, const std::vector<float> &sum) {
            if (target.empty())
                target.resize(sum.size(), 0.f);
            if (target.size() != sum.size())
                throw std::runtime_error("free RL reference gradient layout mismatch");
            for (size_t index = 0; index < target.size(); ++index) {
                float &value = target[index];
                value += sum[index] * float(scale * advantage);
                if (!std::isfinite(value))
                    throw std::runtime_error("free RL non-finite gradient");
                norm += double(value) * value;
                result.grad_max_abs = std::max(result.grad_max_abs, std::abs(value));
            }
        };
        assign(getMutableLayers()[layer].grad_weights, summed_weights[layer]);
        assign(getMutableLayers()[layer].grad_bias, summed_bias[layer]);
    }
    result.grad_norm = float(std::sqrt(norm));
    result.loss = float(-log_probability / double(sampled_with_eos.size()));
    result.metrics = {{"cross_entropy", result.loss},
                      {"perplexity", float(std::exp(std::min(double(result.loss), 20.)))},
                      {"rl_reference_cross_entropy", float(reference_loss)},
                      {"rl_reference_weight", float(reference_weight)},
                      {"rl_raw_advantage", float(raw_advantage)},
                      {"rl_performed", 1.f},
                      {"rl_free_generation", 1.f},
                      {"rl_reward", float(reward)},
                      {"rl_baseline", float(baseline_reward)},
                      {"rl_advantage", float(advantage)},
                      {"rl_policy_loss", float(-scale * advantage * log_probability)},
                      {"rl_entropy", float(entropy / double(sampled_with_eos.size()))},
                      {"rl_exact_match", assessment.at("exact_match").get<bool>() ? 1.f : 0.f},
                      {"rl_ordered_token_f1", assessment.at("ordered_token_f1").get<float>()},
                      {"rl_generated_tokens", float(sampled_with_eos.size())}};
    optimizerStep(optimizer, learning_rate);
    auto &state = modelConfig["training_state"];
    state["rl_updates"] = state.value("rl_updates", size_t{0}) + 1;
    const std::string generation = getTokenizer().decode(sampled),
                      expected = getTokenizer().decode(reference);
    modelConfig["reinforcement_learning_report"] = {
        {"algorithm", algorithm},
        {"step", optimizer.step},
        {"id", example.id},
        {"prompt", example.prompt},
        {"generation", generation},
        {"reference", expected},
        {"sampled_tokens", sampled_with_eos},
        {"token_log_probabilities", token_log_probabilities},
        {"greedy_generation", getTokenizer().decode(greedy)},
        {"reward", reward},
        {"baseline", baseline_reward},
        {"raw_advantage", raw_advantage},
        {"reference_cross_entropy", reference_loss},
        {"reference_weight", reference_weight},
        {"advantage", advantage},
        {"policy_loss", -scale * advantage * log_probability},
        {"score_assessment", assessment},
        {"baseline_assessment", baseline},
        {"scale", scale},
        {"budget", budget},
        {"stopped_eos", sampled_with_eos.back() == eos},
        {"gradient_norm", result.grad_norm},
        {"policy", "restricted_softmax_temperature_1"},
        {"content_token_policy", "control_only_v2"},
        {"reward_function", "half_exact_half_ordered_token_f1_v1"},
        {"weights",
         {{"correct", weights.correct},
          {"incorrect", weights.incorrect},
          {"repetition", weights.repetition},
          {"empty", weights.empty}}}};
    if (isVizTapsEnabled())
        text_previews_.push_back({example.prompt, generation, expected,
                                  "RL libre : reward=" + std::to_string(reward) + ", avantage=" +
                                      std::to_string(advantage) + " ; poids mis à jour",
                                  false});
    return result;
}

Model::TrainStepResult CausalLMModel::reinforcementStep(const ReinforcementExample &example,
                                                        Optimizer &optimizer, float learning_rate,
                                                        int seed) {
    const double scale = modelConfig.value("rl_scale", 0.1);
    const Mimir::CausalValidationReward::Weights weights{
        modelConfig.value("rl_reward_correct", 1.), modelConfig.value("rl_penalty_incorrect", 1.),
        modelConfig.value("rl_penalty_repetition", 1.), modelConfig.value("rl_penalty_empty", 1.)};
    // One forward/backward per candidate. Its score and gradients share exactly
    // the same activations (including any training-time stochastic masks).
    struct ActionGradient {
        std::vector<std::vector<float>> weights, bias;
    };
    std::vector<ActionGradient> gradients;
    std::vector<double> scores, rewards;
    const size_t length = size_t(cfg_.seq_len);
    const int pad = getTokenizer().getPadId();
    json assessments = json::array();
    for (size_t action = 0; action < example.answers.size(); ++action) {
        std::vector<int> ids{getTokenizer().getBosId()};
        ids.insert(ids.end(), example.prompt_tokens.begin(), example.prompt_tokens.end());
        const size_t target_begin = ids.size();
        ids.insert(ids.end(), example.answers[action].begin(), example.answers[action].end());
        std::vector<int> input(length, pad), targets(length, pad), mask(length, 0);
        for (size_t position = 0; position + 1 < ids.size(); ++position) {
            input[position] = ids[position];
            targets[position] = ids[position + 1];
            mask[position] = position + 1 >= target_begin;
        }
        zeroGradients();
        const auto &logits = forwardPassNamedView(
            {}, {{"__input__", input}, {"target_ids", targets}, {"target_mask", mask}}, true);
        if (logits.size() != length * size_t(cfg_.vocab_size))
            throw std::runtime_error("RL logits shape mismatch");
        auto ce = causalCrossEntropy(logits, targets, mask, cfg_.seq_len, cfg_.vocab_size);
        if (!std::isfinite(ce.loss))
            throw std::runtime_error("RL non-finite answer score");
        scores.push_back(-double(ce.loss));
        backwardPass(ce.grad);
        ActionGradient snapshot;
        for (const auto &layer : getLayers()) {
            snapshot.weights.push_back(layer.grad_weights);
            snapshot.bias.push_back(layer.grad_bias);
        }
        gradients.push_back(std::move(snapshot));
        std::vector<int> content;
        for (int token : example.answers[action])
            if (!Mimir::isCausalControlToken(getTokenizer(), token))
                content.push_back(token);
        Mimir::CausalValidationReward reward(weights);
        reward.recordProbe(action == example.answer);
        const auto generation = reward.recordGeneration(content);
        const auto assessment = reward.report();
        rewards.push_back(assessment.at("score").get<double>());
        assessments.push_back({{"reward", rewards.back()}, {"generation", generation}});
    }
    std::seed_seq sequence{uint32_t(seed), uint32_t(optimizer.step),
                           uint32_t(uint64_t(optimizer.step) >> 32), 0x524c5047u};
    std::mt19937 rng(sequence);
    const auto policy = Mimir::CausalReinforcementPolicy::sample(scores, rewards, scale, rng);
    zeroGradients();
    auto &layers = getMutableLayers();
    for (size_t action = 0; action < gradients.size(); ++action) {
        const float coefficient = float(policy.ce_coefficients[action]);
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            auto accumulate = [&](std::vector<float> &target, const std::vector<float> &source) {
                if (target.empty())
                    target.resize(source.size(), 0.f);
                if (target.size() != source.size())
                    throw std::runtime_error("RL gradient layout mismatch");
                for (size_t i = 0; i < source.size(); ++i)
                    target[i] += coefficient * source[i];
            };
            accumulate(layers[layer].grad_weights, gradients[action].weights[layer]);
            accumulate(layers[layer].grad_bias, gradients[action].bias[layer]);
        }
    }
    TrainStepResult result;
    // Monitoring CE is distinct from the policy-gradient objective below.
    result.loss = float(-scores[policy.action]);
    result.metrics["cross_entropy"] = result.loss;
    result.metrics["perplexity"] = float(std::exp(std::min(double(result.loss), 20.)));
    result.metrics["rl_performed"] = 1.f;
    result.metrics["rl_reward"] = float(policy.reward);
    result.metrics["rl_baseline"] = float(policy.baseline);
    result.metrics["rl_advantage"] = float(policy.advantage);
    result.metrics["rl_policy_loss"] = float(policy.loss);
    result.metrics["rl_entropy"] = float(policy.entropy);
    result.metrics["rl_correct_probability"] = float(policy.probabilities[example.answer]);
    result.metrics["rl_selected_correct"] = policy.action == example.answer ? 1.f : 0.f;
    double norm = 0.;
    for (const auto &layer : layers)
        for (const auto *buffer : {&layer.grad_weights, &layer.grad_bias})
            for (float value : *buffer) {
                if (!std::isfinite(value))
                    throw std::runtime_error("RL non-finite policy gradient");
                norm += double(value) * value;
                result.grad_max_abs = std::max(result.grad_max_abs, std::abs(value));
            }
    result.grad_norm = float(std::sqrt(norm));
    optimizerStep(optimizer, learning_rate);
    auto &state = modelConfig["training_state"];
    state["rl_updates"] = state.value("rl_updates", size_t{0}) + 1;
    modelConfig["reinforcement_learning_report"] = {{"algorithm", "reinforce_choice_v1"},
                                                    {"step", optimizer.step},
                                                    {"id", example.id},
                                                    {"prompt", example.prompt},
                                                    {"choices", example.choices},
                                                    {"expected", example.answer},
                                                    {"selected", policy.action},
                                                    {"probabilities", policy.probabilities},
                                                    {"reward", policy.reward},
                                                    {"baseline", policy.baseline},
                                                    {"advantage", policy.advantage},
                                                    {"policy_loss", policy.loss},
                                                    {"scale", scale},
                                                    {"action_assessments", assessments},
                                                    {"weights",
                                                     {{"correct", weights.correct},
                                                      {"incorrect", weights.incorrect},
                                                      {"repetition", weights.repetition},
                                                      {"empty", weights.empty}}}};
    if (isVizTapsEnabled())
        text_previews_.push_back(
            {example.prompt, example.choices[policy.action], example.choices[example.answer],
             "RL / REINFORCE : reward=" + std::to_string(policy.reward) +
                 ", avantage=" + std::to_string(policy.advantage) + " ; poids mis à jour",
             false});
    return result;
}

int CausalLMModel::trainCorpus(int steps, Optimizer &optimizer, float learning_rate, int seed,
                               const TrainingCallback &callback,
                               const TrainingControl &continue_training) {
    if (!training_corpus_prepared_ || training_spans_.empty()) {
        throw std::logic_error("CausalLMModel: prepareTrainingCorpus must run before training");
    }
    if (layer_weight_blocks.empty()) {
        throw std::logic_error("CausalLMModel: allocate and initialize parameters before training");
    }
    if (steps < 1 || !std::isfinite(learning_rate) || learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "CausalLMModel: training steps and learning rate must be positive");
    }
    const bool rl_enabled = modelConfig.value("rl_enabled", false);
    const std::string rl_mode = modelConfig.value("rl_mode", std::string("choice"));
    if (rl_mode != "choice" && rl_mode != "free")
        throw std::invalid_argument("rl_mode must be choice or free");
    const int rl_max_tokens = modelConfig.value("rl_max_new_tokens", 16);
    if (rl_enabled && rl_mode == "free" && (rl_max_tokens < 1 || rl_max_tokens > 256))
        throw std::invalid_argument("rl_max_new_tokens must be in [1,256]");
    const int rl_every = modelConfig.value("rl_every_steps", 10);
    const double rl_scale = modelConfig.value("rl_scale", 0.1);
    if (rl_enabled && (rl_every < 1 || !std::isfinite(rl_scale) || rl_scale <= 0.))
        throw std::invalid_argument("RL requires rl_every_steps >= 1 and finite rl_scale > 0");
    const auto rl_examples =
        rl_enabled ? prepareReinforcementExamples() : std::vector<ReinforcementExample>{};
    if (modelConfig.value("rl_new_phase_requested", false) && !rl_enabled)
        throw std::invalid_argument("rl-new-phase requires enabled RL");
    if (rl_enabled) {
        // Serialization restores training_state after Model.create. Apply the
        // explicit phase transition here, after that restoration, exactly once.
        if (modelConfig.value("rl_new_phase_requested", false)) {
            auto &saved = modelConfig["training_state"];
            if (!saved.is_object())
                saved = json::object();
            saved.erase("rl_policy_signature");
            saved["rl_updates"] = 0;
            saved["rl_phase"] = saved.value("rl_phase", size_t{0}) + 1;
            modelConfig["rl_new_phase_requested"] = false;
        }
        const Mimir::CausalValidationReward check_weights(
            {modelConfig.value("rl_reward_correct", 1.),
             modelConfig.value("rl_penalty_incorrect", 1.),
             modelConfig.value("rl_penalty_repetition", 1.),
             modelConfig.value("rl_penalty_empty", 1.)});
        json policy = {{"content_token_policy", "control_only_v2"},
                       {"algorithm", "reinforce_choice_v1"},
                       {"examples", modelConfig.at("rl_examples")},
                       {"every", rl_every},
                       {"scale", rl_scale},
                       {"correct", modelConfig.value("rl_reward_correct", 1.)},
                       {"incorrect", modelConfig.value("rl_penalty_incorrect", 1.)},
                       {"repetition", modelConfig.value("rl_penalty_repetition", 1.)},
                       {"empty", modelConfig.value("rl_penalty_empty", 1.)}};
        if (rl_mode == "free") {
            policy["algorithm"] = "reinforce_free_v1";
            policy["max_new_tokens"] = rl_max_tokens;
            policy["sequence_reward"] = "half_exact_half_ordered_token_f1_v1";
            if (modelConfig.value("rl_accuracy_first", false)) {
                policy["algorithm"] = "reinforce_free_accuracy_v2";
                policy["reference_weight"] = modelConfig.value("rl_reference_weight", 1.);
            }
        }
        const std::string signature = sha256(policy.dump());
        auto &saved = modelConfig["training_state"];
        if (!saved.is_object())
            saved = json::object();
        if (saved.contains("rl_policy_signature") && saved.at("rl_policy_signature") != signature)
            throw std::invalid_argument(
                "RL policy/examples changed on resume; use --rl-new-phase to accept the new policy");
        saved["rl_policy_signature"] = signature;
    }
    const int accumulation = modelConfig.value("gradient_accumulation_steps", 1);
    if (accumulation < 1 || accumulation > 64)
        throw std::invalid_argument("gradient_accumulation_steps must be in [1,64]");
    training_rng_.seed(static_cast<uint32_t>(seed));
    std::uniform_int_distribution<size_t> choose_target(0, training_spans_.back().cumulative - 1);
    // Rebuild the per-rank sampling stream from its original seed. Checkpoints
    // store optimizer.step, so advancing the same distribution reproduces the
    // training-window sequence without serializing implementation-specific RNG
    // internals into the portable checkpoint format.
    for (size_t skipped = 0; !indexed_corpus_ && accumulation == 1 && skipped < optimizer.step;
         ++skipped)
        (void)choose_target(training_rng_);
    const size_t seq_len = static_cast<size_t>(cfg_.seq_len);
    const int pad_id = getTokenizer().getPadId();
    struct Sample {
        std::vector<int> input, targets, mask;
        size_t active = 0;
        explicit Sample(size_t length) : input(length), targets(length), mask(length) {}
    };
    std::vector<Sample> samples;
    for (int micro = 0; micro < accumulation; ++micro)
        samples.emplace_back(seq_len);
    const int validate_every_steps = std::max(0, modelConfig.value("validate_every_steps", 100));
    const int validate_items = std::max(0, modelConfig.value("validate_items", 8));
    const bool validation_configured =
        validate_every_steps > 0 && validate_items > 0 && !validation_sequences_.empty();
    std::optional<ValidationResult> last_validation;
    size_t last_validation_step = 0;

    auto &state = modelConfig["training_state"];
    if (!state.is_object())
        state = json::object();
    const size_t steps_per_epoch = modelConfig.value(
        "steps_per_epoch", state.value("steps_per_epoch", static_cast<size_t>(steps)));
    if (!steps_per_epoch)
        throw std::invalid_argument("CausalLMModel: steps_per_epoch must be positive");
    if (optimizer.step > 0 && state.value("steps_per_epoch", steps_per_epoch) != steps_per_epoch)
        throw std::invalid_argument("CausalLMModel: resumed epoch length differs from checkpoint");
    const int saved_accumulation = state.value("gradient_accumulation_steps", 1);
    if (optimizer.step > 0 && saved_accumulation != accumulation &&
        !modelConfig.value("gradient_accumulation_transition_requested", false))
        throw std::invalid_argument(
            "gradient accumulation changed on resume; use --gradient-accumulation-steps explicitly");
    if (optimizer.step > 0 && saved_accumulation != accumulation)
        state["gradient_accumulation_transition"] = {
            {"from", saved_accumulation}, {"to", accumulation}, {"step", optimizer.step}};
    modelConfig["gradient_accumulation_transition_requested"] = false;
    modelConfig["gradient_accumulation_steps"] = accumulation;
    state["gradient_accumulation_steps"] = accumulation;
    double epoch_loss_sum = state.value("epoch_loss_sum", 0.);
    size_t epoch_loss_count = state.value("epoch_loss_count", size_t{0});
    int completed_steps = 0;
    const size_t dataset_resume_step = optimizer.step;
    for (int step = 1; step <= steps; ++step) {
        if (continue_training && !continue_training(step))
            break;
        if (indexed_corpus_ && optimizer.step > 0 &&
            !(modelConfig.value("dataset_forced_resume", false) &&
              optimizer.step == dataset_resume_step) &&
            optimizer.step % modelConfig.value("dataset_steps_per_block", size_t{64}) == 0)
            advanceIndexedBlock(optimizer.step);
        const bool rl_step = rl_enabled && (optimizer.step + 1) % size_t(rl_every) == 0;
        const int microbatches = rl_step ? 1 : accumulation;
        choose_target =
            std::uniform_int_distribution<size_t>(0, training_spans_.back().cumulative - 1);
        size_t active_total = 0;
        for (int micro = 0; micro < microbatches; ++micro) {
            auto &sample = samples[size_t(micro)];
            auto &input = sample.input;
            auto &targets = sample.targets;
            auto &mask = sample.mask;
            size_t rank;
            if (indexed_corpus_ || accumulation > 1) {
                // A counter-derived RNG makes restart O(1), independent of earlier block sizes.
                std::seed_seq sequence{
                    static_cast<uint32_t>(seed), static_cast<uint32_t>(optimizer.step),
                    static_cast<uint32_t>(uint64_t(optimizer.step) >> 32), 0x4d494d49u};
                // Keep accumulation=1 byte-for-byte compatible with the old stream.
                std::mt19937 counter_rng(sequence);
                if (accumulation > 1) {
                    std::seed_seq micro_seed{static_cast<uint32_t>(seed),
                                             static_cast<uint32_t>(optimizer.step),
                                             static_cast<uint32_t>(uint64_t(optimizer.step) >> 32),
                                             0x41434355u, static_cast<uint32_t>(micro)};
                    counter_rng.seed(micro_seed);
                }
                rank = choose_target(counter_rng);
            } else
                rank = choose_target(training_rng_);
            const auto span_it = std::upper_bound(
                training_spans_.begin(), training_spans_.end(), rank,
                [](size_t value, const TrainingSpan &span) { return value < span.cumulative; });
            const auto &span = *span_it;
            const size_t preceding =
                span_it == training_spans_.begin() ? 0 : (span_it - 1)->cumulative;
            const size_t target_position = span.target_begin + rank - preceding;
            const size_t first = std::max(
                span.begin, target_position > seq_len ? target_position - seq_len : size_t{0});
            std::fill(input.begin(), input.end(), pad_id);
            std::fill(targets.begin(), targets.end(), pad_id);
            std::fill(mask.begin(), mask.end(), 0);
            for (size_t index = 0; index < seq_len && first + index < span.end; ++index) {
                const size_t position = first + index;
                input[index] = training_tokens_[position];
                if (position + 1 < span.end) {
                    targets[index] = training_tokens_[position + 1];
                    mask[index] =
                        position + 1 >= span.target_begin && position + 1 < span.target_end;
                }
            }
            sample.active = size_t(std::count(mask.begin(), mask.end(), 1));
            active_total += sample.active;
        }
        float effective_learning_rate = learning_rate;
        if (optimizer.warmup_steps > 0 || optimizer.decay_strategy != LRDecayStrategy::NONE) {
            const float base = std::max(1e-12f, optimizer.initial_lr);
            effective_learning_rate = optimizer.getCurrentLR() * (learning_rate / base);
        }
        std::optional<TrainStepResult> result;
        if (rl_step) {
            const size_t example_index =
                ((optimizer.step + 1) / size_t(rl_every) - 1) % rl_examples.size();
            result = rl_mode == "free" ? freeReinforcementStep(rl_examples[example_index],
                                                               optimizer, learning_rate, seed)
                                       : reinforcementStep(rl_examples[example_index], optimizer,
                                                           learning_rate, seed);
        } else {
            if (accumulation > 1)
                zeroGradients();
            double loss = 0., correct = 0., margin = 0.;
            for (int micro = 0; micro < microbatches; ++micro) {
                auto &sample = samples[size_t(micro)];
                TrainStepRequest request;
                request.int_inputs = {{"__input__", &sample.input},
                                      {"target_ids", &sample.targets},
                                      {"target_mask", &sample.mask}};
                request.optimizer = &optimizer;
                request.learning_rate = learning_rate;
                request.mode =
                    accumulation > 1 ? TrainStepMode::Accumulate : TrainStepMode::Optimize;
                const double weight = double(sample.active) / double(active_total);
                request.grad_scale = accumulation > 1 ? float(weight) : 1.f;
                result = accumulation > 1 ? trainStepImpl(request, micro + 1 == microbatches)
                                          : trainStep(request);
                if (!result)
                    throw std::runtime_error("CausalLMModel: rejected supervised microbatch");
                loss += weight * result->loss;
                correct += result->metrics.at("correct_next_tokens");
                margin += weight * result->metrics.at("mean_top1_top2_logit_margin");
            }
            if (accumulation > 1) {
                optimizerStep(optimizer, learning_rate);
                result->loss = float(loss);
                result->metrics["cross_entropy"] = float(loss);
                result->metrics["perplexity"] = float(std::exp(std::min(loss, 20.)));
                result->metrics["active_tokens"] = float(active_total);
                result->metrics["correct_next_tokens"] = float(correct);
                result->metrics["next_token_accuracy_pct"] = float(100. * correct / active_total);
                result->metrics["mean_top1_top2_logit_margin"] = float(margin);
            }
            result->metrics["rl_performed"] = 0.f;
            result->metrics["supervised_microbatches"] = float(microbatches);
            result->metrics["supervised_tokens_per_update"] = float(active_total);
            result->metrics["supervision_density_pct"] =
                float(100. * active_total / (seq_len * microbatches));
            result->metrics["last_microbatch_active_tokens"] =
                float(samples[size_t(microbatches - 1)].active);
        }
        if (result)
            result->metrics["gradient_accumulation_steps"] = float(accumulation);
        if (!result)
            throw std::runtime_error("CausalLMModel: native trainStep rejected its own sample");
        const size_t epoch = (optimizer.step - 1) / steps_per_epoch + 1;
        const size_t batch = (optimizer.step - 1) % steps_per_epoch + 1;
        if (batch == 1) {
            epoch_loss_sum = 0.;
            epoch_loss_count = 0;
        }
        epoch_loss_sum += result->loss;
        ++epoch_loss_count;
        result->metrics["epoch"] = static_cast<float>(epoch);
        result->metrics["batch"] = static_cast<float>(batch);
        result->metrics["total_epochs"] = static_cast<float>(modelConfig.value("epochs", 1));
        result->metrics["steps_per_epoch"] = static_cast<float>(steps_per_epoch);
        result->metrics["learning_rate"] = effective_learning_rate;
        result->metrics["average_loss"] = static_cast<float>(epoch_loss_sum / epoch_loss_count);
        result->metrics["optimizer_step"] = static_cast<float>(optimizer.step);
        const bool validation_enabled = modelConfig.value("validation_enabled", true);
        const bool validation_performed =
            validation_configured && validation_enabled &&
            (optimizer.step % static_cast<size_t>(validate_every_steps) == 0 ||
             batch == steps_per_epoch || step == steps);
        if (validation_performed) {
            last_validation = evaluateValidation(static_cast<size_t>(validate_items));
            last_validation_step = optimizer.step;
            modelConfig["validation_learning_report"]["step"] = optimizer.step;
            modelConfig["validation_learning_report"]["training_loss"] = result->loss;
            if (isVizTapsEnabled() && !text_previews_.empty())
                text_previews_.front().generation =
                    "CE entraînement (batch courant) : " + std::to_string(result->loss) + "\n" +
                    text_previews_.front().generation;
        }
        result->metrics["validation_performed"] = validation_performed ? 1.0f : 0.0f;
        if (last_validation) {
            result->metrics["last_validation_cross_entropy"] =
                static_cast<float>(last_validation->cross_entropy);
            result->metrics["last_validation_perplexity"] =
                static_cast<float>(last_validation->perplexity);
            result->metrics["last_validation_next_token_accuracy_pct"] =
                static_cast<float>(last_validation->next_token_accuracy_pct);
            result->metrics["last_validation_active_tokens"] =
                static_cast<float>(last_validation->active_tokens);
            result->metrics["last_validation_items"] = static_cast<float>(last_validation->items);
            result->metrics["last_validation_step"] = static_cast<float>(last_validation_step);
            if (validation_performed) {
                for (const auto &[name, value] : last_validation->learning_metrics)
                    result->metrics[name] = value;
                result->metrics["validation_cross_entropy"] =
                    static_cast<float>(last_validation->cross_entropy);
                result->metrics["validation_perplexity"] =
                    static_cast<float>(last_validation->perplexity);
                result->metrics["validation_next_token_accuracy_pct"] =
                    static_cast<float>(last_validation->next_token_accuracy_pct);
                result->metrics["validation_active_tokens"] =
                    static_cast<float>(last_validation->active_tokens);
                result->metrics["validation_items"] = static_cast<float>(last_validation->items);
                result->metrics["validation_step"] = static_cast<float>(last_validation_step);
            }
        }
        for (const char *name : {"training_samples",
                                 "training_tokens",
                                 "vocab_size",
                                 "dataset_samples",
                                 "validation_samples",
                                 "validation_tokens",
                                 "tokenizer_capacity",
                                 "tokenizer_bpe_merges",
                                 "seq_len",
                                 "latent_dim",
                                 "reflection_steps",
                                 "local_conv_kernel",
                                 "local_conv_dilation",
                                 "causal_arch_version",
                                 "full_attention_interval",
                                 "attention_head_dim",
                                 "linear_conv_kernel",
                                 "validate_every_steps",
                                 "validate_items",
                                 "validation_holdout_fraction",
                                 "training_target_index_bytes",
                                 "resident_corpus_bytes",
                                 "dataset_unknown_tokens",
                                 "dataset_unknown_ratio",
                                 "dataset_block_bytes",
                                 "dataset_steps_per_block"}) {
            const auto value = modelConfig.find(name);
            if (value != modelConfig.end() && value->is_number())
                result->metrics[name] = static_cast<float>(value->get<double>());
        }
        result->metrics["fused_swiglu"] = cfg_.fused_swiglu ? 1.0f : 0.0f;
        if (modelConfig["training_state"].is_null() || !modelConfig["training_state"].is_object())
            modelConfig["training_state"] = json::object();
        modelConfig["training_state"]["global_step"] = optimizer.step;
        modelConfig["training_state"]["training_step"] = optimizer.step;
        state["epoch"] = epoch;
        state["batch"] = batch;
        state["completed_epochs"] = optimizer.step / steps_per_epoch;
        state["steps_per_epoch"] = steps_per_epoch;
        state["epoch_loss_sum"] = epoch_loss_sum;
        state["epoch_loss_count"] = epoch_loss_count;
        state["loop"] = {{"global_step", optimizer.step},
                         {"epoch", epoch},
                         {"batch", batch},
                         {"completed_epochs", optimizer.step / steps_per_epoch},
                         {"steps_per_epoch", steps_per_epoch}};
        modelConfig["training_state"]["loss"] = result->loss;
        modelConfig["training_state"]["perplexity"] = result->metrics.at("perplexity");
        modelConfig["training_state"]["learning_rate"] = effective_learning_rate;
        if (validation_performed && last_validation) {
            modelConfig["training_state"]["validation_step"] = last_validation_step;
            modelConfig["training_state"]["validation_cross_entropy"] =
                last_validation->cross_entropy;
            modelConfig["training_state"]["validation_perplexity"] = last_validation->perplexity;
            modelConfig["training_state"]["validation_next_token_accuracy_pct"] =
                last_validation->next_token_accuracy_pct;
            modelConfig["training_state"]["validation_active_tokens"] =
                last_validation->active_tokens;
            modelConfig["training_state"]["validation_items"] = last_validation->items;
        }
        completed_steps = step;
        if (callback)
            callback(step, *result, optimizer);
    }
    setSerializedOptimizer(optimizer);
    modelConfig["training_state"]["completed_steps"] = optimizer.step;
    return completed_steps;
}

mimir::viz::LatentSpaceRawSnapshot
CausalLMModel::captureLatentSpaceSnapshot(size_t optimizer_step, size_t max_token_vectors,
                                          size_t max_sequence_positions,
                                          size_t max_vectors_per_matrix) const {
    auto snapshot = Model::captureLatentSpaceSnapshot(
        optimizer_step, max_token_vectors, max_sequence_positions, max_vectors_per_matrix);
    // The shared capture owns all sampling/layout logic. Retain only actual
    // language-model metadata here; other architectures use the same capture.
    snapshot.d_model = cfg_.d_model;
    snapshot.latent_dim = modelConfig.value("latent_dim", cfg_.latent_dim);
    snapshot.position_encoding = cfg_.rope_theta > 0.f ? "RoPE (non appris)" : "";
    if (hasTensorInt("__input__"))
        snapshot.sequence_length = static_cast<int>(
            std::min<size_t>(getTensorInt("__input__").size(), std::numeric_limits<int>::max()));
    return snapshot;
}

void CausalLMModel::buildInto(Model &model, const Config &cfg) {
    if (cfg.vocab_size < 2 || cfg.seq_len < 2 || cfg.d_model < 2 || cfg.num_layers < 1 ||
        cfg.num_heads < 1 || cfg.num_kv_heads < 1 || cfg.mlp_hidden < 1) {
        throw std::invalid_argument("CausalLMModel: invalid non-positive dimensions");
    }
    if (cfg.causal_arch_version < 1 || cfg.causal_arch_version > 3 || cfg.local_conv_kernel < 0 ||
        cfg.local_conv_dilation < 1 || cfg.reflection_steps < 0 || cfg.reflection_steps > 8)
        throw std::invalid_argument(
            "CausalLMModel: invalid architecture version or local convolution geometry");
    const int latent_dim =
        cfg.latent_dim < 0 ? defaultCausalLatentDim(cfg.d_model) : cfg.latent_dim;
    if (latent_dim < 0 || latent_dim >= cfg.d_model) {
        throw std::invalid_argument(
            "CausalLMModel: latent_dim must be zero or smaller than d_model; use -1 for the automatic default");
    }
    if (((cfg.causal_arch_version < 3 || cfg.attention_head_dim == 0 ||
          cfg.linear_key_head_dim == 0 || cfg.linear_value_head_dim == 0) &&
         cfg.d_model % cfg.num_heads != 0) ||
        cfg.num_heads % cfg.num_kv_heads != 0) {
        throw std::invalid_argument("CausalLMModel: d_model must be divisible by num_heads");
    }

    const bool hybrid = cfg.causal_arch_version >= 3;
    if (hybrid && (!std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.f ||
                   !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.f))
        throw std::invalid_argument("CausalLMModel: invalid norm/RoPE parameters");
    const int attention_head_dim =
        cfg.attention_head_dim > 0 ? cfg.attention_head_dim : cfg.d_model / cfg.num_heads;
    const int linear_keys =
        cfg.linear_num_key_heads > 0 ? cfg.linear_num_key_heads : cfg.num_kv_heads;
    const int linear_values =
        cfg.linear_num_value_heads > 0 ? cfg.linear_num_value_heads : cfg.num_heads;
    const int linear_key_dim =
        cfg.linear_key_head_dim > 0 ? cfg.linear_key_head_dim : cfg.d_model / cfg.num_heads;
    const int linear_value_dim =
        cfg.linear_value_head_dim > 0 ? cfg.linear_value_head_dim : cfg.d_model / cfg.num_heads;
    if (hybrid &&
        (cfg.full_attention_interval < 1 || cfg.linear_conv_kernel < 1 || attention_head_dim < 2 ||
         attention_head_dim % 2 || linear_keys < 1 || linear_values < 1 ||
         linear_values % linear_keys || cfg.attention_head_dim < 0 ||
         cfg.linear_num_key_heads < 0 || cfg.linear_num_value_heads < 0 ||
         cfg.linear_key_head_dim < 0 || cfg.linear_value_head_dim < 0 || linear_key_dim < 1 ||
         linear_value_dim < 1 || !std::isfinite(cfg.partial_rotary_factor) ||
         cfg.partial_rotary_factor <= 0.f || cfg.partial_rotary_factor > 1.f))
        throw std::invalid_argument("CausalLMModel: invalid hybrid attention geometry");
    // Tiny native models still need at least one complete rotary pair.
    const int rotary_dim = std::min(
        attention_head_dim,
        std::max(2, int(double(attention_head_dim) * double(cfg.partial_rotary_factor)) / 2 * 2));
    model.getMutableLayers().clear();
    model.setModelName("CausalLMModel");
    model.setHasEncoder(false);
    model.modelConfig = {
        {"type", "causal_lm"},
        {"task", "causal_language_modeling"},
        {"input_dim", cfg.seq_len},
        {"output_dim", cfg.seq_len * cfg.vocab_size},
        {"vocab_size", cfg.vocab_size},
        {"seq_len", cfg.seq_len},
        {"d_model", cfg.d_model},
        {"num_layers", cfg.num_layers},
        {"num_heads", cfg.num_heads},
        {"num_kv_heads", cfg.num_kv_heads},
        {"mlp_hidden", cfg.mlp_hidden},
        {"causal_arch_version", cfg.causal_arch_version},
        {"reflection_steps", cfg.reflection_steps},
        {"local_conv_kernel", cfg.local_conv_kernel},
        {"local_conv_dilation", cfg.local_conv_dilation},
        {"fused_swiglu", cfg.fused_swiglu},
        {"tie_word_embeddings", cfg.tie_word_embeddings},
        {"latent_dim", latent_dim},
        {"padding_idx", cfg.padding_idx},
        {"norm_eps", cfg.norm_eps},
        {"rope_theta", cfg.rope_theta},
        {"causal", true},
    };

    if (hybrid) {
        model.modelConfig.update(
            {{"architecture_family", "hybrid_gated_delta"},
             {"architecture_reference", "Qwen3.5/3.8-style reduced native text decoder"},
             {"full_attention_interval", cfg.full_attention_interval},
             {"attention_head_dim", attention_head_dim},
             {"partial_rotary_factor", cfg.partial_rotary_factor},
             {"rotary_dim", rotary_dim},
             {"linear_num_key_heads", linear_keys},
             {"linear_num_value_heads", linear_values},
             {"linear_key_head_dim", linear_key_dim},
             {"linear_value_head_dim", linear_value_dim},
             {"linear_conv_kernel", cfg.linear_conv_kernel},
             {"attention_output_gate", "sigmoid"},
             {"attention_runtime", "native_cpu_vulkan_opencl_cuda_rocm"},
             {"layer_types", json::array()}});
    }

    model.push("causal_lm/token_embedding", "Embedding", checkedMul(cfg.vocab_size, cfg.d_model));
    if (auto *layer = model.getLayerByName("causal_lm/token_embedding")) {
        layer->inputs = {"__input__"};
        layer->output = "causal_lm/token_vectors";
        layer->vocab_size = cfg.vocab_size;
        layer->embed_dim = cfg.d_model;
        layer->padding_idx = cfg.padding_idx;
        layer->seq_len = cfg.seq_len;
    }

    std::string x = "causal_lm/token_vectors";
    for (int index = 0; index < cfg.num_layers; ++index) {
        const std::string prefix = "causal_lm/block" + std::to_string(index + 1);

        model.push(prefix + "/attn_norm", "RMSNorm", cfg.d_model);
        if (auto *layer = model.getLayerByName(prefix + "/attn_norm")) {
            layer->inputs = {x};
            layer->output = prefix + "/attn_norm_out";
            layer->in_features = cfg.d_model;
            layer->eps = cfg.norm_eps;
            layer->affine = true;
            layer->use_bias = false;
        }

        if (hybrid) {
            const bool full =
                (index + 1) % cfg.full_attention_interval == 0 || index + 1 == cfg.num_layers;
            model.modelConfig["layer_types"].push_back(full ? "full_attention"
                                                            : "linear_attention");
            model.push(prefix + "/attention", full ? "GatedQueryAttention" : "GatedDeltaNet", 0);
            auto *layer = model.getLayerByName(prefix + "/attention");
            layer->inputs = {prefix + "/attn_norm_out"};
            layer->output = prefix + "/attention_out";
            layer->seq_len = cfg.seq_len;
            layer->embed_dim = cfg.d_model;
            layer->in_features = cfg.d_model;
            layer->causal = true;
            layer->use_bias = false;
            layer->eps = cfg.norm_eps;
            layer->num_heads = full ? cfg.num_heads : linear_values;
            layer->num_kv_heads = full ? cfg.num_kv_heads : linear_keys;
            layer->head_dim = full ? attention_head_dim : linear_key_dim;
            layer->out_features = full ? cfg.d_model : linear_value_dim;
            layer->kernel_size = cfg.linear_conv_kernel;
            layer->rope_theta = cfg.rope_theta;
            layer->partial_rotary_factor = float(rotary_dim) / float(attention_head_dim);
            layer->params_count = RuntimeHybridAttention::geometry(*layer).parameters;
        } else {
            const int head_dim = cfg.d_model / cfg.num_heads;
            const int kv_dim = cfg.num_kv_heads * head_dim;
            const size_t attention_params =
                checkedMul(cfg.d_model, static_cast<size_t>(2 * cfg.d_model + 2 * kv_dim));
            model.push(prefix + "/attention", "MultiHeadAttention", attention_params);
            if (auto *layer = model.getLayerByName(prefix + "/attention")) {
                layer->inputs = {prefix + "/attn_norm_out"};
                layer->output = prefix + "/attention_out";
                layer->seq_len = cfg.seq_len;
                layer->embed_dim = cfg.d_model;
                layer->num_heads = cfg.num_heads;
                layer->num_kv_heads = cfg.num_kv_heads;
                layer->causal = true;
                layer->rope_theta = cfg.rope_theta;
                layer->use_bias = false;
            }
        }

        model.push(prefix + "/attn_residual", "Add", 0);
        if (auto *layer = model.getLayerByName(prefix + "/attn_residual")) {
            layer->inputs = {x, prefix + "/attention_out"};
            layer->output = prefix + "/post_attention";
        }

        std::string ffn_input = prefix + "/post_attention";
        if (cfg.local_conv_kernel > 0) {
            model.push(prefix + "/local_norm", "RMSNorm", cfg.d_model);
            auto *norm = model.getLayerByName(prefix + "/local_norm");
            norm->inputs = {ffn_input};
            norm->output = prefix + "/local_norm_out";
            norm->in_features = cfg.d_model;
            norm->eps = cfg.norm_eps;
            norm->affine = true;
            norm->use_bias = false;

            model.push(prefix + "/local_conv", "CausalDepthwiseConv1d",
                       checkedMul(static_cast<size_t>(cfg.d_model),
                                  static_cast<size_t>(cfg.local_conv_kernel)));
            auto *conv = model.getLayerByName(prefix + "/local_conv");
            conv->inputs = {prefix + "/local_norm_out"};
            conv->output = prefix + "/local_conv_out";
            conv->in_features = conv->out_features = conv->embed_dim = cfg.d_model;
            conv->kernel_size = cfg.local_conv_kernel;
            conv->dilation = cfg.local_conv_dilation;
            conv->seq_len = cfg.seq_len;
            conv->use_bias = false;
            conv->causal = true;

            model.push(prefix + "/local_activation", "SiLU", 0);
            auto *activation = model.getLayerByName(prefix + "/local_activation");
            activation->inputs = {prefix + "/local_conv_out"};
            activation->output = prefix + "/local_activated";
            configureLinear(model, prefix + "/local_out", prefix + "/local_activated",
                            prefix + "/local_update", cfg.d_model, cfg.d_model, cfg.seq_len);
            model.push(prefix + "/local_residual", "Add", 0);
            auto *residual = model.getLayerByName(prefix + "/local_residual");
            residual->inputs = {ffn_input, prefix + "/local_update"};
            residual->output = prefix + "/local_context";
            ffn_input = prefix + "/local_context";
        }
        if (latent_dim > 0) {
            model.push(prefix + "/latent_norm", "RMSNorm", cfg.d_model);
            if (auto *layer = model.getLayerByName(prefix + "/latent_norm")) {
                layer->inputs = {ffn_input};
                layer->output = prefix + "/latent_norm_out";
                layer->in_features = cfg.d_model;
                layer->eps = cfg.norm_eps;
                layer->affine = true;
                layer->use_bias = false;
            }

            configureLinear(model, prefix + "/latent_down", prefix + "/latent_norm_out",
                            prefix + "/latent_code", cfg.d_model, latent_dim, cfg.seq_len);
            model.push(prefix + "/latent_activation", "SiLU", 0);
            if (auto *layer = model.getLayerByName(prefix + "/latent_activation")) {
                layer->inputs = {prefix + "/latent_code"};
                layer->output = prefix + "/latent_activated";
            }
            configureLinear(model, prefix + "/latent_up", prefix + "/latent_activated",
                            prefix + "/latent_update", latent_dim, cfg.d_model, cfg.seq_len);

            model.push(prefix + "/latent_residual", "Add", 0);
            if (auto *layer = model.getLayerByName(prefix + "/latent_residual")) {
                layer->inputs = {ffn_input, prefix + "/latent_update"};
                layer->output = prefix + "/latent_context";
            }
            ffn_input = prefix + "/latent_context";
        }

        model.push(prefix + "/ffn_norm", "RMSNorm", cfg.d_model);
        if (auto *layer = model.getLayerByName(prefix + "/ffn_norm")) {
            layer->inputs = {ffn_input};
            layer->output = prefix + "/ffn_norm_out";
            layer->in_features = cfg.d_model;
            layer->eps = cfg.norm_eps;
            layer->affine = true;
            layer->use_bias = false;
        }

        configureLinear(model, prefix + "/gate", prefix + "/ffn_norm_out", prefix + "/gate_pre",
                        cfg.d_model, cfg.mlp_hidden, cfg.seq_len);
        if (!cfg.fused_swiglu) {
            model.push(prefix + "/gate_silu", "SiLU", 0);
            auto *layer = model.getLayerByName(prefix + "/gate_silu");
            layer->inputs = {prefix + "/gate_pre"};
            layer->output = prefix + "/gate_out";
        }
        configureLinear(model, prefix + "/up", prefix + "/ffn_norm_out", prefix + "/up_out",
                        cfg.d_model, cfg.mlp_hidden, cfg.seq_len);
        model.push(prefix + "/swiglu", cfg.fused_swiglu ? "SwiGLU" : "Multiply", 0);
        if (auto *layer = model.getLayerByName(prefix + "/swiglu")) {
            layer->inputs = {prefix + (cfg.fused_swiglu ? "/gate_pre" : "/gate_out"),
                             prefix + "/up_out"};
            layer->output = prefix + "/swiglu_out";
            layer->in_features = layer->out_features = layer->embed_dim = cfg.mlp_hidden;
            layer->seq_len = cfg.seq_len;
        }
        configureLinear(model, prefix + "/down", prefix + "/swiglu_out", prefix + "/ffn_out",
                        cfg.mlp_hidden, cfg.d_model, cfg.seq_len);

        model.push(prefix + "/ffn_residual", "Add", 0);
        if (auto *layer = model.getLayerByName(prefix + "/ffn_residual")) {
            layer->inputs = {ffn_input, prefix + "/ffn_out"};
            layer->output = prefix + "/output";
        }
        x = prefix + "/output";
    }

    // Each refinement sees the current causal context only. The decision gate
    // learns how much of the proposed update improves next-token prediction.
    for (int step = 0; step < cfg.reflection_steps; ++step) {
        const std::string prefix = "causal_lm/reflection" + std::to_string(step + 1);
        model.push(prefix + "/norm", "RMSNorm", cfg.d_model);
        auto *norm = model.getLayerByName(prefix + "/norm");
        norm->inputs = {x};
        norm->output = prefix + "/normalized";
        norm->in_features = cfg.d_model;
        norm->eps = cfg.norm_eps;
        norm->affine = true;
        norm->use_bias = false;
        configureLinear(model, prefix + "/proposal_in", norm->output, prefix + "/proposal_pre",
                        cfg.d_model, cfg.mlp_hidden, cfg.seq_len);
        model.push(prefix + "/activation", "SiLU", 0);
        auto *activation = model.getLayerByName(prefix + "/activation");
        activation->inputs = {prefix + "/proposal_pre"};
        activation->output = prefix + "/proposal_hidden";
        configureLinear(model, prefix + "/proposal_out", activation->output, prefix + "/proposal",
                        cfg.mlp_hidden, cfg.d_model, cfg.seq_len);
        configureLinear(model, prefix + "/decision", prefix + "/normalized",
                        prefix + "/decision_logits", cfg.d_model, cfg.d_model, cfg.seq_len);
        model.push(prefix + "/decision_gate", "Sigmoid", 0);
        auto *gate = model.getLayerByName(prefix + "/decision_gate");
        gate->inputs = {prefix + "/decision_logits"};
        gate->output = prefix + "/gate";
        model.push(prefix + "/select", "Multiply", 0);
        auto *select = model.getLayerByName(prefix + "/select");
        select->inputs = {prefix + "/proposal", prefix + "/gate"};
        select->output = prefix + "/update";
        model.push(prefix + "/residual", "Add", 0);
        auto *residual = model.getLayerByName(prefix + "/residual");
        residual->inputs = {x, prefix + "/update"};
        residual->output = prefix + "/output";
        x = residual->output;
    }

    model.push("causal_lm/final_norm", "RMSNorm", cfg.d_model);
    if (auto *layer = model.getLayerByName("causal_lm/final_norm")) {
        layer->inputs = {x};
        layer->output = "causal_lm/final_hidden";
        layer->in_features = cfg.d_model;
        layer->eps = cfg.norm_eps;
        layer->affine = true;
        layer->use_bias = false;
    }
    model.push("causal_lm/lm_head", "Linear",
               cfg.tie_word_embeddings ? 0 : checkedMul(cfg.vocab_size, cfg.d_model));
    if (auto *layer = model.getLayerByName("causal_lm/lm_head")) {
        layer->inputs = {"causal_lm/final_hidden"};
        layer->output = "x";
        layer->in_features = cfg.d_model;
        layer->out_features = cfg.vocab_size;
        layer->seq_len = cfg.seq_len;
        layer->use_bias = false;
        if (cfg.tie_word_embeddings)
            layer->shared_weights_from = "causal_lm/token_embedding";
    }
}

bool CausalLMModel::InitVizTips() {
    clearVizTipsRegistry();
    registerVizTip("causal_lm/token_embedding", "Texte / embeddings des tokens");
    const int num_layers = modelConfig.value("num_layers", 0);
    const int latent_dim = modelConfig.value("latent_dim", 0);
    for (int index = 1; index <= num_layers; ++index) {
        const std::string prefix = "causal_lm/block" + std::to_string(index);
        const auto *mixer = getLayerByName(prefix + "/attention");
        registerVizTip(prefix + "/attention", std::string("Contexte causal / ") +
                                                  (mixer ? mixer->type : "attention") + " " +
                                                  std::to_string(index));
        registerVizTip(prefix + "/attn_residual",
                       "Contexte causal / état résiduel " + std::to_string(index));
        if (modelConfig.value("local_conv_kernel", 0) > 0) {
            registerVizTip(prefix + "/local_conv",
                           "Contexte local / convolution causale " + std::to_string(index));
            registerVizTip(prefix + "/local_residual",
                           "Contexte local / état réinjecté " + std::to_string(index));
        }
        if (latent_dim > 0) {
            registerVizTip(prefix + "/latent_down",
                           "Latent / code de contexte " + std::to_string(index));
            registerVizTip(prefix + "/latent_residual",
                           "Latent / contexte réinjecté " + std::to_string(index));
        }
        registerVizTip(prefix + "/swiglu", "Langage / activation SwiGLU " + std::to_string(index));
        registerVizTip(prefix + "/ffn_residual",
                       "Contexte / sortie du bloc " + std::to_string(index));
    }
    registerVizTip("causal_lm/final_norm", "Contexte / représentation finale");
    for (int step = 1; step <= modelConfig.value("reflection_steps", 0); ++step) {
        const auto prefix = "causal_lm/reflection" + std::to_string(step);
        registerVizTip(prefix + "/proposal_out",
                       "Réflexion / proposition de révision " + std::to_string(step));
        registerVizTip(prefix + "/decision_gate",
                       "Décision / porte apprise " + std::to_string(step));
        registerVizTip(prefix + "/residual", "Réflexion / contexte révisé " + std::to_string(step));
    }
    registerVizTip("causal_lm/lm_head", "Texte / logits du vocabulaire");
    return true;
}

bool CausalLMModel::UpdateVizTips(const Layer &layer, VizFrame &frame) {
    const bool registered = Model::UpdateVizTips(layer, frame);
    if (layer.name.rfind("causal_lm/", 0) != 0)
        return registered;

    if (!registered)
        frame.label += " | Causal LM";
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    mimir::viz::TipSections sections = {
        {"Activations du tenseur", frame.tensor_info},
        {"Dimensions / modèle causal",
         "seq_len=" + std::to_string(modelConfig.value("seq_len", 0)) +
             " ; d_model=" + std::to_string(modelConfig.value("d_model", 0)) +
             " ; vocab=" + std::to_string(modelConfig.value("vocab_size", 0)) +
             "\nTemplate : " + (control.declared ? control.name : "legacy")}};
    if (layer.name.find("/attention") != std::string::npos)
        sections.emplace_back("Attention causale",
                              "Accès au token courant et au passé uniquement.");
    if (layer.type_enum == LayerType::GatedDeltaNet) {
        sections.emplace_back(
            "Memoire causale Gated DeltaNet",
            "Recurrence delta apprise, sans acces aux tokens futurs.\nTetes Q/K=" +
                std::to_string(layer.num_kv_heads) +
                " ; tetes V=" + std::to_string(layer.num_heads) + " ; dimensions K/V=" +
                std::to_string(layer.head_dim) + "/" + std::to_string(layer.out_features) +
                " ; convolution causale=" + std::to_string(layer.kernel_size) +
                "\nExecution native selon le runtime selectionne (CPU/Vulkan/OpenCL/CUDA/ROCm) ; pas de cache incremental persistant.");
    } else if (layer.type_enum == LayerType::GatedQueryAttention) {
        sections.emplace_back(
            "Attention complete avec porte",
            "GQA + RMSNorm Q/K + RoPE partiel + porte sigmoid avant projection de sortie.\nTetes Q/KV=" +
                std::to_string(layer.num_heads) + "/" + std::to_string(layer.num_kv_heads) +
                " ; dimension=" + std::to_string(layer.head_dim) +
                " ; fraction RoPE=" + std::to_string(layer.partial_rotary_factor));
    }
    if (layer.name.find("/latent_down") != std::string::npos)
        sections.emplace_back("Code latent par position",
                              "Dimensions : " + std::to_string(modelConfig.value("latent_dim", 0)));
    if (layer.name.find("/latent_residual") != std::string::npos)
        sections.emplace_back("Connexion résiduelle latente",
                              "Code latent réinjecté dans le contexte.");
    if (layer.type_enum == LayerType::CausalDepthwiseConv1d)
        sections.emplace_back("Convolution causale",
                              "Noyau : " + std::to_string(layer.kernel_size) +
                                  " ; dilatation : " + std::to_string(layer.dilation));
    if (layer.name == "causal_lm/lm_head")
        sections.emplace_back(
            "Projection du vocabulaire",
            "Chaque ligne prédit le token suivant. Le tip texte donne le rendu Top-1 du passage.");
    frame.tensor_info = mimir::viz::encodeTipSections(sections);
    return true;
}

const std::vector<float> &CausalLMModel::forwardPassNamedView(
    const std::unordered_map<std::string, std::vector<float>> &float_inputs,
    const std::unordered_map<std::string, std::vector<int>> &int_inputs, bool training) {
    const auto &output = Model::forwardPassNamedView(float_inputs, int_inputs, training);
    if (generating_ || validating_ || !isVizTapsEnabled() ||
        modelConfig.value("viz_taps_suppressed", false))
        return output;

    std::vector<int> input_ids;
    for (const char *key : {"__input__", "seq", "text_ids", "input_ids", "x"}) {
        auto int_it = int_inputs.find(key);
        if (int_it != int_inputs.end()) {
            input_ids = int_it->second;
            break;
        }
        auto float_it = float_inputs.find(key);
        if (float_it != float_inputs.end()) {
            input_ids.reserve(float_it->second.size());
            for (float value : float_it->second) {
                if (!std::isfinite(value)) {
                    input_ids.clear();
                    break;
                }
                input_ids.push_back(static_cast<int>(std::lround(value)));
            }
            if (!input_ids.empty())
                break;
        }
    }

    const int vocab = modelConfig.value("vocab_size", 0);
    const int seq_len = modelConfig.value("seq_len", 0);
    if (input_ids.empty() || vocab < 2 || seq_len < 1 ||
        output.size() < static_cast<size_t>(vocab) * static_cast<size_t>(seq_len)) {
        return output;
    }

    // Keep the complete model sequence in the text statistics. Viz's max-side
    // setting is for visual previews and must not truncate the reported tokens.
    size_t count = std::min(input_ids.size(), static_cast<size_t>(seq_len));
    while (count > 0 && input_ids[count - 1] == getTokenizer().getPadId())
        --count;
    if (count == 0)
        return output;

    const auto target_ids_it = int_inputs.find("target_ids");
    const auto target_mask_it = int_inputs.find("target_mask");
    const bool has_supervision_mask =
        training && target_ids_it != int_inputs.end() && target_ids_it->second.size() >= count &&
        target_mask_it != int_inputs.end() && target_mask_it->second.size() >= count;

    const int padding_idx = modelConfig.value("padding_idx", 0);
    VizFrame frame;
    frame.label = "Texte / contexte causal et prédictions";
    frame.w = static_cast<int>(count);
    frame.h = 1;
    frame.channels = 3;
    frame.pixels.assign(count * 3, 0);
    frame.tensor_sample_channels = 1;

    std::vector<int> visible_context;
    std::vector<int> predicted_next;
    std::vector<int> supervised_targets;
    visible_context.reserve(count);
    predicted_next.reserve(count);
    supervised_targets.reserve(count);
    size_t exact = 0;
    size_t comparable = 0;
    double margin_sum = 0.0;
    size_t margin_count = 0;

    for (size_t position = 0; position < count; ++position) {
        const size_t offset = position * static_cast<size_t>(vocab);
        float best_logit = -std::numeric_limits<float>::infinity();
        float second_logit = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int token_id = 0; token_id < vocab; ++token_id) {
            const float value = output[offset + static_cast<size_t>(token_id)];
            if (!std::isfinite(value))
                continue;
            if (value > best_logit) {
                second_logit = best_logit;
                best_logit = value;
                best_id = token_id;
            } else if (value > second_logit) {
                second_logit = value;
            }
        }
        if (!std::isfinite(best_logit))
            continue;

        visible_context.push_back(input_ids[position]);
        const bool score_position = !has_supervision_mask || target_mask_it->second[position] != 0;
        if (score_position)
            predicted_next.push_back(best_id);
        const double raw_margin =
            std::isfinite(second_logit)
                ? std::max(0.0, static_cast<double>(best_logit) - static_cast<double>(second_logit))
                : 0.0;
        const double margin =
            std::min(raw_margin, static_cast<double>(std::numeric_limits<float>::max()));
        if (score_position) {
            margin_sum += margin;
            ++margin_count;
        }

        const double strength = margin / (1.0 + margin);
        const size_t pixel = position * 3;
        frame.pixels[pixel] = static_cast<uint8_t>(std::lround(220.0 * (1.0 - strength)));
        frame.pixels[pixel + 1] = static_cast<uint8_t>(std::lround(200.0 * strength));
        frame.pixels[pixel + 2] = 45;
        frame.tensor_values.push_back(static_cast<float>(margin));
        frame.tensor_indices.push_back(offset + static_cast<size_t>(best_id));

        if (has_supervision_mask && score_position) {
            const int target_id = target_ids_it->second[position];
            supervised_targets.push_back(target_id);
            ++comparable;
            exact += best_id == target_id ? 1u : 0u;
        } else if (!has_supervision_mask && position + 1 < count &&
                   input_ids[position + 1] != padding_idx) {
            ++comparable;
            exact += best_id == input_ids[position + 1] ? 1u : 0u;
        }
    }

    const double mean_margin = margin_count ? margin_sum / static_cast<double>(margin_count) : 0.0;
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    last_pass_prompt_ = getTokenizer().decode(visible_context);
    last_pass_top1_ = getTokenizer().decode(predicted_next);
    mimir::viz::TipSections sections = {
        {"Passage causal", std::string(training ? "Entraînement" : "Inférence") +
                               "\nTemplate : " + (control.declared ? control.name : "legacy")},
        {"Entrée du passage", last_pass_prompt_},
        {"TOP-1 / rendu obtenu",
         last_pass_top1_ + (has_supervision_mask
                                ? "\nArgmax des positions supervisées du passage."
                                : "\nArgmax de chaque position visible du passage.")},
        {"Accord TOP-1", std::to_string(exact) + "/" + std::to_string(comparable)},
        {"Marge TOP-1 / TOP-2",
         std::to_string(mean_margin) + "\nRouge : faible ; vert : forte. Différence de logits."}};
    if (has_supervision_mask)
        sections.insert(sections.begin() + 3,
                        {"Cibles supervisées", getTokenizer().decode(supervised_targets)});
    frame.tensor_info = mimir::viz::encodeTipSections(sections);
    addVizTapFrame(std::move(frame));
    return output;
}

namespace {
int selectLanguageToken(const std::vector<float> &logits,
                        const CausalLMModel::GenerationOptions &options, std::mt19937 &rng,
                        CausalLMModel::GenerationStepTrace *trace = nullptr) {
    if (logits.empty())
        throw std::invalid_argument("CausalLMModel: empty next-token logits");
    if (!std::isfinite(options.temperature) || options.temperature < 0.0f ||
        !std::isfinite(options.top_p) || options.top_p <= 0.0f || options.top_p > 1.0f ||
        options.top_k < 0) {
        throw std::invalid_argument("CausalLMModel: invalid sampling options");
    }
    std::vector<std::pair<int, float>> candidates;
    candidates.reserve(logits.size());
    for (size_t index = 0; index < logits.size(); ++index) {
        if (std::isfinite(logits[index]))
            candidates.emplace_back(static_cast<int>(index), logits[index]);
    }
    if (candidates.empty())
        throw std::runtime_error("CausalLMModel: all next-token logits are non-finite");
    std::sort(candidates.begin(), candidates.end(), [](const auto &left, const auto &right) {
        if (left.second != right.second)
            return left.second > right.second;
        return left.first < right.first;
    });
    if (trace) {
        const auto bounds = std::minmax_element(logits.begin(), logits.end());
        trace->first_step_logits_min = *bounds.first;
        trace->first_step_logits_max = *bounds.second;
        for (size_t i = 0; i < std::min<size_t>(10, candidates.size()); ++i)
            trace->first_step_top10_ids.push_back(candidates[i].first);
        trace->first_step_top10_probabilities.assign(trace->first_step_top10_ids.size(), 0.0);
    }
    if (options.temperature == 0.0f) {
        if (trace)
            trace->first_step_top10_probabilities.front() = 1.0;
        return candidates.front().first;
    }
    if (options.top_k > 0 && candidates.size() > static_cast<size_t>(options.top_k))
        candidates.resize(static_cast<size_t>(options.top_k));

    const double maximum = static_cast<double>(candidates.front().second) / options.temperature;
    std::vector<double> weights;
    weights.reserve(candidates.size());
    double total = 0.0;
    for (const auto &candidate : candidates) {
        const double weight =
            std::exp(static_cast<double>(candidate.second) / options.temperature - maximum);
        weights.push_back(weight);
        total += weight;
    }
    if (options.top_p < 1.0f) {
        size_t retained = 0;
        double cumulative = 0.0;
        for (; retained < weights.size(); ++retained) {
            cumulative += weights[retained] / total;
            if (cumulative >= options.top_p) {
                ++retained;
                break;
            }
        }
        retained = std::max<size_t>(1, std::min(retained, weights.size()));
        candidates.resize(retained);
        weights.resize(retained);
    }
    std::discrete_distribution<size_t> sample(weights.begin(), weights.end());
    if (trace) {
        // Use the exact distribution used for the draw, after top-k/top-p.
        const auto probabilities = sample.probabilities();
        for (size_t i = 0;
             i < std::min(probabilities.size(), trace->first_step_top10_probabilities.size()); ++i)
            trace->first_step_top10_probabilities[i] = probabilities[i];
    }
    return candidates[sample(rng)].first;
}
} // namespace

std::vector<int> CausalLMModel::generateFromTokenContext(std::vector<int> context,
                                                         const GenerationOptions &options) {
    if (options.max_new_tokens < 0 || options.max_thinking_tokens < 0)
        throw std::invalid_argument("CausalLMModel: token budgets must be non-negative");
    const size_t vocab_size = static_cast<size_t>(cfg_.vocab_size);
    const int pad_id = getTokenizer().getPadId();
    const int bos_id = getTokenizer().getBosId();
    const int eos_id = getTokenizer().getEosId();
    const int stop_id = options.stop_id >= 0 ? options.stop_id : eos_id;
    if (bos_id < 0 || eos_id < 0 || pad_id < 0)
        throw std::runtime_error("CausalLMModel: tokenizer is missing BOS, EOS or PAD");
    if (context.empty())
        context.push_back(bos_id);
    if (context.front() != bos_id)
        context.insert(context.begin(), bos_id);
    while (context.size() > 1 && context.back() == eos_id)
        context.pop_back();

    if (static_cast<size_t>(options.max_new_tokens) >
        std::numeric_limits<size_t>::max() - context.size())
        throw std::length_error("CausalLMModel: prompt plus generation length overflows size_t");
    const size_t runtime_seq_len = context.size() + static_cast<size_t>(options.max_new_tokens);
    if (runtime_seq_len > static_cast<size_t>(std::numeric_limits<int>::max()) || vocab_size == 0 ||
        runtime_seq_len > static_cast<size_t>(std::numeric_limits<int>::max()) / vocab_size)
        throw std::length_error(
            "CausalLMModel: prompt is too large for the native tensor dimensions");

    std::vector<int> previous_layer_lengths;
    previous_layer_lengths.reserve(getLayers().size());
    for (const auto &layer : getLayers())
        previous_layer_lengths.push_back(layer.seq_len);
    const int previous_config_seq_len = modelConfig.value("seq_len", cfg_.seq_len);
    const int previous_input_dim = modelConfig.value("input_dim", cfg_.seq_len);
    const int previous_output_dim = modelConfig.value("output_dim", cfg_.seq_len * cfg_.vocab_size);
    auto apply_sequence_shape = [&](int sequence_length) {
        for (auto &layer : getMutableLayers()) {
            if (layer.seq_len > 0)
                layer.seq_len = sequence_length;
        }
        modelConfig["seq_len"] = sequence_length;
        modelConfig["input_dim"] = sequence_length;
        modelConfig["output_dim"] = sequence_length * cfg_.vocab_size;
        static_plan_.built = false;
        static_plan_.runtime_scan_dumped = false;
    };
    auto restore_sequence_shape = [&]() {
        auto &layers = getMutableLayers();
        for (size_t index = 0; index < layers.size() && index < previous_layer_lengths.size();
             ++index)
            layers[index].seq_len = previous_layer_lengths[index];
        modelConfig["seq_len"] = previous_config_seq_len;
        modelConfig["input_dim"] = previous_input_dim;
        modelConfig["output_dim"] = previous_output_dim;
        static_plan_.built = false;
        static_plan_.runtime_scan_dumped = false;
    };

    std::mt19937 rng(static_cast<uint32_t>(options.seed));
    std::vector<int> generated;
    generated.reserve(static_cast<size_t>(options.max_new_tokens) + 1);
    const size_t prompt_length = context.size();
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    std::string control_phase = control.initialPhase();
    for (const auto &role : {"reflect", "assistant", "final"})
        if (!control.token(role).empty() && getTokenizer().hasToken(control.token(role)) &&
            context.back() == tokenizeContent(control.token(role)).front())
            control_phase = role;
    const bool started_reflection = control_phase == "reflect";
    std::map<int, std::string> control_ids;
    if (control.declared && !options.raw_prompt) {
        for (const auto &marker : control.tokens)
            if (!getTokenizer().hasToken(marker) || !getTokenizer().isSpecialToken(marker))
                throw std::runtime_error(
                    "Control template token missing from checkpoint tokenizer: " + marker);
        for (size_t id = 0; id < getTokenizer().getVocabSize(); ++id) {
            const auto marker = getTokenizer().getTokenById(static_cast<int>(id));
            if (static_cast<int>(id) != eos_id &&
                Mimir::isCausalControlToken(getTokenizer(), marker))
                control_ids.emplace(static_cast<int>(id), marker);
        }
    }
    const bool previous_generating = generating_;
    generating_ = true;
    const auto prompt_ids = context;
    size_t completion_tokens = 0;
    size_t reflection_tokens = 0;
    const size_t reflection_budget = static_cast<size_t>(
        std::min(options.max_thinking_tokens, std::max(0, options.max_new_tokens - 2)));
    apply_sequence_shape(static_cast<int>(runtime_seq_len));
    clearKVCache();
    try {
        if (options.token_trace)
            options.token_trace(true, context);
        for (int step = 0; step < options.max_new_tokens; ++step) {
            std::vector<int> input = context;
            input.resize(runtime_seq_len, pad_id);
            const std::unordered_map<std::string, std::vector<int>> int_inputs = {
                {"__input__", input}};
            const auto &logits = forwardPassNamedView({}, int_inputs, false);
            const size_t expected = runtime_seq_len * vocab_size;
            if (logits.size() != expected)
                throw std::runtime_error(
                    "CausalLMModel: generation logits have an invalid dynamic shape");
            const size_t offset = (context.size() - 1) * vocab_size;
            std::vector<float> next_logits(vocab_size);
            std::copy_n(logits.begin() + static_cast<std::ptrdiff_t>(offset), vocab_size,
                        next_logits.begin());
            const auto raw_bounds = std::minmax_element(next_logits.begin(), next_logits.end());
            const float raw_min = *raw_bounds.first, raw_max = *raw_bounds.second;
            if (control.declared && !options.raw_prompt) {
                for (const auto &entry : control_ids)
                    if (!control.allows(control_phase, entry.second) ||
                        (entry.second == control.token("reflect") &&
                         (!options.thinking || step >= options.max_new_tokens - 2)))
                        next_logits[static_cast<size_t>(entry.first)] =
                            -std::numeric_limits<float>::infinity();
                if (bos_id >= 0 && static_cast<size_t>(bos_id) < vocab_size)
                    next_logits[static_cast<size_t>(bos_id)] =
                        -std::numeric_limits<float>::infinity();
                if (pad_id >= 0 && static_cast<size_t>(pad_id) < vocab_size)
                    next_logits[static_cast<size_t>(pad_id)] =
                        -std::numeric_limits<float>::infinity();
            }
            // Reflection consumes its own generated text as causal context. The
            // controller bounds that phase and records forced boundaries explicitly.
            int forced_id = -1;
            const bool reflecting =
                control.declared && !options.raw_prompt && control_phase == "reflect";
            if (reflecting) {
                next_logits[static_cast<size_t>(eos_id)] = -std::numeric_limits<float>::infinity();
                if (stop_id >= 0 && static_cast<size_t>(stop_id) < vocab_size)
                    next_logits[static_cast<size_t>(stop_id)] =
                        -std::numeric_limits<float>::infinity();
                if (reflection_tokens >= reflection_budget || step >= options.max_new_tokens - 2) {
                    for (const auto &marker : control.tokens)
                        if (control.allows(control_phase, marker)) {
                            forced_id = tokenizeContent(marker).front();
                            break;
                        }
                    if (forced_id < 0)
                        throw std::runtime_error(
                            "Reflection template has no forward output boundary");
                    std::fill(next_logits.begin(), next_logits.end(),
                              -std::numeric_limits<float>::infinity());
                    next_logits[static_cast<size_t>(forced_id)] = 0.f;
                }
            }
            GenerationStepTrace trace;
            const int token_id = selectLanguageToken(
                next_logits, options, rng, options.step_trace && step == 0 ? &trace : nullptr);
            trace.forced_control = forced_id >= 0;
            if (reflecting && control_ids.find(token_id) == control_ids.end())
                ++reflection_tokens;
            if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size)
                throw std::runtime_error("CausalLMModel: sampled token outside vocabulary");
            ++completion_tokens;
            if (options.token_trace)
                options.token_trace(false, {token_id});
            if (options.step_trace) {
                trace.prompt_length = prompt_length;
                trace.logits_position = context.size() - 1;
                trace.selected_token_id = token_id;
                trace.control_phase =
                    control.declared && !options.raw_prompt ? control_phase : "unrestricted";
                if (step == 0) {
                    trace.first_step_logits_min = raw_min;
                    trace.first_step_logits_max = raw_max;
                }
                options.step_trace(trace);
            }
            const auto selected_control = control_ids.find(token_id);
            if (selected_control != control_ids.end())
                control.advance(control_phase, selected_control->second);
            if (token_id == eos_id) {
                generated.push_back(eos_id);
                break;
            }
            if (token_id == stop_id)
                break;
            generated.push_back(token_id);
            context.push_back(token_id);
        }
    } catch (...) {
        restore_sequence_shape();
        generating_ = previous_generating;
        clearKVCache();
        throw;
    }
    restore_sequence_shape();
    generating_ = previous_generating;
    clearKVCache();
    auto &usage = modelConfig["token_usage"];
    if (!usage.is_object())
        usage = json::object();
    usage["last_request"] = {{"prompt_tokens", prompt_length},
                             {"completion_tokens", completion_tokens},
                             {"total_tokens", prompt_length + completion_tokens},
                             {"reasoning_tokens", reflection_tokens}};
    usage["prompt_tokens"] = usage.value("prompt_tokens", uint64_t{0}) + prompt_length;
    usage["completion_tokens"] = usage.value("completion_tokens", uint64_t{0}) + completion_tokens;
    usage["total_tokens"] =
        usage.value("prompt_tokens", uint64_t{0}) + usage.value("completion_tokens", uint64_t{0});
    usage["requests"] = usage.value("requests", uint64_t{0}) + 1;
    if (generated.empty() || generated.back() != eos_id)
        generated.push_back(eos_id);
    if (isVizTapsEnabled() && !validating_) {
        VizFrame frame;
        frame.label = "Texte / génération causale";
        frame.w = static_cast<int>(std::max<size_t>(1, generated.size()));
        frame.h = 1;
        frame.channels = 1;
        frame.pixels.assign(static_cast<size_t>(frame.w), 160);
        frame.tensor_info = mimir::viz::encodeTipSections(
            {{"Contrôle", (control.declared ? control.name : "legacy") +
                              " / phase terminale : " + control_phase},
             {"Consommation de tokens",
              "Entrée : " + std::to_string(prompt_length) +
                  " ; sortie : " + std::to_string(completion_tokens) +
                  " ; total : " + std::to_string(prompt_length + completion_tokens) +
                  " ; réflexion (incluse) : " + std::to_string(reflection_tokens)},
             {"Entrée effective", getTokenizer().decode(prompt_ids)},
             {"Sortie réellement générée", getTokenizer().decode(generated)},
             {"Réponse finale",
              getTokenizer().decode(options.raw_prompt
                                        ? generated
                                        : controlResponse(generated, getTokenizer(), modelConfig,
                                                          started_reflection))},
             {"Budget de réflexion", std::to_string(reflection_tokens) + " tokens ; plafond " +
                                         std::to_string(reflection_budget)}});
        addVizTapFrame(std::move(frame));
        text_previews_.push_back(
            {getTokenizer().decode(prompt_ids), getTokenizer().decode(generated), "",
             "Génération autorégressive / template " + (control.declared ? control.name : "legacy"),
             false});
        if (text_previews_.size() > 16)
            text_previews_.erase(text_previews_.begin());
    }
    return generated;
}

std::vector<int> CausalLMModel::generateTokenIds(const std::string &prompt,
                                                 const GenerationOptions &options) {
    const Tokenizer &tokenizer = getTokenizer();
    if (options.raw_prompt)
        return generateFromTokenContext(tokenizeContent(prompt), options);
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    const std::string system_prompt = !options.use_system_prompt ? std::string()
                                      : options.system_prompt.empty()
                                          ? modelConfig.value("system_prompt", std::string())
                                          : options.system_prompt;
    if (control.declared)
        return generateFromTokenContext(
            tokenizeContent(controlSystemPrompt(system_prompt, control, options.use_system_prompt) +
                            controlUserPrompt(prompt, control, options.thinking)),
            options);
    const bool use_control_tokens = hasCausalControlTokens(tokenizer);
    std::string conditioned_prompt;
    if (use_control_tokens) {
        conditioned_prompt = (options.use_system_prompt ? "<SYSTEM>" + system_prompt + "\n" : "") +
                             "<USER>" + prompt + "\n<ASSISTANT>";
    } else {
        conditioned_prompt = (options.use_system_prompt ? "Système: " + system_prompt + "\n" : "") +
                             "Utilisateur: " + prompt + "\nAssistante:";
    }
    conditioned_prompt = formatCausalPrompt(decorateContext(conditioned_prompt), use_control_tokens,
                                            options.use_system_prompt);
    std::vector<int> prompt_ids = tokenizeContent(conditioned_prompt);
    std::vector<int> context;
    context.reserve(prompt_ids.size() + 1);
    context.push_back(tokenizer.getBosId());
    context.insert(context.end(), prompt_ids.begin(), prompt_ids.end());
    return generateFromTokenContext(std::move(context), options);
}

std::string CausalLMModel::generateText(const std::string &prompt,
                                        const GenerationOptions &options) {
    auto tokens = generateTokenIds(prompt, options);
    if (options.raw_prompt) {
        while (!tokens.empty() && tokens.back() == getTokenizer().getEosId())
            tokens.pop_back();
    } else
        tokens = controlResponse(
            std::move(tokens), getTokenizer(), modelConfig,
            options.thinking &&
                Mimir::CausalControlTemplate::fromModel(modelConfig).reflectionBeforeAssistant());
    return getTokenizer().decode(tokens);
}

void CausalLMModel::loadConversationMemory(const std::string &memory_path) {
    if (conversation_memory_path_ == memory_path)
        return;
    conversation_memory_path_ = memory_path;
    conversation_memory_.clear();
    if (memory_path.empty())
        return;
    std::ifstream input(memory_path, std::ios::binary);
    if (!input)
        return;
    try {
        json saved;
        input >> saved;
        if (!saved.is_object() || !saved.contains("turns") || !saved["turns"].is_array())
            return;
        for (const auto &turn : saved["turns"]) {
            if (!turn.is_object() || !turn.contains("user") || !turn.contains("assistant") ||
                !turn["user"].is_string() || !turn["assistant"].is_string())
                continue;
            conversation_memory_.push_back(
                {turn["user"].get<std::string>(), turn["assistant"].get<std::string>()});
        }
    } catch (...) {
        conversation_memory_.clear();
    }
}

void CausalLMModel::saveConversationMemory() const {
    if (conversation_memory_path_.empty())
        return;
    const std::filesystem::path path(conversation_memory_path_);
    std::error_code error;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), error);
        if (error)
            throw std::runtime_error("CausalLMModel: cannot create memory directory: " +
                                     error.message());
    }
    json saved = json::object();
    saved["version"] = 1;
    saved["turns"] = json::array();
    for (const auto &turn : conversation_memory_) {
        saved["turns"].push_back({{"user", turn.user}, {"assistant", turn.assistant}});
    }
    const auto temporary = path.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            throw std::runtime_error("CausalLMModel: cannot write conversation memory");
        output << saved.dump(2) << '\n';
        if (!output)
            throw std::runtime_error("CausalLMModel: memory write failed");
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(path, error);
        error.clear();
        std::filesystem::rename(temporary, path, error);
    }
    if (error)
        throw std::runtime_error("CausalLMModel: cannot replace conversation memory: " +
                                 error.message());
}

std::string CausalLMModel::chat(const std::string &user_message, const std::string &memory_path,
                                const GenerationOptions &options) {
    if (options.raw_prompt)
        return generateText(user_message, options);
    std::string resolved_memory_path = memory_path;
    if (options.use_memory && resolved_memory_path.empty()) {
        const std::string directory =
            modelConfig.value("checkpoint_dir", std::string("checkpoints/causal_lm"));
        resolved_memory_path =
            (std::filesystem::path(directory) / "conversation_memory.json").string();
    }
    if (options.use_memory)
        loadConversationMemory(resolved_memory_path);
    else
        conversation_memory_.clear();

    const std::string system_prompt = !options.use_system_prompt ? std::string()
                                      : options.system_prompt.empty()
                                          ? modelConfig.value("system_prompt", std::string())
                                          : options.system_prompt;
    const auto control = Mimir::CausalControlTemplate::fromModel(modelConfig);
    const bool use_control_tokens = hasCausalControlTokens(getTokenizer());
    std::ostringstream prompt;
    if (control.declared) {
        prompt << controlSystemPrompt(system_prompt, control, options.use_system_prompt);
        for (const auto &turn : conversation_memory_) {
            prompt << controlUserPrompt(turn.user, control);
            if (control.mode != "plain")
                prompt << control.token("final");
            prompt << turn.assistant << "<EOS>\n";
        }
        prompt << controlUserPrompt(user_message, control, options.thinking);
    } else if (use_control_tokens) {
        if (options.use_system_prompt)
            prompt << "<SYSTEM>" << system_prompt << '\n';
        for (const auto &turn : conversation_memory_) {
            prompt << "<USER>" << turn.user << "\n<ASSISTANT><FINAL>" << turn.assistant
                   << "<EOS>\n";
        }
        prompt << "<USER>" << user_message << "\n<ASSISTANT>";
    } else {
        if (!system_prompt.empty())
            prompt << "Système: " << system_prompt << '\n';
        for (const auto &turn : conversation_memory_) {
            prompt << "Utilisateur: " << turn.user << '\n'
                   << "Assistante: " << turn.assistant << '\n';
        }
        prompt << "Utilisateur: " << user_message << "\nAssistante:";
    }
    std::string serialized_prompt =
        control.declared ? formatTrainingPrompt(prompt.str())
                         : formatCausalPrompt(decorateContext(prompt.str()), use_control_tokens,
                                              options.use_system_prompt);
    const std::vector<int> encoded_context = tokenizeContent(serialized_prompt);
    std::vector<int> context;
    context.reserve(encoded_context.size() + 1);
    context.push_back(getTokenizer().getBosId());
    context.insert(context.end(), encoded_context.begin(), encoded_context.end());
    const std::vector<int> response_ids = generateFromTokenContext(std::move(context), options);
    const std::string response = getTokenizer().decode(
        controlResponse(response_ids, getTokenizer(), modelConfig,
                        options.thinking && control.reflectionBeforeAssistant()));

    if (options.use_memory) {
        conversation_memory_.push_back({user_message, response});
        saveConversationMemory();
    }
    return response;
}

void CausalLMModel::resetConversationMemory(const std::string &memory_path) {
    std::string resolved_memory_path = memory_path;
    if (resolved_memory_path.empty()) {
        const std::string directory =
            modelConfig.value("checkpoint_dir", std::string("checkpoints/causal_lm"));
        resolved_memory_path =
            (std::filesystem::path(directory) / "conversation_memory.json").string();
    }
    conversation_memory_path_ = resolved_memory_path;
    conversation_memory_.clear();
    saveConversationMemory();
}

size_t CausalLMModel::conversationMemorySize(const std::string &memory_path) {
    std::string resolved_memory_path = memory_path;
    if (resolved_memory_path.empty()) {
        const std::string directory =
            modelConfig.value("checkpoint_dir", std::string("checkpoints/causal_lm"));
        resolved_memory_path =
            (std::filesystem::path(directory) / "conversation_memory.json").string();
    }
    loadConversationMemory(resolved_memory_path);
    return conversation_memory_.size();
}
