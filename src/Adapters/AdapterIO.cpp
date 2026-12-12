#include "LowRankAdapter.hpp"
#include "../Model.hpp"
#include "../Serialization/CheckpointFileIO.hpp"
#include "../Serialization/CheckpointState.hpp"
#include "../Serialization/LayerMetadata.hpp"
#include "../Sha256.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using json = nlohmann::json;
using Adapter = Mimir::Adapters::LowRankAdapter;
constexpr size_t maximum_header = 16 * 1024 * 1024;

size_t checkedProduct(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::runtime_error("Adapter tensor size overflow");
    return a * b;
}

size_t sizeValue(const json &value) {
    if (!value.is_number_integer() ||
        (value.is_number_integer() && !value.is_number_unsigned() && value.get<int64_t>() < 0))
        throw std::runtime_error("Invalid adapter size or offset");
    const uint64_t number = value.get<uint64_t>();
    if (number > std::numeric_limits<size_t>::max())
        throw std::runtime_error("Adapter size exceeds address space");
    return static_cast<size_t>(number);
}

json parseUnique(const std::string &encoded) {
    std::vector<std::set<std::string>> keys;
    return json::parse(encoded, [&](int, json::parse_event_t event, json &value) {
        if (event == json::parse_event_t::object_start)
            keys.emplace_back();
        if (event == json::parse_event_t::key &&
            !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("Duplicate adapter JSON key");
        if (event == json::parse_event_t::object_end)
            keys.pop_back();
        return true;
    });
}

void hashBytes(SHA256 &hash, const void *data, size_t bytes) {
    const auto *cursor = static_cast<const unsigned char *>(data);
    while (bytes) {
        const auto count = static_cast<unsigned>(std::min<size_t>(bytes, 1024 * 1024));
        hash.update(cursor, count);
        cursor += count;
        bytes -= count;
    }
}

bool littleEndian() {
    const uint32_t one = 1;
    return *reinterpret_cast<const unsigned char *>(&one) == 1;
}

// Persist and hash IEEE float32 in canonical little-endian order on every host.
template <class Consumer> void floatBytes(const float *values, size_t count, Consumer consume) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "Adapters require IEEE float32");
    if (littleEndian()) {
        consume(values, checkedProduct(count, sizeof(float)));
        return;
    }
    std::array<unsigned char, 4096> buffer{};
    while (count) {
        const size_t part = std::min(count, buffer.size() / sizeof(float));
        for (size_t i = 0; i < part; ++i) {
            uint32_t bits;
            std::memcpy(&bits, values + i, sizeof(bits));
            for (unsigned j = 0; j < 4; ++j)
                buffer[i * 4 + j] = static_cast<unsigned char>(bits >> (j * 8));
        }
        consume(buffer.data(), part * sizeof(float));
        values += part;
        count -= part;
    }
}

std::string finishHash(SHA256 &hash) {
    unsigned char digest[SHA256::DIGEST_SIZE];
    hash.final(digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(sizeof(digest) * 2);
    for (unsigned char byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

std::string floatHash(const std::vector<float> &values) {
    SHA256 hash;
    hash.init();
    floatBytes(values.data(), values.size(),
               [&](const void *data, size_t count) { hashBytes(hash, data, count); });
    return finishHash(hash);
}

void requireFinite(const std::vector<float> &values) {
    if (std::any_of(values.begin(), values.end(),
                    [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("Non-finite adapter tensor");
}

struct Tensor {
    std::vector<size_t> shape;
    size_t begin = 0, end = 0;
};

std::map<std::string, size_t> parameterSizes(const std::vector<Adapter> &adapters) {
    std::map<std::string, size_t> result;
    for (const auto &adapter : adapters) {
        const auto prefix = "@adapter/" + adapter.layer_name + "/" + adapter.component + "/";
        if (!result.emplace(prefix + "A", adapter.a.size()).second ||
            !result.emplace(prefix + "B", adapter.b.size()).second)
            throw std::runtime_error("Duplicate adapter parameter identity");
        if (adapter.dora)
            result.emplace(prefix + "magnitude", adapter.magnitude.size());
    }
    return result;
}

// This validates against the prospective state, before installAdapters mutates
// model buffers. Runtime pointer keys are deliberately absent from the file.
void validateOptimizer(const Optimizer &opt, const json &metadata,
                       const std::vector<Adapter> &adapters) {
    if (metadata.value("schema_version", 0) != 2 ||
        metadata.value("state_layout", std::string{}) != "canonical_m_v_v1" ||
        metadata.value("state_dtype", std::string{}) != "F32")
        throw std::runtime_error("Unsupported adapter optimizer state");
    json moments = json::array();
    if (opt.usesFirstMoment())
        moments.push_back("m");
    if (opt.usesSecondMoment())
        moments.push_back("v");
    if (metadata.at("active_moments") != moments)
        throw std::runtime_error("Adapter optimizer active moments mismatch");
    const auto sizes = parameterSizes(adapters);
    size_t total = 0;
    std::set<std::string> seen;
    for (const auto &entry : opt.parameter_layout) {
        const auto found = sizes.find(entry.name);
        if (found == sizes.end() || entry.size != found->second || !entry.size ||
            entry.offset != total || !seen.insert(entry.name).second ||
            entry.size > std::numeric_limits<size_t>::max() - total)
            throw std::runtime_error("Adapter optimizer parameter layout mismatch");
        total += entry.size;
    }
    if (opt.m.size() != (opt.usesFirstMoment() ? total : 0) ||
        opt.v.size() != (opt.usesSecondMoment() ? total : 0) ||
        opt.m.size() != metadata.at("state_sizes").value("m", size_t{0}) ||
        opt.v.size() != metadata.at("state_sizes").value("v", size_t{0}))
        throw std::runtime_error("Adapter optimizer tensor size mismatch");
    if (!(opt.eps > 0) || !std::isfinite(opt.eps) || !std::isfinite(opt.beta1) ||
        !std::isfinite(opt.beta2) || !std::isfinite(opt.weight_decay) ||
        !std::isfinite(opt.initial_lr) || !std::isfinite(opt.min_lr))
        throw std::runtime_error("Invalid adapter optimizer settings");
    requireFinite(opt.m);
    requireFinite(opt.v);
}
} // namespace

namespace Mimir::Adapters {
std::string baseFingerprint(const Model &model) {
    SHA256 hash;
    hash.init();
    const std::string schema = "mimir_adapter_base_v1";
    hashBytes(hash, schema.data(), schema.size());
    for (const auto &layer : model.getLayers()) {
        json topology = json::object();
        Serialization::LayerMetadata::writeCommon(topology, layer);
        // Sequence/input shapes and running statistics may evolve during a run.
        // The parameter geometry, routing, operation and initial weights may not.
        for (const char *key :
             {"seq_len", "seq_text", "input_height", "input_width", "input_depth", "input_time",
              "output_height", "output_width", "output_depth", "output_time", "input_spatial_shape",
              "running_mean", "running_var"})
            topology.erase(key);
        const auto encoded = topology.dump();
        const auto length = std::to_string(encoded.size()) + ":";
        hashBytes(hash, length.data(), length.size());
        hashBytes(hash, encoded.data(), encoded.size());
        const Layer *owner = &layer;
        std::set<std::string> visited;
        while (!owner->shared_weights_from.empty()) {
            if (!visited.insert(owner->name).second)
                throw std::runtime_error("Cyclic base parameter sharing");
            const auto found = std::find_if(model.getLayers().begin(), model.getLayers().end(),
                                            [&](const Layer &candidate) {
                                                return candidate.name == owner->shared_weights_from;
                                            });
            if (found == model.getLayers().end())
                throw std::runtime_error("Missing base parameter owner");
            owner = &*found;
        }
        const size_t count = owner->getWeightsSize();
        const float *weights = owner->getWeights();
        if (count && !weights)
            throw std::runtime_error("Base model weights unavailable: " + layer.name);
        std::vector<const LowRankAdapter *> segments;
        for (const auto &adapter : model.getAdapters())
            if (adapter.layer_name == owner->name)
                segments.push_back(&adapter);
        std::sort(segments.begin(), segments.end(),
                  [](const auto *a, const auto *b) { return a->offset < b->offset; });
        size_t cursor = 0;
        auto consume = [&](const float *values, size_t number) {
            floatBytes(values, number,
                       [&](const void *data, size_t bytes) { hashBytes(hash, data, bytes); });
        };
        for (const auto *segment : segments) {
            if (segment->offset < cursor || segment->offset > count ||
                segment->base.size() > count - segment->offset)
                throw std::runtime_error("Invalid active adapter base layout");
            if (segment->offset > cursor)
                consume(weights + cursor, segment->offset - cursor);
            consume(segment->base.data(), segment->base.size());
            cursor = segment->offset + segment->base.size();
        }
        if (count > cursor)
            consume(weights + cursor, count - cursor);
        if (owner->weight_block)
            owner->weight_block->releaseStreamedPages();
    }
    return finishHash(hash);
}
} // namespace Mimir::Adapters

bool Model::saveAdapter(const std::string &path, bool save_optimizer, std::string *error) {
    try {
        if (!hasAdapters())
            throw std::runtime_error("No active LoRA/DoRA adapter to save");
        json header = json::object();
        json manifest = {{"schema_version", 1},
                         {"base_sha256", Mimir::Adapters::baseFingerprint(*this)},
                         {"blocks", json::array()},
                         {"tensor_sha256", json::object()}};
        size_t offset = 0;
        struct Payload {
            const std::vector<float> *values;
        };
        std::vector<Payload> payloads;
        auto add = [&](const std::string &name, const std::vector<float> &values,
                       std::vector<size_t> shape) {
            requireFinite(values);
            size_t count = 1;
            for (size_t dim : shape)
                count = checkedProduct(count, dim);
            if (!count || count != values.size())
                throw std::runtime_error("Invalid adapter tensor shape");
            const size_t bytes = checkedProduct(count, sizeof(float));
            if (bytes > std::numeric_limits<size_t>::max() - offset)
                throw std::runtime_error("Adapter file size overflow");
            header[name] = {
                {"dtype", "F32"}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
            manifest["tensor_sha256"][name] = floatHash(values);
            offset += bytes;
            payloads.push_back({&values});
        };
        size_t index = 0;
        for (const auto &adapter : getAdapters()) {
            const auto prefix = "adapters/" + std::to_string(index++) + "/";
            manifest["blocks"].push_back({{"layer_name", adapter.layer_name},
                                          {"component", adapter.component},
                                          {"offset", adapter.offset},
                                          {"rows", adapter.rows},
                                          {"cols", adapter.cols},
                                          {"rank", adapter.rank},
                                          {"alpha", adapter.alpha},
                                          {"type", adapter.dora ? "dora" : "lora"},
                                          {"transposed", adapter.transposed},
                                          {"base_sha256", floatHash(adapter.base)}});
            add(prefix + "A", adapter.a, {adapter.rank, adapter.cols});
            add(prefix + "B", adapter.b, {adapter.rows, adapter.rank});
            if (adapter.dora)
                add(prefix + "magnitude", adapter.magnitude, {adapter.rows});
        }
        std::optional<Optimizer> optimizer;
        if (save_optimizer) {
            if (!getSerializedOptimizer())
                throw std::runtime_error(
                    "No serialized adapter optimizer; snapshot the optimizer before saving");
            optimizer = optimizerSnapshot(*getSerializedOptimizer());
            manifest["optimizer"] = Mimir::Serialization::optimizer_metadata(*optimizer);
            validateOptimizer(*optimizer, manifest["optimizer"], getAdapters());
            if (!optimizer->m.empty())
                add("optimizer/m", optimizer->m, {optimizer->m.size()});
            if (!optimizer->v.empty())
                add("optimizer/v", optimizer->v, {optimizer->v.size()});
        }
        header["__metadata__"] = {{"format", "mimir_adapter"},
                                  {"schema_version", "1"},
                                  {"mimir_adapter", manifest.dump()}};
        auto encoded = header.dump();
        encoded.append((8 - encoded.size() % 8) % 8, ' ');
        if (encoded.size() > maximum_header)
            throw std::runtime_error("Adapter header exceeds limit");
        Mimir::Serialization::CheckpointFileIO::StagedFile stage(path);
        std::ofstream output(stage.temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            throw std::runtime_error("Cannot create adapter file: " + path);
        const uint64_t header_size = encoded.size();
        for (unsigned byte = 0; byte < 8; ++byte)
            output.put(static_cast<char>(header_size >> (byte * 8)));
        output.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
        for (const auto &payload : payloads)
            floatBytes(payload.values->data(), payload.values->size(),
                       [&](const void *bytes, size_t count) {
                           const auto *cursor = static_cast<const char *>(bytes);
                           while (count) {
                               const size_t part = std::min<size_t>(count, 1024 * 1024);
                               output.write(cursor, static_cast<std::streamsize>(part));
                               cursor += part;
                               count -= part;
                           }
                       });
        Mimir::Serialization::CheckpointFileIO::closeChecked(output, stage.temporary);
        stage.commit();
        if (error)
            error->clear();
        return true;
    } catch (const std::exception &failure) {
        if (error)
            *error = std::string("Cannot save adapter: ") + failure.what();
        return false;
    }
}

bool Model::loadAdapter(const std::string &path, bool load_optimizer, std::string *error) {
    try {
        if (hasAdapters())
            throw std::runtime_error("Remove or merge the current adapter before loading another");
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input)
            throw std::runtime_error("Cannot open adapter file: " + path);
        const auto length = input.tellg();
        if (length < 8)
            throw std::runtime_error("Truncated adapter file");
        const auto file_size = static_cast<uint64_t>(length);
        input.seekg(0);
        uint64_t header_size = 0;
        for (unsigned byte = 0; byte < 8; ++byte)
            header_size |= uint64_t(static_cast<unsigned char>(input.get())) << (byte * 8);
        if (!header_size || header_size > maximum_header || header_size > file_size - 8)
            throw std::runtime_error("Invalid adapter header length");
        std::string encoded(static_cast<size_t>(header_size), '\0');
        input.read(encoded.data(), static_cast<std::streamsize>(encoded.size()));
        if (!input || encoded.front() != '{')
            throw std::runtime_error("Invalid adapter header");
        const auto header = parseUnique(encoded);
        const auto &metadata = header.at("__metadata__");
        if (!metadata.is_object())
            throw std::runtime_error("Invalid adapter metadata");
        for (const auto &value : metadata.items())
            if (!value.value().is_string())
                throw std::runtime_error("SafeTensors adapter metadata must contain strings");
        if (metadata.value("format", std::string{}) != "mimir_adapter" ||
            metadata.value("schema_version", std::string{}) != "1")
            throw std::runtime_error("Unsupported adapter format (expected native Mimir adapter)");
        const auto manifest = parseUnique(metadata.at("mimir_adapter").get<std::string>());
        if (manifest.value("schema_version", 0) != 1 || !manifest.at("blocks").is_array() ||
            manifest.at("blocks").empty() || !manifest.at("tensor_sha256").is_object())
            throw std::runtime_error("Invalid adapter manifest");
        if (manifest.at("base_sha256").get<std::string>() !=
            Mimir::Adapters::baseFingerprint(*this))
            throw std::runtime_error("Adapter base model fingerprint mismatch");

        const uint64_t data_start = 8 + header_size;
        const uint64_t payload_size = file_size - data_start;
        if (payload_size > std::numeric_limits<size_t>::max())
            throw std::runtime_error("Adapter payload exceeds address space");
        std::map<std::string, Tensor> tensors;
        std::vector<std::pair<size_t, size_t>> ranges;
        for (const auto &item : header.items()) {
            if (item.key() == "__metadata__")
                continue;
            const auto &definition = item.value();
            if (definition.at("dtype") != "F32" || !definition.at("shape").is_array() ||
                definition.at("shape").empty())
                throw std::runtime_error("Adapter tensors must be nonempty F32 arrays");
            Tensor tensor;
            size_t count = 1;
            for (const auto &dim : definition.at("shape")) {
                const auto size = sizeValue(dim);
                if (!size)
                    throw std::runtime_error("Empty adapter tensor dimension");
                tensor.shape.push_back(size);
                count = checkedProduct(count, size);
            }
            const auto &offsets = definition.at("data_offsets");
            if (!offsets.is_array() || offsets.size() != 2)
                throw std::runtime_error("Invalid adapter tensor offsets");
            tensor.begin = sizeValue(offsets[0]);
            tensor.end = sizeValue(offsets[1]);
            if (tensor.end < tensor.begin || tensor.end > payload_size ||
                tensor.end - tensor.begin != checkedProduct(count, sizeof(float)))
                throw std::runtime_error("Truncated or inconsistent adapter tensor");
            ranges.emplace_back(tensor.begin, tensor.end);
            tensors.emplace(item.key(), std::move(tensor));
        }
        std::sort(ranges.begin(), ranges.end());
        size_t covered = 0;
        for (const auto &range : ranges) {
            if (range.first != covered)
                throw std::runtime_error("Adapter tensor overlap or unclaimed payload");
            covered = range.second;
        }
        if (covered != payload_size)
            throw std::runtime_error("Adapter has trailing or missing tensor bytes");
        std::set<std::string> used;
        auto read = [&](const std::string &name, const std::vector<size_t> &shape) {
            const auto found = tensors.find(name);
            if (found == tensors.end() || found->second.shape != shape || !used.insert(name).second)
                throw std::runtime_error("Missing or incompatible adapter tensor: " + name);
            const auto &tensor = found->second;
            std::vector<float> values((tensor.end - tensor.begin) / sizeof(float));
            input.seekg(static_cast<std::streamoff>(data_start + tensor.begin));
            input.read(reinterpret_cast<char *>(values.data()),
                       static_cast<std::streamsize>(tensor.end - tensor.begin));
            if (!input)
                throw std::runtime_error("Cannot read adapter tensor: " + name);
            if (!littleEndian()) {
                for (float &value : values) {
                    const auto *bytes = reinterpret_cast<const unsigned char *>(&value);
                    const uint32_t bits = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
                                          uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
                    std::memcpy(&value, &bits, sizeof(value));
                }
            }
            requireFinite(values);
            if (floatHash(values) != manifest.at("tensor_sha256").at(name).get<std::string>())
                throw std::runtime_error("Adapter tensor checksum mismatch: " + name);
            return values;
        };
        std::vector<Adapter> adapters;
        size_t index = 0;
        for (const auto &block : manifest.at("blocks")) {
            Adapter adapter;
            adapter.layer_name = block.at("layer_name").get<std::string>();
            adapter.component = block.at("component").get<std::string>();
            adapter.offset = sizeValue(block.at("offset"));
            adapter.rows = sizeValue(block.at("rows"));
            adapter.cols = sizeValue(block.at("cols"));
            adapter.rank = sizeValue(block.at("rank"));
            adapter.alpha = block.at("alpha").get<float>();
            if (block.contains("transposed") && !block.at("transposed").is_boolean())
                throw std::runtime_error("Invalid adapter transposed layout flag");
            adapter.transposed = block.value("transposed", false);
            const auto type = block.at("type").get<std::string>();
            if ((type != "lora" && type != "dora") || !adapter.rows || !adapter.cols ||
                !adapter.rank || !(adapter.alpha > 0) || !std::isfinite(adapter.alpha))
                throw std::runtime_error("Invalid adapter type, rank or scale");
            adapter.dora = type == "dora";
            const auto layer =
                std::find_if(getLayers().begin(), getLayers().end(), [&](const Layer &candidate) {
                    return candidate.name == adapter.layer_name;
                });
            const size_t count = checkedProduct(adapter.rows, adapter.cols);
            if (layer == getLayers().end() || !layer->getWeights() ||
                adapter.offset > layer->getWeightsSize() ||
                count > layer->getWeightsSize() - adapter.offset)
                throw std::runtime_error("Adapter target does not fit base model: " +
                                         adapter.layer_name);
            adapter.base.assign(layer->getWeights() + adapter.offset,
                                layer->getWeights() + adapter.offset + count);
            if (floatHash(adapter.base) != block.at("base_sha256").get<std::string>())
                throw std::runtime_error("Adapter target base checksum mismatch");
            const auto prefix = "adapters/" + std::to_string(index++) + "/";
            adapter.a = read(prefix + "A", {adapter.rank, adapter.cols});
            adapter.b = read(prefix + "B", {adapter.rows, adapter.rank});
            if (adapter.dora)
                adapter.magnitude = read(prefix + "magnitude", {adapter.rows});
            adapters.push_back(std::move(adapter));
        }
        std::optional<Optimizer> optimizer;
        if (manifest.contains("optimizer")) {
            optimizer = Mimir::Serialization::optimizer_from_metadata(manifest.at("optimizer"));
            const auto &sizes = manifest.at("optimizer").at("state_sizes");
            const size_t m = sizes.contains("m") ? sizeValue(sizes.at("m")) : 0;
            const size_t v = sizes.contains("v") ? sizeValue(sizes.at("v")) : 0;
            if (m)
                optimizer->m = read("optimizer/m", {m});
            if (v)
                optimizer->v = read("optimizer/v", {v});
            validateOptimizer(*optimizer, manifest.at("optimizer"), adapters);
        } else if (load_optimizer)
            throw std::runtime_error("Adapter contains no optimizer state");
        if (used.size() != tensors.size() || manifest.at("tensor_sha256").size() != tensors.size())
            throw std::runtime_error("Unexpected adapter tensor or checksum");
        // All parsing, compatibility and optimizer checks completed. Installation
        // itself validates target layouts and commits all effective weights once.
        installAdapters(std::move(adapters));
        if (load_optimizer)
            serialized_optimizer_ = std::move(optimizer);
        if (error)
            error->clear();
        return true;
    } catch (const std::exception &failure) {
        if (error)
            *error = std::string("Cannot load adapter: ") + failure.what();
        return false;
    }
}
