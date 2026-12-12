#pragma once

#include "LayerMetadata.hpp"
#include "Serialization.hpp"
#include "../Model.hpp"
#include <cstdio>
#include <limits>
#include <unordered_set>

namespace Mimir::Serialization {

// Loading is infrequent and may fail after touching several components. Keep
// rollback payloads on an anonymous temporary file instead of duplicating model
// weights, encoder embeddings or optimizer moments in RAM. The original model
// instance and parameter addresses remain in place. Architecture replacements
// retain the original vector ownership until commit, without copying weights.
class CheckpointLoadTransaction {
    struct FileCloser {
        void operator()(std::FILE *file) const noexcept {
            if (file)
                std::fclose(file);
        }
    };
    Model &model_;
    std::unique_ptr<std::FILE, FileCloser> journal_;
    json config_, encoder_metadata_;
    std::vector<json> layer_metadata_;
    std::vector<tensor *> layer_blocks_, weight_blocks_;
    std::vector<Layer> replaced_layers_;
    std::vector<tensor> replaced_blocks_;
    bool replaced_topology_ = false;
    std::optional<Tokenizer> tokenizer_;
    std::optional<Optimizer> optimizer_;
    std::string name_, dtype_;
    bool tokenizer_enabled_, encoder_enabled_, distributed_, training_forward_, training_backward_;
    bool save_encoder_ = false, save_optimizer_ = false, had_optimizer_ = false, active_ = false;
    inline static thread_local std::vector<CheckpointLoadTransaction *> active_transactions_;
    void unregister() noexcept {
        const auto found =
            std::find(active_transactions_.begin(), active_transactions_.end(), this);
        if (found != active_transactions_.end())
            active_transactions_.erase(found);
    }

    void writeBytes(const void *data, size_t bytes) {
        const auto *p = static_cast<const unsigned char *>(data);
        while (bytes) {
            const size_t n = std::min<size_t>(bytes, 1024 * 1024);
            if (std::fwrite(p, 1, n, journal_.get()) != n)
                throw std::runtime_error("Cannot write checkpoint rollback journal");
            p += n;
            bytes -= n;
        }
    }
    void readBytes(void *data, size_t bytes) {
        auto *p = static_cast<unsigned char *>(data);
        while (bytes) {
            const size_t n = std::min<size_t>(bytes, 1024 * 1024);
            if (std::fread(p, 1, n, journal_.get()) != n)
                throw std::runtime_error("Cannot read checkpoint rollback journal");
            p += n;
            bytes -= n;
        }
    }
    template <class T> void writeScalar(const T &value) { writeBytes(&value, sizeof(value)); }
    template <class T> T readScalar() {
        T value{};
        readBytes(&value, sizeof(value));
        return value;
    }
    void writeVector(const std::vector<float> &values) {
        writeScalar(values.size());
        writeBytes(values.data(), values.size() * sizeof(float));
    }
    void readVector(std::vector<float> &values) {
        const size_t count = readScalar<size_t>();
        if (count > values.max_size())
            throw std::runtime_error("Invalid rollback vector size");
        values.resize(count);
        readBytes(values.data(), count * sizeof(float));
    }
    static Optimizer metadataCopy(Optimizer &original) {
        // Move only while copying the scalar/layout part, restoring immediately
        // even if an allocation of that small metadata copy fails.
        auto m = std::move(original.m), v = std::move(original.v);
        auto blocks = std::move(original.mv_by_param_ptr);
        try {
            Optimizer result = original;
            original.m = std::move(m);
            original.v = std::move(v);
            original.mv_by_param_ptr = std::move(blocks);
            return result;
        } catch (...) {
            original.m = std::move(m);
            original.v = std::move(v);
            original.mv_by_param_ptr = std::move(blocks);
            throw;
        }
    }

  public:
    CheckpointLoadTransaction(Model &model, const LoadOptions &options)
        : model_(model), tokenizer_enabled_(model.getHasTokenizer()),
          encoder_enabled_(model.getHasEncoder()),
          distributed_(model.distributed_parameters_synced_),
          training_forward_(model.training_forward_started_),
          training_backward_(model.training_backward_started_) {
        // The public serialization API and concrete readers both protect their
        // callers, but nested calls for the same model need only one journal.
        if (std::any_of(active_transactions_.begin(), active_transactions_.end(),
                        [&](const auto *transaction) { return &transaction->model_ == &model; }))
            return;
        config_ = model.modelConfig;
        name_ = model.getModelName();
        dtype_ = model.getDefaultDType();
        for (const auto &layer : model.getLayers()) {
            json metadata;
            LayerMetadata::writeCommon(metadata, layer);
            layer_metadata_.push_back(std::move(metadata));
            layer_blocks_.push_back(layer.weight_block);
        }
        if (options.load_tokenizer && !options.metadata_only)
            tokenizer_.emplace(model.getTokenizer());
        save_encoder_ = options.load_encoder && !options.metadata_only;
        save_optimizer_ = options.load_optimizer && !options.metadata_only;
        if (save_encoder_) {
            encoder_metadata_ = model.getEncoder().to_json();
            // Explicit empty arrays restore absent special embeddings too.
            encoder_metadata_["seq_embedding"] = model.getEncoder().getSeqEmbedding();
            encoder_metadata_["mod_embedding"] = model.getEncoder().getModEmbedding();
            encoder_metadata_["mag_embedding"] = model.getEncoder().getMagEmbedding();
        }
        journal_.reset(std::tmpfile());
        if (!journal_)
            throw std::runtime_error("Cannot create checkpoint rollback journal");
        if (save_encoder_)
            writeVector(model.getEncoder().token_embeddings);
        if (save_optimizer_ && (had_optimizer_ = model.getSerializedOptimizer() != nullptr)) {
            auto &opt = *model.getMutableSerializedOptimizer();
            optimizer_.emplace(metadataCopy(opt));
            writeVector(opt.m);
            writeVector(opt.v);
            writeScalar(opt.mv_by_param_ptr.size());
            for (const auto &block : opt.mv_by_param_ptr) {
                writeScalar(block.first);
                writeVector(block.second.m);
                writeVector(block.second.v);
            }
        }
        if (!options.metadata_only) {
            std::unordered_set<tensor *> seen;
            for (auto *block : layer_blocks_)
                if (block && seen.insert(block).second) {
                    weight_blocks_.push_back(block);
                    block->forEachChunk([&](float *values, size_t, size_t count) {
                        writeBytes(values, count * sizeof(float));
                    });
                    block->releaseStreamedPages();
                }
        }
        if (std::fflush(journal_.get()) != 0)
            throw std::runtime_error("Cannot flush checkpoint rollback journal");
        active_transactions_.push_back(this);
        active_ = true;
    }
    CheckpointLoadTransaction(const CheckpointLoadTransaction &) = delete;
    ~CheckpointLoadTransaction() {
        if (active_)
            rollback(nullptr);
    }
    // Called after the complete external graph has been validated. Moving the
    // owning vectors keeps all original tensor/data addresses alive for rollback.
    static void replaceTopology(Model &model, std::vector<Layer> layers) {
        auto owner =
            std::find_if(active_transactions_.begin(), active_transactions_.end(),
                         [&](const auto *transaction) { return &transaction->model_ == &model; });
        if (owner == active_transactions_.end())
            throw std::logic_error("Architecture replacement requires a checkpoint transaction");
        auto &transaction = **owner;
        if (!transaction.replaced_topology_) {
            transaction.replaced_layers_ = std::move(model.getMutableLayers());
            transaction.replaced_blocks_ = std::move(model.layer_weight_blocks);
            transaction.replaced_topology_ = true;
        } else {
            model.getMutableLayers().clear();
            model.layer_weight_blocks.clear();
        }
        model.getMutableLayers() = std::move(layers);
    }
    void commit() noexcept {
        if (active_) {
            if (replaced_topology_) {
                model_.invalidateGraphCaches();
                if (!save_optimizer_)
                    model_.clearSerializedOptimizer();
            }
            active_ = false;
            unregister();
        }
    }
    bool rollback(std::string *error) noexcept {
        if (!active_)
            return true;
        active_ = false;
        unregister();
        try {
            std::rewind(journal_.get());
            if (replaced_topology_) {
                model_.getMutableLayers() = std::move(replaced_layers_);
                model_.layer_weight_blocks = std::move(replaced_blocks_);
            }
            if (layer_metadata_.empty()) {
                model_.getMutableLayers().clear();
                model_.layer_weight_blocks.clear();
            } else {
                if (model_.getLayers().size() != layer_metadata_.size())
                    throw std::runtime_error("Checkpoint changed an existing layer topology");
                for (size_t i = 0; i < layer_metadata_.size(); ++i) {
                    auto &layer = model_.getMutableLayers()[i];
                    LayerMetadata::readCommon(layer, layer_metadata_[i]);
                    layer.weight_block = layer_blocks_[i];
                }
            }
            if (save_encoder_) {
                auto &enc = model_.getMutableEncoder();
                enc.token_embeddings.clear();
                enc.from_json(encoder_metadata_);
                readVector(enc.token_embeddings);
            }
            if (save_optimizer_) {
                model_.clearSerializedOptimizer();
                if (had_optimizer_) {
                    model_.serialized_optimizer_ = std::move(optimizer_);
                    auto &opt = *model_.getMutableSerializedOptimizer();
                    readVector(opt.m);
                    readVector(opt.v);
                    const size_t count = readScalar<size_t>();
                    for (size_t i = 0; i < count; ++i) {
                        const auto key = readScalar<std::uintptr_t>();
                        auto &block = opt.mv_by_param_ptr[key];
                        readVector(block.m);
                        readVector(block.v);
                    }
                }
            }
            for (auto *block : weight_blocks_) {
                block->forEachChunk([&](float *values, size_t, size_t count) {
                    readBytes(values, count * sizeof(float));
                });
                block->releaseStreamedPages();
            }
            if (tokenizer_)
                model_.getMutableTokenizer() = std::move(*tokenizer_);
            model_.modelConfig.swap(config_);
            model_.default_dtype_.swap(dtype_);
            model_.setModelName(name_);
            model_.setHasTokenizer(tokenizer_enabled_);
            model_.setHasEncoder(encoder_enabled_);
            model_.distributed_parameters_synced_ = distributed_;
            model_.training_forward_started_ = training_forward_;
            model_.training_backward_started_ = training_backward_;
            return true;
        } catch (const std::exception &failure) {
            if (error) {
                if (!error->empty())
                    *error += "; ";
                *error += std::string("Checkpoint rollback failed: ") + failure.what();
            }
            return false;
        }
    }
};
} // namespace Mimir::Serialization
