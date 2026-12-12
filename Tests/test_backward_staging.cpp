#include "test_utils.hpp"
#include "runtimes/BackwardStagePool.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include "Planning/ExecutionCalibration.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace Staging = Mimir::BackwardStaging;
static void require(bool okay, const char *message) {
    if (!okay)
        throw std::runtime_error(message);
}
static bool exact(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}
static void metadata() {
    namespace Fields = Mimir::Serialization::LayerMetadata;
    Layer source("metadata", "Linear", 32);
    tensor owned(32);
    source.weight_block = &owned;
    int sequence = 1;
    auto ints = [&](const auto &fields) {
        for (const auto &item : fields)
            source.*item.second = sequence++;
    };
    ints(Fields::spatialIntegers());
    ints(Fields::commonIntegers());
    for (const auto &item : Fields::commonFloats())
        source.*item.second = float(sequence++) * .03125f;
    for (const auto &item : Fields::commonBooleans())
        source.*item.second = sequence++ % 2;
    auto vectors = [&](const auto &fields) {
        for (const auto &item : fields)
            source.*item.second = {sequence++, sequence++};
    };
    vectors(Fields::spatialVectors());
    vectors(Fields::commonIntegerVectors());
    for (const auto &item : Fields::commonStrings())
        source.*item.second = std::string(40, 'a') + std::to_string(sequence++);
    source.inputs = {"query", "context"};
    source.running_mean = {.25f, .5f};
    source.running_var = {1.f, 2.f};
    source.params_count = 32;
    source.dtype = Mimir::DType::F16;
    source.accumulation_dtype = Mimir::DType::F32;
    source.activation = ActivationType::GELU;
    source.branch_type = BranchType::RESIDUAL;
    source.merge_op = MergeOperation::MULTIPLY;
    source.weights.assign(32, 9.f);
    source.bias = {2.f};
    source.grad_weights.assign(32, .125f);
    source.grad_bias = {.25f};
    Staging::Pool::Lease lease;
    lease.copyFrom(source, true);
    const auto &copied = lease.layer();
    nlohmann::json before, after;
    Fields::writeCommon(before, source);
    Fields::writeCommon(after, copied);
    require(before == after && copied.type_enum == source.type_enum,
            "native staging lost metadata");
    require(copied.weight_block == &owned && copied.getWeights() == source.getWeights(),
            "native staging did not borrow authoritative weights");
    require(copied.weights.empty() && copied.bias.empty(),
            "native staging copied redundant legacy weights");
    require(exact(copied.grad_weights, source.grad_weights) &&
                exact(copied.grad_bias, source.grad_bias),
            "native staging changed existing gradients");
}
static void pool() {
    auto &pool = Staging::Pool::local();
    pool.clear();
    pool.resetStatistics();
    Layer original("pooled", "Linear", 262147);
    original.weights.assign(262147, .25f);
    original.grad_weights.assign(262147, .125f);
    original.grad_bias = {.25f};
    for (int i = 0; i < 8; ++i) {
        Staging::Pool::Lease stage;
        stage.copyFrom(original);
        stage.layer().grad_weights[0] += .5f;
        stage.commitGradients(original);
    }
    const auto warm = pool.statistics();
    for (int i = 0; i < 8; ++i) {
        Staging::Pool::Lease stage;
        stage.copyFrom(original);
        stage.layer().grad_weights[0] += .5f;
        stage.commitGradients(original);
    }
    const auto reused = pool.statistics();
    require(MemoryGuard::instance().getCurrentBytes() >= pool.retainedBytes(),
            "idle staging escaped MemoryGuard accounting");
    require(reused.numeric_allocations == warm.numeric_allocations,
            "warm gradient staging reallocated numerical buffers");
    require(reused.gradient_commit_bytes_copied == 0,
            "equal-size staging added a gradient commit copy");
    require(reused.reused_leases > warm.reused_leases &&
                reused.gradient_bytes_copied > warm.gradient_bytes_copied,
            "gradient buffer reuse was not measured");
    require(original.grad_weights[0] == 8.125f, "stage swapped an incorrect accumulated gradient");
    {
        Staging::Pool::Lease a;
        a.copyFrom(original);
        Staging::Pool::Lease b;
        b.copyFrom(original);
        Staging::Pool::Lease overflow;
        overflow.copyFrom(original);
        require(a.layer().grad_weights.data() != b.layer().grad_weights.data() &&
                    b.layer().grad_weights.data() != overflow.layer().grad_weights.data(),
                "nested stages alias");
        const auto limit = MemoryGuard::instance().getLimit();
        MemoryGuard::instance().setLimit(1);
        require(exact(a.layer().grad_weights, original.grad_weights),
                "lowered budget invalidated a live stage");
        MemoryGuard::instance().setLimit(limit);
    }
    MemoryGuard::instance().setLimit(1);
    {
        Staging::Pool::Lease trimmed;
        trimmed.copyFrom(original);
    }
    require(pool.retainedBytes() == 0, "lowered memory limit retained idle stages");
    MemoryGuard::instance().setLimit(512ull * 1024 * 1024);
    std::cout << "BACKWARD_STAGING_POOL_OK warm_numeric_allocations=" << warm.numeric_allocations
              << " later_allocations=" << reused.numeric_allocations - warm.numeric_allocations
              << " copied_gradient_bytes=" << reused.gradient_bytes_copied << '\n';
}
static void heterogeneousCapacities() {
    auto &pool = Staging::Pool::local();
    pool.clear();
    pool.resetStatistics();
    std::array<Layer, 6> layers{};
    std::array<std::vector<float>, 6> expected_weights, expected_bias;
    const size_t weights_sizes[] = {65539, 17, 0, 4099, 0, 3};
    const size_t bias_sizes[] = {8191, 3, 0, 1021, 0, 1};
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &layer = layers[i];
        layer.name = "heterogeneous-" + std::to_string(i);
        layer.weights.assign(weights_sizes[i], 1.f);
        layer.bias.assign(bias_sizes[i], 2.f);
        layer.grad_weights.assign(weights_sizes[i], .125f);
        layer.grad_bias.assign(bias_sizes[i], .25f);
        layer.params_count = weights_sizes[i] + bias_sizes[i];
        expected_weights[i] = layer.grad_weights;
        expected_bias[i] = layer.grad_bias;
    }
    // Spare capacity that belongs to a layer may remain there; capacity from
    // an unrelated larger stage must not spread to the actual model layers.
    layers[1].grad_weights.reserve(31);
    layers[1].grad_bias.reserve(7);
    size_t stable_capacity = 0;
    for (int pass = 0; pass < 8; ++pass) {
        size_t allowed_total = 0, actual_total = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &target = layers[i];
            size_t weights_size = expected_weights[i].size(), bias_size = expected_bias[i].size();
            if (pass == 0 && i == 4) {
                weights_size = 19;
                bias_size = 5;
            } // Initially absent gradients.
            if (pass == 1 && i == 1) {
                weights_size = 4;
                bias_size = 0;
            }
            if (pass == 2 && i == 5) {
                weights_size = 5003;
                bias_size = 513;
            } // Valid geometry growth.
            if (pass == 3 && i == 3) {
                weights_size = 0;
                bias_size = 0;
            }
            target.weights.resize(weights_size);
            target.bias.resize(bias_size);
            target.params_count = weights_size + bias_size;
            const size_t weight_bound = std::max(target.grad_weights.capacity(), weights_size);
            const size_t bias_bound = std::max(target.grad_bias.capacity(), bias_size);
            expected_weights[i].resize(weights_size, .125f);
            expected_bias[i].resize(bias_size, .25f);
            for (auto &value : expected_weights[i])
                value += .5f;
            for (auto &value : expected_bias[i])
                value += .25f;
            {
                Staging::Pool::Lease stage;
                stage.copyFrom(target);
                stage.layer().grad_weights.resize(weights_size, .125f);
                stage.layer().grad_bias.resize(bias_size, .25f);
                for (auto &value : stage.layer().grad_weights)
                    value += .5f;
                for (auto &value : stage.layer().grad_bias)
                    value += .25f;
                stage.commitGradients(target);
            }
            require(exact(target.grad_weights, expected_weights[i]) &&
                        exact(target.grad_bias, expected_bias[i]),
                    "heterogeneous commit changed gradient values");
            require(target.grad_weights.capacity() <= weight_bound &&
                        target.grad_bias.capacity() <= bias_bound,
                    "staging donated excess capacity to a model layer");
            allowed_total += weight_bound + bias_bound;
            actual_total += target.grad_weights.capacity() + target.grad_bias.capacity();
        }
        require(actual_total <= allowed_total,
                "model gradient capacities exceeded the logical/previous bound");
        if (pass == 3)
            stable_capacity = actual_total;
        if (pass > 3)
            require(actual_total <= stable_capacity,
                    "model gradient capacities grew on later identical passes");
    }
    require(layers[2].grad_weights.capacity() == 0 && layers[2].grad_bias.capacity() == 0,
            "parameter-free layer retained staging capacity");
    require(pool.statistics().gradient_commit_bytes_copied > 0,
            "heterogeneous capacity protection did not measure actual copies");
    std::cout << "BACKWARD_STAGING_CAPACITY_OK model_capacity=" << stable_capacity * sizeof(float)
              << " extra_commit_copy_bytes=" << pool.statistics().gradient_commit_bytes_copied
              << '\n';
    pool.clear();
}
class Controlled final : public AbstractRuntime {
  public:
    const char *label;
    bool failing = false, throwing = false, nested = false, inside = false;
    int delay = 0;
    Layer *outer = nullptr;
    explicit Controlled(const char *name) : label(name) {}
    const char *name() const override { return label; }
    bool initialize(const RuntimeConfig &config) override {
        config_ = config;
        return true;
    }
    void shutdown() override {}
    bool isInitialized() const override { return true; }
    bool linearForward(const float *, const float *, const float *, float *, int, int,
                       int) override {
        return false;
    }
    bool forwardLayer(const std::vector<const std::vector<float> *> &,
                      std::vector<std::vector<float>> &, const Layer &, bool) override {
        return false;
    }
    RuntimeCapabilityLevel queryBackwardCapability(LayerType) const override {
        return RuntimeCapabilityLevel::Native;
    }
    RuntimeCapabilityLevel
    queryBackwardOperationCapability(const Layer &, const std::vector<const std::vector<float> *> &,
                                     const std::vector<const std::vector<float> *> &,
                                     bool) const override {
        return RuntimeCapabilityLevel::Native;
    }
    bool backwardLayer(const std::vector<const std::vector<float> *> &inputs,
                       const std::vector<const std::vector<float> *> &gradients,
                       std::vector<std::vector<float>> &result, Layer &layer,
                       bool training) override {
        if (delay)
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
        if (inside)
            require(&layer != outer && layer.grad_weights.data() != outer->grad_weights.data(),
                    "reentrant route reused an active gradient buffer");
        if (nested && !inside) {
            inside = true;
            outer = &layer;
            Layer child = layer;
            child.name = "child";
            std::vector<std::vector<float>> child_result;
            const bool okay = RuntimeRouter::instance().dispatchBackwardLayer(
                inputs, gradients, child_result, child, training);
            inside = false;
            outer = nullptr;
            require(okay, "reentrant backward route failed");
        }
        if (failing || throwing) {
            layer.grad_weights.assign(layer.grad_weights.size(), 900.f);
            layer.weights.assign(layer.weights.size(), 999.f);
            layer.name = "mutated";
            layer.inputs = {"changed"};
            if (throwing)
                throw std::runtime_error("intentional backend exception");
            return false;
        }
        result = {*gradients[0]};
        for (auto &value : result[0])
            value *= 2.f;
        for (auto &value : layer.grad_weights)
            value += .5f;
        for (auto &value : layer.grad_bias)
            value += .25f;
        return true;
    }
};
static void router() {
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "1");
    setTestEnvironment("MIMIR_PLANNER_AUTOTUNE", "1");
    auto &router = RuntimeRouter::instance();
    router.setActivators({}, {}, {}, {}, {});
    Controlled gpu("VULKAN"), cpu("CPU");
    cpu.delay = 200;
    router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &cpu);
    Layer layer("transaction", "Linear", 3);
    layer.weights = {1, 2, 3};
    layer.grad_weights = {.125f, .125f, .125f};
    layer.grad_bias = {.25f};
    layer.inputs = {"x"};
    layer.in_features = layer.out_features = 1;
    std::vector<float> x{1, 2, 3}, gradient{.1f, .2f, .3f};
    std::vector<std::vector<float>> result;
    AbstractRuntime *selected = nullptr;
    require(router.dispatchBackwardLayer({&x}, {&gradient}, result, layer, true, &selected) &&
                selected == &gpu,
            "calibrated fast route not selected");
    const auto weights = layer.weights;
    gpu.failing = true;
    require(router.dispatchBackwardLayer({&x}, {&gradient}, result, layer, true, &selected) &&
                selected == &cpu,
            "failed warm backend did not fall back");
    require(layer.grad_weights[0] == 1.125f && layer.grad_bias[0] == .75f &&
                layer.name == "transaction" && layer.inputs == std::vector<std::string>{"x"} &&
                exact(layer.weights, weights),
            "failed route leaked writes");
    gpu.failing = false;
    router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &cpu);
    require(router.dispatchBackwardLayer({&x}, {&gradient}, result, layer, true, &selected) &&
                selected == &gpu,
            "route did not rewarm");
    const auto before = layer.grad_weights, bias_before = layer.grad_bias;
    gpu.throwing = true;
    bool threw = false;
    try {
        router.dispatchBackwardLayer({&x}, {&gradient}, result, layer, true);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw && exact(before, layer.grad_weights) && exact(bias_before, layer.grad_bias) &&
                layer.name == "transaction" && exact(layer.weights, weights),
            "exception leaked authoritative state");
    gpu.throwing = false;
    gpu.nested = true;
    require(router.dispatchBackwardLayer({&x}, {&gradient}, result, layer, true, &selected) &&
                selected == &gpu,
            "nested route failed after exception");
    require(layer.grad_weights[0] == 2.125f, "nested backward accumulated the outer layer twice");
    // A fake backend named CPU must retain its full compatibility clone.
    const auto stats = Staging::Pool::local().statistics();
    require(stats.parameter_bytes_copied > 0, "fake CPU bypassed its compatibility clone");
    CpuRuntime native;
    RuntimeConfig config;
    require(native.initialize(config), "native CPU init");
    router.setRuntimes(nullptr, nullptr, &gpu, nullptr, &native);
    gpu.nested = false;
    Layer packed("packed", "Linear", 3);
    tensor block(std::vector<float>{1, 2, 3});
    packed.weight_block = &block;
    packed.weights = {9, 9, 9};
    packed.bias = {99};
    packed.grad_weights = {0, 0, 0};
    packed.in_features = 3;
    packed.out_features = 1;
    packed.use_bias = false;
    std::vector<float> one{.5f};
    require(router.dispatchBackwardLayer({&x}, {&one}, result, packed, true, &selected) &&
                selected == &native,
            "native CPU unified backward failed");
    require(packed.grad_weights == std::vector<float>({.5f, 1.f, 1.5f}) &&
                result[0] == std::vector<float>({.5f, 1.f, 1.5f}),
            "unified weight staging changed numerical results");
    require(Staging::Pool::local().statistics().parameter_bytes_avoided >= 4 * sizeof(float),
            "redundant unified weights were still copied");
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    std::cout << "BACKWARD_STAGING_ROUTER_OK fallback/exception/reentrance/unified weights\n";
}
int main() {
    try {
        const size_t limit = MemoryGuard::instance().getLimit();
        MemoryGuard::instance().setLimit(512ull * 1024 * 1024);
        metadata();
        pool();
        heterogeneousCapacities();
        router();
        Staging::Pool::local().clear();
        MemoryGuard::instance().setLimit(limit);
        std::cout << "BACKWARD_STAGING_OK\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
