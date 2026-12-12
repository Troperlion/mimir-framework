#include "test_utils.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "AsyncMonitor.hpp"

struct AsyncMonitorPreviewTestAccess {
    static void attach(AsyncMonitor &monitor) {
        std::atomic_store(&monitor.viz_, std::make_shared<Visualizer>(
                                             json{{"visualization", {{"enabled", false}}}}));
    }
    static int verify(AsyncMonitor &monitor) {
        const auto packet = monitor.takeVizUpdate();
        TASSERT_TRUE(packet.layer_blocks_dirty_ && packet.pending_layer_blocks_);
        bool found = false;
        for (const auto &frame : *packet.pending_layer_blocks_) {
            if (frame.label.find("volume") == std::string::npos)
                continue;
            const auto &geometry = frame.spatial;
            TASSERT_TRUE(geometry.available && geometry.layer_type == "Conv4d");
            TASSERT_TRUE(geometry.shape == std::vector<size_t>({1, 2, 2, 2, 3, 4}));
            TASSERT_TRUE(geometry.axes == std::vector<std::string>({"N", "C", "T", "D", "H", "W"}));
            TASSERT_TRUE(geometry.elements == 96 && geometry.samples.size() == 96);
            for (const auto &sample : geometry.samples) {
                TASSERT_TRUE(sample.index < 96 && sample.coordinates.size() == 6);
                size_t offset = 0;
                for (size_t axis = 0; axis < geometry.shape.size(); ++axis)
                    offset = offset * geometry.shape[axis] + sample.coordinates[axis];
                TASSERT_TRUE(offset == sample.index);
                const float expected = sample.index < 48 ? float(sample.index + 1)
                                                         : -2.f * float(sample.index - 48 + 1);
                TASSERT_NEAR(sample.value, expected, 1e-5f);
            }
            found = true;
        }
        TASSERT_TRUE(found);
        return 0;
    }
};

int main() {
#if defined(MIMIR_VIZ_BACKEND_SFML) && defined(__linux__)
    const char *display = std::getenv("DISPLAY");
    if (!display || !*display)
        return 77;
#endif
    LuaScripting lua;
    auto &context = LuaContext::getInstance();
    context.resetRuntimeState();
    auto model = std::make_shared<Model>();
    model->modelConfig = {{"type", "spatial_bridge_probe"}, {"viz_taps_force_inference", true}};
    model->push("volume", "Conv4d", 2);
    auto &layer = model->getMutableLayers().back();
    layer.inputs = {"__input__"};
    layer.output = "x";
    layer.in_channels = 1;
    layer.out_channels = 2;
    layer.use_bias = false;
    layer.input_spatial_shape = {2, 2, 3, 4};
    layer.kernel_shape = {1, 1, 1, 1};
    model->allocateParams();
    layer.getWeights()[0] = 1.f;
    layer.getWeights()[1] = -2.f;
    model->setVizTapsEnabled(true);
    model->setVizTapsLimits(8, 16);
    context.currentModel = model;
    context.asyncMonitor = std::make_shared<AsyncMonitor>();
    AsyncMonitorPreviewTestAccess::attach(*context.asyncMonitor);
    TASSERT_TRUE(lua.executeScript(R"(
        local input={};for i=1,48 do input[i]=i end
        local output=assert(Mimir.Model.forward({__input__=input},false))
        assert(#output==96)
    )"));
    TASSERT_TRUE(AsyncMonitorPreviewTestAccess::verify(*context.asyncMonitor) == 0);
    context.resetRuntimeState();
    std::cout
        << "LAYER_SPATIAL_BRIDGE_OK exact Conv4d axes and samples survive native Lua/monitor transport\n";
}
