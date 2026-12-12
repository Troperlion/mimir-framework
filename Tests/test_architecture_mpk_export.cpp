#include "test_utils.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;

static std::string read(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

int main() {
    const auto root = fs::current_path();
    const auto directory =
        fs::temp_directory_path() /
        ("mimir-mpk-api-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(directory);
    struct Cleanup {
        fs::path directory;
        ~Cleanup() {
            LuaContext::getInstance().resetRuntimeState();
            std::error_code e;
            fs::remove_all(directory, e);
        }
    } cleanup{directory};

    LuaScripting lua;
    lua.setString("ROOTWORK", root.string());
    lua.setString("MPK_PATH", (directory / "model.mpk").string());
    lua.setString("MPK_BINARY", (directory / "model.mpk.bin").string());
    lua.setString("BAD_ROOT", (directory / "missing-modules").string());
    const auto failingRoot = directory / "failing-codec";
    fs::create_directories(failingRoot / "scripts/lua/modules");
    for (const char *name : {"mpk_tools.lua", "mpk_layers.lua"})
        fs::copy_file(root / "scripts/lua/modules" / name,
                      failingRoot / "scripts/lua/modules" / name);
    {
        std::ofstream module(failingRoot / "scripts/lua/modules/mpk.lua");
        module << "local M=dofile(CODEC_PATH)\n"
                  "M.compile=function() return nil, 'injected compile failure' end\nreturn M\n";
    }
    lua.setString("CODEC_PATH", (root / "scripts/lua/modules/mpk.lua").string());
    lua.setString("FAILING_ROOT", failingRoot.string());
    auto &ctx = LuaContext::getInstance();
    ctx.resetRuntimeState();
    TASSERT_TRUE(lua.executeScript(R"lua(
        local ok, err = Mimir.Serialization.export_mpk(MPK_PATH)
        assert(ok == false and type(err) == "string")
    )lua"));
    TASSERT_TRUE(!fs::exists(directory / "model.mpk"));

    auto model = std::make_shared<Model>();
    model->modelConfig = {{"input_shape", {1, 3}},
                          {"forward_output_tensor", "prediction"},
                          {"js_module_id", "old-owner"},
                          {"training_state", {{"step", 17}}}};
    Layer layer;
    layer.name = "projection";
    layer.type = "Linear";
    layer.type_enum = LayerType::Linear;
    layer.in_features = 3;
    layer.out_features = 2;
    layer.params_count = 8;
    layer.weights = {1, 2, 3, 4, 5, 6, 7, 8};
    layer.inputs = {"x"};
    layer.output = "prediction";
    model->getMutableLayers().push_back(layer);
    ctx.currentModel = model;
    TASSERT_TRUE(lua.executeScript(R"lua(
        local ok, err = Mimir.Serialization.export_mpk(MPK_PATH, {
            compile=true, name="Prototyped module", description="Native graph", author="Test"
        })
        assert(ok, err)
        local MPK = dofile(ROOTWORK.."/scripts/lua/modules/mpk.lua")
        for _, path in ipairs({MPK_PATH, MPK_BINARY}) do
            local pkg, read_error = MPK.read(path)
            assert(pkg, read_error)
            assert(MPK.verify_checksum(pkg))
            assert(pkg.header.name == "Prototyped module" and pkg.header.author == "Test")
            assert(pkg.header.type == "custom_graph")
            local payload = MPK.decode_payload(pkg)
            assert(payload.description == "Native graph")
            local config = payload.base_config
            assert(config.input_shape[2] == 3 and config.forward_output_tensor == "prediction")
            assert(config.js_module_id == nil and config.training_state == nil)
            local node = payload.model_structure.graph.nodes[1]
            assert(node.name == "projection" and node.output == "prediction" and node.inputs[1] == "x")
            assert(node.params.in_features == 3 and node.params.out_features == 2)
            assert(node.params.weights == nil and node.params.running_mean == nil)
            assert(config.layers[1].params.params_count == 8)
        end
    )lua"));
    TASSERT_TRUE(ctx.currentModel == model);
    TASSERT_TRUE(model->getLayers()[0].weights == layer.weights);
    TASSERT_TRUE(model->modelConfig["js_module_id"] == "old-owner");
    const auto source = read(directory / "model.mpk");
    const auto binary = read(directory / "model.mpk.bin");
    TASSERT_TRUE(binary.substr(0, 4) == "MPKB");

    TASSERT_TRUE(lua.executeScript(R"lua(
        local ok, err = Mimir.Serialization.export_mpk(MPK_PATH, {compile="invalid.bin"})
        assert(ok == false and type(err) == "string")
        local previous_root = ROOTWORK
        ROOTWORK = BAD_ROOT
        ok, err = Mimir.Serialization.export_mpk(MPK_PATH, {compile=true})
        ROOTWORK = previous_root
        assert(ok == false and type(err) == "string")
        ROOTWORK = FAILING_ROOT
        ok, err = Mimir.Serialization.export_mpk(MPK_PATH, {compile=true})
        ROOTWORK = previous_root
        assert(ok == false and err:find("injected compile failure", 1, true))
    )lua"));
    TASSERT_TRUE(read(directory / "model.mpk") == source);
    TASSERT_TRUE(read(directory / "model.mpk.bin") == binary);
    TASSERT_TRUE(ctx.currentModel == model);
    for (const auto &entry : fs::directory_iterator(directory))
        TASSERT_TRUE(entry.path().filename().string().find(".writing-") == std::string::npos);

    // Both representations go through the public registry-based reload path.
    TASSERT_TRUE(lua.executeScript(R"lua(
        for _, path in ipairs({MPK_PATH, MPK_BINARY}) do
            local ok, err = Mimir.Model.create(path)
            assert(ok, err)
            local config = Mimir.Model.get_config()
            assert(config.input_shape[2] == 3 and config.outputs[1] == "prediction")
            assert(config.layers[1].params.in_features == 3)
        end
    )lua"));
    TASSERT_TRUE(ctx.currentModel != model);
    TASSERT_TRUE(ctx.currentModel->getLayers().size() == 1);
    TASSERT_TRUE(ctx.currentModel->getLayers()[0].params_count == 8);
    return 0;
}
