#include "LuaScripting.hpp"
#include "Serialization/CheckpointFileIO.hpp"
#include "Serialization/LayerMetadata.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
namespace FileIO = Mimir::Serialization::CheckpointFileIO;

bool hasSuffix(std::string path, const std::string &suffix) {
    std::transform(path.begin(), path.end(), path.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return path.size() >= suffix.size() &&
           path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string checkedPath(const std::string &path, const std::string &suffix) {
    if (path.empty() || path.find('\0') != std::string::npos || !hasSuffix(path, suffix))
        throw std::invalid_argument("MPK output path must end with " + suffix);
    return path;
}

void addStageSuffix(FileIO::StagedFile &stage, const char *suffix) {
    const auto path = fs::path(stage.temporary.string() + suffix);
    fs::rename(stage.temporary, path);
    stage.temporary = path;
}

// Both artifacts are prepared before publication. Keep the previous source
// until the binary rename succeeds so an ordinary publication failure rolls
// back the source as well.
void publish(FileIO::StagedFile &source, FileIO::StagedFile *binary) {
    if (!binary) {
        source.commit();
        return;
    }
    const bool sourceExisted = fs::exists(source.target);
    std::unique_ptr<FileIO::StagedFile> backup;
    if (sourceExisted) {
        backup = std::make_unique<FileIO::StagedFile>(FileIO::sibling(source.target, ".previous-"));
        fs::permissions(backup->temporary, fs::status(source.target).permissions(),
                        fs::perm_options::replace);
        fs::copy_file(source.target, backup->temporary, fs::copy_options::overwrite_existing);
    }
    source.commit();
    try {
        binary->commit();
    } catch (const std::exception &error) {
        const std::string original = error.what();
        try {
            if (backup) {
                backup->target = source.target;
                backup->commit();
            } else
                fs::remove(source.target);
        } catch (const std::exception &rollback) {
            throw std::runtime_error(original +
                                     "; cannot restore previous MPK source: " + rollback.what());
        }
        throw std::runtime_error(original);
    }
}

// The package codec and graph conventions remain owned by the shared MPK
// modules. These are plain snapshots, unlike get_layers() readonly proxies.
constexpr const char *exportChunk = R"lua(
local root, spec, layers, config, source, compiled = ...
local env = setmetatable({ROOTWORK=root, write_file=false}, {__index=_G})
local function module(name)
  local chunk, err = loadfile(root.."/scripts/lua/modules/"..name..".lua", "t", env)
  if not chunk then error(err, 0) end
  return chunk()
end
local MPK, Tools, Layers = module("mpk"), module("mpk_tools"), module("mpk_layers")
local nodes, links = Tools.build_graph_from_layers(layers)
for i, layer in ipairs(layers) do
  -- The native snapshot includes every geometry/dtype/control-flow field.
  nodes[i].params = layer
end
local structure = {
  template="exported_full_arch", version=1, architecture="custom_graph",
  build={dynamic_layer_assembly=true, generated_by="Mimir.Serialization.export_mpk", source="current_model"},
  graph={mode="node", nodes=nodes, links=links},
}
local ok, err = Layers.normalize_graph_in_place(structure, {allow_unknown=true})
if not ok then error(err, 0) end
config.layers = nodes
spec.type, spec.base_config, spec.model_structure = "custom_graph", config, structure
spec.container = "pseudocode"
local pkg
pkg, err = MPK.build(spec)
if not pkg then error(err, 0) end
ok, err = MPK.write(source, pkg)
if not ok then error(err or "cannot write MPK source", 0) end
if compiled then
  ok, err = MPK.compile(source, compiled)
  if not ok then error(err or "cannot compile MPK", 0) end
end
-- Detect short/failed writes before replacing any existing artifact.
for _, path in ipairs(compiled and {source, compiled} or {source}) do
  local saved
  saved, err = MPK.read(path)
  if not saved then error(err or "cannot reread MPK", 0) end
  ok, err = MPK.verify_checksum(saved)
  if not ok then error(err or "invalid MPK checksum", 0) end
end
return true
)lua";
}

int LuaScripting::lua_exportArchitectureMpk(lua_State *L) {
    const int top = lua_gettop(L);
    try {
        auto &ctx = LuaContext::getInstance();
        if (!ctx.currentModel)
            throw std::runtime_error("No current model to export");
        if (lua_type(L, 1) != LUA_TSTRING)
            throw std::invalid_argument("export_mpk expects a .mpk output path");
        size_t length = 0;
        const char *pathText = lua_tolstring(L, 1, &length);
        const std::string path = checkedPath(std::string(pathText, length), ".mpk");
        if (!lua_isnoneornil(L, 2) && !lua_istable(L, 2))
            throw std::invalid_argument("export_mpk options must be a table/object");

        json spec = json::object();
        spec["name"] = fs::path(path).stem().string();
        spec["description"] = "";
        spec["author"] = "unknown";
        spec["modifiable"] = true;
        spec["viz_specified"] = false;
        std::string compiled;
        if (lua_istable(L, 2)) {
            for (const char *key : {"name", "description", "author", "created_at"}) {
                lua_getfield(L, 2, key);
                if (!lua_isnil(L, -1)) {
                    if (lua_type(L, -1) != LUA_TSTRING)
                        throw std::invalid_argument(
                            std::string("export_mpk option must be a string: ") + key);
                    size_t size = 0;
                    const char *value = lua_tolstring(L, -1, &size);
                    spec[key] = std::string(value, size);
                }
                lua_pop(L, 1);
            }
            for (const char *key : {"modifiable", "viz_specified"}) {
                lua_getfield(L, 2, key);
                if (!lua_isnil(L, -1)) {
                    if (!lua_isboolean(L, -1))
                        throw std::invalid_argument(
                            std::string("export_mpk option must be boolean: ") + key);
                    spec[key] = lua_toboolean(L, -1) != 0;
                }
                lua_pop(L, 1);
            }
            lua_getfield(L, 2, "compile");
            if (lua_type(L, -1) == LUA_TSTRING) {
                size_t size = 0;
                const char *value = lua_tolstring(L, -1, &size);
                compiled = checkedPath(std::string(value, size), ".mpk.bin");
            } else if (lua_isboolean(L, -1)) {
                if (lua_toboolean(L, -1))
                    compiled = path + ".bin";
            } else if (!lua_isnil(L, -1)) {
                throw std::invalid_argument(
                    "export_mpk compile must be boolean or a .mpk.bin path");
            }
            lua_pop(L, 1);
        }

        const auto &model = *ctx.currentModel;
        if (model.getLayers().empty())
            throw std::runtime_error("Cannot export an empty model architecture");
        json layers = json::array();
        for (const auto &layer : model.getLayers()) {
            json metadata;
            Mimir::Serialization::LayerMetadata::writeCommon(metadata, layer);
            if (layer.inputs.empty() && layer.type_enum != LayerType::Constant)
                metadata["inputs"] = json::array({"x"});
            if (layer.output.empty())
                metadata["output"] = "x";
            // Training buffers belong in checkpoints, never architecture MPK.
            metadata.erase("running_mean");
            metadata.erase("running_var");
            layers.push_back(std::move(metadata));
        }
        json config = model.modelConfig.is_object() ? model.modelConfig : json::object();
        for (const char *key : {"training_state", "optimizer_state", "weights", "grad_weights",
                                "js_module_id", "js_session_id"})
            config.erase(key);
        // Replace any original/imported layer descriptors with the live graph.
        config.erase("layers");
        config.erase("graph");

        lua_getglobal(L, "ROOTWORK");
        const std::string root =
            lua_type(L, -1) == LUA_TSTRING ? lua_tostring(L, -1) : fs::current_path().string();
        lua_pop(L, 1);

        FileIO::StagedFile source(path);
        addStageSuffix(source, ".mpk");
        std::unique_ptr<FileIO::StagedFile> binary;
        if (!compiled.empty()) {
            binary = std::make_unique<FileIO::StagedFile>(compiled);
            if (fs::weakly_canonical(source.target) == fs::weakly_canonical(binary->target) ||
                (fs::exists(source.target) && fs::exists(binary->target) &&
                 fs::equivalent(source.target, binary->target)))
                throw std::invalid_argument(
                    "MPK source and compiled output must be different files");
            addStageSuffix(*binary, ".mpk.bin");
        }

        if (luaL_loadbuffer(L, exportChunk, std::char_traits<char>::length(exportChunk),
                            "Mimir.Serialization.export_mpk") != LUA_OK)
            throw std::runtime_error(lua_tostring(L, -1));
        lua_pushlstring(L, root.data(), root.size());
        jsonToLuaTable(L, spec);
        jsonToLuaTable(L, layers);
        jsonToLuaTable(L, config);
        lua_pushstring(L, source.temporary.string().c_str());
        if (binary)
            lua_pushstring(L, binary->temporary.string().c_str());
        else
            lua_pushnil(L);
        if (lua_pcall(L, 6, 1, 0) != LUA_OK) {
            const char *message = lua_tostring(L, -1);
            throw std::runtime_error(message ? message : "MPK export failed");
        }
        FileIO::syncFile(source.temporary);
        if (binary)
            FileIO::syncFile(binary->temporary);
        publish(source, binary.get());
        lua_settop(L, top);
        lua_pushboolean(L, true);
        return 1;
    } catch (const std::exception &error) {
        lua_settop(L, top);
        lua_pushboolean(L, false);
        lua_pushstring(L, error.what());
        return 2;
    }
}
