#include "LuaScripting.hpp"

#include "Models/ScriptedGraphModel.hpp"
#include "scriptings/ModelVizProjection.hpp"

#include <map>
#include <mutex>

int LuaScripting::lua_modelInstanceId(lua_State *L) {
    const auto model = LuaContext::getInstance().currentModel;
    if (!model) {
        lua_pushnil(L);
        lua_pushliteral(L, "No active model");
        return 2;
    }
    // Identity belongs to the native instance, never to serialized metadata.
    // owner_less distinguishes a new object even if its address is reused.
    static std::mutex mutex;
    static size_t sequence = 0;
    static std::map<std::weak_ptr<Model>, std::string, std::owner_less<std::weak_ptr<Model>>>
        identities;
    std::lock_guard<std::mutex> guard(mutex);
    for (auto entry = identities.begin(); entry != identities.end();) {
        if (entry->first.expired())
            entry = identities.erase(entry);
        else
            ++entry;
    }
    auto found = identities.find(std::weak_ptr<Model>(model));
    if (found == identities.end())
        found = identities.emplace(model, "native_model_" + std::to_string(++sequence)).first;
    lua_pushlstring(L, found->second.data(), found->second.size());
    return 1;
}

int LuaScripting::lua_createModelFromGraph(lua_State *L) {
    auto &context = LuaContext::getInstance();
    try {
        if (!lua_istable(L, 1))
            throw std::invalid_argument("create_from_graph expects a graph descriptor");
        const json descriptor = luaTableToJson(L, 1);
        if (!descriptor.is_object() || !descriptor.contains("layers"))
            throw std::invalid_argument("create_from_graph requires layers and input_shape");
        if (!descriptor.contains("outputs") && !descriptor.contains("output"))
            throw std::invalid_argument("create_from_graph requires an explicit output tensor");
        // The constructor validates the complete graph before it can replace
        // the active model. Allocation and initialization remain explicit.
        auto candidate = std::make_shared<ScriptedGraphModel>(descriptor);
        auto configuration = candidate->modelConfig;
        context.modelConfig = std::move(configuration);
        context.modelType = "custom_graph";
        context.currentModel = std::move(candidate);
        Mimir::Scripting::bindModelProjection(context, true);
        context.addLog("Graphe natif créé: " + context.currentModel->getModelName());
        lua_pushboolean(L, true);
        return 1;
    } catch (const std::exception &exception) {
        context.addLog("Erreur create_from_graph: " + std::string(exception.what()));
        lua_pushboolean(L, false);
        lua_pushstring(L, exception.what());
        return 2;
    }
}
