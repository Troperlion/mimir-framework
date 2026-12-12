#include "LuaScripting.hpp"
#include <stdexcept>

namespace {

Model &adapterModel() {
    auto &context = LuaContext::getInstance();
    if (!context.currentModel)
        throw std::runtime_error("Aucun modèle créé");
    return *context.currentModel;
}

int adapterError(lua_State *state, const std::string &message) {
    lua_pushboolean(state, false);
    lua_pushlstring(state, message.data(), message.size());
    return 2;
}

bool optimizerOption(lua_State *state, const char *field) {
    if (lua_isnoneornil(state, 2))
        return false;
    if (!lua_istable(state, 2))
        throw std::invalid_argument("Les options doivent être une table");
    lua_getfield(state, 2, field);
    if (!lua_isnil(state, -1) && !lua_isboolean(state, -1)) {
        lua_pop(state, 1);
        throw std::invalid_argument(std::string(field) + " doit être un booléen");
    }
    const bool enabled = lua_toboolean(state, -1) != 0;
    lua_pop(state, 1);
    return enabled;
}

} // namespace

int LuaScripting::lua_createAdapter(lua_State *state) {
    try {
        json options = json::object();
        if (!lua_isnoneornil(state, 1)) {
            if (!lua_istable(state, 1))
                throw std::invalid_argument("Les options doivent être une table");
            options = luaTableToJson(state, 1);
            // Lua's empty table is ambiguous; here it means default options.
            if (options.is_array() && options.empty())
                options = json::object();
        }
        auto &model = adapterModel();
        model.createAdapters(options);
        model.clearSerializedOptimizer();
        lua_pushboolean(state, true);
        return 1;
    } catch (const std::exception &error) {
        return adapterError(state, error.what());
    }
}

int LuaScripting::lua_adapterInfo(lua_State *state) {
    try {
        jsonToLuaTable(state, adapterModel().adapterInfo());
        return 1;
    } catch (const std::exception &error) {
        lua_pushnil(state);
        lua_pushstring(state, error.what());
        return 2;
    }
}

int LuaScripting::lua_saveAdapter(lua_State *state) {
    const char *path = luaL_checkstring(state, 1);
    try {
        const bool include_optimizer = optimizerOption(state, "save_optimizer");
        std::string error;
        if (!adapterModel().saveAdapter(path, include_optimizer, &error))
            return adapterError(state, error);
        lua_pushboolean(state, true);
        return 1;
    } catch (const std::exception &error) {
        return adapterError(state, error.what());
    }
}

int LuaScripting::lua_loadAdapter(lua_State *state) {
    const char *path = luaL_checkstring(state, 1);
    try {
        const bool include_optimizer = optimizerOption(state, "load_optimizer");
        std::string error;
        if (!adapterModel().loadAdapter(path, include_optimizer, &error))
            return adapterError(state, error);
        // The native loader replaces stale state and optionally restores the
        // saved adapter moments; do not clear those moments after loading.
        lua_pushboolean(state, true);
        return 1;
    } catch (const std::exception &error) {
        return adapterError(state, error.what());
    }
}

int LuaScripting::lua_unloadAdapter(lua_State *state) {
    try {
        auto &model = adapterModel();
        model.clearAdapters(false);
        model.clearSerializedOptimizer();
        lua_pushboolean(state, true);
        return 1;
    } catch (const std::exception &error) {
        return adapterError(state, error.what());
    }
}

int LuaScripting::lua_mergeAdapter(lua_State *state) {
    try {
        auto &model = adapterModel();
        model.clearAdapters(true);
        model.clearSerializedOptimizer();
        lua_pushboolean(state, true);
        return 1;
    } catch (const std::exception &error) {
        return adapterError(state, error.what());
    }
}
