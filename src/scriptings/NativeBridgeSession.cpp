#include "NativeBridgeSession.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace {
// All external bridges share one lock while borrowing the reference context.
std::mutex execution_mutex;
struct ContextScope {
    ScriptingContext &external;
    ScriptingContext &lua = LuaContext::getInstance();
    void exchange() {
        using std::swap;
        swap(external.currentModel, lua.currentModel);
        swap(external.currentTokenizer, lua.currentTokenizer);
        swap(external.currentEncoder, lua.currentEncoder);
        swap(external.asyncMonitor, lua.asyncMonitor);
        swap(external.currentSequences, lua.currentSequences);
        swap(external.currentConfig, lua.currentConfig);
        swap(external.currentDataset, lua.currentDataset);
        swap(external.datasetPrefetcher, lua.datasetPrefetcher);
        swap(external.modelType, lua.modelType);
        swap(external.modelConfig, lua.modelConfig);
        swap(external.logs, lua.logs);
        swap(external.suppress_stdout_logs, lua.suppress_stdout_logs);
    }
    explicit ContextScope(ScriptingContext &context) : external(context) { exchange(); }
    ~ContextScope() { exchange(); }
};

struct Values {
    lua_State *L;
    std::vector<int> refs;
    std::string session;
    std::unordered_map<const void *, int> functions;
    ~Values() {
        for (int r : refs)
            luaL_unref(L, LUA_REGISTRYINDEX, r);
    }

    bool tagged(const json &value) const {
        return value.is_object() && value.value("$mimir_session", json{}) == session;
    }
    static int functionId(const json &value) {
        if (!value.is_number_integer() ||
            (value.is_number_unsigned() &&
             value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int>::max())) ||
            (!value.is_number_unsigned() &&
             (value.get<int64_t>() < 0 || value.get<int64_t>() > std::numeric_limits<int>::max())))
            throw std::runtime_error("invalid native bridge function handle");
        return value.get<int>();
    }
    static bool utf8(const char *data, size_t length) {
        for (size_t i = 0; i < length;) {
            const auto first = static_cast<unsigned char>(data[i++]);
            if (first < 0x80)
                continue;
            const size_t count = first >= 0xc2 && first <= 0xdf   ? 1
                                 : first >= 0xe0 && first <= 0xef ? 2
                                 : first >= 0xf0 && first <= 0xf4 ? 3
                                                                  : 0;
            if (!count || length - i < count)
                return false;
            const auto second = static_cast<unsigned char>(data[i]);
            if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
                (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90))
                return false;
            for (size_t j = 0; j < count; ++j)
                if ((static_cast<unsigned char>(data[i++]) & 0xc0) != 0x80)
                    return false;
        }
        return true;
    }
    double scalar(const json &value) const {
        if (tagged(value) && value.contains("$mimir_float")) {
            const auto text = value.at("$mimir_float").get<std::string>();
            if (text == "nan")
                return std::numeric_limits<double>::quiet_NaN();
            if (text == "inf")
                return std::numeric_limits<double>::infinity();
            if (text == "-inf")
                return -std::numeric_limits<double>::infinity();
            if (text == "-0")
                return -0.0;
            throw std::runtime_error("invalid tagged floating point value");
        }
        if (!value.is_number())
            throw std::runtime_error("typed float array requires numeric values");
        return value.get<double>();
    }

    json read(int index, int depth = 0) {
        if (depth > 64)
            throw std::runtime_error("bridge value nesting exceeds 64");
        if (!lua_checkstack(L, 8))
            throw std::runtime_error("native bridge Lua stack exhausted");
        index = lua_absindex(L, index);
        switch (lua_type(L, index)) {
        case LUA_TNIL:
            return nullptr;
        case LUA_TBOOLEAN:
            return bool(lua_toboolean(L, index));
        case LUA_TNUMBER: {
            if (lua_isinteger(L, index)) {
                const auto number = lua_tointeger(L, index);
                if (number > 9007199254740991LL || number < -9007199254740991LL)
                    return json{{"$mimir_integer", std::to_string(number)},
                                {"$mimir_session", session}};
                return number;
            }
            const double number = lua_tonumber(L, index);
            if (!std::isfinite(number) || (number == 0 && std::signbit(number)))
                return json{{"$mimir_float", number == 0          ? "-0"
                                             : std::isnan(number) ? "nan"
                                             : number > 0         ? "inf"
                                                                  : "-inf"},
                            {"$mimir_session", session}};
            return number;
        }
        case LUA_TSTRING: {
            size_t n = 0;
            const char *s = lua_tolstring(L, index, &n);
            if (utf8(s, n))
                return std::string(s, n);
            json bytes = json::array();
            for (size_t i = 0; i < n; ++i)
                bytes.push_back(static_cast<unsigned char>(s[i]));
            return json{{"$mimir_bytes", bytes}, {"$mimir_session", session}};
        }
        case LUA_TFUNCTION: {
            const void *identity = lua_topointer(L, index);
            auto found = functions.find(identity);
            int ref;
            if (found != functions.end())
                ref = found->second;
            else {
                lua_pushvalue(L, index);
                ref = luaL_ref(L, LUA_REGISTRYINDEX);
                refs.push_back(ref);
                functions.emplace(identity, ref);
            }
            return json{{"$mimir_function", ref}, {"$mimir_session", session}};
        }
        case LUA_TTABLE: {
            // Lua inspection snapshots are empty read-only proxies. Serialize
            // their detached backing data so JS receives the same layer list.
            if (lua_getmetatable(L, index)) {
                lua_getfield(L, -1, "__mimir_layer_snapshot");
                const bool snapshot = lua_toboolean(L, -1);
                lua_pop(L, 1);
                if (snapshot) {
                    lua_getfield(L, -1, "__index");
                    if (lua_istable(L, -1)) {
                        json value = read(-1, depth + 1);
                        lua_pop(L, 2);
                        return value;
                    }
                    lua_pop(L, 1);
                }
                lua_pop(L, 1);
            }
            json object = json::object(), entries = json::array();
            size_t count = 0;
            bool sequence = true, strings = true;
            const size_t length = lua_rawlen(L, index);
            lua_pushnil(L);
            while (lua_next(L, index)) {
                const int type = lua_type(L, -2);
                if (type != LUA_TSTRING && type != LUA_TNUMBER && type != LUA_TBOOLEAN &&
                    type != LUA_TFUNCTION)
                    throw std::runtime_error("unsupported bridge table key");
                json key = read(-2, depth + 1), value = read(-1, depth + 1);
                entries.push_back(json::array({key, value}));
                if (type == LUA_TSTRING && key.is_string()) {
                    object[key.get<std::string>()] = value;
                    sequence = false;
                } else {
                    strings = false;
                    if (lua_isinteger(L, -2)) {
                        const auto k = lua_tointeger(L, -2);
                        if (k < 1 || static_cast<size_t>(k) > length)
                            sequence = false;
                        object[std::to_string(k)] = value;
                    } else
                        sequence = false;
                }
                ++count;
                lua_pop(L, 1);
            }
            // Lua has one table type. Canonical empty tables are sequences.
            if (sequence && count == length) {
                json array = json::array();
                for (size_t i = 1; i <= length; ++i)
                    array.push_back(object.at(std::to_string(i)));
                return array;
            }
            if (strings)
                return object;
            return json{{"$mimir_table", entries}, {"$mimir_session", session}};
        }
        default:
            throw std::runtime_error("unsupported native bridge value");
        }
    }

    void push(const json &value, int depth = 0) {
        if (depth > 64)
            throw std::runtime_error("bridge value nesting exceeds 64");
        if (!lua_checkstack(L, 8))
            throw std::runtime_error("native bridge Lua stack exhausted");
        if (value.is_object() && !tagged(value) && value.contains("$mimir_session") &&
            (value.contains("$mimir_function") || value.contains("$mimir_integer") ||
             value.contains("$mimir_float") || value.contains("$mimir_bytes") ||
             value.contains("$mimir_table")))
            throw std::runtime_error("bridge value belongs to a different session");
        if (tagged(value) && value.contains("$mimir_function")) {
            const int ref = functionId(value.at("$mimir_function"));
            if (std::find(refs.begin(), refs.end(), ref) == refs.end())
                throw std::runtime_error("unknown native bridge function");
            lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
        } else if (tagged(value) && value.contains("$mimir_integer")) {
            const auto text = value.at("$mimir_integer").get<std::string>();
            lua_Integer integer = 0;
            const auto converted = std::from_chars(text.data(), text.data() + text.size(), integer);
            if (text.empty() || converted.ec != std::errc{} ||
                converted.ptr != text.data() + text.size())
                throw std::runtime_error("integer exceeds native Lua integer range");
            lua_pushinteger(L, integer);
        } else if (tagged(value) && value.contains("$mimir_float")) {
            lua_pushnumber(L, scalar(value));
        } else if (tagged(value) && value.contains("$mimir_bytes")) {
            const auto &bytes = value.at("$mimir_bytes");
            if (!bytes.is_array())
                throw std::runtime_error("binary string data must be an array");
            std::string data;
            data.reserve(bytes.size());
            for (const auto &byte : bytes) {
                if (!byte.is_number_integer() || byte.get<int64_t>() < 0 ||
                    byte.get<uint64_t>() > 255)
                    throw std::runtime_error("binary string bytes must be integers in [0,255]");
                data.push_back(static_cast<char>(byte.get<unsigned>()));
            }
            lua_pushlstring(L, data.data(), data.size());
        } else if (tagged(value) && value.contains("$mimir_table")) {
            const auto &entries = value.at("$mimir_table");
            if (!entries.is_array())
                throw std::runtime_error("mixed table entries must be an array");
            lua_newtable(L);
            for (const auto &entry : entries) {
                if (!entry.is_array() || entry.size() != 2 || entry[0].is_null())
                    throw std::runtime_error("mixed table entries must be non-nil key/value pairs");
                push(entry[0], depth + 1);
                const int key_type = lua_type(L, -1);
                if ((key_type != LUA_TSTRING && key_type != LUA_TNUMBER &&
                     key_type != LUA_TBOOLEAN && key_type != LUA_TFUNCTION) ||
                    (key_type == LUA_TNUMBER && std::isnan(lua_tonumber(L, -1))))
                    throw std::runtime_error("invalid mixed table key");
                push(entry[1], depth + 1);
                lua_rawset(L, -3);
            }
        } else if (tagged(value) && value.value("$mimir_array_kind", json{}) == "float" &&
                   value.contains("data")) {
            const auto &data = value.at("data");
            if (!data.is_array())
                throw std::runtime_error("typed array data must be an array");
            lua_newtable(L);
            for (size_t i = 0; i < data.size(); ++i) {
                lua_pushnumber(L, scalar(data.at(i)));
                lua_rawseti(L, -2, i + 1);
            }
        } else if (value.is_null())
            lua_pushnil(L);
        else if (value.is_boolean())
            lua_pushboolean(L, value.get<bool>());
        else if (value.is_number_unsigned() &&
                 value.get<uint64_t>() >
                     static_cast<uint64_t>(std::numeric_limits<lua_Integer>::max()))
            throw std::runtime_error("integer exceeds native Lua integer range");
        else if (value.is_number_integer())
            lua_pushinteger(L, value.get<lua_Integer>());
        else if (value.is_number())
            lua_pushnumber(L, value.get<double>());
        else if (value.is_string()) {
            const auto s = value.get<std::string>();
            lua_pushlstring(L, s.data(), s.size());
        } else if (value.is_array()) {
            lua_newtable(L);
            for (size_t i = 0; i < value.size(); ++i) {
                push(value[i], depth + 1);
                lua_rawseti(L, -2, i + 1);
            }
        } else {
            lua_newtable(L);
            for (auto it = value.begin(); it != value.end(); ++it) {
                lua_pushlstring(L, it.key().data(), it.key().size());
                push(it.value(), depth + 1);
                lua_rawset(L, -3);
            }
        }
    }

    json call(const json &request) {
        const int top = lua_gettop(L);
        try {
            const auto &args = request.at("args");
            if (!args.is_array())
                throw std::runtime_error("bridge arguments must be an array");
            if (args.size() > static_cast<size_t>(std::numeric_limits<int>::max() - 8) ||
                !lua_checkstack(L, static_cast<int>(args.size()) + 8))
                throw std::runtime_error("too many native bridge arguments");
            if (request.contains("function")) {
                const int ref = functionId(request.at("function"));
                if (std::find(refs.begin(), refs.end(), ref) == refs.end())
                    throw std::runtime_error("unknown native bridge function");
                lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
            } else {
                auto path = request.at("path").get<std::string>();
                const bool qualified = path.rfind("Mimir.", 0) == 0;
                if (qualified)
                    path.erase(0, 6);
                if (path.empty() || path.find('\0') != std::string::npos)
                    throw std::runtime_error("empty or invalid native API path");
                const auto dot = path.find('.');
                if (dot == std::string::npos &&
                    (path == "log" || path == "read_json" || path == "write_json"))
                    lua_getglobal(L, path.c_str());
                else {
                    size_t start = 0;
                    const auto root = path.substr(0, dot);
                    const std::vector<std::string> aliases{
                        ScriptingContext::kAliasModel,     ScriptingContext::kAliasArchitectures,
                        ScriptingContext::kAliasTokenizer, ScriptingContext::kAliasDataset,
                        ScriptingContext::kAliasMemory,    ScriptingContext::kAliasMemoryGuard,
                        ScriptingContext::kAliasAllocator, ScriptingContext::kAliasHtop,
                        ScriptingContext::kAliasViz};
                    if (!qualified && dot != std::string::npos &&
                        std::find(aliases.begin(), aliases.end(), root) != aliases.end()) {
                        lua_getglobal(L, root.c_str());
                        start = dot + 1;
                    } else
                        lua_getglobal(L, "Mimir");
                    for (;;) {
                        const auto end = path.find('.', start);
                        const auto key =
                            path.substr(start, end == std::string::npos ? end : end - start);
                        if (key.empty() || !lua_istable(L, -1))
                            throw std::runtime_error("unknown native API path: " + path);
                        lua_getfield(L, -1, key.c_str());
                        lua_remove(L, -2);
                        if (end == std::string::npos)
                            break;
                        start = end + 1;
                    }
                }
                if (!lua_isfunction(L, -1))
                    throw std::runtime_error("native API path is not a function: " + path);
            }
            for (const auto &arg : args)
                push(arg);
            if (lua_pcall(L, static_cast<int>(args.size()), LUA_MULTRET, 0) != LUA_OK) {
                const char *error = lua_tostring(L, -1);
                throw std::runtime_error(error ? error : "native API error");
            }
            json results = json::array();
            for (int i = top + 1; i <= lua_gettop(L); ++i)
                results.push_back(read(i));
            lua_settop(L, top);
            return json{{"results", results}};
        } catch (const std::exception &e) {
            lua_settop(L, top);
            std::string message = e.what();
            if (!utf8(message.data(), message.size())) {
                std::string escaped;
                constexpr char hex[] = "0123456789abcdef";
                for (unsigned char byte : message) {
                    if (byte < 128)
                        escaped += static_cast<char>(byte);
                    else {
                        escaped += "\\x";
                        escaped += hex[byte >> 4];
                        escaped += hex[byte & 15];
                    }
                }
                message = std::move(escaped);
            }
            return json{{"error", message}};
        }
    }
};

} // namespace

struct NativeBridge::ApiSession::Impl {
    std::unique_lock<std::mutex> lock{execution_mutex};
    ContextScope context;
    lua_State *state;
    struct StackScope {
        lua_State *state;
        int top;
        ~StackScope() { lua_settop(state, top); }
    } stack;
    Values values;
    json exported;

    static std::string nonce() {
        std::random_device random;
        std::string result;
        constexpr char hex[] = "0123456789abcdef";
        for (int i = 0; i < 8; ++i) {
            const uint32_t value = random();
            for (unsigned shift = 32; shift; shift -= 4)
                result += hex[(value >> (shift - 4)) & 15];
        }
        return result;
    }
    Impl(LuaScripting &native, ScriptingContext &external, const std::string &path,
         const std::vector<std::string> &args, json conf, const std::string &conf_path,
         const std::string &conf_dir)
        : context(external), state(native.getState()), stack{state, lua_gettop(state)},
          values{state, {}, nonce(), {}} {
        native.setArgs(path, args);
        native.setSystemConfig(conf.is_null() ? json::object() : conf, conf_path, conf_dir);
        for (const char *name :
             {"Mimir", "log", "read_json", "write_json", "ROOTWORK", "CONF",
              ScriptingContext::kAliasModel, ScriptingContext::kAliasArchitectures,
              ScriptingContext::kAliasTokenizer, ScriptingContext::kAliasDataset,
              ScriptingContext::kAliasMemory, ScriptingContext::kAliasMemoryGuard,
              ScriptingContext::kAliasAllocator, ScriptingContext::kAliasHtop,
              ScriptingContext::kAliasViz}) {
            lua_getglobal(state, name);
            exported[name] = values.read(-1);
            lua_pop(state, 1);
        }
        for (const auto &item : exported.at("Mimir").items())
            if (!exported.contains(item.key()))
                exported[item.key()] = item.value();
        exported["arg"] = json::array({path});
        for (const auto &arg : args)
            exported["arg"].push_back(arg);
        exported["CONF_PATH"] = conf_path;
        exported["CONF_DIR"] = conf_dir;
    }
};

NativeBridge::ApiSession::ApiSession(LuaScripting &native, ScriptingContext &context,
                                     const std::string &path, const std::vector<std::string> &args,
                                     const json &conf, const std::string &conf_path,
                                     const std::string &conf_dir)
    : impl_(std::make_unique<Impl>(native, context, path, args, conf, conf_path, conf_dir)) {}
NativeBridge::ApiSession::~ApiSession() = default;
const json &NativeBridge::ApiSession::globals() const { return impl_->exported; }
const std::string &NativeBridge::ApiSession::id() const { return impl_->values.session; }
json NativeBridge::ApiSession::call(const json &request) { return impl_->values.call(request); }
