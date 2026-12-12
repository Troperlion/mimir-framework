#include "scriptings/NativeBridgeSession.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void check(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
json tag(const std::string &session, const char *kind, const json &value) {
    return {{"$mimir_session", session}, {kind, value}};
}
json call(NativeBridge::ApiSession &session, const std::string &name,
          const json &args = json::array()) {
    const auto reply = session.call({{"path", "TransportProbe." + name}, {"args", args}});
    check(reply.contains("results") && !reply.contains("error"),
          "native call failed: " + name + ": " + reply.dump());
    return reply.at("results");
}
std::map<std::string, json> entries(const json &mixed) {
    check(mixed.contains("$mimir_table"), "missing mixed-table tag");
    std::map<std::string, json> result;
    for (const auto &pair : mixed.at("$mimir_table")) {
        check(pair.is_array() && pair.size() == 2, "invalid mixed-table entry");
        check(result.emplace(pair[0].dump(), pair[1]).second, "duplicate mixed-table key");
    }
    return result;
}
}

int main() {
    setTestEnvironment("MIMIR_DISABLE_VULKAN", "1");
    setTestEnvironment("MIMIR_DISABLE_OPENCL", "1");
    setTestEnvironment("MIMIR_DISABLE_CUDA", "1");
    setTestEnvironment("MIMIR_DISABLE_ROCM", "1");
    setTestEnvironment("MIMIR_RUNTIME_AUTOTUNE", "0");
    try {
        LuaScripting native;
        auto *state = native.getState();
        auto &lua = LuaContext::getInstance();
        struct RestoreContext {
            LuaContext &context;
            std::shared_ptr<Model> model;
            json config;
            ~RestoreContext() {
                context.currentModel = std::move(model);
                context.currentConfig = std::move(config);
            }
        } restore{lua, lua.currentModel, lua.currentConfig};
        const auto lua_owner = std::make_shared<Model>();
        lua.currentModel = lua_owner;
        lua.currentConfig = {{"owner", "original-lua"}};
        ScriptingContext external;
        const auto external_owner = std::make_shared<Model>();
        external.currentModel = external_owner;
        external.currentConfig = {{"marker", 42}, {"integer", std::numeric_limits<int64_t>::max()}};
        const auto expected_config = external.currentConfig;
        check(native.executeScript(R"LUA(
Mimir.TransportProbe = {}
local P = Mimir.TransportProbe
function P.echo(...) return ... end
function P.config() return math.type(CONF.integer), CONF.marker, CONF.integer end
function P.extremes() return math.maxinteger, math.mininteger, 9007199254740993 end
function P.nonfinite() return 0/0, math.huge, -math.huge end
function P.negative_zero() return -0.0 end
function P.binary() return string.char(0,255,128,65,0) end
function P.binary_check(v) return #v, string.byte(v,1,5) end
function P.empty() return {} end
function P.mixed() return {[0]="zero",[2]=17,["1"]="one",[true]=false} end
function P.mixed_check(v)
  return v[0] == "zero", v[2] == 17, v["1"] == "one", v[true] == false,
         v[1] == nil
end
P.held = function(value) return value, nil, false end
function P.closure() return P.held end
function P.apply(f,value) return f(value) end
function P.tuple() return false,"expected native error",nil,false end
function P.fail() error("intentional native failure") end
function P.deep()
  local value = 1
  for _=1,66 do value={value} end
  return value
end
function P.float_check(v)
  return math.type(v[1]),math.type(v[2]),math.type(v[3]),v[1] ~= v[1],v[2],v[3]
end
)LUA"),
              "cannot install native transport probes");
        lua_pushliteral(state, "caller-stack-sentinel");
        const int baseline = lua_gettop(state);
        auto stack_unchanged = [&] {
            check(lua_gettop(state) == baseline, "bridge changed the caller Lua stack height");
            check(std::string(lua_tostring(state, baseline)) == "caller-stack-sentinel",
                  "bridge overwrote the caller Lua stack");
        };
        std::shared_ptr<Model> session_model;
        {
            // Deliberately pass the external field by alias. Context swapping
            // must not replace the configuration before it has been copied.
            NativeBridge::ApiSession session(
                native, external, "test.lua", {"argument with spaces", "é漢字"},
                external.currentConfig, "configuration with spaces.json",
                "configuration directory");
            check(lua.currentModel == external_owner && external.currentModel == lua_owner,
                  "native context was not borrowed from the bridge");
            check(lua.currentConfig == expected_config,
                  "configuration changed during context borrowing");
            const auto &globals = session.globals();
            const auto id = session.id();
            check(!id.empty(), "empty bridge session identity");
            check(globals.at("arg") == json::array({"test.lua", "argument with spaces", "é漢字"}),
                  "script args changed");
            check(globals.at("CONF_PATH") == "configuration with spaces.json" &&
                      globals.at("CONF_DIR") == "configuration directory",
                  "configuration paths changed");
            check(globals.at("ROOTWORK").is_string() &&
                      !globals.at("ROOTWORK").get<std::string>().empty(),
                  "ROOTWORK missing");
            for (const auto &pair : {std::pair<const char *, const char *>{"model", "Model"},
                                     {"architectures", "Architectures"},
                                     {"tokenizer", "Tokenizer"},
                                     {"dataset", "Dataset"},
                                     {"Memory", "Memory"},
                                     {"MemoryGuard", "MemoryGuard"},
                                     {"Allocator", "Allocator"},
                                     {"htop", "Htop"},
                                     {"viz", "Viz"}}) {
                check(globals.at(pair.first) == globals.at("Mimir").at(pair.second),
                      "global alias differs from Lua");
            }
            const auto large = tag(id, "$mimir_integer", "9223372036854775807");
            check(globals.at("CONF").at("integer") == large,
                  "CONF lost an exact signed 64-bit integer");
            check(call(session, "config") == json::array({"integer", 42, large}),
                  "Lua CONF lost its native integer kind");
            const auto extremes = call(session, "extremes");
            check(extremes == json::array({large, tag(id, "$mimir_integer", "-9223372036854775808"),
                                           tag(id, "$mimir_integer", "9007199254740993")}),
                  "native integer result changed");
            check(call(session, "echo", extremes) == extremes, "native integers did not roundtrip");
            const auto nonfinite =
                json::array({tag(id, "$mimir_float", "nan"), tag(id, "$mimir_float", "inf"),
                             tag(id, "$mimir_float", "-inf")});
            check(call(session, "nonfinite") == nonfinite, "native non-finite floats were lost");
            check(call(session, "echo", nonfinite) == nonfinite,
                  "native non-finite floats did not roundtrip");
            const auto negative_zero = tag(id, "$mimir_float", "-0");
            check(call(session, "negative_zero") == json::array({negative_zero}),
                  "native negative zero lost its sign");
            check(call(session, "echo", json::array({negative_zero})) ==
                      json::array({negative_zero}),
                  "negative zero did not roundtrip");
            const auto binary = tag(id, "$mimir_bytes", json::array({0, 255, 128, 65, 0}));
            check(call(session, "binary") == json::array({binary}),
                  "native binary string was not preserved");
            check(call(session, "echo", json::array({binary})) == json::array({binary}),
                  "native binary string did not roundtrip");
            check(call(session, "binary_check", json::array({binary})) ==
                      json::array({5, 0, 255, 128, 65, 0}),
                  "binary string byte values changed");
            check(call(session, "empty") == json::array({json::array()}),
                  "empty Lua table is not the canonical empty sequence");
            const auto mixed = call(session, "mixed").at(0);
            check(entries(mixed) ==
                      std::map<std::string, json>{
                          {"0", "zero"}, {"2", 17}, {"\"1\"", "one"}, {"true", false}},
                  "mixed Lua keys were coerced into object string keys");
            check(entries(call(session, "echo", json::array({mixed})).at(0)) == entries(mixed),
                  "mixed table did not roundtrip");
            const auto checks = call(session, "mixed_check", json::array({mixed}));
            check(checks.size() == 5 &&
                      std::all_of(checks.begin(), checks.end(),
                                  [](const json &value) { return value == true; }),
                  "mixed table arrived with different Lua keys");
            const auto tuple = json::array({false, "expected native error", nullptr, false});
            check(call(session, "tuple") == tuple, "Lua return tuple lost nil/false slots");
            const auto closure = call(session, "closure").at(0);
            check(closure == globals.at("Mimir").at("TransportProbe").at("held"),
                  "native function identity is unstable");
            check(call(session, "apply", json::array({closure, 47})) ==
                      json::array({47, nullptr, false}),
                  "native function could not be passed back into Lua");
            check(session.call({{"function", closure.at("$mimir_function")},
                                {"args", json::array({19})}})
                          .at("results") == json::array({19, nullptr, false}),
                  "native function handle call changed its tuple");
            check(
                session.call({{"path", "Mimir.TransportProbe.echo"}, {"args", json::array({true})}})
                        .at("results") == json::array({true}),
                "qualified native path failed");
            const auto floats =
                json{{"$mimir_session", id}, {"$mimir_array_kind", "float"}, {"data", nonfinite}};
            check(call(session, "float_check", json::array({floats})) ==
                      json::array({"float", "float", "float", true, tag(id, "$mimir_float", "inf"),
                                   tag(id, "$mimir_float", "-inf")}),
                  "typed float buffer lost non-finite float values");
            stack_unchanged();

            auto rejected = [&](const json &request, const std::string &label) {
                const auto reply = session.call(request);
                check(reply.contains("error") && reply.at("error").is_string() &&
                          !reply.contains("results"),
                      label + " was not rejected");
                stack_unchanged();
                check(call(session, "echo", json::array({"recovered"})) ==
                          json::array({"recovered"}),
                      label + " damaged the next native call");
                stack_unchanged();
            };
            rejected({{"path", "TransportProbe.fail"}, {"args", json::array()}},
                     "native Lua exception");
            rejected({{"path", "TransportProbe.deep"}, {"args", json::array()}},
                     "excessive native return depth");
            rejected({{"function", -999999}, {"args", json::array()}}, "unknown function handle");
            rejected({{"function", closure.at("$mimir_function").get<double>() + .25},
                      {"args", json::array()}},
                     "fractional function handle");
            rejected({{"path", "TransportProbe.echo"},
                      {"args", json::array({tag("foreign", "$mimir_bytes", json::array({1}))})}},
                     "foreign session value");
            rejected({{"path", "TransportProbe.echo"},
                      {"args", json::array({tag(id, "$mimir_bytes", json::array({256}))})}},
                     "invalid binary byte");
            rejected({{"path", "TransportProbe.echo"},
                      {"args", json::array({tag(id, "$mimir_table",
                                                json::array({json::array({nullptr, 1})}))})}},
                     "nil mixed-table key");
            rejected({{"path", "TransportProbe.echo"},
                      {"args", json::array({tag(id, "$mimir_table",
                                                json::array({json::array(
                                                    {tag(id, "$mimir_float", "nan"), 1})}))})}},
                     "NaN mixed-table key");
            json deep = 1;
            for (int i = 0; i < 66; ++i)
                deep = json::array({deep});
            rejected({{"path", "TransportProbe.echo"}, {"args", json::array({deep})}},
                     "excessive input depth");
            for (const auto &bad :
                 {json(nullptr), json::object(), json{{"path", ""}, {"args", json::array()}},
                  json{{"path", "TransportProbe.echo"}, {"args", json::object()}},
                  json{{"path", "TransportProbe"}, {"args", json::array()}},
                  json{{"path", "TransportProbe.absent"}, {"args", json::array()}}})
                rejected(bad, "malformed request");
            const auto created =
                session.call({{"path", "Model.create_empty"},
                              {"args", json::array({"bridge-owned-model", json::object()})}});
            check(created.contains("results") && created.at("results").at(0) == true,
                  "native model creation failed");
            session_model = lua.currentModel;
            check(session_model && session_model != external_owner,
                  "native call did not update the borrowed context");
            stack_unchanged();
        }
        check(lua.currentModel == lua_owner && lua.currentConfig == json{{"owner", "original-lua"}},
              "Lua context was not restored");
        check(external.currentModel == session_model && external.currentConfig == expected_config,
              "external state was not retained");
        stack_unchanged();
        lua_pop(state, 1);
        std::cout
            << "NATIVE_BRIDGE_SESSION_OK exact_values raw_tuples closures context aliases recovery\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
