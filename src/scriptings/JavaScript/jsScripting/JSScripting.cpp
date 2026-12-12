#include "JSScripting.hpp"
#include "NNBootstrap.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/NativeBridge.hpp"
#include <filesystem>
#include <fstream>

namespace {
const char *bootstrap = R"JS(
import __mimirFs from 'node:fs';
{
const fs = __mimirFs;
const channel = 3;
let pending = Buffer.alloc(0);
function receive() {
  for (;;) {
    const end = pending.indexOf(10);
    if (end >= 0) {
      const line = pending.subarray(0, end).toString('utf8');
      pending = pending.subarray(end + 1);
      return JSON.parse(line);
    }
    const buffer = Buffer.allocUnsafe(65536);
    const count = fs.readSync(channel, buffer, 0, buffer.length, null);
    if (!count) throw new Error('Mimir native bridge disconnected');
    pending = Buffer.concat([pending, buffer.subarray(0, count)]);
  }
}
const nativeFunctions = new WeakMap();
const nativeBytes = new WeakSet();
const minimumInteger = -(1n << 63n);
const maximumInteger = (1n << 63n) - 1n;
function wire(kind, value) {
  return {[kind]: value, $mimir_session: initial.session};
}
function normalize(value, ancestors = new Set(), depth = 0) {
  if (depth > 64) throw new TypeError('Mimir value nesting exceeds 64');
  if (typeof value === 'function') {
    if (!nativeFunctions.has(value))
      throw new TypeError('Only native Mimir function references can be passed back to Lua');
    return wire('$mimir_function', nativeFunctions.get(value));
  }
  if (typeof value === 'bigint') {
    if (value < minimumInteger || value > maximumInteger)
      throw new RangeError('Mimir integers must fit the signed 64-bit Lua integer range');
    return wire('$mimir_integer', value.toString());
  }
  if (typeof value === 'symbol') throw new TypeError('Lua values cannot contain JavaScript symbols');
  if (typeof value === 'number') {
    if (Object.is(value, -0)) return wire('$mimir_float', '-0');
    if (!Number.isFinite(value))
      return wire('$mimir_float', Number.isNaN(value) ? 'nan' : value < 0 ? '-inf' : 'inf');
    if (Number.isInteger(value) && !Number.isSafeInteger(value))
      throw new RangeError('Use BigInt for integer arguments outside the safe JavaScript number range');
    return value;
  }
  if (ArrayBuffer.isView(value)) {
    if (value instanceof DataView) throw new TypeError('Use a typed array instead of DataView');
    if (nativeBytes.has(value)) return wire('$mimir_bytes', Array.from(value));
    if (value instanceof Float32Array || value instanceof Float64Array) {
      // The explicit floating type also covers integral-valued numbers beyond
      // the safe JS integer range; those are float tensor values, not token IDs.
      const data = Array.from(value, element => Object.is(element, -0) ? wire('$mimir_float', '-0') : Number.isFinite(element) ? element :
        wire('$mimir_float', Number.isNaN(element) ? 'nan' : element < 0 ? '-inf' : 'inf'));
      return {$mimir_array_kind: 'float', $mimir_session: initial.session, data};
    }
    return normalize(Array.from(value), ancestors, depth + 1);
  }
  if (value === undefined) return null;
  if (value === null || typeof value !== 'object') return value;
  if (ancestors.has(value)) throw new TypeError('Mimir arguments must not contain cycles');
  ancestors.add(value);
  try {
    if (Array.isArray(value)) return Array.from(value, item => normalize(item, ancestors, depth + 1));
    if (value instanceof Map) {
      const entries = [];
      for (const [key, item] of value) {
        if (key === null || key === undefined || typeof key === 'number' && Number.isNaN(key))
          throw new TypeError('Lua table keys cannot be nil or NaN');
        entries.push([normalize(key, ancestors, depth + 1), normalize(item, ancestors, depth + 1)]);
      }
      return wire('$mimir_table', entries);
    }
    if (typeof value.toJSON === 'function' && !nativeFunctions.has(value.toJSON))
      return normalize(value.toJSON(), ancestors, depth + 1);
    if (Object.getOwnPropertySymbols(value).length)
      throw new TypeError('Lua tables cannot contain JavaScript symbol keys');
    const result = Object.create(null);
    for (const [key, item] of Object.entries(value)) result[key] = normalize(item, ancestors, depth + 1);
    return result;
  } finally { ancestors.delete(value); }
}
function invoke(id, args, raw = false) {
  // Normalize before JSON.stringify: Buffer.toJSON otherwise masks typed arrays.
  const data = Buffer.from(JSON.stringify({function: id, args: normalize(args)}) + '\n');
  let offset = 0;
  while (offset < data.length) {
    const count = fs.writeSync(channel, data, offset, data.length - offset);
    if (!count) throw new Error('Mimir native bridge disconnected');
    offset += count;
  }
  const reply = receive();
  if (reply.error !== undefined) throw new Error(reply.error);
  if (!Array.isArray(reply.results)) throw new Error('Invalid Mimir native bridge response');
  const results = reply.results.map(hydrate);
  if (raw) return results;
  // .results keeps Lua's complete return tuple, including false/nil,error.
  // The convenience call converts that convention into a JavaScript exception.
  if (results.length >= 2 && (results[0] === null || results[0] === false) && typeof results[1] === 'string')
    throw new Error(results[1]);
  return results.length <= 1 ? results[0] : results;
}
function hydrate(value) {
  if (value === null || typeof value !== 'object') return value;
  if (value.$mimir_session === initial.session) {
    if (Object.hasOwn(value, '$mimir_function')) {
      const id = value.$mimir_function;
      if (!Number.isSafeInteger(id) || id < 0) throw new Error('Invalid native function reference');
      const fn = (...args) => invoke(id, args);
      fn.results = (...args) => invoke(id, args, true);
      nativeFunctions.set(fn, id);
      return fn;
    }
    if (Object.hasOwn(value, '$mimir_integer')) {
      const integer = BigInt(value.$mimir_integer);
      if (integer < minimumInteger || integer > maximumInteger)
        throw new RangeError('Native integer exceeds the signed 64-bit Lua range');
      return integer;
    }
    if (Object.hasOwn(value, '$mimir_bytes')) {
      const bytes = binary(value.$mimir_bytes);
      return bytes;
    }
    if (Object.hasOwn(value, '$mimir_float')) {
      const floats = {nan: NaN, inf: Infinity, '-inf': -Infinity, '-0': -0};
      if (!Object.hasOwn(floats, value.$mimir_float)) throw new Error('Invalid native floating value');
      return floats[value.$mimir_float];
    }
    if (Object.hasOwn(value, '$mimir_table')) {
      if (!Array.isArray(value.$mimir_table)) throw new Error('Invalid native Lua table');
      return new Map(value.$mimir_table.map(entry => {
        if (!Array.isArray(entry) || entry.length !== 2) throw new Error('Invalid native Lua table entry');
        return entry.map(hydrate);
      }));
    }
  }
  if (Array.isArray(value)) return value.map(hydrate);
  const result = {};
  for (const [key, item] of Object.entries(value))
    Object.defineProperty(result, key, {value: hydrate(item), enumerable: true, writable: true, configurable: true});
  return result;
}
function binary(value) {
  if (!(value instanceof Uint8Array) && !Array.isArray(value))
    throw new TypeError('MimirBridge.bytes requires a byte array');
  for (const byte of value)
    if (!Number.isInteger(byte) || byte < 0 || byte > 255) throw new RangeError('Bytes must be integers from 0 to 255');
  const result = Buffer.from(value);
  nativeBytes.add(result);
  return result;
}
function resolve(path) {
  if (typeof path !== 'string' || !path.length) throw new TypeError('Native API path must be a nonempty string');
  const names = path.split('.');
  let value = globalThis;
  if (names[0] !== 'Mimir' && !Object.hasOwn(globalThis, names[0]) && Object.hasOwn(Mimir, names[0]))
    value = Mimir;
  for (const name of names) {
    if (!name || value === null || (typeof value !== 'object' && typeof value !== 'function') || !Object.hasOwn(value, name))
      throw new TypeError('Unknown native API path: ' + path);
    value = value[name];
  }
  if (!nativeFunctions.has(value)) throw new TypeError('Path is not a native Mimir function: ' + path);
  return value;
}
const initial = receive();
Object.assign(globalThis, hydrate(initial.globals));
Object.defineProperty(globalThis, 'MimirBridge', {value: Object.freeze({
  call: (path, ...args) => resolve(path)(...args),
  results: (path, ...args) => resolve(path).results(...args),
  bytes: binary,
  isNativeFunction: value => typeof value === 'function' && nativeFunctions.has(value),
}), configurable: true});
// Keep the original JS dtype representation and architecture creation alias.
const nativeDtypes = Mimir.Architectures.dtypes;
Mimir.Architectures.dtypes = () => nativeDtypes().map(dtype => ({...dtype,
  aliases: typeof dtype.aliases === 'string' ? dtype.aliases.split(',').map(s => s.trim()) : dtype.aliases}));
Mimir.Architectures.dtypes.results = nativeDtypes.results;
nativeFunctions.set(Mimir.Architectures.dtypes, nativeFunctions.get(nativeDtypes));
Mimir.Architectures.create = Mimir.Model.create;
for (const [name, value] of Object.entries(Mimir)) globalThis[name] = value;
for (const [alias, name] of Object.entries({model:'Model', architectures:'Architectures', tokenizer:'Tokenizer', dataset:'Dataset', Memory:'Memory', MemoryGuard:'MemoryGuard', Allocator:'Allocator', htop:'Htop', viz:'Viz'}))
  globalThis[alias] = Mimir[name];
}
)JS";
} // namespace

JSScripting::JSScripting() : native_(std::make_unique<LuaScripting>()) {}
JSScripting::~JSScripting() { JSContext::getInstance().datasetPrefetcher.reset(); }
void JSScripting::setArgs(const std::string &path, const std::vector<std::string> &args) {
    cacheArgs(path, args);
}
void JSScripting::setSystemConfig(const json &conf, const std::string &path,
                                  const std::string &dir) {
    JSContext::getInstance().currentConfig = conf;
    conf_path_ = path;
    conf_dir_ = dir;
}
bool JSScripting::loadScript(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        JSContext::getInstance().addLog("[js] unable to open script: " + path);
        return false;
    }
    file.close();
    return runScript("", std::filesystem::absolute(path).string());
}
bool JSScripting::executeScript(const std::string &code) { return runScript(code, ""); }
bool JSScripting::runScript(const std::string &code, const std::string &source_file) {
    auto &ctx = JSContext::getInstance();
    try {
        NativeBridge::TemporaryDirectory temporary;
        std::string inline_path;
        struct InlineCleanup {
            std::string &path;
            ~InlineCleanup() {
                if (!path.empty()) {
                    std::error_code ec;
                    std::filesystem::remove(path, ec);
                }
            }
        } cleanup{inline_path};
        return NativeBridge::execute(
            *native_, ctx, scriptPath(), scriptArgs(), ctx.currentConfig, conf_path_, conf_dir_,
            [&](const json &) {
                const auto preload =
                    temporary.write("preload.mjs", std::string(bootstrap) + kMimirNNBootstrap);
                std::string entry = source_file;
                if (entry.empty()) {
                    const auto directory =
                        scriptPath().empty()
                            ? std::filesystem::current_path()
                            : std::filesystem::absolute(scriptPath()).parent_path();
                    inline_path = NativeBridge::writeTemporary(directory, ".mjs", code);
                    entry = inline_path;
                }
                std::vector<std::string> args{"node", "--import", preload, entry};
                args.insert(args.end(), scriptArgs().begin(), scriptArgs().end());
                return args;
            },
            "js");
    } catch (const std::exception &error) {
        ctx.addLog(std::string("[js] execution error: ") + error.what());
        return false;
    }
}
void JSScripting::registerAPI() {}
