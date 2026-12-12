-- Public Lua path: create, train, save, unload, load, exact resume and merge.
local model = Mimir.Model
local serial = Mimir.Serialization

local function close(actual, expected, tolerance)
  assert(#actual == #expected)
  for index = 1, #actual do
    assert(math.abs(actual[index] - expected[index]) <= tolerance,
      string.format("value %d differs: %.9g vs %.9g", index, actual[index], expected[index]))
  end
end

local input, target = {0.4, -0.2, 0.9}, {0.25, -0.75}
local function step()
  assert(model.zero_grads())
  local prediction = assert(model.forward(input, true))
  local gradient, loss = {}, 0
  for index = 1, #prediction do
    local residual = prediction[index] - target[index]
    gradient[index] = residual -- d(mean squared error) for two outputs
    loss = loss + residual * residual / #prediction
  end
  assert(model.backward(gradient))
  assert(model.optimizer_step(0.03, "adamw"))
  return loss
end

local temporary = os.tmpname()
os.remove(temporary)
local function adapter_tool(arguments)
  local previous = arg
  arg = arguments
  local ok, result = pcall(dofile, ROOTWORK .. "/scripts/lua/tools/model_adapter.lua")
  arg = previous
  assert(ok, tostring(result))
  return result
end
for _, kind in ipairs({"lora", "dora"}) do
  local path = temporary .. "-" .. kind .. ".safetensors"
  local merged_path = path .. ".merged.safetensors"
  local base_path = path .. ".base.safetensors"
  local initial_path = path .. ".initial.safetensors"
  local tool_merged_path = path .. ".tool-merged.safetensors"
  assert(model.create_empty("lua_adapter_fixture", {}))
  assert(model.set_hardware(false))
  assert(model.push_layer("projection", "Linear", 8, {
    in_features = 3, out_features = 2, use_bias = true,
  }))
  assert(model.allocate_params())
  assert(model.init_weights("xavier", 103))
  local base = assert(model.forward(input, false))
  assert(serial.save(base_path, "safetensors", {
    save_tokenizer = false, save_encoder = false,
  }))
  assert(model.create_adapter({type = kind, rank = 1, alpha = 1,
    target_modules = {"projection"}, seed = 29}))
  local info = assert(model.adapter_info())
  assert(info.active and info.type == kind and #info.modules == 1)
  assert(info.trainable_params == (kind == "lora" and 5 or 7))
  close(assert(model.forward(input, false)), base, 1e-6)
  local duplicate_ok, duplicate_error = model.create_adapter({type = kind})
  assert(not duplicate_ok and type(duplicate_error) == "string")
  local first_loss = step()
  local last_loss
  for _ = 1, 79 do last_loss = step() end
  assert(last_loss < first_loss * 0.25, kind .. " adapter did not learn")
  local adapted = assert(model.forward(input, false))
  assert(model.save_adapter(path, {save_optimizer = true}))
  local ordinary_ok, ordinary_error = serial.save(merged_path, "safetensors", {
    save_tokenizer = false, save_encoder = false,
  })
  assert(not ordinary_ok and type(ordinary_error) == "string",
    "an active adapter must not silently become an ordinary checkpoint")

  step()
  local continued = assert(model.forward(input, false))
  assert(model.unload_adapter())
  assert(not assert(model.adapter_info()).active)
  close(assert(model.forward(input, false)), base, 1e-7)
  assert(model.load_adapter(path, {load_optimizer = true}))
  close(assert(model.forward(input, false)), adapted, 1e-6)
  step()
  close(assert(model.forward(input, false)), continued, 1e-6)
  local before_merge = assert(model.forward(input, false))
  assert(model.merge_adapter())
  assert(not assert(model.adapter_info()).active)
  close(assert(model.forward(input, false)), before_merge, 1e-7)
  assert(serial.save(merged_path, "safetensors", {
    save_tokenizer = false, save_encoder = false,
  }))
  local missing_ok, missing_error = model.save_adapter(path .. ".unused")
  assert(not missing_ok and type(missing_error) == "string")

  -- The CLI reloads the actual base file before each operation.
  local tool_info = adapter_tool({"--action", "info", "--base", base_path,
    "--adapter", path})
  assert(tool_info.active and tool_info.type == kind)
  close(assert(model.forward(input, false)), adapted, 1e-6)
  assert(model.unload_adapter())
  adapter_tool({"--action", "merge", "--base", base_path,
    "--adapter", path, "--out", tool_merged_path})
  assert(not assert(model.adapter_info()).active)
  close(assert(model.forward(input, false)), adapted, 1e-6)
  assert(serial.load(tool_merged_path, "safetensors", {
    load_optimizer = false,
  }))
  close(assert(model.forward(input, false)), adapted, 1e-6)
  adapter_tool({"--action", "create", "--base", base_path,
    "--adapter", initial_path, "--type", kind,
    "--rank", "1", "--alpha", "1", "--seed", "29",
    "--target-modules", "projection"})
  close(assert(model.forward(input, false)), base, 1e-6)
  assert(model.unload_adapter())
  assert(model.load_adapter(initial_path))
  close(assert(model.forward(input, false)), base, 1e-6)
  assert(model.unload_adapter())
  os.remove(path)
  os.remove(merged_path)
  os.remove(base_path)
  os.remove(initial_path)
  os.remove(tool_merged_path)
end
print("LORA_DORA_LUA_TRAIN_SAVE_LOAD_RESUME_MERGE_CLI_OK")
