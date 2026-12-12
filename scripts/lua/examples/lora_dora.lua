-- ./bin/mimir --lua scripts/lua/examples/lora_dora.lua [lora|dora] [adapter.safetensors]
-- Small complete native example; replace the fixture with your loaded base model.
local kind = arg[1] or "lora"
assert(kind == "lora" or kind == "dora", "expected lora or dora")
local path = arg[2] or ("adapter-" .. kind .. ".safetensors")
local model = Mimir.Model

assert(model.create_empty("low_rank_example", {}))
assert(model.push_layer("projection", "Linear", 8, {
  in_features = 3, out_features = 2, use_bias = true,
}))
assert(model.allocate_params())
assert(model.init_weights("xavier", 103))
assert(model.create_adapter({
  type = kind, rank = 1, alpha = 1, seed = 29,
  target_modules = {"projection"},
}))

local input, target = {0.4, -0.2, 0.9}, {0.25, -0.75}
for step = 1, 80 do
  assert(model.zero_grads())
  local prediction = assert(model.forward(input, true))
  local gradient, loss = {}, 0
  for index = 1, #prediction do
    local residual = prediction[index] - target[index]
    gradient[index] = 2 * residual / #prediction
    loss = loss + residual * residual / #prediction
  end
  assert(model.backward(gradient))
  assert(model.optimizer_step(0.03, "adamw"))
  if step == 1 or step % 20 == 0 then
    print(string.format("%s step=%d loss=%.6f", kind, step, loss))
  end
end
assert(model.save_adapter(path, {save_optimizer = true}))
print("Adapter saved: " .. path)

-- A real application loads its original base checkpoint before this step.
assert(model.unload_adapter())
assert(model.load_adapter(path, {load_optimizer = true}))
local prediction = assert(model.forward(input, false))
print(string.format("Reloaded prediction: %.6f %.6f", prediction[1], prediction[2]))
-- model.merge_adapter() commits the effective weights, allowing Serialization.save().
