-- ./bin/mimir --lua scripts/lua/templates/template_onnx.lua
-- ONNX opset 13 : Linear, ReLU, Sigmoid et Tanh séquentiels, FLOAT32.
local path = arg[arg[1] == "--" and 2 or 1] or "checkpoints/model.onnx"
local ok, err = Mimir.Model.create_empty("onnx_example", {dtype = "float32"})
if not ok then error(err) end
ok, err = Mimir.Model.push_layer("projection", "Linear", 8, {
    in_features = 3,
    out_features = 2,
    use_bias = true,
})
if not ok then error(err) end
ok, err = Mimir.Model.push_layer("activation", "ReLU", 0)
if not ok then error(err) end
ok, err = Mimir.Model.allocate_params()
if not ok then error(err) end
ok, err = Mimir.Model.init_weights("xavier", 42)
if not ok then error(err) end

ok, err = Mimir.Serialization.save(path, "onnx")
if not ok then error(err) end
ok, err = Mimir.Model.create_empty("restored")
if not ok then error(err) end
ok, err = Mimir.Serialization.load(path, "onnx")
if not ok then error(err) end
local output, forward_err = Mimir.Model.forward({1, 2, 3}, false)
if not output then error(forward_err) end
print(table.unpack(output))
