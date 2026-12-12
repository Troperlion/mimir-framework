-- ./bin/mimir --lua scripts/lua/templates/template_new_model.lua
local config = {
    input_dim = 8,
    hidden_dim = 16,
    output_dim = 2,
    hidden_layers = 1,
    dropout = 0,
}

local ok, err = Mimir.Model.create("basic_mlp", config)
if not ok then error(err) end
ok, err = Mimir.Model.allocate_params()
if not ok then error(err) end
ok, err = Mimir.Model.init_weights("xavier", 42)
if not ok then error(err) end

local output, forward_err = Mimir.Model.forward({1, 0, 0, 0, 0, 0, 0, 0}, false)
if not output then error(forward_err) end
print(table.unpack(output))

ok, err = Mimir.Serialization.save(arg[arg[1] == "--" and 2 or 1] or "checkpoints/my_model.safetensors", "safetensors", {
    save_tokenizer = false,
    save_encoder = false,
})
if not ok then error(err) end
