-- ./bin/mimir --lua scripts/lua/templates/template_pipeline_only.lua
-- MIMIR_DATASET, MIMIR_EPOCHS, MIMIR_LR et MIMIR_SAVE sont facultatifs.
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

local dataset = os.getenv("MIMIR_DATASET")
if dataset and dataset ~= "" then
    ok, err = Mimir.Dataset.load(dataset)
    if not ok then error(err) end
    ok, err = Mimir.Model.train(
        tonumber(os.getenv("MIMIR_EPOCHS")) or 1,
        tonumber(os.getenv("MIMIR_LR")) or 0.0003
    )
    if not ok then error(err) end
end

local path = os.getenv("MIMIR_SAVE")
if path and path ~= "" then
    local format = os.getenv("MIMIR_FORMAT") or "safetensors"
    ok, err = Mimir.Serialization.save(path, format, {
        save_tokenizer = false,
        save_encoder = false,
    })
    if not ok then error(err) end
end
