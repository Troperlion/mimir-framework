-- Native Lua pipeline integration; use a temporary directory for all artifacts.
local P = dofile(ROOTWORK .. "/scripts/lua/modules/pipeline.lua")
local Tools = dofile(ROOTWORK .. "/scripts/lua/modules/mpk_tools.lua")
local FS = dofile(ROOTWORK .. "/scripts/lua/modules/fs.lua")
local VAE = dofile(ROOTWORK .. "/scripts/lua/modules/vae_conv_inference.lua")
local tmp = os.tmpname()
os.remove(tmp)
assert(FS.mkdir_p(tmp))

assert(Mimir.Model.create_empty("pipeline_onnx", {dtype="float32"}))
assert(Mimir.Model.push_layer("projection", "Linear", 8,
    {in_features=3, out_features=2, use_bias=true}))
assert(Mimir.Model.push_layer("activation", "ReLU", 0))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 42))
local input = {1, 2, 3, 3, 2, 1}
local expected = assert(Mimir.Model.forward(input, false))
assert(#expected == 4)
local pipe = P.Pipeline:new("onnx")
pipe.model = true
local path = tmp .. "/model.onnx"
assert(pipe:save(path))
assert(Mimir.Serialization.detect_format(path) == "ONNX")
local restored = P.Pipeline:new("restored")
assert(restored:load(path))
local actual = assert(Mimir.Model.forward(input, false))
assert(#actual == #expected)
for i, v in ipairs(expected) do assert(math.abs(v-actual[i]) < 1e-6) end

-- All extension routes call the native serializers; ONNX optimizer rejection
-- propagates rather than reporting a successful checkpoint.
local ok, err = restored:save(tmp .. "/optimizer.onnx", "onnx", {save_optimizer=true})
assert(not ok and err:find("optimizer"))
for _, case in ipairs({{"weights.st", "SAFETENSORS"}, {"debug.json", "DEBUGJSON"}, {"raw", "RAWFOLDER"}}) do
    local target = tmp .. "/" .. case[1]
    assert(restored:save(target))
    assert(Mimir.Serialization.detect_format(target) == case[2])
end
local extracted, extraction_err = Tools.checkpoint(path)
assert(not extracted and extraction_err:find("ONNX"))

-- Specialized VAE inference must reject ONNX before treating it as a folder.
local resolved, reason = pcall(VAE.resolve, {checkpoint=path})
assert(not resolved and reason:find("ONNX"))

-- A registry model can still be saved/reloaded through the same module.
local mlp = assert(P.FromRegistry("basic_mlp", {
    input_dim=4, hidden_dim=8, output_dim=2, hidden_layers=1, dropout=0,
}))
assert(mlp:build())
local known = assert(Mimir.Model.forward({1, 2, 3, 4}, false))
assert(mlp:save(tmp .. "/mlp.safetensors"))
assert(mlp:load(tmp .. "/mlp.safetensors"))
local prediction = assert(Mimir.Model.forward({1, 2, 3, 4}, false))
assert(#prediction == #known)
for i, v in ipairs(known) do assert(math.abs(v-prediction[i]) < 1e-6) end
local supported, why = mlp:save(tmp .. "/unsupported.onnx")
assert(not supported and why:find("ONNX"))
assert(not FS.is_dir(tmp .. "/unsupported.onnx"))
print("PIPELINE_NATIVE_SERIALIZATION_OK " .. tmp)
