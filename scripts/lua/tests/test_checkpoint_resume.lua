-- Pure resolver regression: published checkpoints, transaction debris and assets.
local original_dofile, original_read_json = dofile, read_json
local files, documents, directories = {}, {}, {}
ROOTWORK = ROOTWORK or "."
local function published(path, step)
  local architecture = path .. "/model/architecture.json"
  local manifest = path .. "/manifest.json"
  files[architecture], files[manifest] = true, true
  documents[architecture] = {layers={}}
  documents[manifest] = {format="mimir_raw_checkpoint", tensor_index={
    {name="weight",json_file="tensors/weight.json",bin_file="tensors/weight.bin"}
  },components={optimizer=true}}
  files[path .. "/tensors/weight.json"], files[path .. "/tensors/weight.bin"] = true, true
  documents[path .. "/tensors/weight.json"] = {data_file="weight.bin",byte_size=4,dtype="F32",shape={1}}
  files[path .. "/model/training.json"] = true
  documents[path .. "/model/training.json"] = {step=step}
end
local fs = {
  join=function(...) return table.concat({...}, "/") end,
  list_dir=function(path) return directories[path] or {} end,
  is_dir=function() return true end,
  file_exists=function(path) return files[path] == true end,
}
read_json = function(path) return documents[path] end
dofile = function(path)
  if path:match("/scripts/lua/modules/fs.lua$") then return fs end
  return original_dofile(path)
end
local ckpt = original_dofile(ROOTWORK .. "/scripts/lua/modules/checkpoint_resume.lua")
dofile = original_dofile

directories.runs = {"epoch_9","epoch_10","epoch_11","epoch_999_notes",
  "epoch_99.writing-123-0","epoch_98.previous-123-0","step_500.writing-123-0","step-499.previous-123-0"}
published("runs/epoch_9",9);published("runs/epoch_10",10)
-- Even fully formed transaction folders and notes are never published names.
for _, name in ipairs({"epoch_999_notes","epoch_99.writing-123-0","epoch_98.previous-123-0",
  "step_500.writing-123-0","step-499.previous-123-0"}) do published("runs/" .. name,999) end
files["runs/epoch_11/model/architecture.json"] = true
documents["runs/epoch_11/model/architecture.json"] = {layers={}}
assert(ckpt.resolve_dir("runs") == "runs/epoch_10")
assert(ckpt.resolve_dir("runs/epoch_10") == "runs/epoch_10")
assert(ckpt.resolve_dir("runs/epoch_99.writing-123-0") == nil)
assert(ckpt.resolve_dir("runs/epoch_98.previous-123-0") == nil)
assert(ckpt.resolve_dir("missing") == nil)

published("runs/final",15)
assert(ckpt.resolve_dir("runs") == "runs/final")
published("runs",20)
assert(ckpt.resolve_dir("runs") == "runs")
files["runs/manifest.json"], files["runs/final/manifest.json"] = nil, nil
directories.runs[#directories.runs+1] = "step_20"
published("runs/step_20",20)
assert(ckpt.resolve_dir("runs") == "runs/step_20")
directories.runs[#directories.runs+1] = "step-21"
published("runs/step-21",21)
assert(ckpt.resolve_dir("runs") == "runs/step-21")

-- Publication requires readable manifests, architecture and referenced assets.
directories.broken = {"epoch_1","epoch_2","epoch_3","epoch_4","epoch_5"}
for i=1,5 do published("broken/epoch_" .. i,i) end
documents["broken/epoch_2/manifest.json"] = "unreadable JSON"
files["broken/epoch_3/tensors/weight.bin"] = nil
documents["broken/epoch_4/tensors/weight.json"] = nil
files["broken/epoch_5/model/training.json"] = nil
assert(ckpt.resolve_dir("broken") == "broken/epoch_1")
documents["broken/epoch_5/manifest.json"].components.optimizer = false
documents["broken/epoch_5/manifest.json"].components.tokenizer = true
assert(ckpt.resolve_dir("broken") == "broken/epoch_1")
files["broken/epoch_5/tokenizer/tokenizer.json"] = true
assert(ckpt.resolve_dir("broken") == "broken/epoch_5")
documents["broken/epoch_5/manifest.json"].tensor_index[1].bin_file = "../outside.bin"
assert(ckpt.resolve_dir("broken") == "broken/epoch_1")

directories.counts = {"epoch_1","epoch_2"}
published("counts/epoch_1",1);published("counts/epoch_2",2)
documents["counts/epoch_2/manifest.json"].components.tensors = 2
assert(ckpt.resolve_dir("counts") == "counts/epoch_1")
documents["counts/epoch_2/manifest.json"].components.tensors = 1
assert(ckpt.resolve_dir("counts") == "counts/epoch_2")

-- STOP checkpoints, older manifests and SafeTensors directory layouts survive.
directories.compat = {"epoch_1","epoch_1_stop"}
published("compat/epoch_1",1);published("compat/epoch_1_stop",2)
local legacy = documents["compat/epoch_1_stop/manifest.json"]
legacy.format, legacy.tensor_index[1].bin_file = nil, nil
assert(ckpt.resolve_dir("compat") == "compat/epoch_1_stop")
directories.safe = {"epoch_9","epoch_10"}
files["safe/epoch_9/model/model.safetensors"] = true
files["safe/epoch_10/model.safetensors"] = true
assert(ckpt.resolve_dir("safe") == "safe/epoch_10")
read_json = original_read_json
print("CHECKPOINT_RESUME_RESOLVER_OK published epochs/steps/final/root, transaction exclusion, complete assets and legacy layouts")
