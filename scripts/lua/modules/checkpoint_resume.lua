-- Checkpoint resume helper for raw_folder epoch_*, step_*, step-*, final and root layouts.
-- Usage:
--   local Ckpt = dofile(ROOTWORK.."/scripts/lua/modules/checkpoint_resume.lua")
--   local dir = Ckpt.resolve_dir("checkpoint/MyModel")

---@class MimirCheckpointResumeModule
local M = {}
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")

local function file_exists(path)
  return FS.file_exists(path)
end

local function transaction_path(path)
  local name = tostring(path or ""):gsub("[/\\]+$", ""):match("([^/\\]+)$") or ""
  return name:find(".writing-", 1, true) ~= nil or name:find(".previous-", 1, true) ~= nil
end

local function read_document(path)
  if type(read_json) ~= "function" then return nil end
  local ok, document = pcall(read_json, path)
  if ok and type(document) == "table" then return document end
  return nil
end

local function relative_asset(path)
  if type(path) ~= "string" or path == "" or path:match("^[/\\]") or path:match("^%a:") then return false end
  for part in path:gmatch("[^/\\]+") do if part == ".." then return false end end
  return true
end

local function looks_like_raw_folder(dir)
  if transaction_path(dir) then return false end
  local manifest_path = FS.join(dir, "manifest.json")
  if file_exists(manifest_path) then
    -- The manifest is the last file of a RawFolder transaction. Architecture
    -- alone also exists while .writing-* is still being filled in.
    local manifest = read_document(manifest_path)
    local architecture = read_document(FS.join(dir, "model", "architecture.json"))
    if not manifest or (manifest.format ~= nil and manifest.format ~= "mimir_raw_checkpoint") or
       type(manifest.tensor_index) ~= "table" or not architecture or type(architecture.layers) ~= "table" then return false end
    for key in pairs(manifest.tensor_index) do
      if type(key) ~= "number" or key < 1 or key > #manifest.tensor_index or key % 1 ~= 0 then return false end
    end
    local names = {}
    for _, tensor in ipairs(manifest.tensor_index) do
      if type(tensor) ~= "table" or type(tensor.name) ~= "string" or tensor.name == "" or names[tensor.name] or
         not relative_asset(tensor.json_file) then return false end
      local metadata = read_document(FS.join(dir, tensor.json_file))
      if not metadata or not relative_asset(metadata.data_file) then return false end
      -- The native reader uses the tensor sidecar's data_file. Older manifests
      -- omitted the redundant bin_file entry entirely.
      if tensor.bin_file ~= nil and not relative_asset(tensor.bin_file) then return false end
      if not file_exists(FS.join(dir, "tensors", metadata.data_file)) then return false end
      names[tensor.name] = true
    end
    local components = manifest.components
    if components ~= nil and type(components) ~= "table" then return false end
    if components then
      if components.tensors ~= nil and components.tensors ~= #manifest.tensor_index then return false end
      if components.tokenizer == true and not file_exists(FS.join(dir, "tokenizer", "tokenizer.json")) then return false end
      if components.encoder == true and not file_exists(FS.join(dir, "encoder", "encoder.json")) then return false end
      if components.optimizer == true and not file_exists(FS.join(dir, "model", "training.json")) then return false end
    end
    return true
  end
  -- Retain the historical SafeTensors folder layouts. Their native reader
  -- performs complete tensor/header validation when the caller loads them.
  return file_exists(FS.join(dir, "model", "model.safetensors"))
      or file_exists(FS.join(dir, "model.safetensors"))
end

local function epoch_number(name)
  name = tostring(name or "")
  return tonumber(name:match("^epoch_(%d+)$") or name:match("^epoch_(%d+)_stop$"))
end

local function find_latest_epoch_dir(base)
  base = tostring(base or "")
  if #base == 0 then return nil end

  local entries = FS.list_dir(base)
  local epochs = {}
  for _, name in ipairs(entries) do
    if epoch_number(name) then
      local full = FS.join(base, name)
      if FS.is_dir(full) and looks_like_raw_folder(full) then
        epochs[#epochs + 1] = full
      end
    end
  end

  table.sort(epochs, function(a, b)
    local ea = epoch_number(a:match("([^/\\]+)$")) or -1
    local eb = epoch_number(b:match("([^/\\]+)$")) or -1
    if ea ~= eb then return ea < eb end
    return a < b
  end)
  if #epochs > 0 then
    return epochs[#epochs]
  end
  return nil
end

local function step_number(path_or_name)
  local name = tostring(path_or_name or ""):match("([^/\\]+)$") or ""
  return tonumber(name:match("^step[_%-](%d+)$") or name:match("^step[_%-](%d+)_stop$")) or -1
end

function M.file_exists(path)
  return file_exists(path)
end

function M.find_latest_epoch_dir(base)
  return find_latest_epoch_dir(base)
end

-- Compare actual progress when metadata is available. A final/root checkpoint
-- may be newer than the last periodic epoch or step checkpoint.
local function checkpoint_step(path)
  if type(read_json) ~= "function" then return -1 end
  local training_path = FS.join(path, "model", "training.json")
  if not file_exists(training_path) then return -1 end
  local ok, state = pcall(read_json, training_path)
  if not ok or type(state) ~= "table" then return -1 end
  return tonumber(state.step) or
    (type(state.loop) == "table" and tonumber(state.loop.global_step)) or -1
end

function M.resolve_dir(base)
  base = tostring(base or "")
  if #base == 0 or transaction_path(base) then return nil end
  local best = find_latest_epoch_dir(base)
  local best_step = best and checkpoint_step(best) or -1
  local candidates = {}
  for _, name in ipairs(FS.list_dir(base)) do
    if step_number(name) >= 0 then
      candidates[#candidates + 1] = FS.join(base, name)
    end
  end
  table.sort(candidates, function(a, b)
    return step_number(a) < step_number(b)
  end)
  candidates[#candidates + 1] = FS.join(base, "final")
  candidates[#candidates + 1] = base
  for _, path in ipairs(candidates) do
    if looks_like_raw_folder(path) then
      local step = checkpoint_step(path)
      if not best or step >= best_step then best, best_step = path, step end
    end
  end
  return best
end

return M
