---@diagnostic disable: undefined-global

-- Créer, inspecter ou fusionner un adaptateur LoRA/DoRA natif depuis un checkpoint de base.
local Help = dofile(ROOTWORK .. "/scripts/lua/modules/help_cli.lua")
Help.auto_exit_help({
  script_path = "scripts/lua/tools/model_adapter.lua",
  description = "Créer un adaptateur initial sans apprentissage, inspecter ses matrices, ou fusionner un adaptateur entraîné dans une copie du modèle de base.",
  options = {
    "--action <create|info|merge>  Opération obligatoire.",
    "--base <checkpoint>          Checkpoint de base exact, SafeTensors ou RawFolder (obligatoire).",
    "--adapter <file>             Adaptateur SafeTensors natif : sortie de create, entrée de info/merge (obligatoire).",
    "--type <lora|dora>           Méthode de create (défaut : lora).",
    "--rank <integer>             Rang de create, entier positif (défaut : 4).",
    "--alpha <number>             Échelle alpha/rank de create (défaut : 4).",
    "--seed <integer>             Graine de create (défaut : 42).",
    "--target-modules <a,b,...>    Noms exacts ou suffixes de layers ; défaut : toutes matrices compatibles (create).",
    "--out <checkpoint>           Sortie du modèle fusionné (obligatoire pour merge).",
    "--format <safetensors|raw_folder> Format de --out (merge ; défaut : safetensors).",
  },
  examples = {
    "./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action create --base base.safetensors --adapter task.safetensors --type dora --rank 8 --alpha 16 --target-modules q_proj,v_proj",
    "./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action info --base base.safetensors --adapter task.safetensors",
    "./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action merge --base base.safetensors --adapter task.safetensors --out merged.safetensors",
  },
})

local Args = assert(loadfile(ROOTWORK .. "/scripts/lua/modules/args.lua"))({defer_monitor = true})
local opts, positional = Args.parse(arg, {defer_monitor = true})
local function die(message)
  error("[model_adapter] " .. tostring(message), 0)
end
if #positional > 0 then die("arguments positionnels inattendus ; utiliser --help") end

local known = {action = true, base = true, adapter = true, type = true,
  rank = true, alpha = true, seed = true, ["target-modules"] = true,
  out = true, format = true}
for key in pairs(opts) do
  if not known[key] then die("option inconnue : --" .. key) end
end
local function text(key, default)
  if opts[key] == nil then
    if default ~= nil then return default end
    die("option obligatoire : --" .. key)
  end
  if type(opts[key]) ~= "string" or opts[key] == "" then
    die("--" .. key .. " exige une valeur")
  end
  return Args.get_str(opts, key, default)
end
local function number(key, default, integer)
  if opts[key] == nil then return default end
  local value = tonumber(text(key))
  if value == nil or value ~= value or math.abs(value) == math.huge or
      (integer and value ~= math.floor(value)) then
    die("--" .. key .. " exige " .. (integer and "un entier" or "un nombre fini"))
  end
  return value
end
local function checked(ok, error_message)
  if not ok then die(error_message or "opération échouée") end
  return ok
end

local action = text("action")
if action ~= "create" and action ~= "info" and action ~= "merge" then
  die("--action doit être create, info ou merge")
end
local base_path, adapter_path = text("base"), text("adapter")
if base_path == adapter_path then die("--base et --adapter doivent être distincts") end

local creation
local output_path, output_format
if action == "create" then
  creation = {type = text("type", "lora"), rank = number("rank", 4, true),
    alpha = number("alpha", 4, false), seed = number("seed", 42, true)}
  if opts["target-modules"] ~= nil then
    local names = text("target-modules")
    creation.target_modules = {}
    for name in (names .. ","):gmatch("(.-),") do
      name = name:match("^%s*(.-)%s*$")
      if name == "" then die("--target-modules contient une cible vide") end
      creation.target_modules[#creation.target_modules + 1] = name
    end
  end
elseif action == "merge" then
  output_path = text("out")
  output_format = text("format", "safetensors")
  if output_format ~= "safetensors" and output_format ~= "raw_folder" then
    die("--format doit être safetensors ou raw_folder")
  end
  if output_path == base_path or output_path == adapter_path then
    die("--out doit être distinct de --base et --adapter")
  end
end
if action ~= "create" then
  for _, key in ipairs({"type", "rank", "alpha", "seed", "target-modules"}) do
    if opts[key] ~= nil then die("--" .. key .. " est réservé à create") end
  end
end
if action ~= "merge" and (opts.out ~= nil or opts.format ~= nil) then
  die("--out et --format sont réservés à merge")
end
if type(Mimir) ~= "table" or type(Mimir.Model) ~= "table" then
  die("lancer ce script avec ./bin/mimir --lua")
end

checked(Mimir.Serialization.load(base_path, "auto", {load_optimizer = false}))
if action == "create" then
  checked(Mimir.Model.create_adapter(creation))
  checked(Mimir.Model.save_adapter(adapter_path))
  io.stdout:write("[model_adapter] Adaptateur initial sauvegardé (sans apprentissage) : " .. adapter_path .. "\n")
else
  checked(Mimir.Model.load_adapter(adapter_path, {load_optimizer = false}))
end

local info, info_error = Mimir.Model.adapter_info()
if not info then die(info_error) end
local Json = dofile(ROOTWORK .. "/scripts/lua/modules/mpk.lua")
io.stdout:write(Json.encode_json(info) .. "\n")
if action == "merge" then
  checked(Mimir.Model.merge_adapter())
  checked(Mimir.Serialization.save(output_path, output_format, {save_optimizer = false}))
  io.stdout:write("[model_adapter] Modèle fusionné sauvegardé : " .. output_path .. "\n")
end
return info
