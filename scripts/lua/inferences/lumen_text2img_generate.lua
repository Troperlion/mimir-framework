#!/usr/bin/env lua
---@diagnostic disable: undefined-field, need-check-nil

local Help = dofile(ROOTWORK.."/scripts/lua/modules/help_cli.lua")
Help.auto_exit_help({
  script_path = "scripts/lua/inferences/lumen_text2img_generate.lua",
  description = "Génération texte-image native depuis un checkpoint Lumen et son VAEConv.",
  options = {
    "--checkpoint PATH : checkpoint Lumen raw_folder ou dossier contenant final/step_*/epoch_* (requis)",
    "--vae-checkpoint PATH : remplace le chemin du VAEConv enregistré dans le checkpoint",
    "--text-causal-checkpoint PATH : remplace le chemin du CausalLM enregistré",
    "--text-vae-checkpoint PATH : remplace le chemin du VAEText enregistré",
    "--text-t5-checkpoint PATH : remplace le chemin du T5 enregistré",
    "--tokenizer PATH : tokenizer correspondant au vocabulaire entraîné (défaut: celui du checkpoint)",
    "--prompt TEXT : description de l'image",
    "--seed N : graine (1337)", "--steps N : étapes de diffusion (défaut: sampling.steps du checkpoint, sinon 30)",
    "--sampler NAME : remplace cfg.sampler (noms découverts via inspect_architectures.lua --samplers)",
    "--scheduler NAME : remplace cfg.scheduler (catalogue natif --schedulers)",
    "--sampler-eta N / --sampler-noise N / --scheduler-rho N : paramètres stochastiques et Karras (1 / 1 / 7)",
    "--guidance N : guidage (5)", "--out PATH : image PPM (lumen-output.ppm)",
    "--headless / --no-viz : génération unique en ligne de commande, sans panneau de réglages",
    "Par défaut, si Viz est disponible : éditer prompt/seed/steps/guidance/sortie et sélectionner sampler/scheduler, puis cliquer Générer.",
    "--vae-scale N : échelle latente positive, nécessaire au smoke test sans checkpoint",
    "--allow-untrained : autorise explicitement un débruiteur aléatoire pour un smoke test",
  },
  examples = { './bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- --checkpoint checkpoint/lumen --prompt "un paysage" --out outputs/lumen.ppm' },
})
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local Checkpoint = dofile(ROOTWORK.."/scripts/lua/modules/checkpoint_resume.lua")

local function die(message)
  error("[lumen_text2img] " .. tostring(message), 0)
end

local function check(ok, err, operation)
  if not ok then die(operation .. ": " .. tostring(err or "échec")) end
end

local function write_ppm(path, pixels, width, height, channels)
  local file, err = io.open(path, "wb")
  if not file then return false, err end
  file:write(string.format("P6\n%d %d\n255\n", width, height))
  local chunk = {}
  for pixel = 0, width * height - 1 do
    local offset = pixel * channels
    local red = pixels[offset + 1] or 0
    local green = channels == 1 and red or (pixels[offset + 2] or 0)
    local blue = channels == 1 and red or (pixels[offset + 3] or 0)
    chunk[#chunk + 1] = string.char(math.max(0, math.min(255, math.floor(red + 0.5))))
    chunk[#chunk + 1] = string.char(math.max(0, math.min(255, math.floor(green + 0.5))))
    chunk[#chunk + 1] = string.char(math.max(0, math.min(255, math.floor(blue + 0.5))))
    if #chunk >= 8192 then
      file:write(table.concat(chunk))
      chunk = {}
    end
  end
  if #chunk > 0 then file:write(table.concat(chunk)) end
  file:close()
  return true
end

local opts = Args.parse(arg)
local prompt = Args.get_str(opts, "prompt", "a cinematic portrait, detailed lighting")
local seed = Args.get_int(opts, "seed", 1337)
local steps
local guidance = Args.get_num(opts, "guidance", 5.0)
local checkpoint = Args.get_str(opts, "checkpoint", "")
local tokenizer = Args.get_str(opts, "tokenizer", "")
local output = Args.get_str(opts, "out", "lumen-output.ppm")

local cfg, cfg_err = Mimir.Architectures.default_config("lumen_diffusion")
if type(cfg) ~= "table" then die(cfg_err or "architecture lumen_diffusion indisponible") end

if checkpoint ~= "" then
  checkpoint = Checkpoint.resolve_dir(checkpoint)
  if not checkpoint then die("aucun checkpoint Lumen raw_folder exploitable") end
  local path = FS.join(checkpoint, "model", "architecture.json")
  local architecture = read_json(path)
  local saved = type(architecture) == "table" and architecture.model_config
  if type(saved) ~= "table" then die("model_config absent dans " .. path) end
  if saved.type ~= "lumen_diffusion" then die("checkpoint attendu: lumen_diffusion") end
  for key, value in pairs(saved) do cfg[key] = value end
  if tokenizer == "" then tokenizer = FS.join(checkpoint, "tokenizer", "tokenizer.json") end
elseif not Args.get_bool(opts, "allow-untrained", false) then
  die("--checkpoint est requis (ou --allow-untrained pour un smoke test)")
end
local sampling_overrides={}
for _,key in ipairs({"sampler","scheduler"}) do
  if opts[key]~=nil then sampling_overrides[key]=Args.get_str(opts,key,nil) end
end
for flag,key in pairs({["sampler-eta"]="eta",["sampler-noise"]="noise_scale",["scheduler-rho"]="rho"}) do
  if opts[flag]~=nil then sampling_overrides[key]=Args.get_num(opts,flag,nil) end
end
local sampling
if Mimir.Sampling and type(Mimir.Sampling.select)=="function" then
  local err;sampling,err=Mimir.Sampling.select(cfg,sampling_overrides)
  if not sampling then die(err or "sélection de sampling invalide") end
else
  sampling={sampler=cfg.sampler or "ddim",scheduler=cfg.scheduler or "normal",steps=30}
  for k,v in pairs(sampling_overrides) do sampling[k]=v end
end
print("[lumen_text2img] sampler="..sampling.sampler.." scheduler="..sampling.scheduler)
steps = Args.get_int(opts, "steps", sampling.steps or 30)
local saved_cfg = {}
for key, value in pairs(cfg) do saved_cfg[key] = value end
cfg.sampler=sampling.sampler
cfg.scheduler=sampling.scheduler
if tokenizer == "" then tokenizer = "checkpoint/base_tokenizer/tokenizer.json" end
if seed < -2147483648 or seed > 2147483647 then die("--seed doit être un entier int32") end
if steps < 1 then die("--steps doit être positif") end
if guidance ~= guidance or guidance < 0 or guidance == math.huge then die("--guidance doit être fini et positif ou nul") end

cfg.image_w = Args.get_int(opts, "image-w", cfg.image_w)
cfg.image_h = Args.get_int(opts, "image-h", cfg.image_h)
cfg.image_c = Args.get_int(opts, "image-c", cfg.image_c)
cfg.latent_w = Args.get_int(opts, "latent-w", cfg.latent_w)
cfg.latent_h = Args.get_int(opts, "latent-h", cfg.latent_h)
cfg.latent_c = Args.get_int(opts, "latent-c", cfg.latent_c)
cfg.vae_checkpoint = Args.get_str(opts, "vae-checkpoint", cfg.vae_checkpoint or "")
for _, key in ipairs({"text_causal_checkpoint", "text_vae_checkpoint", "text_t5_checkpoint"}) do
  cfg[key] = Args.get_str(opts, key:gsub("_", "-"), cfg[key] or "")
end
cfg.vae_base_channels = Args.get_int(opts, "vae-base-channels", cfg.vae_base_channels or 16)
cfg.vae_stochastic_latent = Args.get_bool(opts, "vae-stochastic-latent",
  cfg.vae_stochastic_latent ~= false)
cfg.vae_resnet = Args.get_bool(opts, "vae-resnet", cfg.vae_resnet ~= false)
cfg.vae_attention = Args.get_bool(opts, "vae-attn", cfg.vae_attention ~= false)
cfg.vae_use_skip_connections = Args.get_bool(opts, "vae-use-skip-connections",
  cfg.vae_use_skip_connections ~= false)
cfg.vae_use_encoder_prior = Args.get_bool(opts, "vae-encoder-prior",
  cfg.vae_use_encoder_prior ~= false)
cfg.vae_enc_norm = Args.get_str(opts, "vae-enc-norm", cfg.vae_enc_norm or "none")
cfg.vae_dec_norm = Args.get_str(opts, "vae-dec-norm", cfg.vae_dec_norm or "groupnorm")
cfg.vae_decoder_upsample = Args.get_str(opts, "vae-decoder-upsample",
  cfg.vae_decoder_upsample or "nearest_conv")
cfg.vae_enc_gn_groups = Args.get_int(opts, "vae-enc-gn-groups", cfg.vae_enc_gn_groups or 16)
cfg.vae_dec_gn_groups = Args.get_int(opts, "vae-dec-gn-groups", cfg.vae_dec_gn_groups or 32)
cfg.vae_attn_heads = Args.get_int(opts, "vae-attn-heads", cfg.vae_attn_heads or 4)
cfg.vae_attn_max_tokens = Args.get_int(opts, "vae-attn-max-tokens",
  cfg.vae_attn_max_tokens or 4096)
cfg.vae_resnet_max_tokens = Args.get_int(opts, "vae-resnet-max-tokens",
  cfg.vae_resnet_max_tokens or 4096)
cfg.vae_scale = Args.get_num(opts, "vae-scale", cfg.vae_scale or 0.0)
cfg.vae_shift = Args.get_num(opts, "vae-shift", cfg.vae_shift or 0.0)
cfg.patch_size = Args.get_int(opts, "patch-size", cfg.patch_size)
cfg.hidden_size = Args.get_int(opts, "hidden-size", cfg.hidden_size)
cfg.depth = Args.get_int(opts, "depth", cfg.depth)
cfg.mlp_ratio = Args.get_num(opts, "mlp-ratio", cfg.mlp_ratio)
cfg.seed = seed
if checkpoint ~= "" then
  for key, value in pairs(saved_cfg) do
    if key ~= "seed" and key ~= "sampler" and key ~= "scheduler" and not key:match("_checkpoint$") and cfg[key] ~= value then
      die("configuration incompatible avec le checkpoint: " .. key)
    end
  end
end

if not cfg.vae_scale or cfg.vae_scale <= 0 or cfg.vae_scale ~= cfg.vae_scale or cfg.vae_scale == math.huge then
  die("calibration VAE absente: utiliser un checkpoint Lumen calibré, ou --vae-scale pour un smoke test sans checkpoint")
end
if cfg.image_w <= 0 or cfg.image_h <= 0 then die("--image-w et --image-h doivent être positifs") end
if cfg.latent_w <= 0 or cfg.latent_h <= 0 or cfg.latent_c <= 0 then
  die("--latent-w, --latent-h et --latent-c doivent être positifs")
end
if cfg.vae_checkpoint == "" then
  die("--vae-checkpoint est requis (dossier epoch_* du VAEConv entraîné)")
end
local resolved_vae_checkpoint = Checkpoint.resolve_dir(cfg.vae_checkpoint)
if not resolved_vae_checkpoint then
  die("--vae-checkpoint ne contient aucun checkpoint VAEConv exploitable: " ..
    cfg.vae_checkpoint)
end
if resolved_vae_checkpoint ~= cfg.vae_checkpoint then
  print("[lumen_text2img] checkpoint VAE résolu: " .. resolved_vae_checkpoint)
  cfg.vae_checkpoint = resolved_vae_checkpoint
end
-- Imported text layers are rebuilt before the complete Lumen weights are loaded.
-- Resolve run directories exactly as training does, including moved checkpoints.
for _, key in ipairs({"text_causal_checkpoint", "text_vae_checkpoint", "text_t5_checkpoint"}) do
  if cfg[key] ~= "" then
    local resolved = Checkpoint.resolve_dir(cfg[key])
    if not resolved then die(key .. " ne contient aucun checkpoint exploitable: " .. cfg[key]) end
    cfg[key] = resolved
  end
end
if checkpoint ~= "" then print("[lumen_text2img] checkpoint Lumen: " .. checkpoint) end
print("[lumen_text2img] VAEConv: " .. cfg.vae_checkpoint)
for _, key in ipairs({"text_causal_checkpoint", "text_vae_checkpoint", "text_t5_checkpoint"}) do
  if cfg[key] ~= "" then print("[lumen_text2img] " .. key .. ": " .. cfg[key]) end
end

if cfg.patch_size < 1 or cfg.latent_w % cfg.patch_size ~= 0 or
    cfg.latent_h % cfg.patch_size ~= 0 then
  die("--patch-size doit diviser exactement --latent-w et --latent-h")
end
if cfg.image_c ~= 1 and cfg.image_c ~= 3 and cfg.image_c ~= 4 then
  die("--image-c doit valoir 1, 3 ou 4")
end

if tokenizer ~= "" then
  local ok_tokenizer, tokenizer_err = Mimir.Tokenizer.load(tokenizer)
  check(ok_tokenizer, tokenizer_err, "Tokenizer.load")
end
local dtype_aliases = { F32 = "float32", F16 = "float16", BF16 = "bfloat16", FP32 = "float32", FP16 = "float16" }
if cfg.dtype then cfg.dtype = dtype_aliases[tostring(cfg.dtype):upper()] or cfg.dtype end
local ok_create, create_err = Mimir.Model.create("lumen_diffusion", cfg)
check(ok_create, create_err, "Model.create")
if checkpoint ~= "" then
  local effective, effective_err = Mimir.Model.get_config()
  if type(effective) ~= "table" then die(effective_err or "Model.get_config impossible") end
  for _, key in ipairs({"image_w", "image_h", "image_c", "latent_w", "latent_h", "latent_c"}) do
    if effective[key] ~= saved_cfg[key] then
      die("VAE incompatible avec la géométrie Lumen entraînée: " .. key)
    end
  end
end
local ok_allocate, allocate_err = Mimir.Model.allocate_params()
check(ok_allocate, allocate_err, "Model.allocate_params")

if checkpoint ~= "" then
  local migrate_legacy_graph = (tonumber(saved_cfg.architecture_version) or 0) < 7
  local ok_load, load_err = Mimir.Serialization.load(checkpoint, "raw_folder", {
    load_tokenizer = false,
    load_encoder = false,
    load_optimizer = false,
    strict_mode = not migrate_legacy_graph,
    load_layer_metadata = not migrate_legacy_graph,
    apply_model_config = not migrate_legacy_graph,
    validate_checksums = true,
  })
  check(ok_load, load_err, "Serialization.load")
  if migrate_legacy_graph then
    print("[lumen_text2img] migration Lumen vers v7 : contexte et timestep normalisés, branches contrôlées ; les nouveaux paramètres nécessitent une reprise d'entraînement")
  end
else
  local ok_init, init_err = Mimir.Model.init_weights("xavier", seed)
  check(ok_init, init_err, "Model.init_weights")
  io.stderr:write("[lumen_text2img] avertissement: débruiteur non entraîné (aucun --checkpoint); " ..
    "utiliser OMP_NUM_THREADS=1 pour un smoke test bit-reproductible\n")
end

if Mimir.Sampling and type(Mimir.Sampling.configure)=="function" then
  check(Mimir.Sampling.configure(sampling),nil,"Sampling.configure(inference)")
end

local function generate(settings)
  local selected={};for k,v in pairs(sampling)do selected[k]=v end
  selected.sampler=settings.sampler or selected.sampler
  selected.scheduler=settings.scheduler or selected.scheduler
  local pixels, width_or_error, height, channels =
    Mimir.Model.lumen_text2img(settings.prompt, settings.seed, settings.steps, settings.guidance, selected)
  if type(pixels) ~= "table" then die(width_or_error or "génération impossible") end

  FS.mkdir_p(FS.dirname(settings.output))
  local ok_write, write_err = write_ppm(settings.output, pixels, width_or_error, height, channels)
  if not ok_write then die("écriture PPM: " .. tostring(write_err)) end
  print(string.format("[lumen_text2img] image écrite: %s (%dx%dx%d, seed=%d, sampler=%s, scheduler=%s)",
    settings.output, width_or_error, height, channels, settings.seed,selected.sampler,selected.scheduler))
  return pixels, width_or_error, height, channels
end

local settings = {prompt=prompt,seed=seed,steps=steps,guidance=guidance,output=output,sampler=sampling.sampler,scheduler=sampling.scheduler}
local InferenceUI = dofile(ROOTWORK.."/scripts/lua/modules/lumen_inference_ui.lua")
local handled, viz_reason = InferenceUI.run(settings, generate, {
  disabled=Args.get_bool(opts,"headless",false) or not Args.get_bool(opts,"viz",true),
})
if not handled then
  if viz_reason then print("[lumen_text2img] Viz indisponible ("..viz_reason.."); génération en ligne de commande.") end
  generate(settings)
end
