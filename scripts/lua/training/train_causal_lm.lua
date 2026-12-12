-- Thin configuration entry point. Dataset preparation, BPE, BOS/EOS framing,
-- control tags, sampling, loss, optimizer steps and metrics belong to the
-- native CausalLMModel. seq_len is the training window; inference grows to the
-- complete prompt length at runtime. --steps is the number of steps per epoch;
-- --epochs (alias --epoch) is the total target epoch count, also on resume.
-- Indexed preparation scans all profiles/splits before training the selected train split.
-- --force accepts index changes on resume, without changing existing IDs/BPE rules.
dofile(ROOTWORK .. "/scripts/lua/modules/causal_lm_help.lua").show("training")

local DEFAULT_CONFIG_PATH = "configs/causal_lm.json"
local Args = dofile(ROOTWORK .. "/scripts/lua/modules/args.lua")
local FS = dofile(ROOTWORK .. "/scripts/lua/modules/fs.lua")
local CheckpointResume = dofile(ROOTWORK .. "/scripts/lua/modules/checkpoint_resume.lua")
-- DDP must initialize before monitor threads start; rank 0 opens the UI later.
local opts = Args.parse(arg, {defer_monitor = true}) or {}
local TrainingDataset = dofile((ROOTWORK or ".").."/scripts/lua/modules/training_dataset.lua")
local config_path = Args.get_str(opts, "conf", Args.get_str(opts, "config", DEFAULT_CONFIG_PATH))

if
  type(CONF) ~= "table" or type(CONF.model) ~= "table" or type(CONF.training) ~= "table" or
    type(CONF.dataset) ~= "table"
 then
  local loaded, load_err = read_json(config_path)
  assert(type(loaded) == "table", "cannot load causal LM config '" .. config_path .. "': " .. tostring(load_err))
  CONF = loaded
end
assert(
  type(CONF.model) == "table" and type(CONF.training) == "table" and type(CONF.dataset) == "table",
  "causal LM config requires model, training and dataset sections"
)
CONF.tokenizer = type(CONF.tokenizer) == "table" and CONF.tokenizer or {}

local function apply_cli(tbl, field, arg_name, getter)
  if opts[arg_name] ~= nil then
    tbl[field] = getter(opts, arg_name, tbl[field])
  end
end

apply_cli(CONF.dataset, "streaming", "dataset-streaming", Args.get_bool)
apply_cli(CONF.dataset, "block_bytes", "dataset-block-bytes", Args.get_int)
apply_cli(CONF.dataset, "steps_per_block", "dataset-steps-per-block", Args.get_int)
apply_cli(CONF.dataset, "profile", "dataset-profile", Args.get_str)
apply_cli(CONF.dataset, "text_path", "corpus", Args.get_str)
apply_cli(CONF.dataset, "text_path", "text-path", Args.get_str)
apply_cli(CONF.tokenizer, "path", "tokenizer", Args.get_str)
apply_cli(CONF.tokenizer, "bpe_merges", "bpe-merges", Args.get_int)
apply_cli(CONF.model, "vocab_size", "vocab-size", Args.get_int)
apply_cli(CONF.model, "seq_len", "seq-len", Args.get_int)
apply_cli(CONF.model, "seq_len", "train-window", Args.get_int)
apply_cli(CONF.model, "d_model", "d-model", Args.get_int)
apply_cli(CONF.model, "num_layers", "layers", Args.get_int)
apply_cli(CONF.model, "num_heads", "heads", Args.get_int)
apply_cli(CONF.model, "causal_arch_version", "causal-arch-version", Args.get_int)
apply_cli(CONF.model, "full_attention_interval", "full-attention-interval", Args.get_int)
apply_cli(CONF.model, "attention_head_dim", "attention-head-dim", Args.get_int)
apply_cli(CONF.model, "linear_num_key_heads", "linear-key-heads", Args.get_int)
apply_cli(CONF.model, "linear_num_value_heads", "linear-value-heads", Args.get_int)
apply_cli(CONF.model, "linear_key_head_dim", "linear-key-head-dim", Args.get_int)
apply_cli(CONF.model, "linear_value_head_dim", "linear-value-head-dim", Args.get_int)
apply_cli(CONF.model, "linear_conv_kernel", "linear-conv-kernel", Args.get_int)
apply_cli(CONF.model, "partial_rotary_factor", "partial-rotary-factor", Args.get_num)

apply_cli(CONF.model, "num_kv_heads", "kv-heads", Args.get_int)
apply_cli(CONF.model, "mlp_hidden", "mlp-hidden", Args.get_int)
apply_cli(CONF.model, "reflection_steps", "reflection-steps", Args.get_int)
apply_cli(CONF.model, "latent_dim", "latent-dim", Args.get_int)
apply_cli(CONF.model, "local_conv_kernel", "local-conv-kernel", Args.get_int)
apply_cli(CONF.model, "local_conv_dilation", "local-conv-dilation", Args.get_int)
apply_cli(CONF.model, "fused_swiglu", "fused-swiglu", Args.get_bool)
apply_cli(CONF.model, "dtype", "dtype", Args.get_str)
apply_cli(CONF.training, "steps", "steps", Args.get_int)
apply_cli(CONF.training, "epochs", "epoch", Args.get_int)
apply_cli(CONF.training, "epochs", "epochs", Args.get_int)
apply_cli(CONF.training, "learning_rate", "learning-rate", Args.get_num)
apply_cli(CONF.training, "learning_rate", "lr", Args.get_num)
apply_cli(CONF.training, "optimizer", "optimizer", Args.get_str)
apply_cli(CONF.training, "seed", "seed", Args.get_int)
apply_cli(CONF.training, "tokenizer_threads", "tokenizer-threads", Args.get_int)
apply_cli(CONF.training, "bpe_threads", "bpe-threads", Args.get_int)
apply_cli(CONF.training, "tokenizer_cache_enabled", "tokenizer-cache", Args.get_bool)
apply_cli(CONF.training, "tokenizer_cache_path", "tokenizer-cache-path", Args.get_str)
apply_cli(CONF.training, "tokenizer_cache_seconds", "tokenizer-cache-seconds", Args.get_num)
apply_cli(CONF.training, "weight_decay", "weight-decay", Args.get_num)
apply_cli(CONF.training, "gradient_accumulation_steps", "gradient-accumulation-steps", Args.get_int)
apply_cli(CONF.training, "grad_clip_norm", "grad-clip-norm", Args.get_num)
apply_cli(CONF.training, "warmup_steps", "warmup-steps", Args.get_int)
apply_cli(CONF.training, "rl_enabled", "rl", Args.get_bool)
apply_cli(CONF.training, "rl_accuracy_first", "rl-accuracy-first", Args.get_bool)
apply_cli(CONF.training, "rl_reference_weight", "rl-reference-weight", Args.get_num)
apply_cli(CONF.training, "validation_sampling", "validation-sampling", Args.get_str)
apply_cli(CONF.dataset, "sampling", "dataset-sampling", Args.get_str)
apply_cli(CONF.training, "rl_mode", "rl-mode", Args.get_str)
apply_cli(CONF.training, "rl_max_new_tokens", "rl-max-new-tokens", Args.get_int)
apply_cli(CONF.training, "rl_every_steps", "rl-every-steps", Args.get_int)
apply_cli(CONF.training, "rl_scale", "rl-scale", Args.get_num)
apply_cli(CONF.training, "rl_reward_correct", "rl-reward-correct", Args.get_num)
apply_cli(CONF.training, "rl_penalty_incorrect", "rl-penalty-incorrect", Args.get_num)
apply_cli(CONF.training, "rl_penalty_repetition", "rl-penalty-repetition", Args.get_num)
apply_cli(CONF.training, "rl_penalty_empty", "rl-penalty-empty", Args.get_num)
apply_cli(CONF.training, "log_every", "log-every", Args.get_int)
apply_cli(CONF.training, "save_every", "save-every", Args.get_int)
apply_cli(CONF.training, "checkpoint_dir", "checkpoint-dir", Args.get_str)
apply_cli(CONF.training, "resume", "resume", Args.get_bool)
apply_cli(CONF.training, "amp", "amp", Args.get_bool)
apply_cli(CONF.training, "amp_dtype", "amp-dtype", Args.get_str)
apply_cli(CONF.training, "ddp", "ddp", Args.get_bool)
apply_cli(CONF.training, "validation_generate_preview", "validation-generate-preview", Args.get_bool)
apply_cli(CONF.training, "validation_preview_items", "validation-preview-items", Args.get_int)
apply_cli(CONF.training, "validation_preview_tokens", "validation-preview-tokens", Args.get_int)
apply_cli(CONF.training, "validation_reward_correct", "validation-reward-correct", Args.get_num)
apply_cli(CONF.training, "validation_penalty_incorrect", "validation-penalty-incorrect", Args.get_num)
apply_cli(CONF.training, "validation_penalty_repetition", "validation-penalty-repetition", Args.get_num)
apply_cli(CONF.training, "validation_penalty_empty", "validation-penalty-empty", Args.get_num)
CONF = Args.apply_overrides(CONF, opts)
-- The native causal preparer retains resume/profile-transition and streaming rules.
local dataset_selection = TrainingDataset.resolve(opts, {defer_manifest=true,
  aliases={"text-path","corpus","dataset-root","context-dir"},config=CONF.dataset})
CONF.dataset.text_path = dataset_selection.source
if dataset_selection.profile_explicit then CONF.dataset.profile = dataset_selection.profile end


local model_cfg = CONF.model
local train_cfg = CONF.training
local tokenizer_cfg = CONF.tokenizer

local checkpoint_dir = train_cfg.checkpoint_dir or "checkpoints/causal_lm"
local resume_from = Args.get_str(opts, "resume-from", Args.get_str(opts, "resume-dir", nil))
local resume_requested = resume_from ~= nil or
  Args.get_bool(opts, "resume", train_cfg.resume == true) == true
local resume_dir = nil
local resume_architecture = nil
local resume_model_config = nil
if resume_requested then
  resume_dir = resume_from or CheckpointResume.resolve_dir(checkpoint_dir)
  if resume_dir then
    local architecture_path = FS.join(resume_dir, "model", "architecture.json")
    local tokenizer_checkpoint_path = FS.join(resume_dir, "tokenizer", "tokenizer.json")
    local ok_architecture, loaded_architecture = pcall(read_json, architecture_path)
    assert(ok_architecture and type(loaded_architecture) == "table",
      "checkpoint de reprise illisible: " .. architecture_path)
    assert(loaded_architecture.model_name == "causal_lm" or
      loaded_architecture.model_type == "causal_lm" or
      (type(loaded_architecture.model_config) == "table" and
        (loaded_architecture.model_config.architecture == "causal_lm" or
         loaded_architecture.model_config.type == "causal_lm")),
      "le checkpoint sélectionné n'est pas un modèle causal_lm: " .. tostring(resume_dir))
    assert(CheckpointResume.file_exists(tokenizer_checkpoint_path),
      "tokenizer absent du checkpoint: " .. tokenizer_checkpoint_path)
    assert(type(loaded_architecture.model_config) == "table",
      "model_config absent du checkpoint: " .. tostring(resume_dir))
    local training_path = FS.join(resume_dir, "model", "training.json")
    local ok_training, loaded_training = pcall(read_json, training_path)
    assert(ok_training and type(loaded_training) == "table" and loaded_training.has_optimizer == true,
      "état d'optimiseur absent ou illisible dans le checkpoint: " .. training_path)
    resume_architecture = loaded_architecture
    resume_model_config = loaded_architecture.model_config
  elseif resume_from then
    error("checkpoint demandé introuvable ou invalide: " .. tostring(resume_from))
  else
    print("[causal_lm] aucun checkpoint trouvé; démarrage depuis une initialisation neuve")
    resume_requested = false
    train_cfg.resume = false
  end
end

-- A different explicit profile starts a new training phase on the checkpoint weights.
if Args.get_bool(opts, "force", false) then
  assert(resume_dir, "--force exige un checkpoint de reprise et son tokenizer existant; aucune étude BPE n'est effectuée")
end
local profile_transition = resume_model_config ~= nil and CONF.dataset.profile ~= nil and
  CONF.dataset.profile ~= resume_model_config.dataset_profile
if profile_transition then
  assert(type(CONF.dataset.profile) == "string" and CONF.dataset.profile ~= "", "profil de destination invalide")
  local source_root = assert(FS.dirname(resume_dir), "dossier source de reprise invalide")
  if opts["checkpoint-dir"] == nil then
    checkpoint_dir = source_root .. "_" .. CONF.dataset.profile:gsub("[^%w_.-]", "_")
    train_cfg.checkpoint_dir = checkpoint_dir
  end
  assert(not FS.is_dir(checkpoint_dir) and not FS.file_exists(checkpoint_dir),
    "le changement de profil exige un nouveau --checkpoint-dir pour préserver les checkpoints existants: " .. checkpoint_dir)
  print(string.format("[causal_lm] nouvelle phase: %s -> %s; poids/tokenizer conservés, optimiseur et curseur réinitialisés; sortie=%s",
    tostring(resume_model_config.dataset_profile or "texte"), CONF.dataset.profile, checkpoint_dir))
end

local function check_cli_topology(option, saved_key, label, fallback_key, legacy_default)
  local requested = opts[option]
  if requested == nil or requested == true or not resume_model_config then return end
  local saved = resume_model_config[saved_key]
  if saved == nil and fallback_key then saved = resume_model_config[fallback_key] end
  if saved == nil then saved = legacy_default end
  local requested_number = tonumber(requested)
  local saved_number = tonumber(saved)
  if requested_number ~= nil and saved_number ~= nil and requested_number ~= saved_number then
    error(string.format(
      "--%s=%s est incompatible avec la topologie du checkpoint (%s=%s); retire cette option pour reprendre avec la topologie enregistrée",
      option, tostring(requested), label, tostring(saved)))
  end
end

if resume_model_config then
  check_cli_topology("seq-len", "seq_len", "seq_len")
  check_cli_topology("train-window", "seq_len", "seq_len")
  check_cli_topology("d-model", "d_model", "d_model")
  check_cli_topology("layers", "num_layers", "num_layers")
  check_cli_topology("heads", "num_heads", "num_heads")
  check_cli_topology("causal-arch-version", "causal_arch_version", "causal_arch_version", nil, 1)
  check_cli_topology("full-attention-interval", "full_attention_interval", "full_attention_interval", nil, 4)
  check_cli_topology("attention-head-dim", "attention_head_dim", "attention_head_dim", nil, 0)
  check_cli_topology("linear-key-heads", "linear_num_key_heads", "linear_num_key_heads", nil, 0)
  check_cli_topology("linear-value-heads", "linear_num_value_heads", "linear_num_value_heads", nil, 0)
  check_cli_topology("linear-key-head-dim", "linear_key_head_dim", "linear_key_head_dim", nil, 0)
  check_cli_topology("linear-value-head-dim", "linear_value_head_dim", "linear_value_head_dim", nil, 0)
  check_cli_topology("linear-conv-kernel", "linear_conv_kernel", "linear_conv_kernel", nil, 4)
  check_cli_topology("partial-rotary-factor", "partial_rotary_factor", "partial_rotary_factor", nil, 0.25)

  check_cli_topology("kv-heads", "num_kv_heads", "num_kv_heads")
  check_cli_topology("mlp-hidden", "mlp_hidden", "mlp_hidden")
  check_cli_topology("reflection-steps", "reflection_steps", "reflection_steps", nil, 0)
  check_cli_topology("latent-dim", "latent_dim", "latent_dim")
  check_cli_topology("local-conv-kernel", "local_conv_kernel", "local_conv_kernel", nil, 0)
  check_cli_topology("local-conv-dilation", "local_conv_dilation", "local_conv_dilation", nil, 1)
  if opts["fused-swiglu"] ~= nil then
    local saved = resume_model_config.fused_swiglu == true
    assert(Args.get_bool(opts, "fused-swiglu", saved) == saved,
      "--fused-swiglu est incompatible avec la topologie du checkpoint")
  end
  check_cli_topology("vocab-size", "tokenizer_capacity", "tokenizer_capacity", "vocab_size")

  local saved_seed = tonumber(resume_model_config.seed)
  if saved_seed == nil and type(resume_model_config.training_state) == "table" then
    saved_seed = tonumber(resume_model_config.training_state.initial_seed)
  end
  if saved_seed ~= nil then
    if opts.seed ~= nil and tonumber(opts.seed) ~= saved_seed then
      error(string.format("--seed=%s est incompatible avec la graine de reprise (%d)",
        tostring(opts.seed), saved_seed))
    end
    train_cfg.seed = saved_seed
  end

  local function has_config_override(path)
    local overrides = opts.override
    if overrides == nil then return false end
    if type(overrides) ~= "table" then overrides = {overrides} end
    for _, expression in ipairs(overrides) do
      if tostring(expression):match("^" .. path:gsub("%.", "%%.") .. "=") then
        return true
      end
    end
    return false
  end
  if not profile_transition and opts.steps == nil and not has_config_override("training.steps") then
    train_cfg.steps = resume_model_config.steps_per_epoch or resume_model_config.steps or train_cfg.steps
  end
  if not profile_transition and opts.epoch == nil and opts.epochs == nil and not has_config_override("training.epochs") and train_cfg.epochs == nil then
    train_cfg.epochs = resume_model_config.epochs or resume_model_config.num_epochs or 1
  end
  local saved_learning_rate = tonumber(resume_model_config.learning_rate)
  for _, field in ipairs({
    {"reflection_steps", 0}, {"local_conv_kernel", 0}, {"local_conv_dilation", 1}, {"fused_swiglu", false},
    {"causal_arch_version", 1},
    {"full_attention_interval", 4},
    {"attention_head_dim", 0},
    {"linear_num_key_heads", 0},
    {"linear_num_value_heads", 0},
    {"linear_key_head_dim", 0},
    {"linear_value_head_dim", 0},
    {"linear_conv_kernel", 4},
    {"partial_rotary_factor", 0.25},

  }) do
    if has_config_override("model." .. field[1]) then
      local saved = resume_model_config[field[1]]
      if saved == nil then saved = field[2] end
      assert(model_cfg[field[1]] == saved,
        "model." .. field[1] .. " est incompatible avec la topologie du checkpoint")
    end
  end
  if not profile_transition and saved_learning_rate and opts["learning-rate"] == nil and opts.lr == nil and
      not has_config_override("training.learning_rate") then
    train_cfg.learning_rate = saved_learning_rate
  end
  for _, key in ipairs({"amp", "amp_dtype", "grad_clip_norm", "gradient_accumulation_steps"}) do
    local cli_key = key:gsub("_", "-")
    local saved = resume_model_config[key]
    if saved ~= nil and opts[cli_key] == nil and
        not has_config_override("training." .. key) then
      train_cfg[key] = saved
    end
  end
  if resume_model_config.ddp ~= nil then
    local saved_ddp = resume_model_config.ddp == true
    if opts.ddp ~= nil and Args.get_bool(opts, "ddp", saved_ddp) ~= saved_ddp then
      error("le mode DDP du checkpoint ne peut pas être changé pendant la reprise")
    end
    if not has_config_override("training.ddp") then
      train_cfg.ddp = saved_ddp
    end
  end
  local saved_optimizer_fields = {
    {"optimizer", "optimizer"}, {"beta1", "beta1"}, {"beta2", "beta2"},
    {"epsilon", "epsilon"}, {"eps", "eps"}, {"weight_decay", "weight-decay"},
    {"rmsprop_alpha", "rmsprop-alpha"}, {"min_lr", "min-lr"},
    {"decay_rate", "decay-rate"}, {"decay_steps", "decay-steps"},
    {"decay_strategy", "decay-strategy"}, {"warmup_steps", "warmup-steps"},
    {"adafactor_clip_threshold", "adafactor-clip-threshold"},
    {"adafactor_decay_rate", "adafactor-decay-rate"},
    {"adafactor_eps2", "adafactor-eps2"}, {"adafactor_beta1", "adafactor-beta1"},
    {"adafactor_scale_parameter", "adafactor-scale-parameter"},
    {"adafactor_relative_step", "adafactor-relative-step"},
  }
  for _, field in ipairs(profile_transition and {} or saved_optimizer_fields) do
    local config_key, cli_key = field[1], field[2]
    local saved = resume_model_config[config_key]
    if saved ~= nil then
      local requested = opts[cli_key]
      local overridden = has_config_override("training." .. config_key)
      if overridden then requested = train_cfg[config_key] end
      if requested ~= nil and requested ~= true then
        local requested_number, saved_number = tonumber(requested), tonumber(saved)
        local differs
        if requested_number ~= nil and saved_number ~= nil then
          differs = requested_number ~= saved_number
        else
          differs = tostring(requested) ~= tostring(saved)
        end
        if differs then
          error(string.format("--%s ne peut pas modifier l'état optimiseur sauvegardé (%s=%s)",
            cli_key, config_key, tostring(saved)))
        end
      end
      train_cfg[config_key] = saved
    end
  end

  -- La partition validation et la tokenizer font partie de l'état du run.
  -- Les options CLI explicites restent vérifiables, mais les valeurs de la
  -- configuration courante ne doivent pas redécouper les exemples au hasard.
  local validation_keys = {
    {"validate_every_steps", "validate-every-steps"},
    {"validate_items", "validate-items"},
    {"validate_holdout_frac", "validate-holdout-frac"},
    {"validate_holdout_items", "validate-holdout-items"},
    {"validate_holdout", "validate-holdout"},
  }
  for _, pair in ipairs(profile_transition and {} or validation_keys) do
    local saved_value = resume_model_config[pair[1]]
    if saved_value ~= nil and opts[pair[2]] == nil then
      train_cfg[pair[1]] = saved_value
    end
  end
  train_cfg.resume = true
end

Args.apply_validation_config(train_cfg, opts, {
  validate_every_steps = tonumber(train_cfg.validate_every_steps) or 100,
  validate_items = tonumber(train_cfg.validate_items) or 8,
  validate_holdout_frac = tonumber(train_cfg.validate_holdout_frac) or 0.1,
  validate_holdout_items = tonumber(train_cfg.validate_holdout_items) or 0,
  validate_holdout = train_cfg.validate_holdout ~= false,
  validate_save_debug = train_cfg.validate_save_debug == true,
})
local architecture = model_cfg.architecture or "causal_lm"
if resume_model_config then
  -- Reprise stricte: le checkpoint reste la source de vérité pour la topo.
  for key, value in pairs(resume_model_config) do
    model_cfg[key] = value
  end
  model_cfg.architecture = architecture
  model_cfg.vocab_size = tonumber(resume_model_config.tokenizer_capacity) or
    tonumber(resume_model_config.vocab_size) or model_cfg.vocab_size
  model_cfg.reflection_steps = resume_model_config.reflection_steps or 0
  model_cfg.causal_arch_version = resume_model_config.causal_arch_version or 1
  model_cfg.local_conv_kernel = resume_model_config.local_conv_kernel or 0
  model_cfg.local_conv_dilation = resume_model_config.local_conv_dilation or 1
  model_cfg.fused_swiglu = resume_model_config.fused_swiglu == true
end
local training_window = tonumber(model_cfg.seq_len)
assert(
  training_window and training_window >= 2 and training_window == math.floor(training_window),
  "model.seq_len/--train-window must be an integer of at least 2"
)
model_cfg.seq_len = training_window
local seed = math.floor(tonumber(train_cfg.seed) or 1337)
local distributed_enabled = train_cfg.ddp == true
local rank, world_size = 0, 1
if distributed_enabled then
  local ok, err = Mimir.Distributed.initialize()
  assert(ok, "DDP initialization failed: " .. tostring(err))
  rank = Mimir.Distributed.rank()
  world_size = Mimir.Distributed.world_size()
  assert(world_size > 1, "DDP needs at least two MPI processes (launch with mpirun)")
end
local is_main = not distributed_enabled or Mimir.Distributed.is_main_process()
if resume_model_config and type(resume_model_config.training_state) == "table" then
  local saved_world_size = tonumber(resume_model_config.training_state.world_size)
  if saved_world_size and saved_world_size ~= world_size then
    error(string.format("la reprise DDP exige le même nombre de processus (checkpoint=%d, actuel=%d)",
      saved_world_size, world_size))
  end
end

local tokenizer_path = tokenizer_cfg.path
if resume_dir then
  tokenizer_path = FS.join(resume_dir, "tokenizer", "tokenizer.json")
end
if type(tokenizer_path) ~= "string" or tokenizer_path == "" then
  tokenizer_path = checkpoint_dir .. "/tokenizer.json"
end
local corpus_path = assert(CONF.dataset.text_path, "dataset.text_path is required")
local bpe_merges = math.max(1, math.floor(tonumber(tokenizer_cfg.bpe_merges) or 1000))
local steps = tonumber(train_cfg.steps) or 1000
local epochs = tonumber(train_cfg.epochs or train_cfg.num_epochs) or 1
assert(steps >= 1 and steps == math.floor(steps), "training.steps must be a positive integer (steps per epoch)")
assert(epochs >= 1 and epochs == math.floor(epochs), "training.epochs/--epochs must be a positive integer")
assert(steps * epochs <= 2147483647, "steps × epochs exceeds the supported training step count")
train_cfg.steps = steps
train_cfg.epochs = epochs
local total_steps = steps * epochs
local learning_rate = tonumber(train_cfg.learning_rate) or 3e-4
assert(learning_rate > 0, "training.learning_rate must be positive")

local config, config_err = Mimir.Architectures.default_config(architecture)
assert(type(config) == "table", "default_config failed: " .. tostring(config_err))
for key, value in pairs(model_cfg) do
  if key ~= "architecture" then
    config[key] = value
  end
end
for key, value in pairs(train_cfg) do
  config[key] = value
end
if resume_model_config then
  for key, value in pairs(resume_model_config) do
    config[key] = value
  end
  for key, value in pairs(train_cfg) do
    config[key] = value
  end
  -- Runtime choices for this invocation are allowed, while topology, tokenizer
  -- metadata and validation split stay tied to the checkpoint.
  config.vocab_size = tonumber(resume_model_config.tokenizer_capacity) or
    tonumber(resume_model_config.vocab_size) or config.vocab_size
  config.seq_len = tonumber(resume_model_config.seq_len) or config.seq_len
  config.seed = seed
  config.resume = true
end
if CONF.dataset.profile ~= nil then config.dataset_profile = CONF.dataset.profile end
if CONF.dataset.streaming ~= nil then config.dataset_streaming = CONF.dataset.streaming end
if CONF.dataset.block_bytes ~= nil then config.dataset_block_bytes = CONF.dataset.block_bytes end
if CONF.dataset.steps_per_block ~= nil then config.dataset_steps_per_block = CONF.dataset.steps_per_block end
if CONF.dataset.sampling ~= nil then config.dataset_sampling = CONF.dataset.sampling end
config.dataset_sampling_transition_requested = resume_model_config ~= nil and
  (opts["dataset-sampling"] ~= nil or CONF.dataset.sampling ~= nil) and
  (config.dataset_sampling ~= (resume_model_config.dataset_sampling or "sequential") or
   config.dataset_steps_per_block ~= resume_model_config.dataset_steps_per_block)
if resume_model_config then
  -- A new base config must not silently change the saved RL policy or held-out set.
  for _, field in ipairs({{"rl_accuracy_first", false}, {"rl_reference_weight", 1}, {"validation_sampling", "prefix"}}) do
    local key, fallback = field[1], field[2]
    if opts[key:gsub("_", "-")] == nil then
      config[key] = resume_model_config[key]
      if config[key] == nil then config[key] = fallback end
    end
  end
end
-- Never inherit this permission from a saved checkpoint.
config.dataset_force_resume = Args.get_bool(opts, "force", false)
config.gradient_accumulation_transition_requested = opts["gradient-accumulation-steps"] ~= nil
if resume_model_config and not profile_transition and opts["gradient-accumulation-steps"] == nil then
  config.gradient_accumulation_steps = resume_model_config.gradient_accumulation_steps or 1
end

if profile_transition then
  config.dataset_profile_transition = true
  config.dataset_streaming = CONF.dataset.streaming ~= false
  config.training_state = nil
  config.dataset_stream = nil
  config.dataset_index_identity = nil
  config.finetune_from = {checkpoint=resume_dir, profile=resume_model_config.dataset_profile,
    global_step=type(resume_model_config.training_state)=="table" and resume_model_config.training_state.global_step or 0}
end
config.steps_per_epoch = steps
config.epochs = epochs
config.checkpoint_dir = checkpoint_dir
config.tokenizer_cache_rank = rank
config.log_every = math.max(1, math.floor(tonumber(train_cfg.log_every) or 10))
config.save_every = 0 -- Sauvegarde des poids uniquement en fin d’époque et en fin de run.
local probes_path = Args.get_str(opts, "validation-probes", train_cfg.validation_probes_path)
if probes_path == nil and config.validation_probes == nil and config.validation_probes_enabled ~= false then
  probes_path = ROOTWORK .. "/configs/causal_validation_probes_fr.json"
end
if probes_path ~= nil then
  config.validation_probes_enabled = probes_path ~= ""
  if probes_path ~= "" then
    local probes, probes_err = read_json(probes_path)
    assert(type(probes) == "table", "validation probes: " .. tostring(probes_err))
    config.validation_probes = probes
  end
end
if opts["rl-examples"] ~= nil and opts.rl == nil then config.rl_enabled = true end
if config.rl_enabled == true then
  local rl_path = Args.get_str(opts, "rl-examples", train_cfg.rl_examples_path)
  if rl_path == nil and Args.get_bool(opts, "rl-new-phase", false) and resume_model_config and
      (config.rl_mode or "choice") ~= (resume_model_config.rl_mode or "choice") then
    config.rl_examples = nil
  end
  if rl_path == nil and config.rl_examples == nil then
    rl_path = ROOTWORK .. (config.rl_mode == "free" and
      "/configs/causal_reinforcement_free_train_fr.json" or "/configs/causal_reinforcement_train_fr.json")
  end
  if rl_path ~= nil then
    local examples, examples_err = read_json(rl_path)
    assert(type(examples) == "table", "RL training examples: " .. tostring(examples_err))
    config.rl_examples = examples
  end
end

config.rl_new_phase_requested = Args.get_bool(opts, "rl-new-phase", false)
if config.dataset_sampling_transition_requested then
  print("[causal_lm] transition explicite de l'échantillonnage: " .. tostring(config.dataset_sampling) ..
    "; poids et optimiseur conservés, nouveau routage déterministe des blocs")
end

config.seed = seed
local latent_dim = tonumber(config.latent_dim)
if latent_dim == nil and (tonumber(config.causal_arch_version) or 3) >= 3 then
  latent_dim = 0
elseif latent_dim == nil or latent_dim < 0 then
  local d_model = math.max(2, math.floor(tonumber(config.d_model) or 256))
  latent_dim = math.max(1, math.min(128, math.floor(d_model / 2)))
end
config.latent_dim = math.floor(latent_dim)

-- Checkpoints use SafeTensors dtype names; Model.create expects runtime names.
if type(config.dtype) == "string" then
  local aliases = { F32 = "float32", FP32 = "float32", F16 = "float16", FP16 = "float16",
    BF16 = "bfloat16", F64 = "float64", FP64 = "float64" }
  config.dtype = aliases[config.dtype:upper()] or config.dtype
end

local sampling_transition = config.dataset_sampling_transition_requested == true
local validation_transition = resume_model_config and config.validation_sampling ~=
  (resume_model_config.validation_sampling or "prefix")
local created, create_err = Mimir.Model.create(architecture, config)
assert(created, "Model.create failed: " .. tostring(create_err))
if is_main then
  print(
    string.format(
      "[causal_lm] fenêtre d'entraînement=%d tokens; la longueur du prompt d'inférence est dynamique",
      training_window
    )
  )
  print(string.format("[causal_lm] accumulation=%d fenêtres par mise à jour ; gradients moyennés par token supervisé",
    tonumber(config.gradient_accumulation_steps) or 1))
  print(string.format("[causal_lm] architecture v%d : %s ; attention complete tous les %d blocs ; mixers natifs CPU/Vulkan/OpenCL/CUDA/ROCm selon le runtime",
    tonumber(config.causal_arch_version) or 1, tostring(config.architecture_family or "legacy"),
    tonumber(config.full_attention_interval) or 0))
  print(string.format("[causal_lm] bottleneck latent contextuel: %d dimensions par position", config.latent_dim))
  print(string.format("[causal_lm] convolution locale: noyau=%d dilatation=%d; SwiGLU natif=%s",
    tonumber(config.local_conv_kernel) or 0, tonumber(config.local_conv_dilation) or 1,
    tostring(config.fused_swiglu ~= false)))
end

if train_cfg.amp == true then
  local dtype = train_cfg.amp_dtype or "bfloat16"
  local ok, err = Mimir.Model.set_autocast(dtype)
  assert(ok, "AMP initialization failed: " .. tostring(err))
  if is_main then
    print("[causal_lm] AMP=" .. tostring(dtype))
  end
end

local prepared, prepare_result = Mimir.Model.causal_lm_prepare_corpus(corpus_path, tokenizer_path, bpe_merges, seed)
assert(prepared, "native corpus/BPE preparation failed: " .. tostring(prepare_result))
local forced_dataset_resume = Mimir.Model.get_config().dataset_forced_resume == true
local appended_vocab = tonumber(Mimir.Model.get_config().tokenizer_appended_tokens) or 0
local control_tokens_updated = Mimir.Model.get_config().tokenizer_control_updated == true
if forced_dataset_resume and is_main then
  print("[causal_lm] --force: index modifié accepté; curseur remis au début, poids/optimiseur conservés")
end
if Args.get_bool(opts, "force", false) and resume_dir and is_main then
  print(string.format("[causal_lm] --force: parcours du dataset complet, %d tokens ajoutés; IDs existants et fusions BPE inchangés", appended_vocab))
end
if resume_model_config then
  assert(prepare_result.tokenizer_reused == true,
    "la reprise a modifié ou remplacé le tokenizer du checkpoint; vérifie le corpus et sa couverture BPE")
  assert(prepare_result.tokenizer_bpe_updated ~= true,
    "la reprise ne peut pas réapprendre le BPE; utilise le corpus/tokenizer d'origine")
  local prepared_metrics = {
    training_samples = prepare_result.samples,
    training_tokens = prepare_result.tokens,
    dataset_samples = prepare_result.dataset_samples,
    validation_samples = prepare_result.validation_samples,
    validation_tokens = prepare_result.validation_tokens,
  }
  for _, key in ipairs((profile_transition or forced_dataset_resume or appended_vocab > 0) and {} or {"training_samples", "training_tokens", "dataset_samples", "validation_samples", "validation_tokens"}) do
    local saved = tonumber(resume_model_config[key])
    local actual = tonumber(prepared_metrics[key])
    local changed = (sampling_transition and not key:match("^validation_")) or
      (validation_transition and key:match("^validation_"))
    if saved ~= nil and actual ~= nil and not changed then
      assert(saved == actual, string.format(
        "le corpus préparé diffère du checkpoint (%s: sauvegardé=%d, actuel=%d)", key, saved, actual))
    end
  end
end
if is_main then
  local prepared_config = Mimir.Model.get_config()
  if prepared_config.tokenizer_scan_scope == "all_profiles_all_splits" then
    print(string.format("[causal_lm] tokenizer global: %d documents uniques, %s octets ; tous profils et splits lus ; train limité au profil %s",
      tonumber(prepared_config.tokenizer_scan_documents) or 0, tostring(prepared_config.tokenizer_scan_bytes),
      tostring(prepared_config.dataset_profile)))
  end
  if type(prepared_config.control_template) == "table" then
    local template = prepared_config.control_template
    print(string.format("[causal_lm] control_template=%s mode=%s tokens=%s",
      tostring(template.name), tostring(template.mode), table.concat(template.tokens or {}, "/")))
  end
  if prepared_config.dataset_streaming then
    print(string.format("[causal_lm] échantillonnage=%s validation=%s ; une époque compte %d mises à jour, pas un parcours du corpus",
      tostring(prepared_config.dataset_sampling), tostring(prepared_config.validation_sampling or "none"), steps))
    print(string.format("[causal_lm] dataset streaming: profil=%s bloc=%d octets resident=%d octets changement_tous_les=%d pas unknown_ratio=%.6f",
      tostring(prepared_config.dataset_profile), tonumber(prepared_config.dataset_block_bytes) or 0,
      tonumber(prepared_config.resident_corpus_bytes) or 0, tonumber(prepared_config.dataset_steps_per_block) or 0,
      tonumber(prepared_config.dataset_unknown_ratio) or 0))
  end
end
if is_main then
  local template = Mimir.Model.get_config().control_template
  print("[causal_lm] format: <BOS> ... <EOS>; " ..
    (type(template) == "table" and (template.mode == "plain" and "texte brut, sans balises de contrôle" or
      "balises du template " .. tostring(template.name) .. ": " .. table.concat(template.tokens or {}, "/")) or
      "contrôle legacy <SYSTEM>/<USER>/<CONTEXT>/<REFLECT>/<ASSISTANT>/<FINAL>"))
  if prepare_result.tokenizer_reused then
    print(
      string.format(
        "[causal_lm] tokenizer réutilisé: vocab=%d/%d merges=%d",
        tonumber(prepare_result.vocab_size) or 0,
        tonumber(prepare_result.vocab_capacity) or 0,
        tonumber(prepare_result.bpe_merges) or 0
      )
    )
  end
  print(
    string.format(
      "[causal_lm] dataset natif: train_samples=%d validation_items=%d validation_tokens=%d holdout=%s tokens=%d vocab=%d/%d merges=%d",
      tonumber(prepare_result.samples) or 0,
      tonumber(prepare_result.validation_samples) or 0,
      tonumber(prepare_result.validation_tokens) or 0,
      tostring(prepare_result.validation_holdout == true),
      tonumber(prepare_result.tokens) or 0,
      tonumber(prepare_result.vocab_size) or 0,
      tonumber(prepare_result.vocab_capacity) or 0,
      tonumber(prepare_result.bpe_merges) or 0
    )
  )
  local validation_active = (tonumber(train_cfg.validate_every_steps) or 0) > 0 and
    (tonumber(train_cfg.validate_items) or 0) > 0
  print(string.format(
    "[causal_lm] validation %s: toutes les %d étapes, %d items maximum, source=%s",
    validation_active and "active" or "désactivée",
    tonumber(train_cfg.validate_every_steps) or 0,
    tonumber(train_cfg.validate_items) or 0,
    tostring(prepare_result.validation_source or "training")
  ))
end

local allocated, allocate_err = Mimir.Model.allocate_params()
assert(allocated, "allocate_params failed: " .. tostring(allocate_err))
if resume_dir then
  local loaded, load_err = Mimir.Serialization.load(resume_dir, "raw_folder", {
    load_encoder = false,
    load_tokenizer = not profile_transition and appended_vocab == 0 and not control_tokens_updated,
    load_optimizer = not profile_transition,
    strict_mode = true,
    validate_checksums = true,
    apply_model_config = false,
    load_layer_metadata = false,
  })
  assert(loaded, "échec du chargement du checkpoint de reprise: " .. tostring(load_err))
  local state = type(resume_model_config.training_state) == "table" and
    resume_model_config.training_state or {}
  local training_path = FS.join(resume_dir, "model", "training.json")
  local training_state = read_json(training_path)
  local resumed_step = tonumber(training_state.step) or
    tonumber(type(training_state.loop) == "table" and training_state.loop.global_step) or
    tonumber(state.global_step) or 0
  if not profile_transition and tonumber(state.global_step) and tonumber(state.global_step) ~= resumed_step then
    error(string.format("état incohérent: optimizer.step=%d mais model_config.global_step=%d",
      resumed_step, tonumber(state.global_step)))
  end
  if is_main then
    print(string.format("[causal_lm] reprise depuis %s (step=%d)", tostring(resume_dir), profile_transition and 0 or resumed_step))
  end
else
  local initialized, init_err = Mimir.Model.init_weights("xavier", seed)
  assert(initialized, "init_weights failed: " .. tostring(init_err))
end
if is_main then
  Args.start_monitor(opts)
end
if distributed_enabled and is_main then
  print(string.format("[causal_lm] DDP=%d ranks (MPI gradient average)", world_size))
end

local completed, train_result = Mimir.Model.causal_lm_train(steps, learning_rate, seed + rank * 104729)
assert(completed, "native CausalLMModel training failed: " .. tostring(train_result))
if is_main then
  local initial_step = 0
  if not profile_transition and resume_model_config and type(resume_model_config.training_state) == "table" then
    initial_step = tonumber(resume_model_config.training_state.global_step) or 0
  end
  print(string.format("[causal_lm] entraînement terminé: %d pas supplémentaires, step global=%d/%d (%d epochs × %d pas)",
    train_result, initial_step + train_result, total_steps, epochs, steps))
end

if distributed_enabled then
  local ok, err = Mimir.Distributed.barrier()
  assert(ok, "DDP shutdown barrier failed: " .. tostring(err))
  assert(Mimir.Distributed.shutdown())
end
