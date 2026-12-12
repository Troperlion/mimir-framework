-- Native VAE validation/checkpoint regressions. All fixtures are temporary.
local FS = dofile(ROOTWORK .. "/scripts/lua/modules/fs.lua")
local root = os.tmpname()
os.remove(root)
assert(FS.mkdir_p(root))
local function write(path, bytes)
  local file = assert(io.open(path, "wb"))
  assert(file:write(bytes)); assert(file:close())
end
local function read(path)
  local file = assert(io.open(path, "rb"))
  local bytes = file:read("*a"); file:close(); return bytes
end
local function copy(value)
  if type(value) ~= "table" then return value end
  local result = {}; for key, entry in pairs(value) do result[key] = copy(entry) end
  return result
end
local function equal(a, b)
  if type(a) ~= type(b) then return false end
  if type(a) ~= "table" then return a == b end
  for key, value in pairs(a) do if not equal(value, b[key]) then return false end end
  for key in pairs(b) do if a[key] == nil then return false end end
  return true
end
local function config(directory)
  local cfg = assert(Mimir.Architectures.default_config("vae_conv"))
  cfg.image_w, cfg.image_h, cfg.image_c = 8, 8, 3
  cfg.latent_w, cfg.latent_h, cfg.latent_c, cfg.latent_dim = 2, 2, 2, 8
  cfg.base_channels, cfg.resnet, cfg.attention = 2, false, false
  cfg.enc_norm, cfg.dec_norm, cfg.stochastic_latent = "none", "none", false
  cfg.kl_beta, cfg.text_cond, cfg.recon_loss = 0, false, "mse"
  cfg.validate_every_steps, cfg.validate_items = 1, 1
  cfg.validate_holdout, cfg.validate_holdout_items = true, 1
  cfg.val_kl_feedback_enabled, cfg.val_improve_thresh = false, 0
  cfg.backbone_ready_enabled, cfg.fpga_validation_enabled = false, false
  cfg.autosave_every_epochs, cfg.log_every = 1, 1
  cfg.optimizer, cfg.decay_strategy, cfg.weight_decay = "adam", "none", 0
  cfg.checkpoint_dir, cfg.seed = directory, 71
  return cfg
end
local function create(cfg)
  assert(Mimir.Model.create("vae_conv", cfg))
  assert(Mimir.Model.set_hardware(false))
  assert(Mimir.Model.allocate_params())
  assert(Mimir.Model.init_weights("xavier", 71))
end
local function load(path, modalities)
  local ok, count = Mimir.Dataset.load(path, 8, 8, modalities or 1, false, "", 128, true)
  assert(ok, count); return count
end
local function checkpoint(path, tokenizer)
  local ok, err = Mimir.Serialization.save(path, "raw_folder", {
    save_optimizer = true, save_tokenizer = tokenizer == true, save_encoder = false,
    include_git_info = false
  })
  assert(ok, err)
end
local function same_tensors(left, right)
  local manifest = assert(read_json(FS.join(left, "manifest.json")))
  for _, entry in ipairs(manifest.tensor_index) do
    local metadata = assert(read_json(FS.join(left, entry.json_file)))
    assert(read(FS.join(left, "tensors", metadata.data_file)) ==
           read(FS.join(right, "tensors", metadata.data_file)),
           "Resumed tensor differs: " .. entry.name)
  end
end
local ok, failure = xpcall(function()
  local dataset = FS.join(root, "images"); assert(FS.mkdir_p(dataset))
  for index = 1, 4 do
    local pixels = {}
    for y = 0, 7 do for x = 0, 7 do
      pixels[#pixels+1] = string.char((index*23+x*5+y*7)%256, (index*41+x*3)%256, (index*67+y*9)%256)
    end end
    write(FS.join(dataset, "sample" .. index .. ".ppm"), "P6\n8 8\n255\n" .. table.concat(pixels))
  end
  assert(load(dataset) == 4)
  local full_cfg = config(FS.join(root, "full"))
  create(full_cfg)
  assert(Mimir.Model.train(4, .01))
  local full_state = copy(assert(Mimir.Model.get_config()).training_state)
  checkpoint(FS.join(root, "full-final"))
  assert(full_state.completed_epochs == 4 and full_state.global_step == 12)
  assert(full_state.vae_loop.version == 1 and not full_state.vae_loop.epoch_in_progress)
  assert(full_state.vae_loop.next_item == 0 and full_state.vae_loop.next_frame == 0)
  assert(#full_state.vae_loop.training_pool == 3 and #full_state.vae_loop.validation_pool == 1)

  local split_cfg = config(FS.join(root, "split"))
  create(split_cfg)
  assert(Mimir.Model.train(2, .01))
  local split_before = copy(assert(Mimir.Model.get_config()).training_state)
  assert(split_before.completed_epochs == 2 and split_before.global_step == 6)
  create(split_cfg)
  assert(Mimir.Serialization.load(FS.join(root, "split", "epoch_0002"), "raw_folder", {
    load_optimizer = true, load_tokenizer = false, load_encoder = false, strict_mode = true
  }))
  assert(Mimir.Model.train(2, .01))
  local split_after = assert(Mimir.Model.get_config()).training_state
  assert(equal(split_after, full_state), "Loop RNG/order/feedback/readiness changed across resume")
  checkpoint(FS.join(root, "split-final"))
  same_tensors(FS.join(root, "full-final"), FS.join(root, "split-final"))

  -- Older checkpoints without the new loop section remain usable.
  local old_training_path = FS.join(root, "split", "epoch_0002", "model", "training.json")
  local old_training = read(old_training_path)
  -- Generate the legacy fixture using the public save option, preserving its
  -- optimizer and weights while intentionally omitting vae_loop metadata.
  assert(Mimir.Serialization.save(FS.join(root, "legacy"), "raw_folder", {
    save_optimizer = true, save_tokenizer = false, save_encoder = false,
    include_git_info = false, training_state = {completed_epochs = 4, global_step = 12}
  }))
  create(split_cfg)
  assert(Mimir.Serialization.load(FS.join(root, "legacy"), "raw_folder", {
    load_optimizer = true, load_tokenizer = false, load_encoder = false, strict_mode = true
  }))
  assert(Mimir.Model.train(1, .01))
  assert(assert(Mimir.Model.get_config()).training_state.vae_loop.version == 1)
  assert(read(old_training_path) == old_training, "Resume modified an earlier checkpoint")

  -- Validation must use external masks even when there are no annotated boxes.
  local masked = FS.join(root, "masked"); assert(FS.mkdir_p(masked))
  local pixels, mask, input = {}, {}, {}
  for y = 0, 7 do for x = 0, 7 do
    local value = x < 4 and 255 or 128
    pixels[#pixels+1] = string.char(value, value, value)
    mask[#mask+1] = string.char(x < 4 and 255 or 0)
    for channel = 1, 3 do input[#input+1] = value / 127.5 - 1 end
  end end
  for _, name in ipairs({"a", "b"}) do
    write(FS.join(masked, name .. ".ppm"), "P6\n8 8\n255\n" .. table.concat(pixels))
    write(FS.join(masked, name .. "_mask.pgm"), "P5\n8 8\n255\n" .. table.concat(mask))
  end
  assert(load(masked) == 2)
  local mask_cfg = config(FS.join(root, "mask-checkpoints"))
  mask_cfg.bbox_loss_weight = 0
  create(mask_cfg); assert(Mimir.Model.train(1, 1e-4))
  local validation_metric = assert(Mimir.Model.get_config()).training_state.vae_loop.feedback.best_reconstruction
  local prediction = assert(Mimir.Model.forward(input, false))
  local plain, weighted = 0, 0
  for index, target in ipairs(input) do
    local error = (prediction[index] - target)^2
    plain = plain + error
    local x = math.floor((index-1)/3)%8
    weighted = weighted + error*(x < 4 and 1.6 or .4)
  end
  plain, weighted = plain/#input, weighted/#input
  assert(math.abs(validation_metric - weighted) < 2e-6,
    string.format("Validation ignored mask: got %.9g expected %.9g", validation_metric, weighted))
  assert(math.abs(validation_metric - plain) > .01)

  -- The holdout must not affect vocabulary IDs or learned BPE merges.
  for index = 1, 4 do write(FS.join(dataset, "sample" .. index .. ".txt"), "uniqueword" .. index) end
  assert(load(dataset, 2) == 4)
  local words_cfg = config(FS.join(root, "words-one"))
  words_cfg.text_cond, words_cfg.tokenizer_frozen, words_cfg.semantic_label_study = true, false, false
  words_cfg.vocab_size, words_cfg.seq_len, words_cfg.text_d_model, words_cfg.proj_dim = 4096, 64, 4, 4
  assert(Mimir.Tokenizer.create(4096)); create(words_cfg)
  assert(Mimir.Model.train(1, 1e-4))
  local words_state = assert(Mimir.Model.get_config()).training_state.vae_loop
  assert(Mimir.Tokenizer.save(FS.join(root, "words-one.json")))
  local original_vocabulary = read(FS.join(root, "words-one.json"))
  local heldout = assert(Mimir.Dataset.get(words_state.validation_pool[1] + 1, false))
  local heldout_text_file = heldout.text_file
  if not heldout_text_file then
    -- Dataset.get exposes source paths through dataset metadata on some bridges;
    -- use the saved lexical identity produced by this native loop instead.
    heldout_text_file = words_state.dataset_keys[words_state.validation_pool[1] + 1][4]
  end
  assert(type(heldout_text_file) == "string" and heldout_text_file ~= "")
  assert(Mimir.Dataset.release(words_state.validation_pool[1] + 1))
  write(heldout_text_file, "heldoutonlysentinel changed validation words")
  assert(load(dataset, 2) == 4)
  words_cfg.checkpoint_dir = FS.join(root, "words-two")
  assert(Mimir.Tokenizer.create(4096)); create(words_cfg)
  assert(Mimir.Model.train(1, 1e-4))
  assert(Mimir.Tokenizer.save(FS.join(root, "words-two.json")))
  assert(read(FS.join(root, "words-two.json")) == original_vocabulary,
    "Validation-only text changed vocabulary IDs or BPE merges")
  local before_resume_vocab = assert(Mimir.Tokenizer.bpe_merge_count())
  checkpoint(FS.join(root, "words-final"), true)
  create(words_cfg)
  assert(Mimir.Serialization.load(FS.join(root, "words-final"), "raw_folder", {
    load_optimizer = true, load_tokenizer = true, load_encoder = false, strict_mode = true
  }))
  assert(Mimir.Model.train(1, 1e-4))
  assert(Mimir.Tokenizer.bpe_merge_count() == before_resume_vocab, "Resume learned additional BPE merges")
end, debug.traceback)
assert(os.execute((FS.is_windows() and "rmdir /s /q " or "rm -rf ") .. FS.quote(root)))
assert(ok, failure)
print("VAE_VALIDATION_RESUME_INTEGRITY_OK masks feedback RNG order legacy vocabulary holdout resume")
