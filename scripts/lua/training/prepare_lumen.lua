#!/usr/bin/env lua
-- Assemble pretrained components and initialize a fresh native Lumen checkpoint.
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local Checkpoint = dofile(ROOTWORK.."/scripts/lua/modules/checkpoint_resume.lua")
local Annotations = dofile(ROOTWORK.."/scripts/lua/modules/lumen_annotations.lua")
local opts = Args.parse(arg)
local document = assert(read_json(Args.get_str(opts,"config","configs/lumen_causal.json")))
local cfg = assert(document.lumen_diffusion)
cfg.annotation_training=Annotations.policy(opts,(document.training or {}).annotations)
local out = Args.get_str(opts,"out","checkpoint/lumen-causal-prepared")
assert(not FS.file_exists(FS.join(out,"manifest.json")), "Checkpoint de sortie déjà présent")
cfg.text_causal_checkpoint = assert((Checkpoint.resolve_dir_prefer_final or Checkpoint.resolve_dir)(cfg.text_causal_checkpoint), "Checkpoint CausalLM introuvable")
cfg.vae_checkpoint = assert(Checkpoint.resolve_dir(cfg.vae_checkpoint), "Checkpoint VAEConv introuvable")
local architecture = assert(read_json(FS.join(cfg.text_causal_checkpoint,"model","architecture.json")))
local text = assert(architecture.model_config)
assert(text.type=="causal_lm", "CausalLM attendu")
assert(Mimir.Tokenizer.create(text.vocab_size))
assert(Mimir.Tokenizer.load(FS.join(cfg.text_causal_checkpoint,"tokenizer","tokenizer.json")))
cfg.vocab_size = text.vocab_size
assert(Mimir.Tokenizer.vocab_size()==cfg.vocab_size, "Tokenizer incompatible")
assert(Mimir.Model.create("lumen_diffusion",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",cfg.seed or 1337))
assert(Mimir.Serialization.save(out,"raw_folder",{save_optimizer=false,save_encoder=false}))
local effective = assert(Mimir.Model.get_config())
print(string.format("LUMEN_PREPARED: %s image=%dx%dx%d latent=%dx%dx%d auto=%s reflection=%s",
 out,effective.image_w,effective.image_h,effective.image_c,
 effective.latent_w,effective.latent_h,effective.latent_c,
 tostring(effective.dynamic_text_seq_len),tostring(effective.reflection)))
print("Composants préentraînés assemblés ; diffuseur initialisé, à entraîner.")
