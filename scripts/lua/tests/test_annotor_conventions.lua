-- Public native loader/conditioning API and VAE tokenizer preparation, CPU only.
-- All data and checkpoints belong to this temporary fixture.
local FS = dofile(ROOTWORK .. "/scripts/lua/modules/fs.lua")
local root = os.tmpname()
os.remove(root)
assert(FS.mkdir_p(FS.join(root, "data")))
local data = FS.join(root, "data")
local function write(path, bytes)
  local file = assert(io.open(path, "wb"))
  assert(file:write(bytes)); assert(file:close())
end
local ok, failure = xpcall(function()
  write(FS.join(data, "pose.ppm"), "P6\n8 8\n255\n" .. string.rep(string.char(65, 105, 145), 64))
  local annotation_json = [[{
    "image":"pose.ppm","captions":{"primary":"","alternatives":[]},
    "entities":[{"id":"person","phrase":"Annotor sample","role":"primary_subject","bbox":[0.1,0.1,0.9,0.95],
      "skeleton":{"name":"humain","points":[
        {"name":"tête","position":[0.5,0.2],"parent":null,"role":"tête"},
        {"name":"main gauche","position":[0.7,0.5],"parent":"tête","role":"saisie","marker":"hand","stance":"digitigrade",
          "direction":{"from":[0.7,0.48],"to":[0.74,0.55],"custom_note":"preserve me"}},
        {"name":"pied droit","position":[0.4,0.85],"parent":null,"role":"support","marker":"foot","stance":"plantigrade",
          "direction":{"from":[0.4,0.85],"to":[0.45,0.9]}},
        {"name":"visage libre","position":[0.5,0.22],"parent":"tête","role":"détail facial","facial_feature":"nose"},
        {"name":"repère absent","position":null,"parent":null,"role":"point","marker":"point"}
      ],"edges":[]}}],"attributes":[],"relations":[],"custom_metadata":{"keep":true}
  }]]
  write(FS.join(data, "pose.json"), annotation_json)
  write(FS.join(data, "pose.txt"), "STALE_CAPTION_MUST_NOT_REPLACE_THE_EMPTY_DESCRIPTION")
  local loaded, count = Mimir.Dataset.load(data, 8, 8, 2, false, "", 64, true)
  assert(loaded, count); assert(count == 1, tostring(count))
  local item, err = Mimir.Dataset.get(1, false)
  assert(item, err); assert(item.text == "" and item.image == nil)
  local annotation = assert(item.annotation)
  local points = annotation.entities[1].skeleton.points
  assert(annotation.captions.primary == "" and annotation.custom_metadata.keep)
  assert(points[2].marker == "hand" and points[2].direction.custom_note == "preserve me")
  assert(points[3].marker == "foot" and points[4].facial_feature == "nose")
  assert(points[2].stance == "digitigrade" and points[3].stance == "plantigrade")
  local context, context_err = Mimir.Model.conditioning_prompt(item.text, annotation)
  assert(context, context_err)
  for _, fragment in ipairs({"role saisie", "marker hand", "marker foot", "marker point", "facial_feature nose",
      "direction2d", "wrist_to_fingers", "heel_to_toes", "anatomical_sides character_left_right",
      "stance digitigrade", "stance plantigrade"}) do
    assert(context:find(fragment, 1, true), "Missing Annotor convention: " .. fragment .. " in " .. context)
  end
  assert(not context:find("STALE_CAPTION", 1, true))
  points[3].stance = "unguligrade"
  assert(Mimir.Model.conditioning_prompt(item.text, annotation):find("stance unguligrade", 1, true))
  points[3].stance = "invalid"
  local bad_stance, bad_stance_err = Mimir.Model.conditioning_prompt(item.text, annotation)
  assert(bad_stance == nil and type(bad_stance_err) == "string")
  points[3].stance = "plantigrade"
  assert(Mimir.Model.conditioning_prompt("Legacy caption") == "Legacy caption")
  local invalid, invalid_err = Mimir.Model.conditioning_prompt("", {
    entities = {{skeleton = {name = "humain", points = {{name = "tête", position = {0.5, 0.2}}}}}}
  })
  assert(invalid == nil and type(invalid_err) == "string" and invalid_err:find("id", 1, true),
    "An incomplete in-memory skeleton must return an API error")
  assert(points[2].direction.from[1] == 0.7 and points[2].direction.to[2] == 0.55)
  assert(Mimir.Dataset.release(1))
  item = assert(Mimir.Dataset.get(1))
  assert(#item.image == 8 * 8 * 3 and item.text == "")
  assert(item.annotation.entities[1].skeleton.points[2].direction.custom_note == "preserve me")
  assert(item.annotation.entities[1].skeleton.points[2].stance == "digitigrade")
  assert(Mimir.Dataset.release(1))

  -- A fresh tokenizer must learn the annotation-only corpus during native VAE
  -- preparation. A later tokenize_ensure call cannot substitute for BPE study.
  assert(Mimir.Tokenizer.create(4096))
  assert(Mimir.Tokenizer.bpe_merge_count() == 0)
  local cfg = assert(Mimir.Architectures.default_config("vae_conv"))
  cfg.image_w, cfg.image_h, cfg.image_c = 8, 8, 3
  cfg.latent_w, cfg.latent_h, cfg.latent_c, cfg.latent_dim = 2, 2, 2, 8
  cfg.base_channels, cfg.resnet, cfg.attention = 2, false, false
  cfg.enc_norm, cfg.dec_norm, cfg.stochastic_latent = "none", "none", false
  cfg.text_cond, cfg.vocab_size, cfg.seq_len = true, 4096, 1024
  cfg.text_d_model, cfg.proj_dim, cfg.align_weight = 4, 4, 0.1
  cfg.tokenizer_frozen, cfg.semantic_label_study = false, false
  cfg.max_items, cfg.log_every = 1, 1
  cfg.validate_every_steps, cfg.validate_items, cfg.autosave_every_epochs = 0, 0, 0
  cfg.fpga_validation_enabled, cfg.backbone_ready_enabled = false, false
  cfg.checkpoint_dir = FS.join(root, "checkpoints")
  assert(Mimir.Model.create("vae_conv", cfg))
  assert(Mimir.Model.set_hardware(false))
  assert(Mimir.Model.allocate_params())
  assert(Mimir.Model.init_weights("xavier", 71))
  local trained, steps = Mimir.Model.train(1, 1e-4)
  assert(trained, steps); assert(steps == 1, tostring(steps))
  assert(Mimir.Tokenizer.bpe_merge_count() > 0, "Empty-caption annotations were omitted from VAE BPE preparation")
  local tokens = assert(Mimir.Tokenizer.tokenize("wrist_to_fingers", "words"))
  assert(#tokens > 0)
  for _, token in ipairs(tokens) do assert(token ~= Mimir.Tokenizer.unk_id(), "Annotation convention lost from tokenizer") end
  local disk = assert(io.open(FS.join(data, "pose.json"), "rb"))
  assert(disk:read("*a") == annotation_json, "Training changed the source annotation"); disk:close()
end, debug.traceback)
assert(os.execute((FS.is_windows() and "rmdir /s /q " or "rm -rf ") .. FS.quote(root)))
assert(ok, failure)
print("ANNOTOR_CONVENTIONS_LUA_OK native loader, optional caption, roles, markers, facial landmarks, 2D directions, limb stance and VAE BPE corpus")
