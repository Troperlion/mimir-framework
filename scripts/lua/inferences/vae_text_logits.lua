-- Natural prompt -> flat, unnormalized seq_len * vocab_size reconstruction logits.
local Args = dofile(ROOTWORK .. "/scripts/lua/modules/args.lua")
local Ckpt = dofile(ROOTWORK .. "/scripts/lua/modules/checkpoint_resume.lua")
local opts = Args.parse(arg) or {}
assert(type(opts.checkpoint) == "string", "--checkpoint required")
assert(type(opts.prompt) == "string", "--prompt required")
assert(type(opts.out) == "string", "--out required")
local directory = assert(Ckpt.resolve_dir(opts.checkpoint), "checkpoint not found")
local architecture = assert(read_json(directory .. "/model/architecture.json"))
local cfg = assert(architecture.model_config)
assert(cfg.type == "vae_text" or cfg.task == "vae_text", "requires vae_text checkpoint")
local dtype = tostring(cfg.dtype or "float32")
local aliases = {F32="float32", FP32="float32", F16="float16", FP16="float16", BF16="bfloat16"}
cfg.dtype = aliases[dtype:upper()] or dtype:lower()
assert(Mimir.Model.create("vae_text", cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Serialization.load(directory, "raw_folder", {
  strict_mode = true, load_tokenizer = true, load_encoder = false, load_optimizer = false
}))
local top_k = opts["top-k"] and tonumber(opts["top-k"]) or nil
if opts["top-k"] ~= nil then
  assert(top_k and top_k >= 1 and top_k % 1 == 0 and top_k <= cfg.vocab_size,
    "--top-k must be an integer between 1 and vocab_size")
end
local result
if top_k then
  local compact, err = Mimir.Model.forward(opts.prompt, false, {top_k = top_k})
  assert(compact, err)
  compact.prompt = opts.prompt
  result = compact
else
  local logits, err = Mimir.Model.forward(opts.prompt, false)
  assert(logits, err)
  assert(#logits == cfg.seq_len * cfg.vocab_size, "invalid logits shape")
  local ids = {}
  for position = 0, cfg.seq_len - 1 do
    local offset, best = position * cfg.vocab_size, 0
    for token = 1, cfg.vocab_size - 1 do
      if logits[offset + token + 1] > logits[offset + best + 1] then best = token end
    end
    ids[#ids + 1] = best
  end
  result = {
    prompt = opts.prompt, seq_len = cfg.seq_len, vocab_size = cfg.vocab_size,
    layout = "position_major", task = "reconstruction", logits = logits,
    reconstruction_ids = ids, reconstruction = Mimir.Tokenizer.detokenize(ids)
  }
end
-- PAD slots have no reconstruction target. Keep the complete graph outputs
-- above, and expose a readable view aligned with actual prompt content.
local tokenizer = assert(read_json(directory .. "/tokenizer/tokenizer.json"))
local vocabulary = assert(tokenizer.vocab)
local pad = cfg.padding_idx or Mimir.Tokenizer.pad_id()
local input_ids = assert(Mimir.Tokenizer.tokenize(opts.prompt, cfg.text_tokenization or "words"))
assert(#input_ids <= cfg.seq_len, "invalid prompt tokenization shape")
local active_ids = {}
for position, id in ipairs(input_ids) do
  if id ~= pad and id ~= vocabulary["<PAD>"] and id ~= vocabulary["<BOS>"] and id ~= vocabulary["<EOS>"] then
    active_ids[#active_ids + 1] = result.reconstruction_ids[position]
  end
end
result.reconstruction_active_ids = active_ids
result.reconstruction_active = Mimir.Tokenizer.detokenize(active_ids)
assert(write_json(opts.out, result))
print(result.reconstruction_active)
print("VAE_TEXT_LOGITS_OK " .. tostring(cfg.seq_len * cfg.vocab_size) ..
  (top_k and (" top_k=" .. tostring(top_k)) or ""))
