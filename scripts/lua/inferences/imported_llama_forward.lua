-- Probe an imported Llama using ORIGINAL external token IDs, without retokenizing.
-- Usage: --architecture bundle/architecture.mpk --weights bundle/weights.safetensors
--        --ids-json prompt_ids.json --out logits.json [--max-new-tokens 0]
dofile(ROOTWORK .. "/scripts/lua/modules/tools_help.lua").show("imported_llama_forward")
local Args = dofile(ROOTWORK .. "/scripts/lua/modules/args.lua")
local MPK = dofile(ROOTWORK .. "/scripts/lua/modules/mpk.lua")
local opts = Args.parse(arg) or {}
local function required(name)
  local value = opts[name]
  assert(type(value) == "string" and value ~= "", "--" .. name .. " <path> required")
  return value
end
if opts.weight then
  assert(not opts.weights or opts.weights == opts.weight, "--weight conflicts with --weights")
  opts.weights = opts.weight
end
local architecture = required("architecture")
local weights = required("weights")
local output = required("out")
local ids_path = required("ids-json")
local pkg = assert(MPK.read(architecture))
assert(MPK.verify_checksum(pkg))
local full = assert(MPK.to_registry_full_config(pkg))
assert(full.architecture == "causal_lm", "only imported causal_lm is supported")
local cfg = full.model
local raw = assert(MPK.read_text_file(ids_path))
assert(
  raw:match("^%s*%["),
  "--ids-json expects a JSON array of original token IDs, e.g. [1, 123, 456]; " ..
    "a tokenizer_config.json/tokenizer.json is not an encoded prompt. " ..
      "Encode your text using the original tokenizer.model first."
)
local ids = assert(MPK.decode_json(raw))
assert(type(ids) == "table", "--ids-json must contain a JSON array")
assert(#ids > 0, "--ids-json contains an empty prompt; provide at least one token ID")
assert(#ids <= cfg.seq_len, string.format("prompt has %d tokens; imported seq_len is %d", #ids, cfg.seq_len))
local count = 0
for key in pairs(ids) do
  assert(
    type(key) == "number" and key % 1 == 0 and key >= 1 and key <= #ids,
    "--ids-json must be a dense array of token IDs"
  )
  count = count + 1
end
assert(count == #ids, "--ids-json must be a dense array of token IDs")
for _, id in ipairs(ids) do
  assert(type(id) == "number" and id % 1 == 0 and id >= 0 and id < cfg.vocab_size, "invalid token ID")
end
local maxnew = Args.get_num(opts, "max-new-tokens", 0)
assert(maxnew >= 0 and maxnew % 1 == 0, "invalid max-new-tokens")
local eos = opts["eos-id"] and tonumber(opts["eos-id"]) or nil
assert(not opts["eos-id"] or (eos and eos % 1 == 0 and eos >= 0 and eos < cfg.vocab_size), "invalid eos-id")
assert(Mimir.Model.create(architecture))
assert(Mimir.Model.allocate_params())
assert(
  Mimir.Serialization.load(
    weights,
    "safetensors",
    {
      strict_mode = true,
      load_tokenizer = false,
      load_encoder = false,
      load_optimizer = false,
      apply_model_config = false,
      load_layer_metadata = false
    }
  )
)
local result = {prompt_ids = {}, generated_ids = {}, last_logits = {}}
for i, id in ipairs(ids) do
  result.prompt_ids[i] = id
end
for step = 0, maxnew do
  local input = {}
  for i = 1, cfg.seq_len do
    input[i] = ids[i] or 0
  end
  local logits, err = Mimir.Model.forward({__input__ = input}, false)
  assert(logits, tostring(err))
  assert(#logits == cfg.seq_len * cfg.vocab_size, "unexpected logits size")
  local offset = (#ids - 1) * cfg.vocab_size
  result.logits_input_length = #ids
  local best = 0
  for i = 1, cfg.vocab_size do
    local value = logits[offset + i]
    result.last_logits[i] = value
    if value > logits[offset + best + 1] then
      best = i - 1
    end
  end
  if step == maxnew or #ids == cfg.seq_len then
    break
  end
  ids[#ids + 1] = best
  result.generated_ids[#result.generated_ids + 1] = best
  if best == eos then
    break
  end
end
result.all_ids = ids
assert(MPK.write_text_file(output, MPK.encode_json(result) .. "\n"))
print("IMPORTED_LLAMA_FORWARD_OK prompt=" .. #result.prompt_ids .. " generated=" .. #result.generated_ids)
