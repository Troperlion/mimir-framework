-- Native trace must report the actual conditioned input and sampled IDs.
assert(Mimir.Tokenizer.create(512))
local alphabet = {}
for _, code in utf8.codes("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789éèêëàâîïôùûçÉœü→") do
  local char = utf8.char(code)
  alphabet[#alphabet + 1] = char .. " a" .. char
end
assert(Mimir.Tokenizer.learn_bpe({ table.concat(alphabet, " ") }, 1))
assert(Mimir.Tokenizer.ensure_vocab_from_text(". , ; : = - ' / ( ) [ ] ! ? + _ % < >"))
assert(Mimir.Tokenizer.ensure_vocab_from_text("alpha beta Système Utilisateur Assistante"))
assert(Mimir.Model.create("causal_lm", {
  vocab_size = Mimir.Tokenizer.vocab_size(), seq_len = 4,
  d_model = 8, num_layers = 1, num_heads = 2, num_kv_heads = 1,
  mlp_hidden = 16, padding_idx = Mimir.Tokenizer.pad_id(),
  system_prompt = "beta beta beta",
}))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 42))

local options = {
  max_new_tokens = 3, seed = 17, temperature = 0.8,
  top_k = 4, top_p = 1, use_memory = false,
}
for _, chat in ipairs({ false, true }) do
  local function generate()
    if chat then return Mimir.Model.causal_lm_chat("alpha beta", "", options) end
    return Mimir.Model.causal_lm_generate("alpha beta", options)
  end
  options.trace_tokens = false
  local plain, err, absent = generate()
  assert(plain ~= nil, tostring(err))
  assert(absent == nil)
  options.trace_tokens = true
  local response, trace_err, trace = generate()
  assert(response ~= nil, tostring(trace_err))
  assert(response == plain, "tracing changed generation")
  assert(trace_err == nil and type(trace) == "table")
  assert(#trace.prompt > 4, "effective prompt was cropped or omitted")
  assert(#trace.generated >= 1 and #trace.generated <= options.max_new_tokens)
  assert(#trace.steps == #trace.generated)
  for i, step in ipairs(trace.steps) do
    assert(step.prompt_length == #trace.prompt)
    assert(step.logits_position == #trace.prompt + i - 2)
    assert(step.selected_token_id == trace.generated[i])
  end
  local first = trace.steps[1]
  assert(first.first_step_logits_min <= first.first_step_logits_max)
  assert(#first.first_step_top10_ids == 10)
  assert(#first.first_step_top10_probabilities == 10)
  local total = 0
  for _, probability in ipairs(first.first_step_top10_probabilities) do
    assert(probability >= 0 and probability <= 1)
    total = total + probability
  end
  assert(math.abs(total - 1) < 1e-10, "top-k=4 probabilities are not normalized")
  for _, ids in ipairs({ trace.prompt, trace.generated }) do
    for _, id in ipairs(ids) do
      assert(id >= 0 and id < Mimir.Tokenizer.vocab_size())
    end
  end
  options.max_new_tokens = 0
  local empty, empty_err, empty_trace = generate()
  assert(empty ~= nil, tostring(empty_err))
  assert(#empty_trace.generated == 0, "trace contains an EOS that was not sampled")
  assert(#empty_trace.steps == 0)
  assert(#empty_trace.prompt == #trace.prompt)
  options.max_new_tokens = 3
end
print("PASS causal token trace: native input, sampled IDs, unchanged text, generate/chat")

options.max_new_tokens = 0
options.system_prompt = "beta beta beta"
for _, chat in ipairs({ false, true }) do
  local function trace()
    local response, err, result
    if chat then
      response, err, result = Mimir.Model.causal_lm_chat("alpha beta", "", options)
    else
      response, err, result = Mimir.Model.causal_lm_generate("alpha beta", options)
    end
    assert(response ~= nil, tostring(err))
    return result.prompt
  end
  options.raw_prompt = false
  options.use_system_prompt = true
  local with_system = trace()
  options.use_system_prompt = false
  local without_system = trace()
  assert(#without_system < #with_system, "system prompt was not disabled")
  local no_system_text = Mimir.Tokenizer.detokenize(without_system)
  assert(not no_system_text:lower():find("système", 1, true))
  options.raw_prompt = true
  -- Raw mode must ignore system and memory options entirely.
  options.use_system_prompt = true
  options.use_memory = true
  local raw = trace()
  local expected = Mimir.Tokenizer.tokenize("alpha beta")
  -- Public tokenizer includes BOS/EOS; generation consumes BOS plus content.
  assert(#raw == #expected - 1, "raw prompt contains added context")
  for i, id in ipairs(raw) do assert(id == expected[i], "raw prompt was modified") end
  options.use_memory = false
end
print("PASS optional system and exact raw prompt tokens: generate/chat")

-- With 3 prompt tokens and one draw, inference and this forward both use T=4.
options.raw_prompt = true
options.max_new_tokens = 1
options.temperature = 0.8
options.top_k = 4
options.top_p = 1
local response, err, trace = Mimir.Model.causal_lm_generate("alpha beta", options)
assert(response ~= nil, tostring(err))
assert(#trace.prompt == 3)
local input = { table.unpack(trace.prompt) }
input[4] = Mimir.Tokenizer.pad_id()
local logits, forward_err = Mimir.Model.forward({ __input__ = input }, false)
assert(logits, tostring(forward_err))
local vocab = Mimir.Tokenizer.vocab_size()
local ranked = {}
for id = 0, vocab - 1 do
  ranked[#ranked + 1] = { id = id, value = logits[2 * vocab + id + 1] }
end
table.sort(ranked, function(a, b)
  if a.value ~= b.value then return a.value > b.value end
  return a.id < b.id
end)
local first = trace.steps[1]
assert(math.abs(first.first_step_logits_max - ranked[1].value) < 1e-5)
assert(math.abs(first.first_step_logits_min - ranked[#ranked].value) < 1e-5)
local weights, total = {}, 0
for i = 1, 4 do
  weights[i] = math.exp((ranked[i].value - ranked[1].value) / options.temperature)
  total = total + weights[i]
end
for i = 1, 10 do
  assert(first.first_step_top10_ids[i] == ranked[i].id, "trace reads the wrong logits row")
  local expected = i <= 4 and weights[i] / total or 0
  assert(math.abs(first.first_step_top10_probabilities[i] - expected) < 1e-6)
end
for _, temperature in ipairs({ 0, 0.8 }) do
  options.temperature = temperature
  options.top_p = 1e-8
  local _, sample_err, sample_trace = Mimir.Model.causal_lm_generate("alpha beta", options)
  assert(sample_trace, tostring(sample_err))
  local step = sample_trace.steps[1]
  assert(step.first_step_top10_probabilities[1] == 1)
  assert(step.selected_token_id == step.first_step_top10_ids[1])
  for i = 2, 10 do assert(step.first_step_top10_probabilities[i] == 0) end
end
print("PASS native debug fields: logits row, min/max, top-10, softmax, greedy and top-p")
