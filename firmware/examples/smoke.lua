-- The normal registered Mimir model, autograd, AdamW and checkpoint APIs.
local cfg={vocab_size=16,seq_len=4,d_model=8,num_layers=1,num_heads=2,num_kv_heads=1,mlp_hidden=16,padding_idx=0,reflection_steps=2,dropout=0}
local input={__input__={1,2,3,4}}
local checkpoint='/mimir/checkpoint/model'
local function create()
  local ok,err=Mimir.Model.create('causal_lm',cfg);assert(ok,tostring(err))
  assert(Mimir.Model.set_hardware(false))
  assert(Mimir.Model.allocate_params())
end
local function forward(training)
  local out,err=Mimir.Model.forward(input,training);assert(out,tostring(err))
  assert(#out==64);for _,v in ipairs(out)do assert(v==v and math.abs(v)<math.huge)end
  return out
end
local function compare(a,b)
  assert(#a==#b)
  for i=1,#a do assert(math.abs(a[i]-b[i])<1e-6,'checkpoint/Adam divergence at '..i)end
end
local function step()
  assert(Mimir.Model.zero_grads())
  local out=forward(true)
  local grad={};for i=1,#out do grad[i]=0 end;grad[1]=1
  local ok,err=Mimir.Model.backward(grad);assert(ok,tostring(err))
  ok,err=Mimir.Model.optimizer_step(0.001,'adamw');assert(ok,tostring(err))
  return forward(false)
end
local load={load_tokenizer=false,load_encoder=false,load_optimizer=true,strict_mode=true}
local save={save_tokenizer=false,save_encoder=false,save_optimizer=true,include_git_info=false}
create()
local marker=io.open('/mimir/checkpoint/latest.json','r')
if marker then
  marker:close()
  local ok,err=Mimir.Serialization.load(checkpoint,'raw_folder',load);assert(ok,tostring(err))
  local expected={};for line in io.lines('/mimir/checkpoint/expected.txt')do expected[#expected+1]=assert(tonumber(line))end
  compare(forward(false),expected)
  print('MIMIR_FIRMWARE_RESTART_OK native_causal_lm checkpoint_exact')
  step()
else
  assert(Mimir.Model.init_weights('xavier',42))
  local before=forward(false);local after=step();local changed=false
  for i=1,#after do changed=changed or before[i]~=after[i]end
  assert(changed,'native AdamW must modify the real model')
  local ok,err=Mimir.Serialization.save(checkpoint,'raw_folder',save);assert(ok,tostring(err))
  local continued=step()
  create();ok,err=Mimir.Serialization.load(checkpoint,'raw_folder',load);assert(ok,tostring(err))
  compare(step(),continued)
  print('MIMIR_FIRMWARE_TRAINING_OK native_causal_lm forward backward adamw exact_optimizer_resume')
end
local out=forward(false)
local ok,err=Mimir.Serialization.save(checkpoint,'raw_folder',save);assert(ok,tostring(err))
local expected=assert(io.open('/mimir/checkpoint/expected.txt','w'))
for _,v in ipairs(out)do expected:write(string.format('%.17g\n',v))end;expected:close()
local latest=assert(io.open('/mimir/checkpoint/latest.json.writing','w'));latest:write('{"model":"causal_lm","native":true}\n');latest:close()
assert(os.rename('/mimir/checkpoint/latest.json.writing','/mimir/checkpoint/latest.json'))
print('MIMIR_FIRMWARE_SMOKE_OK registered_model real_gradients durable_checkpoint')
