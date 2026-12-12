-- Native Lua training boundary: warmup once, no hidden cosine horizon,
-- effective LR returned to script, feedback scaling and resume policy migration.
ROOTWORK=ROOTWORK or "."
local FS=dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local temporary=os.tmpname();os.remove(temporary)
local directory=temporary.."-lumen-lr"
local image={};for i=1,12 do image[i]=(i*17)%256 end
local base=.001
local cfg=assert(Mimir.Architectures.default_config("lumen_diffusion"))
for k,v in pairs({image_w=2,image_h=2,image_c=3,latent_w=2,latent_h=2,latent_c=3,
  patch_size=1,hidden_size=8,depth=1,mlp_ratio=2,vocab_size=16,text_seq_len=2,
  text_layers=1,num_heads=2,diffusion_steps=8})do cfg[k]=v end
local function create()
  assert(Mimir.Model.create("lumen_diffusion",cfg))
  assert(Mimir.Model.allocate_params())
  assert(Mimir.Model.init_weights("xavier",42))
end
local function near(a,b)assert(math.abs(a-b)<math.max(1e-10,math.abs(b)*2e-6),tostring(a).." != "..tostring(b))end
create()
for step=1,1005 do
  local stats=assert(Mimir.Model.lumen_train_step(image,"blue",100+step,base,"sgd",{lr_warmup_steps=4}))
  near(stats.learning_rate,base*math.min(1,step/4))
  near(stats.requested_learning_rate,base)
  assert(stats.epsilon_zero_mse>0 and stats.epsilon_rms>=0 and
    stats.epsilon_cosine>=-1.00001 and stats.epsilon_cosine<=1.00001)
end
assert(Mimir.Model.get_config().lr_decay_strategy=="none")
assert(Mimir.Serialization.save(directory,"raw_folder",{save_encoder=false,save_tokenizer=false,save_optimizer=true}))
local saved=assert(read_json(directory.."/model/training.json"))
assert(saved.decay_strategy==0 and saved.total_steps==0 and saved.step==1005)
near(saved.lr_current,base)
-- Restore a historically wrong native schedule: model policy must replace the
-- schedule while preserving the optimizer step and (when present) moments.
local training_path=directory.."/model/training.json"
local input=assert(io.open(training_path,"rb"));local metadata=input:read("*a");input:close()
-- Preserve empty JSON objects such as SGD state_sizes (Lua tables alone do not
-- retain the distinction between an empty object and an empty array).
metadata=metadata:gsub('("decay_strategy"%s*:%s*)0', '%11')
metadata=metadata:gsub('("total_steps"%s*:%s*)0', '%11000')
local output=assert(io.open(training_path,"wb"));output:write(metadata);output:close()
local legacy=assert(read_json(training_path));assert(legacy.decay_strategy==1 and legacy.total_steps==1000)
create()
assert(Mimir.Serialization.load(directory,"raw_folder",{load_encoder=false,load_tokenizer=false,load_optimizer=true}))
local stats=assert(Mimir.Model.lumen_train_step(image,"blue",42,base*.7,"sgd",{lr_warmup_steps=4}))
near(stats.learning_rate,base*.7)
near(stats.requested_learning_rate,base*.7)
-- An explicit cosine schedule has the requested horizon, one warmup, and a
-- proportional floor under feedback/live LR changes.
create()
for step=1,9 do
  local rate=step==9 and base*.5 or base
  local result=assert(Mimir.Model.lumen_train_step(image,"blue",200+step,rate,"sgd",{
    lr_warmup_steps=2,lr_decay_strategy="cosine",lr_total_steps=8,
    lr_base=base,lr_min=base*.1}))
  local factor
  if step<=2 then factor=step/2
  else factor=.1+.45*(1+math.cos(math.pi*math.min(1,(step-1-2)/6))) end
  near(result.learning_rate,rate*factor)
end
local effective=assert(Mimir.Model.get_config())
assert(effective.lumen_lr_schedule_version==2 and effective.lr_decay_strategy=="cosine")
create()
local rejected,message=Mimir.Model.lumen_train_step(image,"blue",42,base,"sgd",{
  lr_decay_strategy="cosine",lr_total_steps=0})
assert(not rejected and tostring(message):find("explicit lr_total_steps",1,true))
assert(os.execute((FS.is_windows() and "rmdir /s /q " or "rm -rf ")..FS.quote(directory)))
-- Aggregate validation diagnostics survive training-panel updates; invalid
-- numeric values must not enter the UI or the saved model configuration.
assert(Mimir.Htop.create({enable_viz=false,enable_htop=false,csv_enabled=false}))
assert(Mimir.Viz.set_validation({in_progress=false,has=true,ok=true,
  model_metrics={last_validation_epsilon_ratio=.25,ignored_nan=0/0,ignored_text="bad"}}))
local validation=assert(Mimir.Model.get_config()).lumen_last_validation_metrics
assert(validation.last_validation_epsilon_ratio==.25 and validation.ignored_nan==nil and validation.ignored_text==nil)
print("LUMEN_LEARNING_RATE_OK single warmup, stable LR beyond step1000, actual telemetry, legacy schedule migration, feedback and explicit cosine horizon")
