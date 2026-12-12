local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts = Args.parse(arg)
local out = assert(opts.out)
assert(Mimir.Tokenizer.create(128))
assert(Mimir.Tokenizer.ensure_vocab_from_text("a blue sky a green tree quiet river"))
local cfg = assert(Mimir.Architectures.default_config("causal_lm"))
for k,v in pairs({vocab_size=Mimir.Tokenizer.vocab_size(),seq_len=8,d_model=8,num_layers=2,
 num_heads=2,num_kv_heads=1,mlp_hidden=16,latent_dim=0,reflection_steps=2,
 causal_arch_version=3,full_attention_interval=2,attention_head_dim=4,
 linear_num_key_heads=1,linear_num_value_heads=2,linear_key_head_dim=4,linear_value_head_dim=4}) do cfg[k]=v end
assert(Mimir.Model.create("causal_lm", cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
assert(Mimir.Serialization.save(out.."/causal", "raw_folder", {save_optimizer=false,save_encoder=false}))
for _,reflection in ipairs({true,false}) do
 local lumen = assert(Mimir.Architectures.default_config("lumen_diffusion"))
 for k,v in pairs({image_w=4,image_h=4,image_c=3,latent_w=4,latent_h=4,latent_c=3,
  hidden_size=8,depth=1,num_heads=2,patch_size=2,vocab_size=cfg.vocab_size,
  text_seq_len=8,dynamic_text_seq_len=true,text_causal_checkpoint=out.."/causal",reflection=reflection}) do lumen[k]=v end
 assert(Mimir.Model.create("lumen_diffusion",lumen))
 assert(Mimir.Model.allocate_params())
 assert(Mimir.Model.init_weights("xavier",43))
 local image, time = {},{}
 for i=1,48 do image[i]=0.1 end
 for i=1,8 do time[i]=0 end
 local previous
 for _,length in ipairs({3,11,1,6}) do
  local ids={}; for i=1,length do ids[i]=i%4+1 end
  local result,err=Mimir.Model.forward({__input__=image,timestep=time,text_ids=ids},false)
  assert(result,err)
  assert(#result==48, "wrong output size: "..#result)
  for _,v in ipairs(result) do assert(v==v and math.abs(v)<math.huge) end
  previous=result
 end
 local saved=out.."/lumen-"..tostring(reflection)
 assert(Mimir.Serialization.save(saved,"raw_folder",{save_optimizer=false,save_encoder=false}))
 assert(Mimir.Model.create("lumen_diffusion",lumen))
 assert(Mimir.Model.allocate_params())
 assert(Mimir.Serialization.load(saved,"raw_folder",{load_optimizer=false,load_encoder=false}))
 local ids={}; for i=1,6 do ids[i]=i%4+1 end
 local result,err=Mimir.Model.forward({__input__=image,timestep=time,text_ids=ids},false)
 assert(result,err)
 for i,v in ipairs(previous) do assert(math.abs(v-result[i])<1e-6,"resume mismatch") end
end
print("LUMEN_CAUSAL_OK")
