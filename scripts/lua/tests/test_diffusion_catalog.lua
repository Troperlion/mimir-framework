-- Discover every algorithm from the binary; never duplicate its name lists.
local catalog=assert(Mimir.Sampling.catalog())
assert(#catalog.samplers==17 and #catalog.schedulers==7)
local seen={}
for _,entry in ipairs(catalog.samplers) do
 assert(type(entry.name)=="string" and not seen[entry.name]);seen[entry.name]=true
 local selected=assert(Mimir.Sampling.select({sampling={sampler=entry.name}}))
 assert(selected.sampler==entry.name)
end
for _,entry in ipairs(catalog.schedulers) do
 local sigmas=assert(Mimir.Sampling.schedule({sampler=catalog.samplers[1].name,scheduler=entry.name,steps=8}))
 assert(#sigmas>=2 and sigmas[#sigmas]==0)
 for i=1,#sigmas-1 do assert(sigmas[i]>sigmas[i+1]) end
end
local selected=assert(Mimir.Sampling.select({sampling={sampler="DPM++ 2M SDE",scheduler="Karras",steps=12}}, {steps=3}))
assert(selected.sampler=="dpmpp_2m_sde" and selected.scheduler=="karras" and selected.steps==3)
local flat=assert(Mimir.Sampling.select({type="lumen_diffusion",image_w=8,sampler="Heun",scheduler="Exponential"}))
assert(flat.sampler=="heun" and flat.scheduler=="exponential")
local bad,err=Mimir.Sampling.select({sampling={sampler="unknown"}})
assert(bad==nil and err:find("unknown",1,true))
-- Every complete diffusion architecture exposes the same creation arguments.
for _,arch in ipairs({"diffusion","cond_diffusion","sd3_5"}) do
 local c=assert(Mimir.Architectures.default_config(arch))
 assert(c.sampler and c.scheduler)
 c.sampler="Euler a";c.scheduler="Exponential"
 for k,v in pairs({image_w=8,image_h=8,latent_w=2,latent_h=2,latent_c=3,time_dim=8,
  hidden_dim=64,prompt_dim=8,q_len=2,kv_len=2,d_model=8,num_heads=2,num_layers=1,mlp_hidden=16})do c[k]=v end
 assert(Mimir.Model.create(arch,c))
 local effective=assert(Mimir.Model.get_config())
 assert(effective.sampler=="euler_ancestral" and effective.scheduler=="exponential")
end
-- Selection is serialized as model metadata, then consumed by Lumen itself.
local cfg=assert(Mimir.Architectures.default_config("lumen_diffusion"))
for k,v in pairs({image_w=8,image_h=8,image_c=3,latent_w=8,latent_h=8,latent_c=3,
 patch_size=2,hidden_size=8,depth=1,mlp_ratio=2,vocab_size=16,text_seq_len=4,
 text_layers=1,num_heads=2,diffusion_steps=8,vae_scale=1}) do cfg[k]=v end
cfg.sampler="dpmpp_2m_sde";cfg.scheduler="karras";cfg.sampling={steps=3}
assert(Mimir.Model.create("lumen_diffusion",cfg))
assert(Mimir.Model.allocate_params());assert(Mimir.Model.init_weights("xavier",42))
local pixels,w,h,c= Mimir.Model.lumen_text2img("test",42,3,1)
assert(type(pixels)=="table" and w==8 and h==8 and c==3)
local effective=assert(Mimir.Model.get_config())
assert(effective.last_sampler=="dpmpp_2m_sde" and effective.last_scheduler=="karras")
assert(Mimir.Model.lumen_text2img("test",42,2,1,{sampler="heun"}))
effective=assert(Mimir.Model.get_config())
assert(effective.last_sampler=="heun" and effective.last_scheduler=="karras")
assert(Mimir.Sampling.configure({sampler="Euler a",scheduler="Exponential"}))
assert(Mimir.Model.lumen_text2img("test",42,2,1))
effective=assert(Mimir.Model.get_config())
assert(effective.sampler=="euler_ancestral" and effective.last_sampler=="euler_ancestral")
local path=os.tmpname();assert(os.remove(path))
local FS=dofile(ROOTWORK.."/scripts/lua/modules/fs.lua");assert(FS.mkdir_p(path))
assert(Mimir.Serialization.save(path,"raw_folder",{save_optimizer=false,save_tokenizer=true,save_encoder=false}))
assert(Mimir.Sampling.configure({sampler="heun"}))
assert(Mimir.Serialization.load(path,"raw_folder",{load_optimizer=false,load_encoder=false}))
assert(Mimir.Model.lumen_text2img("test",42,2,1))
effective=assert(Mimir.Model.get_config());assert(effective.last_sampler=="euler_ancestral")
if not FS.is_windows() then os.execute("rm -rf -- "..FS.quote(path)) end
cfg.sampler="invalid_sampler"
local invalid,why=Mimir.Model.create("lumen_diffusion",cfg)
assert(not invalid and why:find("sampler",1,true))
cfg.sampler=42
invalid,why=Mimir.Model.create("lumen_diffusion",cfg)
assert(not invalid and why:find("sampler",1,true))
print("DIFFUSION_CATALOG_OK native discovery, config dispatch, overrides, Lumen generation")
