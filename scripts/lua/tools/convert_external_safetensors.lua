-- Convert HF Llama weights to Mimir: architecture.mpk + separate weights.safetensors.
-- Usage: ./run_mimir.sh --lua scripts/lua/tools/convert_external_safetensors.lua --
--   --in /path/to/hf-model --out exports/llama --seq-len 128 --validate-native
dofile(ROOTWORK.."/scripts/lua/modules/tools_help.lua").show("convert_external_safetensors")
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local FS=dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local MPK=dofile(ROOTWORK.."/scripts/lua/modules/mpk.lua")
local Tools=dofile(ROOTWORK.."/scripts/lua/modules/mpk_tools.lua")
local Layers=dofile(ROOTWORK.."/scripts/lua/modules/mpk_layers.lua")
local Import=dofile(ROOTWORK.."/scripts/lua/modules/external_llama.lua")
local opts=Args.parse(arg) or {}
local input=Args.get_str(opts,"in","")
local output=Args.get_str(opts,"out",""):gsub("[/\\]+$","")
local stage,created
local function write_json(path,value) assert(MPK.write_text_file(path,MPK.encode_json(value).."\n")) end
local function run()
  assert(input~="","--in <HF directory | .safetensors | .safetensors.index.json> required")
  local config=Args.get_str(opts,"config","")
  local seq=opts["seq-len"] and tonumber(opts["seq-len"]) or nil
  assert(not opts["seq-len"] or seq,"invalid --seq-len")
  local plan=Import.plan(input,config~="" and config or nil,seq)
  if Args.get_bool(opts,"inspect-only",false) then
    print(MPK.encode_json(plan.report));return
  end
  assert(output~="","--out <new directory> required")
  assert(not FS.exists(output),"output already exists: "..output)
  assert(FS.mkdir_p(FS.dirname(output) or "."),"cannot create output parent")
  -- An exclusive sibling staging directory keeps partial conversions unpublished.
  for i=1,100 do
    local candidate=output..".partial-"..os.time().."-"..i
    local ok=os.execute("mkdir "..FS.quote(candidate)..(FS.is_windows() and " >NUL 2>NUL" or " 2>/dev/null"))
    if ok==true or ok==0 then stage=candidate;break end
  end
  assert(stage,"cannot create staging directory")
  created={}
  local function target(name) created[#created+1]=name;return FS.join(stage,name) end
  print("[convert] creating native architecture (MPK contains no weights)")
  assert(Mimir and Mimir.Model,"run this script with Mimir")
  assert(Mimir.Model.create("causal_lm",plan.config))
  local nodes,links=Tools.build_graph_from_layers(Mimir.Model.get_layers())
  local structure={architecture="causal_lm",version=1,graph={mode="node",nodes=nodes,links=links}}
  assert(Layers.normalize_graph_in_place(structure))
  local pkg=assert(MPK.build({name="imported_llama",type="causal_lm",author="Mimir Lua importer",
    description="Llama native architecture. Weights are stored separately in weights.safetensors.",
    modifiable=true,base_config=plan.config,model_structure=structure}))
  local mpk_path=target("architecture.mpk")
  assert(MPK.write(mpk_path,pkg))
  if Args.get_bool(opts,"compile",false) then assert(MPK.compile(mpk_path,target("architecture.mpk.bin"))) end
  local weights=target("weights.safetensors")
  local last=-1
  Import.write_weights(plan,weights,function(done,total,name)
    local pct=math.floor(done/total*100)
    if pct>=last+5 or pct==100 and last~=100 then
      print(string.format("[convert] %3d%% (%d/%d bytes) %s",pct,done,total,name));last=pct
    end
  end)
  if Args.get_bool(opts,"validate-native",false) then
    -- This optional check allocates the complete model in FP32.
    assert(Mimir.Model.allocate_params())
    assert(Mimir.Serialization.load(weights,"safetensors",{strict_mode=true,
      load_tokenizer=false,load_encoder=false,load_optimizer=false,
      apply_model_config=false,load_layer_metadata=false}))
    plan.report.native_load_validated=true
  end
  write_json(target("source-config.json"),plan.original_config)
  -- Tokenizer assets are preserved verbatim; they are NOT a native tokenizer.
  plan.report.original_tokenizer_files={}
  for _,name in ipairs({"tokenizer.json","tokenizer.model","tokenizer_config.json",
    "special_tokens_map.json","added_tokens.json","generation_config.json"}) do
    local source=FS.join(plan.source_dir,name)
    if FS.file_exists(source) then
      local f=assert(io.open(source,"rb"))
      local dest=assert(io.open(target("original-"..name),"wb"))
      local ok,err=pcall(function()
        while true do local bytes=f:read(1024*1024);if not bytes then break end;assert(dest:write(bytes)) end
      end)
      f:close();local closed,close_err=dest:close();assert(ok,err);assert(closed,close_err)
      plan.report.original_tokenizer_files[#plan.report.original_tokenizer_files+1]="original-"..name
    end
  end
  write_json(target("report.json"),plan.report)
  assert(not FS.exists(output),"output appeared during conversion")
  assert(os.rename(stage,output));stage=nil
  print("[convert] OK: "..output.."/architecture.mpk + weights.safetensors (separate)")
end
local ok,err=pcall(run)
if not ok then
  if stage then
    for _,name in ipairs(created or {}) do os.remove(FS.join(stage,name)) end
    os.remove(stage)
  end
  io.stderr:write("[convert] FAILED: "..tostring(err).."\n")
  os.exit(1)
end
