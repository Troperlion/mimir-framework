-- External Llama -> native causal_lm. No Python/framework runtime, no pickle.
-- Byte-preserving streaming conversion; MPK is written separately by the CLI.
local MPK = dofile(ROOTWORK.."/scripts/lua/modules/mpk.lua")
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local M = {}
local widths = {F32=4, F16=2, BF16=2, F64=8}
local chunk_size = 1024 * 1024
local function check(ok, msg) assert(ok, "[external_llama] "..msg); return ok end
local function integer(v, name, minimum)
  check(type(v)=="number" and v==v and v%1==0 and v >= (minimum or 0)
    and v <= 2147483647, "invalid "..name)
  return math.tointeger(v)
end
local function json(path)
  local v, err = MPK.read_json_file(path)
  check(type(v)=="table", "invalid JSON "..path..": "..tostring(err))
  return v
end
local function exact(f, n)
  local s = f:read(n)
  check(s and #s==n, "truncated file")
  return s
end
local function safe_product(a, b)
  check(a <= math.floor(9007199254740991 / math.max(1,b)), "tensor size exceeds exact integer range")
  return a*b
end

-- Validate the entire shard, including tensors not used by the adapter.
local function read_header(path)
  local f = assert(io.open(path, "rb"))
  local ok, result = pcall(function()
    local size = assert(f:seek("end")); assert(f:seek("set",0))
    local prefix = exact(f,8)
    -- Reject enormous unsigned lengths before unpacking as a signed Lua integer.
    check(prefix:sub(5,8)==string.rep("\0",4), "invalid header size")
    local n = string.unpack("<I4",prefix)
    check(n>=2 and n<=64*1024*1024 and n<=size-8, "invalid header size")
    local header = MPK.decode_json(exact(f,n))
    check(type(header)=="table", "invalid SafeTensors JSON")
    local tensors, ranges = {}, {}
    for name, entry in pairs(header) do
      if name=="__metadata__" then
        check(type(entry)=="table", "invalid metadata")
        for k,v in pairs(entry) do check(type(k)=="string" and type(v)=="string", "metadata must contain strings") end
      else
        check(type(name)=="string" and type(entry)=="table", "invalid tensor entry")
        local width = widths[entry.dtype]
        check(width, "unsupported dtype "..tostring(entry.dtype).." for "..name)
        check(type(entry.shape)=="table" and #entry.shape>0, "invalid shape for "..name)
        local count = 1
        for _,d in ipairs(entry.shape) do count = safe_product(count,integer(d,"shape",1)) end
        local offsets = entry.data_offsets
        check(type(offsets)=="table" and #offsets==2, "invalid offsets for "..name)
        local first,last = offsets[1],offsets[2]
        check(type(first)=="number" and type(last)=="number" and first%1==0 and last%1==0
          and first>=0 and last>=first and last<=size-8-n
          and last-first==safe_product(count,width), "invalid offsets/size for "..name)
        tensors[name]={name=name,path=path,base=8+n,first=first,bytes=last-first,
          dtype=entry.dtype,shape=entry.shape,count=count,width=width}
        ranges[#ranges+1]={first,last}
      end
    end
    table.sort(ranges,function(a,b)return a[1]<b[1] end)
    local cursor=0
    for _,r in ipairs(ranges) do check(r[1]==cursor,"overlapping tensor or hole in "..path);cursor=r[2] end
    check(cursor==size-8-n,"unindexed trailing bytes in "..path)
    return tensors
  end)
  f:close()
  if not ok then error(result,0) end
  return result
end

local function source_tensors(input)
  local dir = FS.is_dir(input) and input or (FS.dirname(input) or ".")
  if FS.is_dir(input) then
    input = FS.file_exists(FS.join(input,"model.safetensors.index.json"))
      and FS.join(input,"model.safetensors.index.json") or FS.join(input,"model.safetensors")
  end
  if not input:match("%.index%.json$") then return read_header(input),dir,{input} end
  local index=json(input)
  check(type(index.weight_map)=="table", "index has no weight_map")
  local shards, paths, all = {}, {}, {}
  for name,shard in pairs(index.weight_map) do
    check(type(name)=="string" and type(shard)=="string" and shard:match("^[%w_.%-]+%.safetensors$")
      and not shard:find("..",1,true), "unsafe shard name")
    if not shards[shard] then
      local path=FS.join(dir,shard)
      shards[shard]=read_header(path);paths[#paths+1]=path
    end
    local t=shards[shard][name]
    check(t and not all[name], "missing/duplicate indexed tensor "..name)
    all[name]=t
  end
  for shard,tensors in pairs(shards) do
    for name in pairs(tensors) do check(index.weight_map[name]==shard,"tensor absent from index: "..name) end
  end
  table.sort(paths)
  return all,dir,paths
end

local function config(c, seq_len)
  check(c.model_type=="llama", "only model_type=llama is supported; Stable Diffusion/TF/ONNX need their own graph adapters")
  if c.architectures then
    check(#c.architectures==1 and c.architectures[1]=="LlamaForCausalLM", "unsupported Llama task/architecture")
  end
  check(not c.quantization_config,"quantized weights are unsupported")
  check(not c.auto_map,"custom remote model code is unsupported")
  check(not c.attention_bias and not c.mlp_bias,"attention/MLP biases are unsupported")
  check((c.hidden_act or "silu")=="silu","only SiLU is supported")
  check(not c.sliding_window,"sliding-window attention is unsupported")
  check(not c.rope_scaling,"scaled RoPE is unsupported")
  check(not c.partial_rotary_factor or c.partial_rotary_factor==1,"partial RoPE is unsupported")
  check(c.tie_word_embeddings==nil or type(c.tie_word_embeddings)=="boolean","invalid tie_word_embeddings")
  local rope=c.rope_parameters
  if rope then
    check(type(rope)=="table" and (rope.rope_type or rope.type)=="default","only default RoPE is supported")
    for k in pairs(rope) do check(k=="rope_type" or k=="type" or k=="rope_theta","unsupported RoPE parameter: "..k) end
  end
  local d=integer(c.hidden_size,"hidden_size",2)
  local heads=integer(c.num_attention_heads,"num_attention_heads",1)
  local kv=integer(c.num_key_value_heads or heads,"num_key_value_heads",1)
  check(d%heads==0 and heads%kv==0,"invalid GQA dimensions")
  check((d//heads)%2==0,"RoPE head dimension must be even")
  check(not c.head_dim or c.head_dim==d//heads,"custom head_dim is unsupported")
  local maxpos=integer(c.max_position_embeddings or 2048,"max_position_embeddings",2)
  seq_len=integer(seq_len or math.min(128,maxpos),"seq-len",2)
  check(seq_len<=maxpos,"seq-len exceeds source context")
  check(seq_len*(c.vocab_size or 0)<=2147483647,"native output dimensions exceed signed 32-bit limit")
  local theta=(rope and rope.rope_theta) or c.rope_theta or 10000
  local eps=c.rms_norm_eps or 1e-6
  check(type(theta)=="number" and theta>0 and theta<math.huge,"invalid rope_theta")
  check(type(eps)=="number" and eps>0 and eps<math.huge,"invalid rms_norm_eps")
  return {type="causal_lm",vocab_size=integer(c.vocab_size,"vocab_size",2),d_model=d,
    num_layers=integer(c.num_hidden_layers,"num_hidden_layers",1),num_heads=heads,num_kv_heads=kv,
    mlp_hidden=integer(c.intermediate_size,"intermediate_size",1),seq_len=seq_len,
    norm_eps=eps,rope_theta=theta,causal_arch_version=2,local_conv_kernel=0,local_conv_dilation=1,
    latent_dim=0,fused_swiglu=true,tie_word_embeddings=c.tie_word_embeddings==true,
    -- A torch padding_idx does not zero an already loaded embedding row on forward.
    padding_idx=-1,dtype="float32"}
end

local function compare_tensors(a,b)
  check(a.dtype==b.dtype and a.bytes==b.bytes,"tied head dtype/size differs from embeddings")
  local fa,fb=assert(io.open(a.path,"rb")),assert(io.open(b.path,"rb"))
  local ok,err=pcall(function()
    assert(fa:seek("set",a.base+a.first));assert(fb:seek("set",b.base+b.first))
    local remaining=a.bytes
    while remaining>0 do
      local n=math.min(remaining,chunk_size)
      check(exact(fa,n)==exact(fb,n),"lm_head differs despite tie_word_embeddings=true")
      remaining=remaining-n
    end
  end)
  fa:close();fb:close();if not ok then error(err,0) end
end

function M.plan(input, config_path, seq_len)
  local dir=FS.is_dir(input) and input or (FS.dirname(input) or ".")
  config_path=config_path or FS.join(dir,"config.json")
  local original=json(config_path)
  local cfg=config(original,seq_len)
  local tensors,_,paths=source_tensors(input)
  local used,blocks={},{}
  local function require_tensor(name,shape,heads)
    local t=tensors[name]
    check(t,"missing tensor "..name)
    check(#shape==#t.shape,"shape rank mismatch: "..name)
    for i,n in ipairs(shape) do check(n==t.shape[i],"shape mismatch: "..name) end
    used[name]=true
    return {tensor=t,rope_heads=heads}
  end
  local function block(name,parts)
    local dtype,count=parts[1].tensor.dtype,0
    for _,p in ipairs(parts) do
      check(p.tensor.dtype==dtype,"mixed dtypes in packed block "..name)
      count=count+p.tensor.count
    end
    blocks[#blocks+1]={name=name.."/weights",parts=parts,dtype=dtype,count=count,bytes=count*widths[dtype]}
  end
  local d,v,h=cfg.d_model,cfg.vocab_size,cfg.mlp_hidden
  local kv=cfg.num_kv_heads*(d//cfg.num_heads)
  block("causal_lm/token_embedding",{require_tensor("model.embed_tokens.weight",{v,d})})
  for i=0,cfg.num_layers-1 do
    local s="model.layers."..i.."."
    local n="causal_lm/block"..(i+1).."/"
    block(n.."attn_norm",{require_tensor(s.."input_layernorm.weight",{d})})
    block(n.."attention",{
      require_tensor(s.."self_attn.q_proj.weight",{d,d},cfg.num_heads),
      require_tensor(s.."self_attn.k_proj.weight",{kv,d},cfg.num_kv_heads),
      require_tensor(s.."self_attn.v_proj.weight",{kv,d}),
      require_tensor(s.."self_attn.o_proj.weight",{d,d}),
    })
    block(n.."ffn_norm",{require_tensor(s.."post_attention_layernorm.weight",{d})})
    block(n.."gate",{require_tensor(s.."mlp.gate_proj.weight",{h,d})})
    block(n.."up",{require_tensor(s.."mlp.up_proj.weight",{h,d})})
    block(n.."down",{require_tensor(s.."mlp.down_proj.weight",{d,h})})
  end
  block("causal_lm/final_norm",{require_tensor("model.norm.weight",{d})})
  if not cfg.tie_word_embeddings then
    block("causal_lm/lm_head",{require_tensor("lm_head.weight",{v,d})})
  elseif tensors["lm_head.weight"] then
    local head=require_tensor("lm_head.weight",{v,d})
    compare_tensors(tensors["model.embed_tokens.weight"],head.tensor)
  end
  for name in pairs(tensors) do check(used[name],"unmapped source tensor "..name.." (no silent dropping)") end
  local mapping,total={},0
  for _,b in ipairs(blocks) do
    local parts={}
    for _,p in ipairs(b.parts) do
      parts[#parts+1]={source=p.tensor.name,shape=p.tensor.shape,
        transform=p.rope_heads and "RoPE half-split to interleaved rows" or "identity"}
    end
    total=total+b.bytes
    mapping[#mapping+1]={target=b.name,dtype=b.dtype,shape={b.count},parts=parts}
  end
  return {config=cfg,original_config=original,blocks=blocks,source_dir=dir,
    report={adapter="hf-llama-v1",architecture="causal_lm",architecture_only_mpk=true,
      source_files=paths,source_config=config_path,weight_bytes=total,mapping=mapping,
      runtime_dtype="float32",native_load_validated=false,
      tokenizer="Use original HF tokenizer and IDs; no Mimir tokenizer conversion",
      scope="Unpadded batch=1, default full RoPE, SiLU, no bias or quantization"}}
end

function M.write_weights(plan,path,progress)
  local header,offset={},0
  for _,b in ipairs(plan.blocks) do
    header[b.name]={dtype=b.dtype,shape={b.count},data_offsets={offset,offset+b.bytes}}
    offset=offset+b.bytes
  end
  local encoded=MPK.encode_json(header)
  encoded=encoded..string.rep(" ",(8-#encoded%8)%8)
  local out=assert(io.open(path,"wb"))
  local done=0
  local ok,err=pcall(function()
    assert(out:write(string.pack("<I8",#encoded),encoded))
    for _,b in ipairs(plan.blocks) do
      for _,p in ipairs(b.parts) do
        local t=p.tensor
        local f=assert(io.open(t.path,"rb"))
        local copied,copy_err=pcall(function()
          local function copy_at(start,n)
            assert(f:seek("set",t.base+t.first+start))
            while n>0 do
              local size=math.min(n,chunk_size)
              assert(out:write(exact(f,size)))
              n=n-size;done=done+size
              if progress then progress(done,offset,b.name) end
            end
          end
          if p.rope_heads then
            local hd=t.shape[1]//p.rope_heads
            local rowbytes=t.shape[2]*t.width
            -- HF [a0,a1,...,b0,b1,...] -> native [a0,b0,a1,b1,...].
            for head=0,p.rope_heads-1 do
              for i=0,hd//2-1 do
                copy_at((head*hd+i)*rowbytes,rowbytes)
                copy_at((head*hd+i+hd//2)*rowbytes,rowbytes)
              end
            end
          else copy_at(0,t.bytes) end
        end)
        f:close();if not copied then error(copy_err,0) end
      end
    end
  end)
  local closed,close_err=out:close()
  if not ok then error(err,0) end
  assert(closed,close_err)
  return done
end

return M
