-- Build --ids-json for an imported Llama 2 using its original SentencePiece model.
-- Only tokenization uses Python + sentencepiece; the model runs natively in Mimir.
dofile(ROOTWORK.."/scripts/lua/modules/tools_help.lua").show("encode_sentencepiece_prompt")
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local MPK=dofile(ROOTWORK.."/scripts/lua/modules/mpk.lua")
local FS=dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local opts=Args.parse(arg) or {}
local function required(name)
  local value=opts[name]
  assert(type(value)=="string" and value~="","--"..name.." required")
  return value
end
local model=required("tokenizer-model")
local out=required("out")
assert(not FS.exists(out),"output already exists: "..out)
assert(FS.file_exists(model),"tokenizer model not found: "..model)
assert(not (opts.prompt and opts["prompt-file"]),"choose --prompt or --prompt-file")
local prompt=opts["prompt-file"] and assert(MPK.read_text_file(required("prompt-file"))) or required("prompt")
local default_python=FS.join(ROOTWORK,".venv/bin/python")
local python=Args.get_str(opts,"python",FS.file_exists(default_python) and default_python or "python3")
local request=os.tmpname()
local code=[=[
import json, sys
try:
    import sentencepiece as spm
except ImportError:
    raise SystemExit("SentencePiece missing: run this Python with -m pip install sentencepiece (no torch needed)")
with open(sys.argv[1], encoding="utf-8") as f:
    req=json.load(f)
sp=spm.SentencePieceProcessor(model_file=req["model"])
ids=sp.encode(req["prompt"], out_type=int)
if req["bos"]:
    if sp.bos_id()<0:
        raise SystemExit("Tokenizer has no BOS token; use --no-add-bos")
    ids.insert(0,sp.bos_id())
if req["eos"]:
    if sp.eos_id()<0:
        raise SystemExit("Tokenizer has no EOS token; use --no-add-eos")
    ids.append(sp.eos_id())
if not ids:
    raise SystemExit("Prompt encoded to an empty sequence")
with open(req["out"], "x", encoding="utf-8") as f:
    json.dump(ids,f)
    f.write("\n")
print("[encode] OK: %d tokens -> %s" % (len(ids),req["out"]))
print("[encode] IDs:",ids)
]=]
local ok,err=pcall(function()
  assert(MPK.write_text_file(request,MPK.encode_json({model=model,out=out,prompt=prompt,
    bos=Args.get_bool(opts,"add-bos",true),eos=Args.get_bool(opts,"add-eos",false)})))
  local success,why,status=os.execute(FS.quote(python).." -c "..FS.quote(code).." "..FS.quote(request))
  assert(success==true or success==0,"SentencePiece encoding failed ("..tostring(why)..", "..tostring(status)..")")
end)
os.remove(request)
assert(ok,err)
