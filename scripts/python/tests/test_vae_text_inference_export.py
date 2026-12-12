#!/usr/bin/env python3
"""Exercise the actual flat/compact VAEText inference paths through the launcher."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[3]
ENV=dict(os.environ,OMP_NUM_THREADS="1",MIMIR_DISABLE_ROCM="1",MIMIR_DISABLE_CUDA="1",
         MIMIR_DISABLE_VULKAN="1",MIMIR_DISABLE_OPENCL="1",MIMIR_RUNTIME_AUTOTUNE="0")

def run(arguments):
    result=subprocess.run([str(ROOT/"run_mimir.sh"),*arguments],cwd=ROOT,env=ENV,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
    assert result.returncode==0,result.stdout
    return result.stdout

def check(work, bpe=False, mode="words", prompt="le chat dort"):
    work.mkdir()
    vocabulary,sequence=(256,32) if bpe else (128,8)
    checkpoint=work/"checkpoint"
    expected_path=work/"expected.json"
    bootstrap=work/"bootstrap.lua"
    setup='assert(Mimir.Tokenizer.learn_bpe({"le chat dort le chien court"},2))' if bpe else \
        'assert(Mimir.Tokenizer.ensure_vocab_from_text("le chat dort le chien court"))'
    bootstrap.write_text('assert(Mimir.Tokenizer.create('+str(vocabulary)+'))\n'+setup+'''
local cfg=assert(Mimir.Architectures.default_config("vae_text"))
cfg.vocab_size='''+str(vocabulary)+''';cfg.seq_len='''+str(sequence)+''';cfg.d_model=8;cfg.num_layers=0;cfg.num_heads=2
cfg.mlp_hidden=16;cfg.latent_tokens=1;cfg.proj_dim=4
cfg.enable_context_heads=false;cfg.enable_conditional_encoder=false;cfg.stochastic_latent=false
'''+('cfg.text_tokenization='+json.dumps(mode)+'\n' if mode is not None else '')+'''
assert(Mimir.Model.create("vae_text",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
local prompt='''+json.dumps(prompt)+'''
local input_ids=assert(Mimir.Tokenizer.tokenize(prompt,'''+json.dumps(mode or "words")+'''))
local native_bpe=assert(Mimir.Tokenizer.tokenize_bpe(prompt))
local default_ids=assert(Mimir.Tokenizer.tokenize(prompt))
assert(#native_bpe==#default_ids)
for i,id in ipairs(native_bpe) do assert(id==default_ids[i]) end
local invalid_mode,mode_err=Mimir.Tokenizer.tokenize(prompt,"invalid")
assert(invalid_mode==nil and tostring(mode_err):find("bpe or words"))
local flat=assert(Mimir.Model.forward(prompt,false))
local compact=assert(Mimir.Model.forward(prompt,false,{top_k=3}))
assert(#flat==cfg.seq_len*cfg.vocab_size and #compact.positions==cfg.seq_len and compact.top_k==3)
local invalid,err=Mimir.Model.forward("le chat dort",false,{top_k=1.5})
assert(invalid==nil and tostring(err):find("positive integer"))
invalid,err=Mimir.Model.forward("le chat dort",false,{top_k=cfg.vocab_size+1})
assert(invalid==nil and tostring(err):find("vocab_size"))
assert(write_json('''+json.dumps(str(expected_path))+''',{input_ids=input_ids,bpe_ids=native_bpe}))
assert(Mimir.Serialization.save(''' + json.dumps(str(checkpoint)) + ''',"raw_folder",{
 save_tokenizer=true,save_optimizer=false,save_encoder=false
}))
''')
    run(["--lua",str(bootstrap),"--no-viz"])
    flat_path,compact_path=work/"flat.json",work/"compact.json"
    common=["--lua","scripts/lua/inferences/vae_text_logits.lua","--","--checkpoint",str(checkpoint),
            "--prompt",prompt,"--no-viz"]
    flat_log=run([*common,"--out",str(flat_path)])
    compact_log=run([*common,"--out",str(compact_path),"--top-k","3"])
    flat=json.loads(flat_path.read_text());compact=json.loads(compact_path.read_text())
    assert flat["layout"]=="position_major" and len(flat["logits"])==sequence*vocabulary
    assert compact["layout"]=="position_major_top_k" and "logits" not in compact
    assert len(flat["reconstruction_ids"])==len(compact["positions"])==sequence
    assert compact["reconstruction_ids"]==flat["reconstruction_ids"]
    assert compact["reconstruction"]==flat["reconstruction"]
    expected=json.loads(expected_path.read_text())
    tokenizer=json.loads((checkpoint/"tokenizer/tokenizer.json").read_text())
    specials={tokenizer["vocab"][key] for key in ("<PAD>","<BOS>","<EOS>")}
    active=[flat["reconstruction_ids"][position] for position,token in enumerate(expected["input_ids"])
            if token not in specials]
    assert len(active)<sequence and flat["reconstruction_active_ids"]==active
    assert compact["reconstruction_active_ids"]==active
    assert compact["reconstruction_active"]==flat["reconstruction_active"]
    assert flat["reconstruction_active"]+"\nVAE_TEXT_LOGITS_OK" in flat_log
    assert compact["reconstruction_active"]+"\nVAE_TEXT_LOGITS_OK" in compact_log
    if bpe and mode!="bpe":
        assert len(expected["bpe_ids"])>len(expected["input_ids"]),expected
    for position,row in enumerate(compact["positions"]):
        values=flat["logits"][position*vocabulary:(position+1)*vocabulary]
        best=sorted(range(vocabulary),key=lambda token:(-values[token],token))[:3]
        assert row["token_ids"]==best
        assert row["logits"]==[values[token] for token in best]
    assert compact_path.stat().st_size<flat_path.stat().st_size/2
    print(f"VAE_TEXT_INFERENCE_EXPORT_OK bpe={bpe} mode={mode} active={len(active)} exact full logits/top-k and active reconstruction")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-inference-export-") as folder:
        work=Path(folder)
        check(work/"words")
        check(work/"bpe",bpe=True,mode="bpe")
        check(work/"legacy_words_bpe",bpe=True,mode=None)
        check(work/"specials",prompt="le <PAD> chat <BOS> dort <EOS>")
