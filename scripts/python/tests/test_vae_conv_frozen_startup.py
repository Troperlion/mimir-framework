#!/usr/bin/env python3
"""Native launcher checks for frozen conditioning without a full corpus prepass."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = r'''
io.stdout:setvbuf("no")
local data, output, mode = arg[1],arg[2],arg[3]
assert(Mimir.Tokenizer.create(256))
assert(Mimir.Tokenizer.ensure_vocab_from_text("a blue sky above the green tree"))
assert(Mimir.Tokenizer.learn_bpe({"a blue sky above the green tree"},2))
assert(Mimir.Tokenizer.save(output.."-base.json"))
local BaseTok=dofile(ROOTWORK.."/scripts/lua/modules/base_tokenizer.lua")
local base_path=mode=="fallback" and output.."-missing.json" or output.."-base.json"
local ok_base,err_base,loaded_base=BaseTok.load_base({path=base_path,max_vocab=256,require=false})
assert(ok_base,err_base)
assert(loaded_base==(mode~="fallback"),"BaseTok loaded/fallback status is wrong")
assert(Mimir.Tokenizer.save(output.."-before.json"))
local cfg = assert(Mimir.Architectures.default_config("vae_conv"))
cfg.seed=42;cfg.image_w=32;cfg.image_h=32;cfg.image_c=3
cfg.base_channels=1;cfg.resnet=false;cfg.attention=false
cfg.latent_h=8;cfg.latent_w=8;cfg.latent_c=2;cfg.latent_dim=128
cfg.enc_norm="none";cfg.dec_norm="none";cfg.stochastic_latent=false
cfg.text_cond=true;cfg.seq_len=16;cfg.text_d_model=8;cfg.proj_dim=4
cfg.vocab_size=256;cfg.padding_idx=0;cfg.kl_beta=0;cfg.max_items=2
cfg.autosave_every_epochs=0;cfg.checkpoint_dir=output
cfg.validate_every_steps=1;cfg.validate_items=1;cfg.validate_holdout=true;cfg.validate_holdout_items=1
cfg.log_every=1
cfg.tokenizer_frozen=mode~="mutable" and loaded_base
if mode=="semantic" then cfg.semantic_label_study=true
elseif mode=="false" then cfg.semantic_label_study=false end
assert(Mimir.Model.create("vae_conv",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
local ok, count=Mimir.Dataset.load(data,32,32,1,false,"",64,true)
assert(ok,count);assert(count==3,count)
print("CORPUS_WATCH_READY")
assert(io.read("*l"))
local trained,steps=Mimir.Model.train(1,0.0001)
assert(trained,steps);assert(steps==1,steps)
assert(Mimir.Tokenizer.save(output.."-after.json"))
assert(Mimir.Serialization.save(output.."-final","raw_folder",{
  save_optimizer=true,save_tokenizer=true,save_encoder=false
}))
print("FROZEN_STARTUP_OK",mode,steps)
'''


def run(work, mode):
    output = work / mode
    env = dict(os.environ,MIMIR_RUNTIME="cpu",MIMIR_DISABLE_CUDA="1",MIMIR_DISABLE_ROCM="1",
               MIMIR_DISABLE_OPENCL="1",MIMIR_DISABLE_VULKAN="1",OMP_NUM_THREADS="1",
               MIMIR_RUNTIME_AUTOTUNE="0",MIMIR_DATASET_PREFETCH="0")
    process = subprocess.Popen([str(ROOT/"run_mimir.sh"),"--lua",str(work/"train.lua"),
                                str(work/"data"),str(output),mode,"--no-viz"],
                               cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True)
    timeout=threading.Timer(90,process.kill);timeout.start()
    lines=[]
    library=ctypes.CDLL(None,use_errno=True)
    # Watch actual opens of a text-only item unused by either image training or
    # validation. This proves the entire corpus is not read, independently of logs.
    descriptor=library.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    assert descriptor>=0
    try:
        for line in process.stdout:
            lines.append(line)
            if "CORPUS_WATCH_READY" in line:
                watched=library.inotify_add_watch(descriptor,os.fsencode(work/"data"/"unused.txt"),0x20)
                assert watched>=0
                process.stdin.write("continue\n");process.stdin.flush()
        code=process.wait(timeout=90)
        try:
            accessed=bool(os.read(descriptor,65536))
        except BlockingIOError:
            accessed=False
    finally:
        timeout.cancel()
        os.close(descriptor)
        if process.poll() is None:
            process.kill();process.wait()
    log="".join(lines)
    assert code==0,log
    assert "FROZEN_STARTUP_OK" in log,log
    before=json.loads(Path(str(output)+"-before.json").read_text())
    after=json.loads(Path(str(output)+"-after.json").read_text())
    # Corpus preparation is restricted to training image/text pairs. Neither
    # mutable vocabulary learning nor an explicit semantic study may read a
    # text-only item that does not participate in this training partition.
    assert not accessed,(mode,"unused caption leaked into conditioning corpus",log)
    if mode in {"mutable","fallback"}:
        assert before!=after,"mutable tokenizer no longer learns"
        assert "ensure + learn_bpe" in log,log
    else:
        assert before==after,"frozen tokenizer vocabulary/BPE changed"
        assert "ensure + learn_bpe" not in log,log
        assert ("corpus_scan=semantic_study" if mode=="semantic" else "corpus_scan=skipped") in log,log
    print("VAE_CONV_FROZEN_STARTUP_OK",mode,"unused_caption_opened="+str(accessed),flush=True)


def check(work):
    data=work/"data";data.mkdir()
    for index in range(2):
        (data/f"sample{index}.ppm").write_bytes(b"P6\n32 32\n255\n"+bytes([index*100,50,200])*(32*32))
        (data/f"sample{index}.txt").write_text("a blue sky above the green tree")
    (data/"unused.txt").write_text("unseenwordtitle orange submarine under distant moon")
    (work/"train.lua").write_text(SCRIPT)
    for mode in ["frozen","false","semantic","mutable","fallback"]:
        run(work,mode)


if __name__=="__main__":
    if sys.platform!="linux":
        print("VAE_CONV_FROZEN_STARTUP_SKIPPED Linux inotify required")
        raise SystemExit(0)
    with tempfile.TemporaryDirectory(prefix="mimir-frozen-startup-") as folder:
        check(Path(folder))
