#!/usr/bin/env python3
"""Resume a real child-process VAE SIGINT checkpoint and compare CPU state."""
import json
import os
import sys
from pathlib import Path

if os.name != "posix":
    print("SKIP: the child SIGINT/PTY checkpoint regression requires POSIX")
    raise SystemExit(77)

import errno
import fcntl
import pty
import signal
import struct
import subprocess
import tempfile
import termios
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
BIN = Path(os.environ.get("MIMIR_TEST_BIN", ROOT / "bin/mimir"))
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1", MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(script, log):
    result = subprocess.run([str(BIN), "--lua", str(script), "--no-viz"], cwd=ROOT,
                            env=ENV, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    log.write_text(result.stdout)
    assert result.returncode == 0, result.stdout


def train_state(checkpoint):
    return json.loads((checkpoint / "model/training.json").read_text())["loop"]


def tensors(checkpoint):
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    result = {}
    for entry in manifest["tensor_index"]:
        metadata = json.loads((checkpoint / entry["json_file"]).read_text())
        result[entry["name"]] = (checkpoint / "tensors" / metadata["data_file"]).read_bytes()
    return result


with tempfile.TemporaryDirectory(prefix="mimir-vae-stop-") as temporary:
    work = Path(temporary)
    dataset = work / "data"
    dataset.mkdir()
    for index in range(8):
        pixels = bytes(value for y in range(32) for x in range(32)
                       for value in ((index * 23 + x * 5 + y * 7) % 256,
                                     (index * 41 + x * 3) % 256, (index * 67 + y * 9) % 256))
        (dataset / f"sample-{index}.ppm").write_bytes(b"P6\n32 32\n255\n" + pixels)
    common = f"""
assert(Mimir.Dataset.load({json.dumps(str(dataset))},32,32,1,false,'',128,true))
local cfg=assert(Mimir.Architectures.default_config('vae_conv'))
cfg.image_w,cfg.image_h,cfg.image_c=32,32,3
cfg.latent_w,cfg.latent_h,cfg.latent_c,cfg.latent_dim=8,8,2,128
cfg.base_channels,cfg.resnet,cfg.attention=2,false,false
cfg.enc_norm,cfg.dec_norm,cfg.stochastic_latent='none','none',false
cfg.text_cond,cfg.kl_beta,cfg.recon_loss=false,0,'mse'
cfg.validate_every_steps,cfg.validate_items=1,1
cfg.validate_holdout,cfg.validate_holdout_items=true,2
cfg.val_kl_feedback_enabled,cfg.val_improve_thresh=false,0
cfg.backbone_ready_enabled,cfg.fpga_validation_enabled=false,false
cfg.autosave_every_epochs,cfg.log_every=1,1
cfg.optimizer,cfg.decay_strategy,cfg.weight_decay='adam','none',0
cfg.seed=71
local function create(directory)
 cfg.checkpoint_dir=directory
 cfg.csv_file=directory..'/metrics.csv'
 assert(Mimir.Model.create('vae_conv',cfg))
 assert(Mimir.Model.set_hardware(false))
 assert(Mimir.Model.allocate_params())
 assert(Mimir.Model.init_weights('xavier',71))
end
local function save(directory)
 assert(Mimir.Serialization.save(directory,'raw_folder',{{save_optimizer=true,
   save_tokenizer=false,save_encoder=false,include_git_info=false}}))
end
"""
    interrupted = work / "interrupted"
    script = work / "stop.lua"
    script.write_text(common + f"""
create({json.dumps(str(interrupted))})
assert(Mimir.Htop.create({{enable_htop=true,enable_viz=false,defer_htop=true,csv=false}}))
local ok,err=Mimir.Model.train(1000,.001)
assert(not ok and err=='STOP_REQUESTED',tostring(err))
print('VAE_SIGINT_CHECKPOINT_WRITTEN')
""")
    log_path = work / "stop.log"
    child = None
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
    def drain():
        with log_path.open("wb") as log:
            while True:
                try:
                    chunk = os.read(master, 65536)
                except OSError as error:
                    if error.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
    output = None
    try:
        child = subprocess.Popen([str(BIN), "--lua", str(script), "--no-viz"], cwd=ROOT,
                                 env=ENV, stdin=subprocess.DEVNULL, stdout=slave, stderr=subprocess.STDOUT)
        os.close(slave)
        slave = None
        output = threading.Thread(target=drain, daemon=True)
        output.start()
        deadline = time.monotonic() + 45
        while not (interrupted / "epoch_0001/manifest.json").is_file():
            assert child.poll() is None, log_path.read_text()
            assert time.monotonic() < deadline, "Timed out waiting for the first published VAE epoch"
            time.sleep(.001)
        child.send_signal(signal.SIGINT)
        child.wait(timeout=45)
        output.join(timeout=5)
        assert child.returncode == 0, log_path.read_text()
        stopped = sorted(path for path in interrupted.glob("epoch_*_stop")
                         if (path / "manifest.json").is_file())
        assert len(stopped) == 1, list(interrupted.iterdir())
        state = train_state(stopped[0])
        loop = state["vae_loop"]
        assert loop["version"] == 1
        assert 0 <= loop["next_item"] <= len(loop["training_pool"])
        target_epochs = state["completed_epochs"] + 2

        resumed = work / "resumed"
        resume_script = work / "resume.lua"
        resume_script.write_text(common + f"""
create({json.dumps(str(interrupted))})
assert(Mimir.Serialization.load({json.dumps(str(stopped[0]))},'raw_folder',{{load_optimizer=true,
 load_tokenizer=false,load_encoder=false,strict_mode=true}}))
assert(Mimir.Model.train(2,.001))
save({json.dumps(str(resumed))})
""")
        run(resume_script, work / "resume.log")
        full = work / "full"
        full_script = work / "full.lua"
        full_script.write_text(common + f"""
create({json.dumps(str(work / 'full-epochs'))})
assert(Mimir.Model.train({target_epochs},.001))
save({json.dumps(str(full))})
""")
        run(full_script, work / "full.log")
        assert train_state(resumed) == train_state(full), "STOP resume changed loop cursor, RNG or feedback"
        assert tensors(resumed) == tensors(full), "STOP resume changed native weights or optimizer moments"
        print("VAE_CHECKPOINT_STOP_OK child SIGINT, committed cursor, feedback, RNG, exact CPU weights and moments")
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        if slave is not None:
            os.close(slave)
        if output is not None:
            output.join(timeout=5)
        os.close(master)
