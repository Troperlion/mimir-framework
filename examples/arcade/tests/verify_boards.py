#!/usr/bin/env python3
"""Legal-rule tests and explicit refusal of offline board pretraining."""
import os
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[3]
BINARY=Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR",ROOT/"build-evolution"))/"bin/mimir_arcade"
ENV={**os.environ,"OMP_NUM_THREADS":"1","MIMIR_RUNTIME_AUTOTUNE":"0",
     "MIMIR_DISABLE_CUDA":"1","MIMIR_DISABLE_ROCM":"1","MIMIR_DISABLE_OPENCL":"1","MIMIR_DISABLE_VULKAN":"1"}
p=subprocess.run([str(BINARY),"--self-test"],env=ENV,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
assert p.returncode==0,p.stdout[-4000:]
assert "BOARD_TEST_OK" in p.stdout and "fresh_models real_live_gradients" in p.stdout and "PACMAN_TEST_OK" in p.stdout and "ARTICULATED_TEST_OK" in p.stdout and "ANNOTOR_SKELETON_OK" in p.stdout and "REVERSI_TEST_OK" in p.stdout and "SHARED_ARCADE_TEST_OK" in p.stdout
with tempfile.TemporaryDirectory(prefix="mimir-no-pretraining-") as tmp:
    out=Path(tmp)/"no-checkpoint"
    for game in ("chess","go","draughts","snake","pacman","biped","reversi"):
        for flag in ("--train","--evaluate"):
            p=subprocess.run([str(BINARY),"--game",game,flag,"--out",str(out)],env=ENV,cwd=ROOT,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
            assert p.returncode!=0 and "en live" in p.stdout,(game,flag,p.stdout)
            assert not out.exists(),"A board checkpoint was created"
print("SHARED_ARCADE_TEST_OK BOARD_RULES_OK REVERSI_RULES_OK PACMAN_RULES_OK ARTICULATED_RULES_OK ANNOTOR_SKELETON_OK perft_8902 rules native_gradients fresh_weights offline_training_refused no_checkpoint_created")
