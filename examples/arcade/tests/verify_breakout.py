#!/usr/bin/env python3
"""Run native Breakout rules/learning checks without retaining a player profile."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR", ROOT / "build-evolution")) / "bin/mimir_arcade"
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MIMIR_RUNTIME_AUTOTUNE": "0",
       "MIMIR_DISABLE_CUDA": "1", "MIMIR_DISABLE_ROCM": "1",
       "MIMIR_DISABLE_OPENCL": "1", "MIMIR_DISABLE_VULKAN": "1"}

result = subprocess.run([str(BINARY), "--self-test"], cwd=ROOT, env=ENV,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, timeout=120)
assert result.returncode == 0, result.stdout[-8000:]
assert "BREAKOUT_TEST_OK" in result.stdout, result.stdout[-8000:]

help_result = subprocess.run([str(BINARY), "--help"], cwd=ROOT, env=ENV,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
assert help_result.returncode == 0 and "breakout" in help_result.stdout and "F1-F10" in help_result.stdout

with tempfile.TemporaryDirectory(prefix="mimir-breakout-no-pretraining-") as directory:
    output = Path(directory) / "not-created"
    for mode in ("--train", "--evaluate", "--resume"):
        refused = subprocess.run([str(BINARY), "--game", "breakout", mode, "--out", str(output)],
                                 cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, timeout=10)
        assert refused.returncode != 0 and "en live" in refused.stdout, (mode, refused.stdout)
        assert not output.exists(), "An offline mode wrote a Breakout checkpoint"

print("BREAKOUT_NATIVE_OK physics lives bricks native_learning exact_resume offline_training_refused")
