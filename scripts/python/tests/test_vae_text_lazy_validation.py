#!/usr/bin/env python3
"""Holdout I/O must wait for validation, while preserving indexed integrity checks."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(args, success=True):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), *args], cwd=ROOT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert (result.returncode == 0) == success, result.stdout
    return re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)


def check(work):
    tokenizer = work / "tokenizer.json"
    bootstrap = work / "tokenizer.lua"
    bootstrap.write_text('assert(Mimir.Tokenizer.create(128))\n'
                         'assert(Mimir.Tokenizer.ensure_vocab_from_text("le chat dort la pluie tombe"))\n'
                         f'assert(Mimir.Tokenizer.save({json.dumps(str(tokenizer))}))\n')
    run(["--lua", str(bootstrap), "--no-viz"])
    corpus = work / "corpus"
    corpus.mkdir()

    def entry(name, text):
        path = corpus / name
        path.write_text(text)
        return dict(path=name, bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    train = [entry("train-a.txt", "le chat dort"), entry("train-b.txt", "la pluie tombe")]
    heldout = entry("validation.txt", "le chat dort la pluie tombe")
    index = corpus / "dataset.index.json"
    index.write_text(json.dumps(dict(schema="mimir.dataset_index", version=1,
        default_profile="plain", profiles=dict(plain=dict(format="plain_utf8",
        splits=dict(train=train, validation=[heldout], test=[]))))))

    def command(name):
        return ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--dataset-index", str(index),
                "--out-dir", str(work / name), "--base-tokenizer", str(tokenizer),
                "--text-window-mode", "sample", "--epochs", "2", "--lr", "0.001", "--seq-len", "8", "--d-model", "8",
                "--layers", "1", "--heads", "2", "--mlp-hidden", "16", "--latent-tokens", "2",
                "--proj-dim", "8", "--enable-context-heads", "false", "--enable-conditional-encoder", "false",
                "--stochastic-latent", "false", "--validate-every-steps", "100", "--validate-items", "1",
                "--log-every", "1", "--seed", "42", "--no-viz", "--cpu-only"]

    log = run(command("valid"))
    marker = "[vae_text/validation] prepare_windows step=2"
    assert log.count("prepare_windows") == 1, log
    assert log.index("[vae_text] step=1") < log.index(marker), log
    rows = [json.loads(line) for line in (work / "valid/validation_metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [2, 4]
    assert all(row["source"] == "indexed_validation" and row["evaluation_only"] for row in rows)
    assert rows[0]["samples"][0]["reference"] == rows[1]["samples"][0]["reference"]

    # Same byte count leaves manifest metadata valid; SHA-256 must be checked
    # when loading the holdout, after training has completed its first update.
    path = corpus / "validation.txt"
    path.write_bytes(path.read_bytes().replace(b"chat", b"plui", 1))
    log = run(command("corrupt"), success=False)
    assert log.index("[vae_text] step=1") < log.index(marker), log
    assert "Indexed dataset SHA-256 mismatch" in log, log
    assert not (work / "corrupt/final").exists()
    print("VAE_TEXT_LAZY_VALIDATION_OK first optimizer precedes holdout reads; exact cached windows; SHA-256 enforced")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-lazy-validation-") as directory:
        check(Path(directory))
