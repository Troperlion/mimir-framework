#!/usr/bin/env python3
"""A single VAEText holdout supplies several fixed, independent token windows."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, DISPLAY="", OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(arguments, success=True):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), *arguments], cwd=ROOT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert (result.returncode == 0) == success, result.stdout
    return re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)


def check(work):
    corpus = work / "corpus"
    corpus.mkdir()
    vocabulary = "chat chien lune pluie soleil jardin ville fleur enfant maison train bateau".split()
    randomizer = random.Random(42)
    validation = " ".join(randomizer.choice(vocabulary) for _ in range(200))
    texts = {"train.txt": " ".join(vocabulary * 10), "validation.txt": validation}
    entries = {}
    for name, text in texts.items():
        path = corpus / name
        path.write_text(text)
        entries[name] = dict(path=name, bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    index = corpus / "dataset.index.json"
    index.write_text(json.dumps(dict(schema="mimir.dataset_index", version=1,
        default_profile="plain", profiles=dict(plain=dict(format="plain_utf8",
        splits=dict(train=[entries["train.txt"]], validation=[entries["validation.txt"]], test=[]))))))
    tokenizer = work / "tokenizer.json"
    expected = work / "expected.json"
    bootstrap = work / "bootstrap.lua"
    bootstrap.write_text('assert(Mimir.Tokenizer.create(128))\n'
        'assert(Mimir.Tokenizer.ensure_vocab_from_text(' + json.dumps(" ".join(vocabulary)) + '))\n'
        'assert(Mimir.Tokenizer.save(' + json.dumps(str(tokenizer)) + '))\n'
        'local ids=assert(Mimir.Tokenizer.tokenize(' + json.dumps(validation) + '))\n'
        'local result={}\nfor _,offset in ipairs({0,32,64,96,128}) do\n'
        ' local window={}\n for i=1,8 do window[i]=ids[offset+i] or 0 end\n'
        ' result[#result+1]=Mimir.Tokenizer.detokenize(window)\nend\n'
        'assert(write_json(' + json.dumps(str(expected)) + ',result))\n')
    run(["--lua", str(bootstrap), "--no-viz"])
    references = json.loads(expected.read_text())
    assert len(set(references)) == 5

    def train(name, window="all", resume=None, stride=32, success=True):
        output = work / name
        arguments = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--dataset-index", str(index),
            "--base-tokenizer", str(tokenizer), "--out-dir", str(resume or output),
            "--output-model", str(output), "--text-architecture-version", "2",
            "--epochs", "1", "--steps-per-epoch", "3", "--seq-len", "8",
            "--d-model", "8", "--layers", "0", "--heads", "2", "--mlp-hidden", "16",
            "--latent-tokens", "2", "--proj-dim", "8", "--enable-context-heads", "false",
            "--enable-conditional-encoder", "false", "--stochastic-latent", "false",
            "--text-window-mode", window, "--validate-every-steps", "1", "--validate-items", "5",
            "--autosave-every-epochs", "0", "--log-every", "1", "--no-viz", "--hw", "true"]
        if stride is not None:
            arguments += ["--validate-window-stride-tokens", str(stride)]
        if resume:
            arguments += ["--resume"]
        log = run(arguments, success)
        rows = []
        if success:
            with (output / "validation_metrics.jsonl").open() as source:
                rows = [json.loads(line) for line in source]
        return output, rows, log

    all_output, all_rows, all_log = train("all")
    _, sample_rows, sample_log = train("sample", "sample")
    _, resumed_rows, resumed_log = train("resumed", resume=all_output / "final", stride=None)
    for rows, log in [(all_rows, all_log), (sample_rows, sample_log), (resumed_rows, resumed_log)]:
        assert rows and log.count("prepare_windows") == 1, log
        for row in rows:
            assert row["source"] == "indexed_validation" and row["items"] == 5, row
            assert row["window_protocol"] == "fixed_stride_v1" and row["window_stride_tokens"] == 32
            assert row["active_tokens"] == 40
            assert [sample["token_offset"] for sample in row["samples"]] == [0, 32, 64, 96, 128]
            assert [sample["reference"] for sample in row["samples"]] == references
            assert all(sample["file"] == str(corpus / "validation.txt") for sample in row["samples"])
    assert [row["step"] for row in resumed_rows] == [4, 5, 6]
    _, _, rejected = train("bad-stride", stride=4, success=False)
    assert "--validate-window-stride-tokens doit être >= --seq-len" in rejected
    print("VAE_TEXT_VALIDATION_WINDOWS_OK single holdout, five spaced windows, cached references, all/sample parity, exact offsets on resume")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-text-validation-windows-") as directory:
        check(Path(directory))
