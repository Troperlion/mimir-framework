#!/usr/bin/env python3
"""A frozen subword tokenizer must use BPE throughout native VAEText training."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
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


def read_rows(directory, name):
    return [json.loads(line) for line in (directory / name).read_text().splitlines()]


def model_config(directory):
    return json.loads((directory / "model/architecture.json").read_text())["model_config"]


def tensors(directory):
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*")
            if path.is_file() and path.suffix not in {".json", ".txt", ".md"}}


def check(work):
    corpus = work / "corpus"
    corpus.mkdir()
    texts = {
        "a.txt": "Le chat dort dans le jardin. Le chat regarde la pluie.",
        "b.txt": "La lune éclaire la ville. Le chien court dans le jardin.",
        "validation.txt": "Le chat regarde la lune.",
    }
    entries = {}
    for name, text in texts.items():
        path = corpus / name
        path.write_text(text)
        entries[name] = dict(path=name, bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    index = corpus / "dataset.index.json"
    index.write_text(json.dumps(dict(schema="mimir.dataset_index", version=1, default_profile="plain",
        profiles=dict(plain=dict(format="plain_utf8", splits=dict(train=[entries["a.txt"], entries["b.txt"]],
        validation=[entries["validation.txt"]], test=[]))))))
    tokenizer = work / "tokenizer.json"
    expected_path = work / "expected.json"
    bootstrap = work / "bootstrap.lua"
    all_texts = "{" + ",".join(json.dumps(text, ensure_ascii=False) for text in texts.values()) + "}"
    bootstrap.write_text('assert(Mimir.Tokenizer.create(256))\n'
        f'assert(Mimir.Tokenizer.learn_bpe({all_texts}, 2))\n'
        f'assert(Mimir.Tokenizer.save({json.dumps(str(tokenizer))}))\n'
        'local result={}\n' + "\n".join(
            f'result[{json.dumps(str(corpus / name))}]=assert(Mimir.Tokenizer.tokenize_bpe({json.dumps(text, ensure_ascii=False)}))'
            for name, text in texts.items()) +
        '\nlocal validation={}\n'
        f'local ids=result[{json.dumps(str(corpus / "validation.txt"))}]\n'
        'for i=1,16 do validation[i]=ids[i] or 0 end\n'
        'result.validation_reference=Mimir.Tokenizer.detokenize(validation)\n'
        f'assert(write_json({json.dumps(str(expected_path))},result))\n')
    run(["--lua", str(bootstrap), "--no-viz"])
    expected = json.loads(expected_path.read_text())
    saved_tokenizer = json.loads(tokenizer.read_text())
    assert saved_tokenizer["bpe_enabled"] and "chat" not in saved_tokenizer["vocab"], saved_tokenizer
    unk = saved_tokenizer["vocab"]["<UNK>"]
    assert all(unk not in ids for path, ids in expected.items() if path != "validation_reference")
    cache = work / "cache"

    def train(name, mode=None, window="all", resume=None, extra=(), success=True):
        output = work / name
        arguments = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--dataset-index", str(index),
            "--dataset-profile", "plain", "--base-tokenizer", str(tokenizer),
            "--out-dir", str(resume if resume else output), "--output-model", str(output),
            "--epochs", "1", "--lr", "0.001", "--seq-len", "16", "--d-model", "8",
            "--layers", "1", "--heads", "2", "--mlp-hidden", "16", "--latent-tokens", "2", "--proj-dim", "8",
            "--enable-context-heads", "false", "--enable-conditional-encoder", "false",
            "--stochastic-latent", "true", "--text-mask-ratio", "0.15", "--kl-beta", "0.001",
            "--text-mask-warmup-steps", "0", "--posterior-warmup-steps", "0",
            "--posterior-noise-warmup-steps", "0",
            "--text-window-mode", window, "--decay-strategy", "none",
            "--text-token-cache-dir", str(cache), "--text-token-cache-block-bytes", "64",
            "--autosave-every-steps", "2", "--autosave-every-epochs", "0", "--text-window-trace", "true",
            "--validate-every-steps", "3", "--validate-items", "1", "--natural-context-windows", "false",
            "--seed", "42", "--log-every", "1", "--no-viz", "--hw", "true"]
        if mode is not None:
            arguments += ["--text-tokenization", mode]
        if resume:
            arguments += ["--resume"]
        arguments += list(extra)
        return output, run(arguments, success)

    # Populate the same cache directory with the incompatible old word IDs first.
    words, words_log = train("words", "words")
    assert any(row["input_unk_ratio"] > 0 for row in read_rows(words, "text_windows.jsonl"))
    cold, cold_log = train("cold")
    assert "text_tokenization=bpe" in cold_log and "[vae_text/tokenizer] mode=bpe" in cold_log, cold_log
    assert model_config(cold / "final")["text_tokenization"] == "bpe"
    trace = read_rows(cold, "text_windows.jsonl")
    assert all(row["text_tokenization"] == "bpe" and row["input_unk_ratio"] == 0 for row in trace), trace
    for name in ("a.txt", "b.txt"):
        path = str(corpus / name)
        actual = [token for row in trace if row["file"] == path
                  for token in row["ids"][:row["next_offset"] - row["offset"]]]
        assert actual == expected[path], (actual, expected[path])
    assert len(trace) > sum((len(text.split()) + 17) // 16 for name, text in texts.items() if name != "validation.txt")
    assert json.loads((cold / "final/tokenizer/tokenizer.json").read_text()) == saved_tokenizer
    validation = read_rows(cold, "validation_metrics.jsonl")
    assert all(row["text_tokenization"] == "bpe" and
               row["samples"][0]["reference"] == expected["validation_reference"] for row in validation), validation
    cache_lines = [line for line in cold_log.splitlines() if "[vae_text/token-cache]" in line]
    assert cache_lines and "hit=0" in cache_lines[0], cold_log

    warm, warm_log = train("warm")
    assert tensors(warm / "final") == tensors(cold / "final"), "warm BPE cache changed weights/moments"
    cache_lines = [line for line in warm_log.splitlines() if "[vae_text/token-cache]" in line]
    assert cache_lines and all("hit=1" in line and "integrity_bytes=0" in line for line in cache_lines), warm_log
    resumed, _ = train("resumed", resume=cold / "step_2")
    assert tensors(resumed / "final") == tensors(cold / "final"), "BPE mid-shard resume changed training"
    assert [row["ids"] for row in read_rows(resumed, "text_windows.jsonl")] == [row["ids"] for row in trace[2:]]

    # The sampling compatibility path must also use BPE rather than the old
    # prefetcher's word IDs; clean-input UNK metrics and validation expose it.
    sample, sample_log = train("sample", window="sample")
    assert "UNK_entrée=0.000000%" in sample_log, sample_log
    assert all(row["samples"][0]["reference"] == expected["validation_reference"]
               for row in read_rows(sample, "validation_metrics.jsonl"))

    # A checkpoint without the encoding field remains word-based, and switching
    # it to BPE cannot silently reinterpret its token cursor or training targets.
    legacy = work / "legacy"
    shutil.copytree(words / "final", legacy)
    architecture_path = legacy / "model/architecture.json"
    architecture = json.loads(architecture_path.read_text())
    architecture["model_config"].pop("text_tokenization", None)
    architecture_path.write_text(json.dumps(architecture))
    legacy_resumed, legacy_log = train("legacy-resumed", resume=legacy)
    assert model_config(legacy_resumed / "final")["text_tokenization"] == "words"
    assert "legacy words tokenization" in legacy_log, legacy_log
    _, rejected_log = train("rejected-mode", "bpe", resume=legacy, success=False)
    assert "tokenisation diffère du checkpoint" in rejected_log, rejected_log

    # Check actual inference uses the same BPE IDs as training after loading.
    infer = work / "infer.lua"
    infer.write_text('local cfg=assert(read_json(' + json.dumps(str(cold / "final/model/architecture.json")) + ')).model_config\n'
        'cfg.dtype="float32"\nassert(Mimir.Model.create("vae_text",cfg))\nassert(Mimir.Model.allocate_params())\n'
        'assert(Mimir.Serialization.load(' + json.dumps(str(cold / "final")) + ',"raw_folder",{load_tokenizer=true,load_encoder=false,load_optimizer=false,strict_mode=true}))\n'
        'local ids=Mimir.Tokenizer.tokenize_bpe("Le chat")\n'
        'for i=#ids+1,cfg.seq_len do ids[i]=0 end\n'
        'local natural=assert(Mimir.Model.forward("Le chat",false))\n'
        'local named=assert(Mimir.Model.forward({text_ids=ids},false))\n'
        'for i=1,#natural do assert(natural[i]==named[i],"prompt/train BPE mismatch") end\n'
        'print("VAE_TEXT_BPE_INFERENCE_OK")\n')
    assert "VAE_TEXT_BPE_INFERENCE_OK" in run(["--lua", str(infer), "--no-viz"])
    print("VAE_TEXT_BPE_OK subword coverage, clean UNK metrics, cache isolation/reuse, validation, exact resume, legacy safety, prompt parity")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-text-bpe-") as directory:
        check(Path(directory))
