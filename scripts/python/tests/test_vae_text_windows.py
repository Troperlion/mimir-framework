#!/usr/bin/env python3
"""Native VAEText consumes every cached window and resumes the next token exactly."""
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


def tensors(directory):
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*")
            if path.is_file() and path.suffix not in {".json", ".txt", ".md"}}


def rows(directory):
    return [json.loads(line) for line in (directory / "text_windows.jsonl").read_text().splitlines()]


def config(directory):
    return json.loads((directory / "model/architecture.json").read_text())["model_config"]


def check(work):
    corpus = work / "corpus"
    corpus.mkdir()
    text_a = " ".join(["le chat dort sous la pluie", "le chien court dans le jardin"] * 3)
    text_b = " ".join(["le soleil brille sur la ville", "la lune éclaire le ciel"] * 2)
    texts = {"a.txt": text_a, "b.txt": text_b, "validation.txt": "la pluie tombe sur le jardin"}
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
    bootstrap.write_text('assert(Mimir.Tokenizer.create(128))\n'
        f'assert(Mimir.Tokenizer.ensure_vocab_from_text({json.dumps(" ".join(texts.values()), ensure_ascii=False)}))\n'
        f'assert(Mimir.Tokenizer.save({json.dumps(str(tokenizer))}))\n'
        'local result={}\n' + "\n".join(
            f'result[{json.dumps(str(corpus / name))}]=assert(Mimir.Tokenizer.tokenize({json.dumps(text, ensure_ascii=False)}))'
            for name, text in texts.items()) +
        f'\nassert(write_json({json.dumps(str(expected_path))},result))\n')
    run(["--lua", str(bootstrap), "--no-viz"])
    expected = json.loads(expected_path.read_text())
    cache = work / "cache"

    def train(name, resume=None, budget=0, epochs=1, extra=(), success=True):
        output = work / name
        arguments = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--dataset-index", str(index),
            "--dataset-profile", "plain", "--base-tokenizer", str(tokenizer),
            "--out-dir", str(resume if resume else output), "--output-model", str(output),
            "--epochs", str(epochs), "--lr", "0.001", "--seq-len", "8", "--d-model", "8",
            "--layers", "1", "--heads", "2", "--mlp-hidden", "16", "--latent-tokens", "2", "--proj-dim", "8",
            "--enable-context-heads", "false", "--enable-conditional-encoder", "false",
            "--stochastic-latent", "true", "--text-mask-ratio", "0.15", "--kl-beta", "0.001",
            "--text-mask-warmup-steps", "0", "--posterior-warmup-steps", "0",
            "--posterior-noise-warmup-steps", "0",
            "--text-window-mode", "all", "--steps-per-epoch", str(budget), "--decay-strategy", "none",
            "--text-token-cache-dir", str(cache), "--text-token-cache-block-bytes", "64",
            "--autosave-every-steps", "2", "--autosave-every-epochs", "0", "--text-window-trace", "true",
            "--validate-every-steps", "3", "--validate-items", "1", "--seed", "42", "--log-every", "1",
            "--no-viz", "--hw", "true"]
        if resume:
            arguments += ["--resume"]
        arguments += list(extra)
        log = run(arguments, success)
        return output, log

    full, log = train("full")
    trace = rows(full)
    expected_count = sum((len(ids) + 7) // 8 for path, ids in expected.items() if not path.endswith("validation.txt"))
    assert len(trace) == expected_count and expected_count > 4, (trace, expected)
    for path, ids in expected.items():
        if path.endswith("validation.txt"):
            assert all(row["file"] != path for row in trace)
            continue
        selected = [row for row in trace if row["file"] == path]
        assert [row["offset"] for row in selected] == list(range(0, len(ids), 8)), selected
        actual = [token for row in selected for token in row["ids"][:row["next_offset"] - row["offset"]]]
        assert actual == ids, (actual, ids)
        assert all(token == 0 for token in selected[-1]["ids"][len(ids) % 8:]) if len(ids) % 8 else True
    state = config(full / "final")["training_state"]
    assert state["completed_epochs"] == 1 and state["text_windows"]["data_pass"] == 1
    assert state["text_windows"]["token_offset"] == 0
    warm, warm_log = train("warm")
    assert tensors(full / "final") == tensors(warm / "final"), "warm token cache changed training"
    cache_lines = [line for line in warm_log.splitlines() if "[vae_text/token-cache]" in line]
    assert cache_lines and all("integrity_bytes=0" in line and "hit=1" in line for line in cache_lines), warm_log

    original_files = {str(path.relative_to(full)): path.read_bytes()
                      for path in full.rglob("*") if path.is_file()}
    resumed, resumed_log = train("resumed", resume=full / "step_2")
    assert {str(path.relative_to(full)): path.read_bytes()
            for path in full.rglob("*") if path.is_file()} == original_files, \
        "resume output overwrote the source checkpoint or its training reports"
    assert [row["ids"] for row in rows(resumed)] == [row["ids"] for row in trace[2:]], resumed_log
    assert tensors(full / "final") == tensors(resumed / "final"), "mid-shard resume changed stochastic weights/moments"
    assert config(resumed / "final")["training_state"]["completed_epochs"] == 1

    bounded, bounded_log = train("bounded", budget=2, epochs=2)
    bounded_rows = rows(bounded)
    assert [row["ids"] for row in bounded_rows] == [row["ids"] for row in trace[:4]], bounded_log
    assert config(bounded / "final")["training_state"]["completed_epochs"] == 2
    assert config(bounded / "final")["training_state"]["text_windows"]["token_offset"] > 0

    # Training-source validation must not deadlock with an active cache reader.
    manifest = json.loads(index.read_text())
    manifest["profiles"]["plain"]["splits"]["validation"] = []
    index.write_text(json.dumps(manifest))
    _, shared_log = train("shared-validation", budget=2, extra=("--validate-holdout", "false", "--validate-every-steps", "1"))
    assert "[vae_text/validation] step=1" in shared_log

    # Same-size source edits must not be silently accepted by a warm cache.
    path = corpus / "a.txt"
    path.write_bytes(path.read_bytes().replace(b"chat", b"plui", 1))
    _, corrupt_log = train("corrupt", success=False)
    assert "SHA-256 mismatch" in corrupt_log, corrupt_log
    print("VAE_TEXT_WINDOWS_OK complete coverage, no split leakage, bounded epochs, warm cache, exact stochastic mid-shard resume")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-text-windows-") as directory:
        check(Path(directory))
