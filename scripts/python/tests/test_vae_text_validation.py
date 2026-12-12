#!/usr/bin/env python3
"""Validate the real VAEText launcher: file holdout, reward isolation and resume scheduler."""
import json
import hashlib
import os
import re
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1", MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(args):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), *args], cwd=ROOT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert result.returncode == 0, result.stdout
    return result.stdout


def model_config(directory):
    return json.loads((directory / "model/architecture.json").read_text())["model_config"]


def binary_tensors(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*")
            if p.is_file() and p.suffix not in {".json", ".txt", ".md"}}


def check(work):
    dataset = work / "dataset"
    dataset.mkdir()
    for i, text in enumerate(["a b c d a b c", "b c d a b c d", "c d a b c d a", "d a b c d a b"]):
        (dataset / f"context-{i}.txt").write_text(text)
    tokenizer = work / "base.json"
    bootstrap = work / "tokenizer.lua"
    bootstrap.write_text('assert(Mimir.Tokenizer.create(128))\n'
                         'assert(Mimir.Tokenizer.ensure_vocab_from_text("a b c d"))\n'
                         f'assert(Mimir.Tokenizer.save({json.dumps(str(tokenizer))}))\n')
    run(["--lua", str(bootstrap), "--no-viz"])

    def train(name, resume=None, weighted=False, warmup=None, validation=1, extra=(), implicit_dataset=False):
        directory = work / name
        args = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--dataset-root", str(dataset),
                "--out-dir", str(resume if resume else directory), "--output-model", str(directory),
                "--base-tokenizer", str(tokenizer), "--text-window-mode", "sample", "--epochs", "1" if resume else "2", "--lr", "0.001",
                "--seq-len", "8", "--d-model", "8", "--layers", "1", "--heads", "2", "--mlp-hidden", "16",
                "--latent-tokens", "2", "--proj-dim", "8", "--enable-context-heads", "false",
                "--enable-conditional-encoder", "false", "--stochastic-latent", "false", "--text-mask-ratio", "0.15",
                "--validate-every-steps", str(validation), "--validate-items", "1", "--validate-holdout-items", "1",
                "--seed", "42", "--log-every", "1", "--no-viz", "--cpu-only"]
        if resume:
            args += ["--resume"]
        if weighted:
            args += ["--validation-reward-correct", "2", "--validation-penalty-incorrect", "3",
                     "--validation-penalty-repetition", "4", "--validation-penalty-empty", "5"]
        if warmup is not None:
            args += ["--warmup-steps", str(warmup)]
        if implicit_dataset:
            index = args.index("--dataset-root")
            del args[index:index + 2]
        args += list(extra)
        log = run(args)
        rows = []
        if validation:
            rows = [json.loads(line) for line in (directory / "validation_metrics.jsonl").read_text().splitlines()]
        return directory, rows, log

    original, rows, log = train("original")
    assert len(rows) == 6 and [row["step"] for row in rows] == list(range(1, 7)), log
    assert all(row["source"] == "file_holdout" and row["evaluation_only"] for row in rows)
    assert all(row["items"] == 1 and row["active_tokens"] > 0 and "content_ce" in row for row in rows)
    cfg = model_config(original / "final")
    assert set(cfg["vae_text_training_files"]).isdisjoint(cfg["vae_text_validation_files"])
    assert len(cfg["vae_text_training_files"]) == 3 and len(cfg["vae_text_validation_files"]) == 1
    saved = json.loads((original / "final/model/training.json").read_text())
    assert saved["step"] == 6 and saved["warmup_steps"] == 1 and saved["total_steps"] == 6
    altered, altered_rows, _ = train("different-reward", weighted=True)
    assert binary_tensors(original / "final") == binary_tensors(altered / "final"), "validation reward changed weights"
    assert altered_rows[0]["samples"][0]["reward_assessment"]["weights"] == dict(correct=2, incorrect=3, repetition=4, empty=5)
    resumed, resumed_rows, _ = train("resumed", resume=original, warmup=99)
    resumed_state = json.loads((resumed / "final/model/training.json").read_text())
    assert resumed_state["step"] == 9 and resumed_state["warmup_steps"] == 1 and resumed_state["total_steps"] == 6
    assert [row["step"] for row in resumed_rows] == [7, 8, 9]
    assert model_config(resumed / "final")["vae_text_validation_files"] == cfg["vae_text_validation_files"]
    explicit, _, explicit_log = train("explicit-warmup", warmup=3)
    assert json.loads((explicit / "final/model/training.json").read_text())["warmup_steps"] == 3
    plain_log = re.sub(r"\x1b\[[0-9;]*m", "", explicit_log)
    learning_rates = [float(value) for value in re.findall(r"\[vae_text\] step=\d+[^\n]* lr=([\d.eE+-]+)", plain_log)]
    assert len(learning_rates) == 6, explicit_log
    assert abs(learning_rates[0] - 0.001 / 3) < 1e-10
    assert abs(learning_rates[2] - 0.001) < 1e-10
    disabled, _, _ = train("disabled", warmup=0, validation=0)
    assert json.loads((disabled / "final/model/training.json").read_text())["warmup_steps"] == 0
    # Real indexed profiles: train/validation/test are separate source files.
    indexed = work / "indexed"
    indexed.mkdir()
    def entry(name, text):
        path = indexed / name
        path.write_text(text)
        return dict(path=name, bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    a = entry("a.txt", "a b c d a b c")
    b = entry("b.txt", "b c d a b c d")
    heldout = entry("heldout.txt", "c d a b c d a")
    testing = entry("test.txt", "d a b c d a b")
    manifest = dict(schema="mimir.dataset_index", version=1, default_profile="pretraining", profiles={
        "pretraining": dict(format="plain_utf8", splits=dict(train=[a,b], validation=[heldout], test=[testing])),
        "dialogues": dict(format="causal_dialogue_v1", splits=dict(train=[b], validation=[heldout], test=[testing]))})
    index_path = indexed / "dataset.index.json"
    index_path.write_text(json.dumps(manifest))
    selected, selected_rows, _ = train("indexed-profile", extra=("--dataset-index", str(index_path), "--dataset-profile", "dialogues"))
    selected_cfg = model_config(selected / "final")
    assert selected_cfg["dataset_profile"] == "dialogues" and selected_cfg["dataset_index_identity"]
    assert selected_cfg["vae_text_training_files"] == [str(indexed / "b.txt")]
    assert selected_cfg["vae_text_validation_files"] == [str(indexed / "heldout.txt")]
    assert len(selected_rows) == 2 and all(row["source"] == "indexed_validation" for row in selected_rows)
    inherited, inherited_rows, _ = train("indexed-resumed", resume=selected, implicit_dataset=True)
    assert model_config(inherited / "final")["dataset_profile"] == "dialogues"
    assert [row["step"] for row in inherited_rows] == [3]
    default, default_rows, _ = train("indexed-default", extra=("--corpus", str(indexed)))
    assert model_config(default / "final")["dataset_profile"] == "pretraining"
    assert len(default_rows) == 4 and all(row["source"] == "indexed_validation" for row in default_rows)
    single, _, _ = train("single-corpus", validation=0, extra=("--corpus", str(indexed / "a.txt")))
    assert model_config(single / "final")["vae_text_training_files"] == [str(indexed / "a.txt")]

    # Actual launcher: annotated correlation refinement + policy reward + logits export.
    probes_path = work / "correlations.json"
    probes_path.write_text(json.dumps(dict(
        train=[dict(kind="concept",anchor="a b c",positive="a b d",negative="d c b"),
               dict(kind="theme",anchor="b c a",positive="c a b",negative="d d a")],
        validation=[dict(kind="concept",anchor="a c d",positive="a d c",negative="b b d"),
                    dict(kind="theme",anchor="c c a",positive="c c b",negative="d a d")]
    )))
    refined, refined_rows, refined_log = train("correlation-refined", extra=(
        "--correlation-probes",str(probes_path),"--reinforce-weight","0.05"))
    assert all(row["correlation"]["evaluation_only"] for row in refined_rows)
    assert all(len(row["correlation"]["samples"])==2 for row in refined_rows)
    assert all({sample["kind"] for sample in row["correlation"]["samples"]}=={"concept","theme"} for row in refined_rows)
    assert binary_tensors(original / "final") != binary_tensors(refined / "final"), "refinement did not update weights"
    logits_path = work / "prompt-logits.json"
    inference_log=run(["--lua","scripts/lua/inferences/vae_text_logits.lua","--", "--checkpoint",str(refined),
                      "--prompt","a b c","--out",str(logits_path),"--no-viz"])
    exported=json.loads(logits_path.read_text())
    assert exported["layout"]=="position_major" and exported["task"]=="reconstruction"
    assert len(exported["logits"])==exported["seq_len"]*exported["vocab_size"]
    assert "VAE_TEXT_LOGITS_OK" in inference_log
    print("VAE_TEXT_REFINEMENT_OK train/validation concept/theme, policy reward, checkpoint natural prompt logits")

    def rejected(extra, message):
        args = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--base-tokenizer", str(tokenizer),
                "--no-viz", "--cpu-only", *extra]
        result = subprocess.run([str(ROOT / "run_mimir.sh"), *args], cwd=ROOT, env=ENV,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        assert result.returncode != 0 and message in result.stdout, result.stdout
    overlap_path=work / "overlap.json"
    overlap_probe=dict(kind="concept",anchor="a b c",positive="a b d",negative="d c b")
    overlap_path.write_text(json.dumps(dict(train=[overlap_probe],validation=[overlap_probe])))
    rejected(["--correlation-probes",str(overlap_path)], "correlation train/validation texts overlap")
    rejected(["--dataset-index", str(index_path), "--dataset-profile", "missing"], "Profil dataset inconnu")
    rejected(["--dataset-index", str(index_path), "--dataset-split", "test"], "uniquement le split train")
    rejected(["--resume", "--out-dir", str(selected), "--dataset-profile", "pretraining"], "profil diffère")
    manifest["profiles"]["dialogues"]["description"] = "changed after checkpoint"
    index_path.write_text(json.dumps(manifest))
    rejected(["--resume", "--out-dir", str(selected), "--epochs", "1"], "dataset index changed")
    print("VAE_TEXT_DATASET_OK indexed profiles/splits, single corpus, inherited resume, rejected drift")
    print("VAE_TEXT_VALIDATION_OK file holdout, content/reconstruction metrics, reward-isolated weights, automatic warmup and preserved scheduler")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-vae-text-validation-") as folder:
        check(Path(folder))
