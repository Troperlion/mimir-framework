#!/usr/bin/env python3
"""Real-launcher corpus routing, held-out diversity and checkpoint migration."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def tensors(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*.bin")}


def check(work):
    splits = dict(train=[], validation=[], test=[])
    for split, count in [("train", 4), ("validation", 3)]:
        for shard in range(count):
            path = work / f"{split}-{shard}.txt"
            path.write_text((f"alpha beta gamma delta alphabet {shard} {split} " * 160) + "\n")
            splits[split].append(dict(path=path.name, bytes=path.stat().st_size,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    index = work / "dataset.index.json"
    index.write_text(json.dumps(dict(schema="mimir.dataset_index", version=1, default_profile="plain",
        profiles=dict(plain=dict(format="plain_utf8", splits=splits)))))

    def train(name, epochs, source=None, sampling=None, validation=None, accumulation=1):
        output = work / name
        args = [str(ROOT / "run_mimir.sh"), "--lua", "scripts/lua/training/train_causal_lm.lua", "--",
                "--corpus", str(index), "--checkpoint-dir", str(output), "--tokenizer", str(output / "tokenizer.json"),
                "--gradient-accumulation-steps", str(accumulation), "--steps", "4", "--epochs", str(epochs), "--seq-len", "8", "--d-model", "8",
                "--layers", "1", "--heads", "2", "--kv-heads", "1", "--mlp-hidden", "16", "--latent-dim", "4",
                "--reflection-steps", "0", "--bpe-merges", "1", "--dataset-block-bytes", "1024",
                "--dataset-steps-per-block", "1", "--optimizer", "adamw", "--lr", "0.001",
                "--weight-decay", "0", "--warmup-steps", "0", "--seed", "17", "--no-viz", "--no-rl",
                "--validation-probes", "", "--validation-preview-items", "0",
                "--validate-every-steps", "4", "--validate-items", "8", "--override", "training.decay_strategy=none"]
        if source:
            args += ["--resume-from", str(source)]
        else:
            args += ["--vocab-size", "256"]
        if sampling:
            args += ["--dataset-sampling", sampling]
        if validation:
            args += ["--validation-sampling", validation]
        run = subprocess.run(args, cwd=ROOT, env=ENV, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=120)
        assert run.returncode == 0, run.stdout
        config = json.loads((output / "final/model/architecture.json").read_text())["model_config"]
        return output, config

    full, expected = train("full", 3)
    assert expected["dataset_sampling"] == "stratified"
    assert expected["dataset_stream"]["sampler_version"] == 2
    assert expected["validation_samples"] == 8
    cursors = expected["validation_sample_cursors"]
    assert len({row["file"] for row in cursors}) == 3
    assert len({(row["file"], row["offset"]) for row in cursors}) == 8
    resumed, restored = train("resumed", 3, full / "epoch_0001")
    assert restored["validation_sample_cursors"] == cursors
    assert restored["dataset_stream"] == expected["dataset_stream"]
    assert tensors(resumed / "final") == tensors(full / "final")
    legacy, old = train("legacy", 1, sampling="sequential", validation="prefix")
    assert old["validation_samples"] == 1
    before = tensors(legacy / "final")
    migrated, new = train("migrated", 2, legacy / "final", "stratified", "stratified")
    assert new["validation_samples"] == 8
    assert new["dataset_stream"]["sampler_version"] == 2
    assert new["dataset_sampling_transition"] == dict(from_version=1, to_version=2, global_step=4)
    state = json.loads((migrated / "final/model/training.json").read_text())
    assert state["step"] == 8 and state["total_steps"] == 4
    assert tensors(legacy / "final") == before
    reports = [json.loads(row) for row in (migrated / "validation_metrics.jsonl").read_text().splitlines()]
    assert reports[-1]["items"] == 8 and reports[-1]["sampling"] == "stratified"
    accumulated, accumulated_config = train("accumulated", 3, accumulation=4)
    accumulated_resume, accumulated_restored = train("accumulated-resume", 3,
        accumulated / "epoch_0001", accumulation=4)
    assert tensors(accumulated / "final") == tensors(accumulated_resume / "final")
    assert accumulated_restored["training_state"]["gradient_accumulation_steps"] == 4
    changed, changed_config = train("accumulation-transition", 3, full / "epoch_0001", accumulation=4)
    transition = changed_config["training_state"]["gradient_accumulation_transition"]
    assert transition == {"from": 1, "to": 4, "step": 4}
    print("CAUSAL_ACCUMULATION_CLI_OK AdamW_exact_resume explicit_transition")
    print("CAUSAL_CORPUS_COVERAGE_CLI_OK diverse_heldout exact_resume explicit_migration source_preserved")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-causal-coverage-") as temporary:
        check(Path(temporary))
