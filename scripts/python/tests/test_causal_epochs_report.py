#!/usr/bin/env python3
"""Exercise causal epochs/resume and rich HTML reports through the real launcher."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1", MIMIR_RUNTIME_AUTOTUNE="0")


def run(args, expect=True):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), *args], cwd=ROOT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if (result.returncode == 0) != expect:
        raise AssertionError(result.stdout)
    return result.stdout


def metadata(directory):
    return json.loads((directory / "model/training.json").read_text())


def tensors(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    # Compare actual binary tensor files, not timestamps or optimizer schedule metadata.
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file() and path.suffix not in {".json", ".txt", ".md"}}


def check(work):
    corpus = work / "corpus.txt"
    corpus.write_text("alpha beta gamma delta epsilon alpha beta gamma delta epsilon\n")
    def train(directory, epochs, resume=None, steps=2, expect=True, warmup=5):
        args = ["--lua", "scripts/lua/training/train_causal_lm.lua", "--", "--corpus", str(corpus),
                "--tokenizer", str(directory / "tokenizer.json"), "--checkpoint-dir", str(directory),
                "--bpe-merges", "20", "--vocab-size", "256", "--seq-len", "8", "--d-model", "8",
                "--layers", "1", "--heads", "2", "--kv-heads", "1", "--mlp-hidden", "16",
                "--optimizer", "adamw", "--lr", "0.0001", "--seed", "1337", "--log-every", "1",
                "--save-every", "1", "--no-viz", "--override", "training.validate_every_steps=0",
                "--epoch" if epochs == 2 else "--epochs", str(epochs)]
        if warmup is not None:
            args.extend(["--warmup-steps", str(warmup)])
        if steps is not None:
            args.extend(["--steps", str(steps)])
        if resume:
            args.extend(["--resume-from", str(resume)])
        return run(args, expect)

    continuous, phased, resumed = [work / name for name in ("continuous", "phased", "resumed")]
    log = train(continuous, 3)
    train(phased, 2)
    assert not list(continuous.glob("step-*")), "unexpected per-step checkpoint"
    partial = continuous / "epoch_0002"
    assert metadata(partial)["step"] == 4
    resumed_log = train(resumed, 3, partial, steps=None)
    final = metadata(resumed / "final")
    assert final["step"] == 6 and final["total_steps"] == metadata(partial)["total_steps"]
    assert final["warmup_steps"] == 5 and metadata(partial)["warmup_steps"] == 5
    lr_pattern = re.compile(r"epoch=\d+/\d+ batch=\d+/\d+ step=(\d+).*? lr=([\d.eE+-]+)")
    learning_rates = {int(step): float(lr) for step, lr in lr_pattern.findall(log)}
    assert len(learning_rates) == 6, log
    for step in range(1, 6):
        assert abs(learning_rates[step] - 0.0001 * step / 5) < 1e-10, learning_rates
    assert dict((int(step), float(lr)) for step, lr in lr_pattern.findall(resumed_log)) == {
        step: learning_rates[step] for step in (5, 6)}, "resume restarted warmup"
    assert final["loop"]["completed_epochs"] == 3
    assert final["loop"]["steps_per_epoch"] == 2
    assert final["loop"]["loop"]["epoch"] == 3 and final["loop"]["loop"]["batch"] == 2
    assert (resumed / "epoch_0003/model/architecture.json").is_file()
    assert tensors(continuous / "final") == tensors(resumed / "final"), "resume changed trained tensor values"
    assert tensors(continuous / "final"), "no trained tensors compared"
    # Extending a completed run retains its original optimizer schedule. It is
    # intentionally distinct from a run originally scheduled for three epochs.
    extended = work / "extended"
    train(extended, 3, phased / "final", steps=None)
    assert metadata(extended / "final")["total_steps"] == metadata(phased / "final")["total_steps"]
    assert metadata(extended / "final")["loop"]["completed_epochs"] == 3
    failure = train(work / "invalid-resume", 3, partial, steps=3, expect=False)
    assert "epoch" in failure.lower(), failure

    disabled = work / "warmup-disabled"
    disabled_log = train(disabled, 1, warmup=0)
    assert metadata(disabled / "final")["warmup_steps"] == 0
    assert abs(float(lr_pattern.findall(disabled_log)[0][1]) - 0.0001) < 1e-10
    assert tensors(continuous / "epoch_0001") != tensors(disabled / "final"), "warmup did not affect actual weight updates"
    preserved = work / "warmup-disabled-resumed"
    train(preserved, 2, disabled / "final", warmup=None)
    assert metadata(preserved / "final")["warmup_steps"] == 0, "resume injected an automatic warmup"
    decayed = work / "warmup-then-decay"
    decay_log = train(decayed, 3, warmup=2)
    decay_lrs = [float(lr) for _, lr in lr_pattern.findall(decay_log)]
    assert abs(decay_lrs[0] - 0.00005) < 1e-10
    assert abs(decay_lrs[1] - 0.0001) < 1e-10
    assert all(a > b for a, b in zip(decay_lrs[2:], decay_lrs[3:])), "cosine decay did not follow warmup"
    automatic = work / "warmup-automatic"
    train(automatic, 3, warmup=None)
    assert metadata(automatic / "final")["warmup_steps"] == 1

    metrics = work / "metrics.csv"
    pattern = re.compile(r"epoch=(\d+)/(\d+) batch=(\d+)/(\d+) step=(\d+) loss=([\d.eE+-]+)")
    rows = [match.groups() for match in pattern.finditer(log)]
    assert len(rows) == 6, log
    with metrics.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "total_epochs", "batch", "total_batches", "step", "loss"])
        writer.writerows(rows)
    report = work / "report.html"
    run(["--lua", "scripts/lua/tools/show-graph.lua", "--", "--csv", str(metrics), "--checkpoint",
         str(resumed / "final"), "--model", "causal_lm", "--out", str(report),
         "--out-text", str(work / "report.md"), "--strict-context", "--no-interactive"])
    html = report.read_text()
    data = re.search(r'<script type="application/json" id="model-debug-data">(.*?)</script>', html, re.S)
    assert data, "HTML report did not embed the DebugJSON"
    debug = json.loads(data.group(1))
    assert debug["format"] == "mimir_debug_dump"
    assert debug["model_config"]["training_state"]["global_step"] == 6
    assert {view["key"] for view in debug["visualizations_3d"]} == {
        "structural", "correlations", "neurons", "live_weights", "organic", "heatspots"}
    assert "<canvas" in debug["visualization_html_template"]
    assert all(view["document"]["model"]["optimizer_step"] == 6 for view in debug["visualizations_3d"])
    corr = next(view for view in debug["visualizations_3d"] if view["key"] == "correlations")
    assert not corr["document"]["correlations"]["ready"], "report fabricated historical correlations"
    assert (work / "report.md").is_file()
    hostile = '</script><script>window.injectedReport=true</script>'
    debug["model"]["name"] = hostile
    snapshot = work / "hostile.debug.json"
    snapshot.write_text(json.dumps(debug))
    escaped = work / "escaped.html"
    run(["--lua", "scripts/lua/tools/show-graph.lua", "--", "--csv", str(metrics), "--debug-json", str(snapshot),
         "--out", str(escaped), "--strict-context", "--no-interactive"])
    assert hostile not in escaped.read_text(), "DebugJSON escaped its HTML data container"
    print(f"CAUSAL_EPOCHS_REPORT_OK epochs=3 resumed_step=6 binary_tensors=identical views=6 report={report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        check(args.output_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="mimir-causal-epochs-report-") as directory:
            check(Path(directory))
