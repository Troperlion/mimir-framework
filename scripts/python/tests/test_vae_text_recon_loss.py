#!/usr/bin/env python3
"""The VAEText launcher preserves CE aliases and rejects incompatible losses."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, DISPLAY="", OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(arguments, success=True):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), *arguments], cwd=ROOT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    assert (result.returncode == 0) == success, result.stdout
    return re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)


def tensors(directory):
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*")
            if path.is_file() and path.suffix not in {".json", ".txt", ".md"}}


def check(work):
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("le chat dort dans le jardin et le chien regarde la lune " * 4)
    (corpus / "b.txt").write_text("la pluie tombe sur la ville et le chat regarde le ciel " * 4)
    tokenizer = work / "tokenizer.json"
    bootstrap = work / "bootstrap.lua"
    bootstrap.write_text('assert(Mimir.Tokenizer.create(128))\n'
        'assert(Mimir.Tokenizer.ensure_vocab_from_text("le chat dort dans jardin et chien regarde la lune pluie tombe sur ville ciel"))\n'
        'assert(Mimir.Tokenizer.save(' + json.dumps(str(tokenizer)) + '))\n')
    run(["--lua", str(bootstrap), "--no-viz"])

    def train(name, loss=None, resume=None, success=True, immediate=True):
        output = work / name
        arguments = ["--lua", "scripts/lua/training/train_vae_texte.lua", "--", "--corpus", str(corpus),
            "--base-tokenizer", str(tokenizer), "--out-dir", str(resume or output),
            "--output-model", str(output), "--epochs", "1", "--steps-per-epoch", "1",
            "--seq-len", "16", "--d-model", "8", "--layers", "1", "--heads", "2",
            "--mlp-hidden", "16", "--latent-tokens", "2", "--proj-dim", "8",
            "--enable-context-heads", "false", "--enable-conditional-encoder", "false",
            "--stochastic-latent", "false", "--text-mask-ratio", "0.5", "--seed", "42",
            "--text-token-cache-dir", str(work / "cache"), "--validate-every-steps", "0",
            "--validate-holdout", "false", "--autosave-every-epochs", "0",
            "--log-every", "1", "--no-viz", "--hw", "true"]
        if immediate:
            arguments += ["--text-mask-warmup-steps", "0", "--posterior-warmup-steps", "0",
                          "--posterior-noise-warmup-steps", "0"]
        if loss is not None:
            arguments += ["--recon-loss", loss]
        if resume:
            arguments += ["--resume"]
        return output, run(arguments, success)

    reference, reference_log = train("ce", "ce")
    reference_tensors = tensors(reference / "final")
    assert reference_tensors
    immediate_config = json.loads((reference / "final/model/architecture.json").read_text())["model_config"]
    assert all(immediate_config[key] == 0 for key in
               ["text_mask_warmup_steps", "posterior_warmup_steps", "posterior_noise_warmup_steps"])
    assert re.search(r"tokens_masqués=([1-9][0-9]*\.)", reference_log), reference_log
    for index, alias in enumerate([None, "cross_entropy", "cross-entropy", "xent", " CE ", "Cross_Entropy"]):
        output, log = train("alias-" + str(index), alias)
        architecture = json.loads((output / "final/model/architecture.json").read_text())
        assert architecture["model_config"]["recon_loss"] == "ce", architecture["model_config"]
        assert tensors(output / "final") == reference_tensors, "CE alias changed training: " + str(alias)
        assert "recon_loss=ce" in log

    # New runs learn the deterministic autoencoder before introducing noise,
    # and an implicit resume must retain the saved schedules.
    scheduled, scheduled_log = train("scheduled", "ce", immediate=False)
    scheduled_config = json.loads((scheduled / "final/model/architecture.json").read_text())["model_config"]
    schedules = dict(text_mask_warmup_steps=1000, posterior_warmup_steps=3000,
                     posterior_noise_warmup_steps=1000)
    assert all(scheduled_config[key] == value for key, value in schedules.items()), scheduled_config
    assert "posterior_noise_warmup_steps=1000" in scheduled_log
    resumed, _ = train("scheduled-resume", resume=scheduled / "final", immediate=False)
    resumed_config = json.loads((resumed / "final/model/architecture.json").read_text())["model_config"]
    assert all(resumed_config[key] == value for key, value in schedules.items()), resumed_config

    older_schedule = work / "older-schedule"
    shutil.copytree(scheduled / "final", older_schedule)
    older_architecture_path = older_schedule / "model/architecture.json"
    older_architecture = json.loads(older_architecture_path.read_text())
    older_architecture["model_config"].pop("posterior_noise_warmup_steps")
    older_architecture_path.write_text(json.dumps(older_architecture))
    older_resumed, _ = train("older-schedule-resume", resume=older_schedule, immediate=False)
    older_resumed_config = json.loads((older_resumed / "final/model/architecture.json").read_text())["model_config"]
    # Older checkpoints may keep the optional field absent when serialized;
    # the native compatibility default remains a zero-step noise ramp.
    assert older_resumed_config.get("posterior_noise_warmup_steps", 0) == 0, older_resumed_config

    for loss in ["bce", "mse", "mae", "invalid"]:
        output, log = train("rejected-" + loss, loss, success=False)
        assert "--recon-loss exige ce" in log, log
        assert "Model créé (registry)" not in log, log
        assert not output.exists(), "Invalid loss allocated output files"

    # A malformed old checkpoint must not silently replace its objective during
    # strict resume, even if CE is explicitly requested on the command line.
    legacy = work / "old-bce"
    shutil.copytree(reference / "final", legacy)
    architecture_path = legacy / "model/architecture.json"
    architecture = json.loads(architecture_path.read_text())
    architecture["model_config"]["recon_loss"] = "bce"
    architecture_path.write_text(json.dumps(architecture))
    for index, loss in enumerate([None, "ce"]):
        output, log = train("rejected-resume-" + str(index), loss, legacy, success=False)
        assert "checkpoint VAEText utilise une perte incompatible" in log, log
        assert not output.exists()

    help_log = run(["--lua", "scripts/lua/tools/inspect_architectures.lua", "--", "--recon-losses", "--no-viz"])
    assert "cross_entropy" in help_log and "xent" in help_log and "VAEText" in help_log, help_log
    print("VAE_TEXT_RECON_LOSS_OK CE aliases preserve training, masking active, invalid losses fail before allocation, BCE resume rejected, CLI listing includes CE")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-vae-text-recon-") as directory:
        check(Path(directory))
