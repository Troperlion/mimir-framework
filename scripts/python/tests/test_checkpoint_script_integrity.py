#!/usr/bin/env python3
"""Exercise real checkpoint-producing scripts on isolated CPU fixtures."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_TEST_BINARY", str(ROOT / "bin/mimir")))
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1", MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(script, *args, failure=None):
    result = subprocess.run([str(BINARY), "--lua", str(script), "--", *map(str, args)],
                            cwd=ROOT, env=ENV, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    if failure is not None:
        assert result.returncode != 0 and failure in result.stdout, result.stdout[-16000:]
    elif result.returncode:
        raise AssertionError(result.stdout[-16000:])
    return result.stdout


def picture(path, width=32, height=32):
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + bytes((80, 100, 150)) * width * height)


def digest_tree(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def header(path):
    with path.open("rb") as source:
        size, = struct.unpack("<Q", source.read(8))
        return json.loads(source.read(size))


with tempfile.TemporaryDirectory(prefix="mimir-checkpoint-scripts-") as temporary:
    work = Path(temporary)
    data = work / "data"
    data.mkdir()
    picture(data / "sample.ppm")
    (data / "sample.txt").write_text("violet heron beside emerald river", encoding="utf-8")
    vae = ROOT / "scripts/lua/training/train_vae_conv.lua"
    common = ["--dataset-root", data, "--epochs", "1", "--image-w", "32", "--image-h", "32",
              "--base-channels", "2", "--latent-c", "2", "--resnet", "false", "--attention", "false",
              "--enc-norm", "none", "--dec-norm", "none", "--seq-len", "128", "--text-d-model", "4",
              "--proj-dim", "4", "--stochastic-latent", "false", "--max-items", "1",
              "--validate-every-steps", "0", "--validate-items", "0", "--autosave-every-epochs", "0",
              "--base-tokenizer", work / "absent-base.json", "--seed", "41", "--log-every", "1",
              "--cpu-only", "--no-viz"]
    output = work / "conditioned"
    run(vae, *common, "--out-dir", output, "--text-cond", "true", "--resume", "false")
    final = output / "final"
    manifest = json.loads((final / "manifest.json").read_text())
    tokenizer = json.loads((final / "tokenizer/tokenizer.json").read_text())
    assert manifest["components"]["tokenizer"] is True
    state = json.loads((final / "model/training.json").read_text())
    assert state["step"] == 1
    safe = header(output / "model.safetensors")
    assert "tokenizer/json" in safe
    components = json.loads(safe["__metadata__"]["components"])
    assert components["tokenizer"] is True
    if manifest["components"]["encoder"]:
        assert components["encoder"] is True and "encoder/json" in safe

    # The resumed graph must use the exact checkpoint IDs and BPE rules even
    # when a conflicting external base tokenizer is supplied.
    conflict = work / "conflict.lua"
    conflict_base = work / "conflicting-base.json"
    conflict.write_text("assert(Mimir.Tokenizer.create(1024))\n"
                        "assert(Mimir.Tokenizer.ensure_vocab_from_text('unrelated external vocabulary'))\n"
                        f"assert(Mimir.Tokenizer.save({json.dumps(str(conflict_base))}))\n")
    run(conflict)
    resumed_log = run(vae, *common, "--out-dir", output, "--text-cond", "true", "--resume", "true",
                      "--base-tokenizer", conflict_base)
    resumed = json.loads((final / "model/training.json").read_text())
    assert resumed["step"] == 2
    assert json.loads((final / "tokenizer/tokenizer.json").read_text()) == tokenizer
    assert "Base tokenizer chargé" not in resumed_log

    # Published candidates coexist with interrupted transactions and corrupt
    # later manifests. Selection must retain the last complete publication.
    candidates = work / "resolver"
    published = candidates / "epoch_0001"
    shutil.copytree(final, published)
    for name in ("epoch_9999.writing-123-0", "step_9999.previous-123-0", "epoch_9999_notes"):
        target = candidates / name
        (target / "model").mkdir(parents=True)
        shutil.copy2(final / "model/architecture.json", target / "model/architecture.json")
        shutil.copy2(final / "model/training.json", target / "model/training.json")
    corrupt = candidates / "epoch_0002"
    shutil.copytree(final, corrupt)
    (corrupt / "manifest.json").write_text("{interrupted")
    resolver = work / "resolver.lua"
    resolver.write_text('local C=dofile(ROOTWORK.."/scripts/lua/modules/checkpoint_resume.lua")\n'
                        f'assert(C.resolve_dir({json.dumps(str(candidates))})=={json.dumps(str(published))})\n'
                        f'assert(C.resolve_dir({json.dumps(str(candidates / "epoch_9999.writing-123-0"))})==nil)\n')
    run(resolver)

    # Historical exports lacking a tokenizer fail explicitly; never recover
    # an arbitrary run/base tokenizer with unverified embedding IDs.
    incomplete = work / "incomplete"
    shutil.copytree(final, incomplete)
    (incomplete / "tokenizer/tokenizer.json").unlink()
    old_manifest = json.loads((incomplete / "manifest.json").read_text())
    old_manifest["components"]["tokenizer"] = False
    (incomplete / "manifest.json").write_text(json.dumps(old_manifest))
    before = digest_tree(incomplete)
    run(vae, *common, "--out-dir", incomplete, "--output-model", work / "must-not-be-written",
        "--text-cond", "true", "--resume", "true", failure="Checkpoint VAEConv conditionné incomplet")
    assert digest_tree(incomplete) == before
    print("CHECKPOINT_VAE_FINAL_OK conditioned final/SafeTensors tokenizer, exact IDs on resume, incomplete export rejected", flush=True)

    image_only = work / "image-only"
    for resume in ("false", "true"):
        run(vae, *common, "--out-dir", image_only, "--text-cond", "false", "--resume", resume)
    image_manifest = json.loads((image_only / "final/manifest.json").read_text())
    assert image_manifest["components"]["tokenizer"] is False
    assert json.loads((image_only / "final/model/training.json").read_text())["step"] == 2

    # Lumen's holdout and max-items exclusions must not alter its vocabulary
    # or BPE merge rules, including during tokenizer-only preparation.
    lumen_data = work / "lumen-data"
    lumen_data.mkdir()
    for index, text in enumerate(("trainword trainword trainword", "heldoutonlysentinel", "excludedonlysentinel")):
        picture(lumen_data / f"{index}.ppm", 8, 8)
        (lumen_data / f"{index}.txt").write_text(text)
    config = work / "lumen.json"
    config.write_text(json.dumps({"lumen_diffusion": {"image_w": 8, "image_h": 8, "image_c": 3,
        "latent_w": 4, "latent_h": 4, "latent_c": 4, "text_seq_len": 64, "hidden_size": 8,
        "depth": 1, "num_heads": 2}, "training": {}, "tokenizer": {}}))
    lumen = ROOT / "scripts/lua/training/train_lumen_diffusion.lua"
    prepared = []
    for index in range(2):
        if index:
            (lumen_data / "1.txt").write_text("different heldout text with completely new vocabulary")
        out = work / f"lumen-{index}"
        log = run(lumen, "--config", config, "--dataset", lumen_data, "--out", out,
                  "--tokenizer", work / f"fresh-{index}.json", "--text-conditioning", "transformer",
                  "--prepare-tokenizer-only", "true", "--validation-items", "1", "--validation-holdout", "true",
                  "--max-items", "2", "--tokenizer-bpe-merges", "16")
        assert "train=1 validation=1 holdout=true" in log and "captions=1/1" in log
        prepared.append(json.loads((out / "tokenizer.json").read_text()))
    assert prepared[0] == prepared[1], "Changing only validation text changed the prepared tokenizer"
    assert "trainword" in prepared[0]["vocab"]
    assert "heldoutonlysentinel" not in prepared[0]["vocab"]
    assert "excludedonlysentinel" not in prepared[0]["vocab"]
    print("CHECKPOINT_SCRIPT_INTEGRITY_OK published resolver, exact VAE resume, independent Lumen train vocabulary/BPE", flush=True)
