#!/usr/bin/env python3
"""Native CausalLM conditioning: dynamic lengths, resume and frozen weights in training."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[3]
PREDICTION = os.environ.get("MIMIR_TEST_PREDICTION", "epsilon")
TRAIN_EPOCHS = 2 if PREDICTION == "sample" else 1
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(script, *args):
    result = subprocess.run([str(ROOT / "run_mimir.sh"), "--lua", str(ROOT / script), "--", *map(str, args)],
                            cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if result.returncode:
        raise RuntimeError(result.stdout.decode(errors="replace")[-8000:])
    return result.stdout.decode(errors="replace")


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


with tempfile.TemporaryDirectory(prefix="mimir-lumen-causal-") as temporary:
    root = Path(temporary)
    assert "LUMEN_CAUSAL_OK" in run("scripts/lua/tests/test_lumen_causal.lua", "--out", root)
    source = root / "causal"
    assembled = root / "lumen-true"
    source_manifest = json.loads((source / "manifest.json").read_text())
    for tensor in source_manifest["tensor_index"]:
        name = tensor["name"]
        if "lm_head" in name:
            continue
        original = (source / tensor["bin_file"]).read_bytes()
        copied = assembled / "tensors" / ("lumen/text/causal/" + name + ".bin")
        assert copied.read_bytes() == original, name
    data = root / "images"
    data.mkdir()
    pixels = b"".join(b"\0" + bytes((x * 13 + y * 17) % 256 for x in range(12)) for y in range(4))
    (data / "scene.png").write_bytes(b"\x89PNG\r\n\x1a\n" +
        chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    (data / "scene.txt").write_text("a blue sky")
    fixture = root / "vae.lua"
    fixture.write_text('''
local cfg = assert(Mimir.Architectures.default_config("vae_conv"))
for k,v in pairs({image_w=4,image_h=4,image_c=3,latent_w=4,latent_h=4,latent_c=3,
 base_channels=4,resnet=false,attention=false,enc_norm="none",dec_norm="none",
 use_skip_connections=false,use_encoder_prior=false,text_cond=false}) do cfg[k]=v end
assert(Mimir.Model.create("vae_conv",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
assert(Mimir.Serialization.save(Args.parse(arg).out,"raw_folder",{save_optimizer=false,save_tokenizer=false,save_encoder=false}))
''')
    run(fixture, "--out", root / "vae")
    config = {"lumen_diffusion": {"image_w": 4, "image_h": 4, "image_c": 3,
        "latent_w": 4, "latent_h": 4, "latent_c": 3, "patch_size": 2,
        "hidden_size": 8, "depth": 1, "mlp_ratio": 2, "num_heads": 2, "diffusion_steps": 4, "prediction_type": PREDICTION}}
    config["lumen_diffusion"].update(vae_checkpoint=str(root / "vae"),
        text_causal_checkpoint=str(source), text_seq_len=8, dynamic_text_seq_len=True, reflection=True)
    (root / "config.json").write_text(json.dumps(config))
    run("scripts/lua/training/prepare_lumen.lua", "--config", root / "config.json", "--out", root / "initial")
    run("scripts/lua/training/train_lumen_diffusion.lua", "--config", root / "config.json", "--dataset", data,
        "--vae-checkpoint", root / "vae", "--text-conditioning", "causal_lm", "--text-causal-checkpoint", source,
        "--validation-items", 0, "--vae-calibration-items", 1, "--epochs", TRAIN_EPOCHS, "--out", root / "trained")
    trained = root / "trained/final"
    metadata = json.loads((trained / "model/architecture.json").read_text())["model_config"]
    assert metadata["dynamic_text_seq_len"] is True
    assert metadata["prediction_type"] == PREDICTION
    assert metadata["vae_base_channels"] == 4
    assert metadata["vae_dec_norm"] == "none"
    try:
        run("scripts/lua/training/train_lumen_diffusion.lua", "--config", root / "config.json",
            "--dataset", data, "--resume", trained, "--out", root / "incompatible",
            "--prediction-type", "epsilon" if PREDICTION == "sample" else "sample")
        raise AssertionError("incompatible prediction head accepted on resume")
    except RuntimeError as error:
        assert "prediction-type incompatible" in str(error), error
    assert metadata["text_causal_reflection_steps"] == 2
    for tensor in source_manifest["tensor_index"]:
        if "lm_head" not in tensor["name"]:
            assert (trained / "tensors" / ("lumen/text/causal/" + tensor["name"] + ".bin")).read_bytes() == (source / tensor["bin_file"]).read_bytes()
    projection = Path("tensors/lumen/text/causal_projection_weights.bin")
    assert (trained / projection).read_bytes() != (root / "initial" / projection).read_bytes()
    # Fine-tuning preserves the pretrained initialization but lets the Lumen
    # loss update embeddings and both learned reflection decision matrices.
    config["lumen_diffusion"]["text_causal_trainable"] = True
    (root / "config-finetune.json").write_text(json.dumps(config))
    run("scripts/lua/training/prepare_lumen.lua", "--config", root / "config-finetune.json", "--out", root / "initial-finetune")
    causal_tensors = [t for t in source_manifest["tensor_index"] if "lm_head" not in t["name"]]
    def causal_path(checkpoint, tensor):
        return checkpoint / "tensors" / ("lumen/text/causal/" + tensor["name"] + ".bin")
    for tensor in causal_tensors:
        assert causal_path(root / "initial-finetune", tensor).read_bytes() == (source / tensor["bin_file"]).read_bytes(), tensor["name"]
    common = ["--config", root / "config.json", "--dataset", data, "--text-conditioning", "causal_lm",
              "--validation-items", 0, "--vae-calibration-items", 1, "--lr", "0.0001"]
    def train(name, *args):
        run("scripts/lua/training/train_lumen_diffusion.lua", *common, "--out", root / name, *args)
        return root / name / "final"
    finetuned = train("finetuned", "--epochs", TRAIN_EPOCHS, "--text-causal-trainable", "true")
    observed = ["causal_lm/token_embedding_weights", "causal_lm/reflection1/decision_weights",
                "causal_lm/reflection2/decision_weights"]
    for name in observed:
        tensor = next(t for t in causal_tensors if t["name"] == name)
        adapted = causal_path(finetuned, tensor).read_bytes()
        assert adapted != (source / tensor["bin_file"]).read_bytes(), name
        assert all(math.isfinite(value[0]) for value in struct.iter_unpack("<f", adapted)), name
    meta = json.loads((finetuned / "model/architecture.json").read_text())["model_config"]
    assert meta["text_causal_trainable"] is True
    assert "lumen/text/causal/" not in meta["frozen_layer_prefixes"]
    assert "lumen/reconstruction/decoder/" in meta["frozen_layer_prefixes"]
    for path in (trained / "tensors/lumen/reconstruction/decoder").rglob("*.bin"):
        assert path.read_bytes() == (finetuned / path.relative_to(trained)).read_bytes(), path
    # Enabling adaptation after loading an old frozen checkpoint must survive
    # restoration of that checkpoint's model_config/freeze list.
    unfrozen = train("unfrozen-resume", "--epochs", TRAIN_EPOCHS, "--resume", trained, "--text-causal-trainable", "true")
    for name in observed:
        tensor = next(t for t in causal_tensors if t["name"] == name)
        assert causal_path(unfrozen, tensor).read_bytes() != causal_path(trained, tensor).read_bytes(), name
    # Resume in fine-tuning mode by default; switching back to frozen must
    # preserve the adapted weights, never reload the original standalone LM.
    resumed = train("finetuned-resume", "--epochs", TRAIN_EPOCHS, "--resume", finetuned)
    continuous = train("finetuned-continuous", "--epochs", 2*TRAIN_EPOCHS, "--text-causal-trainable", "true")
    for path in (resumed / "tensors/lumen").rglob("*.bin"):
        assert path.read_bytes() == (continuous / path.relative_to(resumed)).read_bytes(), path
    for path in (resumed / "tensors/optimizer").rglob("*.bin"):
        assert path.read_bytes() == (continuous / path.relative_to(resumed)).read_bytes(), path
    refrozen = train("refrozen-resume", "--epochs", TRAIN_EPOCHS, "--resume", finetuned, "--text-causal-trainable", "false")
    for tensor in causal_tensors:
        assert causal_path(refrozen, tensor).read_bytes() == causal_path(finetuned, tensor).read_bytes(), tensor["name"]
    print("LUMEN_CAUSAL_FINETUNE_OK: initialization, causal/reflection updates, frozen VAE, policy switching and exact resume")
print("LUMEN_CAUSAL_TRAINING_OK")
