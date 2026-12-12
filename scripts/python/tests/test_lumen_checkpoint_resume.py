#!/usr/bin/env python3
"""Bounded native Lumen resume regression; only generated 8x8 images and checkpoints."""
import json
import csv
import hashlib
import shutil
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_TEST_BINARY", str(ROOT / "bin/mimir")))
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
           MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def run(script, *args):
    result = subprocess.run([str(BINARY), "--lua", str(script), "--", *map(str, args)],
                            cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout.decode(errors="replace")[-6000:])
    return result.stdout.decode(errors="replace")


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


with tempfile.TemporaryDirectory(prefix="mimir-lumen-resume-") as temporary:
    root = Path(temporary)
    dataset = root / "data"
    dataset.mkdir()
    for index in range(3):
        pixels = b"".join(b"\0" + bytes((x * 17 + y * 13 + index * 31) % 256
                                       for x in range(24)) for y in range(8))
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
        (dataset / f"{index}.png").write_bytes(png)
        (dataset / f"{index}.txt").write_text([
            "un paysage bleu",
            "un paysage bleu avec un arbre",
            "un paysage bleu avec un arbre et un ciel bleu lumineux",
        ][index])
    fixture = root / "fixture.lua"
    fixture.write_text('''
local cfg = assert(Mimir.Architectures.default_config("vae_conv"))
for k,v in pairs({image_w=8,image_h=8,image_c=3,latent_w=4,latent_h=4,latent_c=4,
  base_channels=8,resnet=false,attention=false,enc_norm="none",dec_norm="none",
  use_skip_connections=false,use_encoder_prior=false,text_cond=false,
  decoder_upsample="nearest_conv"}) do cfg[k]=v end
assert(Mimir.Model.create("vae_conv",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
assert(Mimir.Serialization.save(Args.get_str(Args.parse(arg),"out",""), "raw_folder",
  {save_optimizer=false,save_tokenizer=false,save_encoder=false}))
''')
    run(fixture, "--out", root / "vae")
    config = {"lumen_diffusion": {"vae_checkpoint": str(root / "vae"),
              "image_w": 8, "image_h": 8, "image_c": 3,
              "latent_w": 4, "latent_h": 4, "latent_c": 4, "patch_size": 2,
              "hidden_size": 8, "depth": 1, "mlp_ratio": 2, "vocab_size": 32,
              "text_seq_len": 4, "text_layers": 1, "num_heads": 2, "diffusion_steps": 4},
              "training": {"save_every": 1, "warmup_steps": 2, "learning_rate": 0.0002,
                           "optimizer": "lion"}, "tokenizer": {"max_vocab": 32}}
    (root / "config.json").write_text(json.dumps(config))
    common = ["--text-conditioning", "transformer", "--config", root / "config.json", "--dataset", dataset,
              "--tokenizer", root / "tokenizer.json", "--validation-items", "0",
              "--vae-calibration-items", "1", "--seed", "42"]
    script = ROOT / "scripts/lua/training/train_lumen_diffusion.lua"
    # Start the real shared AsyncMonitor/CSV path without displaying a window.
    # Plain headless training intentionally does not create a UI monitor.
    monitor_wrapper = root / "headless-monitor.lua"
    (root / "full").mkdir()
    monitor_wrapper.write_text('''assert(Mimir.Htop.create({enable_viz=false,enable_htop=false,
  csv_enabled=true,csv_path=%s}))
dofile(ROOTWORK.."/scripts/lua/training/train_lumen_diffusion.lua")
''' % json.dumps(str(root / "full/loss_history.csv")))
    run(monitor_wrapper, *common, "--out", root / "full", "--epochs", "2")
    run(script, *common, "--out", root / "split", "--epochs", "1")
    run(script, *common, "--out", root / "resumed", "--epochs", "1",
        "--resume", root / "split/final", "--txt-seq-len", "auto")
    run(script, *common, "--out", root / "mid", "--epochs", "2",
        "--resume", root / "full/step_00000001")
    expected = root / "full/final"
    for name in ("resumed", "mid"):
        actual = root / name / "final"
        for source in (expected / "tensors").rglob("*.bin"):
            relative = source.relative_to(expected)
            assert source.read_bytes() == (actual / relative).read_bytes(), (name, relative)
        assert json.loads((expected / "model/training.json").read_text()) == json.loads(
            (actual / "model/training.json").read_text()), name
        assert not (actual / "encoder").exists()
    # CSV/Viz telemetry must expose the actual single-warmup optimizer LR.
    # The prior bug reported 1e-4 here while applying another warmup factor.
    with (root / "full/loss_history.csv").open() as stream:
        rates = {int(row["opt_step"]): float(row["learning_rate"])
                 for row in csv.DictReader(stream) if row.get("opt_step")}
    for step, value in rates.items():
        expected_lr = 0.0002 * min(1., step / 2.)
        assert abs(value - expected_lr) < 1e-8, (step, value, expected_lr)
    assert set(rates) == set(range(1, 7)), rates
    current_training = json.loads((expected / "model/training.json").read_text())
    assert current_training["decay_strategy"] == 0
    assert abs(current_training["lr_current"] - 0.0002) < 1e-8
    print("LUMEN_SCRIPT_LR_OK single warmup, real CSV learning rate, no implicit cosine decay")
    # Exercise the actual inference entrypoint with a partial sampler override.
    output_image=root / "inference-heun.ppm"
    inference_log=run(ROOT / "scripts/lua/inferences/lumen_text2img_generate.lua",
        "--checkpoint",root / "split/final","--headless","--steps",2,
        "--sampler","heun","--prompt","un paysage bleu","--out",output_image)
    assert output_image.read_bytes().startswith(b"P6\n8 8\n255\n")
    assert "sampler=heun scheduler=normal" in inference_log
    print("LUMEN_SAMPLING_INFERENCE_OK checkpoint, partial override, native PPM output")
    # Exercise genuine v5 and v6 graphs, missing all v7 parameters, their
    # files and optimizer moments. Retain the former hidden scheduler state.
    for version in (5, 6):
        legacy = root / f"legacy-v{version}"
        shutil.copytree(root / "split/final", legacy)
        arch_path = legacy / "model/architecture.json"
        old_arch = json.loads(arch_path.read_text())
        added_leaves = {"time_gate", "scale_time"}
        added_names = {"lumen/time/block_norm"}
        if version == 5:
            added_leaves |= {"self_gate", "cross_gate", "mlp_gate", "scale_self", "scale_cross", "scale_mlp"}
            added_names.add("lumen/text/context_norm")
        added = {layer["name"] for layer in old_arch["layers"]
                 if layer["name"] in added_names or layer["name"].rsplit("/", 1)[-1] in added_leaves}
        assert "lumen/time/block_norm" in added
        old_arch["layers"] = [layer for layer in old_arch["layers"] if layer["name"] not in added]
        for layer in old_arch["layers"]:
            leaf = layer["name"].rsplit("/", 1)[-1]
            if version == 5 and leaf == "cross_attention":
                layer["inputs"][1] = "lumen/text/context"
            if version == 5 and leaf in {"add_self", "add_cross", "add_mlp"}:
                branch = leaf.removeprefix("add_")
                layer["inputs"][1] = layer["name"].rsplit("/", 1)[0] + "/" + branch + "_out"
            if version == 5 and layer["name"] == "lumen/dit/position":
                layer["trainable_parameter"] = False
            if layer["name"] == "lumen/time/split_blocks":
                layer["inputs"] = ["lumen/time/blocks_packed"]
            if leaf == "add_time":
                index = int(layer["name"].split("/block", 1)[1].split("/", 1)[0]) - 1
                layer["inputs"][1] = "lumen/time/blocks_" + str(index)
        old_arch["model_config"]["architecture_version"] = version
        if version == 5:
            old_arch["model_config"].pop("residual_gate_init", None)
        for key in ("lumen_lr_schedule_version", "lr_decay_strategy", "lr_total_steps", "lr_min",
                    "lr_decay_rate", "lr_decay_steps"):
            old_arch["model_config"].pop(key, None)
        old_arch["model_config"].pop("constant_initializers", None)
        arch_path.write_text(json.dumps(old_arch))
        manifest_path = legacy / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest["tensor_index"]:
            if entry["name"].removesuffix("_weights") in added:
                metadata_path = legacy / entry["json_file"]
                metadata = json.loads(metadata_path.read_text())
                (legacy / "tensors" / metadata["data_file"]).unlink()
                metadata_path.unlink()
        manifest["tensor_index"] = [entry for entry in manifest["tensor_index"]
                                    if entry["name"].removesuffix("_weights") not in added]
        manifest["components"]["tensors"] = len(manifest["tensor_index"])
        manifest_path.write_text(json.dumps(manifest))
        training_path = legacy / "model/training.json"
        legacy_training = json.loads(training_path.read_text())
        moments = legacy_training.get("active_moments", ["m", "v"])
        old_layout = legacy_training["parameter_layout"]
        kept = [block for block in old_layout if block["name"] not in added]
        for moment in moments:
            entry = next(entry for entry in manifest["tensor_index"] if entry["name"] == "optimizer/" + moment)
            metadata_path = legacy / entry["json_file"]
            metadata = json.loads(metadata_path.read_text())
            binary_path = legacy / "tensors" / metadata["data_file"]
            data = binary_path.read_bytes()
            assert metadata["dtype"] == "F32"
            compact = b"".join(data[block["offset"] * 4:(block["offset"] + block["size"]) * 4]
                               for block in kept)
            binary_path.write_bytes(compact)
            metadata.update(shape=[len(compact) // 4], byte_size=len(compact),
                            checksum=hashlib.sha256(compact).hexdigest())
            metadata_path.write_text(json.dumps(metadata))
            legacy_training["state_sizes"][moment] = len(compact) // 4
        offset = 0
        for block in kept:
            block["offset"] = offset
            offset += block["size"]
        legacy_training["parameter_layout"] = kept
        # The affected runs carried this hidden default cosine even though the
        # script intended only warmup. Its moments must survive schedule repair.
        legacy_training.update(decay_strategy=1, total_steps=1000, min_lr=1e-6)
        training_path.write_text(json.dumps(legacy_training))
        # Snapshot immediately after loading, before any optimizer update. This
        # verifies conservation of learned weights and old moments during migration.
        migration_wrapper = root / f"migration-v{version}.lua"
        migrated_loaded = root / f"migrated-loaded-v{version}"
        migration_wrapper.write_text('''local load=Mimir.Serialization.load
    Mimir.Serialization.load=function(...)
      local ok,err=load(...)
      if ok then
        assert(Mimir.Serialization.save(%s,"raw_folder",
          {save_optimizer=true,save_tokenizer=true,save_encoder=false}))
      end
      return ok,err
    end
    dofile(ROOTWORK.."/scripts/lua/training/train_lumen_diffusion.lua")
    ''' % json.dumps(str(migrated_loaded)))
        migration_log = run(migration_wrapper, *common, "--resume", legacy,
                            "--out", root / f"migrated-v{version}", "--epochs", "1")
        assert "migration Lumen vers v7" in migration_log
        migrated_arch = json.loads((migrated_loaded / "model/architecture.json").read_text())
        assert migrated_arch["model_config"]["architecture_version"] == 7
        migrated_layers = {layer["name"]: layer for layer in migrated_arch["layers"]}
        assert migrated_layers["lumen/dit/position"]["trainable_parameter"]
        norm = migrated_layers["lumen/text/context_norm"]
        assert migrated_layers["lumen/dit/block1/cross_attention"]["inputs"][1] == norm["output"]
        time_norm = migrated_layers["lumen/time/block_norm"]
        assert migrated_layers["lumen/time/split_blocks"]["inputs"] == [time_norm["output"]]
        for branch in ("self", "cross", "mlp", "time"):
            prefix = "lumen/dit/block1/"
            assert migrated_layers[prefix + "add_" + branch]["inputs"][1] == migrated_layers[prefix + "scale_" + branch]["output"]
            gate = migrated_layers[prefix + branch + "_gate"]
            assert gate["trainable_parameter"]
            values = struct.unpack("<8f", (migrated_loaded / ("tensors/" + gate["name"] + "_weights.bin")).read_bytes())
            if version == 5 or branch == "time":
                assert all(abs(value - .1) < 1e-7 for value in values)
        norm_values = struct.unpack("<16f", (migrated_loaded / "tensors/lumen/text/context_norm_weights.bin").read_bytes())
        if version == 5:
            assert norm_values == (1.,) * 8 + (0.,) * 8
        time_norm_values = struct.unpack("<16f", (migrated_loaded / "tensors/lumen/time/block_norm_weights.bin").read_bytes())
        assert time_norm_values == (1.,) * 8 + (0.,) * 8
        for entry in manifest["tensor_index"]:
            if entry["name"].startswith("optimizer/"):
                continue
            metadata = json.loads((legacy / entry["json_file"]).read_text())
            relative = "tensors/" + metadata["data_file"]
            assert (legacy / relative).read_bytes() == (migrated_loaded / relative).read_bytes(), relative
        assert (legacy / "tokenizer/tokenizer.json").read_bytes() == (migrated_loaded / "tokenizer/tokenizer.json").read_bytes()
        loaded_training = json.loads((migrated_loaded / "model/training.json").read_text())
        assert loaded_training["step"] == legacy_training["step"]
        loaded_layout = {block["name"]: block for block in loaded_training["parameter_layout"]}
        for moment in moments:
            old_data = (legacy / ("tensors/optimizer/" + moment + ".bin")).read_bytes()
            loaded_data = (migrated_loaded / ("tensors/optimizer/" + moment + ".bin")).read_bytes()
            for block in kept:
                restored = loaded_layout[block["name"]]
                assert old_data[block["offset"] * 4:(block["offset"] + block["size"]) * 4] == loaded_data[restored["offset"] * 4:(restored["offset"] + restored["size"]) * 4]
        legacy_image = root / f"legacy-inference-v{version}.ppm"
        legacy_inference = run(ROOT / "scripts/lua/inferences/lumen_text2img_generate.lua",
            "--checkpoint", legacy, "--headless", "--steps", 2,
            "--prompt", "un paysage bleu", "--out", legacy_image)
        assert legacy_image.read_bytes().startswith(b"P6\n8 8\n255\n")
        assert "migration Lumen vers v7" in legacy_inference
        final_training = json.loads((root / f"migrated-v{version}/final/model/training.json").read_text())
        assert final_training["decay_strategy"] == 0
        assert abs(final_training["lr_current"] - 0.0002) < 1e-8
        print(f"LUMEN_GRAPH_MIGRATION_OK v{version} weights, tokenizer, optimizer moments retained; v7 topology and initialization; repaired scheduler and native legacy inference")
    # Explicit dataset transfer retains learned state, but discards old cursors/indices.
    transfer_args = [*common, "--max-items", "2", "--epochs", "1",
                     "--resume", root / "split/final", "--out", root / "transfer"]
    try:
        run(script, *transfer_args)
    except RuntimeError as error:
        assert "--resume-new-dataset" in str(error), str(error)
    else:
        raise AssertionError("dataset change accepted without explicit transfer")
    run(script, *transfer_args, "--resume-new-dataset")
    transferred = json.loads((root / "transfer/final/model/architecture.json").read_text())["model_config"]["training_state"]
    previous = json.loads((root / "split/final/model/architecture.json").read_text())["model_config"]["training_state"]
    assert transferred["training_count"] == 2 and len(transferred["order"]) == 2
    assert transferred["global_step"] == previous["global_step"] + 2
    assert transferred["next_epoch"] == 2 and transferred["next_position"] == 1
    assert (root / "transfer/final/tokenizer/tokenizer.json").read_bytes() == (root / "split/final/tokenizer/tokenizer.json").read_bytes()
    print("LUMEN_NEW_DATASET_RESUME_OK")
    # A base capped at seven special tokens must grow beyond conflicting defaults.
    base_fixture = root / "base.lua"
    base_fixture.write_text('''assert(Mimir.Tokenizer.create(7))
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
assert(Mimir.Tokenizer.save(Args.get_str(Args.parse(arg),"out","")))
''')
    base_path=root/"small-base.json"
    run(base_fixture,"--out",base_path)
    initial=json.loads(base_path.read_text())
    assert initial["maxVocab"]==7
    words=[f"corpus{index:03d}" for index in range(45)]
    (dataset/"0.txt").write_text(" ".join(words))
    config["lumen_diffusion"]["vocab_size"]=8
    # VAE metadata must still adjust the loader after deferred model creation.
    config["lumen_diffusion"]["image_w"]=16
    config["lumen_diffusion"]["image_h"]=16
    config["tokenizer"]["max_vocab"]=8
    (root/"config.json").write_text(json.dumps(config))
    growth_common=["--text-conditioning", "transformer", "--config",root/"config.json","--dataset",dataset,"--tokenizer",base_path,
                   "--validation-items","0","--vae-calibration-items","1","--seed","42"]
    run(script,*growth_common,"--out",root/"grown","--epochs","1")
    grown=json.loads((root/"grown/final/tokenizer/tokenizer.json").read_text())
    assert all(word in grown["vocab"] for word in words)
    assert grown["maxVocab"]==grown["vocabSize"]==len(grown["vocab"])>8
    architecture=json.loads((root/"grown/final/model/architecture.json").read_text())
    assert architecture["model_config"]["vocab_size"]==len(grown["vocab"])
    base_before_resume=base_path.read_bytes()
    protected_resume=root/"protected-resume.lua"
    protected_resume.write_text('''for _,name in ipairs({"set_max_vocab","ensure_vocab_from_text","learn_bpe"}) do
  Mimir.Tokenizer[name]=function() error("Checkpoint tokenizer must remain unchanged: "..name) end
end
dofile(ROOTWORK.."/scripts/lua/training/train_lumen_diffusion.lua")
''')
    output=run(protected_resume,*growth_common,"--out",root/"protected","--epochs","1",
               "--resume",root/"grown/final","--max-vocab","1")
    assert "tokenizer hydraté" not in output
    assert base_path.read_bytes()==base_before_resume
    assert json.loads((root/"protected/final/tokenizer/tokenizer.json").read_text())==grown
    # Missing checkpoint tokenizer must fail instead of falling back to the base.
    missing=root/"missing-tokenizer"
    shutil.copytree(root/"grown/final",missing)
    (missing/"tokenizer/tokenizer.json").unlink()
    try:
        run(script,*growth_common,"--out",root/"invalid","--resume",missing)
    except RuntimeError as error:
        assert "Tokenizer du checkpoint Lumen introuvable" in str(error)
    else:
        raise AssertionError("Missing checkpoint tokenizer was accepted")
    assert base_path.read_bytes()==base_before_resume
    print("LUMEN_TOKENIZER_OK: base grows beyond defaults, embeddings match hydrated vocab, resume neither resizes nor hydrates, missing checkpoint tokenizer rejected")
    print("LUMEN_RESUME_OK: dynamic short/long contexts and epoch/mid-epoch resumes match continuous training exactly")
