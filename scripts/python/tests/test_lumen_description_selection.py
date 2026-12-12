#!/usr/bin/env python3
"""Exercise Lumen description selection using only temporary native fixtures.

Every image, annotation, tokenizer and checkpoint is generated beneath /tmp.
Run directly; no existing dataset or user checkpoint is required or inspected.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib


ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "scripts/lua/training/train_lumen_diffusion.lua"


def png(path, seed):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))

    pixels = bytes((seed + index * 37) % 256 for index in range(48))
    rows = b"".join(b"\0" + pixels[row * 12:(row + 1) * 12] for row in range(4))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main():
    with tempfile.TemporaryDirectory(prefix="lumen-described-", dir="/tmp") as temporary:
        root = Path(temporary)
        env = dict(os.environ)
        env.update(
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            MIMIR_RUNTIME="cpu", MIMIR_RUNTIME_AUTOTUNE="0",
            MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1",
            MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
            MIMIR_GPU_CUDA="0", MIMIR_GPU_VULKAN="0", MIMIR_GPU_OPENCL="0",
            MIMIR_CPU_AFFINITY="none", MIMIR_EXECUTABLE=str(ROOT / "bin/mimir"),
            MIMIR_BASE_TOKENIZER=str(root / "unused-base-tokenizer.json"),
            MIMIR_PLANNER_JSON=str(root / "execution-plan.json"),
        )

        def run(script, *args, error=None):
            result = subprocess.run(
                [str(ROOT / "run_mimir.sh"), "--lua", str(script), "--", *map(str, args)],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=180,
            )
            output = result.stdout.decode(errors="replace")
            if error is None:
                assert result.returncode == 0, output[-12000:]
            else:
                assert result.returncode != 0 and error in output, output[-12000:]
            return output

        # Both frozen encoders are native Mimir models created for this test.
        fixture = root / "encoders.lua"
        fixture.write_text('''
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local A=dofile(ROOTWORK.."/scripts/lua/modules/lumen_annotations.lua")
local opts=Args.parse(arg)
assert(A.has_description({text="a blue sky"}))
assert(A.has_description({text="",annotation={captions={alternatives={" ","a green tree"}}}}))
assert(not A.has_description({text=" \\t\\r\\n",annotation={captions={alternatives={"", " \\n"}}}}))
assert(not A.has_description({annotation={identity={name="a known person"}}}))
assert(not A.has_description({}))
assert(Mimir.Tokenizer.create(128))
assert(Mimir.Tokenizer.ensure_vocab_from_text("a blue sky a green tree quiet river"))
local causal=assert(Mimir.Architectures.default_config("causal_lm"))
for key,value in pairs({vocab_size=Mimir.Tokenizer.vocab_size(),seq_len=8,d_model=8,
 num_layers=2,num_heads=2,num_kv_heads=1,mlp_hidden=16,latent_dim=0,reflection_steps=2,
 causal_arch_version=3,full_attention_interval=2,attention_head_dim=4,
 linear_num_key_heads=1,linear_num_value_heads=2,linear_key_head_dim=4,linear_value_head_dim=4}) do
 causal[key]=value
end
assert(Mimir.Model.create("causal_lm",causal))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
assert(Mimir.Serialization.save(opts.out.."/causal","raw_folder",
 {save_optimizer=false,save_encoder=false}))
local vae=assert(Mimir.Architectures.default_config("vae_conv"))
for key,value in pairs({image_w=4,image_h=4,image_c=3,latent_w=4,latent_h=4,latent_c=3,
 base_channels=4,resnet=false,attention=false,enc_norm="none",dec_norm="none",
 use_skip_connections=false,use_encoder_prior=false,stochastic_latent=false,text_cond=false}) do
 vae[key]=value
end
assert(Mimir.Model.create("vae_conv",vae))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",43))
assert(Mimir.Serialization.save(opts.out.."/vae","raw_folder",
 {save_optimizer=false,save_tokenizer=false,save_encoder=false}))
print("LUMEN_DESCRIPTION_FIXTURES_OK")
''')
        assert "LUMEN_DESCRIPTION_FIXTURES_OK" in run(fixture, "--out", root)

        data = root / "data"
        data.mkdir()

        def entry(path):
            raw = path.read_bytes()
            return {"path": path.name, "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()}

        def image(name, annotation, seed):
            path = data / (name + ".png")
            png(path, seed)
            item = entry(path)
            if annotation is not None:
                sidecar = copy.deepcopy(annotation)
                sidecar["image"] = path.name
                annotation_path = data / (name + ".json")
                annotation_path.write_text(json.dumps(sidecar), encoding="utf-8")
                item["annotation"] = {**entry(annotation_path), "format": "mimir_annotation"}
            return item

        train = [
            image("primary", {"captions": {"primary": "a blue sky descriptionprimaryonly"}}, 1),
            image("metadata", {"identity": {"name": "excludedmetadataonly"}}, 2),
            image("alternative", {"captions": {"primary": "", "alternatives": [
                " \t", "a green tree optionalternativeonly"]}}, 3),
            image("whitespace", {"captions": {"primary": " \t\r\n", "alternatives": ["", " \n"]}}, 4),
            image("bare", None, 5),
        ]
        validation = [
            image("val_metadata", {"identity": {"name": "validationmetadatareservedonly"}}, 6),
            image("val_empty", {"captions": {"primary": "", "alternatives": [" \t"]}}, 7),
            image("val_described", {"captions": {"primary": "a blue sky validationdescriptionreservedonly"}}, 8),
        ]
        test = [image("test_described", {"captions": {"primary": "a green tree testreservedonly"}}, 9)]

        def index(name, train_items, validation_items):
            path = data / (name + ".index.json")
            path.write_text(json.dumps({
                "schema": "mimir.dataset_index", "version": 1,
                "producer": "mimir.description_selection_test", "default_profile": "synthetic",
                "profiles": {"synthetic": {"format": "annotated_images_v1", "splits": {
                    "train": train_items, "validation": validation_items, "test": test,
                }}},
            }), encoding="utf-8")
            return path

        full_index = index("full", train, validation)
        holdout_index = index("holdout", train, [])
        single_index = index("single", [train[i] for i in (0, 1, 3, 4)], [])
        empty_index = index("empty", [train[i] for i in (1, 3, 4)], [])
        config = {
            "lumen_diffusion": {
                "image_w": 4, "image_h": 4, "image_c": 3,
                "latent_w": 4, "latent_h": 4, "latent_c": 3,
                "patch_size": 2, "hidden_size": 8, "depth": 1, "num_heads": 2,
                "mlp_ratio": 2, "diffusion_steps": 4, "text_layers": 1,
                "text_seq_len": 8, "dynamic_text_seq_len": True, "reflection": False,
                "vae_checkpoint": str(root / "vae"),
                "text_causal_checkpoint": str(root / "causal"),
                "text_vae_checkpoint": "", "text_t5_checkpoint": "",
            },
            "training": {
                "epochs": 1, "seed": 31337, "save_every": 0, "cfg_dropout": 0,
                "validation_items": 1, "validation_every_steps": 0,
                "validation_every_epochs": 1, "validation_feedback_enabled": False,
                "validation_sample_steps": 1, "validation_guidance": 1,
                "vae_calibration_items": 1,
            },
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        described_config = copy.deepcopy(config)
        described_config["training"]["item_type"] = "described"
        described_path = root / "described-config.json"
        described_path.write_text(json.dumps(described_config), encoding="utf-8")
        base_tokenizer = (root / "causal/tokenizer/tokenizer.json").read_bytes()

        def training(name, *extra, selected_index=full_index, selected_config=config_path, error=None):
            # Fresh copies prevent transformer hydration from changing any other run's tokenizer.
            tokenizer = root / (name + "-tokenizer.json")
            tokenizer.write_bytes(base_tokenizer)
            destination = root / name
            output = run(TRAIN, "--config", selected_config, "--dataset-index", selected_index,
                         "--out", destination, "--tokenizer", tokenizer, "--require-tokenizer", "true",
                         "--text-conditioning", "causal_lm", "--tokenizer-bpe-merges", 0,
                         "--seed", 31337, "--logf-every", 1, "--no-csv", "--no-viz", "--no-htop",
                         *extra, error=error)
            if error is not None:
                return None, output
            saved = json.loads((destination / "final/model/architecture.json").read_text())
            return saved["model_config"], output

        described, _ = training("described", "--item-type", "described")
        state = described["training_state"]
        assert described["training_item_type"] == state["item_type"] == "described"
        assert state["training_count"] == state["global_step"] == 2, state
        assert state["order"] == [1, 3], state
        assert state["validation_count"] == 1 and state["validation_indices"] == [3], state
        assert state["validation_source"] == "index.validation", state
        assert state["annotation_audit"]["items"] == 2, state
        assert state["annotation_audit"]["alternative_captions"] == 1, state
        assert "last_validation_diffusion_loss" in described["lumen_last_validation_metrics"]

        default, _ = training("default-all")
        state = default["training_state"]
        assert default["training_item_type"] == state["item_type"] == "all"
        assert state["training_count"] == state["global_step"] == 5, state
        assert sorted(state["order"]) == [1, 2, 3, 4, 5], state
        assert state["validation_count"] == 1 and state["validation_indices"] == [1], state

        configured, _ = training("configured", selected_config=described_path)
        assert configured["training_item_type"] == "described"
        assert configured["training_state"]["training_count"] == 2
        overridden, _ = training("cli-all", "--item-type", "all", selected_config=described_path)
        assert overridden["training_item_type"] == "all"
        assert overridden["training_state"]["training_count"] == 5

        resumed, output = training("resumed", "--resume", root / "described/final")
        state = resumed["training_state"]
        assert "reprise:" in output and resumed["training_item_type"] == "described"
        assert state["item_type"] == "described" and state["training_count"] == 2
        assert state["global_step"] == 4 and sorted(state["order"]) == [1, 3], state
        assert state["validation_indices"] == [3], state
        training("resume-conflict", "--resume", root / "described/final", "--item-type", "all",
                 error="reprise incompatible: --item-type")

        held, _ = training("holdout-two", "--item-type", "described", "--validation-holdout", "true",
                           selected_index=holdout_index)
        state = held["training_state"]
        assert state["training_count"] == state["global_step"] == state["validation_count"] == 1, state
        assert state["order"] == [1] and state["validation_indices"] == [3], state
        assert state["validation_source"] == "train.holdout", state
        single, _ = training("holdout-one", "--item-type", "described", "--validation-holdout", "true",
                             selected_index=single_index)
        state = single["training_state"]
        assert state["training_count"] == state["global_step"] == 1 and state["validation_count"] == 0, state
        assert state["order"] == [1] and state["validation_indices"] == [], state
        training("empty-selection", "--item-type", "described", selected_index=empty_index,
                 error="compatible avec --item-type=described")

        # The same selected training pool feeds vocabulary hydration. Words from
        # metadata-only examples and reserved splits must not enter the vocabulary.
        transformer, _ = training("transformer", "--item-type", "described",
                                  "--text-conditioning", "transformer")
        state = transformer["training_state"]
        assert state["training_count"] == state["global_step"] == 2
        vocabulary = json.loads((root / "transformer/final/tokenizer/tokenizer.json").read_text())["vocab"]
        assert "descriptionprimaryonly" in vocabulary and "optionalternativeonly" in vocabulary
        for excluded in ("excludedmetadataonly", "validationmetadatareservedonly",
                         "validationdescriptionreservedonly", "testreservedonly"):
            assert excluded not in vocabulary, excluded

    print("LUMEN_DESCRIPTION_SELECTION_OK native train/validation/holdout/config/resume/tokenizer")


if __name__ == "__main__":
    main()
