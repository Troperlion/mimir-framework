#!/usr/bin/env python3
"""End-to-end Lua conversion + native logits against an independent scalar Llama.

Python is used only to generate fixtures/assert results, never by the converter.
No torch, transformers, numpy, or network dependency.
"""
import json
import argparse
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = [str(ROOT / "run_mimir.sh")]


def run(script, *args, success=True):
    result = subprocess.run(
        [*LAUNCHER, "--lua", script, "--", *map(str, args)],
        cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=90,
    )
    if (result.returncode == 0) != success:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout + result.stderr


def save(path, tensors, dtype="F32"):
    header, payload = {}, bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        for v in values:
            if dtype == "BF16":
                payload.extend(struct.pack("<f", v)[2:])
            else:
                payload.extend(struct.pack({"F32": "<f", "F16": "<e", "F64": "<d"}[dtype], v))
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def load(path):
    raw = path.read_bytes()
    n, = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8+n])
    return {name: (v, raw[8+n+v["data_offsets"][0]:8+n+v["data_offsets"][1]])
            for name, v in header.items()}


def fixture(directory, *, tied=False, sharded=False, dtype="F32"):
    directory.mkdir()
    cfg = dict(model_type="llama", architectures=["LlamaForCausalLM"],
               vocab_size=13, hidden_size=8, intermediate_size=12, num_hidden_layers=2,
               num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=16,
               rope_theta=17000, rms_norm_eps=1e-6, tie_word_embeddings=tied, pad_token_id=0)
    (directory / "config.json").write_text(json.dumps(cfg))
    (directory / "tokenizer.json").write_text('{"fixture": "kept byte for byte"}\n')
    rng = random.Random(754)
    tensors = {}

    def tensor(name, shape, norm=False):
        values = [rng.uniform(0.8, 1.2) if norm else rng.uniform(-0.3, 0.3)
                  for _ in range(math.prod(shape))]
        # Reference starts from exactly serialized source precision.
        if dtype == "F32":
            values = [struct.unpack("<f", struct.pack("<f", x))[0] for x in values]
        elif dtype == "F16":
            values = [struct.unpack("<e", struct.pack("<e", x))[0] for x in values]
        elif dtype == "BF16":
            values = [struct.unpack("<f", b"\0\0" + struct.pack("<f", x)[2:])[0] for x in values]
        tensors[name] = (shape, values)

    tensor("model.embed_tokens.weight", [13, 8])
    for i in range(2):
        s = f"model.layers.{i}."
        tensor(s + "input_layernorm.weight", [8], True)
        tensor(s + "post_attention_layernorm.weight", [8], True)
        for proj, shape in [("q", [8, 8]), ("k", [4, 8]), ("v", [4, 8]), ("o", [8, 8])]:
            tensor(s + f"self_attn.{proj}_proj.weight", shape)
        for proj, shape in [("gate", [12, 8]), ("up", [12, 8]), ("down", [8, 12])]:
            tensor(s + f"mlp.{proj}_proj.weight", shape)
    tensor("model.norm.weight", [8], True)
    if not tied:
        tensor("lm_head.weight", [13, 8])
    if sharded:
        items = list(tensors.items())
        weight_map = {}
        for i in range(2):
            shard = f"model-{i+1:05d}-of-00002.safetensors"
            part = dict(items[i::2])
            save(directory / shard, part, dtype)
            weight_map.update({name: shard for name in part})
        (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    else:
        save(directory / "model.safetensors", tensors, dtype)
    return cfg, tensors


def reference(cfg, tensors, ids):
    def weight(name):
        return tensors[name][1]

    def linear(x, name):
        shape, w = tensors[name]
        return [sum(x[k] * w[j * shape[1] + k] for k in range(shape[1]))
                for j in range(shape[0])]

    def norm(x, name):
        scale = 1 / math.sqrt(sum(v*v for v in x) / len(x) + cfg["rms_norm_eps"])
        return [v * scale * w for v, w in zip(x, weight(name))]

    def rope(x, heads, pos):
        hd = len(x) // heads
        out = x[:]
        for h in range(heads):
            for i in range(hd//2):
                angle = pos / cfg["rope_theta"] ** (2*i/hd)
                c, s = math.cos(angle), math.sin(angle)
                a, b = h*hd+i, h*hd+i+hd//2
                out[a], out[b] = x[a]*c-x[b]*s, x[b]*c+x[a]*s
        return out

    embedding = weight("model.embed_tokens.weight")
    xs = [embedding[i*8:(i+1)*8] for i in ids]
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        ns = [norm(x, p+"input_layernorm.weight") for x in xs]
        qs = [rope(linear(x, p+"self_attn.q_proj.weight"), 2, pos) for pos, x in enumerate(ns)]
        ks = [rope(linear(x, p+"self_attn.k_proj.weight"), 1, pos) for pos, x in enumerate(ns)]
        vs = [linear(x, p+"self_attn.v_proj.weight") for x in ns]
        for pos in range(len(xs)):
            context = []
            for head in range(2):
                scores = [sum(qs[pos][head*4+k]*ks[t][k] for k in range(4))/2
                          for t in range(pos+1)]
                probs = [math.exp(s-max(scores)) for s in scores]
                z = sum(probs)
                context.extend(sum(probs[t]/z*vs[t][k] for t in range(pos+1)) for k in range(4))
            attn = linear(context, p+"self_attn.o_proj.weight")
            x = [a+b for a, b in zip(xs[pos], attn)]
            n = norm(x, p+"post_attention_layernorm.weight")
            gate = linear(n, p+"mlp.gate_proj.weight")
            up = linear(n, p+"mlp.up_proj.weight")
            hidden = [g/(1+math.exp(-g))*u for g, u in zip(gate, up)]
            xs[pos] = [a+b for a, b in zip(x, linear(hidden, p+"mlp.down_proj.weight"))]
    final = norm(xs[-1], "model.norm.weight")
    return linear(final, "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight")


def main():
    converter = "scripts/lua/tools/convert_external_safetensors.lua"
    probe = "scripts/lua/inferences/imported_llama_forward.lua"
    with tempfile.TemporaryDirectory(prefix="mimir-llama-import-") as tmp:
        root = Path(tmp)
        for label, dtype, tied, sharded in [("f32", "F32", False, False),
                                            ("tied", "F32", True, True),
                                            ("f16", "F16", False, True),
                                            ("bf16", "BF16", False, False),
                                            ("f64", "F64", False, False)]:
            source, out = root/label, root/(label+"-out")
            cfg, tensors = fixture(source, tied=tied, sharded=sharded, dtype=dtype)
            original = {p.name: p.read_bytes() for p in source.iterdir()}
            run(converter, "--in", source, "--inspect-only")
            assert not out.exists()
            run(converter, "--in", source, "--out", out, "--seq-len", 6, "--compile", "--validate-native")
            report = json.loads((out/"report.json").read_text())
            assert report["native_load_validated"] and report["architecture_only_mpk"]
            assert (out/"original-tokenizer.json").read_bytes() == original["tokenizer.json"]
            assert {p.name: p.read_bytes() for p in source.iterdir()} == original
            native = load(out/"weights.safetensors")
            assert "model/architecture_json" not in native
            assert ("causal_lm/lm_head/weights" not in native) == tied
            # Exact byte permutation/packing, beyond merely matching element counts.
            src_tensors = {}
            for p in source.glob("*.safetensors"):
                src_tensors.update(load(p))
            for block in report["mapping"]:
                expected = bytearray()
                for part in block["parts"]:
                    entry, raw = src_tensors[part["source"]]
                    if part["transform"] == "identity":
                        expected.extend(raw)
                    else:
                        heads = 2 if ".q_proj." in part["source"] else 1
                        hd = part["shape"][0] // heads
                        width = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}[dtype] * 8
                        for h in range(heads):
                            for j in range(hd//2):
                                for row in (h*hd+j, h*hd+j+hd//2):
                                    expected.extend(raw[row*width:(row+1)*width])
                assert native[block["target"]][1] == expected
            ids = [0, 3, 5, 7]  # Nonzero PAD embedding, multi-position RoPE, GQA.
            ids_path, logits_path = root/"ids.json", root/"logits.json"
            ids_path.write_text(json.dumps(ids))
            expected = reference(cfg, tensors, ids)
            for architecture in ("architecture.mpk", "architecture.mpk.bin"):
                run(probe, "--architecture", out/architecture, "--weights", out/"weights.safetensors",
                    "--ids-json", ids_path, "--out", logits_path)
                actual = json.loads(logits_path.read_text())["last_logits"]
                error = max(abs(a-b) for a, b in zip(actual, expected))
                assert error < 2e-5, (label, architecture, error, actual, expected)
            if label == "f32":
                # Invalid input must be diagnosed before attempting to load weights.
                for payload, message in [({"tokenizer_class": "LlamaTokenizer"}, "expects a JSON array"),
                                         ([], "empty prompt"), ([0]*7, "prompt has 7 tokens"),
                                         ([999], "invalid token ID")]:
                    bad_ids=root/"bad-ids.json"
                    bad_ids.write_text(json.dumps(payload))
                    msg=run(probe, "--architecture", out/"architecture.mpk", "--weight", root/"missing-weights",
                            "--ids-json", bad_ids, "--out", logits_path, success=False)
                    assert message in msg, msg
                run(probe, "--architecture", out/"architecture.mpk", "--weights", out/"weights.safetensors",
                    "--ids-json", ids_path, "--out", logits_path, "--max-new-tokens", 2)
                result = json.loads(logits_path.read_text())
                generated = []
                for _ in range(2):
                    scores = reference(cfg, tensors, ids + generated)
                    generated.append(max(range(len(scores)), key=scores.__getitem__))
                assert result["generated_ids"] == generated
                assert result["all_ids"] == ids + generated
            print(f"PASS {label}: exact weight bytes and native logits (max error {error:.3g})")
            msg = run(converter, "--in", source, "--out", out, success=False)
            assert "output already exists" in msg
        # Configuration incompatibilities and corrupted tensor layout must fail before publishing.
        source = root/"f32"
        config_path = source/"config.json"
        original_config = json.loads(config_path.read_text())
        for patch, reason in [(dict(rope_scaling={"rope_type": "llama3", "factor": 8}), "scaled RoPE"),
                              (dict(model_type="stable-diffusion"), "only model_type=llama"),
                              (dict(auto_map={"AutoModelForCausalLM": "custom.Model"}), "custom remote model code"),
                              (dict(attention_bias=True), "biases"),
                              (dict(head_dim=6), "custom head_dim")]:
            config_path.write_text(json.dumps({**original_config, **patch}))
            out = root/"rejected"
            msg = run(converter, "--in", source, "--out", out, success=False)
            assert reason in msg, msg
            assert not out.exists() and not list(root.glob("rejected.partial-*"))
        config_path.write_text(json.dumps(original_config))
        valid_weights = (source/"model.safetensors").read_bytes()
        _, tensors = fixture(root/"rejections-source")
        for variant, reason in [("missing", "missing tensor"), ("extra", "unmapped source tensor"),
                                ("shape", "shape mismatch"), ("tied", "lm_head differs")]:
            altered = dict(tensors)
            if variant == "missing":
                del altered["model.norm.weight"]
            elif variant == "extra":
                altered["unused.weight"] = ([2], [1., 2.])
            elif variant == "shape":
                # Same numel, wrong semantic layout: must be rejected.
                altered["model.layers.0.self_attn.k_proj.weight"] = (
                    [8, 4], tensors["model.layers.0.self_attn.k_proj.weight"][1])
            else:
                config_path.write_text(json.dumps({**original_config, "tie_word_embeddings": True}))
            save(source/"model.safetensors", altered)
            msg = run(converter, "--in", source, "--out", root/"invalid-weights", success=False)
            assert reason in msg, msg
            assert not (root/"invalid-weights").exists()
            config_path.write_text(json.dumps(original_config))
        (source/"model.safetensors").write_bytes(valid_weights)
        weights = source/"model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-4])
        msg = run(converter, "--in", source, "--out", root/"corrupt", success=False)
        assert "invalid offsets/size" in msg
        assert not (root/"corrupt").exists()
        shard_source = root/"tied"
        index_path = shard_source/"model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        first = next(iter(index["weight_map"]))
        index["weight_map"][first] = "../outside.safetensors"
        index_path.write_text(json.dumps(index))
        msg = run(converter, "--in", shard_source, "--out", root/"unsafe", success=False)
        assert "unsafe shard name" in msg
        assert not (root/"unsafe").exists()
        print("PASS unsupported configs, missing/extra/misshaped weights, inconsistent tying, existing output, corrupt payload, unsafe shard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="Use a specific built Mimir instead of run_mimir.sh")
    options = parser.parse_args()
    if options.binary:
        LAUNCHER = [str(Path(options.binary).resolve())]
    main()
