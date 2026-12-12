#!/usr/bin/env python3
"""Exercise native on-policy RL, its effect on reward, and exact checkpoint resume."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
           MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1", MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")


def tensors(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*")
            if p.is_file() and p.suffix not in {".json", ".txt", ".md"}}


def check(work):
    corpus = work / "corpus.txt"
    corpus.write_text("a b c a b c a b c " * 30)
    examples = work / "rl.json"
    task = dict(id="learn-b", split="train", prompt="a", choices=[" b", " c"], answer=0)
    examples.write_text(json.dumps([task]))
    validation = work / "validation.json"
    validation.write_text(json.dumps([dict(id="held-out", category="knowledge", prompt="c",
                                           choices=[" a", " b"], answer=1)]))

    def train(name, epochs=6, every=1, resume=None, source=examples, optimizer="sgd", zero=False, expect=True, mode="choice", budget=2, new_phase=False, accuracy=False, reference_weight=1):
        directory = work / name
        args = [str(ROOT / "run_mimir.sh"), "--lua", "scripts/lua/training/train_causal_lm.lua", "--",
                "--corpus", str(corpus), "--checkpoint-dir", str(directory),
                "--tokenizer", str(directory / "tokenizer.json"), "--steps", "10", "--epochs", str(epochs),
                "--vocab-size", "128", "--bpe-merges", "1", "--seq-len", "8", "--d-model", "8",
                "--layers", "1", "--heads", "2", "--kv-heads", "1", "--mlp-hidden", "16", "--latent-dim", "4",
                "--optimizer", optimizer, "--lr", "0.02" if optimizer == "sgd" else "0.001",
                "--weight-decay", "0", "--warmup-steps", "0", "--seed", "42", "--no-viz",
                "--validation-probes", str(validation), "--validation-preview-items", "0",
                "--override", "training.validate_every_steps=20", "--override", "training.validate_items=1",
                "--override", "training.decay_strategy=none", "--rl", "--rl-examples", str(source),
                "--rl-every-steps", str(every), "--rl-scale", "1",
                "--rl-mode", mode, "--rl-max-new-tokens", str(budget),
                "--rl-accuracy-first", str(accuracy).lower(), "--rl-reference-weight", str(reference_weight)]
        if new_phase:
            args += ["--rl-new-phase"]
        if resume:
            args += ["--resume-from", str(resume)]
        if zero:
            args += ["--rl-reward-correct", "0", "--rl-penalty-incorrect", "0",
                     "--rl-penalty-repetition", "0", "--rl-penalty-empty", "0"]
        result = subprocess.run(args, cwd=ROOT, env=ENV, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        assert (result.returncode == 0) == expect, result.stdout
        if not expect:
            return result.stdout
        rows = [json.loads(line) for line in (directory / "reinforcement_metrics.jsonl").read_text().splitlines()]
        return directory, rows

    continuous, rows = train("continuous")
    assert len(rows) == 60 and [row["step"] for row in rows] == list(range(1, 61))
    assert all(row["algorithm"] == "reinforce_choice_v1" and row["id"] == "learn-b" for row in rows)
    initial, final = rows[0]["probabilities"][0], rows[-1]["probabilities"][0]
    assert final > initial + 0.05, (initial, final)
    assert sum(row["probabilities"][0] for row in rows[-10:]) > sum(row["probabilities"][0] for row in rows[:10])
    assert any(row["advantage"] != 0 for row in rows)
    assert all(row["selected"] in (0, 1) and row["reward"] in (-1, 1) for row in rows)
    assert tensors(continuous / "epoch_0001") != tensors(continuous / "final"), "RL did not update weights"
    resumed, later = train("resumed", resume=continuous / "epoch_0003")
    assert later == rows[30:], "RL sampling/metrics changed after resume"
    assert tensors(resumed / "final") == tensors(continuous / "final"), "RL resume changed weights"
    training = json.loads((resumed / "final/model/training.json").read_text())
    assert training["step"] == 60 and training["loop"]["rl_updates"] == 60
    assert training["loop"]["rl_policy_signature"]
    heldout = [json.loads(line) for line in (continuous / "validation_metrics.jsonl").read_text().splitlines()]
    assert all(row["reward_assessment"]["evaluation_only"] for row in heldout)
    assert all(row["probes"][0]["id"] == "held-out" for row in heldout)

    mixed, updates = train("adamw-mixed", epochs=2, every=2, optimizer="adamw")
    assert [row["step"] for row in updates] == list(range(2, 21, 2))
    mixed_resume, resumed_updates = train("adamw-resumed", epochs=2, every=2, optimizer="adamw",
                                          resume=mixed / "epoch_0001")
    assert resumed_updates == updates[5:]
    assert tensors(mixed / "final") == tensors(mixed_resume / "final")
    _, neutral = train("neutral", epochs=1, zero=True)
    assert all(row["advantage"] == 0 and row["policy_loss"] == 0 for row in neutral)
    assert max(row["probabilities"][0] for row in neutral) - min(row["probabilities"][0] for row in neutral) < 1e-6

    overlap = work / "overlap.json"
    overlap.write_text(json.dumps([{**task, "prompt": "c"}]))
    assert "overlaps the validation" in train("invalid-overlap", source=overlap, expect=False)
    changed = work / "changed.json"
    changed.write_text(json.dumps([{**task, "answer": 1}]))
    assert "changed on resume" in train("invalid-policy-change", source=changed,
                                        resume=continuous / "epoch_0003", expect=False)
    free_source = work / "free.json"
    free_source.write_text(json.dumps([dict(id="free-b", split="train", prompt="a", reference=" b")]))
    free, trajectories = train("free", epochs=20, source=free_source, mode="free")
    assert len(trajectories) == 200
    assert all(row["algorithm"] == "reinforce_free_v1" and "selected" not in row for row in trajectories)
    assert any(row["gradient_norm"] > 0 for row in trajectories)
    assert len({tuple(row["sampled_tokens"]) for row in trajectories}) > 2, "free RL selected from fixed choices"
    assert all(row["content_token_policy"] == "control_only_v2" for row in trajectories)
    for row in trajectories:
        assert len(row["sampled_tokens"]) == len(row["token_log_probabilities"]) <= 2
        assert all(value <= 0 for value in row["token_log_probabilities"])
        assert abs(row["policy_loss"] + row["scale"] * row["advantage"] * sum(row["token_log_probabilities"])) < 1e-6
    first_reward = sum(row["reward"] for row in trajectories[:40]) / 40
    last_reward = sum(row["reward"] for row in trajectories[-40:]) / 40
    # With the full text action domain, 200 unanchored samples need not discover
    # the exact answer. Learning is checked below with supervised reference gradients.
    free_resume, following = train("free-resumed", epochs=20, source=free_source, mode="free",
                                   resume=free / "epoch_0010")
    assert following == trajectories[100:], "free RL changed sampled trajectories on resume"
    assert tensors(free_resume / "final") == tensors(free / "final")
    _, free_neutral = train("free-neutral", epochs=1, source=free_source, mode="free", zero=True)
    assert all(row["gradient_norm"] == 0 and row["advantage"] == 0 for row in free_neutral)
    assert "changed on resume" in train("free-invalid-policy", epochs=20, source=free_source, mode="free",
                                         budget=3, resume=free / "epoch_0010", expect=False)
    free_adamw, adamw_trajectories = train("free-adamw", epochs=2, every=2, optimizer="adamw", source=free_source, mode="free")
    free_adamw_resume, adamw_following = train("free-adamw-resume", epochs=2, every=2, optimizer="adamw", source=free_source,
                                             mode="free", resume=free_adamw / "epoch_0001")
    assert adamw_following == adamw_trajectories[5:]
    assert tensors(free_adamw / "final") == tensors(free_adamw_resume / "final")
    phase, phase_rows = train("free-new-phase", epochs=6, source=free_source, mode="free", new_phase=True,
                              resume=continuous / "epoch_0003")
    assert phase_rows[0]["step"] == 31 and phase_rows[0]["algorithm"] == "reinforce_free_v1"
    phase_state = json.loads((phase / "final/model/training.json").read_text())
    assert phase_state["step"] == 60 and phase_state["loop"]["rl_phase"] == 1
    assert phase_state["loop"]["rl_updates"] == 30
    anchored, anchored_rows = train("free-accuracy", epochs=4, source=free_source, mode="free", accuracy=True)
    assert all(row["algorithm"] == "reinforce_free_accuracy_v2" for row in anchored_rows)
    for row in anchored_rows:
        if (not row["score_assessment"]["exact_match"] and
                row["score_assessment"]["quality"] <= row["baseline_assessment"]["quality"]):
            assert row["advantage"] <= 0, row
        assert row["reference_weight"] == 1 and row["reference_cross_entropy"] > 0
    assert sum(row["reference_cross_entropy"] for row in anchored_rows[-10:]) < sum(
        row["reference_cross_entropy"] for row in anchored_rows[:10])
    anchored_resume, anchored_following = train("free-accuracy-resume", epochs=4, source=free_source,
        mode="free", accuracy=True, resume=anchored / "epoch_0002")
    assert anchored_following == anchored_rows[20:]
    assert tensors(anchored_resume / "final") == tensors(anchored / "final")
    assert "changed on resume" in train("free-accuracy-invalid", epochs=20, source=free_source, mode="free",
        accuracy=True, resume=free / "epoch_0010", expect=False)
    punctuation_source = work / "free-punctuation.json"
    punctuation_source.write_text(json.dumps([dict(id="free-dot", split="train", prompt="a", reference=".")]))
    punctuated, punctuation_rows = train("free-punctuation", epochs=6, source=punctuation_source,
        mode="free", accuracy=True)
    tokenizer = json.loads((punctuated / "final/tokenizer/tokenizer.json").read_text())
    dot_id = tokenizer["vocab"]["."]
    assert all(row["reference"] == "." and row["content_token_policy"] == "control_only_v2" for row in punctuation_rows)
    assert any(dot_id in row["sampled_tokens"] for row in punctuation_rows)
    assert any(row["score_assessment"]["exact_match"] for row in punctuation_rows)
    punctuated_resume, punctuation_following = train("free-punctuation-resume", epochs=6,
        source=punctuation_source, mode="free", accuracy=True, resume=punctuated / "epoch_0003")
    assert punctuation_following == punctuation_rows[30:]
    assert tensors(punctuated_resume / "final") == tensors(punctuated / "final")
    # Old RL signatures must not silently reuse a different action/reward domain.
    stale_checkpoint = work / "old-token-policy"
    import shutil
    shutil.copytree(punctuated / "epoch_0003", stale_checkpoint)
    state_file = stale_checkpoint / "model/training.json"
    state = json.loads(state_file.read_text())
    state["loop"]["rl_policy_signature"] = "legacy-special-token-domain"
    state_file.write_text(json.dumps(state))
    assert "changed on resume" in train("free-punctuation-policy-reject", epochs=6,
        source=punctuation_source, mode="free", accuracy=True, resume=stale_checkpoint, expect=False)
    print("CAUSAL_PUNCTUATION_RL_OK reference_preserved generated_exact punctuation_resume")
    print("CAUSAL_ACCURACY_FIRST_OK no_wrong_positive_advantage reference_learning exact_resume")
    print(f"CAUSAL_FREE_REINFORCEMENT_OK reward={first_reward:.4f}->{last_reward:.4f} "
          "sampled_sequences, neutral_advantage, exact_resume, explicit_phase_transition")
    print(f"CAUSAL_REINFORCEMENT_OK p_correct={initial:.5f}->{final:.5f} "
          "real_weight_updates, neutral_rewards, independent_validation, SGD/AdamW exact resume")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mimir-causal-rl-") as folder:
        check(Path(folder))
