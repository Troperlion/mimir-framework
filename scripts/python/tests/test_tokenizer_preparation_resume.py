#!/usr/bin/env python3
"""Kill the native tokenizer mid-document; resume without duplicate counts/IDs."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import struct
import sqlite3
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
LUA = '''
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local MPK=dofile(ROOTWORK.."/scripts/lua/modules/mpk.lua")
local opts=Args.parse(arg)
assert(Mimir.Model.create("causal_lm",{
  vocab_size=tonumber(opts.vocab) or 512,seq_len=8,d_model=8,num_layers=1,num_heads=2,num_kv_heads=1,mlp_hidden=16,
  latent_dim=0,local_conv_kernel=0,dataset_profile="plain",dataset_block_bytes=1024,
  checkpoint_dir=opts.cache,tokenizer_threads=64,bpe_threads=64,tokenizer_cache_seconds=0,
  tokenizer_cache_enabled=opts.enabled=="yes",validate_every_steps=0,validation_holdout=false,
}))
assert(Mimir.Model.causal_lm_prepare_corpus(opts.dataset,opts.tokenizer,80,7))
assert(MPK.write_text_file(opts.metadata,MPK.encode_json(Mimir.Model.get_config())))
print("TOKENIZER_PREPARATION_FINISHED")
'''


def header(path):
    try:
        with path.open("rb") as f:
            if f.read(8) != b"MIMTOKP1":
                return None
            n, = struct.unpack("<Q", f.read(8))
            return json.loads(f.read(n))
    except (OSError, ValueError, struct.error):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=str(ROOT/"bin/mimir"))
    args = parser.parse_args()
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
           "MIMIR_DISABLE_ROCM": "1", "MIMIR_DISABLE_OPENCL": "1", "MIMIR_DISABLE_VULKAN": "1"}
    with tempfile.TemporaryDirectory(prefix="mimir-tokenizer-resume-") as tmp:
        root = Path(tmp)
        script = root/"prepare.lua"
        script.write_text(LUA)
        dataset = root/"dataset"
        dataset.mkdir()
        unit = " ".join(f"mot{i}alphabetΩ" for i in range(1000)) + "\n"
        entries = []
        for i in range(3):
            data = (unit*160).encode()
            name = f"train-{i}.txt"
            (dataset/name).write_bytes(data)
            entries.append(dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        index = dict(schema="mimir.dataset_index", version=1, default_profile="plain",
                     profiles=dict(plain=dict(format="plain_utf8", splits=dict(train=entries, validation=[], test=[]))))
        (dataset/"dataset.index.json").write_text(json.dumps(index))

        def command(label, enabled, vocab=512):
            return [str(Path(args.binary).resolve()), "--lua", str(script), "--",
                    "--dataset", str(dataset), "--cache", str(root/label),
                    "--tokenizer", str(root/label/"tokenizer.json"),
                    "--metadata", str(root/(label+".json")), "--enabled", enabled, "--vocab", str(vocab)]

        cache_dir = root/"resumed"
        log = root/"killed.log"
        with log.open("w") as output:
            process = subprocess.Popen(command("resumed", "yes"), cwd=ROOT, env=env, stdout=output, stderr=output)
            try:
                deadline = time.monotonic()+60
                snapshot = None
                while time.monotonic()<deadline and process.poll() is None:
                    snapshot = header(cache_dir/"tokenizer-preparation.buffer")
                    if snapshot and snapshot["phase"]=="scan" and snapshot["offset"]>0:
                        assert snapshot["count_entries"] == 0, "completed counts retained in snapshot RAM dictionary"
                        assert snapshot["journal_bytes"] > 8
                        process.kill()
                        process.wait(timeout=10)
                        break
                    time.sleep(0.002)
                else:
                    raise AssertionError("did not observe mid-document checkpoint\n"+log.read_text())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
        assert not (cache_dir/"tokenizer.json").exists(), "killed too late"
        for label, enabled in [("resumed", "yes"), ("baseline", "no")]:
            result = subprocess.run(command(label, enabled), cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
            assert result.returncode==0, result.stdout+result.stderr
            if enabled=="yes":
                assert "BPE sur disque" in result.stdout, result.stdout+result.stderr
                assert "workers du scan libérés avant BPE" in result.stdout, result.stdout+result.stderr
                assert "low-memory workers=8" in result.stderr, result.stdout+result.stderr
                assert not list((root/label).glob("*.bpe.sqlite*")), "completed BPE index was not cleaned"
        expected = json.loads((root/"baseline/tokenizer.json").read_text())
        actual = json.loads((cache_dir/"tokenizer.json").read_text())
        assert actual==expected, "resumed tokenizer differs from uninterrupted reference"
        metadata = json.loads((root/"resumed.json").read_text())
        assert metadata["tokenizer_scan_threads"]==8, metadata
        assert metadata["tokenizer_bpe_threads"]==8, metadata
        assert metadata["tokenizer_scan_block_bytes"]==64*1024
        assert metadata["tokenizer_scan_max_jobs"]==8
        assert metadata["tokenizer_scan_max_input_bytes"]==1024*1024
        assert json.loads((root/"resumed.json").read_text())["tokenizer_cache_resumed"]
        # Kill the real causal preparation after its disk BPE tokenizer has
        # diverged from the parent scan snapshot, then recover both atomically.
        bpe_cache = root/"bpe-resumed"
        with (root/"bpe-killed.log").open("w") as output:
            process = subprocess.Popen(command("bpe-resumed", "yes"), cwd=ROOT, env=env, stdout=output, stderr=output)
            observed = None
            try:
                deadline = time.monotonic()+60
                while time.monotonic()<deadline and process.poll() is None:
                    database = bpe_cache/"tokenizer-preparation.buffer.bpe.sqlite"
                    try:
                        with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True, timeout=0.1)) as connection:
                            row = connection.execute("SELECT value FROM meta WHERE id=1").fetchone()
                        state = json.loads(row[0]) if row else None
                    except (sqlite3.Error, ValueError):
                        state = None
                    if state and state["phase"]=="apply" and state["learned"]>=1:
                        observed = state
                        process.kill()
                        process.wait(timeout=10)
                        break
                    time.sleep(0.001)
                assert observed, "did not observe an active BPE merge\n"+(root/"bpe-killed.log").read_text()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
        result = subprocess.run(command("bpe-resumed", "yes"), cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode==0, result.stdout+result.stderr
        assert "reprise phase=" in result.stderr, result.stdout+result.stderr
        assert json.loads((bpe_cache/"tokenizer.json").read_text())==expected
        assert not list(bpe_cache.glob("*.bpe.sqlite*")), "resumed BPE index was not cleaned"
        result = subprocess.run(command("resumed", "yes"), cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode==0, result.stdout+result.stderr
        assert json.loads((root/"resumed.json").read_text())["tokenizer_cache_resumed"], "finished tokenizer cache not reused\n"+result.stdout+result.stderr
        assert json.loads((cache_dir/"tokenizer.json").read_text())==expected
        # A BPE tokenizer can grow beyond the original capacity. Rerunning the
        # same command must preserve it, with and without its preparation cache.
        for attempt in range(4):
            result = subprocess.run(command("grown", "yes", 64), cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
            assert result.returncode==0, result.stdout+result.stderr
            grown = root/"grown/tokenizer.json"
            metadata = json.loads((root/"grown.json").read_text())
            if attempt==0:
                grown_bytes = grown.read_bytes()
                grown_mtime = grown.stat().st_mtime_ns
                grown_vocab = metadata["vocab_size"]
                assert grown_vocab>64, metadata
            else:
                assert metadata["tokenizer_reused"] and not metadata["tokenizer_bpe_updated"], metadata
                assert not metadata["tokenizer_updated"], metadata
                assert metadata["vocab_size"]==grown_vocab
                assert grown.read_bytes()==grown_bytes and grown.stat().st_mtime_ns==grown_mtime
                assert "BPE sur disque" not in result.stdout
                assert "tokenizer dataset scan " not in result.stdout or "[tampon]" in result.stdout
                if attempt==1:
                    assert metadata["tokenizer_cache_resumed"], result.stdout+result.stderr
                else:
                    assert metadata["tokenizer_scan_skipped"] and metadata["tokenizer_scan_bytes"]==0, metadata
                    assert header(root/"grown/tokenizer-preparation.buffer")["scan_verified"] is False
                    if attempt==3:
                        assert metadata["tokenizer_cache_resumed"], metadata
            if attempt==1:
                # Reproduce a missing/overwritten preparation cache while the
                # completed tokenizer is still valid and authoritative.
                (root/"grown/tokenizer-preparation.buffer").unlink()
        os.utime(dataset/"train-2.txt", None)
        result = subprocess.run(command("resumed", "yes"), cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode==0, result.stdout+result.stderr
        assert not json.loads((root/"resumed.json").read_text())["tokenizer_cache_resumed"]
        print("TOKENIZER_PREPARATION_RESUME_OK SIGKILL mid-file and mid-BPE, disk counts, identical vocabulary/merges, ready-cache reuse, changed input rejected")


if __name__ == "__main__":
    main()
