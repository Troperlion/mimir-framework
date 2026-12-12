#!/usr/bin/env python3
"""CPU reference only: producer epilogues through the real XLA compiler."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import jax

path=Path(__file__).resolve().parents[1]/"src/runtimes/tpu/worker.py"
spec=importlib.util.spec_from_file_location("producer_worker",path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
engine=m.Engine(jax.devices("cpu")[0])
with tempfile.TemporaryDirectory() as tmp:
    fixture=Path(tmp)/"producers.json"
    subprocess.run([sys.argv[1],"--fixtures",str(fixture)],check=True)
    cases=json.loads(fixture.read_text())
    assert len(cases)==26
    for case in cases:
        for retain in (True,False):
            arrays=[np.asarray(a,np.float32) for a in [*case["inputs"],*case["weights"]]]
            _,actual=engine.execute(dict(command="fusion_forward",layers=case["layers"],retain=retain,
                                        training=case["training"],producer_inputs=len(case["inputs"])),arrays)
            expected=case["outputs"] if retain else case["outputs"][-1:]
            for a,b in zip(actual,expected):
                np.testing.assert_allclose(np.asarray(a).reshape(-1),b,rtol=4e-4,atol=5e-5,
                                           err_msg=case["layers"][0]["type"])
print("TPU_PRODUCER_FUSION_REFERENCE_OK 26 cases conv/norm/attention; CPU reference only",file=sys.stderr)
