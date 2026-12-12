#!/usr/bin/env python3
"""Native CPU vs TPU fusion compiler on JAX CPU; no TPU hardware claim."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import jax

worker=Path(__file__).resolve().parents[1]/"src/runtimes/tpu/worker.py"
spec=importlib.util.spec_from_file_location("fusion_worker",worker)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
engine=m.Engine(jax.devices("cpu")[0])

def close(actual,expected):
    np.testing.assert_allclose(np.asarray(actual).reshape(-1),expected,rtol=4e-4,atol=3e-5)

with tempfile.TemporaryDirectory() as tmp:
    fixture=Path(tmp)/"fixtures.json"
    subprocess.run([sys.argv[1],"--tpu-fixture",str(fixture)],check=True)
    cases=json.loads(fixture.read_text())
    assert len(cases)==25
    for case in cases:
        layers=case["layers"]
        arrays=[np.asarray(a,np.float32) for a in [case["input"],*case["weights"]]]
        for retain in (True,False):
            _,result=engine.execute(dict(command="fusion_forward",layers=layers,retain=retain,training=True),arrays)
            expected=case["outputs"] if retain else case["outputs"][-1:]
            assert len(result)==len(expected)
            for a,b in zip(result,expected):close(a,b)
        if case["dx"]:
            saved=[case["input"],*case["outputs"][:-1]]
            _,result=engine.execute(dict(command="fusion_backward",layers=layers),
                                   [np.asarray(a,np.float32) for a in [case["gradient"],*saved]])
            close(result[0],case["dx"])
    for types,value in [(["Exp","Tanh"],1000.),(["LogAbs","Sign"],0.)]:
        layers=[dict(type=t) for t in types]
        try:engine.execute(dict(command="fusion_forward",layers=layers,retain=False,training=True),
                           [np.asarray([value],np.float32),np.empty(0,np.float32),np.empty(0,np.float32)])
        except ValueError:pass
        else:raise AssertionError("hidden non-finite intermediate accepted")
    try:engine.execute(dict(command="fusion_backward",layers=[dict(type=t) for t in ("Sign","Exp")]),
                       [np.asarray([np.finfo(np.float32).max],np.float32),np.asarray([.5],np.float32),np.asarray([1.],np.float32)])
    except ValueError:pass
    else:raise AssertionError("hidden intermediate gradient overflow accepted")
    for types in (["ReLU","Softmax"],["Dropout","ReLU"],["Linear","ReLU"]):
        try:engine.execute(dict(command="fusion_backward",layers=[dict(type=t) for t in types]),
                           [np.ones(3,np.float32)]*3)
        except ValueError:pass
        else:raise AssertionError("unsafe backward program accepted")
print("TPU_FUSION_REFERENCE_OK 25 native CPU fixtures, forward/backward, boundaries; CPU reference only",file=sys.stderr)
