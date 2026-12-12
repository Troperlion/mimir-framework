"""Optional interop check: pip install onnx onnxruntime numpy.

Usage: python3 scripts/python/tests/test_onnx_interop.py build/Tests/SerializationTest.Onnx
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

with tempfile.TemporaryDirectory(prefix="mimir-onnx-") as temporary:
    exported = Path(temporary) / "export.onnx"
    external = Path(temporary) / "external.onnx"
    # External Gemm uses the other matrix orientation and float_data storage.
    weights = helper.make_tensor("W", TensorProto.FLOAT, [3, 2],
                                 [-.2, .4, 0, .6, .2, .8])
    bias = numpy_helper.from_array(np.array([1, 1.2], dtype=np.float32), "B")
    graph = helper.make_graph([
        helper.make_node("Gemm", ["X", "W", "B"], ["Y"]),
        helper.make_node("Relu", ["Y"], ["Z"]),
    ], "external", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 3])],
       [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, 2])], [weights, bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, external)
    subprocess.run([sys.argv[1]], check=True, env={**os.environ, "OMP_NUM_THREADS": "1",
                   "MIMIR_ONNX_TEST_EXPORT": str(exported), "MIMIR_ONNX_TEST_IMPORT": str(external)})
    onnx.checker.check_model(str(exported), full_check=True)
    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    x = np.array([[1, 2, 3], [3, 2, 1]], dtype=np.float32)
    actual = session.run(None, {"input": x})[0]
    np.testing.assert_allclose(actual, np.maximum(x @ np.array([[-.2, .4], [0, .6], [.2, .8]],
                               dtype=np.float32) + [1, 1.2], 0), atol=1e-6)
    print("ONNX_CHECKER_RUNTIME_EXTERNAL_IMPORT_OK")
