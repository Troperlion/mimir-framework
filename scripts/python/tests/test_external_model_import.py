#!/usr/bin/env python3
"""Check external ONNX/SafeTensors reconstruction through the native Lua API.

Usage: python3 scripts/python/tests/test_external_model_import.py --binary build/bin/mimir
Dependencies: onnx, onnxruntime, numpy. No PyTorch or safetensors package is used.
All fixtures and result files live in a temporary directory.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[3]
LUA = r'''
local request = read_json(arg[1])
local ok, err = Mimir.Serialization.load(request.path)
if not ok then
    write_json(arg[2], {loaded=false, error=tostring(err)})
    print("EXTERNAL_NATIVE_LOAD_REJECTED")
    return
end
local output, forward_err = Mimir.Model.forward(request.input, false)
if not output then error(forward_err) end
local layers = {}
for i, layer in ipairs(Mimir.Model.get_layers()) do
    layers[i] = {name=layer.name, type=layer.type}
end
write_json(arg[2], {loaded=true, output=output, config=Mimir.Model.get_config(), layers=layers})
print("EXTERNAL_NATIVE_LOAD_OK")
'''


def write_safetensors(path, tensors, metadata=None):
    """Write official tensor descriptors/raw payload, independently of Mimir."""
    header, payload = {}, bytearray()
    if metadata:
        header["__metadata__"] = metadata
    tags = {np.dtype('float16'): 'F16', np.dtype('float32'): 'F32',
            np.dtype('float64'): 'F64', np.dtype('int64'): 'I64'}
    for name, value in tensors.items():
        value = np.asarray(value)
        raw = value.astype(value.dtype.newbyteorder('<')).tobytes(order='C')
        header[name] = {"dtype": tags[value.dtype], "shape": list(value.shape),
                        "data_offsets": [len(payload), len(payload)+len(raw)]}
        payload.extend(raw)
    encoded = json.dumps(header, ensure_ascii=False, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


def model(nodes, input_shape, output_shape, initializers=(), dtype=TensorProto.FLOAT):
    graph = helper.make_graph(nodes, 'foreign_model',
        [helper.make_tensor_value_info('X', dtype, input_shape)],
        [helper.make_tensor_value_info('Y', dtype, output_shape)], list(initializers))
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=13)


class Runner:
    def __init__(self, binary, temporary):
        self.binary, self.root = binary, Path(temporary)
        self.script = self.root/'load_external.lua'
        self.script.write_text(LUA)
        self.count = 0
        self.environment = {**os.environ, 'ROOTWORK': str(ROOT), 'OMP_NUM_THREADS': '1',
                            'MIMIR_DISABLE_CUDA': '1', 'MIMIR_DISABLE_ROCM': '1',
                            'MIMIR_DISABLE_VULKAN': '1', 'MIMIR_DISABLE_OPENCL': '1'}

    def directory(self, name):
        directory = self.root/name
        directory.mkdir()
        return directory

    def native(self, path, value):
        request, response = path.parent/'request.json', path.parent/'response.json'
        request.write_text(json.dumps({'path': str(path), 'input': np.asarray(value).reshape(-1).tolist()}))
        response.unlink(missing_ok=True)
        result = subprocess.run([str(self.binary), '--lua', str(self.script), str(request), str(response)],
                                cwd=ROOT, env=self.environment, text=True, capture_output=True, timeout=90)
        log = result.stdout + result.stderr
        (path.parent/'native.log').write_text(log)
        if result.returncode or not response.is_file():
            raise AssertionError(f'{path.name}: native execution did not produce a result\n{log}')
        answer = json.loads(response.read_text())
        marker = 'EXTERNAL_NATIVE_LOAD_OK' if answer.get('loaded') else 'EXTERNAL_NATIVE_LOAD_REJECTED'
        if marker not in log:
            raise AssertionError(f'{path.name}: missing native success/error marker\n{log}')
        return answer

    def equal(self, name, path, value, expected, *, atol=1e-5, rtol=1e-5):
        answer = self.native(path, value)
        if not answer.get('loaded'):
            raise AssertionError(f'{name}: rejected: {answer.get("error")}')
        actual = np.asarray(answer['output'], dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64).reshape(-1)
        if actual.shape != expected.shape:
            raise AssertionError(f'{name}: output shape {actual.shape} != {expected.shape}')
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=name)
        if not isinstance(answer.get('layers'), list) or not answer['layers']:
            raise AssertionError(f'{name}: no reconstructed native layers')
        self.count += 1
        print(f'{name}: reconstructed {len(answer["layers"])} layers; numerical output OK', flush=True)
        return answer

    def rejected(self, name, path, value, tokens=()):
        answer = self.native(path, value)
        if answer.get('loaded') or not answer.get('error'):
            raise AssertionError(f'{name}: unsupported/ambiguous model was silently accepted')
        message = answer['error'].lower()
        if tokens and not any(token.lower() in message for token in tokens):
            raise AssertionError(f'{name}: diagnostic omits the cause: {answer["error"]}')
        self.count += 1
        print(f'{name}: explicit rejection OK', flush=True)

    def onnx(self, name, source, value, *, ordered_reference=None, atol=1e-5):
        directory = self.directory(name)
        path = directory/'model.onnx'
        # A foreign file with unordered nodes deliberately violates the checker
        # ordering rule: the importer is expected to sort its dependencies.
        reference = ordered_reference if ordered_reference is not None else source
        onnx.checker.check_model(reference, full_check=True)
        onnx.save(source, path)
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 1
        settings.inter_op_num_threads = 1
        session = ort.InferenceSession(reference.SerializeToString(), sess_options=settings,
                                       providers=['CPUExecutionProvider'])
        expected = session.run(None, {'X': value})[0]
        return self.equal(name, path, value, expected, atol=atol, rtol=atol)


def run(binary, temporary):
    runner = Runner(binary, temporary)
    weight = np.array([[.25, -.5], [1.5, .25], [-.75, .5]], dtype=np.float32)
    bias = np.array([.125, -.25], dtype=np.float32)
    x = np.array([[.25, -1.5, 2.25], [-.5, .75, .125]], dtype=np.float32)
    affine = model([
        helper.make_node('MatMul', ['X', 'W'], ['product'], name='foreign_dense'),
        helper.make_node('Add', ['product', 'B'], ['biased'], name='foreign_bias'),
        helper.make_node('Relu', ['biased'], ['Y'], name='foreign_relu'),
    ], [2, 3], [2, 2], [numpy_helper.from_array(weight, 'W'), numpy_helper.from_array(bias, 'B')])
    runner.onnx('onnx_matmul_add_relu', affine, x)
    dynamic_batch = copy.deepcopy(affine)
    for value_info in [dynamic_batch.graph.input[0], dynamic_batch.graph.output[0]]:
        dimension = value_info.type.tensor_type.shape.dim[0]
        dimension.ClearField('dim_value')
        dimension.dim_param = 'batch'
    runner.onnx('onnx_dynamic_batch', dynamic_batch, x)
    unordered = copy.deepcopy(affine)
    del unordered.graph.node[:]
    unordered.graph.node.extend(reversed(affine.graph.node))
    runner.onnx('onnx_unordered_nodes', unordered, x, ordered_reference=affine)

    residual = model([
        helper.make_node('Relu', ['X'], ['positive']),
        helper.make_node('Tanh', ['X'], ['bounded']),
        helper.make_node('Add', ['positive', 'bounded'], ['sum']),
        helper.make_node('Mul', ['sum', 'X'], ['Y']),
    ], [2, 3], [2, 3])
    runner.onnx('onnx_residual_dag', residual, x)

    reshape_input = (np.arange(12, dtype=np.float32).reshape(2,2,3)-5)*.25
    dynamic_reshape = model([
        helper.make_node('Reshape', ['X', 'shape'], ['reshaped']),
        helper.make_node('Identity', ['reshaped'], ['Y']),
    ], ['batch',2,3], ['batch',6],
        [numpy_helper.from_array(np.array([0,-1], dtype=np.int64), 'shape')])
    runner.onnx('onnx_dynamic_reshape', dynamic_reshape, reshape_input)

    transpose = model([helper.make_node('Transpose', ['X'], ['Y'], perm=[1,0])], [2,3], [3,2])
    runner.onnx('onnx_transpose', transpose, x)

    softmax = model([helper.make_node('Softmax', ['X'], ['Y'], axis=-1)], [2,2,3], [2,2,3])
    runner.onnx('onnx_rank3_softmax', softmax, reshape_input)

    concatenate = model([
        helper.make_node('Tanh', ['X'], ['bounded']),
        helper.make_node('Concat', ['X', 'bounded'], ['Y'], axis=1),
    ], [1,3], [1,6])
    runner.onnx('onnx_concat_features', concatenate, x[:1])

    kernels = np.array([[[[.25, -.5], [1., .5]]], [[[-.75, .25], [.5, 1.25]]]], dtype=np.float32)
    projection = np.array([[.25, -.5, .75, 1., -.25, .125, -.75, .5],
                           [.5, .25, -.5, .125, 1., -.75, .25, -.125]], dtype=np.float32)
    conv = model([
        helper.make_node('Conv', ['X', 'K', 'C'], ['features'], kernel_shape=[2,2]),
        helper.make_node('Relu', ['features'], ['positive']),
        helper.make_node('Flatten', ['positive'], ['flat'], axis=1),
        helper.make_node('Gemm', ['flat', 'P', 'B'], ['Y'], transB=1),
    ], [1,1,3,3], [1,2], [numpy_helper.from_array(kernels, 'K'),
        numpy_helper.from_array(np.array([.125, -.25], dtype=np.float32), 'C'),
        numpy_helper.from_array(projection, 'P'), numpy_helper.from_array(bias, 'B')])
    runner.onnx('onnx_conv_flatten_gemm', conv,
                (np.arange(9, dtype=np.float32).reshape(1,1,3,3)-4)*.25)

    for dtype, tag in [(np.float16, 'float16'), (np.float64, 'float64')]:
        type_id = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.DOUBLE
        typed = model([helper.make_node('Gemm', ['X', 'W', 'B'], ['Y'])], [2,3], [2,2],
            [numpy_helper.from_array(weight.astype(dtype), 'W'), numpy_helper.from_array(bias.astype(dtype), 'B')],
            dtype=type_id)
        runner.onnx('onnx_'+tag, typed, x.astype(dtype), atol=3e-3 if dtype == np.float16 else 1e-5)

    directory = runner.directory('safe_single_affine')
    path = directory/'weights.safetensors'
    write_safetensors(path, {'fc.weight':weight.T.copy(), 'fc.bias':bias})
    answer = runner.equal('safe_single_affine', path, x, x@weight+bias)
    report = answer['config'].get('import_report', {})
    if report.get('confidence') != 'inferred' or report.get('activation_inferred_from_weights') is not False:
        raise AssertionError('weights-only import must report inference without claiming discovered activations')

    directory = runner.directory('safe_declared_mlp')
    path = directory/'weights.safetensors'
    second = np.array([[.5, -.25], [-1., .75], [.25, .125]], dtype=np.float32)
    second_bias = np.array([.125, -.5, .25], dtype=np.float32)
    tensors = {'fc1.weight':weight.T.copy(), 'fc1.bias':bias,
               'fc2.weight':second, 'fc2.bias':second_bias}
    write_safetensors(path, tensors)
    (directory/'config.json').write_text(json.dumps({'model_type':'mlp', 'hidden_act':'relu',
                                                    'layer_order':['fc1','fc2']}))
    runner.equal('safe_declared_mlp', path, x, np.maximum(x@weight+bias,0)@second.T+second_bias)

    directory = runner.directory('safe_ambiguous_mlp')
    path = directory/'weights.safetensors'
    write_safetensors(path, tensors)
    runner.rejected('safe_ambiguous_mlp', path, x, ('activations', 'graph order', 'ambiguous'))

    directory = runner.directory('safe_ambiguous_embedding')
    path = directory/'weights.safetensors'
    write_safetensors(path, {'word_embeddings.weight':weight.copy()})
    runner.rejected('safe_ambiguous_embedding', path, x, ('embedding', 'ambiguous', 'declared'))

    for dtype, tag in [(np.float16, 'float16'), (np.float64, 'float64')]:
        directory = runner.directory('safe_'+tag)
        path = directory/'weights.safetensors'
        write_safetensors(path, {'fc.weight':weight.T.astype(dtype), 'fc.bias':bias.astype(dtype)})
        runner.equal('safe_'+tag, path, x, x@weight+bias)

    directory = runner.directory('onnx_unsupported_operator')
    path = directory/'model.onnx'
    unsupported = model([helper.make_node('UnknownForeignAction', ['X'], ['Y'], domain='foreign.ops')],
                         [2,3], [2,3])
    unsupported.opset_import.append(helper.make_opsetid('foreign.ops', 1))
    onnx.save(unsupported, path)
    runner.rejected('onnx_unsupported_operator', path, x, ('unknownforeignaction', 'unsupported', 'domain'))

    directory = runner.directory('onnx_incompatible_dimensions')
    path = directory/'model.onnx'
    bad = model([helper.make_node('MatMul', ['X', 'W'], ['Y'])], [2,3], [2,2],
                [numpy_helper.from_array(np.ones((4,2), dtype=np.float32), 'W')])
    onnx.save(bad, path)
    runner.rejected('onnx_incompatible_dimensions', path, x, ('dimension', 'shape', 'matmul'))
    print(f'EXTERNAL_MODEL_IMPORT_OK {runner.count} cases; native load without Model.create', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f'binary not found: {binary}')
    with tempfile.TemporaryDirectory(prefix='mimir-external-model-') as temporary:
        run(binary, temporary)


if __name__ == '__main__':
    main()
