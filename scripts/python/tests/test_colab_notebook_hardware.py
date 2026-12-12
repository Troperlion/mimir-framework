"""Exercise the benchmark notebook's hardware configuration and source closure."""
import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / 'Colab-bench-multi-framework.ipynb'


def cells():
    return {cell.get('id'): ''.join(cell['source'])
            for cell in json.loads(NOTEBOOK.read_text())['cells']}


class NotebookHardware(unittest.TestCase):
    def test_failed_inventory_preserves_evidence_and_reports_native_error(self):
        code = cells()['8138ca0f143b']
        inspection = code[code.index('HARDWARE_INVENTORY=HARDWARE_SUITE.inspect_hardware'):]
        failed = dict(status='error', error='Invalid native hardware report: missing isa',
                      log='/tmp/mimir-colab-hardware/hardware.log',
                      log_tail='Native inspector returned an incomplete JSON report',
                      returncode=0, budget_status='completed')
        scope = dict(HARDWARE_SUITE=SimpleNamespace(inspect_hardware=lambda *a, **kw: failed),
                     REPO=Path('/tmp/mimir-colab-repo'), BUILD=Path('/tmp/mimir-colab-build'),
                     RUN_DIR=Path('/tmp/mimir-colab-run'), RUNTIME_ENV={},
                     CPU_AFFINITY=[0, 1], MIMIR_GPU_RUNTIMES=['cuda'], ENVIRONMENT={},
                     json=json, print=lambda *a: None)
        with self.assertRaises(RuntimeError) as caught:
            exec(compile(inspection, '<benchmark-hardware-inspection>', 'exec'), scope)
        message = str(caught.exception)
        self.assertIn('Inventaire CPU impossible', message)
        self.assertIn(failed['error'], message)
        self.assertIn(failed['log'], message)
        self.assertIn(failed['log_tail'], message)
        self.assertIn('returncode', message)
        self.assertIn('budget_status', message)
        self.assertIs(scope['ENVIRONMENT'].get('hardware_inventory'), failed)

    def test_cuda_build_clears_vulkan_even_with_stale_configuration(self):
        code=cells()['8138ca0f143b']
        before_driver=code[:code.index('# Generate only the driver')]
        scope=dict(BACKEND='cuda',MIMIR_GPU_RUNTIMES=['cuda','vulkan'],
                   MIMIR_MICRO_RUNTIME='vulkan',RUNTIME_ENV=dict(MIMIR_DISABLE_VULKAN='0'),
                   CMAKE_ARGS=['cmake','-DENABLE_CUDA=ON','-DENABLE_VULKAN=ON'],ENVIRONMENT={})
        exec(compile(before_driver,'<benchmark-build-policy>','exec'),scope)
        self.assertEqual(scope['MIMIR_GPU_RUNTIMES'],['cuda'])
        self.assertEqual(scope['RUNTIME_ENV']['MIMIR_GPU_VULKAN'],'0')
        self.assertEqual(scope['RUNTIME_ENV']['MIMIR_DISABLE_VULKAN'],'1')
        self.assertIn('-DENABLE_VULKAN=OFF',scope['CMAKE_ARGS'])
        self.assertNotIn('-DENABLE_VULKAN=ON',scope['CMAKE_ARGS'])
        self.assertNotIn('PortableNativeOps',scope['TEST_TARGETS'])
        self.assertFalse(scope['GPU_VULKAN_REPAIR'])

    def test_vulkan_only_build_clears_old_cuda_compiler_flag(self):
        code=cells()['8138ca0f143b']
        before_driver=code[:code.index('# Generate only the driver')]
        scope=dict(BACKEND='cuda',MIMIR_GPU_RUNTIMES=['vulkan'],
                   MIMIR_MICRO_RUNTIME='cuda',RUNTIME_ENV=dict(MIMIR_DISABLE_CUDA='0'),
                   CMAKE_ARGS=['cmake','-DENABLE_CUDA=ON','-DENABLE_VULKAN=ON'],ENVIRONMENT={})
        exec(compile(before_driver,'<benchmark-vulkan-build-policy>','exec'),scope)
        self.assertEqual(scope['MIMIR_GPU_RUNTIMES'],['vulkan'])
        self.assertEqual(scope['RUNTIME_ENV']['MIMIR_DISABLE_CUDA'],'1')
        self.assertIn('-DENABLE_CUDA=OFF',scope['CMAKE_ARGS'])
        self.assertIn('-DENABLE_VULKAN=ON',scope['CMAKE_ARGS'])
        self.assertNotIn('RuntimeTest.CudaNativeOps',scope['TEST_TARGETS'])

    def test_common_pool_uses_topology_and_preserves_selected_accelerator(self):
        setup = cells()['758b56e6f74a']
        setup = setup[setup.index('# Apply the same bounded physical-first CPU pool'):
                      setup.index('# Restore NVIDIA Vulkan')]
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            helpers = repo / 'scripts/python/benchmarks'
            helpers.mkdir(parents=True)
            shutil.copyfile(ROOT / 'scripts/python/benchmarks/colab_hardware.py', helpers / 'colab_hardware.py')
            topology = repo / 'scripts/python/modules'
            topology.mkdir(parents=True)
            (topology / 'cpu_topology.py').write_text(
                'def discover(allowed):\n    return {"ordered": [8, 4, 9, 5]}\n')
            env = dict(MIMIR_DISABLE_CUDA='0', MIMIR_DISABLE_VULKAN='1', MIMIR_TPU='0',
                       MIMIR_BENCH_RUNTIME='cuda', CUDA_VISIBLE_DEVICES='0',
                       GOMP_CPU_AFFINITY='unrelated inherited places')
            scope = dict(REPO=repo, THREADS=2, RUNTIME_ENV=env, ENVIRONMENT={},
                         os=SimpleNamespace(sched_getaffinity=lambda _: {4, 5, 8, 9}),
                         CPU_PROC_BIND='spread', CPU_WAIT_POLICY='active', print=lambda *a: None)
            exec(compile(setup, '<colab-hardware-setup>', 'exec'), scope)
            self.assertEqual(scope['CPU_AFFINITY'], [8, 4])
            result = scope['RUNTIME_ENV']
            self.assertEqual(result['OMP_PLACES'], '{8},{4}')
            self.assertEqual(result['OMP_PROC_BIND'], 'spread')
            self.assertEqual(result['OMP_THREAD_LIMIT'], '2')
            self.assertEqual(result['OMP_WAIT_POLICY'], 'active')
            self.assertNotIn('GOMP_CPU_AFFINITY', result)
            self.assertEqual(result['MIMIR_DISABLE_CUDA'], '0')
            self.assertEqual(result['MIMIR_BENCH_RUNTIME'], 'cuda')
            self.assertEqual(result['CUDA_VISIBLE_DEVICES'], '0')
            self.assertEqual(result['MIMIR_DISABLE_ROCM'], '1')
            for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                         'TF_NUM_INTRAOP_THREADS'):
                self.assertEqual(result[name], '2')

    def test_cpu_diagnostics_are_separate_from_the_fp32_ranking(self):
        code = cells()
        self.assertIn("protocol='mimir-colab-micro-v4'", code['e447162fe651'])
        self.assertIn('HARDWARE_INVENTORY', code['e447162fe651'])
        self.assertIn("precision='FP32'", code['e447162fe651'])
        diagnostic = code['cpu-acceleration-run']
        ast.parse(diagnostic)
        self.assertIn('diagnostic_cpu_environment', diagnostic)
        self.assertIn('REFERENCE_BUILD', diagnostic)
        self.assertIn('CPU_ACCEL_RECORDS', diagnostic)
        self.assertNotIn('RECORDS.append', diagnostic)
        self.assertNotIn('leaderboard.append', diagnostic)
        build = code['8138ca0f143b']
        for target in ('mimir_cpu_info', 'RuntimeTest.HybridAttentionGpu',
                       'RuntimeTest.PortableSharedStaging', 'RuntimeTest.CpuLowPrecisionRuntime'):
            self.assertIn(target, build)
        setup = code['758b56e6f74a']
        self.assertIn("'-DMIMIR_PORTABLE_BUILD=ON'", setup)
        self.assertIn("'-DENABLE_ROCM=OFF'", setup)

    def test_snapshot_contains_current_acceleration_build_inputs(self):
        setup = cells()['758b56e6f74a']
        assignments = {node.targets[0].id: ast.literal_eval(node.value)
                       for node in ast.parse(setup).body if isinstance(node, ast.Assign)
                       and isinstance(node.targets[0], ast.Name)
                       and isinstance(node.value, ast.Constant)}
        packed = base64.b64decode(assignments['SOURCE_PAYLOAD'], validate=True)
        self.assertEqual(hashlib.sha256(packed).hexdigest(), assignments['SOURCE_SHA256'])
        required = ('src/runtimes/cpu/CpuHardware.cpp', 'src/runtimes/cpu/CpuInfo.cpp',
                    'src/runtimes/cpu/CpuLowPrecision.cpp', 'src/runtimes/cpu/CpuInt4.cpp',
                    'src/runtimes/cpu/CpuMemory.hpp', 'src/runtimes/cpu/HybridAttentionKernels.hpp',
                    'src/Planning/CpuTopology.hpp', 'src/runtimes/portable/DeviceSelection.hpp',
                    'scripts/python/modules/cpu_topology.py', 'scripts/python/benchmarks/colab_hardware.py',
                    'scripts/python/benchmarks/colab_gpu_policy.py',
                    'scripts/cpp/benchmarks/benchmark_cpu_low_precision.cpp',
                    'scripts/cpp/benchmarks/benchmark_cpu_int4.cpp',
                    'scripts/cpp/benchmarks/benchmark_sha256.cpp',
                    'scripts/cpp/benchmarks/benchmark_hybrid_cpu.cpp')
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(packed))) as archive:
            manifest = json.load(archive.extractfile('colab-source-manifest.json'))
            for path in required:
                data = archive.extractfile(path).read()
                self.assertEqual(hashlib.sha256(data).hexdigest(), manifest['files'][path], path)
                self.assertEqual(data, (ROOT / path).read_bytes(), path)


if __name__ == '__main__':
    unittest.main()
