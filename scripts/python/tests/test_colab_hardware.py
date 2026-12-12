#!/usr/bin/env python3
"""CPU-only checks of Colab policy isolation, gating and hardware evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('colab_hardware',
    ROOT / 'scripts/python/benchmarks/colab_hardware.py')
HARDWARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARDWARE)


def report(isa='avx2'):
    return dict(isa=isa, hardware=dict(avx2=True, fma=True, f16c=True, sha=True),
                logical_cpus=2, physical_cores=2,
                selected=dict(int4=dict(hardware_accelerated=isa in ('avx2', 'avx512'))))


def completed():
    return dict(returncode=0, budget_status='completed', peak_tree_rss_swap_mib=12)


class HardwarePolicies(unittest.TestCase):
    def test_policy_preserves_backend_and_original_environment(self):
        for backend in ('cpu', 'cuda', 'tpu'):
            with self.subTest(backend=backend):
                original = dict(MIMIR_TPU='1' if backend == 'tpu' else '0',
                    MIMIR_DISABLE_CPU='0', MIMIR_DISABLE_ROCM='1',
                    MIMIR_DISABLE_CUDA='0' if backend == 'cuda' else '1',
                    OMP_PLACES='cores', OMP_PROC_BIND='spread')
                snapshot = original.copy()
                actual = HARDWARE.policy_environment(original)
                for key, value in snapshot.items():
                    self.assertEqual(actual[key], value)
                self.assertEqual(actual['MIMIR_CPU_ISA'], 'auto')
                self.assertEqual(actual['OMP_WAIT_POLICY'], 'passive')
                self.assertEqual(original, snapshot)

    def test_policy_rejects_invalid_values(self):
        for key in ('cpu_isa', 'low_precision', 'sha', 'hugepages', 'zero',
                    'shared_memory', 'affinity', 'wait_policy', 'proc_bind', 'places'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                HARDWARE.policy_environment({}, **{key: 'invalid;setting'})
        actual = HARDWARE.policy_environment({}, cpu_isa='scalar', low_precision='scalar',
            sha='scalar', hugepages='off', zero='libc', shared_memory='off',
            proc_bind='close', places='{2},{6}')
        self.assertEqual(actual['OMP_PLACES'], '{2},{6}')
        self.assertEqual(actual['MIMIR_GPU_SHARED_MEMORY'], 'off')

    def test_affinity_prefers_physical_cores_and_respects_allowed_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = root / 'scripts/python/modules/cpu_topology.py'
            helper.parent.mkdir(parents=True)
            helper.write_text("def discover(allowed):\n return {'ordered': [2, 6, 3, 7]}\n")
            self.assertEqual(HARDWARE.select_affinity(root, 2, [7, 3, 6, 2]), [2, 6])
            self.assertEqual(HARDWARE.select_affinity(root, 4, [7, 3, 6, 2]), [2, 6, 3, 7])
            # Broken/outside topology does not invent an unavailable CPU.
            helper.write_text("def discover(allowed):\n return {'ordered': [100, 2]}\n")
            self.assertEqual(HARDWARE.select_affinity(root, 2, [2, 6]), [2, 6])
            helper.unlink()
            self.assertEqual(HARDWARE.select_affinity(root, 2, [6, 2]), [2, 6])
            for threads, allowed in ((3, [2, 6]), (0, [2]), (True, [2]), (1, []),
                                     (1, [2, 2]), (1, [-1])):
                with self.subTest(threads=threads, allowed=allowed), self.assertRaises(ValueError):
                    HARDWARE.select_affinity(root, threads, allowed)

    def test_cpu_diagnostic_never_inherits_cuda_tpu_or_oversubscribes(self):
        original = dict(MIMIR_TPU='1', MIMIR_DISABLE_CPU='1', MIMIR_DISABLE_ROCM='0',
            MIMIR_GPU_CUDA='1', MIMIR_DISABLE_CUDA='0', OMP_NUM_THREADS='96',
            OMP_THREAD_LIMIT='96', OMP_PLACES='{99}', GOMP_CPU_AFFINITY='99',
            JAX_PLATFORMS='tpu', PJRT_DEVICE='TPU', CUDA_VISIBLE_DEVICES='0')
        actual = HARDWARE.diagnostic_cpu_environment(original, [2, 6])
        self.assertEqual(actual['MIMIR_TPU'], '0')
        self.assertEqual(actual['MIMIR_DISABLE_CPU'], '0')
        for name in ('CUDA', 'ROCM', 'VULKAN', 'OPENCL'):
            self.assertEqual(actual['MIMIR_DISABLE_' + name], '1')
        self.assertEqual(actual['OMP_NUM_THREADS'], '2')
        self.assertEqual(actual['OMP_THREAD_LIMIT'], '2')
        self.assertEqual(actual['OMP_PLACES'], '{2},{6}')
        self.assertNotIn('GOMP_CPU_AFFINITY', actual)
        self.assertEqual(actual['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(actual['PJRT_DEVICE'], 'CPU')
        self.assertEqual(original['OMP_NUM_THREADS'], '96')

    def test_scalar_isa_skips_hardcoded_avx2_diagnostics(self):
        for isa in ('scalar', 'sse2', 'avx', 'avx256'):
            with self.subTest(isa=isa):
                cases = HARDWARE.diagnostic_cases('quick', report(isa), 2)
                for case in cases:
                    if case['case'] in ('low-precision-avx2-vs-fp32', 'int4-packed-vs-fp32'):
                        self.assertTrue(case['skip_reason'])
                    elif case['case'] == 'low-precision-auto-vs-fp32':
                        self.assertIsNone(case['skip_reason'])
                self.assertEqual(cases[0]['measurement_kind'], 'sha256')
                self.assertIsNone(cases[0]['skip_reason'])
        cases = HARDWARE.diagnostic_cases('standard', report(), 2)
        self.assertTrue(all(case['skip_reason'] is None for case in cases))
        self.assertEqual(cases[1]['arguments'], ['2', 'avx2'])
        self.assertEqual(cases[2]['arguments'], ['2', 'auto'])
        self.assertEqual(cases[3]['arguments'], ['2'])
        self.assertEqual(cases[4]['arguments'], ['256', '256', '8', '2', '7', '2'])
        self.assertEqual(cases[5]['environment'], {'MIMIR_CPU_ISA': 'scalar'})
        missing = report()
        missing['hardware']['f16c'] = False
        self.assertTrue(HARDWARE.diagnostic_cases('quick', missing, 2)[1]['skip_reason'])

    def test_native_avx512f_report_keeps_vector_diagnostics(self):
        native = report('avx512f')
        native['hardware']['avx512'] = True
        native['selected']['int4']['hardware_accelerated'] = True
        cases = HARDWARE.diagnostic_cases('quick', native, 2)
        self.assertTrue(all(case['skip_reason'] is None for case in cases))
        selected = next(case for case in cases if case['case'] == 'hybrid-selected-isa')
        self.assertEqual(selected['internal_policy'], 'selected ISA: avx512f')


class HardwareResults(unittest.TestCase):
    def test_inspection_accepts_native_isa_names_and_preserves_cuda_parent(self):
        original = dict(MIMIR_GPU_CUDA='1', MIMIR_DISABLE_CUDA='0',
                        MIMIR_DISABLE_VULKAN='1', CUDA_VISIBLE_DEVICES='0',
                        MIMIR_BENCH_RUNTIME='cuda')
        snapshot = original.copy()
        for isa in ('scalar', 'sse2', 'avx', 'avx256', 'avx2', 'avx512', 'avx512f'):
            with self.subTest(isa=isa), tempfile.TemporaryDirectory() as directory:
                native = report(isa)
                def runner(command, env, log, timeout, memory, cwd):
                    self.assertEqual(env['MIMIR_DISABLE_CUDA'], '1')
                    self.assertEqual(env['MIMIR_DISABLE_VULKAN'], '1')
                    self.assertEqual(env['MIMIR_BENCH_RUNTIME'], 'cpu')
                    self.assertNotIn('--devices', command)
                    Path(log).write_text(json.dumps(native))
                    return completed()
                result = HARDWARE.inspect_hardware(ROOT, directory, directory,
                    original, [0], runner=runner)
                self.assertEqual(result['status'], 'ok')
                self.assertEqual(result['report'], native)
                self.assertNotIn('error', result)
                self.assertEqual(original, snapshot)

    def test_diagnostic_protocol_prefers_its_cpu_reference_inventory(self):
        cases = [HARDWARE.diagnostic_cases('quick', report('scalar'), 2)[1]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / 'hardware/hardware.json'
            initial.parent.mkdir()
            initial.write_text(json.dumps(dict(build='gpu', report=report())))
            diagnostic = root / 'cpu-acceleration'
            reference = diagnostic / 'hardware/hardware.json'
            reference.parent.mkdir(parents=True)
            reference.write_text(json.dumps(dict(build='cpu-reference', report=report('scalar'))))
            HARDWARE.run_suite(ROOT, root, diagnostic, cases, {}, [2, 6],
                runner=lambda *args, **kwargs: self.fail('Skipped case must not execute'))
            protocol = json.loads((diagnostic / 'protocol.json').read_text())
            self.assertEqual(protocol['hardware_report_file'], str(reference.resolve()))
            self.assertEqual(protocol['hardware_report_sha256'], HARDWARE._digest(reference))
            self.assertNotEqual(protocol['hardware_report_sha256'], HARDWARE._digest(initial))

    def test_inspection_uses_native_json_and_labels_detection_only(self):
        calls = []
        def runner(command, env, log, timeout, memory, cwd):
            calls.append((command, env, timeout, memory))
            Path(log).write_text('Configuration OpenMP:\nOMP_PLACES={2},{6}\n' +
                                 json.dumps(report(), indent=2))
            return completed()
        with tempfile.TemporaryDirectory() as directory:
            result = HARDWARE.inspect_hardware(ROOT, Path(directory) / 'build', directory,
                {'MIMIR_TPU': '1', 'MIMIR_DISABLE_ROCM': '0', 'CUDA_VISIBLE_DEVICES': '0',
                 'HIP_VISIBLE_DEVICES': '2'}, [2, 6],
                runner=runner, query_devices=True)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['report'], report())
            self.assertEqual(result['evidence'], 'detected_and_selected_not_executed')
            self.assertFalse(result['rocm_probed'])
            self.assertFalse(result['participates_in_comparative_score'])
            command, env, timeout, memory = calls[0]
            self.assertEqual(command[:3], ['taskset', '-c', '2,6'])
            self.assertIn('--devices', command)
            self.assertTrue(env['MIMIR_EXECUTABLE'].endswith('build/bin/mimir_cpu_info'))
            self.assertEqual(env['MIMIR_DISABLE_ROCM'], '1')
            self.assertEqual(env['MIMIR_TPU'], '0')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], '2')
            self.assertNotIn('ROCR_VISIBLE_DEVICES', env)
            for name in ('CUDA', 'VULKAN', 'OPENCL'):
                self.assertEqual(env['MIMIR_DISABLE_' + name], '1')
            self.assertEqual(json.loads((Path(directory) / 'hardware.json').read_text()), result)

    def test_failed_inspection_does_not_fabricate_capabilities(self):
        def failed(command, env, log, timeout, memory, cwd):
            Path(log).write_text('tool unavailable')
            return dict(returncode=127, budget_status='process_error')
        with tempfile.TemporaryDirectory() as directory:
            result = HARDWARE.inspect_hardware(ROOT, directory, directory, {}, [0], runner=failed)
            self.assertEqual(result['status'], 'process_error')
            self.assertNotIn('report', result)
            self.assertIn('returncode=127', result['error'])
            self.assertIn('hardware.log', result['error'])
            self.assertEqual(result['log_tail'], 'tool unavailable')
        def invalid(command, env, log, timeout, memory, cwd):
            Path(log).write_text(json.dumps({'hardware': [], 'isa': 'bogus'}))
            return completed()
        with tempfile.TemporaryDirectory() as directory:
            result = HARDWARE.inspect_hardware(ROOT, directory, directory, {}, [0], runner=invalid)
            self.assertEqual(result['status'], 'error')
            self.assertIn('Invalid native hardware report', result['error'])
            self.assertIn('"isa": "bogus"', result['log_tail'])

    def test_inspection_budget_errors_retain_bounded_log_evidence(self):
        for status, returncode in (('process_error', 127), ('time_limit', -9),
                                   ('memory_limit', -9)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                def runner(command, env, log, timeout, memory, cwd):
                    Path(log).write_text('x' * 6000 + '\nloader detail at end\n')
                    return dict(returncode=returncode, budget_status=status)
                result = HARDWARE.inspect_hardware(ROOT, directory, directory,
                    {}, [0], runner=runner)
                self.assertEqual(result['status'], status)
                self.assertNotIn('report', result)
                self.assertIn('status=' + status, result['error'])
                self.assertIn('returncode=' + str(returncode), result['error'])
                self.assertEqual(len(result['log_tail']), 4096)
                self.assertTrue(result['log_tail'].endswith('loader detail at end\n'))
                self.assertEqual(json.loads((Path(directory) / 'hardware.json').read_text()), result)

    def test_inspection_malformed_json_retains_output_and_failure(self):
        def runner(command, env, log, timeout, memory, cwd):
            Path(log).write_text('native stdout\n{"hardware": {}, "isa": ')
            return completed()
        with tempfile.TemporaryDirectory() as directory:
            result = HARDWARE.inspect_hardware(ROOT, directory, directory, {}, [0], runner=runner)
            self.assertEqual(result['status'], 'error')
            self.assertNotIn('report', result)
            self.assertIn('Native JSON result missing', result['error'])
            self.assertIn('returncode=0', result['error'])
            self.assertTrue(result['log_tail'].startswith('native stdout\n'))

    def test_measurements_enforce_workers_finite_metrics_and_hash_identity(self):
        case = HARDWARE.diagnostic_cases('quick', report(), 2)[1]
        valid = dict(rows=[dict(m=1, n=31005, k=256, workers=2, native_us=12,
                    expanded_fp32_us=24, fp32_over_native=2, max_error=0, backend='avx2')])
        self.assertEqual(HARDWARE.measurement('launcher\n' + json.dumps(valid), case, 2), valid)
        for key, value in [('workers', 3), ('workers', True), ('native_us', float('nan')),
                           ('expanded_fp32_us', -1), ('max_error', float('inf')), ('k', 0)]:
            broken = copy.deepcopy(valid)
            broken['rows'][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                HARDWARE.measurement(json.dumps(broken), case, 2)
        sha = HARDWARE.diagnostic_cases('quick', report(), 2)[0]
        hashes = dict(sha_available=True, verified_identical=True,
                      rows=[dict(bytes=64, scalar_median_us=4, sha_median_us=2, scalar_over_sha=2)])
        HARDWARE.measurement(json.dumps(hashes), sha, 2)
        hashes['verified_identical'] = False
        with self.assertRaisesRegex(ValueError, 'identity'):
            HARDWARE.measurement(json.dumps(hashes), sha, 2)

    def test_suite_records_skip_and_cannot_enable_gpu_from_case_override(self):
        calls = []
        cases = HARDWARE.diagnostic_cases('quick', report('scalar'), 2)
        cases = [cases[0], cases[1]]
        cases[0]['environment'] = dict(MIMIR_TPU='1', MIMIR_DISABLE_ROCM='0', OMP_THREAD_LIMIT='10')
        def runner(command, env, log, timeout, memory, cwd):
            calls.append((command, env))
            Path(log).write_text(json.dumps(dict(sha_available=False, verified_identical=True,
                rows=[dict(bytes=64, scalar_median_us=2)])))
            return completed()
        with tempfile.TemporaryDirectory() as directory:
            results = HARDWARE.run_suite(ROOT, directory, directory, cases,
                {'MIMIR_TPU': '1', 'MIMIR_DISABLE_CUDA': '0'}, [2, 6],
                trials=2, runner=runner)
            self.assertEqual([row['status'] for row in results], ['ok', 'ok', 'skipped', 'skipped'])
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(not row['participates_in_comparative_score'] for row in results))
            for command, env in calls:
                self.assertEqual(env['MIMIR_TPU'], '0')
                self.assertEqual(env['MIMIR_DISABLE_ROCM'], '1')
                self.assertEqual(env['MIMIR_DISABLE_CUDA'], '1')
                self.assertEqual(env['OMP_THREAD_LIMIT'], '2')
            self.assertEqual(json.loads((Path(directory) / 'records.json').read_text()), results)
            protocol = json.loads((Path(directory) / 'protocol.json').read_text())
            self.assertEqual(protocol['protocol'], 'mimir-colab-cpu-hardware-v1')
            self.assertFalse(protocol['participates_in_comparative_score'])
            self.assertFalse(protocol['rocm_executed'])
            self.assertEqual(protocol['worker_limit'], 2)
            self.assertEqual(protocol['cases'], cases)
            self.assertIn('scripts/python/benchmarks/colab_hardware.py', protocol['source_sha256'])


if __name__ == '__main__':
    unittest.main()
