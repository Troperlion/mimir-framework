"""Hardware-aware Colab controls and isolated Mímir CPU diagnostics.

Capability reports describe detection and kernel selection, never execution.
These diagnostics do not participate in the common FP32 framework score.
"""
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import re


POLICY_VALUES = {
    'MIMIR_CPU_ISA': ('auto', 'scalar', 'sse2', 'avx', 'avx2', 'avx512'),
    'MIMIR_CPU_LOW_PRECISION': ('auto', 'scalar', 'avx2', 'vnni', 'avx512bf16', 'amx'),
    'MIMIR_CPU_SHA': ('auto', 'scalar', 'sha'),
    'MIMIR_CPU_HUGEPAGES': ('auto', 'off', 'advise'),
    'MIMIR_CPU_ZERO': ('auto', 'libc', 'clzero'),
    'MIMIR_GPU_SHARED_MEMORY': ('auto', 'off'),
    'MIMIR_CPU_AFFINITY': ('auto', 'none'),
    'OMP_WAIT_POLICY': ('active', 'passive'),
}
PROC_BIND_VALUES = ('false', 'true', 'close', 'spread', 'primary', 'master')
# RuntimeSimd::isaName uses avx256/avx512f; older reports may use the policy
# aliases avx/avx512. Keep the reported value intact as native evidence.
NATIVE_ISAS = ('scalar', 'sse2', 'avx', 'avx256', 'avx2', 'avx512', 'avx512f')


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policy_environment(base, *, cpu_isa='auto', low_precision='auto', sha='auto',
                       hugepages='auto', zero='auto', shared_memory='auto',
                       affinity='auto', proc_bind=None, places=None,
                       wait_policy='passive'):
    """Return policy overrides without changing selected accelerator/reference.

    None leaves an existing OpenMP binding/places override unchanged. With no
    override, the production launcher supplies its physical-first placement.
    Actual ISA/dtype availability is checked by the native dispatch, not guessed
    from processor names in Python.
    """
    choices = dict(MIMIR_CPU_ISA=cpu_isa, MIMIR_CPU_LOW_PRECISION=low_precision,
                   MIMIR_CPU_SHA=sha, MIMIR_CPU_HUGEPAGES=hugepages,
                   MIMIR_CPU_ZERO=zero, MIMIR_GPU_SHARED_MEMORY=shared_memory,
                   MIMIR_CPU_AFFINITY=affinity, OMP_WAIT_POLICY=wait_policy)
    for key, value in choices.items():
        if value not in POLICY_VALUES[key]:
            raise ValueError(key + ' must be one of ' + ', '.join(POLICY_VALUES[key]))
    if proc_bind is not None and proc_bind not in PROC_BIND_VALUES:
        raise ValueError('Unsupported OMP_PROC_BIND policy')
    if places is not None and (not isinstance(places, str) or not places or not (
            re.fullmatch(r'(?:threads|cores|sockets|ll_caches|numa_domains)(?:\([1-9][0-9]*\))?', places)
            or re.fullmatch(r'[0-9{},:!+\-\s]+', places))):
        raise ValueError('Expected an OpenMP OMP_PLACES expression')
    result = dict(base)
    result.update(choices)
    if proc_bind is not None:
        result['OMP_PROC_BIND'] = proc_bind
    if places is not None:
        result['OMP_PLACES'] = places
    return result


def _affinity(values):
    result = list(values)
    if not result or any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0
                         for cpu in result) or len(set(result)) != len(result):
        raise ValueError('Expected a nonempty list of distinct allowed CPU indices')
    return result


def select_affinity(repo, threads, allowed=None):
    """Choose a shared, physical-first subset of the allowed CPU set.

    The caller gives the same returned CPU indices to every framework. Missing
    Linux topology/helper information falls back to sorted allowed CPUs. Never
    invent CPUs or silently oversubscribe a restricted Colab VM.
    """
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError('threads must be a positive integer')
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            allowed = range(os.cpu_count() or 1)
    cpus = sorted(_affinity(allowed))
    if threads > len(cpus):
        raise ValueError('THREADS exceeds the process allowed CPU count')
    order = cpus
    helper = Path(repo) / 'scripts/python/modules/cpu_topology.py'
    if helper.is_file():
        try:
            topology = _module('mimir_colab_cpu_topology', helper).discover(cpus)
            candidate = _affinity(topology['ordered'])
            if set(candidate) == set(cpus):
                order = candidate
        except (OSError, ValueError, KeyError, ImportError, AttributeError):
            pass
    return order[:threads]


def diagnostic_cpu_environment(environment, affinity):
    """Isolate a native CPU child even when its parent uses CUDA or a TPU."""
    cpus = _affinity(affinity)
    result = dict(environment)
    result.update(MIMIR_TPU='0', MIMIR_DISABLE_CPU='0', MIMIR_DISABLE_FPGA='1',
                  MIMIR_DISABLE_CUDA='1', MIMIR_DISABLE_ROCM='1',
                  MIMIR_DISABLE_VULKAN='1', MIMIR_DISABLE_OPENCL='1',
                  MIMIR_GPU_CUDA='0', MIMIR_GPU_VULKAN='0', MIMIR_GPU_OPENCL='0',
                  MIMIR_ALLOW_SOFTWARE_GPU='0', MIMIR_BENCH_RUNTIME='cpu',
                  CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                  JAX_PLATFORMS='cpu', PJRT_DEVICE='CPU',
                  OMP_NUM_THREADS=str(len(cpus)), OMP_THREAD_LIMIT=str(len(cpus)),
                  OMP_DYNAMIC='false', OMP_MAX_ACTIVE_LEVELS='1',
                  OMP_PROC_BIND=environment.get('OMP_PROC_BIND', 'close'),
                  OMP_PLACES=','.join('{' + str(cpu) + '}' for cpu in cpus),
                  MIMIR_RUNTIME_AUTOTUNE='0', MIMIR_PLANNER_DUMP='0',
                  MIMIR_ALLOCATOR_LOG='0')
    # GNU's legacy override must not conflict with the explicit bounded places.
    result.pop('GOMP_CPU_AFFINITY', None)
    return result


def _json_record(log, predicate):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', log):
        try:
            value, _ = decoder.raw_decode(log[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and predicate(value):
            return value
    raise ValueError('Native JSON result missing from launcher output')


def _runner(runner):
    return runner or _module('mimir_colab_hardware_budgets',
        Path(__file__).with_name('colab_real_suite.py')).constrained_run


def _budgets(affinity, timeout_s, memory_mib, trials=1):
    cpus = _affinity(affinity)
    if (isinstance(trials, bool) or not isinstance(trials, int) or trials < 1 or
            not math.isfinite(timeout_s) or timeout_s <= 0 or
            not math.isfinite(memory_mib) or memory_mib <= 0):
        raise ValueError('Invalid diagnostic process budgets')
    return cpus


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + '\n')


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _protocol(repo, build, directory, cases, environment, cpus, trials, timeout_s, memory_mib):
    sources = ['run_mimir.sh', 'scripts/python/benchmarks/colab_hardware.py',
        'scripts/python/modules/cpu_topology.py', 'scripts/cpp/benchmarks/benchmark_sha256.cpp',
        'scripts/cpp/benchmarks/benchmark_cpu_low_precision.cpp',
        'scripts/cpp/benchmarks/benchmark_cpu_int4.cpp', 'scripts/cpp/benchmarks/benchmark_hybrid_cpu.cpp',
        'src/runtimes/cpu/CpuHardware.cpp', 'src/runtimes/cpu/CpuHardware.hpp',
        'src/runtimes/cpu/CpuLowPrecision.cpp', 'src/runtimes/cpu/CpuLowPrecision.hpp',
        'src/runtimes/cpu/CpuInt4.cpp', 'src/runtimes/cpu/CpuInt4.hpp',
        'src/runtimes/cpu/SimdDispatch.cpp', 'src/runtimes/cpu/SimdDispatch.hpp',
        'src/runtimes/cpu/HybridAttentionKernels.hpp', 'src/runtimes/cpu/Sha256Kernels.hpp',
        'src/runtimes/cpu/CpuInfo.cpp', 'src/runtimes/cpu/CpuMemory.hpp',
        'src/Sha256.cpp', 'src/Sha256.hpp', 'src/Planning/CpuTopology.hpp',
        'src/Planning/ExecutionPolicy.cpp', 'src/Planning/ExecutionPolicy.hpp']
    binary_paths = sorted({build / 'Tests' / case['target'] for case in cases if not case.get('skip_reason')})
    report_path = next((candidate for candidate in (
        directory / 'hardware' / 'hardware.json', directory / 'hardware.json', directory.parent / 'hardware.json',
        directory.parent / 'hardware' / 'hardware.json') if candidate.is_file()), None)
    env = diagnostic_cpu_environment(environment, cpus)
    result = dict(protocol='mimir-colab-cpu-hardware-v1',
        kind='mimir_cpu_hardware_microbenchmark', participates_in_comparative_score=False,
        backend='cpu', rocm_executed=False, cases=cases, trials=trials,
        cpu_affinity=cpus, worker_limit=len(cpus), process_timeout_s=timeout_s,
        host_rss_plus_swap_limit_mib=memory_mib,
        policy={key: env.get(key) for key in POLICY_VALUES},
        omp={key: env[key] for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_PROC_BIND', 'OMP_PLACES')},
        contract='isolated native kernels; internal baseline comparisons; not common FP32 framework scores or whole-model speedups',
        capability_evidence='hardware report is detection/selection only; measurements report kernels separately',
        source_sha256={name: _digest(repo / name) for name in sources if (repo / name).is_file()},
        binary_sha256={str(path.resolve()): _digest(path) for path in binary_paths if path.is_file()},
        hardware_report_file=str(report_path.resolve()) if report_path else None)
    if report_path:
        result['hardware_report_sha256'] = _digest(report_path)
    return result


def inspect_hardware(repo, build, directory, environment, affinity,
                     query_devices=False, runner=None, timeout_s=60, memory_mib=1024):
    """Query the built native inspector through the production launcher.

    --devices enumerates Vulkan/OpenCL only; it does not execute their kernels
    or probe ROCm. The default leaves even device enumeration out of the CPU
    reference path. A failed probe is an explicit error record, not fake flags.
    """
    cpus = _budgets(affinity, timeout_s, memory_mib)
    repo, build, directory = map(Path, (repo, build, directory))
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / 'hardware.log'
    binary = (build / 'bin/mimir_cpu_info').resolve()
    env = diagnostic_cpu_environment(environment, cpus)
    if query_devices:
        # Enumeration uses the notebook's requested visibility while every
        # Mímir compute backend remains disabled. The inspector never probes
        # ROCm; hiding CUDA here can also hide an NVIDIA OpenCL device.
        for name in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'):
            if name in environment:
                env[name] = environment[name]
            else:
                env.pop(name, None)
    env['MIMIR_EXECUTABLE'] = str(binary)
    command = ['taskset', '-c', ','.join(map(str, cpus)), 'bash',
               str((repo / 'run_mimir.sh').resolve()), '--json']
    if query_devices:
        command.append('--devices')
    record = dict(kind='mimir_hardware_detection', status='error',
                  evidence='detected_and_selected_not_executed',
                  participates_in_comparative_score=False, cpu_affinity=cpus,
                  query_devices=bool(query_devices), log=str(log),
                  policy={key: env.get(key) for key in POLICY_VALUES},
                  omp={key: env[key] for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
                       'OMP_PROC_BIND', 'OMP_PLACES')}, rocm_probed=False,
                  device_visibility={key: env.get(key) for key in (
                      'CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES')},
                  inspector_binary_sha256=_digest(binary) if binary.is_file() else None)
    try:
        budget = _runner(runner)(command, env, log, timeout_s, memory_mib, cwd=directory)
        record.update(budget)
        if budget['budget_status'] == 'completed':
            report = _json_record(log.read_text(errors='replace'),
                                  lambda value: 'hardware' in value and 'isa' in value)
            if (not isinstance(report['hardware'], dict) or
                    report['isa'] not in NATIVE_ISAS):
                raise ValueError('Invalid native hardware report')
            record.update(status='ok', report=report)
        else:
            record['status'] = budget['budget_status']
    except Exception as error:
        record.update(status='error', error=str(error))
    if record['status'] != 'ok':
        # Nonzero exits and process budgets do not raise in constrained_run.
        # Retain their evidence instead of reducing every failure to "see log".
        detail = record.get('error') or 'Native hardware inspector failed'
        record['error'] = (detail + '; status=' + str(record['status']) +
                           '; returncode=' + str(record.get('returncode')) +
                           '; log=' + str(log))
        try:
            record['log_tail'] = log.read_text(errors='replace')[-4096:]
        except OSError as error:
            record['log_tail'] = 'Unable to read hardware log: ' + str(error)
    _write(directory / 'hardware.json', record)
    return record


def diagnostic_cases(profile, report, threads):
    """Select bounded native microbenchmarks, respecting available ISA paths."""
    if profile not in ('quick', 'standard'):
        raise ValueError('Expected quick or standard profile')
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError('threads must be a positive integer')
    hardware = report.get('hardware', {})
    vector_isa = report.get('isa') in ('avx2', 'avx512', 'avx512f')
    avx2 = vector_isa and all(hardware.get(key) for key in ('avx2', 'fma', 'f16c'))
    isa = report.get('isa', 'unknown')
    steps, model, heads, repeats = (64, 64, 4, 5) if profile == 'quick' else (256, 256, 8, 7)
    cases = [dict(case='sha256-scalar-vs-sha', target='mimir_bench_sha256', arguments=[],
                  measurement_kind='sha256', internal_policy='scalar vs sha when compiled and available'),
             dict(case='low-precision-avx2-vs-fp32', target='mimir_bench_cpu_low_precision',
                  arguments=[str(threads), 'avx2'], measurement_kind='low_precision',
                  internal_policy='forced avx2 BF16/F16 input expansion vs expanded FP32',
                  skip_reason=None if avx2 else 'Requires compiled/selected AVX2 ISA plus FMA/F16C'),
             dict(case='low-precision-auto-vs-fp32', target='mimir_bench_cpu_low_precision',
                  arguments=[str(threads), 'auto'], measurement_kind='low_precision',
                  internal_policy='raw BF16/F16 API auto vs expanded FP32; scalar batched rows do not describe runtime AMP packed-FP32 fallback'),
             dict(case='int4-packed-vs-fp32', target='mimir_bench_cpu_int4',
                  arguments=[str(threads)], measurement_kind='int4',
                  internal_policy='explicit INT4 packed weights; low-precision auto; no model quantization',
                  skip_reason=None if vector_isa and hardware.get('avx2') and hardware.get('fma') and
                      report.get('selected', {}).get('int4', {}).get('hardware_accelerated')
                      else 'Requires a native AVX2/FMA INT4 kernel under the selected ISA'),
             dict(case='hybrid-selected-isa', target='mimir_bench_hybrid_cpu',
                  arguments=list(map(str, (steps, model, heads, 2, repeats, threads))),
                  measurement_kind='hybrid', internal_policy='selected ISA: ' + isa)]
    if isa != 'scalar':
        cases.append(dict(case='hybrid-scalar', target='mimir_bench_hybrid_cpu',
                          arguments=list(map(str, (steps, model, heads, 2, repeats, threads))),
                          measurement_kind='hybrid', environment={'MIMIR_CPU_ISA': 'scalar'},
                          internal_policy='explicit scalar SIMD dispatcher baseline'))
    for case in cases:
        case.setdefault('skip_reason', None)
    return cases


def _number(row, key, *, positive=True):
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (
            value <= 0 if positive else value < 0):
        raise ValueError('Invalid native metric: ' + key)
    return value


def measurement(log, case, worker_limit):
    result = _json_record(log, lambda value: isinstance(value.get('rows'), list))
    if not result['rows']:
        raise ValueError('Native benchmark returned no measurements')
    kind = case['measurement_kind']
    for row in result['rows']:
        if not isinstance(row, dict):
            raise ValueError('Invalid native measurement row')
        if kind in ('low_precision', 'int4'):
            workers = row.get('workers')
            if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= worker_limit:
                raise ValueError('Native benchmark exceeded its worker budget')
            for key in ('m', 'n', 'k'):
                if not isinstance(row.get(key), int) or row[key] < 1:
                    raise ValueError('Invalid matrix shape')
            if row.get('backend') not in ('scalar', 'fp32', 'avx2', 'vnni', 'avx512bf16', 'amx'):
                raise ValueError('Native benchmark did not report its actual kernel backend')
            for key in (('native_us', 'expanded_fp32_us', 'fp32_over_native') if kind == 'low_precision'
                        else ('packed_us', 'expanded_fp32_us', 'fp32_over_packed')):
                _number(row, key)
            _number(row, 'max_error', positive=False)
            # This diagnostic compares identical representable source weights.
            # Its error is retained; numerical regression gates run separately.
        elif kind == 'sha256':
            _number(row, 'scalar_median_us')
            if result.get('sha_available'):
                _number(row, 'sha_median_us')
                _number(row, 'scalar_over_sha')
            if result.get('verified_identical') is not True:
                raise ValueError('SHA native/scalar identity not verified')
        elif kind == 'hybrid':
            workers = result.get('workers')
            if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= worker_limit:
                raise ValueError('Hybrid benchmark exceeded its worker budget')
            _number(row, 'forward_ms')
            _number(row, 'backward_api_ms')
            if result.get('optimizer_included') is not False:
                raise ValueError('Hybrid timing contract changed')
        else:
            raise ValueError('Unknown hardware diagnostic kind')
    return result


def run_suite(repo, build, directory, configurations, environment, affinity,
              trials=1, timeout_s=300, memory_mib=4096, runner=None):
    """Run isolated CPU diagnostics with hard process/worker/memory budgets."""
    cpus = _budgets(affinity, timeout_s, memory_mib, trials)
    repo, build, directory = map(Path, (repo, build, directory))
    directory.mkdir(parents=True, exist_ok=True)
    configurations = list(configurations)
    _write(directory / 'protocol.json', _protocol(repo, build, directory, configurations,
        environment, cpus, trials, timeout_s, memory_mib))
    records = []
    for case in configurations:
        for trial in range(trials):
            stem = case['case'] + '.' + str(trial)
            log = directory / (stem + '.log')
            record = dict(case=case['case'], trial=trial,
                          kind='mimir_cpu_hardware_microbenchmark',
                          participates_in_comparative_score=False,
                          contract='isolated native kernel; not whole-model speedup; not common FP32 score',
                          internal_policy=case['internal_policy'], log=str(log), cpu_affinity=cpus,
                          worker_limit=len(cpus), status='skipped')
            if case.get('skip_reason'):
                record['reason'] = case['skip_reason']
            else:
                env = diagnostic_cpu_environment(dict(environment, **case.get('environment', {})), cpus)
                env['MIMIR_EXECUTABLE'] = str((build / 'Tests' / case['target']).resolve())
                command = ['taskset', '-c', ','.join(map(str, cpus)), 'bash',
                           str((repo / 'run_mimir.sh').resolve()), *case['arguments']]
                try:
                    budget = _runner(runner)(command, env, log, timeout_s, memory_mib, cwd=directory)
                    record.update(budget, policy={key: env.get(key) for key in POLICY_VALUES})
                    record['status'] = budget['budget_status']
                    if record['status'] == 'completed':
                        record['measurement'] = measurement(log.read_text(errors='replace'), case, len(cpus))
                        record['status'] = 'ok'
                except Exception as error:
                    record.update(status='error', error=str(error))
            records.append(record)
            _write(directory / (stem + '.json'), record)
            _write(directory / 'records.json', records)
    return records
