#!/usr/bin/env python3
"""Compare native Mimir binaries through the production launcher, exactly.

Timings are medians of independent processes in alternating order. Numerical
checks compare raw inference outputs and trained weights, not tolerances.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, default=ROOT/'build/Tests/mimir_bench_whole_model')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--autotune', choices=['0', '1'], default='0')
    args = parser.parse_args()
    assert args.repeats > 0 and args.steps > 0
    cases = [
        ('linear', 'float32', 2, 64, 16, 8, 'Linear'),
        ('linear_batch1', 'float32', 2, 64, 1, 8, 'Linear'),
        ('linear_large', 'float32', 2, 256, 32, 4, 'Linear'),
        ('attention', 'float32', 2, 64, 16, 4, 'SelfAttention'),
        ('linear_f16', 'float16', 2, 64, 16, 4, 'Linear'),
        ('linear_bf16', 'bfloat16', 2, 64, 16, 4, 'Linear'),
    ]
    cases += [(f'optimizer_{optimizer}', 'float32', optimizer, 32, 4, 2, 'Linear')
              for optimizer in range(9)]
    stages = ['training', 'inference', 'forward_stage', 'backward_stage', 'optimizer_stage']
    report = {'autotune': args.autotune, 'steps': args.steps, 'repeats': args.repeats,
              'baseline': str(args.baseline.resolve()), 'candidate': str(args.candidate.resolve()),
              'validation': 'byte-identical final inference outputs and trained weights', 'cases': []}
    with tempfile.TemporaryDirectory(prefix='mimir-latency-') as temporary:
        work = Path(temporary)
        for name, dtype, optimizer, features, batch, pairs, layer in cases:
            samples = {'baseline': [], 'candidate': []}
            reference = None
            for repeat in range(args.repeats):
                order = ['baseline', 'candidate'] if repeat % 2 == 0 else ['candidate', 'baseline']
                for mode in order:
                    dump = work/f'{name}-{repeat}-{mode}.bin'
                    environment = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '10'),
                        MIMIR_EXECUTABLE=str(getattr(args, mode).resolve()), MIMIR_BENCH_VALUES=str(dump),
                        MIMIR_RUNTIME_AUTOTUNE=args.autotune, MIMIR_DISABLE_ROCM='1', MIMIR_DISABLE_CUDA='1',
                        MIMIR_DISABLE_OPENCL='1', MIMIR_DISABLE_VULKAN='1')
                    run = subprocess.run([str(ROOT/'run_mimir.sh'), dtype, str(args.steps), str(optimizer),
                        str(features), str(batch), str(pairs), layer], cwd=ROOT, env=environment,
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
                    if run.returncode:
                        raise RuntimeError(run.stdout[-8000:])
                    result = json.loads(run.stdout.splitlines()[-1])
                    digest = hashlib.sha256(dump.read_bytes()).hexdigest()
                    if reference is None:
                        reference = digest
                    assert digest == reference, f'{name}: numerical mismatch ({mode}, repeat {repeat})'
                    samples[mode].append(result)
            row = {'name': name, 'sha256': reference, 'dtype': dtype, 'optimizer': optimizer}
            for metric in ['initialize_ms', 'cold_trainstep_ms', 'cold_inference_ms', 'peak_rss_kib']:
                row[metric] = {mode: statistics.median(sample[metric] for sample in values)
                               for mode, values in samples.items()}
            row['execution_profiles'] = {mode: [sample['execution_profiles'] for sample in values]
                                         for mode, values in samples.items()}
            for stage in stages:
                row[stage] = {mode: {key: statistics.median(sample[stage][key] for sample in values)
                    for key in ['median_ms', 'p95_ms', 'new_allocations_per_call', 'new_bytes_per_call']}
                    for mode, values in samples.items()}
            report['cases'].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print(name, 'EXACT', ' '.join(f'{stage}={row[stage]["baseline"]["median_ms"]:.4f}'
                f'->{row[stage]["candidate"]["median_ms"]:.4f}ms' for stage in ['training', 'inference']), flush=True)


if __name__ == '__main__':
    main()
