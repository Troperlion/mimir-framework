#!/usr/bin/env python3
"""Per-backend native forward/backward comparisons, with byte-exact values."""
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
    parser.add_argument('--candidate', type=Path, default=ROOT/'build/Tests/RuntimeBench.BackendDispatch')
    parser.add_argument('--backends', nargs='+', default=['CPU', 'OPENCL', 'VULKAN'])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.repeats > 0
    report = {'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              'candidate_sha256': hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
              'repeats': args.repeats, 'validation': 'exact outputs, input gradients, parameter and bias gradients', 'backends': {}}
    with tempfile.TemporaryDirectory(prefix='mimir-backends-') as temporary:
        for backend in args.backends:
            samples = {'baseline': [], 'candidate': []}
            reference = None
            unavailable = None
            for repeat in range(args.repeats):
                order = ['baseline', 'candidate'] if repeat % 2 == 0 else ['candidate', 'baseline']
                for mode in order:
                    dump = Path(temporary)/f'{backend}-{repeat}-{mode}.bin'
                    environment = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS','10'), MIMIR_DISABLE_ROCM='1',
                        MIMIR_DISABLE_OPENCL='0', MIMIR_DISABLE_VULKAN='0')
                    for name in ['OPENCL', 'VULKAN', 'CUDA']:
                        for feature in ['LINEAR', 'CONV', 'NORM', 'ATTENTION']:
                            environment[f'MIMIR_{name}_{feature}'] = '1'
                    run = subprocess.run([str(getattr(args, mode).resolve()), backend, str(dump)],
                        cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, timeout=120)
                    if run.returncode == 77:
                        unavailable = run.stdout.strip()
                        break
                    if run.returncode:
                        raise RuntimeError(run.stdout[-8000:])
                    result = json.loads(run.stdout.splitlines()[-1])
                    digest = hashlib.sha256(dump.read_bytes()).hexdigest()
                    if reference is None:
                        reference = digest
                    assert digest == reference, f'{backend}: changed numerical values ({mode}, repeat {repeat})'
                    samples[mode].append(result['cases'])
                if unavailable:
                    break
            if unavailable:
                report['backends'][backend] = {'status': 'unavailable', 'reason': unavailable}
                print(backend, 'UNAVAILABLE:', unavailable, flush=True)
            else:
                cases = []
                for index, original in enumerate(samples['baseline'][0]):
                    row = {'type': original['type'], 'elements': original['elements']}
                    for stage in ['forward_us', 'backward_us']:
                        row[stage] = {mode: statistics.median(values[index][stage] for values in runs)
                                      for mode, runs in samples.items()}
                    cases.append(row)
                report['backends'][backend] = {'status': 'exact', 'sha256': reference, 'cases': cases}
                print(backend, 'EXACT', len(cases), 'forward/backward cases', flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
