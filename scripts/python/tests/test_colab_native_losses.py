#!/usr/bin/env python3
"""Optional CPU native parity: MIMIR_COLAB_REAL_BINARY=/path/to/mimir_colab_real.

Synthetic inputs verify equations, state/reset and report contracts. They do
not establish MNIST convergence, accelerator placement or Colab performance.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/python/benchmarks' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


suite = load('native_loss_suite', 'colab_real_suite.py')
math = load('native_loss_math', 'colab_real_math.py')
try:
    import numpy as np
except ImportError:
    np = None
BINARY = os.environ.get('MIMIR_COLAB_REAL_BINARY')


@unittest.skipUnless(np is not None and BINARY, 'requires NumPy and MIMIR_COLAB_REAL_BINARY')
class NativeLossParity(unittest.TestCase):
    def test_all_optimizers_losses_and_reset(self):
        binary = Path(BINARY).resolve()
        self.assertTrue(binary.is_file(), str(binary))
        # Keep host startup settings; discard inherited Mimir/OMP policies so
        # this check can never opt into an accelerator, including ROCm.
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(('MIMIR_', 'OMP_', 'GOMP_'))}
        environment.update(OMP_NUM_THREADS='1', MIMIR_TPU='0', MIMIR_DISABLE_CPU='0',
                           MIMIR_RUNTIME_AUTOTUNE='0')
        for backend in ('CUDA', 'ROCM', 'OPENCL', 'VULKAN'):
            environment['MIMIR_GPU_' + backend] = '0'
            environment['MIMIR_DISABLE_' + backend] = '1'
        rng = np.random.default_rng(42)
        hidden, batch, examples = 8, 4, 12
        initial = [(rng.standard_normal((hidden, 784)) * .05).astype('<f4'),
                   np.zeros(hidden, '<f4'),
                   (rng.standard_normal((10, hidden)) * .1).astype('<f4'),
                   np.zeros(10, '<f4')]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = {}
            for split in ('train', 'valid', 'test'):
                images = rng.integers(0, 256, (examples, 784), dtype=np.uint8)
                labels = rng.integers(0, 10, examples, dtype=np.uint8)
                images.tofile(directory / (split + '.images.u8'))
                labels.tofile(directory / (split + '.labels.u8'))
                data[split] = images, labels
            for i, parameter in enumerate(initial):
                parameter.tofile(directory / f'weights-{hidden}-{i}.f32')
            config = dict(data_dir=str(directory), backend='cpu', hidden=hidden,
                          batch=batch, steps=2, lr=.001, eval_every=1,
                          target_accuracy=.8, test_examples=examples,
                          verification_steps=8,
                          probe_indices=list(range(sum(p.size for p in initial))),
                          huber_delta=.1, charbonnier_eps=.005,
                          gaussian_nll_sigma=.7, adafactor_relative_step=True,
                          mimir=dict(planner_mode='cost', allow_cpu_fallback=True,
                                     runtime_autotune=False))
            for optimizer in math.OPTIMIZERS:
                for loss in math.RECON_LOSSES:
                    with self.subTest(optimizer=optimizer, loss=loss):
                        config.update(case=optimizer + '-' + loss, optimizer=optimizer,
                                      recon_loss=loss,
                                      weight_decay=.01 if optimizer in ('adamw', 'lion', 'lamb') else 0.)
                        config_path, result_path = directory / 'config.json', directory / 'result.json'
                        config_path.write_text(json.dumps(config))
                        process = subprocess.run([str(binary), 'cpu', str(config_path), str(result_path)],
                                                 env=environment, capture_output=True, text=True, timeout=30)
                        self.assertEqual(process.returncode, 0, process.stderr)
                        result = json.loads(result_path.read_text())
                        reference = suite.first_step_reference(config)
                        # Exercise the production validator, including graph
                        # plans, timed work, inference counts and all 8 updates.
                        suite.validate_result(result, config, reference, min_accuracy=0.)
                        self.assertTrue(result['numerical_verified'])
                        self.assertIn('CPU', result['optimizer_runtime_counts'])
                        self.assertIn('CPU', result['reconstruction_loss_runtime_counts'])
                        # Cold verification and route diagnostics must leave no
                        # optimizer state behind in the measured training run.
                        parameters = [p.astype(np.float64) for p in initial]
                        state = None
                        images, labels = data['train']
                        for step in range(1, config['steps'] + 1):
                            indexes = (np.arange(batch) + (step - 1) * batch) % examples
                            x = (images[indexes].astype(np.float32) / np.float32(255)).astype(np.float64)
                            y = np.eye(10)[labels[indexes]]
                            z = x @ parameters[0].T + parameters[1]
                            activation = np.maximum(z, 0)
                            prediction = activation @ parameters[2].T + parameters[3]
                            if loss == 'bce':
                                prediction = 1 / (1 + np.exp(-prediction))
                            _, gradient = math.loss_and_gradient(prediction, y, config)
                            if loss == 'bce':
                                gradient *= prediction * (1 - prediction)
                            hidden_gradient = (gradient @ parameters[2]) * (z > 0)
                            gradients = [hidden_gradient.T @ x, hidden_gradient.sum(0),
                                         gradient.T @ activation, gradient.sum(0)]
                            parameters, state = math.optimizer_update(parameters, gradients, state,
                                                                      config, step)
                        np.testing.assert_allclose(result['final_parameter_probe'],
                                                   np.concatenate([p.ravel() for p in parameters]),
                                                   atol=3e-5, rtol=4e-4)


if __name__ == '__main__':
    unittest.main()
