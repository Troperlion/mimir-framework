"""CUDA/Vulkan exclusivity without loading accelerator libraries."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('colab_gpu_policy',
    ROOT / 'scripts/python/benchmarks/colab_gpu_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class GpuPolicy(unittest.TestCase):
    def test_cuda_removes_vulkan_but_preserves_other_requested_runtimes(self):
        original = ['vulkan', 'cuda', 'opencl']
        self.assertEqual(policy.normalize_runtimes(original), ['cuda', 'opencl'])
        self.assertEqual(original, ['vulkan', 'cuda', 'opencl'])
        self.assertEqual(policy.normalize_runtimes(['vulkan', 'opencl']), ['vulkan', 'opencl'])
        for value in ('cuda', ['cuda', 'cuda'], ['rocm']):
            with self.assertRaises(ValueError):policy.normalize_runtimes(value)

    def test_cuda_enablement_disables_both_vulkan_flags(self):
        for controls in ({'MIMIR_GPU_CUDA': '1'},
                         {'MIMIR_DISABLE_CUDA': '0', 'MIMIR_GPU_CUDA': '0'},
                         {'MIMIR_DISABLE_CUDA': '', 'MIMIR_GPU_CUDA': '1'}):
            with self.subTest(controls=controls):
                original = dict(controls, MIMIR_GPU_VULKAN='1', MIMIR_DISABLE_VULKAN='0')
                actual = policy.environment(original)
                self.assertEqual(actual['MIMIR_GPU_VULKAN'], '0')
                self.assertEqual(actual['MIMIR_DISABLE_VULKAN'], '1')
                self.assertEqual(original['MIMIR_DISABLE_VULKAN'], '0')

    def test_explicitly_disabled_cuda_preserves_vulkan_only_experiment(self):
        original = dict(MIMIR_GPU_CUDA='1', MIMIR_DISABLE_CUDA='1',
                        MIMIR_GPU_VULKAN='1', MIMIR_DISABLE_VULKAN='0')
        self.assertFalse(policy.cuda_active(original))
        self.assertEqual(policy.environment(original), original)

    def test_missing_cuda_request_uses_launcher_disabled_default(self):
        original = dict(MIMIR_GPU_VULKAN='1', MIMIR_DISABLE_VULKAN='0')
        self.assertFalse(policy.cuda_active(original))
        self.assertEqual(policy.environment(original), original)
        with self.assertRaises(ValueError):policy.cuda_active({'MIMIR_GPU_CUDA': 'invalid'})


if __name__ == '__main__':
    unittest.main()
