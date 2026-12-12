#!/usr/bin/env python3
"""Notebook matrix coverage and protocol checks without downloading MNIST."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('colab_real_cells', ROOT / 'scripts/python/colab/add_real_benchmark.py')
cells = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cells)


class LossMatrix(unittest.TestCase):
    def cases(self, sweep, optimizer_override=None):
        environment = dict(PROFILE='quick', BACKEND='cpu', Path=Path)
        exec(cells.CONFIG, environment)
        environment.update(REAL_SWEEP=sweep, probe_indices=[0, 1])
        if optimizer_override:
            environment['REAL_OPTIMIZERS']['lion'].update(optimizer_override)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'train.labels.u8').write_bytes(b'\x00' * 8)
            (directory / 'test.labels.u8').write_bytes(b'\x00' * 4)
            (directory / 'VERSION').write_text('fixture')
            environment.update(REAL_DATA=directory, REPO=directory)
            body = ast.parse(cells.PREPARE).body[0].body
            assignments = [node for node in body if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id in ('REAL_PAIRS', 'REAL_CASES')
                                   for target in node.targets)]
            exec(compile(ast.Module(body=assignments, type_ignores=[]), '<matrix-fixture>', 'exec'), environment)
        return environment

    def test_full_crosses_every_optimizer_and_loss_with_unique_identity(self):
        environment = self.cases('full')
        cases = environment['REAL_CASES']
        self.assertEqual(len(cases), 63)
        self.assertEqual(len({case['case'] for case in cases}), 63)
        self.assertEqual({(case['optimizer'], case['recon_loss']) for case in cases},
                         {(optimizer, loss) for optimizer in environment['REAL_OPTIMIZERS']
                          for loss in environment['REAL_RECON_LOSSES']})
        for case in cases:
            self.assertGreaterEqual(case['verification_steps'], 8)
            self.assertTrue(case['adafactor_relative_step'])
            self.assertEqual(case['huber_delta'], 1.)
            self.assertEqual(case['charbonnier_eps'], .001)
            self.assertEqual(case['gaussian_nll_sigma'], 1.)

    def test_coverage_smoke_retains_all_names_without_claiming_full_factorial(self):
        environment = self.cases('coverage')
        cases = environment['REAL_CASES']
        self.assertEqual(len(cases), 15)
        self.assertEqual({case['optimizer'] for case in cases}, set(environment['REAL_OPTIMIZERS']))
        self.assertEqual({case['recon_loss'] for case in cases}, set(environment['REAL_RECON_LOSSES']))
        self.assertTrue(all(case['optimizer'] == 'adam' or case['recon_loss'] == 'mse' for case in cases))

    def test_per_optimizer_options_override_recorded_common_defaults(self):
        cases = self.cases('full', dict(beta2=.99, eps=1e-7))['REAL_CASES']
        for case in cases:
            self.assertEqual(case['beta2'], .99 if case['optimizer'] == 'lion' else .999)
            self.assertEqual(case['eps'], {'lion':1e-7,'rmsprop':1e-5}.get(case['optimizer'],1e-8))

    def test_generator_and_notebook_remain_synchronized_without_losing_other_sections(self):
        notebook = json.loads((ROOT / 'Colab-bench-multi-framework.ipynb').read_text())
        sources = [''.join(cell['source']).strip() for cell in notebook['cells']]
        for source in (cells.CONFIG, cells.PREPARE, cells.MATRIX, cells.MEASURE, cells.REPORT, cells.DOCUMENTATION):
            self.assertIn(source.strip(), sources)
        self.assertTrue(any('ARCHITECTURE_WORKLOADS=' in source for source in sources))
        self.assertTrue(any(cell.get('id') == 'colab-config-matrix-expansion' for cell in notebook['cells']))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))

    def test_helper_provenance_and_pair_reports_are_exported(self):
        assignment = next(node for node in ast.walk(ast.parse(cells.PREPARE))
                          if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                          and target.id == 'required_real' for target in node.targets))
        self.assertIn('colab_real_math.py', ast.literal_eval(assignment.value))
        self.assertIn('optimizer_parameters=REAL_OPTIMIZER_PARAMETERS', cells.PREPARE)
        self.assertIn("real-pair-leaderboard.csv", cells.REPORT)
        self.assertIn("real-configuration-leaderboard.csv", cells.REPORT)
        self.assertIn("optimizer-loss-coverage.csv", cells.REPORT)
        self.assertIn("groupby(['framework','optimizer','recon_loss']", cells.REPORT)
        self.assertIn("valid=all_valid[all_valid.recon_loss==recon_loss]", cells.REPORT)


if __name__ == '__main__':
    unittest.main()
