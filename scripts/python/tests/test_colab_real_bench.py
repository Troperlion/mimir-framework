#!/usr/bin/env python3
"""Focused integrity and resource-budget regression checks (no accelerator needed)."""
import importlib.util
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('colab_real_suite',ROOT/'scripts/python/benchmarks/colab_real_suite.py')
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
try:
    import numpy as np
    import pandas
except ImportError:
    np=None


class Provenance(unittest.TestCase):
    def test_per_case_override_cannot_restore_vulkan_in_cuda_child(self):
        calls=[]
        def runner(command,environment,log_path,timeout_s,memory_mib):
            calls.append(environment.copy())
            Path(command[-1]).write_text(json.dumps(dict(framework='mimir',backend='cuda',
                case='cuda-exclusive',status='measured')))
            Path(log_path).write_text('')
            return dict(budget_status='completed')
        config=dict(case='cuda-exclusive',backend='cuda',mimir_environment={
            'MIMIR_GPU_VULKAN':'1','MIMIR_DISABLE_VULKAN':'0'})
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(suite,'first_step_reference',return_value={}), \
                patch.object(suite,'validate_result'), \
                patch.object(suite,'constrained_run',side_effect=runner):
            rows=suite.run_suite(directory,[config],['mimir'],{},'/nonexistent/mimir',
                '/nonexistent/worker.py',{'MIMIR_DISABLE_CUDA':'0'},[0],1,5,128,.1,7)
        self.assertEqual(calls[0]['MIMIR_GPU_VULKAN'],'0')
        self.assertEqual(calls[0]['MIMIR_DISABLE_VULKAN'],'1')
        self.assertEqual(rows[0]['execution_environment']['MIMIR_DISABLE_VULKAN'],'1')

    def test_execution_environment_records_cpu_policies_without_session_secrets(self):
        controls={
            'MIMIR_CPU_ISA':'auto','MIMIR_CPU_LOW_PRECISION':'auto',
            'MIMIR_CPU_SHA':'scalar','MIMIR_CPU_HUGEPAGES':'off','MIMIR_CPU_ZERO':'libc',
            'MIMIR_GPU_SHARED_MEMORY':'off','OMP_PROC_BIND':'close','OMP_PLACES':'{0},{2}',
            'OMP_THREAD_LIMIT':'2','OMP_WAIT_POLICY':'passive',
        }
        self.assertEqual(suite.execution_environment(dict(controls,
            SECRET_TOKEN='never export',MIMIR_PLANNER_JSON='/tmp/volatile.json')),controls)

    def test_resume_requires_matching_cpu_policy_affinity_and_runtime_environment(self):
        calls=[]
        def fake_runner(command,environment,log_path,timeout_s,memory_mib):
            calls.append(environment.copy())
            Path(command[-1]).write_text(json.dumps(dict(framework='mimir',backend='cpu',
                case='environment-fixture',status='measured')))
            Path(log_path).write_text('')
            return dict(budget_status='completed')
        config=dict(case='environment-fixture',backend='cpu')
        base=dict(MIMIR_CPU_SHA='auto',OMP_PROC_BIND='close',OMP_PLACES='{0},{2}',
                  OMP_THREAD_LIMIT='2',MIMIR_GPU_SHARED_MEMORY='auto')
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(suite,'first_step_reference',return_value={}), \
                patch.object(suite,'validate_result'), \
                patch.object(suite,'constrained_run',side_effect=fake_runner):
            def run(environment,affinity=(0,2)):
                return suite.run_suite(directory,[config],['mimir'],{},'/nonexistent/mimir',
                    '/nonexistent/worker.py',environment,list(affinity),1,5,128,.1,7)[0]
            first=run(base)
            self.assertEqual(first['execution_environment']['MIMIR_CPU_SHA'],'auto')
            self.assertEqual(run(dict(base,SECRET_TOKEN='ignored'))['execution_fingerprint'],
                             first['execution_fingerprint'])
            self.assertEqual(len(calls),1)
            changed=run(dict(base,MIMIR_CPU_SHA='scalar'))
            self.assertNotEqual(first['execution_fingerprint'],changed['execution_fingerprint'])
            self.assertEqual(len(calls),2)
            run(dict(base,MIMIR_CPU_SHA='scalar'))
            self.assertEqual(len(calls),2)
            run(dict(base,MIMIR_CPU_SHA='scalar'),(2,0))
            self.assertEqual(len(calls),3)
            run(dict(base,OMP_THREAD_LIMIT='1'),(2,0))
            self.assertEqual(len(calls),4)

    def test_route_evidence_never_infers_gpu_execution_from_requested_backend(self):
        unknown=suite._observed_routes(dict(backend='cuda',device='GPU requested'),'cuda')
        self.assertEqual(unknown['backends'],[])
        self.assertIsNone(unknown['cpu_fallback_observed'])
        observed=suite._observed_routes(dict(optimizer_runtime_counts={'CPU':2,'CUDA':0},
            runtime_audit='dispatchForwardLayer backend=CPU\ndispatchForwardLayer backend=FUSED_SKIP'),'cuda')
        self.assertEqual(observed['backends'],['CPU'])
        self.assertTrue(observed['cpu_fallback_observed'])

    @staticmethod
    def checks(source):
        body=ast.parse(source).body[0].body
        measured=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign)
                      and any(isinstance(target,ast.Name) and target.id=='REAL_RECORDS'
                              for target in node.targets))
        return compile(ast.Module(body=body[measured+1:],type_ignores=[]),'<real-benchmark-integrity>','exec')

    def test_notebook_and_generator_check_registered_helpers_and_real_mutations(self):
        notebook=json.loads((ROOT/'Colab-bench-multi-framework.ipynb').read_text())
        notebook_source=next(''.join(cell['source']) for cell in notebook['cells']
                             if 'REAL_RECORDS=REAL_SUITE.run_suite(' in ''.join(cell.get('source',[])))
        generator=ast.parse((ROOT/'scripts/python/colab/add_real_benchmark.py').read_text())
        generated_source=next(ast.literal_eval(node.value) for node in generator.body
                              if isinstance(node,ast.Assign)
                              and any(isinstance(target,ast.Name) and target.id=='MEASURE'
                                      for target in node.targets))
        mutations={
            'unchanged':None,
            'changed_matrix':'colab_config_matrix.py',
            'removed_matrix':'colab_config_matrix.py',
            'changed_worker':'colab_real_worker.py',
            'changed_native':'colab_real_model.cpp',
            'changed_architecture':'colab_architecture_worker.py',
            'added_real':'colab_real_added.py',
            'added_architecture':'colab_architecture_added.py',
            'changed_data':'Donnees modifiees',
            'unrelated_file':None,
        }
        for origin,source in [('notebook',notebook_source),('generator',generated_source)]:
            checks=self.checks(source)
            for mutation,error in mutations.items():
                with self.subTest(origin=origin,mutation=mutation),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary);real_source=root/'sources';real_source.mkdir()
                    real_native_source=root/'native-sources' if origin=='generator' else real_source
                    real_native_source.mkdir(exist_ok=True)
                    for name in ['colab_real_suite.py','colab_real_worker.py','colab_real_model.cpp',
                                 'colab_architecture_suite.py','colab_architecture_worker.py','colab_config_matrix.py']:
                        source_dir=real_native_source if name.endswith('.cpp') else real_source
                        (source_dir/name).write_text('original fixture\n')
                    expected={p.name:suite.sha256(p) for source_dir in (real_source,real_native_source)
                              for p in source_dir.iterdir()}
                    real_data=root/'data';real_data.mkdir()
                    for name in ['train.images.u8','train.labels.u8','weights-2-0.f32']:
                        (real_data/name).write_bytes(b'\x01\x02\x03\x04')
                    expected_data={p.name:suite.sha256(p) for p in real_data.iterdir()}
                    provenance={'sources':dict(expected)}
                    if mutation=='removed_matrix':(real_source/'colab_config_matrix.py').unlink()
                    elif mutation=='changed_data':(real_data/'train.images.u8').write_bytes(b'changed')
                    elif mutation=='unrelated_file':(real_source/'notes.txt').write_text('not a benchmark source')
                    elif error:
                        source_dir=real_native_source if error.endswith('.cpp') else real_source
                        (source_dir/error).write_text('modified or newly added\n')
                    environment=dict(provenance=provenance,real_source=real_source,REAL_SUITE=suite,
                                     real_native_source=real_native_source,
                                     REAL_DATA=real_data,REAL_DATA_MANIFEST={'files':dict(expected_data)})
                    if error:
                        with self.assertRaisesRegex(AssertionError,error):exec(checks,environment)
                    else:exec(checks,environment)
                    self.assertEqual(provenance['sources'],expected)
                    self.assertEqual(environment['REAL_DATA_MANIFEST']['files'],expected_data)


class Budgets(unittest.TestCase):
    @unittest.skipIf(np is None,'requires numpy and pandas')
    def test_report_keeps_optimizer_cases_separate(self):
        notebook=json.loads((ROOT/'Colab-bench-multi-framework.ipynb').read_text())
        source=next(''.join(c['source']) for c in notebook['cells']
                    if 'valid.pivot(' in ''.join(c['source']))
        generator=ast.parse((ROOT/'scripts/python/colab/add_real_benchmark.py').read_text())
        report=next(n.value.value for n in generator.body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='REPORT' for t in n.targets))
        self.assertEqual(source.strip(),report.strip())
        pivot=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Call)
                   and isinstance(n.func,ast.Attribute) and n.func.attr=='pivot')
        valid=pandas.DataFrame([dict(batch=64,framework=f,case='batch-64-'+opt,
                                    train_examples_per_s=i+1)
                               for f in ('mimir','jax') for i,opt in enumerate(('sgd','adam','adamw'))])
        table=eval(compile(ast.Expression(body=pivot),'<report-pivot>','eval'),
                   dict(valid=valid,metric='train_examples_per_s'))
        self.assertEqual(table.shape,(3,2))
        self.assertEqual(set(table.index),{'batch-64-sgd','batch-64-adam','batch-64-adamw'})

    @unittest.skipUnless(sys.platform=='linux','requires Linux /proc and process groups')
    def test_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            result=suite.constrained_run([sys.executable,'-c','import time; time.sleep(10)'],dict(os.environ),Path(d)/'log',.2,512)
            self.assertEqual(result['budget_status'],'time_limit')
            self.assertLess(result['process_wall_s'],5)

    @unittest.skipUnless(sys.platform=='linux','requires Linux /proc and process groups')
    def test_child_memory_counted(self):
        script="import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; b=bytearray(96*1024*1024); time.sleep(10)']); time.sleep(10)"
        with tempfile.TemporaryDirectory() as d:
            result=suite.constrained_run([sys.executable,'-c',script],dict(os.environ),Path(d)/'log',5,48)
            self.assertEqual(result['budget_status'],'memory_limit')
            self.assertGreater(result['peak_tree_rss_mib'],48)


@unittest.skipIf(np is None,'numpy/pandas not installed')
class Ranking(unittest.TestCase):
    @staticmethod
    def measured_fixture():
        return dict(case='toy',status='measured',first_prediction=[0.]*20,first_parameter_probe=[0.,0.],first_loss=0.,
            steps_completed=2,examples_trained=4,train_step_samples_ms=[1.,2.],train_losses=[0.,0.],
            test=dict(accuracy=.9,mse=.1,samples_ms=[1.],examples=2),final_parameter_probe=[0.,0.],
            train_wall_s=1.,inference_wall_s=1.,cold_step_ms=1.,cold_predict_ms=1.,worker_wall_s=2.)

    def test_stateful_verification_checks_late_update_and_cached_results(self):
        config=dict(case='toy',batch=2,steps=2,probe_indices=[0,1],test_examples=2,
                    optimizer='radam',recon_loss='huber',verification_steps=8)
        gold=dict(prediction=np.zeros(20),probe=np.zeros(2),loss=0.,
                  verification_losses=np.zeros(8),verification_parameter_probes=np.zeros((8,2)))
        result=dict(self.measured_fixture(),optimizer='radam',recon_loss='huber',
                    verification_losses=[0.]*8,verification_parameter_probes=[[0.,0.] for _ in range(8)])
        suite.validate_result(result,config,gold,.8)
        self.assertTrue(result['numerical_verified'])
        result['status']='ok'  # a resumable persisted measurement
        suite.validate_result(result,config,gold,.8)
        result['verification_parameter_probes'][-1][1]=.01
        with self.assertRaisesRegex(RuntimeError,'Stateful training updates'):
            suite.validate_result(result,config,gold,.8)
        result['verification_parameter_probes'][-1][1]=0.
        result['recon_loss']='mse'
        with self.assertRaisesRegex(RuntimeError,'Wrong result configuration'):
            suite.validate_result(result,config,gold,.8)

    def test_quality_failure_is_distinct_and_never_ranked(self):
        config=dict(case='toy',batch=2,hidden=4,steps=2,probe_indices=[0,1],test_examples=2)
        gold=dict(prediction=np.zeros(20),probe=np.zeros(2),loss=0.)
        result=self.measured_fixture();result['test']['accuracy']=.2
        with self.assertRaises(suite.QualityGateError):suite.validate_result(result,config,gold,.8)
        self.assertTrue(result['numerical_verified'])
        self.assertFalse(result['quality_passed'])
        result.update(status='quality_failed',framework='mimir',trial=0,mode='fixture',version='fixture',
                      device='cpu',process_wall_s=2.,peak_tree_rss_mib=10.,time_to_goal_s=None)
        detail,board=suite.summarize([result],[config],['mimir'],1)
        self.assertEqual(detail.iloc[0]['status'],'quality_failed')
        self.assertGreater(detail.iloc[0]['train_examples_per_s'],0)
        self.assertTrue(np.isnan(board.iloc[0]['rank']))

    def test_incomplete_excluded_and_geometric_score(self):
        def record(framework,trial,train_s,infer_s):
            return dict(framework=framework,case='toy',trial=trial,status='ok',train_step_samples_ms=[1.,2.],
                train_wall_s=train_s,examples_trained=128,cold_step_ms=1.,worker_wall_s=2.,process_wall_s=2.1,
                peak_tree_rss_mib=10.,time_to_goal_s=None,mode='unit-test fixture',version='fixture',device='cpu',
                test=dict(samples_ms=[1.,2.],examples=64,accuracy=.9,mse=.1),inference_wall_s=infer_s)
        records=[record(f,t,train,infer) for f,train,infer in [('mimir',1.28,.64),('pytorch',.64,.16)] for t in (0,1)]
        records.append(dict(framework='jax',case='toy',trial=0,status='memory_limit',error='fixture limit'))
        detail,board=suite.summarize(records,[dict(case='toy',batch=64,hidden=4)],['mimir','pytorch','jax'],2)
        scores=board.set_index('framework')
        self.assertAlmostEqual(scores.loc['mimir','score_100'],100*np.sqrt(.5*.25))
        self.assertAlmostEqual(scores.loc['pytorch','score_100'],100)
        self.assertTrue(np.isnan(scores.loc['jax','score_100']))
        self.assertTrue(np.isnan(scores.loc['jax','rank']))
        self.assertTrue(detail[detail.framework=='mimir'].time_to_goal_s.isna().all())
        self.assertTrue(np.isnan(scores.loc['jax','lifecycle_score_100']))
        for row in records:
            if row['framework'] in ('mimir','pytorch'):
                row['process_wall_s']=4. if row['framework']=='mimir' else 2.
                row['peak_tree_rss_mib']=20. if row['framework']=='mimir' else 10.
        _,costs=suite.summarize(records,[dict(case='toy',batch=64,hidden=4)],['mimir','pytorch','jax'],2)
        costs=costs.set_index('framework')
        self.assertAlmostEqual(costs.loc['mimir','lifecycle_score_100'],50.)
        self.assertAlmostEqual(costs.loc['pytorch','lifecycle_score_100'],100.)

    def test_mimir_requires_the_requested_planner(self):
        config=dict(case='toy',mimir=dict(planner_mode='cost'))
        result=dict(case='toy',framework='mimir',status='measured',training_plan=dict(planned=False))
        with self.assertRaisesRegex(RuntimeError,'planner mode differs from requested configuration'):
            suite.validate_result(result,config,{},.8)
        result['training_plan']=dict(planned=True,mode='static',fusion=True)
        with self.assertRaisesRegex(RuntimeError,'planner mode differs from requested configuration'):
            suite.validate_result(result,config,{},.8)

    def test_training_fusion_is_independent_from_inference_fusion(self):
        gold=dict(prediction=np.zeros(20),probe=np.zeros(2),loss=0.)
        for inference in (False,True):
            for training in (False,True):
                config=dict(case='toy',batch=2,steps=2,probe_indices=[0,1],test_examples=2,
                            mimir=dict(planner_mode='cost',fusion=inference,fusion_train=training))
                result=dict(self.measured_fixture(),framework='mimir',
                            training_plan=dict(planned=True,mode='cost',fusion=inference and training),
                            inference_plan=dict(planned=True,mode='cost',fusion=inference))
                suite.validate_result(result,config,gold,.8)
                result['training_plan']['fusion']=not (inference and training)
                with self.assertRaisesRegex(RuntimeError,'fusion setting differs.*training_plan'):
                    suite.validate_result(result,config,gold,.8)

    def test_quality_and_elapsed_times_cannot_bypass_gate(self):
        config=dict(case='toy',batch=2,steps=2,probe_indices=[0,1],test_examples=2)
        gold=dict(prediction=np.zeros(20),probe=np.zeros(2),loss=0.)
        measured=dict(case='toy',status='measured',first_prediction=[0.]*20,first_parameter_probe=[0.,0.],first_loss=0.,
            steps_completed=2,examples_trained=4,train_step_samples_ms=[1.,2.],train_losses=[0.,0.],
            test=dict(accuracy=.9,mse=.1,samples_ms=[1.],examples=2),final_parameter_probe=[0.,0.],
            train_wall_s=1.,inference_wall_s=1.,cold_step_ms=1.,cold_predict_ms=1.,worker_wall_s=2.)
        suite.validate_result(measured,config,gold,.8)
        measured['test']['accuracy']=.1
        with self.assertRaisesRegex(RuntimeError,'Quality gate'):suite.validate_result(measured,config,gold,.8)
        measured['test']['accuracy']=.9;measured['train_wall_s']=float('nan')
        with self.assertRaisesRegex(RuntimeError,'elapsed'):suite.validate_result(measured,config,gold,.8)


if __name__=='__main__':unittest.main()
