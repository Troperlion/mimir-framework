"""Constrained, reproducible whole-model benchmark used by the Colab notebook."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import time
import urllib.request

MNIST_URL='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
MNIST_SHA256='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

_GPU_POLICY_FILE = Path(__file__).with_name('colab_gpu_policy.py')
_gpu_policy_spec = importlib.util.spec_from_file_location('mimir_real_gpu_policy', _GPU_POLICY_FILE)
_GPU_POLICY = importlib.util.module_from_spec(_gpu_policy_spec)
_gpu_policy_spec.loader.exec_module(_GPU_POLICY)

_MATH_FILE = Path(__file__).with_name('colab_real_math.py')


class QualityGateError(RuntimeError):
    """Numerically valid fixed work, but the held-out quality target was missed."""


def execution_environment(environment):
    """Capture benchmark controls, never unrelated credentials/session state."""
    shared = {
        'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_PROC_BIND', 'OMP_PLACES',
        'OMP_WAIT_POLICY', 'OMP_DYNAMIC', 'OMP_MAX_ACTIVE_LEVELS',
        'GOMP_CPU_AFFINITY', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS', 'JAX_PLATFORMS',
        'PJRT_DEVICE', 'CUDA_VISIBLE_DEVICES', 'MIMIR_TPU', 'MIMIR_TPU_TARGET',
        'MIMIR_RUNTIME_AUTOTUNE',
    }
    prefixes = ('MIMIR_CPU_', 'MIMIR_GPU_', 'MIMIR_DISABLE_',
                'MIMIR_PLANNER_', 'MIMIR_ENABLE_')
    return {str(key): str(value) for key, value in sorted(environment.items())
            if key != 'MIMIR_PLANNER_JSON' and
            (key in shared or key.startswith(prefixes))}


def _observed_routes(result, requested_backend):
    """Only counter/trace evidence counts; target names alone prove no route."""
    backends = set()
    for key in ('optimizer_runtime_counts', 'reconstruction_loss_runtime_counts'):
        counts=result.get(key,{})
        if not isinstance(counts,dict):continue
        for backend, count in counts.items():
            if isinstance(count, (int, float)) and count > 0:
                backends.add(str(backend).upper())
    for line in (result.get('runtime_audit') or '').splitlines():
        if 'dispatchForwardLayer' in line:
            backends.update(value.upper() for value in re.findall(r'backend=([^\s]+)', line)
                            if value != 'FUSED_SKIP')
    return dict(backends=sorted(backends),
                cpu_fallback_observed=(requested_backend != 'cpu' and 'CPU' in backends)
                    if backends else None,
                scope='runtime counters and separate diagnostic dispatch trace; not inferred from requested backend')


def prepare_data(directory,hidden_sizes,seed,quick=False,archive=None):
    import numpy as np
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    archive=Path(archive) if archive else directory/'mnist.npz'
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        temporary=archive.with_suffix('.download')
        with urllib.request.urlopen(MNIST_URL,timeout=120) as source,temporary.open('wb') as target:
            import shutil
            shutil.copyfileobj(source,target)
        temporary.replace(archive)
    if sha256(archive)!=MNIST_SHA256:raise RuntimeError('MNIST SHA256 mismatch; remove the corrupt archive')
    with np.load(archive,allow_pickle=False) as data:
        order=np.random.default_rng(seed).permutation(len(data['x_train']))
        splits={'train':(data['x_train'][order],data['y_train'][order]),
                'valid':(data['x_test'][:2000],data['y_test'][:2000]),
                'test':(data['x_test'][2000:],data['y_test'][2000:])}
        for split,(x,y) in splits.items():
            count={'train':10000,'valid':500,'test':1500}[split] if quick else len(x)
            x=np.asarray(x[:count],np.uint8);y=np.asarray(y[:count],np.uint8)
            if x.shape[1:]!=(28,28) or np.any(y>=10):raise RuntimeError('Invalid MNIST dataset')
            x.tofile(directory/f'{split}.images.u8');y.tofile(directory/f'{split}.labels.u8')
    for hidden in sorted(set(hidden_sizes)):
        rng=np.random.default_rng(seed+hidden)
        params=[(rng.standard_normal((hidden,784))*np.sqrt(2/784)).astype('<f4'),np.zeros(hidden,'<f4'),
                (rng.standard_normal((10,hidden))/np.sqrt(hidden)).astype('<f4'),np.zeros(10,'<f4')]
        for i,p in enumerate(params):p.tofile(directory/f'weights-{hidden}-{i}.f32')
    provenance=dict(source=MNIST_URL,source_sha256=MNIST_SHA256,seed=seed,
        split='original train shuffled once; original test[0:2000] validation; test[2000:] held out',
        quick=quick,normalization='uint8 -> float32 / 255; one-hot labels; no augmentation',
        files={p.name:sha256(p) for p in sorted(directory.iterdir()) if p.suffix in {'.u8','.f32'}})
    (directory/'dataset-manifest.json').write_text(json.dumps(provenance,indent=2))
    return provenance


def first_step_reference(config):
    """Independent float64 forward/backward and stateful verification updates.

    Reuse the same first batch to expose momentum, bias corrections, relative
    steps and weight decay before resetting the measured training run.
    """
    import numpy as np
    spec=importlib.util.spec_from_file_location('mimir_real_math_reference',_MATH_FILE)
    math=importlib.util.module_from_spec(spec);spec.loader.exec_module(math)
    d=Path(config['data_dir']);h=config['hidden'];b=config['batch']
    shapes=[(h,784),(h,),(10,h),(10,)];p=[np.fromfile(d/f'weights-{h}-{i}.f32',dtype='<f4').reshape(shape).astype(np.float64) for i,shape in enumerate(shapes)]
    images=np.fromfile(d/'train.images.u8',dtype=np.uint8).reshape(-1,784)
    labels=np.fromfile(d/'train.labels.u8',dtype=np.uint8);index=np.arange(b)%len(images)
    # Match the float32 preprocessing, then calculate the reference in float64.
    x=(images[index].astype(np.float32)/np.float32(255)).astype(np.float64)
    target=np.eye(10)[labels[index]]
    state=None;losses=[];probes=[];first_prediction=None
    for step in range(1,config.get('verification_steps',8)+1):
        z=x@p[0].T+p[1];activation=np.maximum(z,0);out=activation@p[2].T+p[3]
        if config.get('recon_loss','mse')=='bce':out=1/(1+np.exp(-out))
        if first_prediction is None:first_prediction=out.ravel().copy()
        loss,delta=math.loss_and_gradient(out,target,config)
        if config.get('recon_loss','mse')=='bce':delta=delta*out*(1-out)
        dh=(delta@p[2])*(z>0)
        grads=[dh.T@x,dh.sum(0),delta.T@activation,delta.sum(0)]
        p,state=math.optimizer_update(p,grads,state,config,step)
        losses.append(float(loss))
        probes.append(np.concatenate([v.ravel() for v in p])[config['probe_indices']].copy())
    return dict(prediction=first_prediction,loss=losses[0],probe=probes[0],
                verification_losses=np.asarray(losses),verification_parameter_probes=np.asarray(probes))


def process_tree_memory(root):
    """Sample RSS and swap for the child AND its workers (not the notebook)."""
    rows={}
    for status in Path('/proc').glob('[0-9]*/status'):
        try:
            fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in status.read_text().splitlines() if ':' in line}
            pid=int(status.parent.name)
            rows[pid]=(int(fields['PPid']),int(fields.get('VmRSS','0 kB').split()[0])*1024,
                       int(fields.get('VmSwap','0 kB').split()[0])*1024)
        except (OSError,KeyError,ValueError):continue
    descendants={root}
    while True:
        expanded=descendants|{pid for pid,(parent,_,_) in rows.items() if parent in descendants}
        if expanded==descendants:break
        descendants=expanded
    return sum(rows[p][1] for p in descendants if p in rows),sum(rows[p][2] for p in descendants if p in rows)


def constrained_run(command,environment,log_path,timeout_s,memory_mib,cwd=None,poll_s=.05):
    limit=int(memory_mib*1024**2);started=time.monotonic();reason=None;peak_rss=peak_total=0
    with Path(log_path).open('w') as log:
        process=subprocess.Popen(list(map(str,command)),cwd=cwd,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                rss,swap=process_tree_memory(process.pid);peak_rss=max(peak_rss,rss);peak_total=max(peak_total,rss+swap)
                elapsed=time.monotonic()-started
                if rss+swap>limit:reason='memory_limit'
                elif elapsed>timeout_s:reason='time_limit'
                if reason:
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait();break
                if process.poll() is not None:break
                time.sleep(poll_s)
        except BaseException:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait();raise
        # Also clean up any lingering workers after normal exit.
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    return dict(process_wall_s=time.monotonic()-started,returncode=process.returncode,
        budget_status=reason or ('completed' if process.returncode==0 else 'process_error'),
        peak_tree_rss_mib=peak_rss/1024**2,peak_tree_rss_swap_mib=peak_total/1024**2,
        host_memory_limit_mib=memory_mib,process_time_limit_s=timeout_s,memory_poll_s=poll_s)


def validate_result(result,config,gold,min_accuracy):
    import numpy as np
    if result.get('status') not in ('measured','ok'):raise RuntimeError(result.get('error','Measurement missing')+'\n'+result.get('traceback',''))
    if result.get('case')!=config['case']:raise RuntimeError('Wrong result identity')
    for key in ('optimizer','recon_loss'):
        if key in config and result.get(key)!=config[key]:raise RuntimeError('Wrong result configuration: '+key)
    if result.get('framework')=='mimir':
        options=config.get('mimir',{})
        effective_mode=('cost' if options.get('planner_mode','cost')=='cost' and
                        options.get('cost_model',True) else
                        'static' if options.get('planner_mode','cost')=='static' else 'legacy')
        for phase in ('training_plan','inference_plan'):
            plan=result.get(phase,{})
            if options.get('planner_enabled',True):
                if not plan.get('planned') or plan.get('mode')!=effective_mode:
                    raise RuntimeError('Mimir planner mode differs from requested configuration: '+phase)
                expected_fusion=options.get('fusion',True) and (
                    phase!='training_plan' or options.get('fusion_train',True))
                if plan.get('fusion')!=expected_fusion:
                    raise RuntimeError('Mimir fusion setting differs from protocol: '+phase)
            elif plan.get('planned'):
                raise RuntimeError('Mimir planner unexpectedly active: '+phase)

    for key,expected in [('first_prediction',gold['prediction']),('first_parameter_probe',gold['probe']),('first_loss',gold['loss'])]:
        actual=np.asarray(result[key],float);expected=np.asarray(expected,float)
        if actual.shape!=expected.shape or not np.all(np.isfinite(actual)) or not np.allclose(actual,expected,atol=3e-5,rtol=4e-4):
            raise RuntimeError('First real training step differs from independent NumPy reference: '+key)
    for key in ('verification_losses','verification_parameter_probes'):
        if key not in gold:continue  # legacy fixtures without a stateful reference
        actual=np.asarray(result.get(key,[]),float);expected=np.asarray(gold[key],float)
        if actual.shape!=expected.shape or not np.all(np.isfinite(actual)) or not np.allclose(actual,expected,atol=3e-5,rtol=4e-4):
            raise RuntimeError('Stateful training updates differ from independent NumPy reference: '+key)
    for key in ('initialization_s','data_allocation_s','parameter_allocation_s','allocation_probe_s'):
        if key in result and (not np.isfinite(result[key]) or result[key]<=0):raise RuntimeError('Invalid phase time: '+key)
    if result['steps_completed']!=config['steps'] or result['examples_trained']!=config['steps']*config['batch']:
        raise RuntimeError('Fixed work incomplete')
    for key,count in [('train_step_samples_ms',config['steps']),('train_losses',config['steps'])]:
        values=np.asarray(result[key],float)
        if len(values)!=count or not np.all(np.isfinite(values)) or (key.endswith('_ms') and np.any(values<=0)):
            raise RuntimeError('Invalid metrics: '+key)
    test=result['test'];latencies=np.asarray(test['samples_ms'],float)
    if not len(latencies) or not np.all(np.isfinite(latencies)) or np.any(latencies<=0):raise RuntimeError('Invalid inference latencies')
    if not (0<=test['accuracy']<=1 and np.isfinite(test['mse']) and test['mse']>=0):raise RuntimeError('Invalid held-out quality')
    final=np.asarray(result['final_parameter_probe'],float)
    if final.shape!=(len(config['probe_indices']),) or not np.all(np.isfinite(final)):raise RuntimeError('Invalid trained parameters')
    if test['examples']!=config['test_examples'] or len(latencies)!=(config['test_examples']+config['batch']-1)//config['batch']:raise RuntimeError('Inference work incomplete')
    for key in ('train_wall_s','inference_wall_s','cold_step_ms','cold_predict_ms','worker_wall_s'):
        if not np.isfinite(result[key]) or result[key]<=0:raise RuntimeError('Invalid elapsed time: '+key)
    result['numerical_verified']=True
    result['quality_passed']=test['accuracy']>=min_accuracy
    if not result['quality_passed']:raise QualityGateError(f'Quality gate: test accuracy {test["accuracy"]:.3f} < {min_accuracy}')


def run_suite(directory,configs,frameworks,pythons,binary,worker,environment,affinity,trials,
              timeout_s,memory_mib,min_accuracy,seed,install_errors=None,resume=True):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);records=[]
    references={c['case']:first_step_reference(c) for c in configs}
    for config in configs:
        (directory/(config['case']+'.config.json')).write_text(json.dumps(config,indent=2,allow_nan=False))
    jobs=[(f,c,t) for t in range(trials) for c in configs for f in frameworks];random.Random(seed).shuffle(jobs)
    launcher=Path(__file__).resolve().parents[2]/'run_mimir.sh'
    execution_files={str(Path(source).resolve()):sha256(source) if Path(source).is_file() else None
                     for source in (binary,worker,launcher,Path(__file__),_GPU_POLICY_FILE,_MATH_FILE,
                                    Path(worker).with_name('colab_real_math.py')) if source is not None}
    for i,(framework,config,trial) in enumerate(jobs,1):
        stem=f'{config["case"]}.{framework}.{trial}';path=directory/(stem+'.json');log=directory/(stem+'.log')
        config_sha256=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        job_environment=dict(environment)
        if framework=='mimir':
            job_environment['MIMIR_EXECUTABLE']=str(Path(binary).resolve())
            job_environment['GOMP_CPU_AFFINITY']=' '.join(map(str,affinity))
            job_environment.update(config.get('mimir_environment',{}))
            if 'MIMIR_PLANNER_JSON' in job_environment:
                job_environment['MIMIR_PLANNER_JSON']=str(
                    directory/'planner-dumps'/(stem+'.json'))
            job_environment=_GPU_POLICY.environment(job_environment)
        launch_environment=execution_environment(job_environment)
        execution_identity=dict(environment=launch_environment,affinity=list(affinity),
                                sources=execution_files,
                                interpreter=str(pythons.get(framework,'')))
        execution_sha256=hashlib.sha256(json.dumps(execution_identity,sort_keys=True,
            separators=(',',':'),allow_nan=False).encode()).hexdigest()
        row=dict(framework=framework,backend=config['backend'],case=config['case'],trial=trial,
                 configuration_sha256=config_sha256,configuration_id=config.get('configuration_id'),
                 execution_fingerprint=execution_sha256,execution_environment=launch_environment,
                 cpu_affinity=list(affinity),status='error')
        print(f'Usage reel [{i}/{len(jobs)}] {stem}',flush=True)
        try:
            if resume and path.is_file():
                try:
                    cached=json.loads(path.read_text())
                except (OSError,ValueError) as error:
                    print(' -> résultat antérieur illisible, nouvel essai:',error,flush=True)
                else:
                    if (cached.get('configuration_sha256')==config_sha256 and
                        cached.get('execution_fingerprint')==execution_sha256 and
                        cached.get('framework')==framework and cached.get('backend')==config['backend'] and
                        cached.get('case')==config['case'] and cached.get('trial')==trial and cached.get('status')=='ok'):
                        validate_result(cached,config,references[config['case']],min_accuracy)
                        records.append(cached)
                        (directory/'records.json').write_text(json.dumps(records,indent=2,allow_nan=False))
                        print(' -> reprise: mesure valide déjà présente',flush=True)
                        continue
            path.unlink(missing_ok=True)
            Path(str(path)+'.progress.json').unlink(missing_ok=True)
            if framework in (install_errors or {}):raise RuntimeError(install_errors[framework])
            command=([ 'bash',Path(__file__).resolve().parents[2]/'run_mimir.sh',config['backend'],directory/(config['case']+'.config.json'),path] if framework=='mimir' else
                     [pythons[framework],worker,framework,config['backend'],directory/(config['case']+'.config.json'),path])
            command=['taskset','-c',','.join(map(str,affinity)),*command]
            budget=constrained_run(command,job_environment,log,timeout_s,memory_mib)
            row.update(budget)
            if budget['budget_status']!='completed':
                row['status']=budget['budget_status'];raise RuntimeError('Budget/process failure: '+budget['budget_status'])
            measured=json.loads(path.read_text())
            if measured.get('framework')!=framework or measured.get('backend')!=config['backend']:raise RuntimeError('Wrong framework/backend identity')
            row.update(measured)
            validate_result(row,config,references[config['case']],min_accuracy)
            row['status']='ok'
        except Exception as exc:
            if isinstance(exc,QualityGateError):row['status']='quality_failed'
            elif row['status'] in {'measured','running'}:row['status']='error'
            row['error']=str(exc)
            if log.exists():row['log_tail']=log.read_text(errors='replace')[-8000:]
            progress=Path(str(path)+'.progress.json')
            if progress.exists():
                try:row['partial_progress']=json.loads(progress.read_text())
                except (ValueError,OSError):pass
        row.update(trial=trial,case=config['case'],framework=framework,backend=config['backend'],
                   configuration_sha256=config_sha256,configuration_id=config.get('configuration_id'),
                   execution_fingerprint=execution_sha256,execution_environment=launch_environment,
                   cpu_affinity=list(affinity))
        if framework=='mimir':row['observed_routes']=_observed_routes(row,config['backend'])
        path.write_text(json.dumps(row,indent=2,allow_nan=False));records.append(row)
        (directory/'records.json').write_text(json.dumps(records,indent=2,allow_nan=False))
        print(' ->',row['status'],row.get('error',''),flush=True)
    return records


def summarize(records,configs,frameworks,trials):
    import numpy as np
    import pandas as pd
    rows=[]
    for f in frameworks:
        for config in configs:
            group=[r for r in records if r['framework']==f and r['case']==config['case']]
            good=len(group)==trials and all(r['status']=='ok' for r in group)
            quality_only=(len(group)==trials and all(r['status'] in ('ok','quality_failed') and r.get('numerical_verified') for r in group))
            row=dict(framework=f,case=config['case'],batch=config['batch'],hidden=config['hidden'],optimizer=config.get('optimizer','sgd'),recon_loss=config.get('recon_loss','mse'),
                status='ok' if good else 'quality_failed' if quality_only else 'incomplete',
                trials_ok=sum(r['status']=='ok' for r in group),trials_requested=trials)
            if good or quality_only:
                training=np.concatenate([r['train_step_samples_ms'] for r in group]);inference=np.concatenate([r['test']['samples_ms'] for r in group])
                row.update(train_examples_per_s=float(np.median([r['examples_trained']/r['train_wall_s'] for r in group])),
                    inference_examples_per_s=float(np.median([r['test']['examples']/r['inference_wall_s'] for r in group])),
                    step_median_ms=float(np.median(training)),step_p95_ms=float(np.percentile(training,95)),
                    step_iqr_ms=float(np.percentile(training,75)-np.percentile(training,25)),
                    train_wall_s_min=min(r['train_wall_s'] for r in group),train_wall_s_max=max(r['train_wall_s'] for r in group),
                    inference_p50_ms=float(np.median(inference)),inference_p95_ms=float(np.percentile(inference,95)),
                    cold_step_ms=float(np.median([r['cold_step_ms'] for r in group])),
                    worker_wall_s=float(np.median([r['worker_wall_s'] for r in group])),
                    process_wall_s=float(np.median([r['process_wall_s'] for r in group])),
                    peak_tree_rss_mib=max(r['peak_tree_rss_mib'] for r in group),
                    test_accuracy_min=min(r['test']['accuracy'] for r in group),test_mse_max=max(r['test']['mse'] for r in group),
                    goal_reached_all=all(r['time_to_goal_s'] is not None for r in group),
                    time_to_goal_s=float(np.median([r['time_to_goal_s'] for r in group])) if all(r['time_to_goal_s'] is not None for r in group) else None,
                    mode=group[0]['mode'],version=group[0]['version'],device=group[0]['device'],
                    optimizer_implementation=group[0].get('optimizer_implementation','see mode'))
                if all(r.get('train_losses') for r in group):
                    row['initial_train_loss']=float(np.median([r['train_losses'][0] for r in group]))
                    row['final_train_loss']=float(np.median([r['train_losses'][-1] for r in group]))
            if good or quality_only:
                for metric in ('data_allocation_s','initialization_s','parameter_allocation_s','allocation_probe_s','allocation_probe_rss_delta_mib','rss_after_initialization_mib'):
                    values=[r[metric] for r in group if metric in r]
                    if len(values)==trials:row[metric]=float(np.median(values))
                row['allocation_probe_device']=group[0].get('allocation_probe_device','unknown')
            if good and f=='mimir':
                inference=group[0].get('inference_plan',{})
                training=group[0].get('training_plan',{})
                row['mimir_planner_mode']=inference.get('mode','unknown')
                row['mimir_reconstruction_loss_backends']=' / '.join(sorted({backend for r in group for backend,count in r.get('reconstruction_loss_runtime_counts',{}).items() if count>0}))
                row['mimir_optimizer_backends']=' / '.join(sorted({backend for r in group for backend,count in r.get('optimizer_runtime_counts',{}).items() if count>0}))
                row['mimir_training_graph_fused_layers']=sum(n.get('graph_fused',False) for n in training.get('nodes',[]))
                row['mimir_inference_graph_fused_layers']=sum(n.get('graph_fused',False) for n in inference.get('nodes',[]))
                row['mimir_inference_kernel_fused_layers']=sum(n.get('kernel_fused',False) for n in inference.get('nodes',[]))
                row['mimir_observed_forward_backends']=' / '.join(sorted(set(
                    backend for r in group for line in r.get('runtime_audit','').splitlines() if 'dispatchForwardLayer' in line for backend in re.findall(r'backend=([^\s]+)',line) if backend!='FUSED_SKIP')))
                observations=[_observed_routes(r,config.get('backend','cpu')) for r in group]
                observed={backend for observation in observations for backend in observation['backends']}
                row['mimir_observed_backends']=' / '.join(sorted(observed))
                row['mimir_cpu_fallback_observed']=any(
                    observation['cpu_fallback_observed'] for observation in observations) if observed else None
            if not good:row['error']=' | '.join(sorted(set(r.get('error','missing trial') for r in group if r['status']!='ok'))) or 'missing trial'
            rows.append(row)
    eligible=[f for f in frameworks if sum(r['framework']==f and r['status']=='ok' for r in rows)==len(configs)]
    board=[]
    for f in frameworks:
        own=[r for r in rows if r['framework']==f];score=None
        if f in eligible and len(eligible)>=2:
            ratios=[]
            for row in own:
                contenders=[r for r in rows if r['case']==row['case'] and r['framework'] in eligible]
                for metric in ('train_examples_per_s','inference_examples_per_s'):
                    ratios.append(row[metric]/max(r[metric] for r in contenders))
            score=float(100*np.exp(np.mean(np.log(ratios))))
        lifecycle_score=None
        if f in eligible and len(eligible)>=2:
            # Cold process wall includes startup, initialization, allocation,
            # compilation, training and inference. Pair it with observed RSS.
            ratios=[]
            for row in own:
                contenders=[r for r in rows if r['case']==row['case'] and r['framework'] in eligible]
                for metric in ('process_wall_s','peak_tree_rss_mib'):
                    if any(r[metric]<=0 for r in contenders):break
                    ratios.append(min(r[metric] for r in contenders)/row[metric])
            if len(ratios)==2*len(configs):lifecycle_score=float(100*np.exp(np.mean(np.log(ratios))))
        board.append(dict(lifecycle_score_100=lifecycle_score,framework=f,coverage=f'{sum(r["status"]=="ok" for r in own)}/{len(configs)}',score_100=score,
                          status='ranked' if score is not None else 'incomplete' if f not in eligible else 'not enough complete contenders'))
    board=pd.DataFrame(board).sort_values('score_100',ascending=False,na_position='last').reset_index(drop=True)
    board['lifecycle_rank']=board['lifecycle_score_100'].rank(method='min',ascending=False)
    board['rank']=board['score_100'].rank(method='min',ascending=False)
    detail=pd.DataFrame(rows)
    for config in configs:
        baseline=[r for r in rows if r['framework']=='mimir' and r['case']==config['case'] and r['status']=='ok']
        if baseline:
            mask=(detail['case']==config['case']) & (detail['status']=='ok')
            for metric in ('train','inference'):
                column=metric+'_examples_per_s'
                detail.loc[mask,metric+'_speedup_vs_mimir']=detail.loc[mask,column]/baseline[0][column]
    return detail,board
