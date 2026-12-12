"""Real MNIST training/inference adapters. One framework and device per process."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

from colab_real_math import OPTIMIZERS, RECON_LOSSES, TensorMath, reconstruction_loss, optimizer_update, optimizer_state


_CONFIGURED_FRAMEWORKS=set()


def rss_mib():
    # Resident host memory, never an allocator counter or VRAM estimate.
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])/1024
    return 0.


def allocation_probe(allocate, synchronize):
    before=rss_mib();started=time.perf_counter()
    value=allocate();synchronize(value)
    return dict(allocation_probe_s=time.perf_counter()-started,
                allocation_probe_rss_delta_mib=rss_mib()-before,
                allocation_probe_bytes=16*1024*1024)



def make_adapter(framework, backend, config, initial):
    import numpy as np
    h=config['hidden'];lr=config['lr']
    name=config.get('optimizer','sgd');wd=config.get('weight_decay',0.)
    if name not in OPTIMIZERS:raise ValueError(name)
    loss_name=config.get('recon_loss','mse')
    if loss_name not in RECON_LOSSES:raise ValueError(loss_name)
    if framework=='pytorch':
        if backend=='tpu':os.environ['PJRT_DEVICE']='TPU'
        import torch
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
        if 'pytorch' not in _CONFIGURED_FRAMEWORKS:
            torch.set_num_interop_threads(1)
            _CONFIGURED_FRAMEWORKS.add('pytorch')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        xm=None
        if backend=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
            device=torch.device('cuda:0')
        elif backend=='tpu':
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr
            if xr.device_type()!='TPU':raise RuntimeError('XLA is not TPU')
            device=xm.xla_device()
        else:device=torch.device('cpu')
        class Adapter:
            mode='torch.nn.Sequential + autograd + '+name
            optimizer_implementation=({'sgd':'torch.optim.SGD','adam':'torch.optim.Adam','adamw':'torch.optim.AdamW','rmsprop':'torch.optim.RMSprop'}.get(name,'comparable tensor equations (Mimir variant)'))
            version=torch.__version__
            device_name=str(device)
            def __init__(self):
                self.model=torch.nn.Sequential(torch.nn.Linear(784,h),torch.nn.ReLU(),torch.nn.Linear(h,10)).to(device)
                if loss_name=='bce':self.model.append(torch.nn.Sigmoid())
                self.math=TensorMath('torch')
                if name in ('sgd','adam','adamw','rmsprop'):
                    options=dict(lr=lr,weight_decay=wd if name=='adamw' else 0.)
                    if name in ('adam','adamw'):options.update(betas=(config.get('beta1',.9),config.get('beta2',.999)),eps=config.get('eps',1e-8))
                    if name=='rmsprop':options.update(alpha=config.get('rmsprop_alpha',.99),eps=config.get('eps',1e-8),momentum=0.,centered=False)
                    self.optimizer=({'sgd':torch.optim.SGD,'adam':torch.optim.Adam,'adamw':torch.optim.AdamW,'rmsprop':torch.optim.RMSprop}[name])(self.model.parameters(),**options)
                else:self.optimizer=None
                if any(p.device.type!=device.type for p in self.model.parameters()):raise RuntimeError('Wrong parameter device')
                self.reset()
            def allocation(self):
                return allocation_probe(lambda:torch.ones(4*1024*1024,device=device),lambda value:self.sync())
            def sync(self):
                if xm is not None:xm.mark_step();xm.wait_device_ops()
                elif backend=='cuda':torch.cuda.synchronize(device)
            def reset(self):
                with torch.no_grad():
                    for p,v in zip(self.model.parameters(),initial):p.copy_(torch.from_numpy(v.copy()).to(device))
                if self.optimizer is not None:self.optimizer.state.clear()
                self.state=None;self.step=0;self.model.zero_grad(set_to_none=True);self.sync()
            def train(self,x,y,probe=False):
                self.model.train();self.model.zero_grad(set_to_none=True)
                xx=torch.from_numpy(x).to(device);yy=torch.from_numpy(y).to(device)
                out=self.model(xx);loss=reconstruction_loss(out,yy,config,self.math);loss.backward()
                if self.optimizer is not None:self.optimizer.step()
                else:
                    self.step+=1
                    with torch.no_grad():
                        parameters=list(self.model.parameters())
                        updated,self.state=optimizer_update(parameters,[p.grad for p in parameters],self.state,config,self.step,self.math)
                        for parameter,value in zip(parameters,updated):parameter.copy_(value)
                self.sync()
                return float(loss.detach().cpu()),out.detach().cpu().numpy() if probe else None
            def predict(self,x):
                self.model.eval()
                with torch.no_grad():out=self.model(torch.from_numpy(x).to(device))
                self.sync();return out.detach().cpu().numpy()
            def parameters(self):return [p.detach().cpu().numpy().copy() for p in self.model.parameters()]
        return Adapter()
    if framework=='jax':
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_default_matmul_precision','highest')
        wanted={'cpu':'cpu','cuda':'gpu','tpu':'tpu'}[backend];device=jax.devices(wanted)[0]
        if device.platform!=wanted:raise RuntimeError('Wrong JAX device')
        math=TensorMath('jax')
        def forward(p,x):
            out=jax.nn.relu(x@p[0].T+p[1])@p[2].T+p[3]
            return jax.nn.sigmoid(out) if loss_name=='bce' else out
        def train(p,state,step,x,y):
            def objective(v):
                out=forward(v,x);return reconstruction_loss(out,y,config,math),out
            (loss,out),grads=jax.value_and_grad(objective,has_aux=True)(p)
            step=step+1
            updated,state=optimizer_update(p,grads,state,config,step,math)
            return tuple(updated),state,step,loss,out
        compiled_train=jax.jit(train);compiled_predict=jax.jit(forward)
        class Adapter:
            mode='JAX persistent parameter pytree + jit(value_and_grad) + '+name
            optimizer_implementation='comparable tensor equations (Mimir variant)'
            version=jax.__version__;device_name=str(device)
            def allocation(self):
                return allocation_probe(lambda:jax.device_put(np.ones(4*1024*1024,np.float32),device),jax.block_until_ready)
            def __init__(self):self.reset()
            def reset(self):
                self.p=tuple(jax.device_put(v.copy(),device) for v in initial);jax.block_until_ready(self.p)
                self.state=optimizer_state(self.p,config,math);self.step=jax.device_put(0,device)
                jax.block_until_ready((self.p,self.state,self.step))
            def train(self,x,y,probe=False):
                self.p,self.state,self.step,loss,out=compiled_train(self.p,self.state,self.step,jax.device_put(x,device),jax.device_put(y,device))
                jax.block_until_ready((self.p,loss))
                return float(loss),np.asarray(out) if probe else None
            def predict(self,x):
                out=compiled_predict(self.p,jax.device_put(x,device));out.block_until_ready()
                if next(iter(out.devices())).platform!=wanted:raise RuntimeError('Wrong JAX output device')
                return np.asarray(out)
            def parameters(self):return [np.asarray(v).copy() for v in self.p]
        return Adapter()
    if framework=='tensorflow':
        import tensorflow as tf
        tf.config.set_soft_device_placement(False)
        if 'tensorflow' not in _CONFIGURED_FRAMEWORKS:
            tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get('OMP_NUM_THREADS','1')))
            tf.config.threading.set_inter_op_parallelism_threads(1)
            _CONFIGURED_FRAMEWORKS.add('tensorflow')
        tf.config.experimental.enable_tensor_float_32_execution(False)
        strategy=None
        if backend=='tpu':
            resolver=tf.distribute.cluster_resolver.TPUClusterResolver(tpu='local')
            tf.tpu.experimental.initialize_tpu_system(resolver)
            strategy=tf.distribute.TPUStrategy(resolver)
            if strategy.num_replicas_in_sync!=1:raise RuntimeError('Exactly one TPU replica required')
            if any('TPU' not in d.upper() for d in strategy.extended.worker_devices):raise RuntimeError('TPUStrategy not placed on TPU')
            scope=strategy.scope()
        else:
            if backend=='cuda' and not tf.config.list_physical_devices('GPU'):raise RuntimeError('CUDA unavailable; no CPU fallback')
            if backend=='cuda':
                for d in tf.config.list_physical_devices('GPU'):tf.config.experimental.set_memory_growth(d,True)
            scope=tf.device('/GPU:0' if backend=='cuda' else '/CPU:0')
        with scope:
            model=tf.keras.Sequential([tf.keras.Input(shape=(784,)),tf.keras.layers.Dense(h,activation='relu'),tf.keras.layers.Dense(10,activation='sigmoid' if loss_name=='bce' else None)])
            math=TensorMath('tensorflow')
            native_optimizer=name in ('sgd','adam','adamw')
            # Keras uses epsilon-hat; correct it each step to match Algorithm 1.
            class ComparableAdam(tf.keras.optimizers.Adam):
                def update_step(self,gradient,variable,learning_rate):
                    original=self.epsilon
                    self.epsilon=original*tf.sqrt(1-tf.pow(tf.cast(self.beta_2,variable.dtype),tf.cast(self.iterations+1,variable.dtype)))
                    try:return super().update_step(gradient,variable,learning_rate)
                    finally:self.epsilon=original
            if native_optimizer:
                optimizer=(tf.keras.optimizers.SGD(learning_rate=lr) if name=='sgd' else
                           ComparableAdam(learning_rate=lr,beta_1=config.get('beta1',.9),beta_2=config.get('beta2',.999),epsilon=config.get('eps',1e-8),weight_decay=wd if name=='adamw' else None))
                optimizer.build(model.trainable_variables)
            else:
                iterations=tf.Variable(0,dtype=tf.int64,trainable=False)
                moments=[tuple(tf.Variable(v,trainable=False) if v is not None else None for v in pair)
                         for pair in optimizer_state(model.trainable_variables,config,math)]
                optimizer=None
        wanted='TPU' if backend=='tpu' else 'GPU' if backend=='cuda' else 'CPU'
        if backend!='tpu' and any(wanted not in v.value.device.upper() for v in model.trainable_variables):raise RuntimeError('Wrong TensorFlow parameter device')
        def train(x,y):
            with tf.GradientTape() as tape:
                out=model(x,training=True);loss=reconstruction_loss(out,y,config,math)
            gradients=tape.gradient(loss,model.trainable_variables)
            if native_optimizer:optimizer.apply_gradients(zip(gradients,model.trainable_variables))
            else:
                updated,new_moments=optimizer_update(model.trainable_variables,gradients,moments,config,tf.cast(iterations+1,tf.float32),math)
                for parameter,value in zip(model.trainable_variables,updated):parameter.assign(value)
                for pair,values in zip(moments,new_moments):
                    for variable,value in zip(pair,values):
                        if variable is not None:variable.assign(value)
                iterations.assign_add(1)
            return loss,out
        def predict(x):return model(x,training=False)
        if strategy:
            @tf.function
            def compiled_train(x,y):return strategy.run(train,args=(x,y))
            @tf.function
            def compiled_predict(x):return strategy.run(predict,args=(x,))
        else:
            @tf.function
            def compiled_train(x,y):
                with tf.device('/GPU:0' if backend=='cuda' else '/CPU:0'):return train(x,y)
            @tf.function
            def compiled_predict(x):
                with tf.device('/GPU:0' if backend=='cuda' else '/CPU:0'):return predict(x)
        def local(value):return strategy.experimental_local_results(value)[0] if strategy else value
        class Adapter:
            mode='Keras Sequential + tf.function/GradientTape + '+name+(' + TPUStrategy' if strategy else '')
            version=tf.__version__;device_name=wanted
            optimizer_implementation='keras.optimizers (Adam epsilon corrected)' if native_optimizer else 'comparable tensor equations (Mimir variant)'
            def allocation(self):
                def allocate():
                    if strategy:
                        @tf.function
                        def filled():
                            value=tf.ones((4*1024*1024,),tf.float32)
                            return value,tf.reduce_sum(value)
                        return strategy.run(filled)
                    with tf.device('/'+wanted+':0'):
                        value=tf.ones((4*1024*1024,),tf.float32)
                        return value,tf.reduce_sum(value)
                return allocation_probe(allocate,lambda value:local(value[1]).numpy())
            def __init__(self):self.placement_checked=False;self.reset()
            def reset(self):
                model.set_weights([initial[0].T,initial[1],initial[2].T,initial[3]])
                if native_optimizer:
                    for variable in optimizer.variables:
                        if variable is not optimizer.learning_rate:variable.assign(tf.zeros_like(variable))
                else:
                    iterations.assign(0)
                    for pair in moments:
                        for variable in pair:
                            if variable is not None:variable.assign(tf.zeros_like(variable))
            def train(self,x,y,probe=False):
                xx,yy=tf.convert_to_tensor(x),tf.convert_to_tensor(y)
                loss,out=compiled_train(xx,yy)
                if strategy and not self.placement_checked:
                    graph=compiled_train.get_concrete_function(xx,yy).graph.as_graph_def()
                    nodes=list(graph.node)+[node for function in graph.library.function for node in function.node_def]
                    if not any('TPU' in node.op or '_tpu_replicate' in node.attr for node in nodes):raise RuntimeError('TPU execution graph proof missing')
                    self.placement_checked=True
                # Reading iterations after the compiled update is a completion barrier.
                _=(optimizer.iterations if native_optimizer else iterations).numpy()
                return float(local(loss).numpy()),local(out).numpy() if probe else None
            def predict(self,x):
                out=local(compiled_predict(tf.convert_to_tensor(x)))
                if not strategy and wanted not in out.device.upper():raise RuntimeError('Wrong TF output device')
                return out.numpy()
            def parameters(self):
                p=model.get_weights();return [p[0].T.copy(),p[1],p[2].T.copy(),p[3]]
        return Adapter()
    raise ValueError(framework)


def main(framework,backend,config_path,result_path):
    import numpy as np
    config=json.loads(Path(config_path).read_text());directory=Path(config['data_dir'])
    data_started=time.perf_counter();initial=[]
    for i,shape in enumerate([(config['hidden'],784),(config['hidden'],),(10,config['hidden']),(10,)]):
        initial.append(np.fromfile(directory/f'weights-{config["hidden"]}-{i}.f32',dtype='<f4').reshape(shape))
    data={split:(np.fromfile(directory/f'{split}.images.u8',dtype=np.uint8).reshape(-1,784),
                 np.fromfile(directory/f'{split}.labels.u8',dtype=np.uint8)) for split in ('train','valid','test')}
    batch=config['batch'];steps=config['steps'];eye=np.eye(10,dtype=np.float32)
    def get_batch(split,offset):
        images,labels=data[split];index=(np.arange(batch)+offset)%len(images)
        return images[index].astype(np.float32)/np.float32(255),eye[labels[index]]
    data_allocation_s=time.perf_counter()-data_started
    started=time.perf_counter();adapter=make_adapter(framework,backend,config,initial)
    initialization_s=time.perf_counter()-started
    report=dict(framework=framework,backend=backend,case=config['case'],status='measured',
                mode=adapter.mode,version=adapter.version,device=adapter.device_name,
                initialization_s=initialization_s,optimizer=config.get('optimizer','sgd'),
                recon_loss=config.get('recon_loss','mse'),optimizer_implementation=adapter.optimizer_implementation,
                loss_reduction='mean over batch rows' if config.get('recon_loss')=='ce' else 'mean over batch*10')
    report.update(data_allocation_s=data_allocation_s,rss_after_initialization_mib=rss_mib())
    report.update(adapter.allocation())
    report['allocation_probe_device']=adapter.device_name
    report['allocation_probe_note']='16 MiB filled tensor, synchronized; allocator caches may be reused; JAX includes host staging'
    first_x,first_y=get_batch('train',0)
    started=time.perf_counter();first_loss,first_prediction=adapter.train(first_x,first_y,True)
    report['cold_step_ms']=(time.perf_counter()-started)*1000
    flat=np.concatenate([v.ravel() for v in adapter.parameters()]);indices=config['probe_indices']
    report.update(first_loss=first_loss,first_prediction=first_prediction.ravel().tolist(),first_parameter_probe=flat[indices].tolist())
    report['verification_losses']=[first_loss]
    report['verification_parameter_probes']=[flat[indices].tolist()]
    for _ in range(1,config.get('verification_steps',8)):
        verified_loss,_=adapter.train(first_x,first_y)
        report['verification_losses'].append(verified_loss)
        report['verification_parameter_probes'].append(np.concatenate([v.ravel() for v in adapter.parameters()])[indices].tolist())
    adapter.reset()
    # Compile inference before timed training; this warmup never changes weights.
    started=time.perf_counter();adapter.predict(first_x)
    report['cold_predict_ms']=(time.perf_counter()-started)*1000
    def evaluate(split):
        images,labels=data[split];correct=0;loss=0.;latencies=[]
        for offset in range(0,len(images),batch):
            count=min(batch,len(images)-offset)
            started=time.perf_counter();x,y=get_batch(split,offset);out=adapter.predict(x)
            latencies.append((time.perf_counter()-started)*1000)
            correct+=int((out[:count].argmax(1)==labels[offset:offset+count]).sum())
            loss+=float(np.square(out[:count]-y[:count]).sum())
        return dict(accuracy=correct/len(images),mse=loss/(len(images)*10),samples_ms=latencies,examples=len(images))
    samples=[];losses=[];history=[];time_to_goal=None
    started=time.perf_counter()
    for step in range(steps):
        tick=time.perf_counter();x,y=get_batch('train',step*batch);loss,_=adapter.train(x,y)
        samples.append((time.perf_counter()-tick)*1000);losses.append(loss)
        if not np.isfinite(loss):raise RuntimeError('Non-finite training loss')
        if (step+1)%config['eval_every']==0 or step+1==steps:
            validation=evaluate('valid');elapsed=time.perf_counter()-started
            history.append(dict(step=step+1,elapsed_s=elapsed,accuracy=validation['accuracy'],mse=validation['mse']))
            if time_to_goal is None and validation['accuracy']>=config['target_accuracy']:time_to_goal=elapsed
            progress=dict(steps_completed=step+1,history=history,status='running')
            Path(result_path+'.progress.json').write_text(json.dumps(progress,allow_nan=False))
    report.update(train_wall_s=time.perf_counter()-started,train_step_samples_ms=samples,train_losses=losses,
                  history=history,time_to_goal_s=time_to_goal,steps_completed=steps,examples_trained=steps*batch)
    started=time.perf_counter();report['test']=evaluate('test');report['inference_wall_s']=time.perf_counter()-started
    report['final_parameter_probe']=np.concatenate([p.ravel() for p in adapter.parameters()])[indices].tolist()
    return report


if __name__=='__main__':
    started=time.perf_counter();framework,backend,config_path,result_path=sys.argv[1:]
    try:
        report=main(framework,backend,config_path,result_path)
    except Exception as exc:
        report=dict(framework=framework,backend=backend,status='error',error=str(exc),traceback=traceback.format_exc())
    report['worker_wall_s']=time.perf_counter()-started
    Path(result_path).write_text(json.dumps(report,allow_nan=False))
