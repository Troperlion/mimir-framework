"""Eight-step CPU parity for all 63 optimizer/loss pairs plus reset/allocation.

One subprocess per installed framework avoids repeatedly importing runtimes.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


class OptimizerAdapters(unittest.TestCase):
    def test_installed_frameworks(self):
        if importlib.util.find_spec('numpy') is None:self.skipTest('numpy unavailable')
        installed=[f for f,m in [('pytorch','torch'),('tensorflow','tensorflow'),('jax','jax')] if importlib.util.find_spec(m)]
        if not installed:self.skipTest('no competitor installed')
        for framework in installed:
            with self.subTest(framework=framework):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
                result=subprocess.run([sys.executable,__file__,'--worker',framework],capture_output=True,text=True,timeout=300,env=env)
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
                self.assertIn('63 optimizer/loss pairs: eight-step reference + reset OK',result.stdout)


def check_framework(framework):
    import numpy as np
    root=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root/'scripts/python/benchmarks'))
    import colab_real_worker as worker
    from colab_real_math import OPTIMIZERS,RECON_LOSSES,loss_and_gradient,optimizer_update
    r=np.random.default_rng(11);h=4
    p=[r.normal(0,.04,shape).astype('float32') for shape in [(h,784),(h,),(10,h),(10,)]]
    x=r.normal(0,.1,(2,784)).astype('float32');y=np.eye(10,dtype='float32')[[1,4]]
    for name in OPTIMIZERS:
        for loss in RECON_LOSSES:
            config=dict(hidden=h,lr=.2 if name=='sgd' else .0001 if name=='lion' else .001,optimizer=name,recon_loss=loss,weight_decay=.01 if name in ('adamw','lion','lamb') else 0.,
                        huber_delta=.1,charbonnier_eps=.003,gaussian_nll_sigma=.7,adafactor_relative_step=True)
            adapter=worker.make_adapter(framework,'cpu',config,p)
            gold=[v.astype('float64') for v in p];state=None
            for step in range(1,9):
                z=x@gold[0].T+gold[1];act=np.maximum(z,0);out=act@gold[2].T+gold[3]
                if loss=='bce':out=1/(1+np.exp(-out))
                expected_loss,delta=loss_and_gradient(out,y,config)
                if loss=='bce':delta=delta*out*(1-out)
                dh=delta@gold[2]*(z>0)
                grads=[dh.T@x,dh.sum(0),delta.T@act,delta.sum(0)]
                gold,state=optimizer_update(gold,grads,state,config,step)
                actual_loss,prediction=adapter.train(x,y,True)
                np.testing.assert_allclose(actual_loss,expected_loss,atol=3e-6,rtol=4e-4,err_msg=f'{framework}/{name}/{loss}/{step} loss')
                np.testing.assert_allclose(prediction,out,atol=3e-5,rtol=4e-4,err_msg=f'{framework}/{name}/{loss}/{step} prediction')
                for actual,expected in zip(adapter.parameters(),gold):
                    np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=4e-4,err_msg=f'{framework}/{name}/{loss}/{step} parameters')
            adapter.reset();adapter.train(x,y);once=adapter.parameters();adapter.train(x,y);adapter.reset();adapter.train(x,y)
            for actual,expected in zip(adapter.parameters(),once):np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-6)
            print(framework,name,loss,'OK')
    print(framework,'63 optimizer/loss pairs: eight-step reference + reset OK',adapter.allocation())


if __name__=='__main__' and '--worker' in sys.argv:
    check_framework(sys.argv[-1])
elif __name__=='__main__':unittest.main()
