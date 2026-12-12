"""Independent finite differences and domain checks for benchmark loss equations."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/python/benchmarks'))
from colab_real_math import RECON_LOSSES,TensorMath,loss_and_gradient,reconstruction_loss


@unittest.skipIf(importlib.util.find_spec('numpy') is None,'numpy unavailable')
class ReconstructionMath(unittest.TestCase):
    def test_analytic_derivatives_against_finite_difference(self):
        import numpy as np
        for loss in RECON_LOSSES:
            with self.subTest(loss=loss):
                p=np.array([[.15,.42,.71],[.31,.62,.85]])
                y=np.array([[0.,1.,0.],[1.,0.,0.]])
                config=dict(recon_loss=loss,huber_delta=.2,charbonnier_eps=.03,gaussian_nll_sigma=.7)
                value,gradient=loss_and_gradient(p,y,config)
                numeric=np.zeros_like(p)
                for index in np.ndindex(p.shape):
                    plus=p.copy();minus=p.copy();plus[index]+=1e-6;minus[index]-=1e-6
                    numeric[index]=(loss_and_gradient(plus,y,config)[0]-loss_and_gradient(minus,y,config)[0])/2e-6
                np.testing.assert_allclose(gradient,numeric,atol=2e-9,rtol=2e-6)
                self.assertTrue(np.isfinite(value))

    def test_ce_stability_and_reduction(self):
        import numpy as np
        p=np.array([[1000.,0.,-1000.],[0.,1000.,-1000.]])
        target=np.array([[1.,0.,0.],[0.,1.,0.]])
        value,gradient=loss_and_gradient(p,target,dict(recon_loss='ce'))
        self.assertAlmostEqual(value,0.)
        np.testing.assert_array_equal(gradient,0.)

    def test_bce_clamp_has_zero_gradient_outside_domain(self):
        import numpy as np
        value,gradient=loss_and_gradient(np.array([[-.1,.5,1.1]]),np.array([[0.,1.,1.]]),dict(recon_loss='bce'))
        self.assertTrue(np.isfinite(value))
        self.assertEqual(gradient[0,0],0.);self.assertEqual(gradient[0,2],0.)

    def test_available_autograd_mae_zero_subgradient(self):
        import numpy as np
        tested=0
        for backend,module in [('torch','torch'),('jax','jax'),('tensorflow','tensorflow')]:
            if importlib.util.find_spec(module) is None:continue
            with self.subTest(backend=backend):
                math=TensorMath(backend)
                if backend=='torch':
                    import torch
                    p=torch.zeros((2,3),requires_grad=True)
                    loss=reconstruction_loss(p,torch.zeros_like(p),dict(recon_loss='mae'),math)
                    loss.backward();gradient=p.grad.numpy()
                elif backend=='jax':
                    import jax
                    import jax.numpy as jnp
                    gradient=np.asarray(jax.grad(lambda p:reconstruction_loss(p,jnp.zeros_like(p),dict(recon_loss='mae'),math))(jnp.zeros((2,3))))
                else:
                    import tensorflow as tf
                    p=tf.Variable(tf.zeros((2,3)))
                    with tf.GradientTape() as tape:
                        loss=reconstruction_loss(p,tf.zeros_like(p),dict(recon_loss='mae'),math)
                    gradient=tape.gradient(loss,p).numpy()
                np.testing.assert_array_equal(gradient,0.)
                tested+=1
        if not tested:self.skipTest('no autograd framework installed')

    def test_unknown_loss_rejected(self):
        with self.assertRaises(ValueError):loss_and_gradient([[0.]],[[0.]],dict(recon_loss='invalid'))


if __name__=='__main__':unittest.main()
