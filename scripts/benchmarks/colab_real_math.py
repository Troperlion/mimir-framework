"""Explicit benchmark equations, matching Mimir's un-factored optimizer variants.

The optimizer reduction unit is one Linear layer, including its bias. These
functions also run on framework tensors without transferring data to the host.
NumPy defaults to float64 in callers and supplies the independent autograd check.
"""

OPTIMIZERS = ('sgd', 'adam', 'adamw', 'lion', 'adafactor', 'radam', 'nadam', 'rmsprop', 'lamb')
RECON_LOSSES = ('mse', 'mae', 'huber', 'charbonnier', 'gaussian_nll', 'bce', 'ce')


class TensorMath:
    def __init__(self, backend='numpy'):
        self.backend = backend
        if backend == 'torch':
            import torch
            self.xp = torch
        elif backend == 'tensorflow':
            import tensorflow as tf
            self.xp = tf
        elif backend == 'jax':
            import jax.numpy as jnp
            self.xp = jnp
        else:
            import numpy as np
            self.xp = np

    def sqrt(self, x): return self.xp.sqrt(x)
    def abs(self, x): return self.xp.abs(x)
    def sign(self, x): return self.xp.sign(x)
    def log(self, x): return self.xp.math.log(x) if self.backend == 'tensorflow' else self.xp.log(x)
    def exp(self, x): return self.xp.exp(x)
    def where(self, condition, yes, no): return self.xp.where(condition, yes, no)
    def maximum(self, x, floor): return self.xp.maximum(x, x * 0 + floor)
    def minimum(self, x, ceiling): return self.xp.minimum(x, x * 0 + ceiling)
    def mean(self, x): return self.xp.reduce_mean(x) if self.backend == 'tensorflow' else self.xp.mean(x)
    def sum(self, x, axis=None, keepdims=False):
        if self.backend == 'tensorflow': return self.xp.reduce_sum(x, axis=axis, keepdims=keepdims)
        return self.xp.sum(x, axis=axis, keepdims=keepdims)
    def max(self, x, axis=None, keepdims=False):
        if self.backend == 'tensorflow': return self.xp.reduce_max(x, axis=axis, keepdims=keepdims)
        if self.backend == 'torch': return self.xp.amax(x, dim=axis, keepdim=keepdims)
        return self.xp.max(x, axis=axis, keepdims=keepdims)
    def concatenate(self, arrays):
        if self.backend == 'tensorflow': return self.xp.concat(arrays, axis=0)
        if self.backend == 'torch': return self.xp.cat(arrays)
        return self.xp.concatenate(arrays)
    def flat(self, x):
        return self.xp.reshape(x, [-1]) if self.backend == 'tensorflow' else x.reshape(-1)
    def reshape(self, x, shape):
        return self.xp.reshape(x, shape) if self.backend == 'tensorflow' else x.reshape(shape)


def reconstruction_loss(prediction, target, config, ops):
    """Mean pixel loss; categorical CE is a mean over rows, from logits."""
    kind = config.get('recon_loss', 'mse')
    diff = prediction - target
    if kind == 'mse': return ops.mean(diff * diff)
    if kind == 'mae':
        # JAX chooses +1 for abs'(0); Mimir and this protocol choose zero.
        return ops.mean(ops.where(diff == 0, diff * 0, ops.abs(diff)))
    if kind == 'huber':
        delta = config.get('huber_delta', 1.)
        absolute = ops.abs(diff)
        return ops.mean(ops.where(absolute <= delta, .5 * diff * diff, delta * (absolute - .5 * delta)))
    if kind == 'charbonnier':
        eps = config.get('charbonnier_eps', 1e-3)
        return ops.mean(ops.sqrt(diff * diff + eps * eps))
    if kind == 'gaussian_nll':
        import math
        sigma = config.get('gaussian_nll_sigma', 1.)
        return ops.mean(.5 * (diff * diff / (sigma * sigma) + math.log(sigma * sigma)))
    if kind == 'bce':
        # Strict comparisons also give the native zero derivative at the clamp.
        probability = ops.where(prediction > 1e-7, prediction, prediction * 0 + 1e-7)
        probability = ops.where(prediction < 1 - 1e-7, probability, prediction * 0 + (1 - 1e-7))
        return -ops.mean(target * ops.log(probability) + (1 - target) * ops.log(1 - probability))
    if kind == 'ce':
        shifted = prediction - ops.max(prediction, axis=-1, keepdims=True)
        log_probability = shifted - ops.log(ops.sum(ops.exp(shifted), axis=-1, keepdims=True))
        return -ops.mean(ops.sum(target * log_probability, axis=-1))
    raise ValueError('Unknown reconstruction loss: ' + str(kind))


def loss_and_gradient(prediction, target, config):
    """Float64 NumPy loss and analytic derivative with respect to prediction."""
    import numpy as np
    p = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    kind = config.get('recon_loss', 'mse'); diff = p - target
    loss = float(reconstruction_loss(p, target, config, TensorMath()))
    if kind == 'mse': grad = 2 * diff / p.size
    elif kind == 'mae': grad = np.sign(diff) / p.size
    elif kind == 'huber':
        delta = config.get('huber_delta', 1.)
        grad = np.clip(diff, -delta, delta) / p.size
    elif kind == 'charbonnier':
        eps = config.get('charbonnier_eps', 1e-3)
        grad = diff / np.sqrt(diff * diff + eps * eps) / p.size
    elif kind == 'gaussian_nll': grad = diff / config.get('gaussian_nll_sigma', 1.) ** 2 / p.size
    elif kind == 'bce':
        clipped = np.clip(p, 1e-7, 1 - 1e-7)
        grad = np.where((p > 1e-7) & (p < 1 - 1e-7), (clipped - target) / (clipped * (1 - clipped)), 0.) / p.size
    elif kind == 'ce':
        probabilities = np.exp(p - p.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        grad = (probabilities - target) / p.shape[0]
    else: raise ValueError(kind)
    return loss, grad


def optimizer_state(parameters, config, ops):
    name = config.get('optimizer', 'sgd')
    if name == 'sgd': return []
    first = name not in ('rmsprop', 'adafactor') or (name == 'adafactor' and config.get('adafactor_beta1', 0.) > 0)
    second = name != 'lion'
    return [(p * 0 if first else None, p * 0 if second else None) for p in parameters]


def optimizer_update(parameters, gradients, state, config, step, ops=None):
    """Return (updated_parameters, state); step is one-based and tensor-safe.

    Parameters follow [W_hidden, b_hidden, W_logits, b_logits]. Layer-wise
    reductions concatenate each weight and bias, as Mimir's parameter blocks do.
    Adafactor is deliberately un-factored: this is the Mimir variant, not the
    different library algorithms that happen to carry the same name.
    """
    if ops is None: ops = TensorMath()
    name = config.get('optimizer', 'sgd')
    if name not in OPTIMIZERS: raise ValueError(name)
    lr = config['lr']; wd = config.get('weight_decay', 0.)
    beta1 = config.get('beta1', .9); beta2 = config.get('beta2', .999); eps = config.get('eps', 1e-8)
    if name == 'sgd':
        return [p - lr * g for p, g in zip(parameters, gradients)], []
    step = ops.flat(parameters[0])[0] * 0 + step
    if state is None:
        state = optimizer_state(parameters, config, ops)
    # Concatenating only reduction optimizers keeps elementwise optimizers native
    # in shape and avoids unnecessary concatenate/slice kernels.
    grouped = name in ('adafactor', 'lamb')
    units = range(0, len(parameters), 2) if grouped else range(len(parameters))
    updated = []; new_state = []
    for i in units:
        members = parameters[i:i+2] if grouped else parameters[i:i+1]
        if grouped:
            p = ops.concatenate([ops.flat(v) for v in members])
            g = ops.concatenate([ops.flat(v) for v in gradients[i:i+2]])
            m = ops.concatenate([ops.flat(v[0]) for v in state[i:i+2]]) if state[i][0] is not None else None
            v = ops.concatenate([ops.flat(v[1]) for v in state[i:i+2]]) if state[i][1] is not None else None
        else: p, g, (m, v) = parameters[i], gradients[i], state[i]
        if name == 'sgd': next_p = p - lr * g
        elif name == 'lion':
            next_p = p - lr * (ops.sign(beta1 * m + (1 - beta1) * g) + wd * p)
            m = beta2 * m + (1 - beta2) * g
        elif name == 'rmsprop':
            alpha = config.get('rmsprop_alpha', .99)
            v = alpha * v + (1 - alpha) * g * g
            next_p = p - lr * g / (ops.sqrt(v) + eps)
        elif name == 'adafactor':
            # No factorization and no weight decay, exactly the native variant.
            decay = 1 - step ** config.get('adafactor_decay_rate', -.8)
            v = decay * v + (1 - decay) * g * g
            update = g / ops.sqrt(v + max(1e-30, eps))
            clip = max(1e-6, config.get('adafactor_clip_threshold', 1.))
            update = update / ops.maximum(ops.sqrt(ops.mean(update * update)) / clip, 1.)
            if config.get('adafactor_scale_parameter', True):
                scale = ops.maximum(ops.sqrt(ops.mean(p * p)), config.get('adafactor_eps2', 1e-3))
            else: scale = 1.
            relative_lr = ops.minimum(step ** -.5, .01) if config.get('adafactor_relative_step', False) else lr
            momentum = config.get('adafactor_beta1', 0.)
            if momentum > 0:
                m = momentum * m + (1 - momentum) * update
                update = m
            next_p = p - relative_lr * scale * update
        else:
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            bc1 = 1 - beta1 ** step; bc2 = 1 - beta2 ** step
            mh = m / bc1; vh = v / bc2
            if name == 'nadam':
                direction = (beta1 * mh + (1 - beta1) * g / bc1) / (ops.sqrt(vh) + eps)
            elif name == 'radam':
                # Keep rho_inf and beta2**step in the same tensor precision;
                # mixing a Python float64 rho_inf with float32 powers destroys
                # the cancellation for the early rectification steps.
                tensor_beta2 = step * 0 + beta2
                rho_inf = 2 / (1 - tensor_beta2) - 1
                rho = rho_inf - 2 * step * beta2 ** step / bc2
                # Clamp the unused branch to avoid NaNs in tensor-based where.
                safe_rho = ops.maximum(rho, 5.000001)
                rectification = ops.sqrt(((safe_rho - 4) * (safe_rho - 2) * rho_inf) /
                                         ((rho_inf - 4) * (rho_inf - 2) * safe_rho))
                direction = ops.where(rho > 5, rectification * mh / (ops.sqrt(vh) + eps), mh)
            else: direction = mh / (ops.sqrt(vh) + eps)
            if name == 'lamb':
                direction = direction + wd * p
                pnorm = ops.sqrt(ops.sum(p * p)); unorm = ops.sqrt(ops.sum(direction * direction))
                ratio = ops.where((pnorm > 0) & (unorm > 0), pnorm / ops.maximum(unorm, 1e-30), unorm * 0 + 1.)
                next_p = p - lr * ratio * direction
            elif name == 'adamw': next_p = p - lr * direction - lr * wd * p
            else: next_p = p - lr * direction
        if grouped:
            offset = 0
            for member in members:
                count = 1
                for dimension in member.shape: count *= int(dimension)
                updated.append(ops.reshape(next_p[offset:offset+count], member.shape))
                new_state.append((ops.reshape(m[offset:offset+count], member.shape) if m is not None else None,
                                  ops.reshape(v[offset:offset+count], member.shape) if v is not None else None))
                offset += count
        else:
            updated.append(next_p); new_state.append((m, v))
    return updated, new_state
