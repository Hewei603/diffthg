"""Gradient-based maximization utilities (optax) with parameter transforms.

The optimizer works in unconstrained space u; physical parameters are built
through smooth transforms so constraints hold by construction (roadmap step 3):

    bounded (0, hi):        x = hi * sigmoid(u)        [lengths, powers]
    unbounded, scaled:      x = scale * u              [detunings, delays]

Both transforms are trivially differentiable, so jax.grad flows end to end
through transform -> cascade -> objective.
"""

import jax
import jax.numpy as jnp
import optax


def bounded(u, hi):
    """(0, hi) via sigmoid.  u unconstrained."""
    return hi * jax.nn.sigmoid(u)


def bounded_inv(x, hi):
    """Inverse of bounded(): u such that bounded(u, hi) = x."""
    p = jnp.clip(x / hi, 1e-9, 1 - 1e-9)
    return jnp.log(p) - jnp.log1p(-p)


def adam_maximize(f, u0, lr=0.1, steps=400):
    """Maximize scalar f(u) over a pytree u with Adam.

    Returns (u_best, f_best, history) where history is the list of f values
    per step (the convergence curve -- paper figure material).
    """
    opt = optax.adam(lr)
    state = opt.init(u0)
    val_grad = jax.jit(jax.value_and_grad(f))

    u = u0
    u_best, f_best = u0, -jnp.inf
    history = []
    for _ in range(steps):
        val, grad = val_grad(u)
        history.append(float(val))
        if float(val) > float(f_best):
            u_best, f_best = u, val
        # ascent: optax minimizes, so feed the negative gradient
        updates, state = opt.update(jax.tree.map(lambda g: -g, grad), state, u)
        u = optax.apply_updates(u, updates)
    val = val_grad(u)[0]
    history.append(float(val))
    if float(val) > float(f_best):
        u_best, f_best = u, val
    return u_best, float(f_best), history
