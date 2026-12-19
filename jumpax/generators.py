"""Generator composition and application (Eqs. 3.1–3.3 and Section 4)."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import bridges


class Dynamics(NamedTuple):
    drift: jax.Array
    eta: float
    rate: jax.Array
    destination: Callable


def apply(f, t, x, drift, diffusion, kernel_expectation):
    """Apply the generator where diffusion is the noise matrix and jump is a rate integral."""
    covariance = diffusion @ diffusion.T
    return (jax.grad(f)(x) @ drift + 0.5 * jnp.sum(covariance * jax.hessian(f)(x))
            + kernel_expectation(f, t, x))


def superpose(drift, eta, jump, alpha):
    """Combine a drift–diffusion generator and a jump generator with SDE weight alpha."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")

    def combined(t, x, ctx):
        velocity = drift(t, x, ctx) if alpha > 0 else jnp.zeros_like(x)
        if alpha < 1:
            rate, destination = jump(t, x, ctx)
        else:
            rate, destination = jnp.zeros((), dtype=x.dtype), lambda key: x
        return Dynamics(alpha * velocity, alpha**0.5 * eta, (1 - alpha) * rate, destination)

    return combined


def reference(bridge, alpha=1.):
    def drift(t, x, ctx):
        return bridges.diffusion_drift(t, x, bridge)

    def jump(t, x, ctx):
        return bridges.jump_rate(t, x, bridge), lambda key: bridges.sample_destination(key, t, bridge)

    return superpose(drift, bridge.eta, jump, alpha)
