"""Synthetic Black–Scholes experiment (Section 5.1 and S2)."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from ..training import Observations

COUNTS = (11, 26, 101)
ETA_SQUARED = (0.1, 0.3, 1., 3., 10.)
ALPHAS = tuple(np.arange(1, 10) / 10)


def times():
    return jnp.linspace(0., 1., 101)


def generate(key, n, dim):
    if dim not in (1, 2) or n < 1:
        raise ValueError("Expected a positive number of trajectories and dimension 1 or 2")
    drift = jnp.array([2., -0.2])[:dim]
    vol = jnp.array([0.3, 0.1])[:dim]
    initial = jnp.array([1., 10.])[:dim]
    normals = random.normal(key, (n, 100, dim), dtype=drift.dtype)
    increments = (drift - vol**2 / 2) / 100 + vol / 10 * normals
    positions = initial * jnp.exp(jnp.cumsum(increments, axis=1))
    return jnp.concatenate((jnp.broadcast_to(initial, (n, 1, dim)), positions), axis=1)


def subsample(key, paths, count):
    if count not in COUNTS:
        raise ValueError("Black–Scholes observation count must be 11, 26 or 101")
    if count == 101:
        indices = jnp.broadcast_to(jnp.arange(101), (len(paths), 101))
    else:
        def select(key):
            interior = jnp.sort(random.choice(key, jnp.arange(1, 100), (count - 2,), replace=False))
            return jnp.concatenate((jnp.array([0]), interior, jnp.array([100])))

        indices = jax.vmap(select)(random.split(key, len(paths)))
    return Observations(jnp.take_along_axis(paths, indices[..., None], axis=1), times()[indices],
                        jnp.full(len(paths), count))


def bridge_times(count):
    if count not in COUNTS:
        raise ValueError("Black–Scholes observation count must be 11, 26 or 101")
    return np.linspace(0., 1., count)
