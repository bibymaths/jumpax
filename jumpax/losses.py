"""Simulation-free objectives from Sections 3 and 4."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from . import bridges, moments


def drift_point(predicted, target):
    return jnp.sum((predicted - target)**2)


def jump_gaussian(rate, mean, L, ref_rate, ref_mean, ref_cov):
    active = ref_rate > 0
    # Sanitize inactive entries before evaluating batched branches under vmap.
    rate_for_log = jnp.where(active, rate, 1)
    scale = jnp.where(active, L, jnp.eye(mean.size, dtype=L.dtype))
    delta = jnp.where(active, ref_mean - mean, 0)
    cov = jnp.where(active, ref_cov, 0)
    whitened = solve_triangular(scale, delta, lower=True)
    left = solve_triangular(scale, cov, lower=True)
    trace = jnp.trace(solve_triangular(scale, left.T, lower=True))
    logdet = 2 * jnp.sum(jnp.log(jnp.diag(scale)))
    return rate + 0.5 * ref_rate * (logdet - 2 * jnp.log(rate_for_log) + trace + whitened @ whitened)


def factorized_jump(prediction, ref_rate, ref_mean, ref_var):
    active = ref_rate > 0
    scale = jnp.where(active, prediction.scale, 1)
    rate_for_log = jnp.where(active, prediction.rate, 1)
    delta = jnp.where(active, ref_mean - prediction.mean, 0)
    var = jnp.where(active, ref_var, 0)
    weighted = ref_rate * (jnp.log(scale) - jnp.log(rate_for_log) + 0.5 * (var + delta**2) / scale**2)
    return jnp.sum(prediction.rate + weighted)


def drift_batch(model, batch):
    predicted = jax.vmap(model)(batch.t, batch.x, batch.ctx)
    if model.mode == "tfm":
        target = batch.bridge.x1
    else:
        target = jax.vmap(bridges.diffusion_drift)(batch.t, batch.x, batch.bridge)
    return jnp.mean(jax.vmap(drift_point)(predicted, target))


def _jump_point(model, t, x, ctx, bridge):
    learned = model(t, x, ctx)
    if model.mode == "factorized":
        _, mean, var = moments.factorized(t, bridge)
        center, variance, a, b = bridges.score_coefficients(t, bridge)
        z = (x - center) / jnp.sqrt(variance)
        ref_rate = jnp.maximum(0, -(a * (z**2 - 1) + b * z))
        return factorized_jump(learned, ref_rate, mean, var)
    if model.dim == 1:
        _, mean, cov = moments.jump_1d(t, bridge)
        mean, cov = mean[None], cov[None, None]
    else:
        _, mean, cov = moments.jump_2d(t, bridge)
    return jump_gaussian(learned.rate, learned.mean, learned.scale, bridges.jump_rate(t, x, bridge), mean, cov)


def jump_batch(model, batch):
    return jnp.mean(jax.vmap(_jump_point, in_axes=(None, 0, 0, 0, 0))(
        model, batch.t, batch.x, batch.ctx, batch.bridge
    ))
