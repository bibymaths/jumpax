"""Reference Gaussian bridge and its conditional generators (Section 3, Appendix A)."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax, random


class Bridge(NamedTuple):
    t0: float
    t1: float
    x0: Array
    x1: Array
    eta: float
    rho: float


def coefficients(t, bridge: Bridge):
    duration = bridge.t1 - bridge.t0
    s = (t - bridge.t0) / duration
    mean = (1 - s) * bridge.x0 + s * bridge.x1
    variance = bridge.eta**2 * duration * s * (1 - s) + bridge.rho**2
    return mean, variance, (bridge.x1 - bridge.x0) / duration, bridge.eta**2 * (1 - 2 * s)


def marginal(t, bridge):
    return coefficients(t, bridge)[:2]


def sample_marginal(key, t, bridge):
    mean, variance = marginal(t, bridge)
    return mean + jnp.sqrt(variance) * random.normal(key, mean.shape, dtype=mean.dtype)


def logpdf(t, x, bridge):
    mean, variance = marginal(t, bridge)
    return -0.5 * (x.size * jnp.log(2 * jnp.pi * variance) + jnp.sum((x - mean)**2) / variance)


def diffusion_drift(t, x, bridge):
    mean, variance, velocity, variance_rate = coefficients(t, bridge)
    return velocity + (variance_rate - bridge.eta**2) / (2 * variance) * (x - mean)


def brownian_bridge_drift(t, x, bridge):
    return (bridge.x1 - x) / (bridge.t1 - t)


def score_coefficients(t, bridge):
    mean, variance, velocity, variance_rate = coefficients(t, bridge)
    return mean, variance, variance_rate / (2 * variance), velocity / jnp.sqrt(variance)


def time_score(t, y, bridge):
    mean, variance, a, b = score_coefficients(t, bridge)
    z = (y - mean) / jnp.sqrt(variance)
    return a * (jnp.sum(z**2) - y.size) + jnp.dot(b, z)


def jump_rate(t, x, bridge):
    return jnp.maximum(0, -time_score(t, x, bridge))


def destination_density(t, y, bridge, mass):
    return lax.cond(
        mass > 0,
        lambda: jnp.maximum(0, time_score(t, y, bridge)) * jnp.exp(logpdf(t, y, bridge)) / mass,
        lambda: jnp.exp(-0.5 * (y.size * jnp.log(2 * jnp.pi) + jnp.sum(y**2))),
    )


def sample_destination(key, t, bridge):
    """Exact rejection sampler for the reference destination in any dimension."""
    mean, variance, a, b = score_coefficients(t, bridge)
    dim = mean.size
    coefficient_scale = jnp.maximum(abs(a), jnp.max(abs(b)))
    denominator = jnp.where(coefficient_scale > 0, coefficient_scale, 1)
    a, b = a / denominator, b / denominator
    norm = jnp.linalg.norm(b)
    direction = b / jnp.where(norm > 0, norm, 1)
    weights = jnp.array([abs(a) * dim, abs(a) * dim, norm * jnp.sqrt(2 / jnp.pi)])

    def draw():
        cumulative = jnp.cumsum(weights)

        def attempt(carry):
            key, _, _ = carry
            key, kind_key, normal_key, axis_key, tilt_key, sign_key, accept_key = random.split(key, 7)
            kind = jnp.sum(random.uniform(kind_key, dtype=mean.dtype) * cumulative[-1] >= cumulative[:-1])
            z = random.normal(normal_key, mean.shape, dtype=mean.dtype)
            sign = jnp.where(random.bernoulli(sign_key), 1, -1)

            def radial():
                axis = random.randint(axis_key, (), 0, dim)
                size = jnp.linalg.norm(random.normal(tilt_key, (3,), dtype=mean.dtype))
                return z.at[axis].set(sign * size)

            def linear():
                size = jnp.linalg.norm(random.normal(tilt_key, (2,), dtype=mean.dtype))
                return z + direction * (sign * size - jnp.dot(direction, z))

            z = lax.switch(kind, (lambda: z, radial, linear))
            squared = jnp.sum(z**2)
            dot = jnp.dot(b, z)
            weight = jnp.maximum(0, a * (squared - dim) + dot)
            envelope = abs(a) * (squared + dim) + abs(dot)
            accepted = random.uniform(accept_key, dtype=mean.dtype) * envelope < weight
            return key, z, accepted

        _, z, _ = lax.while_loop(lambda carry: ~carry[2], attempt, (key, jnp.zeros_like(mean), False))
        return mean + jnp.sqrt(variance) * z

    return lax.cond(jnp.any(weights > 0), draw, lambda: random.normal(key, mean.shape, dtype=mean.dtype))
