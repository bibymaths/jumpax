"""Equinox drift and Gaussian rate-kernel parameterizations."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import random

from .generators import superpose


class Gaussian(NamedTuple):
    rate: jax.Array
    mean: jax.Array
    scale: jax.Array


def features(t, x, ctx):
    return jnp.concatenate((x, jnp.stack((t, ctx.start, ctx.end)),
                            ctx.values.ravel(), ctx.times))


class UNet(eqx.Module):
    down: eqx.nn.Conv2d
    low1: eqx.nn.Conv2d
    low2: eqx.nn.Conv2d
    up: eqx.nn.Conv2d
    out: eqx.nn.Conv2d

    def __init__(self, memory, channels, width, dtype, key):
        keys = random.split(key, 5)
        self.down = eqx.nn.Conv2d(4 + 2 * memory, width, 3, padding=1, dtype=dtype, key=keys[0])
        self.low1 = eqx.nn.Conv2d(width, 2 * width, 3, stride=2, padding=1, dtype=dtype, key=keys[1])
        self.low2 = eqx.nn.Conv2d(2 * width, 2 * width, 3, padding=1, dtype=dtype, key=keys[2])
        self.up = eqx.nn.Conv2d(3 * width, width, 3, padding=1, dtype=dtype, key=keys[3])
        self.out = eqx.nn.Conv2d(width, channels, 1, dtype=dtype, key=keys[4])

    def __call__(self, t, x, ctx):
        times = jnp.concatenate((jnp.stack((t, ctx.start, ctx.end)), ctx.times))
        times = jnp.broadcast_to(times[:, None, None], (times.size, 16, 16))
        images = jnp.concatenate((x[None], ctx.values), axis=0).reshape(-1, 16, 16)
        skip = jax.nn.relu(self.down(jnp.concatenate((images, times))))
        low = jax.nn.relu(self.low2(jax.nn.relu(self.low1(skip))))
        upsampled = jnp.repeat(jnp.repeat(low, 2, axis=1), 2, axis=2)
        return self.out(jax.nn.relu(self.up(jnp.concatenate((skip, upsampled))))).reshape(-1)


class Model(eqx.Module):
    network: eqx.Module
    dim: int = eqx.field(static=True)
    mode: str = eqx.field(static=True)
    memory: int = eqx.field(static=True)

    def __init__(self, key, dim, memory, mode, *, width=256, depth=4, spatial=False, dtype=None):
        self.dim = dim
        self.mode = mode
        self.memory = memory
        if mode == "drift" or mode == "tfm":
            outputs = dim
        elif mode == "factorized":
            outputs = 3 * dim
        elif mode == "full" and dim in (1, 2):
            outputs = 1 + dim + dim * (dim + 1) // 2
        else:
            raise ValueError("Full jump heads require dimension 1 or 2. Use factorized for higher dimensions.")
        if spatial:
            if dim != 256 or outputs % dim:
                raise ValueError("The moving-box U-Net requires 16 x 16 images and spatial heads.")
            self.network = UNet(memory, outputs // dim, width, dtype, key)
        else:
            inputs = dim + 3 + memory * (dim + 1)
            self.network = eqx.nn.MLP(inputs, outputs, width, depth, jax.nn.relu, dtype=dtype, key=key)

    def __call__(self, t, x, ctx):
        if self.memory == 0:
            ctx = ctx._replace(values=ctx.values[:0], times=ctx.times[:0])
        if isinstance(self.network, UNet):
            raw = self.network(t, x, ctx)
        else:
            raw = self.network(features(t, x, ctx))
        if self.mode in ("drift", "tfm"):
            return raw
        minimum = jnp.finfo(raw.dtype).tiny
        if self.mode == "factorized":
            rate, mean, scale = raw.reshape(3, self.dim)
            return Gaussian(jax.nn.softplus(rate) + minimum, mean, jax.nn.softplus(scale) + minimum)
        rate, mean, packed = raw[0], raw[1:1 + self.dim], raw[1 + self.dim:]
        indices = jnp.tril_indices(self.dim)
        packed = jnp.where(indices[0] == indices[1], jax.nn.softplus(packed) + minimum, packed)
        scale = jnp.zeros((self.dim, self.dim), dtype=raw.dtype).at[indices].set(packed)
        return Gaussian(jax.nn.softplus(rate) + minimum, mean, scale)


def generator(drift_model, jump_model, eta, alpha):
    if (alpha > 0 and drift_model is None) or (alpha < 1 and jump_model is None):
        raise ValueError("Supply a model for each generator with nonzero weight.")

    def drift(t, x, ctx):
        if drift_model.mode == "tfm":
            return (drift_model(t, x, ctx) - x) / (ctx.end - t)
        return drift_model(t, x, ctx)

    def jump(t, x, ctx):
        learned = jump_model(t, x, ctx)

        def destination(key):
            noise = random.normal(key, x.shape, dtype=x.dtype)
            if jump_model.mode == "factorized":
                return learned.mean + learned.scale * noise
            return learned.mean + learned.scale @ noise

        return learned.rate, destination

    return superpose(drift, eta, jump, alpha)
