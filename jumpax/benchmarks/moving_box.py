"""Moving-box data and rollout diagnostics (Section 5.2 and S3)."""

import jax
import jax.numpy as jnp
from jax import lax, random

from ..training import Observations

COUNTS = (20, 30)
ETA_SQUARED = (0.01, 0.1, 1.)
SIDE = 16
BOX = 3
LIMIT = SIDE - BOX


def generate(key, n):
    if n < 1:
        raise ValueError("Expected a positive number of trajectories")
    def one(key):
        pos_key, sign_key, jump_key = random.split(key, 3)
        initial = random.randint(pos_key, (2,), 0, LIMIT + 1)
        direction = 2 * random.bernoulli(sign_key, 0.5, (2,)).astype(initial.dtype) - 1

        def advance(carry, jump):
            pos, direction = carry
            step = jnp.array([1, 3], dtype=pos.dtype)
            proposal = pos + direction * step
            direction = jnp.where((proposal < 0) | (proposal > LIMIT), -direction, direction)
            pos = pos + direction * jnp.array([1, 3 * jump], dtype=pos.dtype)
            return (pos, direction), pos

        _, path = lax.scan(advance, (initial, direction), random.bernoulli(jump_key, 0.3, (29,)))
        path = jnp.concatenate((initial[None], path))
        grid = jnp.arange(SIDE)
        on_x = (grid >= path[:, :1]) & (grid < path[:, :1] + BOX)
        on_y = (grid >= path[:, 1:]) & (grid < path[:, 1:] + BOX)
        return (on_y[:, :, None] & on_x[:, None, :]).astype(float)

    return jax.vmap(one)(random.split(key, n))


def subsample(key, videos, count):
    if count not in COUNTS:
        raise ValueError("Moving-box observation count must be 20 or 30")
    if count == 30:
        indices = jnp.broadcast_to(jnp.arange(30), (len(videos), 30))
    else:
        def select(key):
            interior = jnp.sort(random.choice(key, jnp.arange(1, 29), (count - 2,), replace=False))
            return jnp.concatenate((jnp.array([0]), interior, jnp.array([29])))

        indices = jax.vmap(select)(random.split(key, len(videos)))
    values = videos.reshape(len(videos), 30, SIDE**2)
    return Observations(jnp.take_along_axis(values, indices[..., None], axis=1), indices.astype(float),
                        jnp.full(len(videos), count))


def binarize(state):
    _, indices = lax.top_k(state, BOX**2)
    return jnp.zeros_like(state).at[indices].set(1)


def positions(videos):
    flat = jnp.asarray(videos).reshape((*videos.shape[:2], SIDE**2))
    _, indices = lax.top_k(flat, BOX**2)
    return jnp.stack((jnp.median(indices % SIDE, axis=-1), jnp.median(indices // SIDE, axis=-1)), axis=-1)


def valid_box_fraction(videos):
    frames = jnp.asarray(videos).reshape((*videos.shape[:2], SIDE**2))
    _, indices = lax.top_k(frames, BOX**2)
    x, y = indices % SIDE, indices // SIDE
    binary = jnp.all((frames == 0) | (frames == 1), axis=-1)
    valid = binary & (frames.sum(-1) == BOX**2) & (jnp.ptp(x, axis=-1) == BOX - 1) & (jnp.ptp(y, axis=-1) == BOX - 1)
    return jnp.mean(jnp.all(valid, axis=-1))
