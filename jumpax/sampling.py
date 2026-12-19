"""Algorithm 1 using physical time and explicit, independent random streams."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random


class Step(NamedTuple):
    state: jax.Array
    jumped: jax.Array
    bad_rate: jax.Array


class IntervalPath(NamedTuple):
    times: jax.Array
    states: jax.Array
    jumped: jax.Array


class InvalidJumpProbability(ValueError):
    pass


def step(key, t, x, h, generator, ctx=None):
    dynamics = generator(t, x, ctx)
    rate = jnp.asarray(dynamics.rate)
    p = h * rate
    invalid = ~jnp.isfinite(p) | (p < 0) | (p > 1)
    bad_rate = jnp.max(jnp.where(invalid & jnp.isfinite(rate), rate, -jnp.inf))
    bad_rate = jnp.where(jnp.any(invalid & ~jnp.isfinite(rate)), jnp.inf, bad_rate)
    bad_rate = bad_rate.astype(x.dtype)
    bad_rate = jnp.where(jnp.any(invalid) & (bad_rate == -jnp.inf), jnp.inf, bad_rate)
    event_key, jump_key, diffusion_key = random.split(key, 3)

    def valid_update():
        # A vmapped conditional can evaluate both branches. Invalid steps
        # discard their draws and return the original error.
        event = random.bernoulli(event_key, jnp.where(invalid, 0, p))
        noise = random.normal(diffusion_key, x.shape, dtype=x.dtype)
        velocity = jnp.asarray(dynamics.drift, dtype=x.dtype)
        eta = jnp.asarray(dynamics.eta, dtype=x.dtype)
        diffusion = x + h * velocity + jnp.sqrt(h) * eta * noise
        def use_destination():
            draw = jnp.asarray(dynamics.destination(jump_key), dtype=x.dtype)
            return jnp.where(event, draw, diffusion)

        state = lax.cond(jnp.any(event), use_destination, lambda: diffusion)
        return Step(state, event, bad_rate)

    return lax.cond(
        jnp.any(invalid),
        lambda: Step(x, jnp.zeros_like(rate, dtype=bool), bad_rate),
        valid_update,
    )


# A vector of rates selects the coordinatewise branch in Remark 3.7.
step_factorized = step


def _scan_interval(key, x0, grid, generator, ctx):
    rate_shape = jnp.shape(generator(grid[0], x0, ctx).rate)

    def advance(carry, nodes):
        state, key, fail_time, fail_rate = carry
        t, h = nodes
        key, step_key = random.split(key)

        def update():
            result = step(step_key, t, state, h, generator, ctx)
            return result.state, result.jumped, result.bad_rate

        def skip():
            return state, jnp.zeros(rate_shape, dtype=bool), jnp.asarray(-jnp.inf, dtype=state.dtype)

        state, event, bad_rate = lax.cond((h > 0) & (fail_rate == -jnp.inf), update, skip)
        failed = bad_rate != -jnp.inf
        fail_time = jnp.where(failed, t, fail_time)
        fail_rate = jnp.where(failed, bad_rate, fail_rate)
        return (state, key, fail_time, fail_rate), (state, event)

    (_, _, fail_time, fail_rate), (states, events) = lax.scan(
        advance, (x0, key, jnp.asarray(jnp.nan, dtype=grid.dtype),
                  jnp.asarray(-jnp.inf, dtype=x0.dtype)), (grid[:-1], jnp.diff(grid))
    )
    return IntervalPath(grid, jnp.concatenate((x0[None], states)), events), fail_time, fail_rate


def raise_invalid(fail_times, fail_rates):
    times, rates = np.asarray(fail_times), np.asarray(fail_rates)
    bad = np.flatnonzero(rates.ravel() != -np.inf)
    if bad.size:
        index = np.unravel_index(bad[0], rates.shape)
        raise InvalidJumpProbability(f"Invalid h * rate at t={times[index]:.12g}, rate={rates[index]:.12g}")


def validate_times(times):
    times = np.asarray(times)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be a finite strictly increasing vector with at least two entries")
    return times


def simulate_interval(key, x0, grid, generator, ctx=None):
    validate_times(grid)
    x0 = jnp.asarray(x0)
    x0 = x0.astype(jnp.result_type(x0.dtype, float))
    path, fail_time, fail_rate = eqx.filter_jit(_scan_interval)(
        key, x0, jnp.asarray(grid, dtype=x0.dtype), generator, ctx
    )
    raise_invalid(fail_time, fail_rate)
    return path
