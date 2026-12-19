"""Algorithm 2 with fixed history within each bridge and explicit evaluation times."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from .sampling import _scan_interval, raise_invalid, validate_times


class Context(NamedTuple):
    values: jax.Array
    times: jax.Array
    end: float
    start: float


class Rollout(NamedTuple):
    endpoints: jax.Array
    raw_endpoints: jax.Array
    grid: jax.Array
    interval_paths: jax.Array
    jumped: jax.Array


def integration_grid(times, max_step, evaluation_times=None):
    """Build a static rectangular mesh padded by each interval's right endpoint."""
    times = validate_times(times)
    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    if evaluation_times is not None:
        evaluation_times = validate_times(evaluation_times)
        if evaluation_times[0] < times[0] or evaluation_times[-1] > times[-1]:
            raise ValueError("evaluation times must lie within the rollout horizon")
    time_tol = 32 * np.finfo(float).eps * max(1, np.max(np.abs(times)))
    rows = []
    for start, end in zip(times[:-1], times[1:]):
        extra = [] if evaluation_times is None else evaluation_times[
            (evaluation_times > start + time_tol) & (evaluation_times < end - time_tol)]
        breaks = np.concatenate(([start], extra, [end]))
        row = [start]
        for left, right in zip(breaks[:-1], breaks[1:]):
            ratio = (right - left) / max_step
            roundoff = min(time_tol / max_step, 1e-8 * max(ratio, 1))
            count = max(1, int(np.ceil(ratio - roundoff)))
            row.extend(np.linspace(left, right, count + 1)[1:])
        rows.append(row)
    width = max(map(len, rows))
    return jnp.asarray([row + [row[-1]] * (width - len(row)) for row in rows])


def _glue(key, initial_values, initial_times, grid, generator, feedback):
    x0 = initial_values[-1]

    def advance(carry, local_grid):
        values, times, key, fail_time, fail_rate = carry
        key, interval_key = random.split(key)
        context = Context(values, times, local_grid[-1], local_grid[0])
        # After a failure the outer scan retains the first error. The endpoint is unusable.
        path, time, rate = _scan_interval(interval_key, values[-1], local_grid, generator, context)
        raw = path.states[-1]
        endpoint = feedback(raw)
        next_values = jnp.concatenate((values[1:], endpoint[None]), axis=0)
        next_times = jnp.concatenate((times[1:], local_grid[-1:]))
        first_failure = (fail_rate == -jnp.inf) & (rate != -jnp.inf)
        fail_time = jnp.where(first_failure, time, fail_time)
        fail_rate = jnp.where(first_failure, rate, fail_rate)
        states = jnp.where((local_grid == local_grid[-1])[:, None], endpoint, path.states)
        return (next_values, next_times, key, fail_time, fail_rate), (endpoint, raw, states, path.jumped)

    (_, _, _, fail_time, fail_rate), (endpoints, raw, states, jumped) = lax.scan(
        advance, (initial_values, initial_times, key, jnp.asarray(jnp.nan, dtype=grid.dtype),
                  jnp.asarray(-jnp.inf, dtype=x0.dtype)), grid
    )
    return Rollout(jnp.concatenate((x0[None], endpoints)), raw, grid, states, jumped), fail_time, fail_rate


def identity(state):
    return state


def glue(key, x0, times, generator, *, max_step, memory=20, history=None,
         feedback=identity, evaluation_times=None):
    if memory < 1:
        raise ValueError("memory must be positive")
    times = validate_times(times)
    grid = integration_grid(times, max_step, evaluation_times)
    x0 = jnp.asarray(x0)
    x0 = x0.astype(jnp.result_type(x0.dtype, float))
    grid = grid.astype(x0.dtype)
    if history is None:
        values = jnp.broadcast_to(x0, (memory, *x0.shape))
        ht = jnp.full(memory, grid[0, 0], dtype=grid.dtype)
    else:
        values, ht = history
        values, ht = jnp.asarray(values, dtype=x0.dtype), jnp.asarray(ht, dtype=grid.dtype)
        if values.shape != (memory, *x0.shape) or ht.shape != (memory,):
            raise ValueError("history must have exactly memory slots")
        if not np.array_equal(values[-1], x0) or not np.isclose(ht[-1], times[0]):
            raise ValueError("history must end at the starting time and state")
    result, fail_time, fail_rate = eqx.filter_jit(_glue)(key, values, ht, grid, generator, feedback)
    raise_invalid(fail_time, fail_rate)
    return result


def sample_endpoint(key, x0, times, generator, **options):
    return glue(key, x0, times, generator, **options).endpoints[-1]


def sample_grid(result, evaluation_times):
    """Read evaluated states without interpolating across jumps."""
    grid = np.asarray(result.grid).ravel()
    times = np.asarray(evaluation_times, dtype=grid.dtype)
    right = np.searchsorted(grid, times, side="right")
    left = np.maximum(0, right - 1)
    right = np.minimum(right, len(grid) - 1)
    nearest = np.where(abs(grid[right] - times) < abs(grid[left] - times), right, left)
    indices = np.searchsorted(grid, grid[nearest], side="right") - 1
    if not np.allclose(grid[indices], times, rtol=0, atol=4 * np.finfo(grid.dtype).eps):
        raise ValueError("evaluation times must be included in the integration grid")
    states = result.interval_paths.reshape((*result.interval_paths.shape[:-3], -1, result.interval_paths.shape[-1]))
    return states[..., indices, :]
