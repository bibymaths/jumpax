"""Synthetic trajectory generators and irregular observation schemes.

Every simulator returns dense paths with shape ``[trajectories, times, coordinates]``
on the supplied time grid, sampled exactly from the process transition law (no
Euler error) unless noted otherwise. Combine them with `irregular_observations`
to obtain training data with a different number of irregular observation times per
trajectory.
"""

import jax.numpy as jnp
import numpy as np
from jax import lax, random

from .training import Observations, pad_observations


def _grid(times):
    times = jnp.asarray(times, dtype=jnp.result_type(float))
    if times.ndim != 1 or times.size < 2 or not bool(jnp.all(jnp.diff(times) > 0)):
        raise ValueError("times must be a strictly increasing vector with at least two entries")
    return times


def _broadcast(value, dim, dtype, name):
    value = jnp.asarray(value, dtype=dtype)
    if value.ndim > 1 or (value.ndim == 1 and value.size != dim):
        raise ValueError(f"{name} must be a scalar or a vector with {dim} entries")
    return jnp.broadcast_to(value, (dim,))


def _initial(key, x0, n, dim, dtype, fallback):
    if x0 is None:
        if fallback is None:
            raise ValueError("x0 is required for this process")
        return fallback(key)
    x0 = jnp.asarray(x0, dtype=dtype)
    if x0.ndim == 2:
        if x0.shape != (n, dim):
            raise ValueError(f"x0 must have shape [{dim}] or [{n}, {dim}]")
        return x0
    return jnp.broadcast_to(_broadcast(x0, dim, dtype, "x0"), (n, dim))


def _check_count(n, dim):
    if n < 1 or dim < 1:
        raise ValueError("num_trajectories and dim must be positive")


def ornstein_uhlenbeck(key, num_trajectories, times, *, theta=1.0, mu=0.0, sigma=0.5, x0=None, dim=1):
    """Mean-reverting Ornstein–Uhlenbeck paths ``dX = theta (mu - X) dt + sigma dW``.

    Args:
        key: JAX PRNG key.
        num_trajectories: Number of independent paths.
        times: Increasing dense time grid.
        theta: Mean-reversion speed (scalar or per coordinate, positive).
        mu: Long-run mean.
        sigma: Volatility.
        x0: Initial state (scalar, ``[dim]`` or ``[trajectories, dim]``). Defaults to the
            stationary distribution.
        dim: Number of independent coordinates.
    """
    _check_count(num_trajectories, dim)
    times = _grid(times)
    dtype = times.dtype
    theta, mu, sigma = (_broadcast(v, dim, dtype, n) for v, n in ((theta, "theta"), (mu, "mu"), (sigma, "sigma")))
    if bool(jnp.any(theta <= 0)):
        raise ValueError("theta must be positive")
    start_key, noise_key = random.split(key)
    stationary = sigma / jnp.sqrt(2 * theta)
    state = _initial(start_key, x0, num_trajectories, dim, dtype,
                     lambda k: mu + stationary * random.normal(k, (num_trajectories, dim), dtype=dtype))
    decay = jnp.exp(-theta * jnp.diff(times)[:, None])
    scale = stationary * jnp.sqrt(1 - decay**2)
    noise = random.normal(noise_key, (times.size - 1, num_trajectories, dim), dtype=dtype)

    def advance(x, inputs):
        a, s, z = inputs
        x = mu + a * (x - mu) + s * z
        return x, x

    _, path = lax.scan(advance, state, (decay, scale, noise))
    return jnp.concatenate((state[:, None], jnp.swapaxes(path, 0, 1)), axis=1)


def merton_jump_diffusion(key, num_trajectories, times, *, drift=0.0, volatility=0.2, jump_rate=2.0,
                          jump_mean=0.0, jump_std=0.5, x0=0.0, dim=1):
    """Brownian motion with compound-Poisson Gaussian jumps (Merton's log-price model).

    ``dX = drift dt + volatility dW + dJ`` where ``J`` jumps at rate ``jump_rate`` with
    ``Normal(jump_mean, jump_std**2)`` sizes, independently in every coordinate.
    Exponentiate the result for Merton asset prices.
    """
    _check_count(num_trajectories, dim)
    times = _grid(times)
    dtype = times.dtype
    params = [_broadcast(v, dim, dtype, name) for v, name in (
        (drift, "drift"), (volatility, "volatility"), (jump_rate, "jump_rate"),
        (jump_mean, "jump_mean"), (jump_std, "jump_std"))]
    drift, volatility, jump_rate, jump_mean, jump_std = params
    if bool(jnp.any(jump_rate < 0) | jnp.any(volatility < 0) | jnp.any(jump_std < 0)):
        raise ValueError("volatility, jump_rate and jump_std must be nonnegative")
    start = _initial(key, x0, num_trajectories, dim, dtype, None)
    dt = jnp.diff(times)[None, :, None]
    shape = (num_trajectories, times.size - 1, dim)
    diffusion_key, count_key, size_key = random.split(key, 3)
    counts = random.poisson(count_key, jump_rate * dt, shape).astype(dtype)
    jumps = counts * jump_mean + jnp.sqrt(counts) * jump_std * random.normal(size_key, shape, dtype=dtype)
    increments = drift * dt + volatility * jnp.sqrt(dt) * random.normal(diffusion_key, shape, dtype=dtype) + jumps
    return jnp.concatenate((start[:, None], start[:, None] + jnp.cumsum(increments, axis=1)), axis=1)


def geometric_brownian_motion(key, num_trajectories, times, *, mu=0.5, sigma=0.3, x0=1.0, dim=1):
    """Black–Scholes asset paths ``dS = mu S dt + sigma S dW`` (positive states)."""
    _check_count(num_trajectories, dim)
    times = _grid(times)
    dtype = times.dtype
    mu, sigma = _broadcast(mu, dim, dtype, "mu"), _broadcast(sigma, dim, dtype, "sigma")
    start = _initial(key, x0, num_trajectories, dim, dtype, None)
    if bool(jnp.any(start <= 0)):
        raise ValueError("x0 must be positive")
    dt = jnp.diff(times)[None, :, None]
    normals = random.normal(key, (num_trajectories, times.size - 1, dim), dtype=dtype)
    log_increments = (mu - sigma**2 / 2) * dt + sigma * jnp.sqrt(dt) * normals
    log_path = jnp.concatenate((jnp.zeros_like(start)[:, None], jnp.cumsum(log_increments, axis=1)), axis=1)
    return start[:, None] * jnp.exp(log_path)


def regime_switching(key, num_trajectories, times, *, switch_rate=1.0, levels=(-1.0, 1.0), theta=8.0,
                     sigma=0.3, dim=1):
    """Ornstein–Uhlenbeck paths whose mean jumps between ``levels`` (a telegraph process).

    The regime is a continuous-time Markov chain that leaves its current level at rate
    ``switch_rate`` and moves to a uniformly chosen different level. Within a step the
    state relaxes exactly towards the level at the start of the step. Paths therefore
    show fast transitions that a jump component can represent.
    """
    _check_count(num_trajectories, dim)
    times = _grid(times)
    dtype = times.dtype
    levels = jnp.asarray(levels, dtype=dtype)
    if levels.ndim != 1 or levels.size < 2 or switch_rate < 0 or theta <= 0 or sigma < 0:
        raise ValueError("need at least two levels, a nonnegative switch_rate and sigma, and positive theta")
    regime_key, switch_key, choice_key, noise_key = random.split(key, 4)
    shape = (times.size - 1, num_trajectories, dim)
    dt = jnp.diff(times)[:, None, None]
    switched = random.uniform(switch_key, shape, dtype=dtype) < 1 - jnp.exp(-switch_rate * dt)
    offsets = random.randint(choice_key, shape, 1, levels.size)
    regime0 = random.randint(regime_key, (num_trajectories, dim), 0, levels.size)
    decay = jnp.exp(-theta * dt)
    scale = sigma / jnp.sqrt(2 * theta) * jnp.sqrt(1 - decay**2)
    noise = random.normal(noise_key, shape, dtype=dtype)

    def advance(carry, inputs):
        x, regime = carry
        flip, offset, a, s, z = inputs
        level = levels[regime]
        x = level + a * (x - level) + s * z
        regime = jnp.where(flip, (regime + offset) % levels.size, regime)
        return (x, regime), x

    x0 = levels[regime0]
    _, path = lax.scan(advance, (x0, regime0), (switched, offsets, decay, scale, noise))
    return jnp.concatenate((x0[:, None], jnp.swapaxes(path, 0, 1)), axis=1)


def irregular_observations(key, times, paths, *, min_observations=3, max_observations=None,
                           keep_endpoints=True) -> Observations:
    """Observe dense paths at a random, trajectory-specific subset of grid times.

    Each trajectory draws its number of observations uniformly from
    ``[min_observations, max_observations]`` and then that many distinct grid times.

    Args:
        key: JAX PRNG key.
        times: Dense grid ``[times]`` of the paths.
        paths: Dense paths ``[trajectories, times, coordinates]`` (or ``[trajectories, times]``).
        min_observations: Smallest number of observations per trajectory (at least 2).
        max_observations: Largest number (default: every grid time).
        keep_endpoints: Always observe the first and last grid time.

    Returns:
        Right-padded `jumpax.training.Observations`.
    """
    times = np.asarray(times, dtype=float)
    paths = np.asarray(paths)
    if paths.ndim == 2:
        paths = paths[..., None]
    if times.ndim != 1 or paths.ndim != 3 or paths.shape[1] != times.size:
        raise ValueError("paths must have shape [trajectories, times(, coordinates)] matching times")
    count, width, _ = paths.shape
    max_observations = width if max_observations is None else max_observations
    if not 2 <= min_observations <= max_observations <= width:
        raise ValueError("need 2 <= min_observations <= max_observations <= number of grid times")
    count_key, order_key = random.split(key)
    sizes = np.asarray(random.randint(count_key, (count,), min_observations, max_observations + 1))
    scores = np.array(random.uniform(order_key, (count, width)))
    if keep_endpoints:
        scores[:, [0, -1]] = -1.0  # always ranked first
    ranks = np.argsort(np.argsort(scores, axis=1), axis=1)
    keep = ranks < sizes[:, None]
    return pad_observations([(times[mask], path[mask]) for path, mask in zip(paths, keep)])


def regular_observations(times, paths, *, every=1) -> Observations:
    """Observe dense paths on every ``every``-th grid time (always including the last)."""
    if every < 1:
        raise ValueError("every must be a positive integer")
    times = np.asarray(times, dtype=float)
    index = np.unique(np.r_[np.arange(0, times.size, every), times.size - 1])
    paths = np.asarray(paths)
    return Observations.from_arrays(times[index], paths[:, index])


__all__ = [
    "geometric_brownian_motion",
    "irregular_observations",
    "merton_jump_diffusion",
    "ornstein_uhlenbeck",
    "regime_switching",
    "regular_observations",
]

