"""Sample observed pairs and Gaussian bridge states, then take an Optax Adam step."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import random

from .bridges import Bridge, sample_marginal
from .losses import drift_batch, jump_batch
from .rollout import Context
from .sampling import validate_times


class Observations(NamedTuple):
    """Right-padded batch of irregular trajectories.

    It is a JAX pytree, so it can be passed through `jax.jit` and `jax.vmap`.
    Trajectory ``i`` is ``times[i, :lengths[i]]`` and ``values[i, :lengths[i]]``.
    Padded times are ``inf`` and padded values repeat the last observation.

    Attributes:
        values: States with shape ``[trajectories, observations, coordinates]``.
        times: Observation times with shape ``[trajectories, observations]``.
        lengths: Number of valid observations per trajectory, shape ``[trajectories]``.
    """

    values: jax.Array
    times: jax.Array
    lengths: jax.Array

    @classmethod
    def from_arrays(cls, times, values, lengths=None) -> "Observations":
        """Pack arrays with shared or per-trajectory times.

        Args:
            times: ``[observations]`` shared by every trajectory, or ``[trajectories, observations]``.
            values: ``[trajectories, observations, coordinates]`` or ``[trajectories, observations]``
                for scalar states.
            lengths: Optional valid-prefix length per trajectory for padded inputs.
        """
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[..., None]
        if values.ndim != 3:
            raise ValueError("values must have shape [trajectories, observations(, coordinates)]")
        count, width, _ = values.shape
        times = np.asarray(times, dtype=float)
        if times.shape == (width,):
            times = np.broadcast_to(times, (count, width))
        if times.shape != (count, width):
            raise ValueError("times must have shape [observations] or [trajectories, observations]")
        lengths = np.full(count, width) if lengths is None else np.asarray(lengths)
        if lengths.shape != (count,) or np.any((lengths < 2) | (lengths > width)):
            raise ValueError("lengths must give one integer in [2, observations] per trajectory")
        return pad_observations([(t[:n], x[:n]) for t, x, n in zip(times, values, lengths)])

    @classmethod
    def from_frame(cls, frame, *, time="time", trajectory="trajectory_id", values=None) -> "Observations":
        """Pack a wide pandas table with one row per observation.

        Rows are grouped by ``trajectory`` in first-seen order and sorted by ``time``.
        ``values`` selects state columns; by default every other column is used.
        """
        columns = [c for c in frame.columns if c not in (time, trajectory)] if values is None else list(values)
        if not columns:
            raise ValueError("select at least one state column")
        if trajectory not in frame.columns:
            groups = [frame]
        else:
            groups = [group for _, group in frame.groupby(trajectory, sort=False)]
        pairs = []
        for group in groups:
            group = group.sort_values(time, kind="stable")
            pairs.append((group[time].to_numpy(float), group[columns].to_numpy(float)))
        return pad_observations(pairs)

    @property
    def num_trajectories(self) -> int:
        """Number of trajectories in the batch."""
        return int(self.values.shape[0])

    @property
    def dim(self) -> int:
        """State dimension."""
        return int(self.values.shape[-1])

    def trajectories(self):
        """Yield each trajectory as a ``(times, values)`` pair of NumPy arrays without padding."""
        times, values, lengths = np.asarray(self.times), np.asarray(self.values), np.asarray(self.lengths)
        for t, x, n in zip(times, values, lengths):
            yield t[:n], x[:n]

    def subset(self, indices) -> "Observations":
        """Select trajectories by integer indices or a boolean mask."""
        indices = np.asarray(indices)
        if indices.dtype == bool:
            indices = np.flatnonzero(indices)
        return Observations(self.values[indices], self.times[indices], self.lengths[indices])

    def split(self, key, fractions=(0.8, 0.1, 0.1)) -> tuple["Observations", ...]:
        """Randomly partition trajectories into disjoint subsets with the given fractions."""
        fractions = np.asarray(fractions, dtype=float)
        if fractions.ndim != 1 or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
            raise ValueError("fractions must be positive and sum to one")
        order = np.asarray(random.permutation(key, self.num_trajectories))
        bounds = np.round(np.cumsum(fractions) * len(order)).astype(int)
        parts = np.split(order, bounds[:-1])
        if any(len(part) == 0 for part in parts):
            raise ValueError("every split must contain at least one trajectory")
        return tuple(self.subset(np.sort(part)) for part in parts)

    def to_frame(self, coordinates=None, *, wide=False):
        """Export observations as a tidy pandas DataFrame.

        Long format (default) has columns ``trajectory, time, coordinate, value``,
        ready for ``seaborn.lineplot(..., hue="trajectory", col="coordinate")``.
        ``wide=True`` returns ``trajectory, time`` plus one column per coordinate.
        """
        from ._frames import coordinate_names, long_frame, wide_frame

        names = coordinate_names(coordinates, self.dim)
        lengths = np.asarray(self.lengths)
        mask = np.arange(self.values.shape[1]) < lengths[:, None]
        index = np.repeat(np.arange(self.num_trajectories), lengths)
        times = np.asarray(self.times)[mask]
        values = np.asarray(self.values)[mask]
        build = wide_frame if wide else long_frame
        return build("trajectory", index, times, values, names)

    def save(self, path) -> None:
        """Write ``times``, ``values`` and ``lengths`` to an NPZ file readable by `load_observations`."""
        np.savez(path, times=np.asarray(self.times), values=np.asarray(self.values),
                 lengths=np.asarray(self.lengths))


class BridgeBatch(NamedTuple):
    t: jax.Array
    x: jax.Array
    ctx: Context
    bridge: Bridge


def pad_observations(trajectories):
    """Pack a sequence of (times, states) pairs, with right padding."""
    trajectories = [(validate_times(t), np.asarray(x)) for t, x in trajectories]
    if not trajectories:
        raise ValueError("At least one trajectory is required.")
    count = max(len(t) for t, _ in trajectories)
    dim = trajectories[0][1].shape[-1]
    times, values, lengths = [], [], []
    for t, x in trajectories:
        if x.shape != (len(t), dim) or not np.all(np.isfinite(x)):
            raise ValueError("states must be finite matrices of a common dimension matching their times")
        pad = count - len(t)
        times.append(np.pad(t.astype(float), (0, pad), constant_values=np.inf))
        values.append(np.pad(x, ((0, pad), (0, 0)), mode="edge"))
        lengths.append(len(t))
    return Observations(jnp.asarray(np.array(values), dtype=float),
                        jnp.asarray(np.array(times)), jnp.asarray(lengths))


def validate_observations(observations, memory, full_memory=False):
    if len(observations.values) == 0 or memory < 0:
        raise ValueError("Expected trajectories and a nonnegative memory size")
    lengths = np.asarray(observations.lengths)
    minimum = memory + 1 if full_memory else 2
    if np.any(lengths < max(2, minimum)):
        raise ValueError("A trajectory has no eligible complete-memory training interval")


def sample_batch(key, observations, *, eta, rho, memory=20, full_memory=False, uniform_pairs=False):
    """Draw one time per trajectory, restricted to full-memory intervals if requested."""
    first = max(0, memory - 1) if full_memory else 0
    keys = random.split(key, observations.values.shape[0])

    def draw(key, values, times, length):
        time_key, state_key, pair_key = random.split(key, 3)
        if uniform_pairs:
            index = random.randint(pair_key, (), first, length - 1)
            time = random.uniform(time_key, (), dtype=times.dtype,
                                  minval=times[index], maxval=times[index + 1])
        else:
            time = random.uniform(time_key, (), dtype=times.dtype, minval=times[first], maxval=times[length - 1])
            index = jnp.minimum(jnp.searchsorted(times, time, side="right") - 1, length - 2)
        start, end = times[index], times[index + 1]
        history = jnp.maximum(0, index - memory + 1 + jnp.arange(memory))
        bridge = Bridge(start, end, values[index], values[index + 1], eta, rho)
        return BridgeBatch(time, sample_marginal(state_key, time, bridge),
                           Context(values[history], times[history], end, start), bridge)

    return jax.vmap(draw)(keys, *observations)


def objective(model, batch):
    if model.mode in ("drift", "tfm"):
        return drift_batch(model, batch)
    return jump_batch(model, batch)


@eqx.filter_jit
def step(model, opt_state, batch, optimizer):
    loss, grads = eqx.filter_value_and_grad(objective)(model, batch)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
    return eqx.apply_updates(model, updates), opt_state, loss


def initialise_adam(model, learning_rate):
    optimizer = optax.adam(learning_rate)
    return optimizer, optimizer.init(eqx.filter(model, eqx.is_inexact_array))
