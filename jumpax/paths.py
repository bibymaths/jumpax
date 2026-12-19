"""Structured, plotting-friendly containers for simulated trajectories."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._frames import coordinate_names, long_frame, require_pandas, wide_frame


@dataclass(frozen=True, eq=False)
class GeneratedPaths:
    """Simulated trajectories on one dense, strictly increasing time grid.

    All arrays are NumPy arrays held on the host, so slicing and plotting never
    trigger JAX compilation.

    Attributes:
        times: Dense simulation times, shape ``[times]``. It contains every
            observation time and every requested evaluation time.
        values: Simulated states, shape ``[samples, times, coordinates]``.
        jumped: ``jumped[s, j, d]`` is true when coordinate ``d`` of sample ``s``
            jumped in the step that ends at ``times[j]``. ``jumped[:, 0]`` is false.
        observation_times: Times at which the model history was updated, shape ``[observations]``.
        coordinates: Optional coordinate labels used by the DataFrame exports.
    """

    times: np.ndarray
    values: np.ndarray
    jumped: np.ndarray
    observation_times: np.ndarray
    coordinates: tuple[str, ...] | None = None

    def __post_init__(self):
        times, values = np.asarray(self.times), np.asarray(self.values)
        jumped = np.asarray(self.jumped, dtype=bool)
        if times.ndim != 1 or np.any(np.diff(times) <= 0):
            raise ValueError("times must be a strictly increasing vector")
        if values.ndim != 3 or values.shape[1] != len(times):
            raise ValueError("values must have shape [samples, times, coordinates]")
        if jumped.shape != values.shape:
            raise ValueError("jumped must have the same shape as values")
        if self.coordinates is not None:
            object.__setattr__(self, "coordinates", tuple(coordinate_names(self.coordinates, values.shape[-1])))
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "jumped", jumped)
        object.__setattr__(self, "observation_times", np.asarray(self.observation_times))

    @classmethod
    def from_rollout(cls, result, grid=None, *, coordinates=None) -> "GeneratedPaths":
        """Flatten a (batched) `jumpax.rollout.Rollout` onto its dense time grid.

        Args:
            result: Output of `jumpax.rollout.glue`, or a ``jax.vmap`` of `jumpax.rollout._glue`
                with a leading sample axis.
            grid: The ``[intervals, steps]`` integration grid. Defaults to ``result.grid``
                (taking the first sample when it is batched).
            coordinates: Optional coordinate labels.
        """
        paths = np.asarray(result.interval_paths)
        jumped = np.asarray(result.jumped)
        if paths.ndim == 3:
            paths, jumped = paths[None], jumped[None]
        grid = np.asarray(result.grid if grid is None else grid)
        while grid.ndim > 2:
            grid = grid[0]
        samples, intervals, width, dim = paths.shape
        if grid.shape != (intervals, width):
            raise ValueError("grid must have shape [intervals, steps] matching the rollout")
        if jumped.ndim == 3:
            jumped = np.broadcast_to(jumped[..., None], (*jumped.shape, dim))
        rows, local = [], []
        for i, row in enumerate(grid):
            last = int(np.argmax(row == row[-1]))
            rows.extend([i] * (last + (i == 0)))
            local.extend(range(0 if i == 0 else 1, last + 1))
        rows, local = np.asarray(rows), np.asarray(local)
        flags = np.zeros((samples, len(rows), dim), dtype=bool)
        moved = local > 0
        flags[:, moved] = jumped[:, rows[moved], local[moved] - 1]
        observed = np.concatenate((grid[:, 0], grid[-1:, -1]))
        return cls(grid[rows, local], paths[:, rows, local], flags, observed, coordinates)

    @classmethod
    def load(cls, path) -> "GeneratedPaths":
        """Read paths written by `save`."""
        with np.load(path, allow_pickle=False) as archive:
            coordinates = tuple(archive["coordinates"].tolist()) if "coordinates" in archive.files else None
            return cls(archive["times"], archive["values"], archive["jumped"], archive["observation_times"],
                       coordinates)

    def save(self, path) -> None:
        """Write the arrays (and coordinate labels) to an uncompressed NPZ file."""
        extra = {} if self.coordinates is None else {"coordinates": np.asarray(self.coordinates)}
        np.savez(path, times=self.times, values=self.values, jumped=self.jumped,
                 observation_times=self.observation_times, **extra)

    @property
    def num_samples(self) -> int:
        return self.values.shape[0]

    @property
    def dim(self) -> int:
        return self.values.shape[-1]

    @property
    def names(self) -> list[str]:
        """Coordinate labels, defaulting to ``x0, x1, ...``."""
        return coordinate_names(self.coordinates, self.dim)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index) -> "GeneratedPaths":
        """Select samples with an integer, slice, index array or boolean mask."""
        index = np.arange(self.num_samples)[index]
        index = np.atleast_1d(index)
        return GeneratedPaths(self.times, self.values[index], self.jumped[index], self.observation_times,
                              self.coordinates)

    def time_index(self, times, *, atol=None) -> np.ndarray:
        """Indices of ``times`` on the dense grid. Raises if a time is not a grid node."""
        times = np.atleast_1d(np.asarray(times, dtype=self.times.dtype))
        atol = 64 * np.finfo(self.times.dtype).eps * max(1., np.abs(self.times).max()) if atol is None else atol
        index = np.clip(np.searchsorted(self.times, times), 0, len(self.times) - 1)
        left = np.clip(index - 1, 0, None)
        index = np.where(np.abs(self.times[left] - times) < np.abs(self.times[index] - times), left, index)
        if not np.all(np.abs(self.times[index] - times) <= atol):
            raise ValueError("requested times are not on the simulation grid; pass them as evaluation_times")
        return index

    def at(self, times) -> np.ndarray:
        """States at grid times, shape ``[samples, len(times), coordinates]``, without interpolation."""
        return self.values[:, self.time_index(times)]

    def at_observations(self) -> np.ndarray:
        """States at the observation times, shape ``[samples, observations, coordinates]``."""
        return self.at(self.observation_times)

    def mean(self) -> np.ndarray:
        """Pointwise sample mean, shape ``[times, coordinates]``."""
        return self.values.mean(axis=0)

    def std(self) -> np.ndarray:
        """Pointwise sample standard deviation, shape ``[times, coordinates]``."""
        return self.values.std(axis=0, ddof=1 if self.num_samples > 1 else 0)

    def quantiles(self, levels: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> np.ndarray:
        """Pointwise quantiles, shape ``[len(levels), times, coordinates]``."""
        return np.quantile(self.values, np.asarray(levels), axis=0)

    def jump_counts(self) -> np.ndarray:
        """Number of jumps per sample and coordinate, shape ``[samples, coordinates]``."""
        return self.jumped.sum(axis=1)

    def jump_events(self):
        """Tidy table of jumps with ``sample, time, coordinate, before, after`` columns."""
        pd = require_pandas()
        sample, step, coordinate = np.nonzero(self.jumped)
        names = self.names
        return pd.DataFrame({
            "sample": sample,
            "time": self.times[step],
            "coordinate": pd.Categorical.from_codes(coordinate, categories=names),
            "before": self.values[sample, step - 1, coordinate],
            "after": self.values[sample, step, coordinate],
        })

    def thin(self, stride: int) -> "GeneratedPaths":
        """Keep every ``stride``-th grid time plus every observation time, for lighter plots.

        A dropped step's jump flag is carried to the next kept time, so jumps stay visible.
        """
        if stride < 1:
            raise ValueError("stride must be a positive integer")
        keep = np.zeros(len(self.times), dtype=bool)
        keep[::stride] = True
        keep[-1] = True
        keep[self.time_index(self.observation_times)] = True
        kept = np.flatnonzero(keep)
        jumped = np.logical_or.reduceat(self.jumped, np.r_[0, kept[:-1] + 1], axis=1)
        jumped[:, 0] = False
        return GeneratedPaths(self.times[kept], self.values[:, kept], jumped, self.observation_times,
                              self.coordinates)

    def to_frame(self, *, wide=False, include_jumps=True):
        """Export every simulated state as a tidy pandas DataFrame.

        Long format (default) has ``sample, time, coordinate, value`` (and ``jumped``)
        and works directly with ``seaborn.relplot(kind="line", units="sample",
        estimator=None, col="coordinate")``. ``wide=True`` gives ``sample, time`` plus one
        column per coordinate. Use `thin` first for very fine grids.
        """
        samples, steps, dim = self.values.shape
        index = np.repeat(np.arange(samples), steps)
        times = np.tile(self.times, samples)
        values = self.values.reshape(-1, dim)
        if wide:
            extra = {"jumped": self.jumped.any(axis=-1).reshape(-1)} if include_jumps else None
            return wide_frame("sample", index, times, values, self.names, extra)
        extra = {"jumped": self.jumped} if include_jumps else None
        return long_frame("sample", index, times, values, self.names, extra)

    def summary_frame(self, levels: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)):
        """Per-time summary table for fan charts.

        Columns are ``time, coordinate, mean, std`` and one ``q<level>`` column per
        quantile (for example ``q0.05``). Use ``ax.fill_between(df.time, df["q0.05"], df["q0.95"])``.
        """
        pd = require_pandas()
        quantiles = self.quantiles(levels)
        steps, dim = len(self.times), self.dim
        columns = {
            "time": np.repeat(self.times, dim),
            "coordinate": pd.Categorical.from_codes(np.tile(np.arange(dim), steps), categories=self.names),
            "mean": self.mean().reshape(-1),
            "std": self.std().reshape(-1),
        }
        for level, values in zip(levels, quantiles):
            columns[f"q{level:g}"] = values.reshape(-1)
        return pd.DataFrame(columns)

    def to_observations(self, times=None):
        """Read states at ``times`` (default: the observation times) as `jumpax.training.Observations`."""
        from .training import Observations

        times = self.observation_times if times is None else np.asarray(times)
        return Observations.from_arrays(self.times[self.time_index(times)], self.at(times))
