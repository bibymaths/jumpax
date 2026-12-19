"""High-level training and generation: ``fit`` observations, then ``generate`` paths.

The functions here wrap the paper-level building blocks (`jumpax.training`,
`jumpax.models`, `jumpax.rollout`) with sensible defaults, an epoch-level
compiled training loop, structured histories, and `jumpax.paths.GeneratedPaths`
outputs.
"""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import models, rollout, training
from ._frames import require_pandas
from .paths import GeneratedPaths
from .sampling import raise_invalid, validate_times

Method = Literal["jump", "factorized", "diffusion", "superposition"]
METHODS = ("jump", "factorized", "diffusion", "superposition")


@dataclass(frozen=True)
class FitConfig:
    """Hyperparameters for `fit`.

    Attributes:
        method: ``"diffusion"`` learns a drift only (the SDE generator), ``"jump"`` learns
            a jump rate with a full-covariance Gaussian destination (dimension 1 or 2),
            ``"factorized"`` learns coordinatewise jumps (any dimension) and
            ``"superposition"`` mixes a drift with factorized jumps using weight ``alpha``.
        eta_squared: Diffusion coefficient of the reference Gaussian bridge, in squared state units
            per unit time. Larger values give wider bridges between observations.
        alpha: SDE weight for ``"superposition"`` in ``(0, 1)``. Ignored by the other methods.
        rho_squared: Endpoint smoothing variance of the reference bridge.
        memory: Number of past observations the networks condition on.
        epochs: Training epochs. Each epoch visits every trajectory once.
        batch_size: Trajectories per optimizer step (capped at the dataset size).
        learning_rate: Adam learning rate.
        width: Hidden width of each MLP.
        depth: Number of hidden layers of each MLP.
        uniform_pairs: Sample observation intervals uniformly instead of by duration.
        seed: Seed for initialization, batching and bridge sampling.
    """

    method: Method = "superposition"
    eta_squared: float = 1.0
    alpha: float = 0.5
    rho_squared: float = 1e-3
    memory: int = 2
    epochs: int = 200
    batch_size: int = 64
    learning_rate: float = 1e-3
    width: int = 64
    depth: int = 2
    uniform_pairs: bool = False
    seed: int = 0

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.method == "superposition" and not 0 < self.alpha < 1:
            raise ValueError("superposition needs alpha strictly between 0 and 1")
        positive = {"eta_squared": self.eta_squared, "learning_rate": self.learning_rate,
                    "epochs": self.epochs, "batch_size": self.batch_size, "width": self.width,
                    "depth": self.depth}
        for name, value in positive.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite")
        if not (math.isfinite(self.rho_squared) and self.rho_squared >= 0) or self.memory < 0:
            raise ValueError("rho_squared and memory must be nonnegative")

    @property
    def sde_weight(self) -> float:
        """Weight of the drift–diffusion generator: 1 for diffusion, 0 for pure jumps."""
        return {"diffusion": 1.0, "jump": 0.0, "factorized": 0.0}.get(self.method, self.alpha)


@dataclass(frozen=True, eq=False)
class TrainingHistory:
    """Per-epoch mean losses. Missing components are filled with ``nan``.

    Attributes:
        epoch: Epoch numbers starting at 1.
        drift_loss: Mean drift-matching loss over the epoch's batches.
        jump_loss: Mean jump-matching loss over the epoch's batches.
        validation_loss: Summed validation objective, or ``nan`` without validation data.
    """

    epoch: np.ndarray
    drift_loss: np.ndarray
    jump_loss: np.ndarray
    validation_loss: np.ndarray

    def to_frame(self, *, wide=True):
        """Return the history as a DataFrame (wide, or long with ``loss``/``value`` columns)."""
        pd = require_pandas()
        frame = pd.DataFrame(asdict(self))
        if wide:
            return frame
        return frame.melt(id_vars="epoch", var_name="loss", value_name="value").dropna()


@dataclass(frozen=True, eq=False)
class FittedModel:
    """A trained generator together with the configuration that produced it.

    Attributes:
        drift: Equinox drift network, or ``None`` for pure-jump methods.
        jump: Equinox jump network, or ``None`` for ``"diffusion"``.
        config: The `FitConfig` used for training.
        dim: State dimension.
        history: Training history.
        best_epoch: Epoch whose parameters were kept (the last epoch without validation data).
    """

    drift: eqx.Module | None
    jump: eqx.Module | None
    config: FitConfig
    dim: int
    history: TrainingHistory | None = None
    best_epoch: int | None = None
    coordinates: tuple[str, ...] | None = field(default=None)

    def generator(self):
        """Return the learned generator ``(t, x, ctx) -> Dynamics`` used by the samplers."""
        return models.generator(self.drift, self.jump, self.config.eta_squared**0.5, self.config.sde_weight)

    def generate(self, key, initial, times, **options) -> GeneratedPaths:
        """Shorthand for ``generate(self, key, initial, times, **options)``."""
        return generate(self, key, initial, times, **options)

    def save(self, directory) -> Path:
        """Write ``config.json`` and ``model.eqx`` into a new or existing directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        record = {"config": asdict(self.config), "dim": self.dim, "best_epoch": self.best_epoch,
                  "coordinates": self.coordinates, "float64": bool(jax.config.jax_enable_x64)}
        (directory / "config.json").write_text(json.dumps(record, indent=2) + "\n")
        eqx.tree_serialise_leaves(directory / "model.eqx", (self.drift, self.jump))
        if self.history is not None:
            np.savez(directory / "history.npz", **asdict(self.history))
        return directory

    @classmethod
    def load(cls, directory) -> "FittedModel":
        """Restore a model written by `save`. Enable float64 first if it was trained in float64."""
        directory = Path(directory)
        record = json.loads((directory / "config.json").read_text())
        if record["float64"] != bool(jax.config.jax_enable_x64):
            raise ValueError("enable the same jax_enable_x64 setting that the model was saved with")
        config = FitConfig(**record["config"])
        scaffold = _components(config, record["dim"], random.key(0))
        drift, jump = eqx.tree_deserialise_leaves(directory / "model.eqx", scaffold)
        history = None
        if (directory / "history.npz").exists():
            with np.load(directory / "history.npz") as archive:
                history = TrainingHistory(**{name: archive[name] for name in archive.files})
        coordinates = None if record["coordinates"] is None else tuple(record["coordinates"])
        return cls(drift, jump, config, record["dim"], history, record["best_epoch"], coordinates)


def _components(config: FitConfig, dim: int, key):
    drift_key, jump_key = random.split(key)
    kwargs = dict(width=config.width, depth=config.depth)
    drift = jump = None
    weight = config.sde_weight
    if weight > 0:
        drift = models.Model(drift_key, dim, config.memory, "drift", **kwargs)
    if weight < 1:
        if config.method == "jump" and dim > 2:
            raise ValueError("method='jump' supports dimension 1 or 2; use 'factorized' or 'superposition'")
        mode = "full" if config.method == "jump" else "factorized"
        jump = models.Model(jump_key, dim, config.memory, mode, **kwargs)
    return drift, jump


def _sample(observations, key, config):
    return training.sample_batch(key, observations, eta=config.eta_squared**0.5, rho=config.rho_squared**0.5,
                                 memory=config.memory, uniform_pairs=config.uniform_pairs)


@eqx.filter_jit
def _epoch(params, static, states, optimizers, observations, order, key, config):
    """One compiled pass over ``order`` with shape ``[batches, batch_size]``."""

    def body(carry, inputs):
        params, states = carry
        step_index, indices = inputs
        batch = jax.tree.map(lambda x: x[indices], observations)
        new_params, new_states, losses = [], [], []
        for slot, (param, state, optimizer) in enumerate(zip(params, states, optimizers)):
            if param is None:
                new_params.append(None)
                new_states.append(None)
                losses.append(jnp.asarray(jnp.nan, dtype=observations.values.dtype))
                continue
            model = eqx.combine(param, static[slot])
            bridge_batch = _sample(batch, random.fold_in(random.fold_in(key, step_index), slot), config)
            model, state, loss = training.step(model, state, bridge_batch, optimizer)
            new_params.append(eqx.filter(model, eqx.is_array))
            new_states.append(state)
            losses.append(loss)
        return (tuple(new_params), tuple(new_states)), jnp.stack(losses)

    steps = jnp.arange(order.shape[0])
    (params, states), losses = jax.lax.scan(body, (params, states), (steps, order))
    return params, states, losses.mean(axis=0)


@eqx.filter_jit
def _validation_loss(params, static, observations, key, config):
    total = jnp.zeros((), dtype=observations.values.dtype)
    for slot, param in enumerate(params):
        if param is not None:
            model = eqx.combine(param, static[slot])
            total = total + training.objective(model, _sample(observations, random.fold_in(key, slot), config))
    return total


def fit(observations: training.Observations, config: FitConfig | None = None, *,
        validation: training.Observations | None = None, coordinates: Sequence[str] | None = None,
        callback: Callable[[int, dict], None] | None = None, **overrides) -> FittedModel:
    """Train a jump-diffusion generator on irregular observations.

    Args:
        observations: Training trajectories, for example from `jumpax.load_observations`,
            `jumpax.training.Observations.from_arrays` or `jumpax.datasets.irregular_observations`.
        config: A `FitConfig`. Keyword ``overrides`` replace individual fields,
            e.g. ``fit(obs, method="diffusion", epochs=50)``.
        validation: Optional held-out trajectories. When given, the parameters with the
            lowest validation objective are kept (checkpoint selection).
        coordinates: Optional coordinate labels carried to generated paths.
        callback: Called after every epoch as ``callback(epoch, losses)`` where ``losses`` has
            ``drift``, ``jump`` and ``validation`` entries.

    Returns:
        The trained `FittedModel`, including its `TrainingHistory`.
    """
    config = replace(config or FitConfig(), **overrides)
    training.validate_observations(observations, config.memory)
    if validation is not None:
        training.validate_observations(validation, config.memory)
        if validation.dim != observations.dim:
            raise ValueError("validation trajectories must have the training state dimension")
    dim = observations.dim
    setup_key, order_key, train_key, validation_key = random.split(random.key(config.seed), 4)
    components = _components(config, dim, setup_key)
    split = [eqx.partition(model, eqx.is_array) if model is not None else (None, None) for model in components]
    params = tuple(part[0] for part in split)
    static = tuple(part[1] for part in split)
    optimizers, states = [], []
    for model in components:
        if model is None:
            optimizers.append(None)
            states.append(None)
        else:
            optimizer, state = training.initialise_adam(model, config.learning_rate)
            optimizers.append(optimizer)
            states.append(state)
    optimizers, states = tuple(optimizers), tuple(states)

    count = observations.num_trajectories
    batch_size = min(config.batch_size, count)
    batches = count // batch_size
    best_params, best_score, best_epoch = params, np.inf, config.epochs
    history = {"drift": [], "jump": [], "validation": []}
    for epoch in range(1, config.epochs + 1):
        order = random.permutation(random.fold_in(order_key, epoch), count)[:batches * batch_size]
        params, states, losses = _epoch(params, static, states, optimizers, observations,
                                        order.reshape(batches, batch_size), random.fold_in(train_key, epoch),
                                        config)
        drift_loss, jump_loss = (float(value) for value in losses)
        if not all(math.isfinite(value) for value, part in zip((drift_loss, jump_loss), params) if part is not None):
            raise FloatingPointError(f"nonfinite training loss at epoch {epoch}; lower learning_rate or rescale data")
        score = np.nan
        if validation is not None:
            score = float(_validation_loss(params, static, validation, validation_key, config))
            if score < best_score:
                best_params, best_score, best_epoch = params, score, epoch
        history["drift"].append(drift_loss)
        history["jump"].append(jump_loss)
        history["validation"].append(score)
        if callback is not None:
            callback(epoch, {"drift": drift_loss, "jump": jump_loss, "validation": score})
    if validation is None:
        best_params = params
    drift, jump = (None if param is None else eqx.combine(param, part) for param, part in zip(best_params, static))
    record = TrainingHistory(np.arange(1, config.epochs + 1), *(np.asarray(history[name], dtype=float)
                                                             for name in ("drift", "jump", "validation")))
    names = None if coordinates is None else tuple(coordinates)
    return FittedModel(drift, jump, config, dim, record, best_epoch, names)


@eqx.filter_jit
def _rollouts(drift, jump, keys, values, history_times, grid, eta, alpha):
    engine = models.generator(drift, jump, eta, alpha)
    return jax.vmap(rollout._glue, in_axes=(0, 0, None, None, None, None))(
        keys, values, history_times, grid, engine, rollout.identity)


def generate(model: FittedModel, key, initial, times, *, num_samples: int | None = None,
             max_step: float | None = None, evaluation_times=None, batch_size: int | None = None,
             coordinates: Sequence[str] | None = None) -> GeneratedPaths:
    """Simulate trajectories from a fitted model on an observation schedule.

    The model's history is updated at every entry of ``times`` (Algorithm 2), and the
    learned jump-diffusion is integrated in between with steps of at most ``max_step``.

    Args:
        model: A `FittedModel` from `fit` or `FittedModel.load`.
        key: JAX PRNG key.
        initial: Initial state ``[coordinates]`` (broadcast to ``num_samples``) or one
            initial state per sample ``[samples, coordinates]``.
        times: Strictly increasing observation schedule ``[observations]``; ``times[0]`` is the start.
        num_samples: Number of samples when ``initial`` is a single state.
        max_step: Largest integration step. Defaults to 1/500 of the time span.
        evaluation_times: Extra times added to the grid, e.g. a regular plotting grid.
        batch_size: Simulate at most this many samples per compiled call to bound device memory.
        coordinates: Coordinate labels; defaults to the labels given to `fit`.

    Returns:
        `GeneratedPaths` on the dense simulation grid.

    Raises:
        jumpax.sampling.InvalidJumpProbability: if ``max_step * rate`` exceeds one somewhere;
            retry with a smaller ``max_step``.
    """
    times = validate_times(times)
    initial = jnp.asarray(initial, dtype=jnp.result_type(float))
    if initial.ndim == 1:
        if num_samples is None or num_samples < 1:
            raise ValueError("pass num_samples >= 1 with a single initial state")
        initial = jnp.broadcast_to(initial, (num_samples, initial.size))
    elif num_samples is not None and num_samples != initial.shape[0]:
        raise ValueError("num_samples must match the number of initial states")
    if initial.ndim != 2 or initial.shape[1] != model.dim:
        raise ValueError(f"initial states must have {model.dim} coordinates")
    max_step = (times[-1] - times[0]) / 500 if max_step is None else max_step
    grid = rollout.integration_grid(times, max_step, evaluation_times).astype(initial.dtype)
    memory = max(1, model.config.memory)
    count = initial.shape[0]
    batch_size = count if batch_size is None else int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    history_times = jnp.full(memory, grid[0, 0], dtype=grid.dtype)
    keys = random.split(key, count)
    eta, alpha = model.config.eta_squared**0.5, model.config.sde_weight
    chunks = []
    for start in range(0, count, batch_size):
        stop = min(count, start + batch_size)
        values = jnp.broadcast_to(initial[start:stop, None], (stop - start, memory, model.dim))
        result, fail_time, fail_rate = _rollouts(model.drift, model.jump, keys[start:stop], values, history_times,
                                                 grid, eta, alpha)
        raise_invalid(fail_time, fail_rate)
        chunks.append(GeneratedPaths.from_rollout(result, grid))
    names = coordinates if coordinates is not None else model.coordinates
    return GeneratedPaths(chunks[0].times, np.concatenate([c.values for c in chunks]),
                          np.concatenate([c.jumped for c in chunks]), chunks[0].observation_times, names)
