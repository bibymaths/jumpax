"""Training, checkpoint selection, and controlled benchmark runs."""

from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from .. import models, rollout, training
from ..metrics import GEOMLOSS_TENSORIZED_DISTANCE_FLOOR, trajectory_mmd
from ..sampling import raise_invalid
from . import black_scholes, moving_box, sde_matching


@dataclass(frozen=True)
class Config:
    dataset: str
    dim: int
    observations: int
    method: str
    eta_squared: float
    alpha: float
    rho_squared: float
    memory: int
    epochs: int
    learning_rate: float
    max_step: float
    batch_size: int = 64
    width: int = 256
    depth: int = 4
    uniform_pairs: bool = False


class Splits(NamedTuple):
    train: training.Observations
    validation: training.Observations
    validation_full: jax.Array
    test_full: jax.Array


class Checkpoint(NamedTuple):
    drift: object
    jump: object
    latent: object
    epoch: int
    validation: float


def configurations(dataset, dim, observations, method, *, ablation=None):
    if dataset == "black-scholes":
        counts, etas, memory, rho, h, width = (black_scholes.COUNTS, black_scholes.ETA_SQUARED,
                                               20, 0.001, 0.001, 256)
    elif dataset == "moving-box":
        counts, etas, memory, rho, h, width = moving_box.COUNTS, moving_box.ETA_SQUARED, 6, 0.01, 0.01, 32
        dim = 256
    else:
        raise ValueError("Unknown dataset")
    if observations not in counts:
        raise ValueError(f"Observation count must be one of {counts}")
    if method not in ("jump", "factorized", "diffusion", "superposition", "tfm", "sde-matching"):
        raise ValueError("Unknown method")
    if method == "sde-matching" and (dataset != "black-scholes" or dim != 1):
        raise ValueError("SDE matching is reported only for the 1D Black–Scholes benchmark")
    if ablation is not None:
        if dataset != "black-scholes" or dim != 1 or method not in ("jump", "diffusion", "superposition"):
            raise ValueError("The paper's ablations apply to 1D Black–Scholes and the three proposed methods")
        if ablation == "no-memory":
            memory = 0
        elif ablation == "less-smoothing" and observations == 101:
            rho = 1e-5
        else:
            raise ValueError("The smaller-smoothing ablation uses full observations")
    alphas = black_scholes.ALPHAS if method == "superposition" else (
        (1.,) if method in ("diffusion", "tfm", "sde-matching") else (0.,)
    )
    epochs, learning_rate = (300, 1e-4) if method == "sde-matching" else (500, 1e-5)
    if method == "sde-matching":
        etas = (1.,)
    return [Config(dataset, dim, observations, method, float(eta), float(alpha), rho, memory, epochs,
                   learning_rate, h, width=width)
            for eta, alpha in product(etas, alphas)]


def make_splits(config, seed, sizes):
    if len(sizes) != 3 or min(sizes) < 1:
        raise ValueError("Provide positive train, validation, and test sizes")
    keys = random.split(random.key(seed), 5)

    def generate(key, size):
        if config.dataset == "black-scholes":
            return black_scholes.generate(key, size, config.dim)
        return moving_box.generate(key, size)

    train, validation, test = [generate(key, size) for key, size in zip(keys[:3], sizes)]
    subsample = black_scholes.subsample if config.dataset == "black-scholes" else moving_box.subsample
    return Splits(subsample(keys[3], train, config.observations),
                  subsample(keys[4], validation, config.observations), validation, test)


def _bridge_batch(key, observations, config, model):
    rho = 0. if model.mode == "tfm" else config.rho_squared**0.5
    return training.sample_batch(key, observations, eta=config.eta_squared**0.5, rho=rho,
                                 memory=config.memory, full_memory=config.dataset == "moving-box",
                                 uniform_pairs=config.uniform_pairs)


@eqx.filter_jit
def _update(model, state, observations, key, optimizer, config):
    return training.step(model, state, _bridge_batch(key, observations, config, model), optimizer)


@eqx.filter_jit
def _loss(model, observations, key, config):
    return training.objective(model, _bridge_batch(key, observations, config, model))


@eqx.filter_jit
def _generate(drift, jump, key, values, times, grid, config):
    engine = models.generator(drift, jump, config.eta_squared**0.5, config.alpha)
    feedback = moving_box.binarize if config.dataset == "moving-box" else rollout.identity
    return jax.vmap(rollout._glue, in_axes=(0, 0, None, None, None, None))(
        random.split(key, len(values)), values, times, grid, engine, feedback
    )


@eqx.filter_jit
def _forecast(latent, key, values, grid, indices):
    return jax.vmap(latent.forecast, in_axes=(0, 0, None, None))(
        random.split(key, len(values)), values, grid, indices
    )


def predict(checkpoint, config, key, truth):
    if config.dataset == "black-scholes":
        times = black_scholes.bridge_times(config.observations)
        eval_times = np.linspace(0., 1., 101)
        if checkpoint.latent is not None:
            grid = rollout.integration_grid([0., 1.], config.max_step, eval_times)[0]
            indices = jnp.asarray(np.searchsorted(np.asarray(grid), eval_times.astype(grid.dtype)))
            return _forecast(checkpoint.latent, key, truth[:, 0], grid, indices), None
        grid = rollout.integration_grid(times, config.max_step, eval_times)
        values = jnp.broadcast_to(truth[:, :1], (len(truth), max(1, config.memory), config.dim))
        ht = jnp.zeros(max(1, config.memory), dtype=grid.dtype)
        result, bad_t, bad_rate = _generate(checkpoint.drift, checkpoint.jump, key, values, ht, grid, config)
        raise_invalid(bad_t, bad_rate)
        return rollout.sample_grid(result._replace(grid=grid), eval_times), None
    grid = rollout.integration_grid(np.arange(config.memory - 1, 30, dtype=float), config.max_step)
    values = truth[:, :config.memory].reshape(len(truth), config.memory, config.dim)
    ht = jnp.arange(config.memory, dtype=grid.dtype)
    result, bad_t, bad_rate = _generate(checkpoint.drift, checkpoint.jump, key, values, ht, grid, config)
    raise_invalid(bad_t, bad_rate)
    complete = jnp.concatenate((values, result.endpoints[:, 1:]), axis=1)
    return complete.reshape(-1, 30, 16, 16), result.raw_endpoints.reshape(-1, 30 - config.memory, 16, 16)


def evaluate(checkpoint, config, key, truth):
    paths, _ = predict(checkpoint, config, key, truth)
    floor = GEOMLOSS_TENSORIZED_DISTANCE_FLOOR
    if config.dataset == "moving-box":
        return {"mmd": trajectory_mmd(moving_box.positions(paths), moving_box.positions(truth), distance_floor=floor),
                "valid_box_fraction": float(moving_box.valid_box_fraction(paths))}
    return {"mmd": trajectory_mmd(paths, truth, distance_floor=floor)}


def _components(config, key):
    drift_key, jump_key = random.split(key)
    spatial = config.dataset == "moving-box"
    kwargs = dict(width=config.width, depth=config.depth, spatial=spatial)
    drift = jump = None
    if config.alpha > 0:
        mode = "tfm" if config.method == "tfm" else "drift"
        drift = models.Model(drift_key, config.dim, config.memory, mode, **kwargs)
    if config.alpha < 1:
        mode = "factorized" if spatial or config.method in ("factorized", "superposition") else "full"
        jump = models.Model(jump_key, config.dim, config.memory, mode, **kwargs)
    return drift, jump


def load_checkpoint(path, config, *, epoch=0, validation=np.nan):
    """Restore a selected model from the CLI checkpoint and its manifest configuration."""
    key = random.key(0)
    if config.method == "sde-matching":
        scaffold = (None, None, sde_matching.LatentSDE(key, config.dim))
    else:
        drift, jump = _components(config, key)
        scaffold = (drift, jump, None)
    drift, jump, latent = eqx.tree_deserialise_leaves(path, scaffold)
    return Checkpoint(drift, jump, latent, epoch, validation)


def fit(config, split, seed):
    if min(config.epochs, config.batch_size, config.learning_rate, config.max_step) <= 0:
        raise ValueError("Epochs, batch size, learning rate and max step must be positive")
    training.validate_observations(split.train, config.memory, config.dataset == "moving-box")
    setup_key, order_key, train_key, eval_key = random.split(random.key(seed), 4)
    latent = None
    if config.method == "sde-matching":
        drift = jump = None
        latent, latent_opt, latent_state = sde_matching.initialise(setup_key, config.dim, config.learning_rate)
    else:
        drift, jump = _components(config, setup_key)
        if drift is not None:
            drift_opt, drift_state = training.initialise_adam(drift, config.learning_rate)
        if jump is not None:
            jump_opt, jump_state = training.initialise_adam(jump, config.learning_rate)
    best = None
    validation_key = random.fold_in(eval_key, 0)
    for epoch in range(config.epochs):
        indices = random.permutation(random.fold_in(order_key, epoch), len(split.train.values))
        for i in range(0, len(indices), config.batch_size):
            batch = jax.tree.map(lambda x: x[indices[i:i + config.batch_size]], split.train)
            next_key = random.fold_in(random.fold_in(train_key, epoch), i)
            if latent is not None:
                latent, latent_state, _ = sde_matching.train_step(latent, latent_state, batch, next_key, latent_opt)
            else:
                if drift is not None:
                    drift, drift_state, _ = _update(drift, drift_state, batch, random.fold_in(next_key, 0),
                                                   drift_opt, config)
                if jump is not None:
                    jump, jump_state, _ = _update(jump, jump_state, batch, random.fold_in(next_key, 1),
                                                 jump_opt, config)
        candidate = Checkpoint(drift, jump, latent, epoch + 1, np.inf)
        if config.dataset == "black-scholes":
            score = evaluate(candidate, config, validation_key, split.validation_full)["mmd"]
        else:
            score = sum(float(_loss(model, split.validation, validation_key, config))
                        for model in (drift, jump) if model is not None)
        if not np.isfinite(score):
            raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch + 1}")
        if best is None or score < best.validation:
            best = candidate._replace(validation=float(score))
    return best


def run(configs, split, seeds, *, report_eta_squared=None, save_checkpoint=None):
    """Tune by mean validation MMD, then evaluate the selected settings on held-out data.

    Moving-box checkpoints use held-out matching loss. Its tuning grid uses
    validation position MMD and applies the paper's reporting rule for eta².
    """
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one training seed is required")
    records = []
    best = None
    for config in configs:
        fits = [(seed, fit(config, split, seed)) for seed in seeds]
        if config.dataset == "black-scholes":
            metrics = [{"mmd": checkpoint.validation} for _, checkpoint in fits]
        else:
            metrics = [evaluate(checkpoint, config, random.fold_in(random.key(seed), 183),
                                split.validation_full) for seed, checkpoint in fits]
        score = float(np.mean([item["mmd"] for item in metrics]))
        records.append((config, [{"seed": seed, **metric} for seed, metric in zip(seeds, metrics)]))
        eligible = report_eta_squared is None or config.eta_squared == report_eta_squared
        if eligible and (best is None or score < best[0]):
            best = (score, config, fits)
    if best is None:
        raise ValueError("No candidate matched the requested reporting noise setting")
    _, config, fits = best
    output = []
    for seed, checkpoint in fits:
        result = evaluate(checkpoint, config, random.fold_in(random.key(seed), 404), split.test_full)
        output.append({"seed": seed, "epoch": checkpoint.epoch, "validation": checkpoint.validation, **result})
        if save_checkpoint is not None:
            save_checkpoint(config, seed, checkpoint)
    return config, output, records
