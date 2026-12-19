"""Medium tutorial: 2D Merton jump diffusion, CSV input, and a method comparison.

A few minutes on a multi-core CPU. ``--quick`` shrinks everything for smoke tests.

    python examples/tutorial_medium.py --output figures/medium
"""

import argparse
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jax import random

import jumpax
from jumpax import datasets, plotting
from jumpax.metrics import trajectory_mmd

NAMES = ["asset_a", "asset_b"]


def make_csv(path: Path, n: int) -> np.ndarray:
    """Simulate log-prices with jumps and write the irregular observations as a CSV table."""
    grid = np.linspace(0.0, 1.0, 51)
    truth = datasets.merton_jump_diffusion(random.key(10), n, grid, drift=[0.1, -0.1], volatility=[0.25, 0.15],
                                           jump_rate=[3.0, 1.5], jump_mean=[-0.1, 0.2], jump_std=[0.3, 0.2],
                                           x0=0.0, dim=2)
    observed = datasets.irregular_observations(random.key(11), grid, truth, min_observations=5, max_observations=15)
    table = observed.to_frame(NAMES, wide=True).rename(columns={"trajectory": "trajectory_id"})
    table.to_csv(path, index=False)
    return np.asarray(truth)


def main(output: Path, quick: bool = False) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    n_train, n_test = (24, 32) if quick else (768, 512)
    grid = np.linspace(0.0, 1.0, 51)
    csv = output / "merton-observations.csv"
    make_csv(csv, n_train)
    held_out = np.asarray(datasets.merton_jump_diffusion(
        random.key(12), n_test, grid, drift=[0.1, -0.1], volatility=[0.25, 0.15], jump_rate=[3.0, 1.5],
        jump_mean=[-0.1, 0.2], jump_std=[0.3, 0.2], x0=0.0, dim=2))

    # Load the CSV exactly as you would load your own data.
    observations = jumpax.load_observations(csv, time_column="time", trajectory_column="trajectory_id",
                                            value_columns=NAMES)
    train, validation = observations.split(random.key(0), (0.85, 0.15))
    common = dict(eta_squared=0.2, memory=3, epochs=2 if quick else 600, batch_size=64, width=16 if quick else 96,
                  learning_rate=1e-3, validation=validation, coordinates=NAMES)
    # The full-covariance jump loss evaluates closed-form 2D moments and is ~100x slower per epoch,
    # so it gets a shorter schedule; superposition uses mostly drift (alpha=0.8) plus jumps.
    settings = {"diffusion": {}, "jump": {"epochs": 2 if quick else 120}, "superposition": {"alpha": 0.8}}
    schedule = np.linspace(0.0, 1.0, 11)
    rows, fitted = [], {}
    for method, extra in settings.items():
        started = time.perf_counter()
        model = jumpax.fit(train, method=method, **{**common, **extra})
        seconds = time.perf_counter() - started
        paths = model.generate(random.key(1), [0.0, 0.0], schedule, num_samples=n_test, max_step=0.005,
                               evaluation_times=grid)
        fitted[method] = (model, paths)
        rows.append({"method": method, "mmd": trajectory_mmd(paths.at(grid), held_out), "fit_seconds": seconds,
                     "jumps_per_path": paths.jump_counts().sum(axis=1).mean()})
    rows.append({"method": "truth vs truth", "mmd": trajectory_mmd(np.asarray(datasets.merton_jump_diffusion(
        random.key(13), n_test, grid, drift=[0.1, -0.1], volatility=[0.25, 0.15], jump_rate=[3.0, 1.5],
        jump_mean=[-0.1, 0.2], jump_std=[0.3, 0.2], x0=0.0, dim=2)), held_out), "fit_seconds": 0.0,
        "jumps_per_path": np.nan})
    scores = pd.DataFrame(rows)
    scores.to_csv(output / "medium-scores.csv", index=False)
    print(scores.to_string(index=False))

    model, paths = fitted["superposition"]
    with plotting.use_style():
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), layout="constrained")
        for coordinate, ax in enumerate(axes):
            plotting.plot_fan(paths, coordinate=coordinate, ax=ax, reference=(grid, held_out),
                              reference_label="Held-out")
            ax.set(title=NAMES[coordinate])
        axes[0].legend(fontsize=7, ncols=2)
        fig.savefig(output / "medium-fan.png", dpi=150)

        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained")
        plotting.plot_paths(paths, coordinate=0, ax=axes[0], max_samples=8)
        axes[0].set(title="Superposition samples, asset_a")
        plotting.plot_jump_times(paths, ax=axes[1], bins=40)
        axes[1].set(title="When do learned jumps happen?")
        fig.savefig(output / "medium-paths-jumps.png", dpi=150)

        fig, ax = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
        colors = [plotting.PALETTE[c] for c in ("teal", "ember", "violet", "mist")]
        ax.bar(scores["method"], scores["mmd"], color=colors)
        ax.set(ylabel="Trajectory MMD (lower is better)", title="Held-out comparison")
        fig.savefig(output / "medium-scores.png", dpi=150)

        fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
        plotting.plot_history(model.history, ax=ax, log=False)
        ax.axvline(model.best_epoch, color=plotting.PALETTE["ink"], lw=0.8, ls=":")
        ax.set(title=f"Superposition training (kept epoch {model.best_epoch})")
        fig.savefig(output / "medium-history.png", dpi=150)
    plt.close("all")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/medium"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(args.output, args.quick)
