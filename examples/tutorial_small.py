"""Small tutorial: a 1D Ornstein–Uhlenbeck process observed at a handful of irregular times.

Runs in under a minute on a CPU. ``--quick`` shrinks everything for smoke tests.

    python examples/tutorial_small.py --output figures/small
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
from jax import random

import jumpax
from jumpax import datasets, plotting
from jumpax.metrics import trajectory_mmd


def main(output: Path, quick: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    # 1. Synthetic ground truth on a dense grid, then irregular observations.
    grid = np.linspace(0.0, 2.0, 41)
    n_train = 16 if quick else 128
    truth = datasets.ornstein_uhlenbeck(random.key(0), n_train + 256, grid, theta=1.5, mu=0.0, sigma=0.6, x0=1.0)
    observations = datasets.irregular_observations(random.key(1), grid, truth[:n_train],
                                                   min_observations=4, max_observations=10)
    train, validation = observations.split(random.key(2), (0.8, 0.2))
    held_out = np.asarray(truth[n_train:])

    # 2. Fit two generators. eta_squared is the reference-bridge noise; matching it to the
    #    data's volatility (sigma**2 = 0.36 here) is a good default for continuous data.
    common = dict(eta_squared=0.36, memory=2, epochs=3 if quick else 500, batch_size=32,
                  width=16 if quick else 64, learning_rate=2e-3, validation=validation, coordinates=["x"])
    started = time.perf_counter()
    model = jumpax.fit(train, method="diffusion", **common)
    fit_seconds = time.perf_counter() - started
    mixed = jumpax.fit(train, method="superposition", alpha=0.5, **common)

    # 3. Generate 256 trajectories from the same initial value on a shared observation schedule.
    schedule = np.linspace(0.0, 2.0, 11)
    paths = model.generate(random.key(3), [1.0], schedule, num_samples=256, max_step=0.01, evaluation_times=grid)
    mixed_paths = mixed.generate(random.key(3), [1.0], schedule, num_samples=256, max_step=0.01,
                                 evaluation_times=grid)
    mmd = trajectory_mmd(paths.at(grid), held_out)
    mixed_mmd = trajectory_mmd(mixed_paths.at(grid), held_out)
    baseline = trajectory_mmd(held_out[:128], held_out[128:])

    with plotting.use_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        plotting.plot_observations(observations, ax=axes[0], max_trajectories=25)
        axes[0].set(title="Irregular training observations", ylabel="x")
        plotting.plot_paths(mixed_paths, ax=axes[1], max_samples=12)
        axes[1].set(title="Superposition samples (jumps dashed)")
        fig.savefig(output / "small-data-and-paths.png", dpi=150)

        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True, layout="constrained")
        for ax, generated, title, score in ((axes[0], paths, "diffusion", mmd),
                                            (axes[1], mixed_paths, "superposition", mixed_mmd)):
            plotting.plot_fan(generated, ax=ax, reference=(grid, held_out), reference_label="Held-out")
            ax.set(title=f"{title}: MMD {score:.3f}")
        axes[0].legend(fontsize=7, ncols=2, loc="upper right")
        fig.savefig(output / "small-fan.png", dpi=150)

        fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
        plotting.plot_history(model.history, ax=ax)
        ax.axvline(model.best_epoch, color=plotting.PALETTE["ink"], lw=0.8, ls=":")
        ax.set(title=f"Training history (kept epoch {model.best_epoch})")
        fig.savefig(output / "small-history.png", dpi=150)

        axes = plotting.plot_marginals(paths, [0.5, 1.0, 2.0], reference=held_out[:, [10, 20, 40]])
        axes[0].legend(fontsize=8)
        axes[0].figure.savefig(output / "small-marginals.png", dpi=150)
    plt.close("all")
    report = {"fit_seconds": round(fit_seconds, 1), "diffusion_mmd": round(mmd, 4),
              "superposition_mmd": round(mixed_mmd, 4), "truth_vs_truth_mmd": round(baseline, 4),
              "best_epoch": model.best_epoch}
    print(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/small"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(args.output, args.quick)
