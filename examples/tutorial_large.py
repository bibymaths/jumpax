"""Large tutorial: 8 regime-switching coordinates, thousands of irregular trajectories.

Shows float32 training, superposition with coordinatewise jumps, mini-batching, chunked
generation and lightweight exports. ``--scale`` multiplies the dataset size and
``--quick`` shrinks everything for smoke tests.

    python examples/tutorial_large.py --output figures/large
"""

import argparse
import time
from pathlib import Path

import jax

# float32 halves memory and is noticeably faster on CPU and GPU.
jax.config.update("jax_enable_x64", False)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jax import random

import jumpax
from jumpax import datasets, plotting
from jumpax.metrics import trajectory_mmd

DIM = 8


def simulate(key, n, grid):
    return datasets.regime_switching(key, n, grid, switch_rate=0.6, levels=(-1.0, 1.0), theta=6.0, sigma=0.35,
                                     dim=DIM)


def main(output: Path, quick: bool = False, scale: float = 1.0) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 4.0, 81)
    n_train = 64 if quick else int(4096 * scale)
    n_samples = 64 if quick else 2048
    timings = {}

    started = time.perf_counter()
    truth = simulate(random.key(0), n_train, grid)
    observations = datasets.irregular_observations(random.key(1), grid, truth, min_observations=8,
                                                   max_observations=24)
    train, validation = observations.split(random.key(2), (0.95, 0.05))
    held_out = np.asarray(simulate(random.key(3), n_samples, grid))
    timings["simulate data"] = time.perf_counter() - started

    names = [f"c{i}" for i in range(DIM)]
    started = time.perf_counter()
    model = jumpax.fit(train, method="superposition", alpha=0.3, eta_squared=0.1, rho_squared=1e-2, memory=4,
                       epochs=2 if quick else 1000, batch_size=256, width=32 if quick else 128, depth=2,
                       learning_rate=1e-3, validation=validation, coordinates=names)
    timings["fit"] = time.perf_counter() - started

    initial = held_out[:, 0]  # one initial state per sample, drawn from the data distribution
    started = time.perf_counter()
    paths = model.generate(random.key(4), initial, np.linspace(0.0, 4.0, 17), max_step=0.01,
                           evaluation_times=grid, batch_size=512)
    timings["generate"] = time.perf_counter() - started

    generated = paths.at(grid)
    scores = pd.DataFrame({
        "coordinate": names,
        "mmd": [trajectory_mmd(generated[:, :, [i]], held_out[:, :, [i]]) for i in range(DIM)],
        "jumps_per_path": paths.jump_counts().mean(axis=0),
    })
    other = np.asarray(simulate(random.key(5), n_samples, grid))
    scores["truth_vs_truth"] = [trajectory_mmd(other[:, :, [i]], held_out[:, :, [i]]) for i in range(DIM)]
    timing = pd.DataFrame({"stage": list(timings), "seconds": [round(v, 2) for v in timings.values()]})
    scores.to_csv(output / "large-scores.csv", index=False)
    timing.to_csv(output / "large-timing.csv", index=False)
    # Keep exports light: thin the grid before building a long table.
    frame = paths.thin(4).to_frame()
    print(timing.to_string(index=False))
    print(scores.to_string(index=False))
    print(f"long table: {len(frame):,} rows, {frame.memory_usage(deep=True).sum() / 2**20:.1f} MiB")

    with plotting.use_style():
        fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True, sharey=True, layout="constrained")
        for i, ax in enumerate(axes.flat):
            plotting.plot_fan(paths, coordinate=i, ax=ax, bands=((0.1, 0.9),), reference=(grid, held_out))
            ax.set(title=names[i], xlabel="" if i < 4 else "Time", ylabel="")
        axes[0, 0].legend(fontsize=7)
        fig.savefig(output / "large-fans.png", dpi=140)

        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True, layout="constrained")
        plotting.plot_marginals(paths, [0.5, 2.0, 4.0], coordinate=0, reference=held_out[:, [10, 40, 80], 0],
                                axes=axes)
        axes[0].legend(fontsize=8)
        fig.savefig(output / "large-marginals.png", dpi=140)

        fig, ax = plt.subplots(figsize=(7.5, 2.8), layout="constrained")
        plotting.plot_paths(paths, coordinate=0, ax=ax, max_samples=4, lw=0.9)
        ax.set(title="Four generated paths of coordinate c0 (regime switches as jumps)")
        fig.savefig(output / "large-paths.png", dpi=140)
    plt.close("all")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/large"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiply the 4096 training trajectories")
    args = parser.parse_args()
    main(args.output, args.quick, args.scale)
