"""Downstream plotting from jumpax's structured outputs with matplotlib, pandas and seaborn.

Every figure is built from ``GeneratedPaths`` / ``Observations`` exports, not from
library internals, so the same code works for any fitted model.

    python examples/plotting_gallery.py --output figures/gallery
"""

import argparse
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

NAMES = ["x", "y"]


def build(quick: bool):
    grid = np.linspace(0.0, 1.0, 41)
    truth = datasets.merton_jump_diffusion(random.key(0), 64 if quick else 384, grid, volatility=0.3,
                                           jump_rate=[2.0, 0.5], jump_std=0.5, dim=2)
    observations = datasets.irregular_observations(random.key(1), grid, truth, min_observations=4,
                                                   max_observations=12)
    model = jumpax.fit(observations, method="superposition", eta_squared=0.2, epochs=2 if quick else 120,
                       width=16 if quick else 64, coordinates=NAMES)
    paths = model.generate(random.key(2), [0.0, 0.0], np.linspace(0.0, 1.0, 6), num_samples=400,
                           max_step=0.005, evaluation_times=grid)
    return observations, paths


def main(output: Path, quick: bool = False) -> None:
    import seaborn as sns

    output.mkdir(parents=True, exist_ok=True)
    observations, paths = build(quick)

    # 1. Tidy long table -> seaborn facets, one panel per coordinate.
    long = paths[:40].thin(2).to_frame()
    with plotting.use_style():
        grid = sns.relplot(data=long, x="time", y="value", col="coordinate", units="sample", estimator=None,
                           kind="line", lw=0.6, alpha=0.5, color=plotting.PALETTE["teal"], height=3, aspect=1.4)
        grid.figure.suptitle("seaborn.relplot on paths.to_frame()", y=1.03)
        grid.savefig(output / "gallery-seaborn-facets.png", dpi=140)

    # 2. Summary table -> matplotlib fan chart with the observations on top.
    summary = paths.summary_frame((0.05, 0.25, 0.5, 0.75, 0.95))
    obs = observations.to_frame(NAMES)
    with plotting.use_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
        for ax, name in zip(axes, NAMES):
            part = summary[summary.coordinate == name]
            ax.fill_between(part.time, part["q0.05"], part["q0.95"], color=plotting.PALETTE["teal"], alpha=0.2)
            ax.fill_between(part.time, part["q0.25"], part["q0.75"], color=plotting.PALETTE["teal"], alpha=0.35)
            ax.plot(part.time, part["q0.5"], color=plotting.PALETTE["teal"], lw=1.8)
            seen = obs[obs.coordinate == name]
            ax.scatter(seen.time, seen.value, s=3, color=plotting.PALETTE["ink"], alpha=0.25)
            ax.set(title=f"{name}: summary_frame() + observations.to_frame()", xlabel="Time")
        fig.savefig(output / "gallery-summary-fan.png", dpi=140)

    # 3. Jump events -> empirical jump intensity per coordinate with pandas.
    events = paths.jump_events()
    bins = np.linspace(0, 1, 21)
    with plotting.use_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
        for name, group in events.groupby("coordinate", observed=False):
            counts, _ = np.histogram(group.time, bins=bins)
            axes[0].step(bins[1:], counts / paths.num_samples / np.diff(bins), where="pre", label=name)
        axes[0].set(xlabel="Time", ylabel="Jumps per path per unit time", title="Learned jump intensity")
        axes[0].legend()
        sizes = events.assign(size=events.after - events.before)
        sns.histplot(data=sizes, x="size", hue="coordinate", element="step", stat="density", common_norm=False,
                     ax=axes[1], palette=[plotting.PALETTE["teal"], plotting.PALETTE["ember"]])
        axes[1].set(title="Jump size distribution (jump_events())")
        fig.savefig(output / "gallery-jumps.png", dpi=140)

    # 4. Wide table at a time slice -> joint distribution of the two coordinates.
    wide = paths.to_frame(wide=True)
    terminal = wide[np.isclose(wide.time, 1.0)]
    with plotting.use_style():
        fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
        sns.kdeplot(data=terminal, x="x", y="y", fill=True, cmap="mako", levels=8, ax=ax)
        ax.scatter(terminal.x, terminal.y, s=3, color=plotting.PALETTE["ember"], alpha=0.5)
        ax.set(title="Joint law at t = 1 (wide frame)")
        fig.savefig(output / "gallery-joint.png", dpi=140)
    plt.close("all")

    # 5. Persist for other tools: NPZ round-trips exactly; parquet/CSV for dataframes.
    paths.save(output / "paths.npz")
    summary.to_csv(output / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/gallery"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(args.output, args.quick)
