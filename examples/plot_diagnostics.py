"""Render diagnostic figures for the jumpax bridges, jump kernels and Black–Scholes benchmark."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import random
from matplotlib.patches import Ellipse
from scipy.stats import lognorm, norm

from jumpax import Bridge, bridges, generators, moments, sampling
from jumpax.benchmarks import black_scholes, protocol

COLORS = ("#126c85", "#b6572d", "#765195")


def bridge_marginals():
    bridge = Bridge(1.0, 3.0, jnp.array([-0.4]), jnp.array([1.1]), 0.32, 0.85)
    grid = jnp.linspace(bridge.t0, bridge.t1, 65)
    keys = random.split(random.key(799), 6000)
    means, variances = jax.vmap(bridges.marginal, in_axes=(0, None))(grid, bridge)
    mean = np.asarray(means[:, 0])
    sd = np.sqrt(np.asarray(variances))

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for alpha, label, color in zip((0.0, 0.4, 1.0), ("Pure jump", "Mixed", "Pure diffusion"), COLORS):
        generator = generators.reference(bridge, alpha)

        @jax.jit
        def simulate(keys):
            def draw(key):
                start_key, path_key = random.split(key)
                initial = bridges.sample_marginal(start_key, bridge.t0, bridge)
                path, time, rate = sampling._scan_interval(path_key, initial, grid, generator, None)
                return path.states[:, 0], time, rate

            return jax.vmap(draw)(keys)

        paths, fail_times, fail_rates = simulate(keys)
        sampling.raise_invalid(fail_times, fail_rates)
        axes[0].plot(grid, np.asarray(paths).mean(axis=0), label=label, color=color, lw=1.8)
        axes[1].plot(grid, np.asarray(paths).std(axis=0), label=label, color=color, lw=1.8)
    for ax, target, title in zip(axes, (mean, sd), ("Marginal mean", "Marginal standard deviation")):
        ax.plot(grid, target, "k--", lw=1.4, label="Analytic target")
        ax.set(xlabel="Physical time", title=title)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    figure.suptitle("Bridge marginals across three samplers")
    return figure


def destination_geometry():
    bridge = Bridge(0.0, 1.0, jnp.array([-0.6, -0.25]), jnp.array([0.65, 0.55]), 1.0, 0.45)
    grid = jnp.linspace(-2.4, 2.4, 201)
    x, y = jnp.meshgrid(grid, grid)
    points = jnp.stack((x.ravel(), y.ravel()), axis=-1)
    times = (0.15, 0.5, 0.85)
    panels = []
    for t in times:
        mass, mean, cov = moments.jump_2d(t, bridge)
        score = jax.vmap(bridges.time_score, in_axes=(None, 0, None))(t, points, bridge)
        density = jax.vmap(bridges.destination_density, in_axes=(None, 0, None, None))(
            t, points, bridge, mass
        )
        panels.append((np.asarray(density.reshape(x.shape)), score.reshape(x.shape), mean, cov))
    peak = max(panel[0].max() for panel in panels)
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, t, (density, score, mean, cov) in zip(axes, times, panels):
        heat = ax.pcolormesh(x, y, density, cmap="magma", vmin=0, vmax=peak, shading="auto")
        ax.contour(x, y, score, levels=[0], colors=["#83d9e5"], linewidths=1, linestyles="--")
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
        ax.add_patch(Ellipse(mean, 2*np.sqrt(eigenvalues[1]), 2*np.sqrt(eigenvalues[0]),
                             angle=angle, fill=False, edgecolor="white", lw=1.3))
        ax.scatter(*mean, color="white", s=12)
        ax.set(title=f"t = {t:g}", xlabel="Coordinate 1", aspect="equal")
    axes[0].set_ylabel("Coordinate 2")
    figure.colorbar(heat, ax=axes, label="Destination density", shrink=0.8)
    figure.suptitle("How the two-dimensional jump destination changes over time")
    return figure


def black_scholes_distribution(run_dir):
    times = np.linspace(0.0, 1.0, 101)
    mu, sigma = 2.0, 0.3
    levels = (0.1, 0.5, 0.9)
    analytic = np.exp((mu - sigma**2 / 2) * times + sigma * np.sqrt(times) * norm.ppf(levels)[:, None])
    if run_dir:
        record = json.loads((run_dir / "manifest.json").read_text())
        config = protocol.Config(**record["configuration"])
        if config.dataset != "black-scholes" or config.dim != 1:
            raise ValueError("Use a one-dimensional Black–Scholes run for --run-dir.")
        splits = protocol.make_splits(config, record["data_seed"], record["split_sizes"])
        run = record["runs"][0]
        checkpoint = protocol.load_checkpoint(run_dir / f"seed-{run['seed']}.eqx", config)
        ground_truth = np.asarray(splits.test_full)[..., 0]
        predicted, _ = protocol.predict(checkpoint, config, random.key(67), splits.test_full)
        samples = [(ground_truth, "Held-out synthetic", COLORS[0]),
                   (np.asarray(predicted)[..., 0], "Learned rollout", COLORS[1])]
    else:
        paths = np.asarray(black_scholes.generate(random.key(67), 256, 1))[..., 0]
        samples = [(paths, "Synthetic paths", COLORS[0])]

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.85), layout="constrained")
    axes[0].plot(times, analytic[1], "k--", label="Exact Black–Scholes")
    axes[0].fill_between(times, analytic[0], analytic[2], color="black", alpha=0.09)
    terminal_grid = np.linspace(0, 1.05*max(data[:, -1].max() for data, _, _ in samples), 300)
    axes[1].plot(terminal_grid, lognorm.cdf(terminal_grid, s=sigma, scale=np.exp(mu-sigma**2/2)), "k--")
    for data, label, color in samples:
        low, median, high = np.quantile(data, levels, axis=0)
        axes[0].plot(times, median, color=color, lw=1.8, label=label)
        axes[0].fill_between(times, low, high, color=color, alpha=0.16)
        terminal = np.sort(data[:, -1])
        axes[1].step(np.r_[0, terminal, terminal_grid[-1]], np.r_[0, np.arange(1, len(terminal)+1)/len(terminal), 1],
                     where="post", color=color, lw=1.7)
    axes[0].set(xlabel="Time", ylabel="Asset price", title="Median and 10th–90th percentiles")
    axes[1].set(xlabel="Terminal asset price", ylabel="Cumulative probability", title="Terminal distribution")
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    for ax in axes:
        ax.grid(alpha=0.19)
    title = ("Black–Scholes checkpoint versus the reference distribution" if run_dir
             else "Black–Scholes simulation versus its exact distribution")
    figure.suptitle(title)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, help="Optional one-dimensional Black–Scholes checkpoint directory")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.titleweight": "bold"})
    plots = {
        "bridge-marginals": bridge_marginals,
        "jump-destination-2d": destination_geometry,
        "black-scholes-distribution": lambda: black_scholes_distribution(args.run_dir),
    }
    for name, render in plots.items():
        fig = render()
        fig.savefig(args.output / f"{name}.png", dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    main()
