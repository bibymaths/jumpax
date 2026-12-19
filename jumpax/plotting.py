"""Matplotlib helpers for observations, generated paths and training histories.

All functions accept an optional ``ax`` and return it, so they compose with any
figure layout. Jumps are drawn as breaks (never interpolated). The palette matches
the documentation theme; apply it globally with ``jumpax.plotting.use_style()``.
"""

from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np

PALETTE = {
    "teal": "#126c85",
    "ember": "#e07a3f",
    "violet": "#765195",
    "ink": "#17212b",
    "sand": "#f4efe6",
    "mist": "#a9cbd3",
}
"""Brand colours: teal for diffusion, ember for jumps, violet for references."""

CYCLE = ("#126c85", "#e07a3f", "#765195", "#4f9d69", "#c9a227", "#5b6c7d")
"""Colour cycle used by `style`."""


def style() -> dict:
    """Matplotlib rcParams for the jumpax look (use with ``plt.rc_context(style())``)."""
    from cycler import cycler

    return {
        "axes.prop_cycle": cycler(color=list(CYCLE)),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.titleweight": "bold",
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "figure.titleweight": "bold",
        "legend.frameon": False,
        "font.size": 10,
        "image.cmap": "viridis",
    }


@contextmanager
def use_style():
    """Context manager applying `style` to every figure created inside it."""
    import matplotlib.pyplot as plt

    with plt.rc_context(style()):
        yield


def _axis(ax):
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
    return ax


def _coordinate(dim, coordinate):
    if not -dim <= coordinate < dim:
        raise ValueError(f"coordinate {coordinate} is outside a {dim}-dimensional state")
    return coordinate % dim


def plot_observations(observations, *, coordinate=0, ax=None, max_trajectories=None, connect=True,
                      color=None, **scatter):
    """Scatter irregular observations, optionally joined per trajectory by thin lines."""
    ax = _axis(ax)
    index = _coordinate(observations.dim, coordinate)
    color = PALETTE["ink"] if color is None else color
    for i, (t, x) in enumerate(observations.trajectories()):
        if max_trajectories is not None and i >= max_trajectories:
            break
        if connect:
            ax.plot(t, x[:, index], color=color, lw=0.6, alpha=0.35)
        ax.scatter(t, x[:, index], s=scatter.pop("s", 10), color=color, zorder=3, **scatter)
    ax.set(xlabel="Time")
    return ax


def plot_paths(paths, *, coordinate=0, ax=None, max_samples=20, color=None, jump_color=None, alpha=0.6,
               lw=1.0, label=None):
    """Draw sample paths with jumps shown as dashed vertical segments.

    Args:
        paths: `jumpax.paths.GeneratedPaths`.
        coordinate: State coordinate to draw.
        max_samples: Draw at most this many samples (the first ones).
        color: Line colour (default teal).
        jump_color: Colour of jump segments (default ember). ``False`` hides them.
    """
    ax = _axis(ax)
    index = _coordinate(paths.dim, coordinate)
    color = PALETTE["teal"] if color is None else color
    jump_color = PALETTE["ember"] if jump_color is None else jump_color
    count = paths.num_samples if max_samples is None else min(max_samples, paths.num_samples)
    for s in range(count):
        states = paths.values[s, :, index]
        flags = paths.jumped[s, 1:, index]
        if jump_color is False:
            ax.plot(paths.times, states, color=color, alpha=alpha, lw=lw, label=label if s == 0 else None)
            continue
        # Continuous pieces in the path colour; each jump as a dashed connector.
        breaks = np.flatnonzero(flags) + 1
        for piece, (start, stop) in enumerate(zip(np.r_[0, breaks], np.r_[breaks, len(states)])):
            ax.plot(paths.times[start:stop], states[start:stop], color=color, alpha=alpha, lw=lw,
                    label=label if s == 0 and piece == 0 else None)
        for j in breaks:
            ax.plot([paths.times[j - 1], paths.times[j]], [states[j - 1], states[j]], color=jump_color,
                    lw=lw, ls="--", alpha=min(1, alpha + 0.2))
    ax.set(xlabel="Time", ylabel=paths.names[index])
    return ax


def plot_fan(paths, *, coordinate=0, ax=None, bands=((0.05, 0.95), (0.25, 0.75)), color=None, median=True,
             reference=None, reference_label="Reference", label="Generated"):
    """Fan chart of pointwise quantile bands, optionally against reference paths.

    Args:
        paths: `jumpax.paths.GeneratedPaths`.
        bands: Pairs of lower/upper quantile levels, outermost first.
        reference: Optional ``(times, values)`` with ``values`` of shape
            ``[trajectories, times, coordinates]`` (for example dense ground-truth paths),
            or another `GeneratedPaths`. Its median and outer band are drawn as dashed lines.
    """
    ax = _axis(ax)
    index = _coordinate(paths.dim, coordinate)
    color = PALETTE["teal"] if color is None else color
    for i, (low, high) in enumerate(bands):
        lo, hi = paths.quantiles((low, high))[:, :, index]
        ax.fill_between(paths.times, lo, hi, color=color, alpha=0.18 + 0.14 * i, lw=0,
                        label=f"{label} {round(100 * low)}–{round(100 * high)}%")
    if median:
        ax.plot(paths.times, np.median(paths.values[:, :, index], axis=0), color=color, lw=1.8,
                label=f"{label} median")
    if reference is not None:
        if hasattr(reference, "values") and hasattr(reference, "times") and hasattr(reference, "jumped"):
            times, values = reference.times, reference.values
        else:
            times, values = reference
        values = np.asarray(values)
        values = values[..., None] if values.ndim == 2 else values
        low, high = bands[0]
        lo, mid, hi = np.quantile(values[:, :, index], (low, 0.5, high), axis=0)
        ref = PALETTE["violet"]
        ax.plot(times, mid, color=ref, ls="--", lw=1.5, label=f"{reference_label} median")
        band = f"{reference_label} {round(100 * low)}–{round(100 * high)}%"
        ax.plot(times, lo, color=ref, ls=":", lw=1.1, label=band)
        ax.plot(times, hi, color=ref, ls=":", lw=1.1)
    ax.set(xlabel="Time", ylabel=paths.names[index])
    return ax


def plot_jump_times(paths, *, coordinate=None, ax=None, bins=50, color=None, observation_lines=True):
    """Histogram of when jumps happen, with observation times as faint vertical lines.

    ``coordinate=None`` counts a step once if any coordinate jumped.
    """
    ax = _axis(ax)
    if coordinate is None:
        flags = paths.jumped.any(axis=-1)
    else:
        flags = paths.jumped[..., _coordinate(paths.dim, coordinate)]
    _, step = np.nonzero(flags)
    ax.hist(paths.times[step], bins=bins, range=(paths.times[0], paths.times[-1]),
            color=PALETTE["ember"] if color is None else color, alpha=0.85)
    if observation_lines:
        for t in paths.observation_times:
            ax.axvline(t, color=PALETTE["ink"], lw=0.6, alpha=0.25)
    ax.set(xlabel="Time", ylabel="Jumps")
    return ax


def plot_marginals(paths, times: Sequence[float], *, coordinate=0, reference=None, bins=40, axes=None,
                   color=None):
    """Histograms of the generated marginal at several times, optionally against reference samples.

    Args:
        paths: `jumpax.paths.GeneratedPaths` containing every entry of ``times`` on its grid.
        times: Times at which to compare the marginals.
        reference: Optional array ``[trajectories, len(times)]`` or ``[trajectories, len(times), coordinates]``.
        axes: Optional sequence of axes, one per time.
    """
    import matplotlib.pyplot as plt

    index = _coordinate(paths.dim, coordinate)
    times = np.atleast_1d(times)
    if axes is None:
        _, axes = plt.subplots(1, len(times), figsize=(3 * len(times), 2.8), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    if len(axes) != len(times):
        raise ValueError("provide one axis per requested time")
    generated = paths.at(times)[:, :, index]
    if reference is not None:
        reference = np.asarray(reference)
        reference = reference[..., index] if reference.ndim == 3 else reference
        if reference.shape[1] != len(times):
            raise ValueError("reference must have one column per requested time")
    for i, (ax, t) in enumerate(zip(axes, times)):
        data = [generated[:, i]] + ([] if reference is None else [reference[:, i]])
        edges = np.histogram_bin_edges(np.concatenate(data), bins=bins)
        ax.hist(generated[:, i], bins=edges, density=True, alpha=0.6,
                color=PALETTE["teal"] if color is None else color, label="Generated")
        if reference is not None:
            ax.hist(reference[:, i], bins=edges, density=True, histtype="step", lw=1.6,
                    color=PALETTE["violet"], label="Reference")
        ax.set(title=f"t = {t:g}", xlabel=paths.names[index])
    axes[0].set_ylabel("Density")
    return axes


def plot_history(history, *, ax=None, log=True):
    """Training (and validation) losses per epoch from a `jumpax.api.TrainingHistory`."""
    ax = _axis(ax)
    series = (("drift_loss", "Drift loss", PALETTE["teal"]), ("jump_loss", "Jump loss", PALETTE["ember"]),
              ("validation_loss", "Validation", PALETTE["violet"]))
    for name, label, color in series:
        values = np.asarray(getattr(history, name))
        if np.isfinite(values).any():
            ax.plot(history.epoch, values, label=label, color=color, lw=1.6,
                    ls="--" if name == "validation_loss" else "-")
    finite = np.concatenate([np.asarray(getattr(history, name), dtype=float) for name, _, _ in series])
    finite = finite[np.isfinite(finite)]
    if log and finite.size and finite.min() > 0:
        ax.set_yscale("log")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    return ax


__all__ = [
    "CYCLE",
    "PALETTE",
    "plot_fan",
    "plot_history",
    "plot_jump_times",
    "plot_marginals",
    "plot_observations",
    "plot_paths",
    "style",
    "use_style",
]
