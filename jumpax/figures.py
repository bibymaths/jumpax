"""Plot simulated paths and benchmark observations without smoothing jumps."""

import numpy as np


def _draw_path(axis, times, states, jumped, **style):
    # Split the segments at each simulated jump, drawing a vertical line there.
    x, y = [times[0]], [states[0]]
    for t, before, after, jump in zip(times[1:], states[:-1], states[1:], jumped):
        if jump:
            x.append(t)
            y.append(before)
        x.append(t)
        y.append(after)
    axis.plot(x, y, **style)


def plot_bridge(path, bridge, *, coordinate=0, axis=None):
    import matplotlib.pyplot as plt

    from .bridges import marginal

    if axis is None:
        _, axis = plt.subplots()
    times = np.asarray(path.times)
    states = np.asarray(path.states)[:, coordinate]
    jumped = np.asarray(path.jumped)
    if jumped.ndim == 2:
        jumped = jumped[:, coordinate]
    mean, var = zip(*(marginal(t, bridge) for t in times))
    center, std = np.asarray(mean)[:, coordinate], np.sqrt(var)
    axis.fill_between(times, center - std, center + std, color="0.85", label="Bridge ±1 SD")
    axis.plot(times, center, color="0.4")
    _draw_path(axis, times, states, jumped, label="Simulated path")
    axis.set_xlabel("Time")
    return axis


def plot_black_scholes(times, paths, *, observed=None, jumped=None, bridge_times=None, coordinate=0, axis=None):
    import matplotlib.pyplot as plt

    if axis is None:
        _, axis = plt.subplots()
    paths = np.asarray(paths)[:, :, coordinate]
    if jumped is None:
        axis.plot(times, paths.T, alpha=0.45)
    else:
        jumped = np.asarray(jumped)
        if jumped.ndim == 3:
            jumped = jumped[:, :, coordinate]
        if jumped.shape != (len(paths), len(times) - 1):
            raise ValueError("Jump flags must align with the displayed integration steps")
        for path, flags in zip(paths, jumped):
            _draw_path(axis, times, path, flags, alpha=0.45)
    if observed is not None:
        for t, values, length in zip(*[np.asarray(term) for term in
                                       (observed.times, observed.values, observed.lengths)]):
            axis.scatter(t[:length], values[:length, coordinate], s=6)
    if bridge_times is not None:
        for boundary in bridge_times:
            axis.axvline(boundary, color="0.75", ls="--", lw=0.8)
    axis.set(xlabel="Time", ylabel=f"State coordinate {coordinate + 1}")
    return axis


def plot_moving_box(videos, frames=(0, 5, 10, 15, 20, 25, 29), *, labels=None):
    import matplotlib.pyplot as plt

    videos = np.asarray(videos)
    fig, axes = plt.subplots(len(videos), len(frames), squeeze=False)
    for i, row in enumerate(axes):
        for j, frame in enumerate(frames):
            row[j].imshow(videos[i, frame], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            row[j].set_xticks([])
            row[j].set_yticks([])
            if i == 0:
                row[j].set_title(str(frame))
        if labels is not None:
            row[0].set_ylabel(labels[i])
    return fig


def plot_bridge_fields(times, coordinate_grid, bridge, *, path=None):
    """Display a 1D conditional drift, jump intensity, and destination density."""
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    from . import bridges, moments

    times, coordinates = jnp.asarray(times), jnp.asarray(coordinate_grid)[:, None]
    if bridge.x0.shape != (1,):
        raise ValueError("Bridge fields require a one-dimensional reference bridge")

    def at_time(time):
        mass, _, _ = moments.jump_1d(time, bridge)
        drift = jax.vmap(bridges.diffusion_drift, in_axes=(None, 0, None))(time, coordinates, bridge)
        rate = jax.vmap(bridges.jump_rate, in_axes=(None, 0, None))(time, coordinates, bridge)
        destination = jax.vmap(bridges.destination_density, in_axes=(None, 0, None, None))(
            time, coordinates, bridge, mass
        )
        return drift[:, 0], rate, destination

    fields = jax.vmap(at_time)(times)
    fig, axes = plt.subplots(1, 3, sharey=True, layout="constrained")
    for axis, field, name in zip(axes, fields, ("Drift", "Jump rate", "Destination density")):
        color = axis.pcolormesh(times, coordinates[:, 0], field.T, shading="auto")
        fig.colorbar(color, ax=axis)
        axis.set(title=name, xlabel="Time")
        if path is not None:
            flags = np.asarray(path.jumped).reshape(-1)
            _draw_path(axis, path.times, np.asarray(path.states)[:, 0], flags, color="white")
    return fig
