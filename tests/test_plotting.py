import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from jumpax import api, plotting
from jumpax.paths import GeneratedPaths
from jumpax.training import Observations


@pytest.fixture
def paths():
    rng = np.random.default_rng(0)
    times = np.linspace(0, 1, 21)
    values = np.cumsum(rng.normal(size=(12, 21, 2)), axis=1)
    jumped = np.zeros_like(values, dtype=bool)
    jumped[:, 7, 0] = True
    jumped[:3, 15, 1] = True
    return GeneratedPaths(times, values, jumped, [0.0, 0.5, 1.0], coordinates=("a", "b"))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_style_and_palette():
    rc = plotting.style()
    assert rc["axes.prop_cycle"].by_key()["color"][0] == plotting.PALETTE["teal"]
    with plotting.use_style():
        assert not plt.rcParams["axes.spines.top"]
    assert plt.rcParams["axes.spines.top"]


def test_plot_paths_breaks_lines_at_jumps(paths):
    ax = plotting.plot_paths(paths, max_samples=2, label="model")
    # Two samples, each with one jump: two continuous pieces plus one dashed connector.
    assert len(ax.lines) == 6
    dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert len(dashed) == 2 and dashed[0].get_color() == plotting.PALETTE["ember"]
    assert ax.get_ylabel() == "a"
    assert [line.get_label() for line in ax.lines].count("model") == 1
    plain = plotting.plot_paths(paths, coordinate=-1, max_samples=None, jump_color=False)
    assert len(plain.lines) == 12 and plain.get_ylabel() == "b"
    with pytest.raises(ValueError, match="outside a 2-dimensional"):
        plotting.plot_paths(paths, coordinate=2)


def test_plot_fan_with_reference(paths):
    ax = plotting.plot_fan(paths, reference=(paths.times, paths.values[:, :, 0]))
    assert len(ax.collections) == 2 and len(ax.lines) == 4
    other = plotting.plot_fan(paths, coordinate=1, reference=paths, median=False, bands=((0.1, 0.9),))
    assert len(other.collections) == 1 and len(other.lines) == 3
    labels = [line.get_label() for line in ax.lines]
    assert "Reference median" in labels and "Generated median" in labels


def test_plot_observations_jump_times_marginals_history(paths):
    observed = Observations.from_arrays([[0.0, 0.4, 1.0], [0.0, 0.7, 1.0]], np.ones((2, 3, 1)), lengths=[3, 2])
    ax = plotting.plot_observations(observed, max_trajectories=1)
    assert len(ax.collections) == 1 and len(ax.lines) == 1
    bare = plotting.plot_observations(observed, connect=False, color="red", marker="x")
    assert len(bare.collections) == 2 and not bare.lines

    hist = plotting.plot_jump_times(paths, bins=4)
    assert sum(patch.get_height() for patch in hist.patches) == 12 + 3
    only = plotting.plot_jump_times(paths, coordinate=1, observation_lines=False)
    assert sum(patch.get_height() for patch in only.patches) == 3 and not only.lines

    axes = plotting.plot_marginals(paths, [0.5, 1.0], reference=paths.at([0.5, 1.0]))
    assert len(axes) == 2 and axes[0].get_title() == "t = 0.5"
    _, row = plt.subplots(1, 1)
    plotting.plot_marginals(paths, 1.0, axes=[row], coordinate=1, reference=paths.at([1.0])[:, :, 1])
    with pytest.raises(ValueError, match="one axis per"):
        plotting.plot_marginals(paths, [0.5, 1.0], axes=[row])
    with pytest.raises(ValueError, match="one column per"):
        plotting.plot_marginals(paths, [0.5, 1.0], reference=np.zeros((3, 1)))

    epochs = np.arange(1, 4)
    history = api.TrainingHistory(epochs, np.array([3.0, 2.0, 1.0]), np.full(3, np.nan), np.array([4.0, 3.0, 3.5]))
    ax = plotting.plot_history(history)
    assert ax.get_yscale() == "log" and len(ax.lines) == 2
    negative = api.TrainingHistory(epochs, np.array([-1.0, -2.0, -3.0]), np.full(3, np.nan), np.full(3, np.nan))
    assert plotting.plot_history(negative).get_yscale() == "linear"
