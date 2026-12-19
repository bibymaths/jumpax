import numpy as np
import pytest
from jax import random

from jumpax import datasets

GRID = np.linspace(0.0, 2.0, 41)


def test_ornstein_uhlenbeck_moments():
    theta, mu, sigma, x0 = 1.5, 0.3, 0.6, 2.0
    paths = np.asarray(datasets.ornstein_uhlenbeck(random.key(0), 40000, GRID, theta=theta, mu=mu, sigma=sigma,
                                                   x0=x0))
    assert paths.shape == (40000, 41, 1)
    np.testing.assert_allclose(paths[:, 0, 0], x0)
    mean = mu + (x0 - mu) * np.exp(-theta * GRID)
    var = sigma**2 / (2 * theta) * (1 - np.exp(-2 * theta * GRID))
    np.testing.assert_allclose(paths[..., 0].mean(0), mean, atol=0.01)
    np.testing.assert_allclose(paths[..., 0].var(0), var, atol=0.01)
    stationary = np.asarray(datasets.ornstein_uhlenbeck(random.key(1), 40000, GRID, theta=[1.0, 4.0], sigma=1.0,
                                                        dim=2))
    np.testing.assert_allclose(stationary[:, -1].var(0), [0.5, 0.125], rtol=0.05)
    per_path = np.asarray(datasets.ornstein_uhlenbeck(random.key(2), 2, GRID, x0=[[1.0], [-1.0]]))
    np.testing.assert_allclose(per_path[:, 0, 0], [1.0, -1.0])


def test_merton_moments():
    drift, vol, rate, jm, js = 0.2, 0.3, 3.0, -0.4, 0.5
    paths = np.asarray(datasets.merton_jump_diffusion(random.key(0), 50000, GRID, drift=drift, volatility=vol,
                                                      jump_rate=rate, jump_mean=jm, jump_std=js, x0=1.0))
    terminal = paths[:, -1, 0] - 1.0
    np.testing.assert_allclose(terminal.mean(), (drift + rate * jm) * 2.0, atol=0.03)
    np.testing.assert_allclose(terminal.var(), (vol**2 + rate * (jm**2 + js**2)) * 2.0, rtol=0.04)
    no_jumps = np.asarray(datasets.merton_jump_diffusion(random.key(1), 3, GRID, volatility=0.0, jump_rate=0.0,
                                                         drift=1.0, dim=2))
    np.testing.assert_allclose(no_jumps[0, :, 1], GRID, atol=1e-12)


def test_geometric_brownian_motion_mean():
    paths = np.asarray(datasets.geometric_brownian_motion(random.key(0), 40000, GRID, mu=0.4, sigma=0.2, x0=2.0))
    assert np.all(paths > 0)
    np.testing.assert_allclose(paths[..., 0].mean(0), 2.0 * np.exp(0.4 * GRID), rtol=0.01)


def test_regime_switching_levels_and_frozen_regime():
    paths = np.asarray(datasets.regime_switching(random.key(0), 200, GRID, switch_rate=0.0, levels=(-2.0, 2.0),
                                                 theta=10.0, sigma=0.0))
    np.testing.assert_allclose(np.abs(paths), 2.0)
    assert np.all(paths == paths[:, :1])
    switching = np.asarray(datasets.regime_switching(random.key(1), 500, GRID, switch_rate=2.0, sigma=0.1,
                                                     levels=(-1.0, 0.0, 1.0), dim=2))
    assert switching.shape == (500, 41, 2)
    changes = np.abs(np.diff(switching, axis=1)) > 0.5
    assert changes.any()


def test_irregular_observations_respect_bounds():
    paths = np.asarray(datasets.ornstein_uhlenbeck(random.key(0), 50, GRID, x0=0.0, dim=2))
    observed = datasets.irregular_observations(random.key(4), GRID, paths, min_observations=3, max_observations=7)
    lengths = np.asarray(observed.lengths)
    assert lengths.min() >= 3 and lengths.max() <= 7 and len(set(lengths)) > 1
    for i, (t, x) in enumerate(observed.trajectories()):
        assert t[0] == GRID[0] and t[-1] == GRID[-1] and np.all(np.diff(t) > 0)
        index = np.searchsorted(GRID, t)
        np.testing.assert_allclose(x, paths[i, index])
    free = datasets.irregular_observations(random.key(5), GRID, paths[:, :, 0], min_observations=2,
                                           max_observations=2, keep_endpoints=False)
    assert free.dim == 1 and np.all(np.asarray(free.lengths) == 2)
    assert not all(t[0] == GRID[0] for t, _ in free.trajectories())


def test_regular_observations():
    paths = np.arange(2 * 41).reshape(2, 41, 1).astype(float)
    observed = datasets.regular_observations(GRID, paths, every=15)
    np.testing.assert_allclose(observed.times[0], GRID[[0, 15, 30, 40]])
    np.testing.assert_allclose(observed.values[1, :, 0], paths[1, [0, 15, 30, 40], 0])


@pytest.mark.parametrize("call, message", [
    (lambda: datasets.ornstein_uhlenbeck(random.key(0), 0, GRID), "positive"),
    (lambda: datasets.ornstein_uhlenbeck(random.key(0), 2, [0.0]), "strictly increasing"),
    (lambda: datasets.ornstein_uhlenbeck(random.key(0), 2, GRID, theta=-1.0), "theta must be positive"),
    (lambda: datasets.ornstein_uhlenbeck(random.key(0), 2, GRID, mu=[0.0, 1.0]), "scalar or a vector"),
    (lambda: datasets.ornstein_uhlenbeck(random.key(0), 2, GRID, x0=np.zeros((3, 1))), "x0 must have shape"),
    (lambda: datasets.merton_jump_diffusion(random.key(0), 2, GRID, jump_rate=-1.0), "nonnegative"),
    (lambda: datasets.merton_jump_diffusion(random.key(0), 2, GRID, x0=None), "x0 is required"),
    (lambda: datasets.geometric_brownian_motion(random.key(0), 2, GRID, x0=-1.0), "x0 must be positive"),
    (lambda: datasets.regime_switching(random.key(0), 2, GRID, levels=(1.0,)), "two levels"),
    (lambda: datasets.irregular_observations(random.key(0), GRID, np.zeros((2, 5, 1))), "matching times"),
    (lambda: datasets.irregular_observations(random.key(0), GRID, np.zeros((2, 41)), min_observations=1),
     "min_observations"),
    (lambda: datasets.regular_observations(GRID, np.zeros((2, 41)), every=0), "positive integer"),
])
def test_dataset_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()
