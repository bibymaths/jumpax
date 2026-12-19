"""Argument validation and edge branches of the core numerical modules."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from jumpax import Bridge, figures, generators, models, rollout, sampling, training, validation
from jumpax.metrics import trajectory_mmd


def _context_drift(t, x, ctx):
    # Constant drift read from the oldest history slot; deterministic and exact under Euler.
    return generators.Dynamics(ctx.values[0], 0., jnp.array(0.), lambda key: x)


@pytest.mark.parametrize("max_step", [0.0, -0.1, np.nan, np.inf])
def test_integration_grid_rejects_invalid_steps(max_step):
    with pytest.raises(ValueError, match="max_step must be finite and positive"):
        rollout.integration_grid([0.0, 1.0], max_step)


@pytest.mark.parametrize("evaluation", [[-0.1, 0.5], [0.5, 1.2]])
def test_integration_grid_rejects_evaluation_outside_horizon(evaluation):
    with pytest.raises(ValueError, match="evaluation times must lie within the rollout horizon"):
        rollout.integration_grid([0.0, 1.0], 0.1, evaluation)


def test_glue_validates_memory_and_history():
    times = [0.0, 0.5, 1.0]
    with pytest.raises(ValueError, match="memory must be positive"):
        rollout.glue(random.key(0), [2.0], times, _context_drift, max_step=0.5, memory=0)
    bad = {
        "slots": ([[5.0], [3.0], [2.0]], [-2.0, -1.0, 0.0]),
        "time slots": ([[5.0], [2.0]], [0.0]),
        "state end": ([[5.0], [3.0]], [-1.0, 0.0]),
        "time end": ([[5.0], [2.0]], [-1.0, 0.1]),
    }
    for name, history in bad.items():
        message = "exactly memory slots" if "slots" in name else "end at the starting time and state"
        with pytest.raises(ValueError, match=message):
            rollout.glue(random.key(0), [2.0], times, _context_drift, max_step=0.5, memory=2, history=history)


def test_explicit_history_drives_the_first_interval():
    times = [0.0, 0.5, 1.0]
    history = ([[5.0], [2.0]], [-1.0, 0.0])
    result = rollout.glue(random.key(1), [2.0], times, _context_drift, max_step=0.25, memory=2, history=history)
    # First interval uses the supplied oldest slot (5); the second has shifted to x0 = 2.
    np.testing.assert_allclose(result.endpoints[:, 0], [2.0, 4.5, 5.5])
    default = rollout.glue(random.key(1), [2.0], times, _context_drift, max_step=0.25, memory=2)
    np.testing.assert_allclose(default.endpoints[:, 0], [2.0, 3.0, 4.0])
    endpoint = rollout.sample_endpoint(random.key(1), [2.0], times, _context_drift, max_step=0.25, memory=2,
                                       history=history)
    np.testing.assert_allclose(endpoint, [5.5])
    np.testing.assert_allclose(rollout.sample_grid(result, [0.25, 0.75])[:, 0], [3.25, 5.0])
    with pytest.raises(ValueError, match="evaluation times must be included in the integration grid"):
        rollout.sample_grid(result, [0.3])


def test_training_input_validation():
    with pytest.raises(ValueError, match="At least one trajectory is required"):
        training.pad_observations([])
    observations = training.pad_observations([([0.0, 1.0, 2.0], [[0.0], [1.0], [2.0]])])
    with pytest.raises(ValueError, match="nonnegative memory"):
        training.validate_observations(observations, -1)
    empty = training.Observations(jnp.zeros((0, 2, 1)), jnp.zeros((0, 2)), jnp.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="Expected trajectories"):
        training.validate_observations(empty, 1)
    training.validate_observations(observations, 2, full_memory=True)
    with pytest.raises(ValueError, match="no eligible complete-memory training interval"):
        training.validate_observations(observations, 3, full_memory=True)


def test_uniform_pairs_weights_each_interval_equally():
    n = 12000
    observations = training.Observations(jnp.broadcast_to(jnp.arange(3.)[None, :, None], (n, 3, 1)),
                                         jnp.broadcast_to(jnp.array([0., .2, 1.]), (n, 3)), jnp.full(n, 3))
    batch = training.sample_batch(random.key(5), observations, eta=1., rho=.03, memory=2, uniform_pairs=True)
    first = np.asarray(batch.bridge.t0 == 0)
    # Time-uniform sampling would pick the first pair 20% of the time.
    assert abs(first.mean() - 0.5) < 0.015
    t, t0, t1 = map(np.asarray, (batch.t, batch.bridge.t0, batch.bridge.t1))
    assert np.all((t >= t0) & (t <= t1))
    np.testing.assert_array_equal(t1[first], 0.2)
    np.testing.assert_array_equal(t1[~first], 1.0)
    full = training.sample_batch(random.key(6), observations, eta=1., rho=.03, memory=2, full_memory=True,
                                 uniform_pairs=True)
    np.testing.assert_array_equal(full.bridge.t0, 0.2)


def test_model_and_generator_argument_errors():
    with pytest.raises(ValueError, match="Full jump heads require dimension 1 or 2"):
        models.Model(random.key(0), 3, 1, "full", width=4, depth=1)
    with pytest.raises(ValueError, match="Full jump heads"):
        models.Model(random.key(0), 1, 1, "unknown", width=4, depth=1)
    with pytest.raises(ValueError, match="moving-box U-Net requires 16 x 16 images"):
        models.Model(random.key(0), 4, 1, "drift", width=4, spatial=True)
    jump = models.Model(random.key(1), 1, 1, "factorized", width=4, depth=1)
    drift = models.Model(random.key(2), 1, 1, "drift", width=4, depth=1)
    with pytest.raises(ValueError, match="Supply a model for each generator with nonzero weight"):
        models.generator(None, jump, 1.0, 0.5)
    with pytest.raises(ValueError, match="Supply a model"):
        models.generator(drift, None, 1.0, 0.5)
    assert callable(models.generator(None, jump, 1.0, 0.0))
    assert callable(models.generator(drift, None, 1.0, 1.0))
    for alpha in (-0.1, 1.1):
        with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
            generators.superpose(None, 1.0, None, alpha)


def test_metric_argument_errors():
    x = np.zeros((2, 3, 1))
    for floor in (-1e-4, np.nan, np.inf):
        with pytest.raises(ValueError, match="distance_floor must be finite and nonnegative"):
            trajectory_mmd(x, x, distance_floor=floor)
    for generated, truth, kwargs in ((x, np.zeros((2, 4, 1)), {}), (np.zeros(3), np.zeros(3), {}),
                                     (np.zeros((0, 3, 1)), x, {}), (x, x, {"block_size": 0})):
        with pytest.raises(ValueError, match="nonempty trajectory batches on the same time/feature grid"):
            trajectory_mmd(generated, truth, **kwargs)


def test_validation_degenerate_branches():
    with pytest.raises(ValueError, match="must be nonnegative"):
        validation.finite_measure_kl([1.0, -1.0], [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="must be nonnegative"):
        validation.finite_measure_kl([1.0], [1.0], [-1.0])
    # Equal endpoints at the midpoint: zero linear and quadratic score, hence no jumps.
    flat_1d = Bridge(0., 1., jnp.array([1.]), jnp.array([1.]), 0.5, 0.3)
    assert validation.integrate_destination_1d(0.5, flat_1d) == (0., 0., 1.)
    flat_2d = Bridge(0., 1., jnp.array([1., -2.]), jnp.array([1., -2.]), 0.5, 0.3)
    mass, mean, cov = validation.jump_2d_polar(0.5, flat_2d)
    assert mass == 0.
    np.testing.assert_array_equal(mean, np.zeros(2))
    np.testing.assert_array_equal(cov, np.eye(2))
    with pytest.raises(ValueError, match="one or two dimensions"):
        validation.signed_score_masses(0.5, Bridge(0., 1., jnp.zeros(3), jnp.ones(3), 0.5, 0.3))


def test_signed_score_masses_without_diffusion():
    # With eta = 0 the score is linear, b = (x1 - x0) / (duration * rho), and each mass is |b| E[z+].
    b = Bridge(0., 2., jnp.array([0.]), jnp.array([1.]), 0., 0.4)
    expected = 1 / (2 * 0.4) / np.sqrt(2 * np.pi)
    for t in (0.3, 1.0, 1.7):
        positive, negative, signed = validation.signed_score_masses(t, b)
        np.testing.assert_allclose([positive, negative, signed], [expected, expected, 0.], atol=1e-10)


def test_figure_branches():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.array([0.0, 0.5, 1.0])
    states = jnp.array([[0.0, 5.0], [0.2, 5.5], [1.2, 6.0]])
    # Coordinatewise jump flags: coordinate 1 jumps on the first step only.
    path = sampling.IntervalPath(times, states, np.array([[False, True], [True, False]]))
    b = Bridge(0.0, 1.0, jnp.array([0.0, 5.0]), jnp.array([1.0, 6.0]), 0.6, 0.4)
    _, axis = plt.subplots()
    assert figures.plot_bridge(path, b, coordinate=1, axis=axis) is axis
    np.testing.assert_allclose(axis.lines[-1].get_xdata(), [0.0, 0.5, 0.5, 1.0])
    np.testing.assert_allclose(axis.lines[-1].get_ydata(), [5.0, 5.0, 5.5, 6.0])

    paths = np.stack([states, states + 1])
    axis = figures.plot_black_scholes(times, paths, coordinate=1)
    assert len(axis.lines) == 2
    np.testing.assert_allclose(axis.lines[1].get_ydata(), [6.0, 6.5, 7.0])
    assert axis.get_ylabel() == "State coordinate 2"
    flags = np.stack([path.jumped, path.jumped])
    axis = figures.plot_black_scholes(times, paths, jumped=flags, coordinate=0)
    np.testing.assert_allclose(axis.lines[0].get_xdata(), [0.0, 0.5, 1.0, 1.0])
    with pytest.raises(ValueError, match="Jump flags must align with the displayed integration steps"):
        figures.plot_black_scholes(times, paths, jumped=np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="one-dimensional reference bridge"):
        figures.plot_bridge_fields(times, np.linspace(-1, 1, 5), b)
    plt.close("all")
