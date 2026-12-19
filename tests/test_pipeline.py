from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from scipy.optimize import linprog

from jumpax import generators, losses, models, rollout, sampling, training, validation
from jumpax.benchmarks import black_scholes, moving_box, protocol
from jumpax.metrics import trajectory_mmd


def test_generator_operator_and_weak_increment():
    x = jnp.array([0.4, -0.8])
    u = jnp.array([0.2, 0.7])
    matrix = jnp.array([[2., 1.], [1., 3.]])
    sigma = 1.4
    rate = 0.3
    y = jnp.array([1.5, -1.])
    f = lambda x: x @ matrix @ x
    expected = 2 * x @ matrix @ u + sigma**2 * jnp.trace(matrix) + rate * (f(y) - f(x))
    actual = generators.apply(f, 0., x, u, sigma * jnp.eye(2), lambda f, t, x: rate * (f(y) - f(x)))
    np.testing.assert_allclose(actual, expected)
    noise = jnp.sqrt(2) * jnp.concatenate((jnp.eye(2), -jnp.eye(2)))
    for h in (1e-3, 1e-5):
        err = validation.weak_increment(f, x, h, u, sigma, rate, noise, y[None]) - expected
        assert abs(err) < 10 * h


def test_finite_measure_kl_and_gaussian_optimum():
    pred = jnp.array([3., 5.])
    assert validation.finite_measure_kl([0, 0], pred, [1, 1]) == 8
    assert validation.finite_measure_kl([1, 0], [0, 1], [1, 1]) == np.inf
    assert validation.finite_measure_kl(pred, pred, [1, 1]) == 0
    ref_mean, ref_cov = jnp.array([.4, 2.]), jnp.array([[2., .3], [.3, 1.]])
    scale = jnp.linalg.cholesky(ref_cov)
    grad = jax.grad(losses.jump_gaussian, (0, 1, 2))(2., ref_mean, scale, 2., ref_mean, ref_cov)
    np.testing.assert_allclose(grad[0], 0, atol=1e-12)
    np.testing.assert_allclose(grad[1], 0, atol=1e-12)
    np.testing.assert_allclose(jnp.tril(grad[2]), 0, atol=1e-12)
    assert losses.jump_gaussian(1., ref_mean, scale, 0., jnp.full(2, jnp.nan), ref_cov) == 1
    np.testing.assert_allclose(validation.covariance_gap(scale, ref_cov), 0, atol=1e-12)


def test_algorithm_1_against_shared_draws_and_invalid_rate():
    t, h = .2, .25
    x, drift, y = jnp.array([2., 5.]), jnp.array([.3, 1.5]), jnp.array([8., 11.])
    key = random.key(872)

    def generator(t, x, ctx):
        return generators.Dynamics(drift, 1.5, jnp.array([0., 4.]), lambda key: y)

    result = sampling.step(key, t, x, h, generator)
    _, _, dk = random.split(key, 3)
    diffused = x + h * drift + h**.5 * 1.5 * random.normal(dk, x.shape, dtype=x.dtype)
    np.testing.assert_array_equal(result.jumped, [False, True])
    np.testing.assert_allclose(result.state, [diffused[0], y[1]])
    for rate in [4.01, -1., np.inf, -np.inf, np.nan]:
        def bad(t, x, ctx):
            return generators.Dynamics(drift, 0., jnp.array(rate), lambda key: y)
        with pytest.raises(sampling.InvalidJumpProbability, match=r"Invalid h \* rate at t=0.2"):
            sampling.simulate_interval(key, x, jnp.array([t, t + h, t + 2 * h]), bad)


def test_constant_jump_rate_distribution():
    def generator(t, x, ctx):
        return generators.Dynamics(jnp.zeros_like(x), 0., jnp.array(1.), lambda key: x + 1)

    path = jax.jit(jax.vmap(lambda key: sampling.step(key, 0., jnp.zeros(1), 0.2, generator)))(
        random.split(random.key(4), 12000)
    )
    assert abs(float(path.jumped.mean()) - 0.2) < 0.013


def test_algorithm_2_freezes_and_updates_memory():
    def generator(t, x, ctx):
        return generators.Dynamics(ctx.values[0], 0., jnp.array(0.), lambda key: x)

    times = np.array([0., 0.3, 0.8, 1.])
    result = rollout.glue(random.key(5), [2.], times, generator, max_step=.13, memory=2,
                          evaluation_times=[0., 0.13, 0.3, 0.8, 1.])
    expected = [2., 2.6, 3.6, 4.12]
    np.testing.assert_allclose(result.endpoints[:, 0], expected)
    np.testing.assert_allclose(rollout.sample_grid(result, times)[:, 0], expected)
    rounded = rollout.glue(random.key(5), [2.], times, generator, max_step=.13, memory=2, feedback=jnp.round)
    np.testing.assert_allclose(rollout.sample_grid(rounded, times), rounded.endpoints)
    assert not np.array_equal(rounded.raw_endpoints, rounded.endpoints[1:])
    for count in black_scholes.COUNTS:
        grid = rollout.integration_grid(black_scholes.bridge_times(count), .001, np.linspace(0., 1., 101))
        assert np.count_nonzero(np.diff(grid)) == 1000


def test_irregular_sampling_and_adam_step():
    n = 12000
    observations = training.Observations(jnp.broadcast_to(jnp.arange(3.)[None, :, None], (n, 3, 1)),
                                        jnp.broadcast_to(jnp.array([0., .2, 1.]), (n, 3)),
                                        jnp.full(n, 3))
    batch = training.sample_batch(random.key(5), observations, eta=1., rho=.03, memory=2)
    assert abs(float((batch.bridge.t0 == 0).mean()) - .2) < .013
    np.testing.assert_array_equal(batch.ctx.values[:, -1], batch.bridge.x0)
    batch = jax.tree.map(lambda x: x[:8], batch)
    for mode in ("drift", "full", "factorized"):
        model = models.Model(random.key(6), 1, 2, mode, width=8, depth=2)
        optimizer, opt_state = training.initialise_adam(model, 1e-4)
        updated, _, loss = training.step(model, opt_state, batch, optimizer)
        assert np.isfinite(loss)
        assert not eqx.tree_equal(updated, model)


def test_disintegration_and_joint_bound():
    joint = np.array([[.2, .3], [.4, .1]])
    marginal, conditional = validation.disintegrate_table(joint, axis=1)
    np.testing.assert_allclose(conditional.sum(1), 1)
    np.testing.assert_allclose(marginal[:, None] * conditional, joint)
    assert validation.joint_w2_bound(1, 1., .01, .04) == pytest.approx(.14)
    # Transport between point-supported (0, 0) and (0.2, 0.2) trajectories.
    cost = linprog([.08], A_eq=[[1.]], b_eq=[1.], bounds=(0, None))
    assert cost.success and 0 < cost.fun <= validation.joint_w2_bound(1, 1., .01, .04)


def test_benchmark_fixtures():
    paths = black_scholes.generate(random.key(7), 8, 2)
    assert paths.shape == (8, 101, 2)
    observed = black_scholes.subsample(random.key(8), paths, 26)
    np.testing.assert_array_equal(observed.values[:, [0, -1]], paths[:, [0, -1]])
    assert np.all(np.diff(observed.times) > 0)
    assert trajectory_mmd(paths, paths) == 0
    assert trajectory_mmd([[0.]], [[3.]]) == 3
    videos = moving_box.generate(random.key(9), 32)
    assert videos.shape == (32, 30, 16, 16)
    assert moving_box.valid_box_fraction(videos) == 1
    motion = np.diff(moving_box.positions(videos), axis=1)
    np.testing.assert_array_equal(abs(motion[..., 0]), 1)
    assert set(np.unique(abs(motion[..., 1]))) == {0, 3}


@pytest.mark.parametrize("dataset, dim, observations, method", [
    ("black-scholes", 2, 26, "jump"),
    ("black-scholes", 1, 11, "tfm"),
    ("black-scholes", 1, 11, "sde-matching"),
    ("moving-box", 256, 20, "superposition"),
])
def test_end_to_end_benchmark_smoke(dataset, dim, observations, method):
    first = protocol.configurations(dataset, dim, observations, method)[0]
    config = replace(first, epochs=1, batch_size=2, width=4, max_step=.02)
    split = protocol.make_splits(config, 4, (2, 2, 2))
    checkpoint = protocol.fit(config, split, 7)
    score = protocol.evaluate(checkpoint, config, random.key(8), split.test_full)
    assert checkpoint.epoch == 1
    assert np.isfinite(score["mmd"])
    if dataset == "moving-box":
        assert 0 <= score["valid_box_fraction"] <= 1
