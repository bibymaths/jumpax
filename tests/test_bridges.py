import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from scipy.integrate import quad

from jumpax import Bridge, bridges, generators, moments, sampling, validation

_moments_1d = jax.jit(moments.standardized_1d)
_moments_2d = jax.jit(moments.standardized_2d)
_bridge_moments_1d = jax.jit(moments.jump_1d)
_bridge_moments_2d = jax.jit(moments.jump_2d)


def bridge(dim=2, rho=0.2):
    return Bridge(2., 5., jnp.array([0.2, -0.5])[:dim], jnp.array([0.8, 1.3])[:dim], 0.7, rho)


@pytest.mark.parametrize("time", [2., 2.3, 3.5, 4.6, 5.])
def test_physical_time_and_forward_identities(time):
    b = bridge()
    x = jnp.array([0.34, 0.19])
    time = jnp.array(time)
    score = jax.grad(bridges.logpdf)(time, x, b)
    np.testing.assert_allclose(score, bridges.time_score(time, x, b), atol=1e-12)
    target = validation.density_time_derivative(time, x, b)
    np.testing.assert_allclose(validation.diffusion_adjoint(time, x, b), target, atol=1e-12)
    positive, negative, signed = validation.signed_score_masses(time, b)
    np.testing.assert_allclose(signed, 0, atol=2e-10)
    np.testing.assert_allclose(validation.jump_adjoint(time, x, b, positive, negative), target, atol=1e-10)


def test_endpoints_and_brownian_drift():
    b = bridge()
    np.testing.assert_allclose(bridges.marginal(b.t0, b)[0], b.x0)
    np.testing.assert_allclose(bridges.marginal(b.t1, b)[0], b.x1)
    np.testing.assert_allclose([bridges.marginal(t, b)[1] for t in [b.t0, b.t1]], b.rho**2)
    b = bridge(rho=0.)
    x = jnp.array([1., 2.])
    np.testing.assert_allclose(bridges.diffusion_drift(4.5, x, b), bridges.brownian_bridge_drift(4.5, x, b))


@pytest.mark.parametrize("a, expected", [
    (0.4, [0.428736332045, 1.538663745653, 0.454701418935]),
    (-0.4, [0.428736332045, 0.793772125199, 0.326164657699]),
    (0., [1 / np.sqrt(2 * np.pi), np.sqrt(np.pi / 2), 2 - np.pi / 2]),
])
def test_1d_fixtures(a, expected):
    np.testing.assert_allclose(_moments_1d(jnp.array(a), jnp.array(1.)), expected, atol=1e-10)
    np.testing.assert_allclose(_moments_1d(jnp.array(a), jnp.array(-1.)),
                               np.array(expected) * [1, -1, 1], atol=1e-10)


@pytest.mark.parametrize("a, expected", [
    (0.4, [0.486138227721, 1.328749778623, 0.785761833495, 2.062999822899]),
    (-0.4, [0.486138227721, 0.728278331855, 0.375325990652, 0.417377334516]),
    (0., [1 / np.sqrt(2 * np.pi), np.sqrt(np.pi / 2), 2 - np.pi / 2, 1.]),
])
def test_2d_fixtures_and_rotation(a, expected):
    rotation = jnp.array([[.6, -.8], [.8, .6]])
    mass, mean, cov = _moments_2d(jnp.array(a), rotation[:, 0])
    np.testing.assert_allclose(mass, expected[0], atol=1e-10)
    np.testing.assert_allclose(mean, expected[1] * rotation[:, 0], atol=1e-10)
    np.testing.assert_allclose(cov, rotation @ np.diag(expected[2:]) @ rotation.T, atol=1e-10)


@pytest.mark.parametrize("time", [2.002, 3.45, 3.49999, 3.5, 3.50001, 3.55, 4.997])
def test_production_moments_match_quadrature(time):
    b = bridge()
    actual = _bridge_moments_2d(time, b)
    expected = validation.jump_2d_polar(time, b)
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right, rtol=1e-8, atol=1e-10)
    b = bridge(1)
    np.testing.assert_allclose(_bridge_moments_1d(time, b), validation.integrate_destination_1d(time, b),
                               rtol=1e-8, atol=1e-10)


def test_zero_rate_fallback_and_rejection_sampler():
    b = bridge()._replace(x1=bridge().x0)
    mass, mean, cov = moments.jump_2d(3.5, b)
    assert mass == 0
    np.testing.assert_array_equal(mean, 0)
    np.testing.assert_array_equal(cov, np.eye(2))
    b = bridge()
    t = 3.5
    draws = jax.jit(jax.vmap(bridges.sample_destination, in_axes=(0, None, None)))(
        random.split(random.key(17), 10000), t, b
    )
    assert bool(jnp.all(jax.vmap(bridges.time_score, in_axes=(None, 0, None))(t, draws, b) >= 0))
    _, mean, covariance = moments.jump_2d(t, b)
    np.testing.assert_allclose(np.asarray(draws).mean(0), mean, atol=.02)
    np.testing.assert_allclose(np.cov(np.asarray(draws).T), covariance, atol=.02)


@pytest.mark.parametrize("lo,hi", [(-np.inf, -5.), (4., 4.00001), (-2., 3.), (-np.inf, np.inf)])
def test_normal_interval_recurrence(lo, hi):
    expected = [quad(lambda x: x**k * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), lo, hi,
                     epsabs=1e-17)[0] for k in range(5)]
    np.testing.assert_allclose(moments.normal_interval_moments(lo, hi), expected, rtol=2e-8, atol=1e-13)


def test_diffrax_pure_diffusion():
    pytest.importorskip("diffrax")
    times = jnp.linspace(2., 5., 4)
    b = bridge(1)
    draws = jax.jit(jax.vmap(lambda key: validation.diffrax_bridge(key, times, b, dt=0.015)))(
        random.split(random.key(3), 3072)
    )
    mean, variance = jax.vmap(bridges.marginal, in_axes=(0, None))(times, b)
    np.testing.assert_allclose(draws.mean(0), mean, atol=.04)
    np.testing.assert_allclose(draws[:, :, 0].var(0), variance, atol=.035)

    # Compare the production Euler sampler with an independent Diffrax solver
    # on the same bridge and evaluation grid.
    generator = generators.reference(b)
    grid = jnp.linspace(2., 5., 202)

    def simulate(key):
        initial, dynamics = random.split(key)
        x0 = bridges.sample_marginal(initial, b.t0, b)
        path, _, _ = sampling._scan_interval(dynamics, x0, grid, generator, None)
        return path.states[jnp.array([0, 67, 134, 201]), 0]

    euler_paths = jax.jit(jax.vmap(simulate))(random.split(random.key(33), 3072))
    np.testing.assert_allclose(draws[:, :, 0].mean(0), euler_paths.mean(0), atol=.045)
    np.testing.assert_allclose(draws[:, :, 0].var(0), euler_paths.var(0), atol=.045)


def test_float32_against_float64_across_midpoint_branches():
    def run(dtype):
        a = jnp.array([-.063, -.062, -.001, 0., .001, .062, .063], dtype=dtype)
        one = jnp.array(1., dtype=dtype)
        direction = jnp.array([1., 0.], dtype=dtype)
        out1 = jax.jit(jax.vmap(lambda a: moments.standardized_1d(a, one)))(a)
        out2 = jax.jit(jax.vmap(lambda a: moments.standardized_2d(a, direction)))(a)
        return (*out1, *out2)

    for single, double in zip(run(jnp.float32), run(jnp.float64)):
        np.testing.assert_allclose(single, double, rtol=5e-4, atol=3e-5)
