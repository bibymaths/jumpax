"""Weak convergence on complete non-unit bridges."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from scipy.stats import norm

from jumpax import Bridge, bridges, generators, sampling, validation


def test_superposition_weights_and_shared_forward_law():
    b = Bridge(1.0, 3.0, jnp.array([-0.4]), jnp.array([1.1]), 0.32, 0.85)
    t, x = 2.2, jnp.array([-0.9])
    diffusion_rhs = validation.diffusion_adjoint(t, x, b)
    jump_rhs = validation.jump_adjoint(t, x, b, *validation.signed_score_masses(t, b)[:2])
    density_dt = validation.density_time_derivative(t, x, b)
    for alpha in (0.0, 0.4, 1.0):
        actual = generators.reference(b, alpha)(t, x, None)
        np.testing.assert_allclose(actual.drift, alpha * bridges.diffusion_drift(t, x, b))
        np.testing.assert_allclose(actual.eta, np.sqrt(alpha) * b.eta)
        np.testing.assert_allclose(actual.rate, (1 - alpha) * bridges.jump_rate(t, x, b))
        np.testing.assert_allclose(
            alpha * diffusion_rhs + (1 - alpha) * jump_rhs, density_dt, atol=1e-12
        )


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
def test_bridge_marginal_refinement(alpha):
    b = Bridge(1.0, 3.0, jnp.array([-0.4]), jnp.array([1.1]), 0.32, 0.85)
    keys = random.split(random.key(799), 12000)
    times = jnp.linspace(b.t0, b.t1, 5)
    means, variances = jax.vmap(bridges.marginal, in_axes=(0, None))(times, b)
    generator = generators.reference(b, alpha)

    @jax.jit
    def simulate(grid):
        def draw(key):
            initial, simulation = random.split(key)
            path, bad_t, bad_rate = sampling._scan_interval(
                simulation, bridges.sample_marginal(initial, b.t0, b), grid, generator, None
            )
            return path.states[:: (grid.shape[0] - 1) // 4, 0], bad_t, bad_rate

        return jax.vmap(draw)(keys)

    errors = []
    for n in (8, 64):
        samples, bad_t, bad_rate = simulate(jnp.linspace(b.t0, b.t1, n + 1))
        sampling.raise_invalid(bad_t, bad_rate)
        standardized = (np.asarray(samples) - np.asarray(means[:, 0])) / np.sqrt(variances)
        empirical = (
            standardized.mean(0),
            (standardized**2).mean(0) - 1,
            (standardized[:, :, None] <= np.array([-1.0, 0.0, 1.0])).mean(0)
            - norm.cdf([-1.0, 0.0, 1.0]),
        )
        assert all(np.all(np.isfinite(result)) for result in empirical)
        errors.append([np.abs(result[1:]).max() for result in empirical])
        if n == 64:
            np.testing.assert_allclose(empirical[0], 0, atol=0.033)
            np.testing.assert_allclose(empirical[1], 0, atol=0.060)
            np.testing.assert_allclose(empirical[2], 0, atol=0.019)
    if alpha < 1:
        # Use CDF error, which is less noisy than the empirical second moment.
        assert errors[1][2] < 0.7 * errors[0][2]
    else:
        # Independently propagate Euler's exact Gaussian variance. This resolves
        # the expected small pure-diffusion bias below the Monte Carlo error.
        analytic = []
        for n in (8, 64):
            grid = np.linspace(b.t0, b.t1, n + 1)
            variance = b.rho**2
            delta = []
            for i, (left, right) in enumerate(zip(grid[:-1], grid[1:]), 1):
                s = (left - b.t0) / (b.t1 - b.t0)
                target = float(bridges.marginal(left, b)[1])
                amp = 1 - (right - left) * b.eta**2 * s / target
                variance = amp**2 * variance + (right - left) * b.eta**2
                if i % (n // 4) == 0:
                    delta.append(abs(variance - float(bridges.marginal(right, b)[1])))
            analytic.append(max(delta))
        assert analytic[1] < 0.2 * analytic[0]
