"""Independent checks for the equation-to-code traceability matrix."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import norm

from jumpax import (
    Bridge,
    bridges,
    generators,
    losses,
    models,
    moments,
    rollout,
    sampling,
    training,
    validation,
)


def _bridge(dim=1):
    return Bridge(1.0, 3.0, jnp.array([-0.4, 0.2])[:dim], jnp.array([1.1, -0.3])[:dim], 0.65, 0.7)


def test_gaussian_derivative_coefficients_and_time_shift():
    b = _bridge(2)
    t, x = 2.3, jnp.array([0.3, -0.4])
    span = b.t1 - b.t0
    s = (t - b.t0) / span
    m, tau, dm, dtau = bridges.coefficients(t, b)
    scalar = lambda time: bridges.marginal(time, b)
    ad_dm, ad_dtau = jax.jacfwd(scalar)(t)
    np.testing.assert_allclose(m, (1 - s) * b.x0 + s * b.x1)
    np.testing.assert_allclose(tau, b.rho**2 + b.eta**2 * (t - b.t0) * (b.t1 - t) / span)
    np.testing.assert_allclose(dm, ad_dm)
    np.testing.assert_allclose(dtau, ad_dtau)
    for actual, shifted in zip(
        (m, tau, dm, dtau), bridges.coefficients(t + 11, b._replace(t0=12.0, t1=14.0))
    ):
        np.testing.assert_allclose(actual, shifted)
    z = x - m
    density = np.prod(norm.pdf(x, m, np.sqrt(tau)))
    explicit = density * (-x.size * dtau / (2 * tau) + z @ dm / tau + (z @ z) * dtau / (2 * tau**2))
    np.testing.assert_allclose(explicit, validation.density_time_derivative(t, x, b))
    drift, diffusion, jump = validation.forward_terms(t, x, b, *validation.signed_score_masses(t, b)[:2])
    u = dm + (dtau - b.eta**2) * z / (2 * tau)
    np.testing.assert_allclose(drift, density * (u @ z / tau - x.size * (dtau - b.eta**2) / (2 * tau)))
    np.testing.assert_allclose(diffusion, 0.5 * b.eta**2 * density * ((z @ z) / tau**2 - x.size / tau))
    np.testing.assert_allclose(drift + diffusion, explicit)
    np.testing.assert_allclose(jump, explicit)


def test_forward_equation_conserves_mass_and_orients_jump_kernel():
    b = _bridge()
    t = 2.6
    mean, variance = bridges.marginal(t, b)
    center, variance = float(mean[0]), float(variance)
    _, _, a, raw_b = bridges.score_coefficients(t, b)
    a, linear = float(a), float(raw_b[0])
    limits = np.r_[-12.0, np.sort(np.roots([a, linear, -a])), 12.0]
    limits = sorted({float(np.clip(q, -12, 12)) for q in limits})

    def score(z):
        return a * (z * z - 1) + linear * z

    def integrate(function):
        return sum(quad(function, lo, hi, epsabs=5e-13)[0] for lo, hi in zip(limits[:-1], limits[1:]))

    mass = integrate(lambda z: max(score(z), 0) * norm.pdf(z))
    outgoing = integrate(lambda z: max(-score(z), 0) * norm.pdf(z))
    assert mass > 0
    np.testing.assert_allclose(mass, outgoing, atol=1e-12)
    assert abs(integrate(lambda z: score(z) * norm.pdf(z))) < 1e-12
    tau_rt = np.sqrt(variance)
    x = center + 0.8 * tau_rt
    p = lambda z: norm.pdf(z) / tau_rt
    q = lambda dst, src: max(-score(src), 0) * max(score(dst), 0) * p(dst) / mass
    flux = integrate(lambda z: norm.pdf(z) * q(0.8, z) - p(0.8) * q(z, 0.8) * tau_rt)
    assert abs(flux) > 0.02
    np.testing.assert_allclose(
        validation.jump_adjoint(t, jnp.array([x]), b, mass, outgoing), flux, atol=1e-12
    )
    np.testing.assert_allclose(integrate(lambda z: max(score(z), 0) * norm.pdf(z) / mass), 1)
    for z in [-1.0, 0.3, 2.0]:
        np.testing.assert_allclose(max(score(z), 0), score(z) + max(-score(z), 0), atol=2e-16)
    equal = b._replace(x1=b.x0)
    assert validation.jump_forward_residual(2.0, b.x0, equal, 0.0, 0.0) == 0


def test_mixture_aggregation_drift_and_rate_measure_minimizers():
    b = _bridge()
    x, t = jnp.array([0.4]), 1.7
    endpoints, prior = jnp.array([[-0.2], [1.3]]), jnp.array([0.28, 0.72])
    s = (t - b.t0) / (b.t1 - b.t0)
    tau = b.eta**2 * (b.t1 - b.t0) * s * (1 - s) + b.rho**2
    density = norm.pdf(float(x[0]), np.asarray((1 - s) * b.x0 + s * endpoints[:, 0]), np.sqrt(tau))
    posterior = prior * density / (prior @ density)
    targets = jnp.stack([bridges.diffusion_drift(t, x, b._replace(x1=end)) for end in endpoints])
    averaged = validation.aggregate_generator(
        lambda x: x[0], t, x, endpoints, prior, b, lambda f, t, x, q: bridges.diffusion_drift(t, x, q)[0]
    )
    np.testing.assert_allclose(averaged, (posterior @ targets)[0])
    error = lambda v: posterior @ jax.vmap(losses.drift_point, in_axes=(None, 0))(v, targets)
    np.testing.assert_allclose(jax.grad(error)(posterior @ targets), 0, atol=1e-15)

    rates = np.array([[0.3, 2.1, 0.6], [1.3, 0.4, 0.2]])
    weights = np.array([0.5, 2.0, 1.0])
    kernel_opt = posterior @ rates
    objective = lambda q: sum(
        float(w) * validation.finite_measure_kl(p, q, weights) for w, p in zip(posterior, rates)
    )
    for delta in np.eye(3) * 0.05:
        assert objective(kernel_opt + delta) > objective(kernel_opt)
        assert objective(kernel_opt - delta) > objective(kernel_opt)
    np.testing.assert_allclose(kernel_opt @ weights, posterior @ (rates @ weights))
    np.testing.assert_allclose(
        (kernel_opt * weights) / (kernel_opt @ weights),
        (posterior[:, None] * rates * weights).sum(0) / (posterior @ (rates @ weights)),
    )

    for t, expected_m in [(b.t0, b.x0), (b.t1, prior @ endpoints)]:
        means = (1 - (t - b.t0) / (b.t1 - b.t0)) * b.x0 + (t - b.t0) / (b.t1 - b.t0) * endpoints
        np.testing.assert_allclose(prior @ means, expected_m)
        expected_variance = b.rho**2 + np.sum(prior[:, None] * (means - expected_m) ** 2)

        def density_at(y):
            return float(prior @ norm.pdf(y, np.asarray(means[:, 0]), b.rho))

        np.testing.assert_allclose(
            quad(lambda y: (y - float(expected_m[0])) ** 2 * density_at(y), -12, 12)[0],
            expected_variance,
        )


@pytest.mark.parametrize("t", [1.35, 2.0, 2.7])
def test_jump_loss_differences_against_integrated_finite_measure_kl(t):
    b = _bridge()
    m, tau, a, linear = bridges.score_coefficients(t, b)
    m, tau, a, linear = map(float, (m[0], tau, a, linear[0]))
    score = lambda z: a * (z * z - 1) + linear * z
    source_z = next(z for z in [-1.0, -2.0, -3.0, 0.0, 1.0, 2.0] if score(z) < 0)
    ref_rate = float(bridges.jump_rate(t, jnp.array([m + np.sqrt(tau) * source_z]), b))
    roots = np.roots([a, linear, -a]) if a else [0.0]
    breaks = [-12, *sorted(r for r in roots if abs(r) < 12), 12]
    integrate = lambda fn: sum(
        quad(fn, lo, hi, epsabs=1e-11)[0] for lo, hi in zip(breaks[:-1], breaks[1:])
    )
    mass = integrate(lambda z: max(0, score(z)) * norm.pdf(z))
    _, mu, var = moments.jump_1d(t, b)
    results = []
    for rate, mean, scale in [(0.65, 0.3, 0.7), (1.4, 0.9, 1.2)]:

        def integrand(z):
            p = ref_rate * max(0, score(z)) * norm.pdf(z) / mass
            log_q = np.log(rate) + norm.logpdf(m + np.sqrt(tau) * z, mean, scale) + 0.5 * np.log(tau)
            return (p * (np.log(p) - log_q) - p if p > 0 else 0.0) + np.exp(log_q)

        kl = integrate(integrand)
        closed = losses.jump_gaussian(
            rate, jnp.array([mean]), jnp.array([[scale]]), ref_rate, mu[None], var[None, None]
        )
        results.append((kl, float(closed)))
    diff = np.subtract(*results)
    assert abs(diff[0]) > 1e-3
    np.testing.assert_allclose(diff[0], diff[1], atol=1e-9)


def test_cholesky_loss_against_dense_formula_and_factorized_sum():
    mean, ref_mean = jnp.array([0.2, 0.7]), jnp.array([1.1, -0.9])
    cov, ref_cov = np.array([[1.7, -0.4], [-0.4, 0.6]]), np.array([[0.72, 0.21], [0.21, 1.98]])
    inferred, rate = 0.9, 1.4
    L = np.linalg.cholesky(cov)
    delta = ref_mean - mean
    expected = inferred + 0.5 * rate * (
        np.linalg.slogdet(cov)[1]
        - 2 * np.log(inferred)
        + np.trace(np.linalg.solve(cov, ref_cov))
        + delta @ np.linalg.solve(cov, delta)
    )
    np.testing.assert_allclose(
        losses.jump_gaussian(inferred, mean, L, rate, ref_mean, ref_cov), expected
    )
    eig = np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, ref_cov).T))
    assert validation.covariance_gap(L, ref_cov) > 0
    np.testing.assert_allclose(validation.covariance_gap(L, ref_cov), np.sum(eig - np.log(eig) - 1))
    rate = jnp.array([1.4, 0.0])
    predicted = models.Gaussian(jnp.array([0.9, 0.2]), mean, jnp.array([0.7, 0.4]))
    actual = losses.factorized_jump(predicted, rate, ref_mean, np.diag(ref_cov))
    expected = sum(
        losses.jump_gaussian(
            predicted.rate[i],
            mean[i : i + 1],
            predicted.scale[i : i + 1, None],
            rate[i],
            ref_mean[i : i + 1],
            ref_cov[i : i + 1, i : i + 1],
        )
        for i in range(2)
    )
    np.testing.assert_allclose(actual, expected)

    def cross_dependency(t, x, ctx):
        return generators.Dynamics(
            jnp.zeros_like(x), 0.0, jnp.array([4.0, 4.0]), lambda key: x[::-1] + ctx.values[0]
        )

    ctx = rollout.Context(jnp.array([[1.0, 0.0]]), jnp.array([0.0]), 0.25, 0.0)
    for inputs, target in [([2.0, 5.0], [6.0, 2.0]), ([2.0, 9.0], [10.0, 2.0])]:
        np.testing.assert_array_equal(
            sampling.step_factorized(
                random.key(50), 0.0, jnp.array(inputs), 0.25, cross_dependency, ctx
            ).state,
            target,
        )


def test_batch_loss_gradient_direct_adam_and_history_no_future_leak():
    data = training.pad_observations(
        [([0.0, 0.2, 1.0], [[1.0, 2.0], [2.0, 4.0], [4.0, 6.0]]), ([0.0, 1.0], [[2.0, 3.0], [4.0, 7.0]])]
    )
    key = random.key(3)
    batch = training.sample_batch(key, data, eta=0.9, rho=0.15, memory=2)
    model = models.Model(random.key(41), 2, 2, "drift", width=5, depth=1)
    predictions = jax.vmap(model)(batch.t, batch.x, batch.ctx)
    targets = jax.vmap(bridges.diffusion_drift)(batch.t, batch.x, batch.bridge)
    np.testing.assert_allclose(
        losses.drift_batch(model, batch), np.square(predictions - targets).sum(1).mean()
    )
    changed = batch._replace(bridge=batch.bridge._replace(x1=batch.bridge.x1 + 8))
    np.testing.assert_array_equal(jax.vmap(model)(changed.t, changed.x, changed.ctx), predictions)
    assert not np.allclose(
        jax.vmap(bridges.diffusion_drift)(changed.t, changed.x, changed.bridge), targets
    )
    opt, state = training.initialise_adam(model, 0.002)
    grads = eqx.filter_grad(losses.drift_batch)(model, batch)
    weights = model.network.layers[0].weight
    update_weight = lambda w: eqx.tree_at(lambda m: m.network.layers[0].weight, model, w)
    plus = losses.drift_batch(update_weight(weights.at[0, 0].add(1e-5)), batch)
    minus = losses.drift_batch(update_weight(weights.at[0, 0].add(-1e-5)), batch)
    np.testing.assert_allclose(grads.network.layers[0].weight[0, 0], (plus - minus) / 2e-5, atol=1e-8)
    updates, direct_state = opt.update(grads, state, eqx.filter(model, eqx.is_inexact_array))
    computed, computed_state, _ = training.step(model, state, batch, opt)
    assert eqx.tree_equal(computed, eqx.apply_updates(model, updates), rtol=1e-13, atol=1e-13)
    assert eqx.tree_equal(computed_state, direct_state, rtol=1e-13, atol=1e-13)


def test_conditional_endpoint_and_joint_law():
    probabilities = jnp.array([0.18, 0.67])

    def kernel(t, x, ctx):
        # After the first interval, the earliest observation controls the final transition.
        p = jnp.where(t == 0.0, 0.3 + 0.2 * x[0], probabilities[ctx.values[0, 0].astype(int)])
        return generators.Dynamics(
            jnp.zeros_like(x),
            0.0,
            jnp.array(1.0),
            lambda key: random.bernoulli(key, p, (1,)).astype(x.dtype),
        )

    grid = jnp.array([[0.0, 1.0], [1.0, 2.0]])
    keys1, keys2 = random.split(random.key(34))
    keys = random.split(keys2, 12000)
    values = random.bernoulli(keys1, 0.4, (len(keys),)).astype(float)

    def draw(k, x):
        result, _, _ = rollout._glue(
            k, jnp.broadcast_to(x, (2, 1)), jnp.zeros(2), grid, kernel, rollout.identity
        )
        return result.endpoints[:, 0].astype(int)

    draws = jax.jit(jax.vmap(draw))(keys, values)
    codes = np.asarray(draws) @ np.array([4, 2, 1])
    expected_joint = np.zeros((2, 2, 2))
    for first in range(2):
        expected_joint[first] = np.array([0.6, 0.4])[first] * np.outer(
            [1 - (0.3 + 0.2 * first), 0.3 + 0.2 * first],
            [1 - probabilities[first], probabilities[first]],
        )
    np.testing.assert_allclose(
        np.bincount(codes, minlength=8).reshape(2, 2, 2) / len(keys), expected_joint, atol=0.012
    )
    for earliest, expected in enumerate(probabilities):
        fixed_last = (draws[:, 0] == earliest) & (draws[:, 1] == 1)
        np.testing.assert_allclose(draws[fixed_last, 2].mean(), expected, atol=0.035)


def test_wasserstein_full_joint_transport_and_smoothing_bound():
    weights = np.array([0.25, 0.75])
    initial = np.array([-1.0, 2.0])
    noise = 0.07
    initial_error = 0.13**2
    for n in (0, 1, 4):
        source = np.array([[start + k * 0.2 for k in range(n + 1)] for start in initial])
        approximation = source + 0.13 + np.arange(n + 1) * noise
        cost = cdist(source, approximation, metric="sqeuclidean").ravel()
        constraints = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
        transport = linprog(cost, A_eq=constraints, b_eq=np.tile(weights, 2), bounds=(0, None))
        assert transport.success
        # Kernel adds a fixed increment. Its Lipschitz constant on histories is one.
        bound = validation.joint_w2_bound(n, 1.0, noise**2, initial_error)
        expected = 3**n * initial_error + 2 * noise**2 * sum(3**k for k in range(n))
        np.testing.assert_allclose(bound, expected)
        assert transport.fun <= bound + 1e-14
        np.testing.assert_allclose(
            validation.joint_w2_bound(n, 0, noise**2, initial_error), initial_error + 2 * n * noise**2
        )
    rho = 0.37
    squared_cost = quad(lambda z: (rho * z) ** 2 * norm.pdf(z), -np.inf, np.inf)[0]
    np.testing.assert_allclose(3 * squared_cost, 3 * rho**2)
    joint = np.array([[0.2, 0.3], [0.4, 0.1]])
    for axis in (0, 1):
        marginal, conditionals = validation.disintegrate_table(joint, axis)
        np.testing.assert_allclose(conditionals * np.expand_dims(marginal, axis), joint)


def test_constant_affine_generator_pure_limits_and_complementary_moments():
    x, u = jnp.array([0.4, -0.8]), jnp.array([0.2, 0.7])
    target = jnp.array([1.2, -0.1])
    noise = jnp.sqrt(2) * jnp.concatenate((jnp.eye(2), -jnp.eye(2)))
    gradient = jnp.array([0.6, -0.4])
    affine = lambda x: gradient @ x + 0.3
    constant = lambda x: jnp.array(1.0)
    kernel = lambda f, t, x: 0.22 * (f(target) - f(x))
    np.testing.assert_allclose(generators.apply(constant, 1.0, x, u, jnp.eye(2), kernel), 0)
    expected = gradient @ u + kernel(affine, 1.0, x)
    for step in (0.01, 0.001):
        exact = validation.weak_increment(affine, x, step, u, 1.0, 0.22, noise, target[None])
        np.testing.assert_allclose(exact, expected - step * 0.22 * (gradient @ u), atol=1e-12)
    generator = lambda t, x, ctx: generators.Dynamics(
        jnp.zeros_like(x), 0.0, jnp.array(0.7), lambda key: target
    )
    path = sampling.simulate_interval(random.key(93), x, jnp.linspace(0.0, 2.0, 41), generator)
    np.testing.assert_array_equal(
        np.asarray(path.states[1:] - path.states[:-1])[~np.asarray(path.jumped)], 0
    )
    entire = moments.normal_full_moments()
    np.testing.assert_array_equal(entire, [1, 0, 1, 0, 3])
    # Signed odd moments in each tail need to survive the complementary sum.
    inside = moments.normal_interval_moments(-0.2, 1.5)
    tails = moments.normal_interval_moments(-np.inf, -0.2) + moments.normal_interval_moments(1.5, np.inf)
    np.testing.assert_allclose(inside + tails, entire, atol=1e-14)


def test_unstabilized_terminal_limit_and_fixed_grid_probability_refinement():
    b = Bridge(0.0, 1.0, jnp.array([0.0]), jnp.array([1.0]), 0.6, 0.0)
    for t in (0.0, 0.25, 0.75, 1.0):
        center, variance = bridges.marginal(t, b)
        np.testing.assert_allclose(center, t)
        np.testing.assert_allclose(variance, b.eta**2 * t * (1 - t))
    _key = random.key(98)
    np.testing.assert_array_equal(bridges.sample_marginal(_key, 1.0, b), b.x1)
    _, v1 = bridges.marginal(0.999, b)
    _, v2 = bridges.marginal(0.9999, b)
    assert 0 < v2 < 0.11 * v1

    def constant_rate(t, x, ctx):
        return generators.Dynamics(jnp.zeros_like(x), 0.0, jnp.array(9.0), lambda key: x + 1)

    with pytest.raises(sampling.InvalidJumpProbability, match="rate=9"):
        sampling.simulate_interval(_key, b.x0, jnp.linspace(0.0, 1.0, 6), constant_rate)
    valid = sampling.simulate_interval(_key, b.x0, jnp.linspace(0.0, 1.0, 11), constant_rate)
    np.testing.assert_allclose(np.diff(valid.states[:, 0]), valid.jumped)
