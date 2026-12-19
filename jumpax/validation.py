"""Independent reference operators and small-fixture diagnostics."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from scipy import integrate
from scipy.special import xlogy

from . import bridges


def density_time_derivative(t, x, bridge):
    return jax.grad(lambda time: jnp.exp(bridges.logpdf(time, x, bridge)))(t)


def diffusion_adjoint(t, x, bridge):
    def density(y):
        return jnp.exp(bridges.logpdf(t, y, bridge))

    flux_jacobian = jax.jacfwd(lambda y: density(y) * bridges.diffusion_drift(t, y, bridge))(x)
    return -jnp.trace(flux_jacobian) + 0.5 * bridge.eta**2 * jnp.trace(jax.hessian(density)(x))


def jump_adjoint(t, x, bridge, positive_mass, negative_mass):
    density = jnp.exp(bridges.logpdf(t, x, bridge))
    rate = bridges.jump_rate(t, x, bridge)
    incoming = bridges.destination_density(t, x, bridge, positive_mass) * negative_mass
    return incoming - density * rate


def forward_terms(t, x, bridge, positive_mass, negative_mass):
    density = lambda y: jnp.exp(bridges.logpdf(t, y, bridge))
    divergence = jax.jacfwd(lambda y: density(y) * bridges.diffusion_drift(t, y, bridge))(x)
    return (-jnp.trace(divergence), 0.5 * bridge.eta**2 * jnp.trace(jax.hessian(density)(x)),
            jump_adjoint(t, x, bridge, positive_mass, negative_mass))


def jump_forward_residual(t, x, bridge, positive_mass, negative_mass):
    return jump_adjoint(t, x, bridge, positive_mass, negative_mass) - density_time_derivative(t, x, bridge)


def aggregate_generator(f, t, x, endpoints, prior_weights, bridge, conditional):
    def term(endpoint, prior):
        candidate = bridge._replace(x1=endpoint)
        return jnp.log(prior) + bridges.logpdf(t, x, candidate), conditional(f, t, x, candidate)

    logweights, terms = jax.vmap(term)(endpoints, prior_weights)
    return jax.nn.softmax(logweights) @ terms


def weak_increment(f, x, h, drift, eta, rate, noise, destination):
    """One-step weak increment using independent standard normal and destination samples."""
    fx = f(x)
    diffusion = x + h * drift + jnp.sqrt(h) * eta * noise
    diff_expect = jnp.mean(jax.vmap(f)(diffusion) - fx)
    jump_expect = jnp.mean(jax.vmap(f)(destination) - fx)
    return ((1 - h * rate) * diff_expect + h * rate * jump_expect) / h


def finite_measure_kl(p, q, weights):
    p, q, weights = np.broadcast_arrays(p, q, weights)
    if np.any(p < 0) or np.any(q < 0) or np.any(weights < 0):
        raise ValueError("Measures and integration weights must be nonnegative")
    on_support = weights > 0
    if np.any((p > 0) & (q == 0) & on_support):
        return np.inf
    keep_p, keep_q, keep_w = p[on_support], q[on_support], weights[on_support]
    return float(np.sum(keep_w * (xlogy(keep_p, keep_p) - xlogy(keep_p, keep_q) - keep_p + keep_q)))


def covariance_gap(L, ref_cov):
    from scipy.linalg import solve_triangular

    whitened = solve_triangular(L, ref_cov, lower=True)
    whitened = solve_triangular(L, whitened.T, lower=True)
    return np.trace(whitened) - np.linalg.slogdet(whitened)[1] - whitened.shape[0]


def disintegrate_table(joint, axis):
    joint = np.asarray(joint)
    marginal = joint.sum(axis)
    mass = np.expand_dims(marginal, axis)
    conditional = np.divide(joint, mass, where=mass > 0, out=np.zeros_like(joint, dtype=float))
    return marginal, conditional


def joint_w2_bound(n, K, eps, initial_w2_sq):
    bound = initial_w2_sq
    for _ in range(n):
        bound = (1 + 2 * K**2) * bound + 2 * eps
    return bound


def _normal_density(z):
    return np.exp(-0.5 * np.dot(z, z)) / (2 * np.pi)**(z.size / 2)


def integrate_destination_1d(t, bridge):
    m, tau, a, b = map(np.asarray, bridges.score_coefficients(t, bridge))
    roots = sorted(np.roots([float(a), b[0], -float(a)])) if a != 0 else [0.]
    if a == 0 and b[0] == 0:
        return 0., 0., 1.

    def integrand(z):
        weight = max(0, a * (z**2 - 1) + b[0] * z) * _normal_density(np.array([z]))
        return weight * np.array([1., z, z**2])

    bounds = [-14., *(r for r in roots if abs(r) < 14), 14.]
    mass, first, second = sum(integrate.quad_vec(integrand, lo, hi, epsabs=1e-12)[0]
                              for lo, hi in zip(bounds[:-1], bounds[1:]))
    first /= mass
    return mass, m[0] + np.sqrt(tau) * first, tau * (second / mass - first**2)


def jump_2d_polar(t, bridge):
    m, tau, a, b = map(np.asarray, bridges.score_coefficients(t, bridge))
    norm = np.linalg.norm(b)
    if a == 0 and norm == 0:
        return 0., np.zeros(2), np.eye(2)

    def integrand(r):
        intercept, amplitude = a * (r**2 - 2), norm * r
        if intercept <= -amplitude:
            return np.zeros(4)
        theta = np.pi if intercept >= amplitude else np.arccos(-intercept / amplitude)
        sine = np.sin(theta)
        angle0 = 2 * (intercept * theta + amplitude * sine)
        angle1 = 2 * (intercept * sine + amplitude * (theta + sine * np.cos(theta)) / 2)
        angle2 = 2 * (intercept * (theta + sine * np.cos(theta)) / 2
                      + amplitude * (sine - sine**3 / 3))
        return r * np.exp(-r**2 / 2) / (2 * np.pi) * np.array(
            [angle0, r * angle1, r**2 * angle2, r**2 * (angle0 - angle2)]
        )

    boundaries = [0., 40.]
    if a != 0:
        root = 4 * abs(a) / (norm + math.hypot(norm, 2 * math.sqrt(2) * a))
        farther = norm / abs(a) + root
        boundaries[1:1] = sorted(r for r in {root, farther} if r < 40)
    mass, first, parallel, transverse = sum(
        integrate.quad_vec(integrand, lo, hi, epsabs=2e-11)[0]
        for lo, hi in zip(boundaries[:-1], boundaries[1:]) if lo < 40
    )
    first, transverse = first / mass, transverse / mass
    parallel = parallel / mass - first**2
    direction = b / norm if norm > 0 else np.zeros(2)
    cov = transverse * np.eye(2) + (parallel - transverse) * np.outer(direction, direction)
    return mass, m + np.sqrt(tau) * first * direction, tau * cov


def signed_score_masses(t, bridge):
    if bridge.x0.size == 1:
        integrate_mass = integrate_destination_1d
    elif bridge.x0.size == 2:
        integrate_mass = jump_2d_polar
    else:
        raise ValueError("Use the signed-score quadrature in one or two dimensions")
    if bridge.eta == 0:
        # Constant variance gives the linear tilt at every time.
        negative_bridge = bridge._replace(x0=bridge.x1, x1=bridge.x0)
        negative_time = t
    else:
        negative_bridge = bridge._replace(x0=bridge.x1, x1=bridge.x0)
        negative_time = bridge.t0 + bridge.t1 - t
    positive = integrate_mass(t, bridge)[0]
    negative = integrate_mass(negative_time, negative_bridge)[0]
    return positive, negative, positive - negative


def diffrax_bridge(key, times, bridge, *, dt, brownian_tol=1e-4):
    import diffrax

    initial_key, brownian_key = random.split(key)
    initial = bridges.sample_marginal(initial_key, bridge.t0, bridge)
    brownian = diffrax.VirtualBrownianTree(bridge.t0, bridge.t1, tol=brownian_tol,
                                          shape=jax.ShapeDtypeStruct(initial.shape, initial.dtype),
                                          key=brownian_key)
    terms = diffrax.MultiTerm(
        diffrax.ODETerm(lambda t, x, args: bridges.diffusion_drift(t, x, bridge)),
        diffrax.ControlTerm(lambda t, x, args: bridge.eta * jnp.eye(x.size, dtype=x.dtype), brownian),
    )
    return diffrax.diffeqsolve(terms, diffrax.Euler(), t0=bridge.t0, t1=bridge.t1, dt0=dt,
                               y0=initial, saveat=diffrax.SaveAt(ts=times),
                               max_steps=int(np.ceil((bridge.t1 - bridge.t0) / dt)) + 2).ys
