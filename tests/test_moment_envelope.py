"""Cross-check Appendix A in Cartesian coordinates and at disparate scales."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad_vec
from scipy.stats import norm

from jumpax import Bridge, moments, validation


def _cartesian(a, b):
    """Integrate x numerically and y using independent symmetric normal tail identities."""
    roots = np.roots([a, b, -2 * a]) if a else [0.0]
    splits = [-13, *sorted(root for root in roots if abs(root) < 13), 13]

    def integrand(x):
        constant = a * (x * x - 2) + b * x
        if a and constant / a < 0:
            cut = np.sqrt(-constant / a)
            increment = 2 * cut * norm.pdf(cut)
            tails = 2 * norm.sf(cut)
            raw = np.array([tails, tails + increment, 3 * (tails + increment) + cut**2 * increment])
            y0, y2, y4 = raw if a > 0 else np.array([1, 1, 3]) - raw
        elif constant >= 0 and a >= 0:
            y0, y2, y4 = 1, 1, 3
        else:
            y0, y2, y4 = 0, 0, 0
        z0 = a * y2 + constant * y0
        z2 = a * y4 + constant * y2
        return norm.pdf(x) * np.array([z0, x * z0, x * x * z0, z2])

    mass, first, xx, yy = sum(
        quad_vec(integrand, left, right, epsabs=1e-12)[0] for left, right in zip(splits[:-1], splits[1:])
    )
    mean = first / mass
    return mass, mean, np.array([xx / mass - mean**2, yy / mass])


def test_2d_cartesian_polar_and_scale_envelope():
    # Includes the series switch from both sides, purely radial/linear cases,
    # and extreme ratios between the score's linear and quadratic terms.
    ratios = np.array(
        [-0.6, -0.062501, -0.062499, -0.00001, -1e-10, 0, 1e-10, 0.00001, 0.062499, 0.062501, 0.6]
    )
    cases = [(a, 1.0) for a in ratios] + [(-1.0, 0.0), (1.0, 0.0), (-1.0, 1e-10), (1.0, 1e-10)]
    expected = [_cartesian(a, b) for a, b in cases]
    direction = np.array([0.6, -0.8])
    rotation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    evaluate = jax.jit(jax.vmap(moments.standardized_2d))
    coeffs = np.array(cases)
    for scale in (1e-140, 1e-20, 1.0, 1e20, 1e140):
        mass, mean, cov = evaluate(
            jnp.asarray(scale * coeffs[:, 0]), jnp.asarray(scale * coeffs[:, 1, None] * direction)
        )
        np.testing.assert_allclose(mass / scale, [x[0] for x in expected], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(
            mean, np.array([x[1] for x in expected])[:, None] * direction, rtol=1e-8, atol=1e-10
        )
        np.testing.assert_allclose(
            cov, [rotation @ np.diag(x[2]) @ rotation.T for x in expected], rtol=1e-8, atol=1e-10
        )
    # Check the polar oracle against Cartesian integration in physical units.
    physical = Bridge(0.0, 2.0, jnp.array([0.0, 0.1]), jnp.array([1.0, -0.4]), 0.6, 0.3)
    from jumpax.bridges import score_coefficients

    for t in [0.3, 1.0, 1.8]:
        center, var, a, b = score_coefficients(t, physical)
        length = np.linalg.norm(b)
        axis = np.asarray(b) / length
        rot = np.column_stack((axis, [-axis[1], axis[0]]))
        mass, mean, cov = _cartesian(float(a), length)
        received = validation.jump_2d_polar(t, physical)
        wanted = (mass, center + np.sqrt(var) * mean * axis, var * rot @ np.diag(cov) @ rot.T)
        for actual, target in zip(received, wanted):
            np.testing.assert_allclose(actual, target, rtol=1e-8, atol=1e-10)


def test_polar_angular_formula_and_tiny_physical_variance():
    from scipy.integrate import quad

    for a, b, r in [(1.0, 0.8, 1.5), (-1.0, 0.8, 1.5), (1.0, 0.02, 2.0), (-1.0, 0.02, 2.0)]:
        offset, amplitude = a * (r * r - 2), b * r
        theta = np.arccos(np.clip(-offset / amplitude, -1, 1))
        sine, cosine = np.sin(theta), np.cos(theta)
        terms = [
            2 * (offset * theta + amplitude * sine),
            2 * (offset * sine + amplitude * (theta + sine * cosine) / 2),
            2 * (offset * (theta + sine * cosine) / 2 + amplitude * (sine - sine**3 / 3)),
        ]
        for power, expected in enumerate(terms):
            actual = quad(
                lambda phi: np.cos(phi) ** power * max(0, offset + amplitude * np.cos(phi)),
                -np.pi,
                np.pi,
                points=[-theta, theta],
                epsabs=1e-12,
            )[0]
            np.testing.assert_allclose(actual, expected, atol=1e-12)
    # Zero midpoint velocity and variance variation has the stated identity fallback.
    small = Bridge(0.0, 2.0, jnp.zeros(2), jnp.zeros(2), 0.12, 1e-9)
    expected_mass, _, standard_cov = _cartesian(1.0, 0.0)
    mass, mean, cov = moments.jump_2d(0.0, small)
    np.testing.assert_allclose(mean, 0.0, atol=1e-17)
    np.testing.assert_allclose(cov / small.rho**2, np.diag(standard_cov))
    np.testing.assert_allclose(mass, expected_mass * small.eta**2 / (2 * small.rho**2))
