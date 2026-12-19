"""Jump destination moments from Gaussian truncation (Theorem 3.6, Appendix A)."""

from fractions import Fraction
from math import comb, factorial, pi, sqrt

import jax.numpy as jnp
from jax import lax, vmap
from jax.scipy.special import gammainc, gammaincc, gammaln, ndtr, xlogy

from .bridges import score_coefficients


def normal_full_moments(order=4):
    values = [1., 0.]
    for k in range(2, order + 1):
        values.append((k - 1) * values[k - 2])
    return jnp.array(values[:order + 1])


def _density(x):
    return jnp.exp(-0.5 * x**2) / jnp.sqrt(2 * jnp.pi)


def normal_interval_moments(lo, hi, order=4):
    """Normalized Gaussian raw moments over an interval, including infinite endpoints."""
    dtype = jnp.result_type(lo, hi, 0.)
    lo, hi = jnp.asarray(lo, dtype=dtype), jnp.asarray(hi, dtype=dtype)
    mass = jnp.where(lo >= 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    density_lo, density_hi = _density(lo), _density(hi)
    safe_lo = jnp.where(jnp.isfinite(lo), lo, 0)
    safe_hi = jnp.where(jnp.isfinite(hi), hi, 0)
    values = [mass, density_lo - density_hi]
    for k in range(2, order + 1):
        values.append((k - 1) * values[k - 2] + safe_lo**(k - 1) * density_lo
                      - safe_hi**(k - 1) * density_hi)
    return jnp.stack(values[:order + 1])


def _linear_moments(norm):
    pi_value = jnp.asarray(jnp.pi, dtype=norm.dtype)
    return norm / jnp.sqrt(2 * pi_value), jnp.sqrt(pi_value / 2), 2 - pi_value / 2


def _signed_root(a, b, dim):
    """Root near zero in the basis aligned with nonnegative b."""
    return (2 * dim * a) / (b + jnp.hypot(b, 2 * jnp.sqrt(jnp.asarray(dim, dtype=a.dtype)) * a))


def _quadratic_raw_1d(a, b):
    near = _signed_root(a, b, 1)
    # The distant root can be treated as infinity once its Gaussian moments
    # underflow. Saturating its magnitude also avoids overflow in the recurrence.
    tiny = jnp.asarray(jnp.finfo(a.dtype).tiny, dtype=a.dtype)
    root_cap = jnp.sqrt(-2 * jnp.log(tiny)) + 4
    distance = jnp.where(abs(a) * root_cap < b, root_cap, b / a * jnp.sign(a) + abs(near))
    far = -jnp.sign(a) * distance
    lo, hi = jnp.minimum(near, far), jnp.maximum(near, far)
    integrals = lax.cond(
        a > 0,
        lambda: normal_interval_moments(-jnp.inf, lo) + normal_interval_moments(hi, jnp.inf),
        lambda: normal_interval_moments(lo, hi),
    )
    return a * (integrals[2:] - integrals[:3]) + b * integrals[1:4]


def standardized_1d(a, b):
    """Return mass, mean, variance for the positive-part weighted standard normal."""
    scale = jnp.maximum(abs(a), abs(b))

    def nonzero():
        aa, bb = a / scale, abs(b) / scale

        def quadratic():
            mass, first, second = _quadratic_raw_1d(aa, bb)
            mean = first / mass
            return mass, mean, second / mass - mean**2

        mass, mean, variance = lax.cond(aa == 0, lambda: _linear_moments(bb), quadratic)
        return scale * mass, jnp.where(b < 0, -mean, mean), variance

    return lax.cond(scale > 0, nonzero, lambda: (jnp.zeros_like(scale), jnp.zeros_like(scale),
                                                jnp.ones_like(scale)))


def jump_1d(t, bridge):
    mean, variance, a, b = score_coefficients(t, bridge)
    mass, first, second = standardized_1d(a, b[0])
    return lax.cond(mass > 0,
                    lambda: (mass, mean[0] + jnp.sqrt(variance) * first, variance * second),
                    lambda: (mass, jnp.zeros_like(mean[0]), jnp.ones_like(variance)))


def _noncentral_raw_2d(a, b):
    """First two moments via incomplete gamma functions and a Poisson mixture."""
    shift = b / (2 * a)
    noncentrality = shift**2
    radius2 = 2 + noncentrality
    rate = noncentrality / 2
    terms = jnp.arange(240, dtype=a.dtype)
    weights = jnp.exp(xlogy(terms, rate) - rate - gammaln(terms + 1))
    shapes = terms[None, :] + jnp.arange(1, 4, dtype=a.dtype)[:, None]
    z = radius2 / 2

    def outside():
        return a * (2 * shapes * gammaincc(shapes + 1, z) - radius2 * gammaincc(shapes, z))

    def inside():
        return -a * (radius2 * gammainc(shapes, z) - 2 * shapes * gammainc(shapes + 1, z))

    h0, h2, h4 = lax.cond(a > 0, outside, inside) @ weights
    return jnp.array([h0, shift * (h2 - h0), h2 + shift**2 * (h4 - 2 * h2 + h0), h2])


def _midpoint_coefficients(k, ell, order=36):
    """Taylor coefficients of the moving boundary correction to E[X^k Y^ell ξ+]."""
    def even_moment(degree):
        half = degree // 2
        return factorial(degree) // (2**half * factorial(half))

    def moment(n):
        return sum(comb(n, i) * 2**(n - i) * (-1)**i * even_moment(2 * i + ell)
                   for i in range(n + 1))

    # Set e=a/|b| and D=2-Y^2. The near root satisfies r + e r^2 = e D.
    # Integrate each power of the Gaussian Taylor series from 0 to r.
    # Differentiation in D gives -e r^p/p for the x^(p-1) term.
    # Lagrange inversion expands r^p, then Gaussian moments integrate D^(n+1).
    result = [Fraction(0) for _ in range(order + 1)]
    for j in range((order - k) // 2):
        p = k + 2 * j + 1
        for n in range(p, (order + p - 1) // 2 + 1):
            coefficient = (-1)**(j + n - p) * comb(2 * n - p - 1, n - p) * moment(n + 1)
            result[2 * n - p + 1] += Fraction(coefficient, 2**j * factorial(j) * n * (n + 1))
    return tuple(float(item) / sqrt(2 * pi) for item in reversed(result))


_MIDPOINT_COEFFICIENTS = tuple(_midpoint_coefficients(k, ell) for k, ell in ((0, 0), (1, 0), (2, 0), (0, 2)))


def _midpoint_raw_2d(a, b):
    """Small-curvature expansion of the exact raw moments, avoiding large Poisson rates."""
    e = a / b
    inv_sqrt_2pi = 1 / jnp.sqrt(2 * jnp.pi)
    # Integrating on the fixed half space x>0 gives the base terms.
    base = jnp.array([inv_sqrt_2pi, 0.5 + e * inv_sqrt_2pi, 2 * inv_sqrt_2pi + e, inv_sqrt_2pi + e])
    coefficients = jnp.asarray(_MIDPOINT_COEFFICIENTS, dtype=a.dtype)
    correction = vmap(jnp.polyval, in_axes=(0, None))(coefficients, e)
    return b * (base + correction)


def standardized_2d(a, b):
    norm = jnp.hypot(b[0], b[1])
    scale = jnp.maximum(abs(a), norm)

    def nonzero():
        aa, bb = a / scale, norm / scale

        def linear():
            mass, first, variance = _linear_moments(bb)
            return mass, first, variance, jnp.ones_like(variance)

        def quadratic():
            series_region = bb > 16 * abs(aa)
            mass, first, parallel, transverse = lax.cond(
                series_region,
                lambda: _midpoint_raw_2d(jnp.where(series_region, aa, 0), jnp.where(series_region, bb, 1)),
                lambda: _noncentral_raw_2d(jnp.where(series_region, 1, aa), jnp.where(series_region, 0, bb)),
            )
            first = first / mass
            return mass, first, parallel / mass - first**2, transverse / mass

        mass, first, parallel, transverse = lax.cond(aa == 0, linear, quadratic)
        direction = b / jnp.where(norm > 0, norm, 1)
        covariance = transverse * jnp.eye(2, dtype=b.dtype)
        covariance += (parallel - transverse) * jnp.outer(direction, direction)
        return scale * mass, first * direction, covariance

    return lax.cond(scale > 0, nonzero,
                    lambda: (jnp.zeros_like(scale), jnp.zeros_like(b), jnp.eye(2, dtype=b.dtype)))


def jump_2d(t, bridge):
    mean, variance, a, b = score_coefficients(t, bridge)
    mass, first, second = standardized_2d(a, b)
    return lax.cond(mass > 0, lambda: (mass, mean + jnp.sqrt(variance) * first, variance * second),
                    lambda: (mass, jnp.zeros_like(mean), jnp.eye(2, dtype=mean.dtype)))


def factorized(t, bridge):
    mean, variance, a, b = score_coefficients(t, bridge)
    mass, first, second = vmap(standardized_1d, in_axes=(None, 0))(a, b)
    return (mass, jnp.where(mass > 0, mean + jnp.sqrt(variance) * first, 0),
            jnp.where(mass > 0, variance * second, 1))
