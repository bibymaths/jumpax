"""Bartosh et al. latent SDE matching on independently irregular trajectories."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax import lax, random


class LatentSDE(eqx.Module):
    encoder: eqx.nn.GRUCell
    posterior: eqx.nn.MLP
    drift: eqx.nn.MLP
    diffusion: eqx.nn.MLP
    decoder: eqx.nn.Linear
    prior_mean: jax.Array
    prior_log_scale: jax.Array
    emission_log_scale: jax.Array
    latent: int = eqx.field(static=True)
    hidden: int = eqx.field(static=True)

    def __init__(self, key, dim, *, latent=4, hidden=32):
        keys = random.split(key, 5)
        self.latent, self.hidden = latent, hidden
        self.encoder = eqx.nn.GRUCell(dim + 1, hidden, key=keys[0])
        self.posterior = eqx.nn.MLP(hidden + 1, 2 * latent, hidden, 2, jax.nn.tanh, key=keys[1])
        self.drift = eqx.nn.MLP(latent + 1, latent, hidden, 2, jax.nn.tanh, key=keys[2])
        self.diffusion = eqx.nn.MLP(2, 1, hidden, 1, jax.nn.tanh, key=keys[3])
        self.decoder = eqx.nn.Linear(latent, dim, key=keys[4])
        self.prior_mean = jnp.zeros(latent)
        self.prior_log_scale = jnp.zeros(latent)
        self.emission_log_scale = jnp.full(dim, jnp.log(0.1))

    def encode(self, values, times, length):
        def update(state, inputs):
            value, time, index = inputs
            state = lax.cond(index < length,
                             lambda: self.encoder(jnp.append(value, time), state), lambda: state)
            return state, state

        return lax.scan(update, jnp.zeros(self.hidden, dtype=values.dtype),
                        (values, times, jnp.arange(len(values))), reverse=True)[1]

    def marginal(self, t, context):
        mean, log_scale = jnp.split(self.posterior(jnp.append(context, t)), 2)
        return mean, log_scale

    def vol(self, x, t):
        def coordinate(value):
            return jax.nn.softplus(self.diffusion(jnp.stack((value, t)))[0])

        return jax.vmap(coordinate)(x), jax.vmap(jax.grad(coordinate))(x)

    def prior_drift(self, x, t):
        return self.drift(jnp.append(x, t))

    def loss(self, key, values, times, length):
        context = self.encode(values, times, length)
        time_key, diffusion_key, index_key, rec_key = random.split(key, 4)
        start, end = times[0], times[length - 1]
        t = random.uniform(time_key, dtype=times.dtype, minval=start, maxval=end)
        left = jnp.clip(jnp.searchsorted(times, t, side="right") - 1, 0, length - 2)
        right = left + 1

        def context_at(t):
            s = (t - times[left]) / (times[right] - times[left])
            weight = s**2 * (3 - 2 * s)
            return (1 - weight) * context[left] + weight * context[right]

        prior_m, prior_ls = self.marginal(start, context[0])
        prior = jnp.sum(self.prior_log_scale - prior_ls +
                        0.5 * (jnp.exp(2 * (prior_ls - self.prior_log_scale)) +
                               ((prior_m - self.prior_mean) * jnp.exp(-self.prior_log_scale))**2 - 1))
        eps = random.normal(diffusion_key, (self.latent,), dtype=times.dtype)

        def transformed(t):
            mean, log_scale = self.marginal(t, context_at(t))
            return mean + jnp.exp(log_scale) * eps, log_scale

        (z, log_scale), (velocity, _) = jax.jvp(transformed, (t,), (jnp.ones_like(t),))
        g, dg = self.vol(z, t)
        score = -eps * jnp.exp(-log_scale)
        post_drift = velocity + 0.5 * g**2 * score + g * dg
        diffusion = (end - start) * 0.5 * jnp.sum(((self.prior_drift(z, t) - post_drift) / g)**2)

        i = random.randint(index_key, (), 0, length)
        mean, log_scale = self.marginal(times[i], context[i])
        z_rec = mean + jnp.exp(log_scale) * random.normal(rec_key, mean.shape, dtype=mean.dtype)
        residual = (self.decoder(z_rec) - values[i]) * jnp.exp(-self.emission_log_scale)
        rec = length * jnp.sum(0.5 * residual**2 + self.emission_log_scale + 0.5 * jnp.log(2 * jnp.pi))
        return prior + diffusion + rec

    def forecast(self, key, initial, grid, indices):
        start_key, step_key, emission_key = random.split(key, 3)
        context = self.encode(initial[None], grid[:1], 1)[0]
        mean, log_scale = self.marginal(grid[0], context)
        z0 = mean + jnp.exp(log_scale) * random.normal(start_key, mean.shape, dtype=mean.dtype)

        def advance(z, inputs):
            left, right, key = inputs
            h = right - left
            vol, _ = self.vol(z, left)
            z = z + self.prior_drift(z, left) * h + vol * jnp.sqrt(h) * random.normal(key, z.shape, dtype=z.dtype)
            return z, z

        _, latents = lax.scan(advance, z0, (grid[:-1], grid[1:], random.split(step_key, len(grid) - 1)))
        predictions = jax.vmap(self.decoder)(jnp.concatenate((z0[None], latents))[indices])
        noise = random.normal(emission_key, predictions.shape, dtype=predictions.dtype)
        predictions += noise * jnp.exp(self.emission_log_scale)
        return predictions.at[0].set(initial)


@eqx.filter_jit
def train_step(model, state, observations, key, optimizer):
    def objective(model):
        keys = random.split(key, len(observations.values))
        return jnp.mean(jax.vmap(model.loss)(keys, *observations))

    loss, grads = eqx.filter_value_and_grad(objective)(model)
    updates, state = optimizer.update(grads, state)
    return eqx.apply_updates(model, updates), state, loss


def initialise(key, dim, learning_rate):
    model = LatentSDE(key, dim)
    optimizer = optax.adam(learning_rate)
    return model, optimizer, optimizer.init(eqx.filter(model, eqx.is_inexact_array))
