# Jump-diffusion generator matching

jumpax learns a stochastic process from trajectories that are only observed at
irregular times. Between two observations the process can move continuously
(diffusion), discontinuously (jumps), or both. This page summarises the method of
Pfohl et al. (2026), [arXiv:2505.23215](https://arxiv.org/abs/2505.23215), in the
notation used by the code.

## Generators

A Markov process is described by its *generator*, which says how expectations of
a test function \(f\) change over an infinitesimal time step. A jump-diffusion with
drift \(u_t\), scalar diffusion coefficient \(\eta\), jump rate \(\lambda_t\) and jump
destination law \(J_t(x, \cdot)\) has generator

$$
\mathcal{L}_t f(x) = u_t(x)\cdot\nabla f(x) + \frac{\eta^2}{2}\,\Delta f(x)
+ \lambda_t(x) \int \bigl(f(y) - f(x)\bigr)\,J_t(x, \mathrm{d}y).
$$

`jumpax.generators.apply` evaluates this operator, and `jumpax.generators.Dynamics`
holds the four ingredients \((u_t, \eta, \lambda_t, J_t)\) that the samplers need.

## The reference bridge

Between consecutive observations \((t_0, x_0)\) and \((t_1, x_1)\) the method fixes a
Gaussian *reference bridge* (`jumpax.bridges.Bridge`). With \(s = (t - t_0)/(t_1 - t_0)\),

$$
p_t = \mathcal{N}\bigl(m_t, \sigma_t^2 I\bigr), \qquad
m_t = (1 - s)\,x_0 + s\,x_1, \qquad
\sigma_t^2 = \eta^2 (t_1 - t_0)\, s(1 - s) + \rho^2 .
$$

The bridge noise \(\eta^2\) (`eta_squared`) controls how widely paths may wander between
observations, and the smoothing \(\rho^2\) (`rho_squared`) keeps the endpoints from being
exact Dirac masses.

Two very different processes have exactly these marginals:

**Diffusion.** The drift

$$
u_t(x) = \frac{x_1 - x_0}{t_1 - t_0} + \frac{\dot\sigma_t^2 - \eta^2}{2\sigma_t^2}\,(x - m_t),
\qquad \dot\sigma_t^2 = \eta^2 (1 - 2s),
$$

together with noise \(\eta\) transports \(p_{t_0}\) to \(p_{t_1}\) (`bridges.diffusion_drift`).

**Pure jumps.** Write the time score of the bridge as

$$
\partial_t \log p_t(x) = a_t\bigl(\lVert z\rVert^2 - d\bigr) + b_t\cdot z,
\qquad z = \frac{x - m_t}{\sigma_t},\quad a_t = \frac{\dot\sigma_t^2}{2\sigma_t^2},\quad b_t = \frac{\dot m_t}{\sigma_t}.
$$

Mass must leave where the density decreases and arrive where it increases. The jump
process with

$$
\lambda_t(x) = \bigl[-\partial_t \log p_t(x)\bigr]_+, \qquad
J_t(\mathrm{d}y) \propto \bigl[\partial_t \log p_t(y)\bigr]_+\, p_t(y)\,\mathrm{d}y
$$

does exactly that (`bridges.jump_rate`, `bridges.destination_density`, and the exact
rejection sampler `bridges.sample_destination`).

**Superposition.** For any \(\alpha \in [0, 1]\), the generator
\(\alpha\,\mathcal{L}^{\text{diff}} + (1 - \alpha)\,\mathcal{L}^{\text{jump}}\) (drift scaled by
\(\alpha\), noise by \(\sqrt\alpha\), rate by \(1 - \alpha\)) has the same marginals
(`generators.superpose`). In `jumpax.fit` this is `method="superposition"` with weight `alpha`.

## Matching the generator

The reference generator depends on the unknown right endpoint \(x_1\). Generator matching
learns networks that depend only on the current time and state and on a memory of past
observations, and regresses them onto the reference quantities:

- **Drift loss** (`losses.drift_batch`): \(\mathbb{E}\,\lVert u^\theta_t(x) - u_t(x)\rVert^2\).
- **Jump loss** (`losses.jump_batch`): a finite-measure KL divergence between the
  reference jump measure \(\lambda_t J_t\) and a learned Gaussian jump measure
  \(\lambda^\theta_t\,\mathcal{N}(\mu^\theta_t, L^\theta L^{\theta\top})\). Its minimiser matches the
  rate and the first two moments of the destination; `jumpax.moments` computes those
  moments in closed form.

`method="jump"` uses a full-covariance destination (dimension 1 or 2), while
`method="factorized"` and `"superposition"` use independent coordinatewise jumps
(any dimension, Remark 3.7).

Training is *simulation-free*. Each step picks a physical time inside an observed interval,
draws \(x \sim p_t\) from the analytic bridge, and evaluates the losses
(`training.sample_batch`). No SDE is integrated during training.

## Simulation

To generate, `jumpax.generate` (Algorithm 2, `rollout.glue`) walks through the observation
schedule. Within each interval the learned generator is integrated with steps
\(h \le\) `max_step` (Algorithm 1, `sampling.step`). With probability \(h\lambda\) a step jumps
to a draw from the learned destination; otherwise it takes an Euler–Maruyama step. The
network's history is frozen inside an interval and updated at its right endpoint.

!!! jump "Choosing the step size"

    A step is only valid when \(h\,\lambda_t(x) \le 1\). If a learned rate is too large,
    `generate` raises `InvalidJumpProbability` with the offending time and rate; pass a
    smaller `max_step`.

## Which method should I use?

| Data | Suggested `method` | Why |
|---|---|---|
| Smooth, continuous dynamics | `"diffusion"` | Fewer parameters; matches the data's continuity. |
| Visible jumps or regime changes | `"superposition"` | Drift for the smooth part, jumps for discontinuities. |
| Low-dimensional, jump-dominated | `"jump"` | Full-covariance destinations (dimension ≤ 2). |
| High-dimensional, jump-dominated | `"factorized"` | Coordinatewise jumps scale to any dimension. |

The [tutorials](../tutorials/index.md) compare these choices on synthetic data with known
ground truth.
