# Small trajectories: a 1D Ornstein–Uhlenbeck process

**Goal:** the complete workflow on the smallest useful problem, in about 20 seconds on a CPU.
**Script:** [`examples/tutorial_small.py`](https://github.com/bibymaths/jumpax/blob/main/examples/tutorial_small.py)

## 1. Make irregular data with a known answer

An Ornstein–Uhlenbeck process \(\mathrm{d}X = \theta(\mu - X)\,\mathrm{d}t + \sigma\,\mathrm{d}W\)
pulls every path back towards \(\mu\). We simulate it exactly on a dense grid, then observe each
path at only 4–10 random times. That irregular subset is all the model sees.

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from jax import random
import jumpax
from jumpax import datasets

grid = np.linspace(0.0, 2.0, 41)
truth = datasets.ornstein_uhlenbeck(random.key(0), 128 + 256, grid,
                                    theta=1.5, mu=0.0, sigma=0.6, x0=1.0)
observations = datasets.irregular_observations(random.key(1), grid, truth[:128],
                                               min_observations=4, max_observations=10)
train, validation = observations.split(random.key(2), (0.8, 0.2))
held_out = np.asarray(truth[128:])          # 256 dense paths for evaluation only
```

`observations` is a padded `jumpax.Observations` batch: `observations.lengths` records how many
observations each trajectory really has.

## 2. Fit

```python
common = dict(eta_squared=0.36, memory=2, epochs=500, batch_size=32, width=64,
              learning_rate=2e-3, validation=validation, coordinates=["x"])
model = jumpax.fit(train, method="diffusion", **common)
mixed = jumpax.fit(train, method="superposition", alpha=0.5, **common)
```

- `eta_squared` is the noise of the reference bridge between observations. For continuous data
  a good default is the process's squared volatility, here \(\sigma^2 = 0.36\). In practice,
  estimate it from squared increments divided by time gaps.
- `memory=2` lets the networks see the last two observations.
- With `validation`, `fit` keeps the parameters from the epoch with the lowest validation
  objective (`model.best_epoch`).

![Training history](../assets/figures/small-history.png){ width="520" }

## 3. Generate and compare

```python
from jumpax.metrics import trajectory_mmd

schedule = np.linspace(0.0, 2.0, 11)        # where the model updates its memory
paths = model.generate(random.key(3), [1.0], schedule, num_samples=256,
                       max_step=0.01, evaluation_times=grid)
trajectory_mmd(paths.at(grid), held_out)
```

`evaluation_times=grid` puts the dense grid into the simulation, so `paths.at(grid)` reads the
states exactly with no interpolation.

![Fan charts](../assets/figures/small-fan.png)

| Model | Trajectory MMD |
|---|---|
| `diffusion` | **0.034** |
| `superposition` (α = 0.5) | 0.061 |
| two independent ground-truth samples (noise floor) | 0.023 |

The diffusion model nearly reaches the sampling-noise floor. The superposition model also learns
the mean reversion, but its jumps add spread that this continuous process doesn't have. **Match
the method to your data:** use jumps when the data jumps.

![Observations and superposition samples](../assets/figures/small-data-and-paths.png)

The right panel draws learned jumps as dashed ember segments, so discontinuities are never
smoothed into steep lines.

## 4. Check the marginals

```python
from jumpax import plotting
plotting.plot_marginals(paths, [0.5, 1.0, 2.0], reference=held_out[:, [10, 20, 40]])
```

![Marginals](../assets/figures/small-marginals.png)

## 5. Save and reuse

```python
model.save("runs/ou")                         # config.json, model.eqx, history.npz
model = jumpax.FittedModel.load("runs/ou")
paths.save("runs/ou/paths.npz")
frame = paths.to_frame()                      # for pandas / seaborn
```

Next: the [medium tutorial](medium.md) loads data from a CSV file and learns real jumps.
