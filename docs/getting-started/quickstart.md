# Quickstart

This page goes from raw arrays to a fitted model and a plot in about 20 lines and
under a minute on a CPU (about 20 s on our test machine).

```python
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import matplotlib.pyplot as plt
from jax import random

import jumpax
from jumpax import datasets, plotting

# 1. Data: 200 jump-diffusion paths, each observed at 5-12 random times.
grid = np.linspace(0.0, 1.0, 51)
truth = datasets.merton_jump_diffusion(random.key(0), 200, grid, volatility=0.3,
                                       jump_rate=2.0, jump_std=0.5)
observations = datasets.irregular_observations(random.key(1), grid, truth,
                                               min_observations=5, max_observations=12)

# 2. Fit a drift + jump generator.
model = jumpax.fit(observations, method="superposition", eta_squared=0.2, epochs=150)

# 3. Generate 500 new paths, recording the state on the dense grid.
paths = model.generate(random.key(2), [0.0], np.linspace(0.0, 1.0, 6),
                       num_samples=500, max_step=0.005, evaluation_times=grid)
print(paths.values.shape)            # (500, n_times, 1)
print(paths.jump_counts().mean())    # average number of jumps per path

# 4. Plot, or hand a tidy table to your own plotting code.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
plotting.plot_paths(paths, ax=axes[0], max_samples=10)
plotting.plot_fan(paths, ax=axes[1], reference=(grid, np.asarray(truth)))
frame = paths.to_frame()             # sample, time, coordinate, value, jumped
```

## What just happened?

1. `datasets.irregular_observations` gives each trajectory its own number of observations
   and its own observation times, and packs them into a padded `Observations` batch.
   Use `jumpax.load_observations` or `Observations.from_frame` for your own data.
2. `jumpax.fit` trains with the simulation-free generator-matching losses and returns a
   `FittedModel` with its `TrainingHistory`.
3. `generate` integrates the learned jump-diffusion. The second argument is the initial
   state; the third is the observation schedule at which the model updates its memory.
4. `GeneratedPaths` holds plain NumPy arrays, with exports for pandas.

## Next steps

- Understand the knobs: [Jump-diffusion](../concepts/jump-diffusion.md).
- Learn the containers: [Data model](../concepts/data-model.md).
- Work through the [tutorials](../tutorials/index.md) (small → medium → large).
- Make publication figures: [Plotting guide](../guides/plotting.md).
