# Medium trajectories: 2D jump diffusion from a CSV file

**Goal:** load your own files, compare the generator families, and inspect the learned jumps.
**Script:** [`examples/tutorial_medium.py`](https://github.com/bibymaths/jumpax/blob/main/examples/tutorial_medium.py)
(about 5 minutes on a workstation CPU, most of it the full-covariance `jump` model).

## 1. Data on disk

Two log-prices follow a Merton jump diffusion: Brownian motion plus compound-Poisson jumps
(rates 3 and 1.5 per unit time, Gaussian sizes). We simulate them, keep 5–15 irregular
observations per path, and write the kind of table you might receive from a data pipeline:

```python
truth = datasets.merton_jump_diffusion(random.key(10), 768, grid, drift=[0.1, -0.1],
                                       volatility=[0.25, 0.15], jump_rate=[3.0, 1.5],
                                       jump_mean=[-0.1, 0.2], jump_std=[0.3, 0.2], x0=0.0, dim=2)
observed = datasets.irregular_observations(random.key(11), grid, truth,
                                           min_observations=5, max_observations=15)
observed.to_frame(["asset_a", "asset_b"], wide=True) \
        .rename(columns={"trajectory": "trajectory_id"}) \
        .to_csv("merton-observations.csv", index=False)
```

```text
trajectory_id,time,asset_a,asset_b
0,0.0,0.0,0.0
0,0.1,0.0794,-0.0778
0,0.14,0.0785,-0.0679
0,0.5,-0.9643,-0.1979
...
```

## 2. Load it like your own data

```python
observations = jumpax.load_observations(
    "merton-observations.csv",
    time_column="time", trajectory_column="trajectory_id",
    value_columns=["asset_a", "asset_b"],
)
train, validation = observations.split(random.key(0), (0.85, 0.15))
```

The selected `value_columns` set the coordinate order. See [Data formats](../guides/data-formats.md)
for TXT, NPY and NPZ inputs.

## 3. Fit three generator families

```python
common = dict(eta_squared=0.2, memory=3, epochs=600, batch_size=64, width=96,
              learning_rate=1e-3, validation=validation, coordinates=["asset_a", "asset_b"])
models = {
    "diffusion": jumpax.fit(train, method="diffusion", **common),
    "jump": jumpax.fit(train, method="jump", **{**common, "epochs": 120}),
    "superposition": jumpax.fit(train, method="superposition", alpha=0.8, **common),
}
```

- `"jump"` learns a full 2×2 destination covariance. Its loss evaluates closed-form 2D moments,
  which costs roughly 100× more per epoch, so it gets a shorter schedule here.
- `"superposition"` with `alpha=0.8` puts most of the motion into the drift–diffusion part and
  lets coordinatewise jumps model the discontinuities.

## 4. Compare against held-out ground truth

```python
for name, model in models.items():
    paths = model.generate(random.key(1), [0.0, 0.0], np.linspace(0, 1, 11),
                           num_samples=512, max_step=0.005, evaluation_times=grid)
    print(name, trajectory_mmd(paths.at(grid), held_out), paths.jump_counts().sum(1).mean())
```

| Model | Trajectory MMD | Jumps per path | Fit time |
|---|---|---|---|
| `diffusion` | 0.029 | 0 | 10 s |
| `jump` (full covariance) | 0.029 | 25.1 | 213 s |
| `superposition` (α = 0.8) | **0.013** | 4.3 | 17 s |
| two independent ground-truth samples | 0.022 | 4.5 (true rate) | |

![Scores](../assets/figures/medium-scores.png){ width="520" }

The superposition model is the only one within the sampling-noise floor, and its jump count is
close to the true 4.5 per path. The pure jump model matches the marginals with many small jumps
instead of a few large ones. The diffusion model cannot jump, so it spreads the jump variance into
continuous noise.

![Fan charts](../assets/figures/medium-fan.png)

## 5. Where do the learned jumps happen?

```python
plotting.plot_paths(paths, coordinate=0, max_samples=8)
plotting.plot_jump_times(paths)   # observation times drawn as faint lines
```

![Paths and jump times](../assets/figures/medium-paths-jumps.png)

The true process jumps at a constant rate, and the learned jump times are spread roughly evenly
rather than clustered at the observation times. `paths.jump_events()` gives the same information as a table
(`sample, time, coordinate, before, after`) for further analysis; see the
[plotting guide](../guides/plotting.md#jumps-as-data).

![History](../assets/figures/medium-history.png){ width="560" }

Next: the [large tutorial](large.md) scales to 8 dimensions and 4096 trajectories.
