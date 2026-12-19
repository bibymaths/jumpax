# Data model

jumpax uses three containers. Input data and generated output are structured arrays,
and each container can export to tidy pandas tables for analysis and plotting.

```mermaid
flowchart LR
    A[CSV / TXT / NPY / NPZ<br/>pandas DataFrame<br/>NumPy arrays] -->|load_observations<br/>Observations.from_frame<br/>Observations.from_arrays| B(Observations)
    B -->|jumpax.fit| C(FittedModel)
    C -->|jumpax.generate| D(GeneratedPaths)
    D -->|to_frame / summary_frame<br/>jump_events / save| E[pandas · seaborn<br/>matplotlib · NPZ]
    C -->|history.to_frame| E
```

## `Observations`: input trajectories

`jumpax.Observations` is a right-padded batch of irregular trajectories. It is a JAX
pytree (a `NamedTuple`), so it passes through `jax.jit` and `jax.vmap` unchanged.

| Field | Shape | Meaning |
|---|---|---|
| `values` | `[trajectories, observations, coordinates]` | States. Padding repeats the last observation. |
| `times` | `[trajectories, observations]` | Strictly increasing per trajectory. Padding is `inf`. |
| `lengths` | `[trajectories]` | Number of valid observations per trajectory (at least 2). |

```python
import numpy as np
import jumpax

# From arrays, with a shared or per-trajectory time axis
obs = jumpax.Observations.from_arrays(times, values, lengths=None)

# From a wide DataFrame with one row per observation
obs = jumpax.Observations.from_frame(df, time="time", trajectory="patient", values=["hr", "bp"])

# From files (CSV, TXT, NPY, NPZ); see the data formats guide
obs = jumpax.load_observations("trajectories.csv")

obs.num_trajectories, obs.dim                    # sizes
train, val = obs.split(jax.random.key(0), (0.8, 0.2))
for t, x in obs.trajectories():                  # unpadded NumPy pairs
    ...
obs.to_frame(["hr", "bp"])                       # long table: trajectory, time, coordinate, value
obs.save("observations.npz")                     # round-trips through load_observations
```

## `FittedModel`: the trained generator

`jumpax.fit` returns a `FittedModel` holding the Equinox networks (`drift`, `jump`), the
`FitConfig`, the state dimension, the `TrainingHistory`, the selected epoch and the
optional coordinate labels.

```python
model = jumpax.fit(train, method="superposition", validation=val, coordinates=["hr", "bp"])
model.history.to_frame()                         # epoch, drift_loss, jump_loss, validation_loss
model.save("runs/model")                         # config.json + model.eqx + history.npz
model = jumpax.FittedModel.load("runs/model")
```

## `GeneratedPaths`: simulated output

`jumpax.generate` returns `GeneratedPaths`, a frozen dataclass of host-side NumPy arrays
on one dense, strictly increasing grid:

| Field | Shape | Meaning |
|---|---|---|
| `times` | `[times]` | Every integration node, including observation and evaluation times. |
| `values` | `[samples, times, coordinates]` | Simulated states. |
| `jumped` | `[samples, times, coordinates]` | `True` if the step *ending* at `times[j]` jumped. |
| `observation_times` | `[observations]` | Where the model's history was updated. |
| `coordinates` | tuple or `None` | Labels used by the DataFrame exports. |

Because the grid is shared by every sample, statistics are plain NumPy reductions over
axis 0, with no interpolation and no ragged arrays.

| Method | Returns |
|---|---|
| `paths.at(times)` | `[samples, len(times), coordinates]`; exact grid lookup (pass the times as `evaluation_times`). |
| `paths.at_observations()` | States at the observation schedule. |
| `paths.mean()`, `paths.std()`, `paths.quantiles(levels)` | Pointwise statistics. |
| `paths.jump_counts()` | `[samples, coordinates]` number of jumps. |
| `paths.jump_events()` | DataFrame `sample, time, coordinate, before, after`. |
| `paths.to_frame()` | Long DataFrame `sample, time, coordinate, value, jumped`. |
| `paths.to_frame(wide=True)` | DataFrame `sample, time, <coordinate columns>, jumped`. |
| `paths.summary_frame(levels)` | DataFrame `time, coordinate, mean, std, q0.05, …` for fan charts. |
| `paths.thin(stride)` | Lighter copy that keeps observation times and jump flags. |
| `paths[mask]` | Select samples. |
| `paths.to_observations(times)` | Back to `Observations`, for example to retrain on generated data. |
| `paths.save(path)` / `GeneratedPaths.load(path)` | Lossless NPZ round trip. |

!!! tip "Efficient exports"

    The long table has `samples × times × coordinates` rows. For fine grids, either thin
    first (`paths.thin(5).to_frame()`) or use `summary_frame`, which has only
    `times × coordinates` rows. The `coordinate` column is a pandas `Categorical`, so
    grouping and faceting stay cheap.
