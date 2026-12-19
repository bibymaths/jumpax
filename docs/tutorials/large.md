# Large trajectories: 8D regime switching at scale

**Goal:** the knobs that matter once data grows: precision, batching, chunked generation and
light exports.
**Script:** [`examples/tutorial_large.py`](https://github.com/bibymaths/jumpax/blob/main/examples/tutorial_large.py)
(about 3 minutes on a many-core CPU; `--scale 0.25` for a quicker run).

## The data

Eight independent coordinates each switch between levels −1 and +1 at rate 0.6 and relax quickly
towards the current level (`datasets.regime_switching`). There are 4096 trajectories with 8–24
irregular observations each on \([0, 4]\). The regime switches are fast, jump-like transitions.

## 1. Use float32

```python
import jax
jax.config.update("jax_enable_x64", False)   # before any array is created
```

Float32 halves memory and is markedly faster, especially on GPUs. The analytic bridge and loss
code is numerically stable in float32 for well-scaled data (values of order one, time spans that
aren't tiny). The paper benchmarks and the [small](small.md) and [medium](medium.md) tutorials use
float64.

## 2. Train with mini-batches

```python
model = jumpax.fit(train, method="superposition", alpha=0.3, eta_squared=0.1,
                   rho_squared=1e-2, memory=4, epochs=1000, batch_size=256,
                   width=128, depth=2, learning_rate=1e-3,
                   validation=validation, coordinates=[f"c{i}" for i in range(8)])
```

- Each epoch is **one compiled call**: `fit` permutes the trajectories, splits them into
  `batch_size` chunks, and runs all optimizer steps inside a `jax.lax.scan`. Python overhead
  doesn't grow with the dataset. (A final partial batch is skipped; it is reshuffled into the
  next epoch.)
- `superposition` uses **coordinatewise jumps**, which scale to any dimension. The
  full-covariance `jump` method is limited to dimension 1 or 2.
- `memory=4` helped here: the regime is better identified from a longer history.

## 3. Generate in chunks

```python
initial = held_out[:, 0]                     # one starting state per sample
paths = model.generate(random.key(4), initial, np.linspace(0, 4, 17), max_step=0.01,
                       evaluation_times=grid, batch_size=512)
```

`batch_size` bounds device memory: samples are simulated 512 at a time and concatenated on the
host. Generation cost scales with `samples × (span / max_step) × dim`.

| Stage | Seconds |
|---|---|
| simulate 4096 + 2048 ground-truth paths | 12.9 |
| fit (1000 epochs, 15 steps each) | 93.9 |
| generate 2048 paths (≈ 480 steps each) | 34.5 |

## 4. Keep exports light

`paths.values` holds `2048 × 481 × 8` floats. A long table of every point would have 7.9 million
rows, so thin it first or summarise:

```python
frame = paths.thin(4).to_frame()             # 1.85 M rows, 32 MiB
summary = paths.summary_frame()              # 481 × 8 rows, whatever the number of samples
paths.save("large-paths.npz")                # lossless arrays for later
```

## 5. Results, honestly

![Fan charts](../assets/figures/large-fans.png)

| | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
|---|---|---|---|---|---|---|---|---|
| MMD (model) | 0.078 | 0.125 | 0.294 | 0.028 | 0.048 | 0.131 | 0.054 | 0.031 |
| MMD (truth vs truth) | 0.003 | 0.006 | 0.007 | 0.009 | 0.004 | 0.004 | 0.008 | 0.005 |

The generated 10–90% bands match the ±1 levels and the initial relaxation is right. The fit is
**not** at the noise floor, though:

- The median of a ±1 bimodal law is very sensitive to how much time is spent in each regime. The
  drifting medians in c1, c2, c5 and c6 show the model favouring one regime too often.
- The model uses about 11 jumps per path and coordinate, where the truth has 2.4 regime switches.
  Its Gaussian jump destinations are unimodal, so a switch from −1 to +1 is often made in several
  smaller jumps (see below).

![Paths](../assets/figures/large-paths.png)

![Marginals](../assets/figures/large-marginals.png)

Ways to improve it are longer training (in our tuning runs the best validation epoch was the last
one), a wider network, and a smaller `rho_squared` so that endpoint smoothing doesn't blur the two levels.
**Always compare against a sampling-noise floor** like the one in the table before trusting a
generator.

## Scaling further

- **GPU:** install `jax[cuda12]`. Nothing else changes.
- **Many devices:** `jumpax.training.step` and `jumpax.rollout.glue` are ordinary JAX functions,
  so you can `jax.pmap` or shard the batch dimension yourself.
- **Memory:** generation memory is dominated by
  `batch_size × intervals × steps per interval × dim`; lower `batch_size` or raise `max_step`.
