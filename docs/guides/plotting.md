# Plotting

Generated paths share one dense time grid and are plain NumPy arrays, so you can plot them
three ways:

1. **One-liners** from `jumpax.plotting`, which know about jumps and use the documentation palette.
2. **Arrays** (`paths.times`, `paths.values`, `paths.quantiles(...)`) with your own matplotlib code.
3. **Tidy tables** (`to_frame`, `summary_frame`, `jump_events`) for pandas, seaborn, plotnine,
   Altair, or a spreadsheet.

The figures below come from
[`examples/plotting_gallery.py`](https://github.com/bibymaths/jumpax/blob/main/examples/plotting_gallery.py),
a 2D jump-diffusion fitted in about a minute.

## Built-in helpers

| Function | Draws |
|---|---|
| `plot_observations(obs)` | Irregular observations, joined per trajectory |
| `plot_paths(paths)` | Sample paths; each jump is a dashed ember segment, never a steep line |
| `plot_fan(paths, reference=(times, values))` | Quantile bands and median, optionally against reference paths |
| `plot_marginals(paths, times, reference=...)` | Histograms of the marginals at chosen times |
| `plot_jump_times(paths)` | When jumps happen, with observation times marked |
| `plot_history(model.history)` | Training and validation losses |

All accept `ax=` and return the axis. `with plotting.use_style(): ...` applies the jumpax look
(colour cycle `plotting.CYCLE`, palette `plotting.PALETTE`) to any figure.

```python
import matplotlib.pyplot as plt
from jumpax import plotting

with plotting.use_style():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), layout="constrained")
    plotting.plot_paths(paths, ax=axes[0], max_samples=10)
    plotting.plot_fan(paths, ax=axes[1], reference=(grid, truth))
    plotting.plot_jump_times(paths, ax=axes[2])
```

## seaborn from the long table

`paths.to_frame()` has one row per sample, time and coordinate, with columns
`sample, time, coordinate, value, jumped`. Thin very fine grids first.

```python
import seaborn as sns

long = paths[:40].thin(2).to_frame()
sns.relplot(data=long, x="time", y="value", col="coordinate", units="sample",
            estimator=None, kind="line", lw=0.6, alpha=0.5)
```

![seaborn facets](../assets/figures/gallery-seaborn-facets.png)

## Fan charts from the summary table

`paths.summary_frame(levels)` has one row per time and coordinate, with `mean`, `std` and one
column per quantile (`q0.05`, `q0.5`, …). It is small regardless of the number of samples.

```python
summary = paths.summary_frame((0.05, 0.25, 0.5, 0.75, 0.95))
obs = observations.to_frame(["x", "y"])

for ax, name in zip(axes, ["x", "y"]):
    part = summary[summary.coordinate == name]
    ax.fill_between(part.time, part["q0.05"], part["q0.95"], alpha=0.2)
    ax.fill_between(part.time, part["q0.25"], part["q0.75"], alpha=0.35)
    ax.plot(part.time, part["q0.5"])
    seen = obs[obs.coordinate == name]
    ax.scatter(seen.time, seen.value, s=3, alpha=0.25)
```

![Summary fan](../assets/figures/gallery-summary-fan.png)

## Jumps as data

`paths.jump_events()` lists every jump with its time and the state just before and after it.
That gives the learned jump intensity and the jump-size distribution with ordinary pandas:

```python
events = paths.jump_events()                     # sample, time, coordinate, before, after
events["size"] = events.after - events.before
bins = np.linspace(0, 1, 21)
for name, group in events.groupby("coordinate", observed=False):
    counts, _ = np.histogram(group.time, bins=bins)
    ax.step(bins[1:], counts / paths.num_samples / np.diff(bins), label=name)
sns.histplot(data=events, x="size", hue="coordinate", stat="density", common_norm=False)
```

![Jump intensity and sizes](../assets/figures/gallery-jumps.png)

## Joint distributions from the wide table

`paths.to_frame(wide=True)` has one column per coordinate, which is convenient for scatter and
density plots at a time slice:

```python
wide = paths.to_frame(wide=True)
terminal = wide[np.isclose(wide.time, 1.0)]
sns.kdeplot(data=terminal, x="x", y="y", fill=True)
```

![Joint density](../assets/figures/gallery-joint.png){ width="420" }

## Working with arrays directly

```python
paths.times                    # [T]
paths.values                   # [samples, T, coordinates]
paths.jumped                   # same shape, bool
paths.quantiles([0.1, 0.9])    # [2, T, coordinates]
paths.at([0.25, 0.5])          # [samples, 2, coordinates]; times must be on the grid
paths.jump_counts()            # [samples, coordinates]
```

To put specific times on the grid, pass them as `evaluation_times` to `generate`. To compare with
reference trajectories on a shared grid, use `jumpax.metrics.trajectory_mmd(paths.at(grid), reference)`.

## Saving for other tools

```python
paths.save("paths.npz")                          # lossless, reload with GeneratedPaths.load
paths.summary_frame().to_csv("summary.csv")      # small, spreadsheet-friendly
paths.thin(5).to_frame().to_parquet("paths.parquet")   # needs pyarrow
```
