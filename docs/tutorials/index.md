# Tutorials

Three tutorials, each on **synthetic data with a known ground truth**, so you can see how good
the learned generator is, not just that it runs. Each tutorial is a runnable script in
[`examples/`](https://github.com/bibymaths/jumpax/tree/main/examples). The script also produces
every figure on its page.

| Tutorial | Data | Size | Shows | CPU time* |
|---|---|---|---|---|
| [Small](small.md) | 1D Ornstein–Uhlenbeck | 128 trajectories, 4–10 observations each | the full workflow, choosing `eta_squared`, diffusion vs superposition, validation-based checkpointing | ~20 s |
| [Medium](medium.md) | 2D Merton jump diffusion | 768 trajectories from a **CSV file**, 5–15 observations | loading your own files, comparing `diffusion` / `jump` / `superposition`, learned jump timing | ~5 min |
| [Large](large.md) | 8D regime switching | 4096 trajectories, 8–24 observations | float32, coordinatewise jumps, mini-batching, chunked generation, light exports, honest failure analysis | ~3 min (many cores) |

<small>*Measured on a multi-core workstation CPU without a GPU; expect longer on a laptop. Most of the small tutorial's time is JIT compilation.</small>

```bash
pip install "jumpax[all]" seaborn
python examples/tutorial_small.py  --output figures/small
python examples/tutorial_medium.py --output figures/medium
python examples/tutorial_large.py  --output figures/large   # --scale 0.25 for a faster run
```

Every script accepts `--quick` for a seconds-long smoke run; the test suite uses it so the
examples stay in sync with the library.

!!! tip "Comparing against ground truth"

    All tutorials score models with `jumpax.metrics.trajectory_mmd`, the negative-distance
    (energy) MMD between whole trajectories, which is also the paper's metric. Lower is better.
    To calibrate it, each tutorial also reports the MMD between two independent ground-truth
    samples: a model cannot be expected to beat that sampling-noise floor.
