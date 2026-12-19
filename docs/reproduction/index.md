# Reproducing the paper

jumpax began as a reproduction of Pfohl et al. (2026). The paper's synthetic experiments ship
as the `jumpax` command-line tool, implemented in `jumpax.benchmarks`.

| Experiment | Paper | Command |
|---|---|---|
| 1D Black–Scholes, 11/26/101 observations | Table 1 | `jumpax black-scholes --dim 1 --observations N --method M` |
| 2D Black–Scholes | Table 2 | `jumpax black-scholes --dim 2 --observations N --method M` |
| No-memory ablation | Table S1 | `... --ablation no-memory` |
| Less-smoothing ablation | Table S2 | `... --observations 101 --ablation less-smoothing` |
| Moving box (16×16 video) | Table S3 | `jumpax moving-box --observations 20 --method M` |

Methods for Table 1 are `jump`, `diffusion`, `superposition`, `tfm` and `sde-matching`.
Table 2 uses `jump` for the full covariance and `factorized` for the coordinatewise
construction. Table S3 uses `jump` for pixelwise jumps.

## Running

```bash
# Quick numerical smoke run (seconds)
jumpax black-scholes --dim 2 --observations 26 --method superposition \
  --epochs 1 --width 8 --split-sizes 4 3 3 --seeds 7 \
  --eta-squared 1 --alpha 0.4 --step-size 0.01 --output work/black-scholes-smoke

# Paper training schedule for one table row and observation regime
jumpax black-scholes --dim 2 --observations 26 --method jump --output work/table-2-jump-25

# Moving-box comparison, including the S3 reporting noise setting
jumpax moving-box --observations 20 --method superposition --output work/table-s3-superposition-20
```

Inside the development environment, prefix commands with `pixi run`.

Each run writes `manifest.json` with the chosen configuration, dependency versions, candidate
validation scores, per-seed test MMDs, the metric convention and the paper's reference score
for that table cell, plus one Equinox checkpoint per seed (`seed-N.eqx`). The CLI defaults to
float64 and to five Black–Scholes or ten moving-box training seeds. Options `--step-size`,
`--split-sizes`, `--eta-squared`, `--alpha`, `--epochs`, `--width`, `--batch-size` and
`--uniform-pairs` support controlled runs.

!!! warning "Full sweeps are expensive"

    The paper's schedules train every candidate noise level and superposition weight for 500
    epochs on 1024 trajectories, across five or ten seeds. Run them on a workstation or cluster.
    Matching the paper's reported MMD means, spreads and valid-box fractions requires those
    full sweeps; the test suite checks the protocol with controlled fixtures and smoke runs.

## Restoring a checkpoint

```python
import json, jax
from pathlib import Path
from jumpax.benchmarks import protocol

run = Path("work/table-2-jump-25")
record = json.loads((run / "manifest.json").read_text())
jax.config.update("jax_enable_x64", record["float64"])
config = protocol.Config(**record["configuration"])
checkpoint = protocol.load_checkpoint(run / f"seed-{record['runs'][0]['seed']}.eqx", config)
```

## Diagnostic figures

```bash
python examples/plot_diagnostics.py --output plots [--run-dir work/<1D black-scholes run>]
```

This renders the bridge marginals of the three samplers against the analytic target, the 2D
jump-destination density at three times, and the Black–Scholes distribution (optionally a
trained checkpoint against the exact law).

![Bridge marginals](../assets/figures/bridge-marginals.png)

![Jump destination](../assets/figures/jump-destination-2d.png)

See [Traceability](traceability.md) for the equation-to-code map, implementation decisions and
verification evidence.
