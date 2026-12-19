# Use cases

jumpax fits a generative model to a **collection of trajectories observed at irregular
times**. The fitted model samples new trajectories with the same law, starting from any initial
state and following any observation schedule. These are the kinds of problems it suits.

<div class="jx-grid" markdown>

<div class="jx-card" markdown>

### :lucide-heart-pulse: Clinical and cohort data

Vital signs, lab values or symptom scores recorded at irregular visit times, with a different
number of visits per patient. Fit on observed visits and **simulate plausible trajectories**
between and beyond them, for example to augment small cohorts or to stress-test downstream
models. Sudden events such as acute episodes are natural jump candidates (`method="superposition"`).

</div>

<div class="jx-card" markdown>

### :lucide-trending-up: Finance and risk

Asset prices and spreads with discontinuities, observed at irregular trade times. The
[medium tutorial](../tutorials/medium.md) fits Merton-type log-price paths and compares the
learned distribution with held-out data, the same workflow used for scenario generation.

</div>

<div class="jx-card" markdown>

### :lucide-radio-tower: Sensors and event-driven logs

IoT and industrial sensors that report on change or with dropouts, so timestamps differ per
device. Regime changes such as machine states or switching set-points look like jumps between
levels. The [large tutorial](../tutorials/large.md) shows a regime-switching process in 8
dimensions.

</div>

<div class="jx-card" markdown>

### :lucide-leaf: Ecology and the physical sciences

Field measurements at uneven intervals (population counts, soil moisture, river gauges) where
continuous dynamics are interrupted by discrete events (storms, harvests, releases).

</div>

<div class="jx-card" markdown>

### :lucide-film: Discrete-state and image sequences

The paper's moving-box benchmark generates 16×16 video frames, with a U-Net generator and
coordinatewise jumps that move a box between pixels. See [Reproduction](../reproduction/index.md).

</div>

<div class="jx-card" markdown>

### :lucide-flask-conical: Methods research

Every component is a small, testable function: reference bridges, analytic jump moments,
losses, samplers. Use them to study generator matching, swap in new networks
(`jumpax.models.Model` is a plain Equinox module), or benchmark against the paper's baselines.

</div>

</div>

## What jumpax does *not* do (yet)

- **Conditional forecasting from a long observed history.** `generate` starts from an initial
  state; the network conditions on a short `memory` of *generated* states, not on a user-given
  past. You can still pass an initial state taken from real data.
- **Covariates.** The networks see time, state and memory only. Static covariates are not
  inputs yet.
- **Likelihoods.** Training is simulation-free regression, not maximum likelihood. Use
  sample-based metrics such as `jumpax.metrics.trajectory_mmd` to compare models.

Contributions in these directions are welcome. See [Contributing](../about/contributing.md).
