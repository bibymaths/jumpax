<p align="center">
  <img src="https://raw.githubusercontent.com/bibymaths/jumpax/main/docs/assets/logo-wordmark.svg" alt="jumpax" width="320">
</p>

<p align="center">
  <b>Jump-diffusion generator matching for irregular time series in JAX</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/jumpax/"><img alt="PyPI" src="https://img.shields.io/pypi/v/jumpax?color=126c85"></a>
  <a href="https://pypi.org/project/jumpax/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/jumpax?color=126c85"></a>
  <a href="https://github.com/bibymaths/jumpax/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/bibymaths/jumpax/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/bibymaths/jumpax/actions/workflows/ci.yml"><img alt="Coverage gate: 95%" src="https://img.shields.io/badge/coverage-%E2%89%A595%25%20enforced-4f9d69"></a>
  <a href="https://bibymaths.github.io/jumpax/"><img alt="Docs" src="https://img.shields.io/badge/docs-zensical-e07a3f"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-765195"></a>
  <a href="https://arxiv.org/abs/2505.23215v2"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2505.23215-b31b1b"></a>
  <a href="https://doi.org/10.5281/zenodo.25426383"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25426383.svg"></a>
</p>

jumpax learns stochastic processes from trajectories observed at **irregular, trajectory-specific
times**. Between observations, paths move by a learned **drift–diffusion**, by learned **jumps**,
or by a superposition of both. Training is simulation-free generator matching against analytic
Gaussian bridges, following Pfohl et al. (2026),
[*A Jump-Diffusion Framework for Irregular Time Series Generation*](https://arxiv.org/abs/2505.23215v2).

- **Irregular by design.** Each trajectory has its own observation times; no resampling or imputation.
- **Four generators.** `diffusion`, `jump` (full covariance), `factorized` (coordinatewise) and `superposition`.
- **Structured outputs.** Typed containers of NumPy arrays with tidy pandas exports for matplotlib and seaborn.
- **Reproducible.** The paper's Black–Scholes and moving-box benchmarks ship as a CLI with manifests and checkpoints.
- **Tested.** Equation-level checks against independent quadrature, autodiff and diffrax; coverage above 95%.

## Install

```bash
pip install jumpax            # core
pip install "jumpax[all]"     # + pandas, matplotlib, diffrax
```

Python 3.12–3.14. For GPUs, install the matching `jax[cuda12]` wheel.

## Quickstart

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from jax import random
import jumpax
from jumpax import datasets, plotting

grid = np.linspace(0.0, 1.0, 51)
truth = datasets.merton_jump_diffusion(random.key(0), 200, grid, volatility=0.3, jump_rate=2.0, jump_std=0.5)
observations = datasets.irregular_observations(random.key(1), grid, truth, min_observations=5, max_observations=12)

model = jumpax.fit(observations, method="superposition", eta_squared=0.2, epochs=150)
paths = model.generate(random.key(2), [0.0], np.linspace(0, 1, 6), num_samples=500,
                       max_step=0.005, evaluation_times=grid)

paths.to_frame()        # tidy table: sample, time, coordinate, value, jumped
paths.summary_frame()   # time, coordinate, mean, std, quantiles: ready for fan charts
plotting.plot_fan(paths, reference=(grid, np.asarray(truth)))
```

Your own data: `jumpax.load_observations("data.csv")` (CSV, TXT, NPY, NPZ) or
`jumpax.Observations.from_frame(df, time="t", trajectory="id")`.

<p align="center">
  <img src="https://raw.githubusercontent.com/bibymaths/jumpax/main/docs/assets/figures/medium-fan.png" alt="Generated versus held-out quantiles" width="760">
</p>

## Documentation

**https://bibymaths.github.io/jumpax/**

- [Quickstart](https://bibymaths.github.io/jumpax/getting-started/quickstart/) and [concepts](https://bibymaths.github.io/jumpax/concepts/jump-diffusion/)
- Tutorials for [small](https://bibymaths.github.io/jumpax/tutorials/small/), [medium](https://bibymaths.github.io/jumpax/tutorials/medium/) and [large](https://bibymaths.github.io/jumpax/tutorials/large/) synthetic datasets
- [Plotting guide](https://bibymaths.github.io/jumpax/guides/plotting/) with matplotlib, pandas and seaborn recipes
- [Reproducing the paper](https://bibymaths.github.io/jumpax/reproduction/) and the [equation-to-code traceability](https://bibymaths.github.io/jumpax/reproduction/traceability/)

## Reproduce the paper

```bash
jumpax black-scholes --dim 1 --observations 26 --method superposition --output work/table-1-sup-26
jumpax moving-box --observations 20 --method superposition --output work/table-s3-sup-20
```

## Contributing and citation

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). If you use jumpax, please cite the software
([CITATION.cff](CITATION.cff), DOI [10.5281/zenodo.25426383](https://doi.org/10.5281/zenodo.25426383)) and the paper:

```bibtex
@misc{pfohl2026jump,
  title         = {A Jump-Diffusion Framework for Irregular Time Series Generation},
  author        = {Pfohl, O. and Chemseddine, J. and Hagemann, P. and Steidl, G. and Wald, C. and Jahn, T.},
  year          = {2026},
  eprint        = {2505.23215},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2505.23215}
}
```

jumpax is an independent implementation; the paper's authors did not publish their experiment
code. Released under the [MIT License](LICENSE).
