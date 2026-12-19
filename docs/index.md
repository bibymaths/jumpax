---
title: jumpax
description: Jump-diffusion generator matching for irregular time series in JAX.
hide:
  - navigation
  - toc
---

<div class="jx-hero" markdown>

![jumpax](assets/logo-wordmark.svg#only-light){ .jx-hero__logo }
![jumpax](assets/logo-wordmark-dark.svg#only-dark){ .jx-hero__logo }

# Jump-diffusion generator matching for irregular time series

<div class="jx-hero__tagline" markdown>

A JAX library that learns trajectories as a mix of continuous diffusion and
discrete jumps between irregularly spaced observations, following
Pfohl et al., *A Jump-Diffusion Framework for Irregular Time Series Generation*
([arXiv:2505.23215](https://arxiv.org/abs/2505.23215)).

</div>

<div class="jx-hero__actions" markdown>

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Tutorials](tutorials/index.md){ .md-button }
[:fontawesome-brands-github: GitHub](https://github.com/bibymaths/jumpax){ .md-button }

</div>

</div>

<div class="jx-grid" markdown>

<div class="jx-card" markdown>

### :lucide-calendar-clock: Irregular by design

Observation times can differ between trajectories and need not lie on a grid.
Training works in physical time on the observed intervals, with no resampling
or imputation step.

</div>

<div class="jx-card" markdown>

### :lucide-zap: Jumps and diffusion

Choose a pure diffusion, a pure jump process, coordinatewise jumps, or a
superposition of drift and jumps. Each is trained with a simulation-free
generator matching objective.

</div>

<div class="jx-card" markdown>

### :lucide-table-2: Structured outputs

Generated paths come back as typed containers with NumPy arrays, and export
to tidy pandas tables that plug straight into matplotlib or seaborn.

</div>

<div class="jx-card" markdown>

### :lucide-flask-conical: Reproducible benchmarks

The synthetic Black–Scholes and moving-box experiments from the paper are
available from the command line, with recorded configurations, seeds and
checkpoints.

</div>

</div>

## Install

=== "pip"

    ```bash
    pip install jumpax
    ```

=== "pip, with extras"

    ```bash
    # pandas export, matplotlib plotting and diffrax-based validation
    pip install "jumpax[all]"
    ```

jumpax requires Python 3.12 or newer. See [Installation](getting-started/installation.md)
for optional extras and development setups, then follow the
[Quickstart](getting-started/quickstart.md).

## Where to go next

- **New to the method?** [Jump-diffusion](concepts/jump-diffusion.md) explains
  the model, and [Data model](concepts/data-model.md) describes the inputs and outputs.
- **Want worked examples?** The [tutorials](tutorials/index.md) go from a handful
  of short synthetic trajectories to larger batches.
- **Making figures?** The [plotting guide](guides/plotting.md) shows how to go from
  generated paths to publication plots.
- **Checking the paper?** [Reproduction](reproduction/index.md) maps equations and
  tables to code and tests.

!!! note "Cite"

    If you use jumpax in your work, please cite both the software and the
    original paper. See [Citation](about/citation.md) for BibTeX entries.
