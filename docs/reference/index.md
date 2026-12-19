# API reference

The reference is generated from the docstrings in the source code. Modules fall
into three groups.

## High-level

Start here. These modules cover the everyday workflow: load or simulate data,
fit a model, generate paths and plot them.

| Module | Purpose |
|---|---|
| [`jumpax.api`](api.md) | `fit` a model to observations and `generate` new paths. |
| [`jumpax.paths`](paths.md) | `GeneratedPaths`, an array container with summaries and tidy pandas export. |
| [`jumpax.datasets`](datasets.md) | Synthetic irregular trajectories for examples and tutorials. |
| [`jumpax.plotting`](plotting.md) | Plotting helpers in the jumpax palette. |
| [`jumpax.data`](data.md) | `load_observations` for CSV, TXT, NPY and NPZ inputs. |

## Core

The building blocks behind the high-level API. Each module follows a part of
the paper, and the docstrings name the equations they implement.

| Module | Purpose |
|---|---|
| [`jumpax.training`](training.md) | Padded `Observations`, bridge batches and optimiser steps. |
| [`jumpax.bridges`](bridges.md) | Reference Gaussian bridge, conditional drift, jump rate and destination. |
| [`jumpax.generators`](generators.md) | Composing and applying drift and jump generators. |
| [`jumpax.models`](models.md) | Equinox networks for the drift and the Gaussian rate kernel. |
| [`jumpax.losses`](losses.md) | Drift regression and jump matching objectives. |
| [`jumpax.moments`](moments.md) | Truncated-Gaussian moments of the jump destination. |
| [`jumpax.sampling`](sampling.md) | One simulation step and interval simulation (Algorithm 1). |
| [`jumpax.rollout`](rollout.md) | Rollouts over observation intervals (Algorithm 2). |
| [`jumpax.metrics`](metrics.md) | Trajectory MMD. |
| [`jumpax.validation`](validation.md) | Independent checks of generators, forward equations and bounds. |
| [`jumpax.figures`](figures.md) | Paper-style figures. |

## Benchmarks

The experiments from the paper. The `jumpax` command-line tool drives them.

| Module | Purpose |
|---|---|
| [`jumpax.benchmarks.protocol`](benchmarks/protocol.md) | Configurations, splits, checkpoint selection and full runs. |
| [`jumpax.benchmarks.black_scholes`](benchmarks/black_scholes.md) | Synthetic Black–Scholes data and subsampling. |
| [`jumpax.benchmarks.moving_box`](benchmarks/moving_box.md) | Moving-box videos and box-validity diagnostics. |
| [`jumpax.benchmarks.sde_matching`](benchmarks/sde_matching.md) | Latent SDE matching baseline. |
