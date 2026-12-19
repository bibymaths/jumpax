# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation

- Zenodo DOI for the software (concept DOI 10.5281/zenodo.25426383; version 0.1.0: 10.5281/zenodo.25426384) in the README badge, `CITATION.cff`
  and the citation page.

## [0.1.0] - 2026-12-19

First public release.

### Added

- Renamed the project from the `pfohl2026` reproduction code to `jumpax`, with a single import name, distribution name
  and command-line entry point.
- High-level `fit` / `generate` API for training a jump-diffusion generator-matching model on irregular time series and
  sampling new trajectories from it.
- Structured `Observations` and `GeneratedPaths` containers for model input and output, with array access and tidy
  (long-format) pandas export for downstream plotting.
- Synthetic dataset generators for small, medium and large trajectory collections.
- Plotting helpers for observed and generated paths.
- Zensical documentation site with use cases and tutorials, published at <https://bibymaths.github.io/jumpax/>.
- PyPI packaging with a hatchling build backend and optional extras (`pandas`, `plot`, `validation`, `all`).
- Continuous integration: lint, tests with coverage of at least 95 %, distribution checks, documentation deployment,
  and trusted publishing to PyPI with Zenodo archiving.
- Support for Python 3.12, 3.13 and 3.14.
- Implementation based on Pfohl et al. (2026), "A Jump-Diffusion Framework for Irregular Time Series Generation",
  [arXiv:2505.23215v2](https://arxiv.org/abs/2505.23215v2).

[Unreleased]: https://github.com/bibymaths/jumpax/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/bibymaths/jumpax/releases/tag/v0.1.0
