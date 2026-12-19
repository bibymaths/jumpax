# Contributing to jumpax

Thanks for taking the time to contribute. Bug reports, documentation fixes, new tutorials and code changes are all
welcome. By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

- Questions and ideas: [GitHub Discussions](https://github.com/bibymaths/jumpax/discussions)
- Bugs and feature requests: [GitHub Issues](https://github.com/bibymaths/jumpax/issues)
- Security problems: see [SECURITY.md](SECURITY.md). Please do not report them in public issues.

## Development setup

`jumpax` needs Python 3.12 or newer. Python 3.14 is the primary development version. You can work with either
[pixi](https://pixi.sh) or [uv](https://docs.astral.sh/uv/); both install the package in editable mode.

### With pixi

```bash
git clone https://github.com/bibymaths/jumpax.git
cd jumpax
pixi install            # Python 3.14 environment with all extras and dev tools
pixi run test           # run the test suite
pixi run cov            # tests with a coverage report (fails below 95 %)
pixi run lint           # ruff
pixi run docs           # build the documentation into site/
pixi run docs-serve     # live-reloading documentation preview
```

To check older interpreters, use the `py312` and `py313` environments, for example `pixi run -e py312 test`.

### With uv

```bash
git clone https://github.com/bibymaths/jumpax.git
cd jumpax
uv sync --group dev --all-extras    # creates .venv with test, lint and docs tools
uv run pytest                       # run the test suite
uv run pytest --cov=jumpax --cov-report=term-missing
uv run ruff check .
uv run zensical build --clean       # or: uv run zensical serve
```

Pick another interpreter with `uv sync --python 3.12 --group dev --all-extras`.

### Pre-commit hooks

The repository ships a [pre-commit](https://pre-commit.com) configuration (whitespace, YAML/TOML/JSON checks, ruff and
`pyproject.toml` validation). Install it once per clone:

```bash
pre-commit install          # pixi: pixi run pre-commit install / uv: uv run pre-commit install
pre-commit run --all-files  # run every hook against the whole tree
```

## Code style

- Linting uses [ruff](https://docs.astral.sh/ruff/) with the rules configured in `pyproject.toml` (line length 120,
  target Python 3.12). Run `ruff check --fix .` before you push. CI fails on any ruff error.
- Write type hints for public functions and keep public APIs documented with Google-style docstrings (`Args:`, `Returns:`). The API reference
  in the docs is generated from them.
- Numerical code should stay JAX-friendly: pure functions, no Python side effects inside `jit`/`vmap`/`scan`, and
  explicit PRNG keys instead of global random state.
- Keep dependencies light. New runtime dependencies need a good reason; optional features belong in an extra
  (`pandas`, `plot`, `validation`).

## Tests and coverage

- Tests live in `tests/` and run with `pytest`. Run on CPU, the full suite takes about four minutes.
- Every bug fix should come with a test that fails without the fix. New features need tests for their public behaviour.
- Coverage must stay at or above **95 %** for the `jumpax` package. `pyproject.toml` sets `fail_under = 95`, so
  `pixi run cov` and CI fail below that. CI posts the coverage table to the run's summary page and keeps
  `coverage.xml` as a downloadable artifact.
- Mark long-running numerical checks with `@pytest.mark.slow`. Keep problem sizes small and seeds fixed so tests are
  deterministic on CPU.
- CI sets `JAX_PLATFORMS=cpu`. Do the same locally if you have a GPU and want results that match CI.

## Documentation

The documentation is built with [Zensical](https://zensical.org). Its configuration is `zensical.toml` and the pages
are in `docs/`. It is published to <https://bibymaths.github.io/jumpax/> on every push to `main`.

```bash
pixi run docs-serve     # or: uv run zensical serve
pixi run docs           # or: uv run zensical build --clean   (output in site/)
```

Pull requests build the docs too, so broken pages or bad links show up before merge.

### Adding a tutorial

1. Write the page as Markdown in `docs/tutorials/`, named after what it teaches, for example
   `docs/tutorials/jump-heavy-trajectories.md`.
2. Add it to the `nav` in `zensical.toml`, next to the tutorials of similar size (small, medium, large trajectory
   collections).
3. Use the synthetic dataset generators that `jumpax` ships, with a fixed seed, so readers get the same numbers. State
   the problem size and roughly how long the code takes on a laptop CPU.
4. Show the structured outputs: use `Observations` / `GeneratedPaths` and their tidy pandas export, and plot from the
   tidy frame.
5. Code that takes more than a few seconds or makes figures belongs in a script in `examples/`. Render the figures
   with `pixi run docs-figures` (output in `docs/assets/figures/`), commit them, and embed them in the page. The docs
   build in CI does not retrain models.
6. Run `pixi run docs` and check the page locally before you open the pull request.

## Pull requests

1. Fork the repository and create a branch from `main` (`git switch -c fix-bridge-variance`).
2. Make focused commits with clear messages. One logical change per pull request is easiest to review.
3. Add an entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any user-visible change.
4. Push and open a pull request. The template will ask you to go through this checklist:
   - [ ] `ruff check .` passes
   - [ ] `pytest` passes and coverage is still at least 95 %
   - [ ] new behaviour has tests
   - [ ] public functions have docstrings, and the docs are updated where needed
   - [ ] the docs build (`zensical build --clean`)
   - [ ] `CHANGELOG.md` has an entry under `Unreleased`

CI runs lint, tests on Python 3.12, 3.13 and 3.14 (Linux, plus macOS and Windows on 3.14), a coverage upload, a
package build check and a docs build. All checks must pass before merge.

## Release process

Releases are made by the maintainer.

1. Bump `__version__` in `jumpax/__init__.py`. The package version is read from there by hatchling.
2. In `CHANGELOG.md`, move the `Unreleased` entries into a new `## [X.Y.Z] - YYYY-MM-DD` section and update the
   comparison links at the bottom.
3. Update `version` and `date-released` in `CITATION.cff`.
4. Open a pull request with these changes and merge it once CI is green.
5. Create a GitHub release with a tag `vX.Y.Z` on `main`. Publishing the release triggers
   `.github/workflows/release.yml`, which
   - builds the sdist and wheel and checks them with `twine check --strict`,
   - publishes them to PyPI through trusted publishing (no API token is stored in the repository),
   - attaches the distribution files to the GitHub release.
6. The GitHub–Zenodo integration archives the release on Zenodo and mints a DOI, using the metadata in
   `.zenodo.json`.

To try the release pipeline without touching PyPI, run the **Release** workflow by hand (`workflow_dispatch`). It
publishes to TestPyPI only.
