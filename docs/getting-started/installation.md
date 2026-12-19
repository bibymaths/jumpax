# Installation

jumpax supports Python 3.12, 3.13 and 3.14 on Linux, macOS and Windows.

=== "pip"

    ```bash
    pip install jumpax            # core: JAX, Equinox, Optax, NumPy, SciPy
    pip install "jumpax[all]"     # + pandas, matplotlib and diffrax
    ```

=== "uv"

    ```bash
    uv add jumpax --extra all
    ```

=== "pixi / conda-forge Python"

    ```bash
    pixi add python=3.14
    pixi add --pypi "jumpax[all]"
    ```

## Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `pandas` | pandas | `to_frame`, `summary_frame`, `jump_events`, `TrainingHistory.to_frame`, `Observations.from_frame` |
| `plot` | matplotlib | `jumpax.plotting`, `jumpax.figures` |
| `validation` | diffrax | Independent ODE/SDE checks in `jumpax.validation` and the test suite |
| `all` | all of the above | Tutorials and docs examples |

## Accelerators

jumpax runs wherever JAX runs. For NVIDIA GPUs install the matching JAX wheel, for example:

```bash
pip install "jax[cuda12]" jumpax
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other
platforms. Nothing in jumpax is CPU-specific.

## Precision

The paper experiments and most tutorials use 64-bit floats. Enable them **before** creating
any arrays:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

Float32 is faster and uses half the memory. The
[large tutorial](../tutorials/large.md) uses it. A `FittedModel` remembers which precision it
was trained in, and `FittedModel.load` refuses to load under the other setting.

## Development install

```bash
git clone https://github.com/bibymaths/jumpax
cd jumpax
pixi install            # Python 3.14 environment with test, lint and docs tools
pixi run test           # or: pixi run cov
pixi run docs-serve     # live documentation preview
```

With uv instead: `uv sync --group dev --all-extras && uv run pytest`. See
[Contributing](../about/contributing.md) for details.
