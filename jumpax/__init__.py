"""Jump-diffusion generator matching for irregular time series in JAX.

The high-level workflow is::

    import jumpax
    observations = jumpax.load_observations("trajectories.csv")
    model = jumpax.fit(observations, method="superposition", epochs=200)
    paths = jumpax.generate(model, key, initial, times, num_samples=512)
    frame = paths.to_frame()  # tidy pandas table for plotting
"""

__version__ = "0.1.0"

from . import datasets
from .api import FitConfig, FittedModel, TrainingHistory, fit, generate
from .bridges import Bridge
from .data import load_observations
from .paths import GeneratedPaths
from .training import Observations

__all__ = [
    "Bridge",
    "FitConfig",
    "FittedModel",
    "GeneratedPaths",
    "Observations",
    "TrainingHistory",
    "__version__",
    "datasets",
    "fit",
    "generate",
    "load_observations",
]
