"""Smoke-test the tutorial scripts so the documentation never drifts from the library."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.slow
@pytest.mark.parametrize("script, figures", [
    ("tutorial_small.py", ["small-fan.png", "small-history.png", "small-marginals.png", "small-data-and-paths.png"]),
    ("tutorial_medium.py", ["medium-fan.png", "medium-paths-jumps.png", "medium-scores.png", "medium-history.png"]),
    ("tutorial_large.py", ["large-fans.png", "large-marginals.png", "large-paths.png"]),
    ("plotting_gallery.py", ["gallery-seaborn-facets.png", "gallery-summary-fan.png", "gallery-jumps.png",
                             "gallery-joint.png"]),
])
def test_example_quick_run(script, figures, tmp_path):
    if script == "plotting_gallery.py":
        pytest.importorskip("seaborn")
    env = {**os.environ, "MPLBACKEND": "Agg", "JAX_PLATFORMS": "cpu"}
    result = subprocess.run([sys.executable, str(EXAMPLES / script), "--output", str(tmp_path), "--quick"],
                            capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 0, result.stderr[-4000:]
    for name in figures:
        assert (tmp_path / name).stat().st_size > 10_000, name
