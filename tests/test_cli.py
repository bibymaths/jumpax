"""End-to-end checks of the benchmark command line on tiny configurations."""

import json
import subprocess
import sys

import jax
import numpy as np
import pytest
from jax import random

from jumpax.benchmarks import cli, protocol
from jumpax.metrics import GEOMLOSS_TENSORIZED_DISTANCE_FLOOR

SMOKE = ["black-scholes", "--dim", "1", "--observations", "11", "--epochs", "1", "--width", "4",
         "--split-sizes", "2", "2", "2", "--step-size", "0.05"]


@pytest.fixture
def invoke(monkeypatch):
    """Run cli.main with the given arguments and restore the global precision flag."""
    original = jax.config.jax_enable_x64

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["jumpax", *map(str, args)])
        cli.main()

    yield call
    jax.config.update("jax_enable_x64", original)


def test_diffusion_smoke_run_writes_a_reproducible_manifest(invoke, tmp_path, capsys):
    output = tmp_path / "run"
    invoke(*SMOKE, "--method", "diffusion", "--seeds", 0, 1, "--eta-squared", 1, "--output", output)
    assert "across 2 seed(s)" in capsys.readouterr().out
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest) == {
        "source", "float64", "versions", "data_seed", "split_sizes", "ablation", "configuration",
        "candidates", "runs", "paper_comparison", "metric", "test_mmd_mean", "test_mmd_sample_std",
    }
    assert manifest["source"] == "arXiv:2505.23215v2"
    assert manifest["float64"] is True
    assert set(manifest["versions"]) == {"jax", "equinox", "optax", "numpy", "scipy"}
    assert manifest["data_seed"] == 2026 and manifest["split_sizes"] == [2, 2, 2]
    assert manifest["ablation"] is None
    config = manifest["configuration"]
    # Command-line overrides reach the configuration; --step-size sets max_step.
    assert (config["method"], config["epochs"], config["width"], config["max_step"]) == ("diffusion", 1, 4, 0.05)
    assert (config["eta_squared"], config["alpha"], config["uniform_pairs"]) == (1.0, 1.0, False)
    assert [c["configuration"] for c in manifest["candidates"]] == [config]
    assert [r["seed"] for r in manifest["candidates"][0]["validation"]] == [0, 1]
    assert manifest["paper_comparison"] == {"table": "1", "mmd_mean": 0.0076, "reported_spread": 0.0015}
    assert manifest["metric"] == {"name": "negative-Euclidean half-energy",
                                  "distance_floor": GEOMLOSS_TENSORIZED_DISTANCE_FLOOR}
    runs = manifest["runs"]
    assert [(r["seed"], r["epoch"]) for r in runs] == [(0, 1), (1, 1)]
    mmd = [r["mmd"] for r in runs]
    assert np.all(np.isfinite(mmd))
    assert manifest["test_mmd_mean"] == pytest.approx(np.mean(mmd))
    assert manifest["test_mmd_sample_std"] == pytest.approx(np.std(mmd, ddof=1))

    # The checkpoints restore through the documented loader and reproduce the test scores.
    settings = protocol.Config(**config)
    split = protocol.make_splits(settings, manifest["data_seed"], manifest["split_sizes"])
    for run in runs:
        path = output / f"seed-{run['seed']}.eqx"
        assert path.stat().st_size > 0
        checkpoint = protocol.load_checkpoint(path, settings, epoch=run["epoch"], validation=run["validation"])
        assert checkpoint.jump is None and checkpoint.latent is None
        assert checkpoint.drift.mode == "drift" and checkpoint.epoch == 1
        result = protocol.evaluate(checkpoint, settings, random.fold_in(random.key(run["seed"]), 404),
                                   split.test_full)
        assert result["mmd"] == pytest.approx(run["mmd"], rel=1e-10)


def test_single_superposition_weight_with_uniform_pairs(invoke, tmp_path):
    output = tmp_path / "superposition"
    invoke(*SMOKE, "--method", "superposition", "--alpha", 0.4, "--eta-squared", 1, "--seeds", 3,
           "--uniform-pairs", "--batch-size", 1, "--output", output)
    manifest = json.loads((output / "manifest.json").read_text())
    config = manifest["configuration"]
    assert (config["alpha"], config["eta_squared"], config["batch_size"], config["uniform_pairs"]) == (
        0.4, 1.0, 1, True)
    assert len(manifest["candidates"]) == 1
    assert manifest["paper_comparison"] == {"table": "1", "mmd_mean": 0.0065, "reported_spread": 0.0030}
    assert manifest["test_mmd_sample_std"] is None
    assert [run["seed"] for run in manifest["runs"]] == [3]
    checkpoint = protocol.load_checkpoint(output / "seed-3.eqx", protocol.Config(**config))
    assert checkpoint.drift.mode == "drift" and checkpoint.jump.mode == "factorized"
    assert np.isnan(checkpoint.validation)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--method", "diffusion", "--alpha", "0.4"], "--alpha requires superposition"),
        (["--method", "superposition", "--alpha", "1"], "--alpha requires superposition"),
        (["--method", "jump", "--eta-squared", "0"], "--eta-squared requires a positive finite"),
        (["--method", "jump", "--eta-squared", "nan"], "--eta-squared requires a positive finite"),
        (["--method", "sde-matching", "--eta-squared", "1"], "--eta-squared requires a positive finite"),
        (["--method", "jump", "--seeds", "1", "1"], "--seeds must be unique"),
    ],
)
def test_argument_errors_exit_before_training(invoke, tmp_path, capsys, arguments, message):
    output = tmp_path / "unused"
    with pytest.raises(SystemExit) as raised:
        invoke(*SMOKE, *arguments, "--output", output)
    assert raised.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_configuration_errors_propagate(invoke, tmp_path):
    with pytest.raises(ValueError, match="Observation count must be one of"):
        invoke("black-scholes", "--observations", 12, "--method", "jump", "--output", tmp_path / "x")


def test_existing_output_directory_is_not_overwritten(invoke, tmp_path):
    output = tmp_path / "taken"
    output.mkdir()
    (output / "keep.txt").write_text("existing")
    with pytest.raises(FileExistsError):
        invoke(*SMOKE, "--method", "diffusion", "--eta-squared", 1, "--seeds", 0, "--output", output)
    assert [p.name for p in output.iterdir()] == ["keep.txt"]


def test_module_help():
    result = subprocess.run([sys.executable, "-m", "jumpax.benchmarks.cli", "--help"],
                            capture_output=True, text=True, check=True, timeout=120)
    assert "Reproducible command-line entry point" in result.stdout
    for option in ("--observations", "--method", "--step-size", "--eta-squared", "--output"):
        assert option in result.stdout
