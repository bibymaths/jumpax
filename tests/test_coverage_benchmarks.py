"""Configuration, data and protocol error branches of the benchmark package."""

from dataclasses import replace

import equinox as eqx
import numpy as np
import pytest
from jax import random

from jumpax.benchmarks import black_scholes, moving_box, protocol, references, sde_matching


@pytest.mark.parametrize(
    ("arguments", "options", "error"),
    [
        (("lorenz", 1, 11, "jump"), {}, "Unknown dataset"),
        (("black-scholes", 1, 12, "jump"), {}, r"Observation count must be one of \(11, 26, 101\)"),
        (("moving-box", 256, 11, "jump"), {}, r"Observation count must be one of \(20, 30\)"),
        (("black-scholes", 1, 11, "neural-ode"), {}, "Unknown method"),
        (("black-scholes", 2, 11, "sde-matching"), {}, "SDE matching is reported only for the 1D"),
        (("moving-box", 256, 20, "sde-matching"), {}, "SDE matching is reported only for the 1D"),
        (("black-scholes", 1, 11, "tfm"), {"ablation": "no-memory"}, "ablations apply to 1D Black"),
        (("black-scholes", 2, 11, "jump"), {"ablation": "no-memory"}, "ablations apply to 1D Black"),
        (("moving-box", 256, 20, "jump"), {"ablation": "no-memory"}, "ablations apply to 1D Black"),
        (("black-scholes", 1, 26, "jump"), {"ablation": "less-smoothing"}, "smaller-smoothing ablation uses full"),
        (("black-scholes", 1, 101, "jump"), {"ablation": "other"}, "smaller-smoothing ablation uses full"),
    ],
)
def test_configuration_errors(arguments, options, error):
    with pytest.raises(ValueError, match=error):
        protocol.configurations(*arguments, **options)


def test_moving_box_configuration_forces_image_dimension():
    configs = protocol.configurations("moving-box", 1, 20, "jump")
    assert {c.dim for c in configs} == {256}
    assert [c.eta_squared for c in configs] == [0.01, 0.1, 1.0]
    assert {(c.width, c.max_step, c.memory) for c in configs} == {(32, 0.01, 6)}


@pytest.mark.parametrize("sizes", [(2, 2), (2, 2, 2, 2), (2, 0, 2), (-1, 2, 2)])
def test_make_splits_requires_three_positive_sizes(sizes):
    config = protocol.configurations("black-scholes", 1, 11, "jump")[0]
    with pytest.raises(ValueError, match="Provide positive train, validation, and test sizes"):
        protocol.make_splits(config, 0, sizes)


def test_generator_and_subsample_arguments():
    for n, dim in ((0, 1), (2, 3), (2, 0)):
        with pytest.raises(ValueError, match="positive number of trajectories and dimension 1 or 2"):
            black_scholes.generate(random.key(0), n, dim)
    paths = black_scholes.generate(random.key(0), 2, 1)
    for count in (10, 102):
        with pytest.raises(ValueError, match="observation count must be 11, 26 or 101"):
            black_scholes.subsample(random.key(1), paths, count)
        with pytest.raises(ValueError, match="observation count must be 11, 26 or 101"):
            black_scholes.bridge_times(count)
    np.testing.assert_array_equal(black_scholes.bridge_times(11), np.linspace(0.0, 1.0, 11))
    with pytest.raises(ValueError, match="Expected a positive number of trajectories"):
        moving_box.generate(random.key(0), 0)
    videos = moving_box.generate(random.key(0), 2)
    with pytest.raises(ValueError, match="Moving-box observation count must be 20 or 30"):
        moving_box.subsample(random.key(1), videos, 25)
    full = moving_box.subsample(random.key(1), videos, 30)
    np.testing.assert_array_equal(full.times, np.broadcast_to(np.arange(30.0), (2, 30)))
    np.testing.assert_array_equal(full.values, videos.reshape(2, 30, 256))


def test_references_without_published_cells():
    box = protocol.configurations("moving-box", 256, 20, "jump")
    assert [references.reference(c) is None for c in box] == [True, False, True]
    factorized = next(c for c in box if c.eta_squared == 0.1)
    assert references.reference(replace(factorized, method="factorized")) == {
        "table": "S3", "mmd_mean": 0.0896, "reported_spread": 0.0347}
    bs = protocol.configurations("black-scholes", 1, 26, "jump")[0]
    assert references.reference(replace(bs, method="factorized")) is None
    assert references.reference(replace(bs, dim=2, method="sde-matching")) is None
    assert references.reference(replace(bs, method="tfm"), "no-memory") is None
    assert references.reference(replace(bs, dim=2, method="factorized")) == {
        "table": "2", "mmd_mean": 0.026, "reported_spread": 0.0084}


def test_sde_matching_checkpoint_round_trip(tmp_path):
    config = protocol.configurations("black-scholes", 1, 11, "sde-matching")[0]
    latent = sde_matching.LatentSDE(random.key(42), 1)
    path = tmp_path / "latent.eqx"
    eqx.tree_serialise_leaves(path, (None, None, latent))
    checkpoint = protocol.load_checkpoint(path, config, epoch=7, validation=0.25)
    assert checkpoint.drift is None and checkpoint.jump is None
    assert (checkpoint.epoch, checkpoint.validation) == (7, 0.25)
    assert eqx.tree_equal(checkpoint.latent, latent)
    # The loader starts from a fixed scaffold, so the restored weights are the saved ones.
    assert not eqx.tree_equal(sde_matching.LatentSDE(random.key(0), 1), latent)


def test_bridge_checkpoint_round_trip_for_jump_models(tmp_path):
    config = replace(protocol.configurations("black-scholes", 2, 11, "jump")[0], width=4, depth=1)
    drift, jump = protocol._components(config, random.key(3))
    assert drift is None and jump.mode == "full"
    path = tmp_path / "jump.eqx"
    eqx.tree_serialise_leaves(path, (drift, jump, None))
    checkpoint = protocol.load_checkpoint(path, config)
    assert eqx.tree_equal(checkpoint.jump, jump) and checkpoint.drift is None and checkpoint.latent is None
    assert checkpoint.epoch == 0 and np.isnan(checkpoint.validation)


def _tiny(method="diffusion", **changes):
    config = protocol.configurations("black-scholes", 1, 11, method, ablation="no-memory")[0]
    return replace(config, epochs=1, batch_size=2, width=4, depth=1, **changes)


@pytest.mark.parametrize("field", ["epochs", "batch_size", "learning_rate", "max_step"])
def test_fit_requires_positive_settings(field):
    config = replace(_tiny(), **{field: 0})
    with pytest.raises(ValueError, match="Epochs, batch size, learning rate and max step must be positive"):
        protocol.fit(config, None, 0)


def test_fit_rejects_nonfinite_validation(monkeypatch):
    config = _tiny()
    split = protocol.make_splits(config, 3, (2, 2, 2))
    monkeypatch.setattr(protocol, "evaluate", lambda *args: {"mmd": np.nan})
    with pytest.raises(FloatingPointError, match="Nonfinite validation loss at epoch 1"):
        protocol.fit(config, split, 0)


def test_fit_checks_trajectory_lengths():
    config = replace(protocol.configurations("moving-box", 256, 20, "jump")[0], memory=25)
    videos = moving_box.generate(random.key(0), 2)
    observed = moving_box.subsample(random.key(1), videos, 20)
    split = protocol.Splits(observed, observed, videos, videos)
    with pytest.raises(ValueError, match="no eligible complete-memory training interval"):
        protocol.fit(config, split, 0)


def test_run_requires_seeds_and_a_reportable_candidate(monkeypatch):
    configs = protocol.configurations("black-scholes", 1, 11, "jump")
    split = protocol.Splits(None, None, None, None)
    with pytest.raises(ValueError, match="At least one training seed is required"):
        protocol.run(configs, split, [])
    fitted = []
    monkeypatch.setattr(protocol, "fit",
                        lambda config, data, seed: fitted.append(seed) or protocol.Checkpoint(None, None, None, 1, 0.5))
    with pytest.raises(ValueError, match="No candidate matched the requested reporting noise setting"):
        protocol.run(configs, split, [0, 1], report_eta_squared=0.5)
    assert len(fitted) == 2 * len(configs)

