import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

import jumpax
from jumpax import api, datasets
from jumpax.sampling import InvalidJumpProbability

TIMES = np.linspace(0.0, 1.0, 21)
TINY = dict(epochs=3, width=8, depth=1, batch_size=8)


@pytest.fixture(scope="module")
def observations():
    paths = datasets.ornstein_uhlenbeck(random.key(0), 24, TIMES, theta=2.0, sigma=0.4, x0=0.5)
    return datasets.irregular_observations(random.key(1), TIMES, paths, min_observations=4, max_observations=9)


@pytest.fixture(scope="module")
def superposition(observations):
    validation = observations.subset(np.arange(6))
    calls = []
    model = jumpax.fit(observations, method="superposition", alpha=0.4, validation=validation,
                       coordinates=["level"], callback=lambda epoch, losses: calls.append((epoch, losses)), **TINY)
    return model, calls


def test_config_validation_and_sde_weight():
    assert api.FitConfig(method="diffusion").sde_weight == 1
    assert api.FitConfig(method="jump").sde_weight == 0
    assert api.FitConfig(method="factorized").sde_weight == 0
    assert api.FitConfig(method="superposition", alpha=0.3).sde_weight == 0.3
    with pytest.raises(ValueError, match="method must be one of"):
        api.FitConfig(method="tfm")
    with pytest.raises(ValueError, match="alpha strictly between"):
        api.FitConfig(method="superposition", alpha=1.0)
    with pytest.raises(ValueError, match="epochs must be positive"):
        api.FitConfig(epochs=0)
    with pytest.raises(ValueError, match="learning_rate must be positive"):
        api.FitConfig(learning_rate=float("nan"))
    with pytest.raises(ValueError, match="nonnegative"):
        api.FitConfig(memory=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        api.FitConfig(rho_squared=-1.0)


def test_fit_history_validation_selection_and_callback(superposition):
    model, calls = superposition
    history = model.history
    np.testing.assert_array_equal(history.epoch, [1, 2, 3])
    assert np.all(np.isfinite(history.drift_loss)) and np.all(np.isfinite(history.jump_loss))
    assert model.best_epoch == int(np.argmin(history.validation_loss)) + 1
    assert [epoch for epoch, _ in calls] == [1, 2, 3]
    assert calls[-1][1]["validation"] == history.validation_loss[-1]
    assert model.drift is not None and model.jump is not None and model.jump.mode == "factorized"
    wide = history.to_frame()
    assert list(wide.columns) == ["epoch", "drift_loss", "jump_loss", "validation_loss"]
    long = history.to_frame(wide=False)
    assert set(long["loss"]) == {"drift_loss", "jump_loss", "validation_loss"} and len(long) == 9


def test_fit_methods_select_components(observations):
    diffusion = jumpax.fit(observations, method="diffusion", epochs=1, width=8, depth=1)
    assert diffusion.jump is None and diffusion.drift.mode == "drift"
    assert np.isnan(diffusion.history.jump_loss).all() and np.isnan(diffusion.history.validation_loss).all()
    assert diffusion.best_epoch == 1
    config = api.FitConfig(method="jump", epochs=1, width=8, depth=1, memory=0)
    jump = jumpax.fit(observations, config)
    assert jump.drift is None and jump.jump.mode == "full" and jump.config.memory == 0
    paths = jump.generate(random.key(3), [0.5], [0.0, 0.5, 1.0], num_samples=4, max_step=0.05)
    assert paths.values.shape == (4, 21, 1)


def test_fit_rejects_bad_inputs(observations):
    three = jumpax.Observations.from_arrays(TIMES, np.zeros((4, 21, 3)))
    with pytest.raises(ValueError, match="dimension 1 or 2"):
        jumpax.fit(three, method="jump", epochs=1)
    with pytest.raises(ValueError, match="training state dimension"):
        jumpax.fit(observations, validation=three, epochs=1)
    huge = jumpax.Observations.from_arrays(TIMES, np.full((4, 21, 1), 1e300))
    with pytest.raises(FloatingPointError, match="nonfinite training loss"):
        jumpax.fit(huge, method="diffusion", epochs=1, width=4, depth=1)


def test_generate_shapes_labels_chunking_and_errors(superposition):
    model, _ = superposition
    key = random.key(11)
    schedule = np.array([0.0, 0.3, 1.0])
    evaluation = np.linspace(0.0, 1.0, 11)
    paths = jumpax.generate(model, key, jnp.array([0.5]), schedule, num_samples=6, max_step=0.05,
                            evaluation_times=evaluation)
    assert paths.names == ["level"]
    assert paths.values.shape[0] == 6 and paths.values.shape[-1] == 1
    np.testing.assert_allclose(paths.observation_times, schedule)
    assert set(np.round(evaluation, 12)) <= set(np.round(paths.times, 12))
    np.testing.assert_allclose(paths.values[:, 0, 0], 0.5)
    chunked = jumpax.generate(model, key, np.full((6, 1), 0.5), schedule, max_step=0.05,
                              evaluation_times=evaluation, batch_size=4, coordinates=["other"])
    np.testing.assert_allclose(chunked.values, paths.values)
    np.testing.assert_array_equal(chunked.jumped, paths.jumped)
    assert chunked.names == ["other"]
    default_step = jumpax.generate(model, key, [0.5], schedule, num_samples=2)
    assert len(default_step.times) == 501
    with pytest.raises(ValueError, match="num_samples >= 1"):
        jumpax.generate(model, key, [0.5], schedule)
    with pytest.raises(ValueError, match="must match"):
        jumpax.generate(model, key, np.zeros((3, 1)), schedule, num_samples=2)
    with pytest.raises(ValueError, match="1 coordinates"):
        jumpax.generate(model, key, np.zeros((3, 2)), schedule)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        jumpax.generate(model, key, [0.5], schedule, num_samples=2, batch_size=0)
    with pytest.raises(InvalidJumpProbability, match="Invalid h \\* rate"):
        jumpax.generate(model, key, [0.5], [0.0, 1e6], num_samples=2, max_step=1e6)


def test_save_load_roundtrip(superposition, tmp_path):
    model, _ = superposition
    directory = model.save(tmp_path / "model")
    record = json.loads((directory / "config.json").read_text())
    assert record["dim"] == 1 and record["coordinates"] == ["level"] and record["float64"] is True
    restored = api.FittedModel.load(directory)
    assert restored.config == model.config and restored.best_epoch == model.best_epoch
    np.testing.assert_array_equal(restored.history.validation_loss, model.history.validation_loss)
    a = model.generate(random.key(5), [0.5], TIMES, num_samples=3, max_step=0.05)
    b = restored.generate(random.key(5), [0.5], TIMES, num_samples=3, max_step=0.05)
    np.testing.assert_array_equal(a.values, b.values)
    assert b.names == ["level"]

    no_history = api.FittedModel(model.drift, model.jump, model.config, 1)
    bare = api.FittedModel.load(no_history.save(tmp_path / "bare"))
    assert bare.history is None and bare.coordinates is None

    record["float64"] = False
    (directory / "config.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="jax_enable_x64"):
        api.FittedModel.load(directory)


def test_generator_matches_models_generator(superposition):
    model, _ = superposition
    engine = model.generator()
    ctx = jumpax.training.Context(jnp.full((2, 1), 0.5), jnp.zeros(2), 1.0, 0.0)
    dynamics = engine(jnp.asarray(0.25), jnp.array([0.4]), ctx)
    assert dynamics.eta == pytest.approx(0.4**0.5)
    assert np.all(np.asarray(dynamics.rate) > 0)
    assert jax.numpy.shape(dynamics.destination(random.key(0))) == (1,)
