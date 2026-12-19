import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax import random

import jumpax
from jumpax import generators, rollout
from jumpax.paths import GeneratedPaths


def drifting(t, x, ctx):
    return generators.Dynamics(jnp.ones_like(x), 0.0, jnp.zeros((), dtype=x.dtype), lambda key: x)


def jumping(t, x, ctx):
    return generators.Dynamics(jnp.zeros_like(x), 0.0, jnp.array([4.0, 0.0], dtype=x.dtype),
                               lambda key: jnp.full_like(x, 5.0))


@pytest.fixture
def linear():
    result = rollout.glue(random.key(0), jnp.array([1.0]), [0.0, 0.25, 1.0], drifting, max_step=0.1,
                          memory=2, evaluation_times=[0.5, 0.75])
    return GeneratedPaths.from_rollout(result, coordinates=["x"])


@pytest.fixture
def jumps():
    result = jax_vmap_glue(random.split(random.key(3), 64))
    return GeneratedPaths.from_rollout(result, rollout.integration_grid([0.0, 0.5, 1.0], 0.05))


def jax_vmap_glue(keys):
    import jax

    grid = rollout.integration_grid([0.0, 0.5, 1.0], 0.05)
    values = jnp.zeros((len(keys), 1, 2))
    return jax.vmap(rollout._glue, in_axes=(0, 0, None, None, None, None))(
        keys, values, jnp.zeros(1), grid, jumping, rollout.identity)[0]


def test_from_rollout_flattens_unique_grid(linear):
    assert np.all(np.diff(linear.times) > 0)
    np.testing.assert_allclose(linear.observation_times, [0.0, 0.25, 1.0])
    assert {0.25, 0.5, 1.0} <= set(np.round(linear.times, 12))
    np.testing.assert_allclose(linear.values[0, :, 0], 1.0 + linear.times)
    assert not linear.jumped.any() and len(linear) == 1 and linear.dim == 1
    np.testing.assert_allclose(linear.at([0.5, 1.0])[0, :, 0], [1.5, 2.0])
    np.testing.assert_allclose(linear.at_observations()[0, :, 0], [1.0, 1.25, 2.0])
    with pytest.raises(ValueError, match="not on the simulation grid"):
        linear.at(0.333)
    with pytest.raises(ValueError, match="grid must have shape"):
        GeneratedPaths.from_rollout(rollout.glue(random.key(0), jnp.array([1.0]), [0.0, 1.0], drifting,
                                                 max_step=0.5), np.zeros((3, 3)))


def test_from_rollout_reads_batched_grid():
    result = jax_vmap_glue(random.split(random.key(4), 3))
    paths = GeneratedPaths.from_rollout(result)
    assert paths.values.shape[0] == 3 and np.all(np.diff(paths.times) > 0)


def test_boolean_column_selector_is_rejected(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("time,x\n0,1\n1,2\n")
    with pytest.raises(ValueError, match="must be a name or an integer"):
        jumpax.load_observations(table, time_column=True)


def test_factorized_jump_flags_align_with_states(jumps):
    assert jumps.jumped.shape == jumps.values.shape
    assert not jumps.jumped[:, 0].any() and not jumps.jumped[..., 1].any()
    jumped = jumps.jumped[..., 0]
    np.testing.assert_allclose(jumps.values[..., 0][jumped], 5.0)
    first = np.argmax(jumped, axis=1)
    has = jumped.any(axis=1)
    assert np.all(jumps.values[has, first[has] - 1, 0] == 0.0)
    counts = jumps.jump_counts()
    assert counts.shape == (64, 2) and counts[:, 1].sum() == 0 and counts[:, 0].sum() == jumped.sum()
    events = jumps.jump_events()
    assert len(events) == jumped.sum() and set(events.coordinate) == {"x0"}
    np.testing.assert_allclose(events.after, 5.0)


def test_thin_keeps_observations_and_jumps(jumps):
    thin = jumps.thin(7)
    assert set(np.round(jumps.observation_times, 12)) <= set(np.round(thin.times, 12))
    assert thin.times[-1] == jumps.times[-1]
    assert thin.jumped.any(axis=1)[:, 0].sum() == jumps.jumped.any(axis=1)[:, 0].sum()
    np.testing.assert_array_equal(jumps.thin(1).values, jumps.values)
    with pytest.raises(ValueError, match="positive integer"):
        jumps.thin(0)


def test_statistics_and_frames(jumps):
    np.testing.assert_allclose(jumps.mean(), jumps.values.mean(0))
    np.testing.assert_allclose(jumps.std(), jumps.values.std(0, ddof=1))
    assert jumps[:1].std().max() == 0
    q = jumps.quantiles((0.1, 0.9))
    assert q.shape == (2, len(jumps.times), 2) and np.all(q[0] <= q[1])
    long = jumps.to_frame()
    assert list(long.columns) == ["sample", "time", "coordinate", "value", "jumped"]
    assert len(long) == jumps.values.size and isinstance(long.coordinate.dtype, pd.CategoricalDtype)
    first = long[(long["sample"] == 3) & (long.coordinate == "x0")]
    np.testing.assert_allclose(first.value, jumps.values[3, :, 0])
    np.testing.assert_array_equal(first.jumped, jumps.jumped[3, :, 0])
    wide = jumps.to_frame(wide=True, include_jumps=False)
    assert list(wide.columns) == ["sample", "time", "x0", "x1"] and len(wide) == 64 * len(jumps.times)
    assert "jumped" in jumps.to_frame(wide=True)
    assert "jumped" not in jumps.to_frame(include_jumps=False)
    summary = jumps.summary_frame((0.05, 0.5))
    assert list(summary.columns) == ["time", "coordinate", "mean", "std", "q0.05", "q0.5"]
    np.testing.assert_allclose(summary[summary.coordinate == "x0"]["q0.5"], np.median(jumps.values[..., 0], 0))


def test_indexing_save_and_observations(jumps, linear, tmp_path):
    subset = jumps[[1, 4]]
    np.testing.assert_array_equal(subset.values, jumps.values[[1, 4]])
    assert len(jumps[2]) == 1 and len(jumps[jumps.jump_counts()[:, 0] > 0]) == (jumps.jump_counts()[:, 0] > 0).sum()
    for paths in (jumps, linear):
        paths.save(tmp_path / "paths.npz")
        loaded = GeneratedPaths.load(tmp_path / "paths.npz")
        np.testing.assert_array_equal(loaded.values, paths.values)
        np.testing.assert_array_equal(loaded.jumped, paths.jumped)
        assert loaded.coordinates == paths.coordinates
    observed = linear.to_observations()
    np.testing.assert_allclose(observed.values[0, :, 0], [1.0, 1.25, 2.0])
    np.testing.assert_allclose(linear.to_observations([0.0, 0.5]).times[0], [0.0, 0.5])


@pytest.mark.parametrize("kwargs, message", [
    (dict(times=[0.0, 0.0], values=np.zeros((1, 2, 1)), jumped=np.zeros((1, 2, 1))), "strictly increasing"),
    (dict(times=[0.0, 1.0], values=np.zeros((1, 3, 1)), jumped=np.zeros((1, 3, 1))), "values must have shape"),
    (dict(times=[0.0, 1.0], values=np.zeros((1, 2, 1)), jumped=np.zeros((1, 2, 2))), "same shape"),
    (dict(times=[0.0, 1.0], values=np.zeros((1, 2, 1)), jumped=np.zeros((1, 2, 1)), coordinates=["a", "b"]),
     "unique coordinate names"),
    (dict(times=[0.0, 1.0], values=np.zeros((1, 2, 1)), jumped=np.zeros((1, 2, 1)), coordinates=["time"]),
     "cannot reuse"),
])
def test_paths_validation(kwargs, message):
    kwargs.setdefault("observation_times", [0.0, 1.0])
    with pytest.raises(ValueError, match=message):
        GeneratedPaths(**kwargs)


def test_observations_structured_roundtrips(tmp_path):
    times = np.array([[0.0, 0.5, 1.0, 2.0], [0.0, 1.5, 3.0, 9.0]])
    values = np.arange(16, dtype=float).reshape(2, 4, 2)
    observed = jumpax.Observations.from_arrays(times, values, lengths=[4, 3])
    assert observed.num_trajectories == 2 and observed.dim == 2
    np.testing.assert_array_equal(observed.lengths, [4, 3])
    assert np.isinf(observed.times[1, 3])
    pieces = list(observed.trajectories())
    np.testing.assert_allclose(pieces[1][0], [0.0, 1.5, 3.0])

    long = observed.to_frame(["a", "b"])
    assert list(long.columns) == ["trajectory", "time", "coordinate", "value"] and len(long) == 14
    wide = observed.to_frame(["a", "b"], wide=True)
    assert list(wide.columns) == ["trajectory", "time", "a", "b"]
    shuffled = wide.sample(frac=1, random_state=0).sort_values("trajectory", kind="stable")
    again = jumpax.Observations.from_frame(shuffled, trajectory="trajectory")
    np.testing.assert_allclose(again.values, observed.values)
    np.testing.assert_allclose(again.times, observed.times)
    single = jumpax.Observations.from_frame(wide[wide.trajectory == 0], trajectory="missing", values=["b"])
    assert single.num_trajectories == 1 and single.dim == 1
    with pytest.raises(ValueError, match="at least one state column"):
        jumpax.Observations.from_frame(wide[["trajectory", "time"]], trajectory="trajectory")

    observed.save(tmp_path / "observed.npz")
    loaded = jumpax.load_observations(tmp_path / "observed.npz")
    np.testing.assert_allclose(loaded.values, observed.values)
    np.testing.assert_array_equal(loaded.lengths, observed.lengths)

    scalar = jumpax.Observations.from_arrays([0.0, 1.0, 2.0], np.zeros((5, 3)))
    assert scalar.dim == 1
    np.testing.assert_array_equal(scalar.subset(np.array([True, False, True, False, False])).lengths, [3, 3])
    train, rest = scalar.split(random.key(0), (0.6, 0.4))
    assert train.num_trajectories == 3 and rest.num_trajectories == 2
    for bad, message in ((dict(times=[0.0, 1.0], values=np.zeros(3)), "values must have shape"),
                         (dict(times=[0.0, 1.0, 2.0], values=np.zeros((2, 2))), "times must have shape"),
                         (dict(times=[0.0, 1.0], values=np.zeros((2, 2)), lengths=[1, 2]), "lengths")):
        with pytest.raises(ValueError, match=message):
            jumpax.Observations.from_arrays(**bad)
    with pytest.raises(ValueError, match="sum to one"):
        scalar.split(random.key(0), (0.5, 0.2))
    with pytest.raises(ValueError, match="at least one trajectory"):
        scalar.split(random.key(0), (0.95, 0.05))
