import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jumpax import load_observations, training
from jumpax.models import Model

PAIRS = [([0.0, 0.4, 1.0], [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]), ([0.0, 1.0], [[6.0, 7.0], [8.0, 9.0]])]
ROWS = [[4, 0.4, 2, 3], [5, 1, 8, 9], [4, 0, 1, 2], [5, 0, 6, 7], [4, 1, 3, 4]]


@pytest.mark.parametrize("suffix", ["csv", "txt", "npy", "npz"])
def test_formats_return_the_training_observations(tmp_path, suffix):
    path = tmp_path / f"trajectories.{suffix}"
    options = {}
    if suffix == "csv":
        path.write_text(
            "trajectory_id,time,x,y\n"
            + "\n".join(
                ",".join(map(str, ["first, quoted" if row[0] == 4 else "other", *row[1:]])).replace(
                    "first, quoted", '"first, quoted"'
                )
                for row in ROWS
            )
        )
    elif suffix == "txt":
        np.savetxt(path, ROWS, header="trajectory time x y")
        options = {"trajectory_column": 0, "time_column": 1}
    elif suffix == "npy":
        np.save(path, ROWS)
        options = {"trajectory_column": 0, "time_column": 1}
    else:
        np.savez_compressed(
            path,
            times=[[0.0, 0.4, 1.0], [0.0, 1.0, np.nan]],
            values=[PAIRS[0][1], PAIRS[1][1] + [[np.nan, np.nan]]],
            lengths=[3, 2],
        )

    actual = load_observations(path, **options)
    assert isinstance(actual, training.Observations)
    expected = training.pad_observations(PAIRS)
    for observed, wanted in zip(actual, expected):
        np.testing.assert_array_equal(observed, wanted)
    training.validate_observations(actual, 2)
    batch = training.sample_batch(jax.random.key(20), actual, eta=0.3, rho=0.1, memory=2)
    assert batch.x.shape == (2, 2)
    assert jnp.all(jnp.isfinite(batch.x))
    assert jnp.all((batch.t >= batch.bridge.t0) & (batch.t < batch.bridge.t1))
    assert jnp.all(jnp.isfinite(batch.ctx.times))


def test_loaded_data_reaches_the_training_step(tmp_path):
    path = tmp_path / "simple.csv"
    path.write_text("subject,day,label,y,x\na,2,ignored,8,3\na,1,ignored,4,1\n")
    dataset = load_observations(
        path, time_column="day", trajectory_column="subject", value_columns=["x", "y"]
    )
    np.testing.assert_array_equal(dataset.values[0], [[1, 4], [3, 8]])
    batch = training.sample_batch(jax.random.key(1), dataset, eta=0.3, rho=0.1, memory=2)
    model = Model(jax.random.key(10), 2, 2, "drift", width=4, depth=1)
    opt, state = training.initialise_adam(model, 1e-3)
    updated, _, loss = training.step(model, state, batch, opt)
    assert np.isfinite(loss)
    assert not eqx.tree_equal(model, updated)


def test_dense_numpy_layouts(tmp_path):
    path = tmp_path / "dense.npy"
    np.save(path, [[[1.0, 10.0], [0.0, 9.0]], [[0.0, 4.0], [1.0, 5.0]]])
    batch = load_observations(path)
    np.testing.assert_array_equal(batch.values[..., 0], [[9.0, 10.0], [4.0, 5.0]])
    np.testing.assert_array_equal(batch.times, [[0.0, 1.0], [0.0, 1.0]])

    archive = tmp_path / "shared.npz"
    np.savez(archive, times=[1.0, 2.0], values=np.arange(4).reshape(2, 2, 1))
    np.testing.assert_array_equal(load_observations(archive).times, [[1.0, 2.0], [1.0, 2.0]])
    np.savez(archive, times=[1.0, 2.0], values=[4.0, 5.0])
    np.testing.assert_array_equal(load_observations(archive).values, [[[4.0], [5.0]]])


def test_headered_text_and_headerless_csv(tmp_path):
    table = tmp_path / "tab.txt"
    table.write_text("time\ty\n1\t3\n2\t4\n")
    numeric = tmp_path / "numbers.csv"
    numeric.write_text("1,3\n2,4\n")
    for dataset in (
        load_observations(table, header=True, delimiter="\t"),
        load_observations(numeric, header=False),
    ):
        np.testing.assert_array_equal(dataset.values, [[[3.0], [4.0]]])


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("time,x\n0,1\n0,2\n", "strictly increasing"),
        ("time,x\n0,1\n", "at least two"),
        ("time,x\n0,1\n1,nan\n", "finite matrices"),
        ("time,x\n0,1\n1,2,3\n", "same number"),
        ("time,time\n0,1\n1,2\n", "nonempty and unique"),
        ("t,x\n0,1\n1,2\n", "unknown column"),
    ],
)
def test_invalid_text_inputs(tmp_path, content, error):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=error):
        load_observations(path)


def test_rejects_bad_numpy_inputs_without_pickle(tmp_path):
    npy = tmp_path / "bad.npy"
    np.save(npy, np.array([{"time": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_observations(npy)

    npz = tmp_path / "bad.npz"
    np.savez(npz, times=[0.0, 1.0], values=[1.0, 2.0], lengths=[3])
    with pytest.raises(ValueError, match="NPZ lengths"):
        load_observations(npz)
    np.savez(npz, times=[0.0, 1.0])
    with pytest.raises(ValueError, match="named times and values"):
        load_observations(npz)


def test_detects_timestamp_collapse_at_current_precision(tmp_path):
    path = tmp_path / "close.txt"
    path.write_text("1 0\n1.00000001 1\n")
    original_precision = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="enable float64"):
            load_observations(path)
    finally:
        jax.config.update("jax_enable_x64", original_precision)
    assert load_observations(path).lengths[0] == 2
