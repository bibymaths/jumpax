"""Validation branches of load_observations not exercised by test_data.py."""

import jax
import numpy as np
import pytest

from jumpax import load_observations


@pytest.fixture
def float32():
    original = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", original)


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return path


def test_rejects_unknown_suffix_and_prefixes_the_path(tmp_path):
    path = _write(tmp_path, "trajectories.json", "{}")
    with pytest.raises(ValueError, match=r"trajectories\.json: expected a \.csv, \.txt, \.npy, or \.npz file"):
        load_observations(path)


def test_suffix_matching_is_case_insensitive(tmp_path):
    path = _write(tmp_path, "UPPER.CSV", "time,x\n0,1\n1,2\n")
    np.testing.assert_array_equal(load_observations(path).values, [[[1.0], [2.0]]])


@pytest.mark.parametrize(
    ("content", "options", "error"),
    [
        ("", {}, "empty table"),
        ("\n  \n,\n", {}, "empty table"),
        ("time,x\n", {}, "table has no observations"),
        ("time\n0\n1\n", {}, "time plus state columns"),
        ("time,x\n0,1\n1,2\n", {"time_column": 2}, "column index 2 is outside the table"),
        ("time,x\n0,1\n1,2\n", {"time_column": -1}, "column index -1 is outside the table"),
        ("time,x\n0,1\n1,2\n", {"time_column": 0.0}, "column index 0.0 is outside the table"),
        ("time,x\n0,1\n1,2\n", {"trajectory_column": "time"}, "time and trajectory columns must be different"),
        ("time,x,y\n0,1,2\n1,2,3\n", {"value_columns": ["x", "x"]}, "select distinct state columns"),
        ("time,x,y\n0,1,2\n1,2,3\n", {"value_columns": ["time"]}, "select distinct state columns"),
        ("time,x,y\n0,1,2\n1,2,3\n", {"value_columns": []}, "select distinct state columns"),
        ("trajectory_id,time,x\nb,0,1\n ,1,2\n", {}, "trajectory IDs must be nonempty"),
        ("time,x\n0,one\n1,2\n", {}, "could not convert string to float"),
        ('time,x\n0,"1"2\n1,2\n', {}, "expected after"),
    ],
)
def test_invalid_csv_tables(tmp_path, content, options, error):
    path = _write(tmp_path, "bad.csv", content)
    with pytest.raises(ValueError, match=error) as raised:
        load_observations(path, **options)
    assert str(raised.value).startswith(f"{path}: ")


def test_text_without_header_rejects_names(tmp_path):
    path = _write(tmp_path, "plain.txt", "# comment\n0 1\n1 2\n")
    with pytest.raises(ValueError, match="unknown column 'time'"):
        load_observations(path, time_column="time")
    comments = _write(tmp_path, "comments.txt", "# only\n   # comments\n")
    with pytest.raises(ValueError, match="empty table"):
        load_observations(comments)


def test_single_value_column_selectors(tmp_path):
    path = _write(tmp_path, "wide.csv", "time,x,y\n1,10,20\n0,11,21\n")
    np.testing.assert_array_equal(load_observations(path, value_columns="y").values, [[[21.0], [20.0]]])
    np.testing.assert_array_equal(load_observations(path, value_columns=np.int64(1)).values, [[[11.0], [10.0]]])
    np.testing.assert_array_equal(load_observations(path, time_column=np.int32(0)).times, [[0.0, 1.0]])


def test_numeric_trajectory_ids_group_and_reject_nan(tmp_path):
    path = tmp_path / "groups.npy"
    np.save(path, [[2.0, 0.0, 5.0], [7.0, 0.0, 1.0], [2.0, 1.0, 6.0], [7.0, 1.0, 3.0]])
    loaded = load_observations(path, trajectory_column=0, time_column=1)
    np.testing.assert_array_equal(loaded.values[..., 0], [[5.0, 6.0], [1.0, 3.0]])
    np.save(path, [[np.nan, 0.0, 5.0], [np.nan, 1.0, 6.0]])
    with pytest.raises(ValueError, match="trajectory IDs must be nonempty and finite when numeric"):
        load_observations(path, trajectory_column=0, time_column=1)


def test_npy_rejects_text_options_bad_shapes_and_dtypes(tmp_path):
    path = tmp_path / "table.npy"
    np.save(path, [[0.0, 1.0], [1.0, 2.0]])
    for option in ({"header": True}, {"header": False}, {"delimiter": ","}):
        with pytest.raises(ValueError, match="header and delimiter are text-file options"):
            load_observations(path, **option)

    np.save(path, np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="NPY must be a 2D table or a 3D batch without a trajectory column"):
        load_observations(path, trajectory_column=0)
    np.save(path, np.arange(3.0))
    with pytest.raises(ValueError, match="NPY must be a 2D table"):
        load_observations(path)
    np.save(path, np.zeros((0, 3)))
    with pytest.raises(ValueError, match="at least one observation"):
        load_observations(path)
    np.save(path, np.array([[0, 1j], [1, 2j]]))
    with pytest.raises(ValueError, match="table must contain real numbers or text fields"):
        load_observations(path)


def test_npy_text_arrays_are_parsed(tmp_path):
    path = tmp_path / "text.npy"
    np.save(path, np.array([["1", "4"], ["0", "3"]]))
    loaded = load_observations(path)
    np.testing.assert_array_equal(loaded.times, [[0.0, 1.0]])
    np.testing.assert_array_equal(loaded.values, [[[3.0], [4.0]]])


def test_archive_and_array_files_must_match_their_suffix(tmp_path):
    npy = tmp_path / "archive.npy"
    with npy.open("wb") as handle:
        np.savez(handle, times=[0.0, 1.0], values=[1.0, 2.0])
    with pytest.raises(ValueError, match="expected a NumPy array in an NPY file"):
        load_observations(npy)
    npz = tmp_path / "array.npz"
    with npz.open("wb") as handle:
        np.save(handle, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="expected a NumPy archive in an NPZ file"):
        load_observations(npz)


@pytest.mark.parametrize(
    "option",
    [{"time_column": 0}, {"trajectory_column": 0}, {"value_columns": [1]}, {"header": True}, {"delimiter": ","}],
)
def test_npz_rejects_table_options(tmp_path, option):
    path = tmp_path / "data.npz"
    np.savez(path, times=[0.0, 1.0], values=[1.0, 2.0])
    with pytest.raises(ValueError, match="NPZ uses named arrays instead of table options"):
        load_observations(path, **option)


@pytest.mark.parametrize(
    ("arrays", "error"),
    [
        ({"times": np.array([True, False]), "values": [1.0, 2.0]}, "times and values must contain real numbers"),
        ({"times": [0.0, 1.0], "values": np.array([1j, 2j])}, "times and values must contain real numbers"),
        ({"times": np.array(["0", "1"]), "values": [1.0, 2.0]}, "times and values must contain real numbers"),
        ({"times": [0.0, 1.0], "values": np.zeros((1, 2, 1, 1))}, "NPZ values must have shape"),
        ({"times": [[0.0, 1.0]], "values": [1.0, 2.0]}, "NPZ values must have shape"),
        ({"times": [0.0, 1.0], "values": np.zeros((0, 2, 1))}, "at least one trajectory and one coordinate"),
        ({"times": [0.0, 1.0], "values": np.zeros((1, 2, 0))}, "at least one trajectory and one coordinate"),
        ({"times": [0.0, 1.0, 2.0], "values": np.zeros((1, 2, 1))}, "NPZ times must match"),
        ({"times": np.zeros((2, 2)), "values": np.zeros((3, 2, 1))}, "NPZ times must match"),
        ({"times": [0.0, 1.0], "values": np.zeros((2, 2, 1)), "lengths": [2.0, 2.0]}, "NPZ lengths"),
        ({"times": [0.0, 1.0], "values": np.zeros((2, 2, 1)), "lengths": [2, 1]}, "NPZ lengths"),
        ({"times": [0.0, 1.0], "values": np.zeros((2, 2, 1)), "lengths": 2}, "NPZ lengths"),
    ],
)
def test_invalid_npz_archives(tmp_path, arrays, error):
    path = tmp_path / "bad.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=error):
        load_observations(path)


def test_npz_accepts_scalar_length_for_one_trajectory_and_integer_values(tmp_path):
    path = tmp_path / "single.npz"
    np.savez(path, times=np.array([0, 1, 2]), values=np.array([[4], [5], [9]]), lengths=np.int64(2))
    loaded = load_observations(path)
    np.testing.assert_array_equal(loaded.lengths, [2])
    np.testing.assert_array_equal(loaded.times, [[0.0, 1.0]])
    np.testing.assert_array_equal(loaded.values, [[[4.0], [5.0]]])
    assert loaded.values.dtype == np.float64


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_states_overflowing_float32_are_reported(tmp_path, float32):
    path = _write(tmp_path, "huge.csv", "time,x\n0,1e300\n1,2\n")
    with pytest.raises(ValueError, match="state values cannot be represented at JAX's current precision"):
        load_observations(path)


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_timestamps_overflowing_float32_are_reported(tmp_path, float32):
    path = _write(tmp_path, "late.csv", "time,x\n0,1\n1e300,2\n")
    with pytest.raises(ValueError, match="timestamps cannot be represented"):
        load_observations(path)
