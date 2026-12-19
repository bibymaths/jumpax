"""Load irregular trajectories from text tables and NumPy arrays."""

import csv
from pathlib import Path

import numpy as np

from .training import Observations, pad_observations


def load_observations(
    path,
    *,
    time_column=None,
    trajectory_column=None,
    value_columns=None,
    header=None,
    delimiter=None,
) -> Observations:
    """Load a file into the same structure returned by training.pad_observations.

    CSV and TXT files are row tables. CSV defaults to a header and a comma;
    TXT defaults to no header and whitespace. A header uses "time" and the
    optional "trajectory_id" by default. Without a header, time is column 0.
    Column selectors can be header names or zero-based indexes. Without a
    trajectory column, the file or each NPY block represents one trajectory.

    NPY contains a row table [rows, columns] or a batch of equal-size
    tables [trajectories, rows, columns]. NPZ contains named arrays "times" and
    "values", with optional "lengths" for padded batches. See the README for
    accepted array shapes. Row tables are sorted by time within each trajectory.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".txt", ".npz", ".npy"}:
        raise ValueError(f"{path}: expected a .csv, .txt, .npy, or .npz file")

    try:
        if suffix in {".csv", ".txt"}:
            has_header = suffix == ".csv" if header is None else header
            separator = "," if suffix == ".csv" and delimiter is None else delimiter
            rows, names = _text_table(path, has_header, separator)
            pairs = _table_pairs(rows, names, time_column, trajectory_column, value_columns)
        elif suffix == ".npy":
            if header is not None or delimiter is not None:
                raise ValueError("header and delimiter are text-file options")
            data = np.load(path, allow_pickle=False)
            if not isinstance(data, np.ndarray):
                data.close()
                raise ValueError("expected a NumPy array in an NPY file")
            if data.ndim == 2:
                pairs = _table_pairs(data, None, time_column, trajectory_column, value_columns)
            elif data.ndim == 3 and trajectory_column is None:
                pairs = [
                    _table_pairs(table, None, time_column, None, value_columns)[0] for table in data
                ]
            else:
                raise ValueError("NPY must be a 2D table or a 3D batch without a trajectory column")
        else:
            if any(
                x is not None for x in (time_column, trajectory_column, value_columns, header, delimiter)
            ):
                raise ValueError("NPZ uses named arrays instead of table options")
            archive = np.load(path, allow_pickle=False)
            if isinstance(archive, np.ndarray):
                raise ValueError("expected a NumPy archive in an NPZ file")
            with archive:
                pairs = _archive_pairs(archive)
        packed = pad_observations(pairs)
        # JAX may downcast timestamps when float64 is disabled.
        for times, length in zip(np.asarray(packed.times), packed.lengths.tolist()):
            valid = times[:length]
            if not np.all(np.isfinite(valid)) or np.any(np.diff(valid) <= 0):
                raise ValueError(
                    "timestamps cannot be represented at JAX's current precision; enable float64"
                )
        if not np.all(np.isfinite(np.asarray(packed.values))):
            raise ValueError(
                "state values cannot be represented at JAX's current precision; enable float64"
            )
        return packed
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _text_table(path, header, delimiter):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if delimiter is None:
            records = (line.split() for line in handle if not line.lstrip().startswith("#"))
        else:
            records = csv.reader(handle, delimiter=delimiter, strict=True)
        rows = [row for row in records if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("empty table")
    names = [cell.strip() for cell in rows.pop(0)] if header else None
    if names is not None and ("" in names or len(set(names)) != len(names)):
        raise ValueError("column names must be nonempty and unique")
    if not rows:
        raise ValueError("table has no observations")
    width = len(names) if names is not None else len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("all rows must contain the same number of columns")
    return np.asarray(rows), names


def _column(selector, names, width):
    if isinstance(selector, (bool, np.bool_)):
        raise ValueError(f"column selector {selector!r} must be a name or an integer index")
    if isinstance(selector, str):
        if names is not None and selector in names:
            return names.index(selector)
        raise ValueError(f"unknown column {selector!r}")
    if isinstance(selector, (int, np.integer)) and 0 <= selector < width:
        return int(selector)
    raise ValueError(f"column index {selector!r} is outside the table")


def _table_pairs(rows, names, time_column, trajectory_column, value_columns):
    if rows.shape[0] == 0 or rows.shape[1] < 2:
        raise ValueError("table requires at least one observation and time plus state columns")
    if names is None and rows.dtype.kind not in "biufU":
        raise ValueError("table must contain real numbers or text fields")
    width = rows.shape[1]
    if time_column is None:
        time_column = "time" if names is not None else 0
    if trajectory_column is None and names is not None and "trajectory_id" in names:
        trajectory_column = "trajectory_id"

    time = _column(time_column, names, width)
    group = None if trajectory_column is None else _column(trajectory_column, names, width)
    if time == group:
        raise ValueError("time and trajectory columns must be different")
    reserved = {time, group}
    if isinstance(value_columns, (str, int, np.integer)):
        value_columns = (value_columns,)
    columns = (
        [i for i in range(width) if i not in reserved]
        if value_columns is None
        else [_column(i, names, width) for i in value_columns]
    )
    if not columns or len(set(columns)) != len(columns) or reserved.intersection(columns):
        raise ValueError("select distinct state columns separate from the time and trajectory columns")

    times = rows[:, time].astype(float)
    values = rows[:, columns].astype(float)
    if group is None:
        groups = [np.arange(len(rows))]
    else:
        grouped = {}
        for index, token in enumerate(rows[:, group]):
            label = token.strip() if isinstance(token, str) else token
            if label == "" or (not isinstance(label, str) and not np.isfinite(label)):
                raise ValueError("trajectory IDs must be nonempty and finite when numeric")
            grouped.setdefault(label, []).append(index)
        groups = grouped.values()

    pairs = []
    for indices in groups:
        indices = np.asarray(indices)
        ordered = indices[np.argsort(times[indices], kind="stable")]
        pairs.append((times[ordered], values[ordered]))
    return pairs


def _archive_pairs(archive):
    if not {"times", "values"}.issubset(archive.files):
        raise ValueError("NPZ must contain named times and values arrays")
    times, values = archive["times"], archive["values"]
    if times.dtype.kind not in "iuf" or values.dtype.kind not in "biuf":
        raise ValueError("times and values must contain real numbers")
    if times.ndim == 1 and values.ndim in (1, 2):
        values = values.reshape(len(values), 1) if values.ndim == 1 else values
        values = values[None, ...]
    if values.ndim != 3:
        raise ValueError(
            "NPZ values must have shape [observations, coordinates] or [trajectories, observations, coordinates]"
        )
    count, width, dim = values.shape
    if not count or not dim:
        raise ValueError("NPZ must contain at least one trajectory and one coordinate")
    if times.shape == (width,):
        times = np.broadcast_to(times, (count, width))
    if times.shape != (count, width):
        raise ValueError(
            "NPZ times must match the observation axis or the trajectory and observation axes"
        )

    lengths = archive["lengths"] if "lengths" in archive.files else np.full(count, width)
    if lengths.shape == () and count == 1:
        lengths = lengths.reshape(1)
    if (
        lengths.shape != (count,)
        or lengths.dtype.kind not in "iu"
        or np.any((lengths < 2) | (lengths > width))
    ):
        raise ValueError("NPZ lengths must give one integer in [2, observations] per trajectory")
    return [(t[:n], x[:n]) for t, x, n in zip(times, values, lengths)]
