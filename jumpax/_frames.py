"""Shared helpers for exporting array containers to tidy pandas tables."""

from collections.abc import Sequence

import numpy as np


def require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("This export needs pandas. Install it with `pip install jumpax[pandas]`.") from exc
    return pd


def coordinate_names(coordinates: Sequence[str] | None, dim: int) -> list[str]:
    """Return one unique label per state coordinate, defaulting to x0, x1, ..."""
    if coordinates is None:
        return [f"x{i}" for i in range(dim)]
    names = [str(name) for name in coordinates]
    if len(names) != dim or len(set(names)) != dim:
        raise ValueError(f"expected {dim} unique coordinate names, got {names!r}")
    reserved = {"trajectory", "sample", "time", "coordinate", "value", "jumped", "quantile"}
    if reserved.intersection(names):
        raise ValueError(f"coordinate names cannot reuse column names {sorted(reserved)}")
    return names


def long_frame(index_name, index, times, values, names, extra=None):
    """Build a long table from flat per-row index/time arrays and a [rows, dim] value matrix.

    The coordinate column is categorical so that grouped plotting stays cheap.
    """
    pd = require_pandas()
    rows, dim = values.shape
    columns = {
        index_name: np.repeat(index, dim),
        "time": np.repeat(times, dim),
        "coordinate": pd.Categorical.from_codes(np.tile(np.arange(dim), rows), categories=names),
        "value": values.reshape(-1),
    }
    for key, column in (extra or {}).items():
        columns[key] = column.reshape(-1)
    return pd.DataFrame(columns)


def wide_frame(index_name, index, times, values, names, extra=None):
    pd = require_pandas()
    columns = {index_name: index, "time": times}
    columns.update({name: values[:, i] for i, name in enumerate(names)})
    columns.update(extra or {})
    return pd.DataFrame(columns)
