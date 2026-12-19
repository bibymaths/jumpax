# Data formats

`jumpax.load_observations(path, ...)` reads trajectories from text tables and NumPy files and
returns padded `Observations`, ready for `jumpax.fit`. For data already in memory, use
`Observations.from_arrays` or `Observations.from_frame`.

## Supported files

| Format | Layout |
|---|---|
| CSV | Comma-separated table with a `time` header, an optional `trajectory_id` header, and one or more state columns, e.g. `trajectory_id,time,x,y`. Set `header=False` for numeric rows without a header. |
| TXT | Whitespace-separated rows with time first by default. Use `header=True` for named columns and `delimiter="\t"` for a tab-delimited file. Lines starting with `#` are skipped. |
| NPY | A 2D row table `[rows, columns]` or an equal-length 3D batch `[trajectories, rows, columns]`. Time is the first column by default. For a 2D table with ID first and time second, pass `trajectory_column=0, time_column=1`. |
| NPZ | Named `times` and `values` arrays. A single trajectory uses `times[observations]` and `values[observations, coordinates]` (or a 1D scalar series). A batch uses `values[trajectories, observations, coordinates]` with either shared `times[observations]` or per-trajectory `times[trajectories, observations]`. Optional integer `lengths[trajectories]` marks valid prefixes of padded arrays. `Observations.save` writes this format. |

## Selecting columns

`time_column`, `trajectory_column` and `value_columns` select table fields by header name or
zero-based index:

```python
obs = jumpax.load_observations(
    "visits.csv",
    time_column="day",
    trajectory_column="patient",
    value_columns=["heart_rate", "blood_pressure"],
)
```

The selected state columns set the order of the model's coordinates. Row tables are grouped in
first-seen trajectory order and sorted by time within each group. NPZ keeps the supplied time
order.

## Validation rules

- Each trajectory needs at least two distinct, finite, numeric timestamps, and a finite state
  vector at every retained time.
- Every trajectory must have the same number of state columns.
- NumPy files are loaded with pickling disabled.
- With float32 (the JAX default), timestamps or values that cannot be represented raise a clear
  error suggesting `jax_enable_x64`.

## From pandas

```python
import pandas as pd
import jumpax

df = pd.read_parquet("sensors.parquet")        # columns: device, t, temperature, humidity
obs = jumpax.Observations.from_frame(df, time="t", trajectory="device",
                                     values=["temperature", "humidity"])
```

`Observations.to_frame(names, wide=True)` produces the same wide layout, so tables round-trip.

## Preparing real data

!!! tip "Scale your states"

    The networks and the reference bridge noise `eta_squared` work in the units of your data.
    Standardise each coordinate (subtract a mean, divide by a standard deviation) before
    fitting, and transform generated paths back afterwards. A good first guess for
    `eta_squared` is the squared volatility of the standardised data per unit time.

!!! tip "Time units"

    Times are used as given. Very large absolute timestamps (for example Unix seconds) are fine
    in float64 but lose resolution in float32; subtracting each trajectory's start time or
    rescaling to days keeps the integration step `max_step` interpretable.
