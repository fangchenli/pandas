"""Time-window group-by: every mode gives what grouping by an epoch-aligned
``pd.Grouper`` gives, without its empty windows."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

MODES = {
    "default": {"use_physical_planner": False},
    "default unoptimized": {"use_physical_planner": False, "optimize": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
STORAGES = {
    "numpy": {},
    "nanoseconds": {"t": "datetime64[ns]"},
    "arrow": {
        "t": "timestamp[us][pyarrow]",
        "k": "string[pyarrow]",
        "v": "double[pyarrow]",
        "i": "int64[pyarrow]",
    },
}


def _frame(storage):
    rng = np.random.default_rng(1)
    rows = 3000
    # multiples of 450 s, so many rows sit exactly on a window's edge
    seconds = np.sort(rng.choice(np.arange(0, 86400 * 3, 450), rows))
    return pd.DataFrame(
        {
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(seconds, unit="s"),
            "k": rng.choice(list("abc"), rows),
            "v": rng.normal(size=rows),
            "i": rng.integers(0, 9, rows),
        }
    ).astype(STORAGES[storage])


@pytest.mark.filterwarnings("ignore::pandas.lazy.backends.convert.LazyFallbackWarning")
@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("every", ["15min", "1h", "7h", "2D"])
@pytest.mark.parametrize("closed", ["left", "right"])
@pytest.mark.parametrize("label", ["left", "right"])
@pytest.mark.parametrize("by", [None, "k", ["k", "i"]])
def test_matches_grouper(storage, every, closed, label, by):
    frame = _frame(storage)
    keys = [] if by is None else [by] if isinstance(by, str) else by
    grouper = pd.Grouper(
        key="t", freq=every, closed=closed, label=label, origin="epoch"
    )
    expected = (
        frame.groupby([*keys, grouper], observed=True)
        .agg(total=("v", "sum"), rows=("v", "count"), top=("i", "max"))
        .reset_index()
    )
    expected = expected[expected["rows"] > 0].sort_values(
        [*keys, "t"], ignore_index=True
    )
    query = (
        frame.lazy()
        .group_by_dynamic("t", every=every, by=by, closed=closed, label=label)
        .agg(
            col("v").sum().alias("total"),
            col("v").count().alias("rows"),
            col("i").max().alias("top"),
        )
    )
    assert query.columns == [*keys, "t", "total", "rows", "top"]
    for mode, kwargs in MODES.items():
        got = query.collect(**kwargs).sort_values([*keys, "t"], ignore_index=True)
        assert got["t"].dtype == frame["t"].dtype, mode
        tm.assert_frame_equal(got, expected, check_dtype=False, obj=mode)


def test_invalid_arguments():
    lazy_frame = _frame("numpy").lazy()
    with pytest.raises(KeyError, match="no column 'nope'"):
        lazy_frame.group_by_dynamic("nope", every="1h")
    with pytest.raises(TypeError, match="must be a datetime column"):
        lazy_frame.group_by_dynamic("v", every="1h")
    with pytest.raises(ValueError, match="closed must be"):
        lazy_frame.group_by_dynamic("t", every="1h", closed="both")
    with pytest.raises(ValueError, match="label must be"):
        lazy_frame.group_by_dynamic("t", every="1h", label="middle")
    with pytest.raises(ValueError, match="cannot also be a 'by' column"):
        lazy_frame.group_by_dynamic("t", every="1h", by="t")
    # a month is not a fixed length
    with pytest.raises(ValueError, match="window of fixed length"):
        lazy_frame.group_by_dynamic("t", every="1ME")
