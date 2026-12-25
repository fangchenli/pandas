"""Rolling time windows (``LazyDataFrame.rolling``): every mode gives
``df.rolling(period, on=...)``, a grouped one put back in the input order,
with each statistic a float64 in its column's storage."""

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
    "masked": {"v": "Float64", "i": "Int64", "k": "string"},
    "arrow": {
        "t": "timestamp[us][pyarrow]",
        "k": "string[pyarrow]",
        "v": "double[pyarrow]",
        "i": "int64[pyarrow]",
    },
}
FLOAT = {"numpy": "float64", "masked": "Float64", "arrow": "double[pyarrow]"}
FUNCTIONS = ["sum", "mean", "min", "max", "count", "std", "var", "median"]


def _frame():
    rng = np.random.default_rng(1)
    rows = 800
    seconds = np.sort(rng.choice(np.arange(0, 86400, 60), rows))
    frame = pd.DataFrame(
        {
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(seconds, unit="s"),
            "k": rng.choice(list("abc"), rows),
            "v": rng.normal(size=rows),
            "i": rng.integers(0, 9, rows),
        }
    )
    frame.loc[rng.random(rows) < 0.1, "v"] = np.nan
    return frame


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("period", ["5min", "1h"])
@pytest.mark.parametrize("closed", ["right", "left", "both", "neither"])
@pytest.mark.parametrize("by", [None, "k"])
@pytest.mark.parametrize("func", FUNCTIONS)
def test_matches_eager_rolling(storage, period, closed, by, func):
    numpy_frame = _frame()
    frame = numpy_frame.astype(STORAGES[storage])
    if by is None:
        windows = numpy_frame.rolling(period, on="t", closed=closed)[["v", "i"]]
        eager = getattr(windows, func)()
        keys = {}
    else:
        windows = numpy_frame.groupby("k", sort=False)[["t", "v", "i"]].rolling(
            period, on="t", closed=closed
        )
        eager = getattr(windows, func)().droplevel(0).sort_index()
        keys = {"k": frame["k"]}
    expected = pd.DataFrame(
        {
            **keys,
            "t": frame["t"],
            "a": eager["v"].astype(FLOAT[storage]),
            "b": eager["i"].astype(FLOAT[storage]),
        }
    )
    query = (
        frame.lazy()
        .rolling("t", period=period, by=by, closed=closed)
        .agg(getattr(col("v"), func)().alias("a"), getattr(col("i"), func)().alias("b"))
    )
    planned = {
        name: str(field.to_pandas_dtype())
        for name, field in query.schema.fields.items()
    }
    assert planned == {name: str(dtype) for name, dtype in expected.dtypes.items()}
    for mode, kwargs in MODES.items():
        tm.assert_frame_equal(query.collect(**kwargs), expected, obj=mode)


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("closed", ["right", "left", "both", "neither"])
@pytest.mark.parametrize("by", [None, "k"])
@pytest.mark.parametrize("far_apart", [False, True])
def test_between_two_times(storage, closed, by, far_apart):
    rng = np.random.default_rng(2)
    frame = _frame()[:120]
    # many rows of one time, in no order, and windows that may be empty or open
    frame["t"] = frame["t"].dt.floor("2h")
    if far_apart:
        # (more nanoseconds than an integer of 64 bits counts)
        frame["t"] = frame["t"].astype("datetime64[ns]")
        frame.loc[[0, 1], "t"] = pd.to_datetime(["1700-01-01", "2250-01-01"])
    frame = frame.sample(frac=1, random_state=3, ignore_index=True)
    for name, low, high in (("lo", -9, 3), ("hi", -3, 9)):
        hours = pd.to_timedelta(rng.integers(low, high, len(frame)), unit="h")
        frame[name] = (frame["t"] + hours).where(rng.random(len(frame)) < 0.9)
    rows = []
    for row in frame.itertuples():
        inside = frame if by is None else frame[frame["k"] == row.k]
        if row.lo is not pd.NaT:
            t = inside["t"]
            inside = inside[t >= row.lo if closed in ("left", "both") else t > row.lo]
        if row.hi is not pd.NaT:
            t = inside["t"]
            inside = inside[t <= row.hi if closed in ("right", "both") else t < row.hi]
        v = inside["v"]
        rows.append([v.sum(min_count=1), v.min(), v.max(), v.mean(), v.std()])
    expected = pd.DataFrame(rows, columns=["sum", "min", "max", "mean", "std"])
    types = dict(STORAGES[storage])
    if storage == "arrow":
        types |= dict.fromkeys(["t", "lo", "hi"], "timestamp[ns][pyarrow]")
    stored = frame.astype(types)
    windows = stored.lazy().rolling("t", between=("lo", "hi"), by=by, closed=closed)
    query = windows.agg(*(getattr(col("v"), f)().alias(f) for f in expected))
    for mode, kwargs in MODES.items():
        result = query.collect(**kwargs)
        tm.assert_series_equal(result["t"], stored["t"])
        result = result[list(expected)].astype("float64")
        tm.assert_frame_equal(result, expected, obj=mode)


def test_between_without_one_end():
    times = pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-04"])
    frame = pd.DataFrame({"t": times, "v": [1, 2, 4]})
    total = col("v").sum().alias("s")
    query = frame.lazy().rolling("t", between=(None, "t")).agg(total)
    assert "between=None and t" in query.explain()
    assert query.collect()["s"].tolist() == [3, 2, 7]
    query = frame.lazy().rolling("t", between=("t", None)).agg(total)
    assert query.collect()["s"].tolist() == [5, 7, 4]
    missing = frame.assign(t=frame["t"].where(frame["v"] > 1)).lazy()
    query = missing.rolling("t", between=(None, None)).agg(total)
    with pytest.raises(ValueError, match="'t' has missing values"):
        query.collect()


def test_inside_a_larger_query():
    frame = _frame()
    query = (
        frame.lazy()
        .filter(col("i") > 2)
        .rolling("t", period="30min", by="k")
        .agg(col("v").mean().alias("m"))
        .filter(col("m") > 0)
        .group_by("k")
        .agg(col("m").max().alias("top"))
        .sort("k")
    )
    kept = frame[frame["i"] > 2].reset_index(drop=True)
    rolled = (
        kept.groupby("k", sort=False)[["t", "v"]]
        .rolling("30min", on="t")
        .mean()
        .droplevel(0)
        .sort_index()
    )
    kept["m"] = rolled["v"]
    expected = (
        kept[kept["m"] > 0]
        .groupby("k", as_index=False)
        .agg(top=("m", "max"))
        .sort_values("k", ignore_index=True)
    )
    for mode, kwargs in MODES.items():
        got = query.collect(**kwargs).reset_index(drop=True)
        tm.assert_frame_equal(got, expected, check_dtype=False, obj=mode)


def test_unsorted_time_is_refused():
    query = (
        _frame()
        .lazy()
        .sort("i")
        .rolling("t", period="1h")
        .agg(col("v").sum().alias("s"))
    )
    for kwargs in MODES.values():
        with pytest.raises(ValueError, match="must be monotonic"):
            query.collect(**kwargs)


def test_invalid_arguments():
    lazy_frame = _frame().lazy()
    with pytest.raises(KeyError, match="no column 'nope'"):
        lazy_frame.rolling("nope", period="1h")
    with pytest.raises(TypeError, match="must be a datetime column"):
        lazy_frame.rolling("v", period="1h")
    with pytest.raises(ValueError, match="window of fixed length"):
        lazy_frame.rolling("t", period="1ME")
    with pytest.raises(ValueError, match="unknown closed"):
        lazy_frame.rolling("t", period="1h", closed="middle")
    with pytest.raises(KeyError, match="no columns"):
        lazy_frame.rolling("t", period="1h", by="nope")
    with pytest.raises(ValueError, match="either 'period' or 'between'"):
        lazy_frame.rolling("t")
    with pytest.raises(ValueError, match="either 'period' or 'between'"):
        lazy_frame.rolling("t", period="1h", between=("t", "t"))
    with pytest.raises(KeyError, match="no column 'nope'"):
        lazy_frame.rolling("t", between=("nope", "t"))
    with pytest.raises(TypeError, match="'v' must be a datetime column"):
        lazy_frame.rolling("t", between=("t", "v"))
    windows = lazy_frame.rolling("t", period="1h", by="k")
    with pytest.raises(ValueError, match="at least one aggregation"):
        windows.agg()
    with pytest.raises(NotImplementedError, match="statistics of a column"):
        windows.agg((col("v") + 1).sum().alias("s"))
    with pytest.raises(NotImplementedError, match="statistics of a column"):
        windows.agg(col("v").std(ddof=0).alias("s"))
    with pytest.raises(TypeError, match="not a statistic of numbers"):
        lazy_frame.rolling("t", period="1h").agg(col("k").max().alias("s"))
    with pytest.raises(ValueError, match="duplicate output name"):
        windows.agg(col("v").sum().alias("k"))


def test_statistic_of_the_group_key():
    frame = pd.DataFrame(
        {
            "j": [1, 1, 2],
            "d": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        }
    )
    query = frame.lazy().rolling("d", period="2D", by="j")
    query = query.agg(col("j").count().alias("n"), col("j").sum().alias("s"))
    for options in ({}, {"optimize": False, "use_physical_planner": False}):
        result = query.collect(**options)
        assert result["n"].tolist() == [1, 2, 1]
        assert result["s"].tolist() == [1, 2, 2]
        assert result["j"].tolist() == [1, 1, 2]
