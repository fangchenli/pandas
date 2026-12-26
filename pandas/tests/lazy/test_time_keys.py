"""
Joins and group-bys whose keys are times, dates or durations, in NumPy or Arrow, with
or without a zone: the engine compares their ticks, and pandas joins on the numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)

pa = pytest.importorskip("pyarrow")

KINDS = [
    "datetime64[us]",
    "datetime64[s]",
    "datetime64[ns, Europe/Paris]",
    "timedelta64[ms]",
    "timestamp[us][pyarrow]",
    "timestamp[ns, tz=Asia/Tokyo][pyarrow]",
    "duration[s][pyarrow]",
    "date32[pyarrow]",
]
HOWS = ["inner", "left", "right", "outer", "semi", "anti"]


def _times(numbers: np.ndarray, missing: np.ndarray, kind: str) -> pd.Series:
    """Hours (days for a date) since the epoch as a column of ``kind``."""
    if kind == "date32[pyarrow]":
        days = pa.array(numbers.astype("int32"), mask=missing).cast(pa.date32())
        return pd.Series(pd.array(days, dtype=pd.ArrowDtype(pa.date32())))
    seconds = np.where(missing, np.iinfo("i8").min, numbers * 3600)
    if "duration" in kind or "timedelta" in kind:
        return pd.Series(seconds.view("m8[s]")).astype(kind)
    times = pd.Series(seconds.view("M8[s]"))
    if "tz=" in kind or ", " in kind:
        times = times.dt.tz_localize("UTC")
    return times.astype(kind)


def _tables(kinds, sizes=(400, 90), *, gaps=True, wide=150):
    """Two tables with keys of ``kinds``, and the same with the keys as numbers."""
    rng = np.random.default_rng(3)
    tables, numbered = [], []
    for i, (kind, size) in enumerate(zip(kinds, sizes, strict=True)):
        numbers = rng.integers(-5, wide, size)
        missing = rng.random(size) < (0.05 if gaps else 0)
        rest = {f"row{i}": np.arange(size), "k": rng.integers(0, 3, size)}
        tables.append(pd.DataFrame({"t": _times(numbers, missing, kind), **rest}))
        keys = pd.arrays.IntegerArray(np.where(missing, 0, numbers), missing)
        numbered.append(pd.DataFrame({"t": keys, **rest}))
    return tables, numbered


def _pairs(numbered, keys, how):
    left, right = numbered[0], numbered[1][[*keys, "row1"]]
    if how not in ("semi", "anti"):
        return left.merge(right, on=keys, how=how)[["row0", "row1"]].astype("float64")
    among = right[keys].drop_duplicates()
    found = left.merge(among, on=keys, how="left", indicator=True)["_merge"] == "both"
    rows = left.loc[found if how == "semi" else ~found, ["row0"]]
    return rows.astype("float64").reset_index(drop=True)


@pytest.mark.parametrize("keys", [["t"], ["t", "k"]])
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", KINDS)
def test_join(kind, how, keys):
    for gaps in (False, True):
        tables, numbered = _tables([kind, kind], gaps=gaps)
        query = (
            tables[0].lazy().join(tables[1][[*keys, "row1"]].lazy(), on=keys, how=how)
        )
        result = query.collect()
        want = _pairs(numbered, keys, how)
        tm.assert_frame_equal(result[list(want.columns)].astype("float64"), want)
        assert result["t"].dtype == tables[0]["t"].dtype
        assert query.schema["t"].to_pandas_dtype() == tables[0]["t"].dtype
        rows = want["row0"].dropna().astype("int64")
        key = tables[0]["t"].take(rows).reset_index(drop=True)
        got = result.loc[rows.index, "t"].reset_index(drop=True)
        tm.assert_series_equal(got, key)


@pytest.mark.parametrize("sizes", [(400, 90), (400, 0), (0, 90)])
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize(
    "kinds",
    [
        ("datetime64[s]", "datetime64[ns]"),
        ("datetime64[us]", "timestamp[ms][pyarrow]"),
        ("datetime64[us, UTC]", "timestamp[s, tz=Asia/Tokyo][pyarrow]"),
        ("datetime64[us, UTC]", "datetime64[us, Europe/Paris]"),
        ("duration[ms][pyarrow]", "timedelta64[s]"),
    ],
)
def test_join_of_different_units_and_storage(kinds, how, sizes):
    tables, numbered = _tables(kinds, sizes)
    right = tables[1][["t", "row1"]].rename(columns={"t": "u"})
    query = tables[0].lazy().join(right.lazy(), left_on="t", right_on="u", how=how)
    result = query.collect()
    want = _pairs(numbered, ["t"], how)
    if how in ("right", "outer"):
        by = list(want.columns)
        result = result.sort_values(by, ignore_index=True)
        want = want.sort_values(by, ignore_index=True)
    tm.assert_frame_equal(result[list(want.columns)].astype("float64"), want)
    # each key keeps its own type, also beside a table without rows
    assert result["t"].dtype == tables[0]["t"].dtype
    if "u" in result:
        assert result["u"].dtype == right["u"].dtype


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("zone", ["", ", UTC"])
def test_shared_key_is_planned_in_the_finer_unit(zone, how):
    tables, _ = _tables([f"datetime64[s{zone}]", f"datetime64[ms{zone}]"])
    query = tables[0].lazy().join(tables[1][["t", "row1"]].lazy(), on="t", how=how)
    want = tables[0].merge(tables[1][["t", "row1"]], on="t", how=how)
    assert want["t"].dtype == f"datetime64[ms{zone}]"
    assert query.schema["t"].to_pandas_dtype() == want["t"].dtype
    # (eager puts missing keys first if the units differ, else last)
    result = query.collect().sort_values(["row0", "row1"], ignore_index=True)
    tm.assert_frame_equal(result, want.sort_values(["row0", "row1"], ignore_index=True))


def test_unit_that_cannot_hold_the_other_key():
    left = pd.DataFrame({"t": np.array(["1000-01-01", "2020-01-01"], "M8[s]")})
    right = pd.DataFrame({"u": np.array(["2020-01-01"], "M8[ns]"), "x": [1]})
    query = left.lazy().join(right.lazy(), left_on="t", right_on="u")
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        left.merge(right, left_on="t", right_on="u")
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        query.collect()


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", ["datetime64[us]", "datetime64[ns, Europe/Paris]"])
def test_files_under_a_small_budget(kind, how, tmp_path):
    tables, numbered = _tables([kind, kind], (60_000, 40_000), wide=50_000)
    lazy = []
    for i, table in enumerate(tables):
        path = tmp_path / f"{i}.parquet"
        table[["t", f"row{i}"]].to_parquet(path, row_group_size=8_000)
        lazy.append(scan(path))
    budget = "2MB" if how == "outer" else "1MB"
    result = lazy[0].join(lazy[1], on="t", how=how).collect(memory_budget=budget)
    want = _pairs(numbered, ["t"], how)
    by = list(want.columns)
    tm.assert_frame_equal(
        result[by].astype("float64").sort_values(by, ignore_index=True),
        want.sort_values(by, ignore_index=True),
    )
    assert result["t"].dtype == kind


def test_dates_of_another_age_in_a_file(tmp_path):
    # (Python's dates end with the year 9999)
    kind = pd.ArrowDtype(pa.date32())
    days = pa.array([1, 100_000_000], pa.int32()).cast(pa.date32())
    frame = pd.DataFrame({"t": pd.array(days, dtype=kind), "x": [1, 2]})
    frame.to_parquet(tmp_path / "t.parquet")
    lazy = scan(tmp_path / "t.parquet", dtype_backend="pyarrow")
    result = lazy.join(lazy.select("t", col("x").alias("y")), on="t")
    assert result.collect(memory_budget="1MB")["y"].tolist() == [1, 2]


@pytest.mark.parametrize("keys", [["t"], ["t", "k"]])
@pytest.mark.parametrize("kind", [*KINDS, "int64[pyarrow]"])
def test_group_by(kind, keys):
    for gaps in (False, True):
        [table, _], [numbers, _] = _tables(
            ["datetime64[s]" if kind == "int64[pyarrow]" else kind] * 2, gaps=gaps
        )
        if kind == "int64[pyarrow]":
            table["t"] = numbers["t"].astype(kind)
        query = (
            table.lazy()
            .group_by(*keys)
            .agg(col("row0").sum().alias("sum"), col("row0").min().alias("first"))
        )
        result = query.collect().sort_values("first", ignore_index=True)
        want = numbers.groupby(keys, sort=False)["row0"].agg(["sum", "min"])
        want = want.sort_values("min").reset_index(drop=True)
        assert result["sum"].tolist() == want["sum"].tolist()
        assert result["first"].tolist() == want["min"].tolist()
        key = table["t"].take(result["first"]).reset_index(drop=True)
        tm.assert_series_equal(result["t"], key)
