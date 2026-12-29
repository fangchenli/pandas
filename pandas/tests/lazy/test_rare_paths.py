"""Functions that few queries reach, each against another way to the answer."""

import re

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.distributed.planner import plan_distributed
from pandas.lazy.distributed.simulate import simulate

pa = pytest.importorskip("pyarrow")


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("by", ["k", None])
def test_time_windows_on_workers(tmp_path, by, ordered):
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2020-01-01")
    hours = pd.to_timedelta(np.sort(rng.integers(0, 500, 200)), unit="h")
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 4, 200),
            "v": rng.integers(0, 50, 200),
            "t": start + hours,
        }
    )
    df.to_parquet(tmp_path / "x.parquet", row_group_size=40)
    query = scan(tmp_path / "x.parquet").rolling("t", period="2D", by=by)
    query = query.agg(col("v").sum().alias("s"), col("v").count().alias("n"))
    expected = query.collect()
    plan = plan_distributed(query._get_optimized_plan(), ordered=ordered)
    result = simulate(plan, 3)
    if not ordered:
        columns = list(expected.columns)
        expected = expected.sort_values(columns, ignore_index=True)
        result = result.sort_values(columns, ignore_index=True)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "pattern, replacement",
    [
        (r"^https?://(?:www\.)?([^/]+)/.*$", r"\1"),
        (r"^([^/]*)/.*$", r"<\1>"),
        (r"^(a|z).*$", ""),
        (r"^(a+?)(b*)[c-z].*$", r"\2-\1"),
    ],
)
def test_the_rest_of_a_line_dropped_without_the_kernel(pattern, replacement):
    from pandas.lazy.backends.arrow.regex_tail import split_tail

    texts = [
        "http://www.a.com/x/y",
        "a\nhttp://b.org/q",
        "zz",
        None,
        "",
        "x/\ny",
        "aab",
    ]
    texts += ["https://é.org/ü", "aabbd/"]
    split = split_tail(pattern, replacement)
    split.head = None  # (its own kernel for the first part)
    line = re.compile(pattern)
    expected = [None if t is None else line.sub(replacement, t, count=1) for t in texts]
    for type_ in (pa.string(), pa.large_string()):
        arr = pa.array(texts, type_)
        assert split.apply(arr).to_pylist() == expected
        assert split.apply(arr.slice(1, 5)).to_pylist() == expected[1:6]


@pytest.mark.parametrize(
    "query",
    [
        r"SELECT i, regexp_replace(s, 'b([0-9])', '<\1>', 'g') r FROM t",
        "SELECT i, regexp_replace(s, 'AB', 'X', 'gi') r FROM t",
        "SELECT i, repeat(s, 3) a, repeat('ab', 2) b, repeat(s, 0) c FROM t",
        "SELECT k, percentile_cont(0.3) WITHIN GROUP (ORDER BY i) p FROM t GROUP BY k",
        "SELECT percentile_cont(0.3) WITHIN GROUP (ORDER BY i DESC) p FROM t",
    ],
)
def test_sql_functions(query):
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    from pandas.lazy import sql

    texts = ["ab1", "b22", "", None, "Ab1Ab2", "b1b2b"]
    t = pd.DataFrame(
        {"s": pd.Series(texts, dtype="str"), "i": range(6), "k": [0, 1, 0, 1, 0, 1]}
    )
    result = sql(query, t=t).collect().astype(object)
    rows = [
        tuple(None if pd.isna(cell) else cell for cell in row)
        for row in result.itertuples(index=False, name=None)
    ]
    con = duckdb.connect()
    con.register("t", t)
    for row, expected in zip(
        sorted(rows), sorted(con.execute(query).fetchall()), strict=True
    ):
        assert row == pytest.approx(expected)


@pytest.mark.parametrize("dtype", ["Int8", "UInt8", "Int16"])
def test_grouped_sum_outgrows_a_masked_type(dtype):
    values = pd.array([100, 120, None] * 400, dtype=dtype)
    df = pd.DataFrame({"g": [1, 1, 2] * 400, "v": values})
    result = df.lazy().group_by("g").agg(col("v").sum().alias("s")).sort("g").collect()
    assert result["s"].tolist() == [88_000, 0]
    assert result["s"].dtype == ("UInt64" if dtype == "UInt8" else "Int64")


@pytest.mark.parametrize("keys", [["k"], ["s"], ["k", "s"]])
@pytest.mark.parametrize("func", ["first", "last"])
def test_first_value_beside_nan_and_missing_in_arrow(keys, func):
    # (NaN is missing too, also in a column that has missing values besides)
    df = pd.DataFrame({"k": [1, 1, 2, 2], "s": ["a", "a", "b", "b"]})
    values = pa.array([np.nan, 1.0, 2.0, np.nan, None], from_pandas=False)
    df["x"] = pd.arrays.ArrowExtensionArray(values[:4])
    df = pd.concat([df, df.assign(x=pd.arrays.ArrowExtensionArray(values[1:]))])
    result = df.lazy().group_by(*keys).agg(getattr(col("x"), func)().alias("r"))
    expected = [1.0, 2.0] if func == "first" else [2.0, 2.0]
    assert result.collect()["r"].tolist() == expected
