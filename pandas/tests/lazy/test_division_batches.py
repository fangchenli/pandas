"""
``a // b`` of whole numbers is floats where a divisor is zero, so a scan gives
such a column as whole numbers in some batches and as floats in others. What
splits, sorts, adds up or writes the batches has to give what the query over the
whole table gives.
"""

import io

import numpy as np
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.parquet_sink import WiderTypes
from pandas.lazy.physical import batching
from pandas.lazy.physical.groupby import stream as groupby_stream

N = 20_000
# The rows with a divisor of zero, in row groups of 2,000 rows
ZEROS = {"first": slice(3), "middle": slice(9_000, 9_005), "last": slice(N - 1, N)}


def _table(zeros, sparse):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "row": rng.permutation(N),
            "k": rng.integers(0, N // 2, N),
            "a": rng.integers(0, 2**44 if sparse else N // 3, N),
            "b": 1,
        }
    )
    frame["up"] = np.sort(frame["a"])
    frame.loc[frame.index[zeros], "b"] = 0
    return frame


Z = (col("a") // col("b")).alias("z")
QUERIES = {
    "rows": lambda t: t.select("k", Z),
    "filter": lambda t: t.select("k", Z).filter(col("z") > 5),
    "concat": lambda t: concat([t.select("k", Z), t.select("k", col("a").alias("z"))]),
    "sort": lambda t: t.select("row", Z).sort("row"),
    "sort by it": lambda t: t.select("row", Z).sort("z", "row"),
    "distinct": lambda t: t.select("k", Z).distinct("k"),
    "distinct by it": lambda t: t.select("k", Z).distinct("z"),
    "sum": lambda t: (
        t.select("k", Z)
        .group_by("k")
        .agg(col("z").sum().alias("s"), col("z").count().alias("n"))
    ),
    "min": lambda t: (
        t.select("k", Z)
        .group_by("k")
        .agg(col("z").min().alias("s"), col("z").mean().alias("m"))
    ),
    "median": lambda t: (
        t.select("k", Z).group_by("k").agg(col("z").median().alias("m"))
    ),
    "group by it": lambda t: (
        t.select("k", Z).group_by("z").agg(col("k").sum().alias("s"))
    ),
    "group by it, rising": lambda t: (
        t.select("k", (col("up") // col("b")).alias("z"))
        .group_by("z")
        .agg(col("k").sum().alias("s"))
    ),
    "window": lambda t: t.select("k", Z).with_columns(
        col("z").sum().over("k").alias("w")
    ),
    "window by it": lambda t: t.select("k", Z).with_columns(
        col("k").sum().over("z").alias("w")
    ),
    "first after a sort": lambda t: (
        t.select("k", "row", Z)
        .sort("row")
        .group_by("k")
        .agg(col("z").first().alias("f"), col("z").sum().alias("s"))
    ),
    "first after a sort by it": lambda t: (
        t.select("k", "row", Z)
        .sort("z")
        .group_by("k")
        .agg(col("row").first().alias("f"))
    ),
    "outer join": lambda t: t.select("k", Z).join(
        t.group_by("a").agg(col("row").max().alias("m")),
        left_on="z",
        right_on="a",
        how="outer",
    ),
}


@pytest.fixture(params=[(z, s) for z in ZEROS for s in (False, True)], scope="module")
def table(request, tmp_path_factory):
    zeros, sparse = request.param
    frame = _table(ZEROS[zeros], sparse)
    path = tmp_path_factory.mktemp("division") / "t.parquet"
    frame.to_parquet(path, index=False, row_group_size=2_000)
    return frame, path


@pytest.mark.filterwarnings("ignore:You are merging on int and float:UserWarning")
@pytest.mark.parametrize("budget", [50_000, 500_000, 10**9])
@pytest.mark.parametrize("query", QUERIES)
def test_same_as_in_memory(table, query, budget, tmp_path, monkeypatch):
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
    monkeypatch.setattr(groupby_stream, "_MANY_GROUPS", 50)
    frame, path = table
    expected = QUERIES[query](frame.lazy()).collect().reset_index(drop=True)
    result = QUERIES[query](scan(path)).collect(memory_budget=budget)
    tm.assert_frame_equal(result.reset_index(drop=True), expected)
    out = tmp_path / "out.parquet"
    QUERIES[query](scan(path)).sink_parquet(out, memory_budget=budget)
    tm.assert_frame_equal(pd.read_parquet(out), expected)


def test_types_of_the_file(tmp_path):
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    frame = _table(ZEROS["last"], False)
    # (more than a float holds exactly)
    frame.loc[0, "a"] = 2**62 + 1
    frame["t"] = frame["k"].astype("str")
    frame.to_parquet(source, index=False, row_group_size=2_000)
    scan(source).select("t", Z, "k").sink_parquet(out)
    file = pq.ParquetFile(out)
    assert [str(t) for t in file.schema_arrow.types] == [
        "large_string",
        "double",
        "int64",
    ]
    about = file.schema_arrow.pandas_metadata["columns"]
    assert [c["numpy_type"] for c in about] == ["str", "float64", "int64"]
    expected = frame.lazy().select("t", Z, "k").collect()
    tm.assert_frame_equal(pd.read_parquet(out), expected)


def test_file_object_is_not_written_twice(table):
    # what was written to it cannot be taken back
    frame, path = table
    query = scan(path).select("k", Z)
    if frame["b"][:2_000].all():
        with pytest.raises(WiderTypes, match="floats in a later batch"):
            query.sink_parquet(io.BytesIO())
