"""
Rows that a filter or a join drops must not make a later expression raise, nor
decide the type of its result.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    scan,
    when,
)
from pandas.lazy.expr import Expr
from pandas.lazy.type_inference import is_value_dependent
from pandas.lazy.types import Schema

N = 2_000
BAD = np.arange(N) % 5 == 1
SMALL = pd.DataFrame({"j": np.arange(20), "m": np.arange(20) % 3})


def _frame():
    rng = np.random.default_rng(1)
    value = rng.integers(1, 50, N)
    text = value.astype(str).astype(object)
    return pd.DataFrame(
        {
            "row": np.arange(N),
            "k": rng.integers(0, 30, N),
            "y": np.where(BAD, 9, rng.integers(0, 5, N)),
            "j": np.where(BAD, 777, rng.integers(0, 20, N)),
            "gaps": np.where(BAD, np.nan, value),
            "zeros": np.where(BAD, 0, value),
            "minus": np.where(BAD, -1, value % 4),
            "text": pd.Series(np.where(BAD, "x", text), dtype="str"),
            "masked": pd.Series(value, dtype="Int64").mask(BAD),
        }
    )


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module", params=["memory", "file"])
def table(request, frame, tmp_path_factory):
    if request.param == "memory":
        return frame.lazy
    path = tmp_path_factory.mktemp("dropped") / "t.parquet"
    frame.to_parquet(path, index=False)
    return lambda: scan(path)


VALUES = {
    "cast": col("gaps").cast("int64"),
    "cast text": col("text").cast("int64"),
    "cast masked": col("masked").cast("int64"),
    "power": col("k") ** col("minus"),
    "divide": col("k") // col("zeros"),
    "divide a literal": lit(100) // col("zeros"),
    "remainder": col("k") % col("zeros"),
    "in a condition": when(col("k") > 2).then(col("gaps").cast("int64")).otherwise(0),
}
DROPS = {
    "filter": lambda t: t.filter(col("y") < 5),
    "two filters": lambda t: t.filter(col("y") < 10).filter(col("y") < 5),
    "join": lambda t: t.join(SMALL.lazy(), on="j"),
    "semi join": lambda t: t.join(SMALL.lazy(), on="j", how="semi"),
    "filter, left join": lambda t: t.filter(col("y") < 5).join(
        SMALL.lazy(), on="j", how="left"
    ),
    "limit": lambda t: t.sort("y", "row").limit(int((~BAD).sum())),
}
QUERIES = {
    "rows": lambda t, e: t.select("row", e.alias("w")).sort("row"),
    "aggregate": lambda t, e: (
        t.group_by("k").agg(e.max().alias("w"), col("row").sum().alias("s")).sort("k")
    ),
    "whole": lambda t, e: t.select(e.min().alias("w")),
    "key": lambda t, e: (
        t.group_by(e.alias("w")).agg(col("row").sum().alias("s")).sort("w")
    ),
    "filter": lambda t, e: t.filter(e > 3).select("row").sort("row"),
    "filter by text": lambda t, e: (
        t.filter((e.cast("str") != "3") & (col("k") > 3)).select("row").sort("row")
    ),
    "filter a column": lambda t, e: (
        t.with_columns(e.alias("w"))
        .filter(col("w") > 3)
        .group_by("k")
        .agg(col("w").sum().alias("s"))
        .sort("k")
    ),
}


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("drop", DROPS)
@pytest.mark.parametrize("query", QUERIES)
def test_dropped_rows_do_not_count(frame, table, value, drop, query):
    kept = frame[~BAD].reset_index(drop=True)
    expected = QUERIES[query](DROPS[drop](kept.lazy()), VALUES[value]).collect()
    result = QUERIES[query](DROPS[drop](table()), VALUES[value]).collect()
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


@pytest.mark.parametrize("value", ["cast", "cast text", "cast masked", "power"])
def test_a_kept_row_still_raises(table, value):
    query = (
        table().filter(col("y") > 3).group_by("k").agg(VALUES[value].max().alias("w"))
    )
    with pytest.raises((ValueError, TypeError)):
        query.collect()


def test_a_kept_zero_still_gives_floats(table):
    result = (
        table()
        .filter(col("y") > 3)
        .group_by("k")
        .agg((col("k") // col("zeros")).max().alias("w"))
        .collect()
    )
    assert result["w"].dtype == "float64"


@pytest.mark.parametrize(
    "expr, expected",
    [
        (col("gaps").cast("int64"), True),
        (col("gaps").cast("float32"), False),
        (col("k").cast("float64"), False),
        (col("k").cast("int8"), False),
        (col("k").cast("str"), False),
        (col("text").cast("float64"), True),
        (col("masked").cast("int64"), True),
        (col("k") // col("zeros"), True),
        (col("k") // 3, False),
        (col("k") // 0, True),
        (col("k") % -3, False),
        (col("gaps") // col("zeros"), False),
        (col("masked") // col("zeros"), False),
        (col("k") ** 2, False),
        (col("k") ** col("minus"), True),
        (col("gaps") ** col("minus"), False),
        (col("k") + col("zeros") * 2, False),
        ((col("k") + col("text").cast("int64")).alias("w") > 3, True),
        (when(col("k") > 2).then(col("k") % col("zeros")).otherwise(0), True),
    ],
)
def test_is_value_dependent(frame, expr: Expr, expected):
    assert is_value_dependent(expr._ir, Schema.from_dataframe(frame)) is expected


def test_the_rest_of_a_filter_still_moves(frame, tmp_path):
    """Only the part that a dropped row could make fail waits for the join."""
    path = tmp_path / "t.parquet"
    frame.to_parquet(path, index=False)
    query = (
        scan(path)
        .join(SMALL.lazy(), on="j")
        .filter((col("k") > 3) & (col("text").cast("int64") > 3))
    )
    plan = query.explain()
    above, below = plan.split("Join(")
    assert "'text'" in above and "'k'" not in above.split("Plan tree")[1]
    assert "'k'" in below and "Cast" not in below
