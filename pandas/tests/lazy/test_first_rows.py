"""Rows that cannot be among the first ``k`` of their group are dropped before the
sort (``FirstRows``)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    sql,
    threads,
)
from pandas.lazy.backends.numpy import first_of_groups as module


@pytest.fixture(autouse=True)
def low_gates(monkeypatch):
    monkeypatch.setattr(module, "FIRST_MIN_ROWS", 0)


@pytest.fixture(params=["numpy", "arrow"])
def frame(request):
    rng = np.random.default_rng(2)
    n = 3_000
    frame = pd.DataFrame(
        {
            "p": pd.Series(rng.choice(["a", "b", "c", None], n), dtype="str"),
            "q": rng.integers(0, 3, n),
            "x": np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 500, n)),
            "y": rng.integers(0, 40, n),
            "i": np.arange(n),
        }
    )
    if request.param == "arrow":
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
    return frame


def _check(query, *, drops=True, empty=False):
    assert ("may_be_first" in query.explain()) == drops
    expected = query.collect(optimize=False, use_physical_planner=False)
    assert empty or len(expected)
    by = list(expected.columns)
    tm.assert_frame_equal(
        query.collect().sort_values(by, ignore_index=True),
        expected.sort_values(by, ignore_index=True),
    )


@pytest.mark.parametrize("k", ["<= 5", "< 2", "= 3"])
@pytest.mark.parametrize("order", ["x", "x DESC", "x NULLS FIRST", "y DESC, i"])
@pytest.mark.parametrize("function", ["ROW_NUMBER", "RANK"])
def test_first_of_each_partition(frame, k, order, function):
    pytest.importorskip("sqlglot")
    if function == "ROW_NUMBER" and not order.endswith("i"):
        order += ", i"
    query = sql(
        f"""SELECT * FROM (SELECT p, q, x, y, i, {function}() OVER
        (PARTITION BY p, q ORDER BY {order}) AS n FROM t) WHERE n {k}""",
        t=frame.lazy(),
    )
    # (many missing values tie for the first rank)
    _check(query, empty=function == "RANK")


def test_two_numbers_of_one_order(frame):
    pytest.importorskip("sqlglot")
    query = sql(
        """SELECT * FROM (SELECT p, i, ROW_NUMBER() OVER w AS n, RANK() OVER w AS r
        FROM t WINDOW w AS (PARTITION BY p ORDER BY y, i)) WHERE n <= 4 AND r <= 3""",
        t=frame.lazy(),
    )
    _check(query)


@pytest.mark.parametrize("other", ["SUM(y)", "COUNT(*)"])
def test_other_window_reads_all_rows(frame, other):
    pytest.importorskip("sqlglot")
    query = sql(
        f"""SELECT * FROM (SELECT p, i, ROW_NUMBER() OVER
        (PARTITION BY p ORDER BY y, i) AS n, {other} OVER (PARTITION BY p) AS s
        FROM t) WHERE n <= 4""",
        t=frame.lazy(),
    )
    _check(query, drops=False)


@pytest.mark.parametrize("method", ["min", "max", "average"])
@pytest.mark.parametrize("descending", [True, False])
def test_rank_of_a_value(frame, method, descending):
    query = (
        frame.lazy()
        .with_columns(
            col("x").rank(method=method, descending=descending).over("p").alias("r")
        )
        .filter(col("r") <= 6)
    )
    _check(query)


def test_dense_rank_counts_values(frame):
    query = (
        frame.lazy()
        .with_columns(col("y").rank(method="dense").over("p").alias("r"))
        .filter(col("r") <= 6)
    )
    _check(query, drops=False)


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("missing_first", [True, False])
@pytest.mark.parametrize("k", [1, 7])
@pytest.mark.parametrize("in_parts", [True, False])
def test_kernel_keeps_the_first(descending, missing_first, k, in_parts, monkeypatch):
    if in_parts:
        monkeypatch.setattr(threads, "SLICED_MIN_ROWS", 100)
    rng = np.random.default_rng(3)
    values = np.where(rng.random(4_000) < 0.1, np.nan, rng.integers(-50, 50, 4_000))
    keys = rng.integers(0, 9, 4_000)
    kept = module.first_of_groups(
        values, [keys], k, descending=descending, missing_first=missing_first
    )
    order = pd.DataFrame({"g": keys, "x": values}).sort_values(
        "x",
        ascending=not descending,
        na_position="first" if missing_first else "last",
        kind="stable",
    )
    first = order.groupby("g").head(k).index
    assert kept[first].all()
    assert kept.sum() < len(kept) / 2
