"""``LazyDataFrame.agg``: aggregates over the whole frame, as one row."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


@pytest.fixture
def frame():
    rng = np.random.default_rng(3)
    n = 500
    return pd.DataFrame(
        {
            "i": rng.integers(-50, 50, n),
            "f": rng.normal(size=n),
            "s": rng.choice(["a", "bb", "ccc", ""], n),
            "t": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 10_000, n), unit="min"),
        }
    )


def test_one_row_of_aggregates(frame, mode):
    result = (
        frame.lazy()
        .agg(
            col("i").sum().alias("total"),
            col("i").count().alias("n"),
            col("f").mean().alias("mean"),
            col("s").n_unique().alias("texts"),
            col("t").min().alias("first"),
            col("t").max().alias("last"),
        )
        .collect(**mode)
    )
    expected = pd.DataFrame(
        {
            "total": [frame["i"].sum()],
            "n": [len(frame)],
            "mean": [frame["f"].mean()],
            "texts": [frame["s"].nunique()],
            "first": [frame["t"].min()],
            "last": [frame["t"].max()],
        }
    )
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_after_a_filter(frame, mode):
    result = (
        frame.lazy()
        .filter(col("s") != "")
        .agg(col("i").sum().alias("total"), col("i").count().alias("n"))
        .collect(**mode)
    )
    kept = frame[frame["s"] != ""]
    expected = pd.DataFrame({"total": [kept["i"].sum()], "n": [len(kept)]})
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_of_an_expression(frame, mode):
    result = frame.lazy().agg((col("i") * 2 + 1).sum().alias("x")).collect(**mode)
    expected = pd.DataFrame({"x": [(frame["i"] * 2 + 1).sum()]})
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_no_rows_gives_one_row(frame, mode):
    # as SQL without GROUP BY: a sum of nothing is 0, a count of nothing 0
    result = (
        frame.lazy()
        .filter(col("i") > 1000)
        .agg(col("i").sum().alias("x"), col("i").count().alias("n"))
    ).collect(**mode)
    expected = pd.DataFrame({"x": [0], "n": [0]})
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_select_of_an_aggregate_still_repeats(frame, mode):
    # the difference from ``agg``
    result = frame.lazy().select(col("i").sum().alias("x")).collect(**mode)
    assert len(result) == len(frame)


def test_needs_an_aggregate(frame):
    with pytest.raises(ValueError, match="at least one"):
        frame.lazy().agg()


@pytest.mark.parametrize("rows", ["some", "all_missing", "none"])
def test_nullable_columns_keep_their_storage(rows, mode):
    # a reduction hands back a scalar; the one-row result is in the planned
    # masked or Arrow storage in every evaluator, and a sum of nothing is 0
    frame = pd.DataFrame(
        {
            "m": pd.array([1, None, 3], dtype="Int64"),
            "a": pd.array([1, None, 3], dtype="int64[pyarrow]"),
            "f": pd.array([1.5, None, 2.5], dtype="Float64"),
        }
    )
    if rows == "all_missing":
        frame = frame.iloc[[1, 1]]
    elif rows == "none":
        frame = frame.iloc[:0]
    result = (
        frame.lazy()
        .agg(
            col("m").sum().alias("m_sum"),
            col("a").sum().alias("a_sum"),
            col("f").sum().alias("f_sum"),
            col("m").max().alias("m_max"),
            col("a").mean().alias("a_mean"),
            col("m").count().alias("m_count"),
        )
        .collect(**mode)
    )
    some = rows == "some"
    expected = pd.DataFrame(
        {
            "m_sum": pd.array([4 if some else 0], dtype="Int64"),
            "a_sum": pd.array([4 if some else 0], dtype="int64[pyarrow]"),
            "f_sum": pd.array([4.0 if some else 0.0], dtype="Float64"),
            "m_max": pd.array([3 if some else None], dtype="Int64"),
            "a_mean": pd.array([2.0 if some else None], dtype="double[pyarrow]"),
            "m_count": pd.array([2 if some else 0], dtype="Int64"),
        }
    )
    tm.assert_frame_equal(result, expected)
