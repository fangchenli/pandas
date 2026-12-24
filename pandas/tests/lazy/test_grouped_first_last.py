"""Grouped ``first`` / ``last`` of NumPy columns run in the coded group-by
(physical/groupby/aggregate.py ``_grouped_at_position``), beside sums and alone, as
eager ``groupby(keys, sort=False).first()`` / ``.last()``: missing values
skipped, missing where a group has none."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.convert import StrictModeError

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


rng = np.random.default_rng(9)
N = 3_000


def _frame(sorted_keys, null_keys):
    k = rng.integers(0, 300, N)
    if sorted_keys:
        k = np.sort(k)
    f = rng.random(N)
    f[rng.random(N) < 0.3] = np.nan
    f[k == 7] = np.nan  # a group with no value
    t = pd.to_datetime(rng.integers(0, 10**9, N) * 10**9)
    t = t.where(rng.random(N) > 0.3)
    df = pd.DataFrame(
        {
            "k": k.astype(float) if null_keys else k,
            "i": rng.integers(-5, 5, N),
            "f": f,
            "b": rng.random(N) < 0.5,
            "t": t,
            "d": t - pd.Timestamp("1990-01-01"),
        }
    )
    if null_keys:
        df.loc[df.index[::23], "k"] = np.nan
    return df


@pytest.mark.parametrize("func", ["first", "last"])
@pytest.mark.parametrize("sorted_keys", [False, True])
@pytest.mark.parametrize("null_keys", [False, True])
@pytest.mark.parametrize("beside_sum", [False, True])
def test_first_last_as_eager(mode, func, sorted_keys, null_keys, beside_sum):
    df = _frame(sorted_keys, null_keys)
    cols = ["i", "f", "b", "t", "d"]
    aggs = [getattr(col(c), func)().alias(c) for c in cols]
    if beside_sum:
        aggs.append(col("i").sum().alias("s"))
    result = df.lazy().group_by("k").agg(*aggs).collect(**mode)
    grouped = df.groupby("k", sort=False)
    expected = getattr(grouped[cols], func)()
    if beside_sum:
        expected["s"] = grouped["i"].sum()
    expected = expected.reset_index()
    tm.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)


def test_first_beside_sum_is_native():
    df = _frame(False, False)
    query = (
        df.lazy()
        .group_by("k")
        .agg(
            col("i").sum().alias("s"),
            col("i").first().alias("p"),
            col("t").last().alias("t"),
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            query.collect(use_physical_planner=True, strict=True)
        except StrictModeError as err:  # pragma: no cover - the failure
            pytest.fail(str(err))


def test_first_over_a_filter(mode):
    df = _frame(False, False)
    result = (
        df.lazy()
        .filter(col("i") > 0)
        .group_by("k")
        .agg(col("f").first().alias("f"), col("i").last().alias("i"))
        .collect(**mode)
    )
    kept = df[df["i"] > 0].groupby("k", sort=False)
    expected = pd.DataFrame(
        {"f": kept["f"].first(), "i": kept["i"].last()}
    ).reset_index()
    tm.assert_frame_equal(result.reset_index(drop=True), expected, check_dtype=False)
