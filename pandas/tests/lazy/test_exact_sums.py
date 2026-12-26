"""Grouped sums of floats make up for rounding, as eager pandas' do."""

import math

import numpy as np
import pyarrow as pa
import pytest

from pandas._libs import lazy_groupby as lg

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical.groupby import (
    gates,
    places,
)
from pandas.lazy.physical.groupby.exact_sums import exact_total

N, GROUPS = 20_000, 300


def _keys(kind):
    ids = np.random.default_rng(1).integers(0, GROUPS, N)
    texts = np.char.add("k", ids.astype(str))
    return {
        "int": ids,
        "far ints": ids * 1_000_003 * 7919,
        "sorted": np.sort(ids),
        "float": ids + 0.0,
        "fraction": ids + 0.25,
        "text": pd.array(texts, dtype="str"),
        "categorical": pd.Categorical(texts),
        "time": pd.Timestamp("2020") + pd.to_timedelta(ids, "D"),
        "bool": ids % 2 == 0,
    }[kind]


KINDS = [
    "int",
    "far ints",
    "sorted",
    "float",
    "fraction",
    "text",
    "categorical",
    "time",
    "bool",
]


@pytest.fixture(params=["one thread", "four threads"])
def threads(request, monkeypatch):
    if request.param == "four threads":
        monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 100)
        monkeypatch.setattr(places, "_SHARED_ROWS", 100)
        monkeypatch.setattr(places, "_ROWS_PER_SHARED_PLACE", 1)
        with pd.option_context("compute.lazy.threads", 4):
            yield
    else:
        with pd.option_context("compute.lazy.threads", 1):
            yield


@pytest.mark.parametrize("storage", ["numpy", "arrow"])
@pytest.mark.parametrize("by", [["k"], ["k", "j"]], ids=["one", "two"])
@pytest.mark.parametrize("kind", KINDS)
def test_totals_of_tenths(kind, by, storage, threads):
    rng = np.random.default_rng(0)
    tenths = rng.integers(0, 30, N)
    frame = pd.DataFrame(
        {"k": _keys(kind), "j": rng.integers(0, 3, N), "v": tenths / 10, "n": tenths}
    )
    frame["w"] = frame["v"].where(tenths != 7)
    if storage == "arrow":
        frame = pa.Table.from_pandas(frame).to_pandas(types_mapper=pd.ArrowDtype)
    query = frame.lazy().filter(col("n") > 2).group_by(*by)
    result = query.agg(
        col("v").sum().alias("total"),
        col("w").sum().alias("some"),
        col("w").mean().alias("mean"),
        col("w").count().alias("count"),
    ).collect()
    groups = frame[frame["n"] > 2].groupby(by, sort=False, observed=True)
    exact = groups["v"].agg(math.fsum).to_numpy(dtype=float)
    exact_some = groups["w"].agg(lambda x: math.fsum(x.dropna())).to_numpy(dtype=float)
    total, some, mean = (
        result[name].to_numpy(dtype=float) for name in ("total", "some", "mean")
    )
    # (plain sums get about 40% of them)
    assert (total == exact).mean() > 0.95
    assert (some == exact_some).mean() > 0.95
    tm.assert_numpy_array_equal(mean, some / result["count"].to_numpy(dtype=float))


@pytest.mark.parametrize("storage", ["float64", "float64[pyarrow]"])
@pytest.mark.parametrize("kind", ["int", "far ints", "text"])
def test_infinities(kind, storage):
    key = pd.Series(_keys(kind))
    values = np.ones(N)
    first, second, third = (np.flatnonzero(key == k) for k in key.unique()[:3])
    values[first[1]] = np.inf
    values[second[1]], values[second[3]] = np.inf, -np.inf
    values[third[:3]] = [1.7e308, 1.7e308, -1.7e308]
    frame = pd.DataFrame({"k": key, "v": pd.Series(values).astype(storage)})
    result = frame.lazy().group_by("k").agg(col("v").sum().alias("v")).collect()
    result = result["v"].to_numpy(dtype=float, na_value=np.nan)
    tm.assert_numpy_array_equal(result[:3], np.array([np.inf, np.nan, np.inf]))
    tm.assert_numpy_array_equal(
        result[3:], key.value_counts(sort=False).to_numpy(dtype=float)[3:]
    )


def test_parts_add_up_as_the_whole():
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 50, 5000)
    values = rng.integers(0, 30, 5000) / 10
    values[codes == 1] = np.inf
    parts = np.zeros((4, 2, 50))
    for i, part in enumerate(parts):
        lg.grouped_float_sum(codes, values, i * 1250, (i + 1) * 1250, *part)
    result = exact_total(list(parts))
    expected = np.array([math.fsum(values[codes == code]) for code in range(50)])
    tm.assert_numpy_array_equal(result, expected)


def test_slots_for_the_digits_lost():
    with pytest.raises(ValueError, match="digits lost"):
        lg.grouped_float_sum(np.array([0]), np.ones(1), 0, 1, np.zeros(2), np.zeros(1))
