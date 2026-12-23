"""Quantile, grouped and over a whole column, in every evaluator.

The result type follows one rule on every storage: "lower", "higher" and
"nearest" give one of the column's own values, so the column's dtype;
"linear" and "midpoint" give a float64 in the column's storage. A boolean
column counts as 0 / 1. Eager agrees on the values wherever it answers; its
types depend on storage and on whether the quantile is grouped.
"""

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import col
from pandas.tests.lazy.test_evaluators_agree import check

pytest.importorskip("pyarrow")

ELEMENT = ("lower", "higher", "nearest")
FLOAT = {"numpy": "float64", "masked": "Float64", "arrow": "double[pyarrow]"}
STORAGES = {
    "numpy": {},
    "masked": {
        "i": "Int64",
        "u8": "UInt8",
        "f": "Float64",
        "f4": "Float32",
        "b": "boolean",
    },
    "arrow": {
        "k": "int64[pyarrow]",
        "s": "string[pyarrow]",
        "i": "int64[pyarrow]",
        "u8": "uint8[pyarrow]",
        "f": "double[pyarrow]",
        "f4": "float[pyarrow]",
        "b": "bool[pyarrow]",
        "d": "timestamp[ns][pyarrow]",
        "td": "duration[ns][pyarrow]",
    },
}
BOOLS_AS = {"numpy": "uint8", "masked": "UInt8", "arrow": "uint8[pyarrow]"}


def _frame(storage):
    rng = np.random.default_rng(7)
    n = 600
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 6, n),
            "s": rng.choice(list("abc"), n),
            "i": rng.integers(-50, 50, n),
            "u8": rng.integers(0, 200, n).astype("uint8"),
            "f": rng.normal(size=n),
            "f4": rng.normal(size=n).astype("float32"),
            "b": rng.random(n) > 0.5,
            "d": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 1000, n), unit="D"),
            "td": pd.to_timedelta(rng.integers(0, 1000, n), unit="h"),
        }
    ).astype(STORAGES[storage])
    missing = rng.random(n) < 0.1
    if storage == "numpy":
        frame.loc[missing, "f"] = np.nan
    else:
        for name in ("i", "u8", "f", "f4", "b"):
            frame.loc[missing, name] = pd.NA
    return frame


def _expected_dtype(frame, column, interpolation, storage):
    dtype = frame[column].dtype
    if column in ("d", "td") or interpolation in ELEMENT:
        return dtype
    return FLOAT[storage]


@pytest.mark.parametrize("storage", list(STORAGES))
@pytest.mark.parametrize("column", ["i", "u8", "f", "f4", "b", "d", "td"])
@pytest.mark.parametrize(
    "q, interpolation",
    [
        (0.5, "linear"),
        (0.25, "linear"),
        (0.9, "lower"),
        (0.1, "higher"),
        (0.3, "nearest"),
        (0.7, "midpoint"),
        (0.0, "linear"),
        (1.0, "lower"),
    ],
)
class TestQuantile:
    @pytest.mark.parametrize("keys", [["k"], ["k", "s"]])
    def test_grouped(self, storage, column, q, interpolation, keys):
        frame = _frame(storage)
        reference = frame
        if column == "b":
            # eager has no quantile of a NumPy bool column
            reference = frame.astype({"b": BOOLS_AS[storage]})
        expected = (
            reference.groupby(keys, sort=False)[column]
            .quantile(q, interpolation=interpolation)
            .reset_index(name="x")
        )
        expected["x"] = expected["x"].astype(
            _expected_dtype(frame, column, interpolation, storage)
        )
        check(
            frame.lazy()
            .group_by(*keys)
            .agg(col(column).quantile(q, interpolation).alias("x")),
            expected,
        )

    def test_whole_column(self, storage, column, q, interpolation):
        frame = _frame(storage)
        reference = frame[column]
        if column == "b":
            # eager has none of a whole boolean column on any storage
            reference = reference.astype(BOOLS_AS[storage])
        value = reference.quantile(q, interpolation=interpolation)
        expected = pd.DataFrame(
            {
                "x": pd.Series([value] * len(frame)).astype(
                    _expected_dtype(frame, column, interpolation, storage)
                )
            }
        )
        check(
            frame.lazy().select(col(column).quantile(q, interpolation).alias("x")),
            expected,
        )


def test_grouped_quantile_beside_other_aggregates():
    frame = _frame("numpy")
    expected = (
        frame.groupby("k", sort=False)
        .agg(total=("i", "sum"), high=("f", "max"))
        .assign(
            mid=frame.groupby("k", sort=False)["f"].quantile(0.5),
            low=frame.groupby("k", sort=False)["i"].quantile(0.1, "lower"),
        )
        .reset_index()[["k", "total", "mid", "high", "low"]]
    )
    check(
        frame.lazy()
        .group_by("k")
        .agg(
            col("i").sum().alias("total"),
            col("f").quantile(0.5).alias("mid"),
            col("f").max().alias("high"),
            col("i").quantile(0.1, "lower").alias("low"),
        ),
        expected,
    )


def test_quantile_of_text_is_refused():
    frame = pd.DataFrame({"k": [1, 1, 2], "s": ["a", "b", "c"]})
    with pytest.raises(TypeError):
        frame.lazy().group_by("k").agg(col("s").quantile(0.5).alias("x")).collect()


@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint"])
@pytest.mark.parametrize("filtered", [False, True])
def test_grouped_quantiles_on_the_group_codes(interpolation, filtered):
    # NaN skipped, a group of only NaN, missing keys dropped, a describe's
    # quantiles of one column together, a median beside them
    rng = np.random.default_rng(11)
    n = 3_000
    keys = rng.integers(0, 40, n).astype(float)
    keys[rng.random(n) < 0.05] = np.nan
    values = rng.normal(size=n)
    values[rng.random(n) < 0.1] = np.nan
    values[keys == 3] = np.nan
    frame = pd.DataFrame({"k": keys, "f": values, "i": rng.integers(-9, 9, n)})
    lazy = frame.lazy()
    if filtered:
        lazy = lazy.filter(col("i") != 0)
        frame = frame[frame["i"] != 0]
    query = lazy.group_by("k").agg(
        col("f").quantile(0.25, interpolation).alias("q1"),
        col("f").quantile(0.5, interpolation).alias("q2"),
        col("f").quantile(0.75, interpolation).alias("q3"),
        col("f").median().alias("median"),
        col("i").median().alias("i_median"),
        col("i").quantile(0.3, interpolation).alias("i_q"),
    )
    grouped = frame.groupby("k", sort=False)
    expected = pd.DataFrame(
        {
            "q1": grouped["f"].quantile(0.25, interpolation),
            "q2": grouped["f"].quantile(0.5, interpolation),
            "q3": grouped["f"].quantile(0.75, interpolation),
            "median": grouped["f"].median(),
            "i_median": grouped["i"].median(),
            "i_q": grouped["i"].quantile(0.3, interpolation),
        }
    ).reset_index()
    if interpolation in ELEMENT:
        expected["i_q"] = expected["i_q"].astype("int64")
    check(query, expected)
