"""Sums and means of float32 columns.

Every evaluator adds the values up in float64 and rounds the result to
float32 once, which gives the float32 nearest the true sum or mean. Eager
adds in float32 and is off in the last bits for a good share of the groups
of a large column, so the reference here is computed, not taken from eager.
"""

import math

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

STORAGES = {"numpy": "float32", "masked": "Float32", "arrow": "float[pyarrow]"}
MODES = {
    "default": {"use_physical_planner": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}


def _frame(storage):
    rng = np.random.default_rng(11)
    n = 40_000
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 25, n),
            # values of very different sizes: float32 addition loses bits
            "x": (rng.normal(size=n) * 10.0 ** rng.integers(-3, 4, n)).astype(
                "float32"
            ),
        }
    )
    frame["x"] = frame["x"].astype(STORAGES[storage])
    if storage != "numpy":
        frame.loc[rng.random(n) < 0.05, "x"] = pd.NA
    return frame


def _rounded_once(values, func):
    """The float32 nearest the exact sum or mean of the present values."""
    present = [float(v) for v in values if not pd.isna(v)]
    total = math.fsum(present)
    return np.float32(total if func == "sum" else total / len(present))


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("func", ["sum", "mean"])
class TestFloat32Accumulation:
    def test_grouped(self, storage, func):
        frame = _frame(storage)
        expected = (
            frame.groupby("k")["x"]
            .apply(_rounded_once, func)
            .astype(STORAGES[storage])
            .rename("o")
        )
        query = frame.lazy().group_by("k").agg(getattr(col("x"), func)().alias("o"))
        assert str(query.schema.fields["o"].to_pandas_dtype()) == STORAGES[storage]
        for mode, kwargs in MODES.items():
            got = query.collect(**kwargs).set_index("k")["o"].sort_index()
            tm.assert_series_equal(
                got, expected, check_exact=True, check_index_type=False, obj=mode
            )

    def test_whole_column(self, storage, func):
        frame = _frame(storage)
        expected = _rounded_once(frame["x"], func)
        dtype = STORAGES[storage]
        if (storage, func) == ("arrow", "mean"):
            # Arrow's mean of a float column is a double: nothing to round
            dtype = "double[pyarrow]"
        query = frame.lazy().select(getattr(col("x"), func)().alias("o")).head(1)
        assert str(query.schema.fields["o"].to_pandas_dtype()) == dtype
        for mode, kwargs in MODES.items():
            got = query.collect(**kwargs)["o"]
            assert str(got.dtype) == dtype, mode
            assert np.float32(got.iloc[0]) == expected, mode


def test_eager_adds_in_float32():
    # the reason the reference above is not eager: remove this file's rule
    # from EAGER_DIFFERENCES.md if this ever fails
    frame = _frame("numpy")
    eager = frame.groupby("k")["x"].sum()
    exact = frame.groupby("k")["x"].apply(_rounded_once, "sum")
    assert (eager.to_numpy() != exact.to_numpy()).any()


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("func", ["sum", "mean", "std", "var"])
@pytest.mark.parametrize("rows", [300, 40_000])
def test_spread_and_windows_are_added_up_in_float64(storage, func, rows):
    # std and var were added up in float32, and so were the sums of a
    # window: off in the last digits from a few hundred rows on, and not
    # alike in the evaluators
    rng = np.random.default_rng(5)
    values = (rng.normal(size=rows) * 10.0 ** rng.integers(-3, 4, rows)).astype(
        "float32"
    )
    frame = pd.DataFrame({"k": rng.integers(0, 4, rows), "x": values})
    frame["x"] = frame["x"].astype(STORAGES[storage])
    wide = pd.Series(values, dtype="float64")
    whole = np.float32(getattr(wide, func)())
    grouped = getattr(wide.groupby(frame["k"]), func)().to_numpy().astype("float32")
    measure = getattr(col("x"), func)()
    lazy = frame.lazy()
    one_row = {
        "agg": lazy.agg(measure.alias("o")),
        "over": lazy.select(measure.over().alias("o")).head(1),
    }
    by_group = {
        "group_by": lazy.group_by("k").agg(measure.alias("o")),
        "over": lazy.select("k", measure.over("k").alias("o")).distinct("k"),
    }
    for mode, kwargs in MODES.items():
        for shape, query in one_row.items():
            got = query.collect(**kwargs)["o"].iloc[0]
            assert np.float32(got) == whole, (mode, shape)
        for shape, query in by_group.items():
            got = query.sort("k").collect(**kwargs)["o"]
            result = got.to_numpy(dtype="float32", na_value=np.nan)
            tm.assert_numpy_array_equal(result, grouped, obj=f"{mode} {shape}")
