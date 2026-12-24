"""A query leaves the frame it reads as it was, and hands results of
window calls on in storage that every operator takes."""

import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col


class TestCallersData:
    @pytest.mark.parametrize(
        "expr",
        [
            col("v").ffill() + 1,
            col("v").shift(0) * 2,
            col("v") - col("v").ffill().over("k"),
            col("v").bfill().over("k") * 3,
        ],
    )
    def test_not_overwritten(self, expr):
        # a fill of integers gives its input back, which the arithmetic
        # after it took for a buffer of its own
        frame = pd.DataFrame({"k": [1, 1, 2], "v": [5, 6, 7]})
        before = frame.copy()
        frame.lazy().with_columns(expr.alias("w")).collect()
        tm.assert_frame_equal(frame, before)

    @pytest.mark.parametrize("dtype", ["int64", "float32", "bool"])
    def test_lag_then_a_sort(self, dtype):
        # (the lag gave a masked array, which the operators after it refused)
        frame = pd.DataFrame({"k": [1, 1, 2, 2], "v": [3, 0, 2, 1]})
        frame["v"] = frame["v"].astype(dtype)
        lagged = frame.lazy().with_columns(col("v").lag(1).over("k").alias("w"))
        got = lagged.sort("v", "k").collect()
        order = frame.sort_values(["v", "k"]).index
        expected = lagged.collect().loc[order].reset_index(drop=True)
        tm.assert_frame_equal(got.reset_index(drop=True), expected)
