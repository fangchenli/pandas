"""Functions of a literal or of a whole-column aggregate: those of a column of one row,
whose value goes to every row of the result."""

import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)

TOP = col("x").max()

CASES = {
    "fill_null": (TOP.fill_null(0), 2.5),
    "isin": (TOP.isin([2.5]), True),
    "between": (TOP.between(3, 4), False),
    "not": (~(TOP > 1), False),
    "fill_a_flag": ((TOP > 1).fill_null(False), True),
    "sum_of_a_flag": ((TOP > 1).sum(), 1),
    "count": (TOP.count(), 1),
    "shift": (TOP.shift(1), None),
    "cum_max": (TOP.cum_max(), 2.5),
    "clip": (TOP.clip(0, 1), 1.0),
    "when": (when(TOP > 1).then(1).otherwise(0), 1),
    "text": (col("t").max().str.upper(), "B"),
    "literal": (lit(None).fill_null(3), 3),
}


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize("name", CASES)
def test_in_every_row(name, dtype, reference):
    frame = pd.DataFrame({"x": pd.array([1.0, 2.5, None], dtype), "t": ["a", "b", "a"]})
    expr, value = CASES[name]
    ways = {"optimize": False, "use_physical_planner": False} if reference else {}
    result = frame.lazy().select("t", expr.alias("r")).collect(**ways)["r"]
    if value is None:
        assert result.isna().all()
    else:
        assert result.tolist() == [value] * 3


@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
def test_beside_a_column(dtype):
    frame = pd.DataFrame({"x": pd.array([1.0, None], dtype), "y": [7.0, 8.0]})
    query = frame.lazy().select(
        col("x").max().fill_null(col("y")).alias("a"),
        col("x").min().is_null().alias("b"),
        when(col("y") > 7).then(col("x").max()).otherwise(col("x")).alias("c"),
    )
    expected = pd.DataFrame(
        {"a": [1.0, 1.0], "b": [False, False], "c": pd.array([1.0, 1.0], dtype)}
    )
    tm.assert_frame_equal(query.collect(), expected, check_dtype=False)


def test_the_largest_of_no_date():
    # the largest of no Arrow date is ``pd.NA``
    dates = pd.array([None, None], dtype="date32[pyarrow]")
    frame = pd.DataFrame({"d": dates, "k": [1, 2]})
    query = frame.lazy().select(
        when(col("k") > 1).then(col("d")).otherwise(col("d").max()).alias("r")
    )
    assert query.collect()["r"].isna().all()
