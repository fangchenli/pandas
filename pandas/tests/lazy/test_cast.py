"""``cast``: every mode gives eager ``astype``, values and dtype, and the
plan names that dtype; a cast eager refuses is refused everywhere."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.ir import Literal

pytest.importorskip("pyarrow")

pytestmark = pytest.mark.filterwarnings(
    "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
)

MODES = {
    "default": {"use_physical_planner": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
ORDERED = pd.CategoricalDtype(["q", "p", "zz"], ordered=True)
TARGETS = {
    "str": "str",
    "string": "string",
    "float64": "float64",
    "int64": "int64",
    "Int64": "Int64",
    "string[pyarrow]": "string[pyarrow]",
    "int64[pyarrow]": "int64[pyarrow]",
    "double[pyarrow]": "double[pyarrow]",
    "python str": str,
    "python float": float,
    "bool": "bool",
    "datetime64[ns]": "datetime64[ns]",
    "categorical": ORDERED,
}


def _frame():
    return pd.DataFrame(
        {
            "i": [1, 2],
            "f": [1.5, 2.5],
            "s": ["p", "q"],
            "c": pd.Categorical(["p", "q"]),
            "ci": pd.Categorical([1, 2]),
            "a": pd.array([1, 2], dtype="int64[pyarrow]"),
            "m": pd.array([1, None], dtype="Int64"),
        }
    )


@pytest.mark.parametrize("column", ["i", "f", "s", "c", "ci", "a", "m"])
@pytest.mark.parametrize("target", TARGETS)
def test_matches_astype(column, target):
    if target == "categorical" and column not in ("s", "c"):
        pytest.skip("values outside the categories: eager deprecates the cast")
    frame = _frame()
    dtype = TARGETS[target]
    query = frame.lazy().select(col(column).cast(dtype).alias("z"))
    try:
        expected = frame[column].astype(dtype).rename("z").to_frame()
    except (TypeError, ValueError) as err:
        # ArrowInvalid is a ValueError
        for kwargs in MODES.values():
            with pytest.raises(type(err).__mro__[-3]):
                query.collect(**kwargs)
        return
    assert query.schema.fields["z"].to_pandas_dtype() == expected["z"].dtype
    for mode, kwargs in MODES.items():
        tm.assert_frame_equal(query.collect(**kwargs), expected, obj=mode)


def test_cast_to_category_takes_its_categories_from_the_values():
    # the one cast whose dtype no plan can name: the plan says object
    frame = _frame()
    query = frame.lazy().select(col("s").cast("category").alias("z"))
    assert query.schema.fields["z"].to_pandas_dtype() == object
    for kwargs in MODES.values():
        got = query.collect(**kwargs)["z"]
        assert got.dtype == pd.CategoricalDtype(["p", "q"])
        assert got.tolist() == ["p", "q"]


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize(
    "value, dtype",
    [
        (lit(1), "Int64"),
        (lit(1), "float32"),
        (lit(1.5), "double[pyarrow]"),
        (lit("a"), "str"),
        (lit(None), "float64"),
        (lit(pd.Timestamp("2020-01-01")), "datetime64[ns]"),
        (lit(pd.Timedelta(1)), "timedelta64[ns]"),
        (col("a").sum(), "Int64"),
        (col("s").max(), "string"),
    ],
)
def test_cast_of_one_value_is_a_column(value, dtype, mode):
    df = pd.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "z"]})
    one = value._ir.value if isinstance(value._ir, Literal) else None
    if one is None and dtype != "float64":
        one = 6 if dtype == "Int64" else "z"
    result = df.lazy().select("a", value.cast(dtype).alias("o")).collect(**MODES[mode])
    tm.assert_series_equal(result["o"], pd.Series([one] * 3, name="o").astype(dtype))


def _nullable_sources():
    import numpy as np

    return pd.DataFrame(
        {
            "i": [1, -2, 3, 2**40],
            "big": [2**62 + 1, 1, 2, 3],
            "f": [1.0, float("nan"), -0.0, 3.0],
            "frac": [1.5, float("nan"), 2.0, 3.0],
            "b": [True, False, True, False],
            "m": pd.array([1, None, 3, -4], dtype="Int64"),
            "mf": pd.array([1.5, None, 3.0, 4.0], dtype="Float64"),
            "mb": pd.array([True, None, False, True], dtype="boolean"),
            "ai": pd.array([1, None, 3, 4], dtype="int64[pyarrow]"),
            "af": pd.array([1.0, None, np.nan, 4.0], dtype="double[pyarrow]"),
            "at": pd.array(
                pd.date_range("2020", periods=4, freq="D"),
                dtype="timestamp[us][pyarrow]",
            ),
            "s": pd.array(["p", None, "q", "r"], dtype="str"),
            "sa": pd.array(["p", None, "q", "r"], dtype="string[pyarrow]"),
            "sn": pd.array(["p", None, "q", "r"], dtype="string"),
        }
    )


# (ArrowNotImplementedError is a NotImplementedError, ArrowInvalid a
# ValueError)
REFUSED = (TypeError, ValueError, OverflowError, NotImplementedError)

NULLABLE_TARGETS = [
    "Int64",
    "Int32",
    "UInt8",
    "Float64",
    "Float32",
    "boolean",
    "int64[pyarrow]",
    "double[pyarrow]",
    "float[pyarrow]",
    "bool[pyarrow]",
    "timestamp[ms][pyarrow]",
    "str",
    "string",
    "string[pyarrow]",
]


@pytest.mark.parametrize("target", NULLABLE_TARGETS)
@pytest.mark.parametrize("column", list(_nullable_sources().columns))
def test_casts_to_types_held_in_arrow(column, target):
    # a cast to a nullable, Arrow or text type was handed to eager pandas;
    # Arrow's checked cast now does it where eager would give the same
    from pandas.lazy.backends.convert import conversion_ledger

    frame = _nullable_sources()
    query = frame.lazy().select(col(column).cast(target).alias("z"))
    try:
        expected = frame[column].astype(target).rename("z").to_frame()
    except REFUSED:
        with pytest.raises(REFUSED):
            query.collect()
        return
    with conversion_ledger() as ledger:
        got = query.collect()
    tm.assert_frame_equal(got, expected)
    exact_numbers = ["Int64", "Float64", "boolean", "int64[pyarrow]"]
    exact_numbers += ["double[pyarrow]", "bool[pyarrow]"]
    covered = (
        column in ("i", "f", "b", "m", "mb", "ai") and target in exact_numbers
    ) or (
        column in ("s", "sa", "sn", "i", "big", "m", "ai")
        and target in ("str", "string[pyarrow]")
    )
    if covered:
        assert ledger.fallbacks == [], ledger.fallbacks


@pytest.mark.parametrize("target", ["str", "string", "string[pyarrow]", "object"])
@pytest.mark.parametrize(
    "values",
    [
        pd.array([1, None], "Int64"),
        pd.array(["a", None], "str"),
        pd.array(["a", None], object),
        pd.Categorical(["a", None]),
        pd.array([1.5, np.nan]),
        pd.to_datetime(["2020-01-01", None]),
        pd.to_timedelta([1, None]),
    ],
    ids=lambda values: str(values.dtype),
)
def test_text_of_a_column_with_missing_values_may_be_missing(values, target):
    lazy = pd.DataFrame({"x": values}).lazy().select(col("x").cast(target).alias("x"))
    assert lazy.collect()["x"].isna().tolist() == [False, True]
    assert lazy.schema["x"].nullable


def test_text_of_integers_is_not_missing():
    lazy = pd.DataFrame({"x": [1, 2]}).lazy().select(col("x").cast("str").alias("x"))
    assert not lazy.schema["x"].nullable
