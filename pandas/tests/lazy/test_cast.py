"""``cast``: every mode gives eager ``astype``, values and dtype, and the
plan names that dtype; a cast eager refuses is refused everywhere."""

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
