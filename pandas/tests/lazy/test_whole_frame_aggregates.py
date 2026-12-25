"""Aggregates of a whole column of every type: ``frame.agg`` gives what ``select``
gives, in the type it plans, as eager pandas has it where eager has an answer."""

import datetime
import decimal

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import (
    col,
    scan,
)

pa = pytest.importorskip("pyarrow")

ROWS = 60
_K = np.random.default_rng(0).integers(0, ROWS, ROWS)
_DAYS = pd.to_datetime(_K * 86400, unit="s")


def _arrow(values, arrow_type):
    return pd.array(values, dtype=pd.ArrowDtype(arrow_type))


COLUMNS = {
    "int8": lambda: pd.Series(_K, dtype="int8"),
    "int64": lambda: pd.Series(_K * 2**40 + 1),
    "uint64": lambda: pd.Series(_K.astype("u8") + np.uint64(2**62)),
    "float32": lambda: pd.Series(_K / 4, dtype="float32"),
    "float64": lambda: pd.Series(_K / 3),
    "bool": lambda: pd.Series(_K % 2 == 0),
    "Int64": lambda: pd.Series(_K * 2**40 + 1, dtype="Int64"),
    "UInt64": lambda: pd.Series(_K.astype("u8") + np.uint64(2**62), dtype="UInt64"),
    "Float64": lambda: pd.Series(_K / 3, dtype="Float64"),
    "boolean": lambda: pd.Series(_K % 2 == 0, dtype="boolean"),
    "str": lambda: pd.Series([f"t{v}" for v in _K], dtype="str"),
    "string": lambda: pd.Series([f"t{v}" for v in _K], dtype="string"),
    "text objects": lambda: pd.Series([f"t{v}" for v in _K], dtype=object),
    "date objects": lambda: pd.Series(list(_DAYS.date), dtype=object),
    "decimal objects": lambda: pd.Series(
        [decimal.Decimal(int(v)) / 4 for v in _K], dtype=object
    ),
    "datetime": lambda: pd.Series(_DAYS).astype("datetime64[us]"),
    "zoned": lambda: pd.Series(_DAYS.tz_localize("Asia/Tokyo")),
    "timedelta": lambda: pd.Series(_DAYS - _DAYS[0]).astype("timedelta64[ns]"),
    "category": lambda: pd.Series([f"c{v % 7}" for v in _K], dtype="category"),
    "arrow int32": lambda: pd.Series(_arrow(_K, pa.int32())),
    "arrow double": lambda: pd.Series(_arrow(_K / 3, pa.float64())),
    "arrow bool": lambda: pd.Series(_arrow(_K % 2 == 0, pa.bool_())),
    "arrow text": lambda: pd.Series(_arrow([f"t{v}" for v in _K], pa.string())),
    "arrow date": lambda: pd.Series(_arrow(list(_DAYS.date), pa.date32())),
    "arrow time": lambda: pd.Series(
        _arrow([datetime.time(v % 24, v) for v in _K.tolist()], pa.time64("us"))
    ),
    "arrow timestamp": lambda: pd.Series(_arrow(_DAYS, pa.timestamp("ms"))),
    "arrow duration": lambda: pd.Series(_arrow(_DAYS - _DAYS[0], pa.duration("s"))),
    "arrow decimal": lambda: pd.Series(
        _arrow([decimal.Decimal(int(v)) / 4 for v in _K], pa.decimal128(12, 2))
    ),
}
FUNCTIONS = [
    *("sum", "mean", "median", "std", "var", "min", "max"),
    *("first", "last", "count", "n_unique", "any", "all"),
]
NO_TRUTH = ("str", "string", "category", "arrow text")
GAPS = {
    "full": lambda s: s,
    "gaps": lambda s: s.mask(np.arange(ROWS) % 3 == 0),
    "only missing": lambda s: s.mask(np.ones(ROWS, dtype=bool)),
    "empty": lambda s: s[:0],
}


def _collected(query, **how):
    """The one value and its column's type, or the error."""
    try:
        column = query.collect(**how)["r"]
    except Exception as error:
        return error, None
    value = column.iloc[0]
    return (None if pd.isna(value) else value), column.dtype


def _same(left, right):
    if isinstance(left, Exception) or isinstance(right, Exception):
        return isinstance(left, Exception) and isinstance(right, Exception)
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float, decimal.Decimal, np.number)):
        return np.isclose(float(left), float(right), rtol=1e-6, atol=0)
    if isinstance(left, (pd.Timestamp, pd.Timedelta, datetime.timedelta)):
        return abs(left - right) <= pd.Timedelta(1, "us")
    return left == right


@pytest.mark.parametrize("gaps", GAPS)
@pytest.mark.parametrize("name", COLUMNS)
def test_agg_gives_what_select_and_the_reference_give(name, gaps):
    frame = pd.DataFrame({"v": GAPS[gaps](COLUMNS[name]())}).lazy()
    for function in FUNCTIONS:
        if function in ("any", "all") and name in NO_TRUTH:
            continue  # (refused when the query is made)
        value = getattr(col("v"), function)().alias("r")
        found, dtype = _collected(frame.agg(value))
        where = f"{function}: {found!r}"
        reference, _ = _collected(
            frame.agg(value), optimize=False, use_physical_planner=False
        )
        assert _same(found, reference), f"{where}, reference {reference!r}"
        if gaps == "empty":
            continue  # (``select`` of no rows)
        selected, selected_dtype = _collected(frame.select(value))
        assert _same(found, selected), f"{where}, select {selected!r}"
        assert dtype == selected_dtype, where


@pytest.mark.parametrize("function", ["min", "max", "first", "last", "mean", "std"])
@pytest.mark.parametrize("gaps", GAPS)
@pytest.mark.parametrize(
    "name", [n for n in COLUMNS if n.startswith("arrow") or n in ("datetime", "Int64")]
)
def test_result_has_the_planned_type(name, gaps, function):
    frame = pd.DataFrame({"v": GAPS[gaps](COLUMNS[name]())}).lazy()
    query = frame.agg(getattr(col("v"), function)().alias("r"))
    found, dtype = _collected(query)
    if dtype is not None:
        assert dtype == query.schema["r"].to_pandas_dtype()


@pytest.mark.parametrize("function", ["first", "last", "min", "max"])
@pytest.mark.parametrize("dtype", ["datetime64[us]", "timedelta64[us]"])
def test_only_missing_times_of_a_parquet_file(tmp_path, dtype, function):
    path = str(tmp_path / "times.parquet")
    pd.DataFrame({"v": pd.Series([None, None], dtype=dtype)}).to_parquet(path)
    result = scan(path).agg(getattr(col("v"), function)().alias("r")).collect()
    assert result.dtypes.iloc[0] == dtype
    assert result.iloc[0, 0] is pd.NaT


def test_extremes_past_the_int64_range():
    values = pd.Series([2**63 + 5, None, 2**64 - 1], dtype="UInt64")
    result = (
        pd.DataFrame({"v": values})
        .lazy()
        .agg(col("v").min().alias("low"), col("v").max().alias("high"))
        .collect()
    )
    assert result.loc[0].tolist() == [2**63 + 5, 2**64 - 1]


def test_first_and_last_of_objects_skip_missing_values():
    values = pd.Series([np.nan, None, "a", "b", pd.NaT], dtype=object)
    result = (
        pd.DataFrame({"v": values})
        .lazy()
        .agg(col("v").first().alias("f"), col("v").last().alias("l"))
        .collect()
    )
    assert result.loc[0].tolist() == ["a", "b"]


def test_nan_of_an_arrow_column_is_no_distinct_value():
    array = pa.array([1.0, float("nan"), None, 1.0])
    frame = pd.DataFrame({"v": pd.arrays.ArrowExtensionArray(array)})
    result = frame.lazy().agg(col("v").n_unique().alias("n")).collect()
    assert result["n"].tolist() == [1]


@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]", "Float64"])
def test_mean_without_a_value_in_a_comparison(dtype):
    frame = pd.DataFrame({"i": pd.array([1, 2], dtype=dtype)}).lazy()
    mean = frame.filter(col("i") > 5).agg(col("i").mean().alias("m"))
    joined = frame.join(mean, how="cross")
    assert len(joined.filter(col("i") < col("m")).collect()) == 0
    assert len(joined.filter(col("m").is_null()).collect()) == 2


@pytest.mark.parametrize("dtype", ["string", "string[python]", "str"])
def test_largest_text_without_a_value_in_a_comparison(dtype):
    frame = pd.DataFrame({"s": pd.array(["a", "b"], dtype=dtype)}).lazy()
    largest = frame.filter(col("s") > "c").agg(col("s").max().alias("m"))
    joined = frame.join(largest, how="cross")
    assert len(joined.filter(col("s") < col("m")).collect()) == 0
    assert len(joined.filter(col("m").is_null()).collect()) == 2
