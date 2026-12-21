"""
Minimal reproducers for the eager pandas and pyarrow gaps recorded in
lazy_dev/docs/upstream/P-pandas-eager-gaps.md.

Plain pandas / pyarrow only (no pandas.lazy). Run on the latest release and
on main before filing anything:

    python lazy_dev/benchmarks/pandas_eager_gaps_repro.py
"""

import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import pandas as pd

warnings.simplefilter("ignore")


def show(label, func):
    try:
        value = func()
    except Exception as err:
        print(f"  {label}: RAISES {type(err).__name__}: {str(err)[:100]}")
        return
    if isinstance(value, (pd.Series, pd.Index)):
        value = f"{value.tolist()} dtype={value.dtype}"
    print(f"  {label}: {value}")


def section(title):
    print(f"\n## {title}")


print("pandas", pd.__version__, "pyarrow", pa.__version__, "numpy", np.__version__)
groups = pd.Series([1, 1, 2, 2])

section("P1 boolean & bool[pyarrow] with NA: one order raises")
masked = pd.Series([True, None, False], dtype="boolean")
arrow = pd.Series([True, None, True], dtype="bool[pyarrow]")
show("boolean & bool[pyarrow]", lambda: masked & arrow)
show("bool[pyarrow] & boolean", lambda: arrow & masked)

section("P2 cumulative functions on bool[pyarrow]")
for dtype in ("bool", "boolean", "bool[pyarrow]"):
    flags = pd.Series([True, False, True], dtype=dtype)
    for name in ("cumsum", "cumprod", "cummin", "cummax"):
        show(f"{dtype}.{name}", lambda flags=flags, name=name: getattr(flags, name)())

section("P3 std / median of bool[pyarrow]: Series raises, groupby works")
flags = pd.Series([True, False, True, True], dtype="bool[pyarrow]")
show("Series.std()", lambda: flags.std())
show("Series.median()", lambda: flags.median())
show("groupby.std()", lambda: flags.groupby(groups).std())
show("groupby.median()", lambda: flags.groupby(groups).median())
show("boolean Series.std()", lambda: flags.astype("boolean").std())
show("boolean Series.median()", lambda: flags.astype("boolean").median())

section("P4 groupby.any result dtype by column type")
columns = {
    "int64[pyarrow]": pd.Series([1, 0, 2, 3], dtype="int64[pyarrow]"),
    "bool[pyarrow]": pd.Series([True, False, True, True], dtype="bool[pyarrow]"),
    "duration[us][pyarrow]": pd.Series(pd.to_timedelta([1, 0, 2, 3], unit="s")).astype(
        "duration[us][pyarrow]"
    ),
    "string (NA)": pd.Series(["a", "", "b", "c"], dtype="string"),
}
for name, column in columns.items():
    show(f"{name} groupby.any", lambda column=column: column.groupby(groups).any())
    show(f"{name} Series.any", lambda column=column: column.any())

section("P5 Series.diff result dtype by integer width")
for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "bool"):
    show(dtype, lambda dtype=dtype: str(pd.Series([1, 0, 1], dtype=dtype).diff().dtype))

section("P6 fillna with a value of another type")
show("float64.fillna('z')", lambda: pd.Series([1.0, None]).fillna("z"))
show("Float64.fillna('z')", lambda: pd.Series([1.0, None], dtype="Float64").fillna("z"))
show(
    "double[pyarrow].fillna('z')",
    lambda: pd.Series([1.0, None], dtype="double[pyarrow]").fillna("z"),
)
show("str.fillna(1)", lambda: pd.Series(["a", None], dtype="str").fillna(1))
show("string.fillna(1)", lambda: pd.Series(["a", None], dtype="string").fillna(1))

section("P7 an object column of strings becomes str as a group key")
frame = pd.DataFrame({"k": pd.Series(["a", "b", "a"], dtype=object), "v": [1, 2, 3]})
show(
    "groupby(k).sum().reset_index().k",
    lambda: frame.groupby("k").v.sum().reset_index().k,
)
show("groupby(v).k.min()", lambda: frame.groupby("v").k.min())
show("drop_duplicates('k').k", lambda: frame.drop_duplicates("k").k)

section("P8 clip an integer column to fractional bounds")
for dtype in ("int64", "Int64", "int64[pyarrow]"):
    show(dtype, lambda dtype=dtype: pd.Series([1, 5, 9], dtype=dtype).clip(2.5, 7.5))

section("P9 isin result dtype")
for dtype in ("float64", "Int64", "int64[pyarrow]", "string"):
    values = ["a", None] if dtype == "string" else [1, None]
    column = pd.Series(values, dtype=dtype)
    show(dtype, lambda column=column: column.isin(["a", 1]))

section("P10 error class of integer + text")
show("int64 + 'z'", lambda: pd.Series([1]) + "z")
show("Int64 + 'z'", lambda: pd.Series([1], dtype="Int64") + "z")
show("int64[pyarrow] + 'z'", lambda: pd.Series([1], dtype="int64[pyarrow]") + "z")

section("A21 pyarrow: a hash aggregate given another function's options")
table = pa.table({"g": [1, 1, 2, 2], "f": [1.0, 2.0, 3.0, 5.0]})


def grouped(func, options):
    result = table.group_by("g").aggregate([("f", func, options)])
    return result.column(f"f_{func}").to_pylist()


show(
    "stddev, VarianceOptions(ddof=1)",
    lambda: grouped("stddev", pc.VarianceOptions(ddof=1)),
)
show(
    "stddev, ScalarAggregateOptions()",
    lambda: grouped("stddev", pc.ScalarAggregateOptions()),
)
show("stddev, CountOptions()", lambda: grouped("stddev", pc.CountOptions()))
show("sum, VarianceOptions(ddof=1)", lambda: grouped("sum", pc.VarianceOptions(ddof=1)))
show(
    "scalar pc.stddev, ScalarAggregateOptions()",
    lambda: pc.stddev(table["f"], options=pc.ScalarAggregateOptions()),
)

section("A22 pyarrow: cumulative kernels by type")
arrays = {
    "bool": pa.array([True, False]),
    "duration": pa.array([1, 2], pa.duration("us")),
    "timestamp": pa.array([1, 2], pa.timestamp("us")),
    "string": pa.array(["a", "b"]),
    "int8": pa.array([1, 2], pa.int8()),
}
for name in ("cumulative_sum", "cumulative_min", "cumulative_max"):
    outcome = {}
    for kind, values in arrays.items():
        try:
            getattr(pc, name)(values)
            outcome[kind] = "ok"
        except pa.ArrowNotImplementedError:
            outcome[kind] = "no kernel"
    print(f"  {name}: {outcome}")
