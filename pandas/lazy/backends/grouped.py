"""
The group-by both evaluators hand to pandas.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from pandas._typing import DtypeObj

    from pandas import (
        DataFrame,
        Series,
    )
    from pandas.lazy.ir import Call

# output name -> (column, pandas aggregation by name or as a function)
NamedAggregates: TypeAlias = "dict[str, tuple[str, str | Callable[..., Any]]]"
QuantileInterpolation: TypeAlias = Literal[
    "linear", "lower", "higher", "nearest", "midpoint"
]
# output name -> (column, q, interpolation)
Quantiles: TypeAlias = "dict[str, tuple[str, float, QuantileInterpolation]]"

# interpolations whose result is one of the column's own values
ELEMENT_INTERPOLATIONS = frozenset({"lower", "higher", "nearest"})


def quantile_arguments(call: Call) -> tuple[float, QuantileInterpolation]:
    """``(q, interpolation)`` of a quantile call, with its defaults."""
    kwargs = call.kwargs
    return kwargs.get("q", 0.5), kwargs.get("interpolation", "linear")


def bools_as_integers(values: Series) -> Series:
    """A boolean column as 0 / 1 in its own storage; anything else as it is.

    Eager has no quantile of a NumPy ``bool`` column (it raises) and none of
    a whole ``boolean`` or ``bool[pyarrow]`` column, while a grouped masked
    or Arrow boolean column counts as 0 / 1. Here every one does.
    """
    dtype = values.dtype
    if dtype == bool:
        return values.astype("uint8")
    if str(dtype) == "boolean":
        return values.astype("UInt8")
    if str(dtype) == "bool[pyarrow]":
        return values.astype("uint8[pyarrow]")
    return values


# aggregates of a float32 column that add its values up
_ACCUMULATED = frozenset({"sum", "mean"})
_WIDE = {
    "float32": "float64",
    "Float32": "Float64",
    "float[pyarrow]": "double[pyarrow]",
}


# aggregates whose integer result is 64 bits wide, per group as over the
# whole column (eager keeps a grouped sum narrow while every group's total
# fits and widens when one does not; lazy_dev/docs/EAGER_DIFFERENCES.md)
_TOTALS = frozenset({"sum", "prod"})
_WIDE_INTS = {
    **dict.fromkeys(("int8", "int16", "int32"), "int64"),
    **dict.fromkeys(("uint8", "uint16", "uint32"), "uint64"),
    **dict.fromkeys(("Int8", "Int16", "Int32"), "Int64"),
    **dict.fromkeys(("UInt8", "UInt16", "UInt32"), "UInt64"),
    **dict.fromkeys(
        ("int8[pyarrow]", "int16[pyarrow]", "int32[pyarrow]"), "int64[pyarrow]"
    ),
    **dict.fromkeys(
        ("uint8[pyarrow]", "uint16[pyarrow]", "uint32[pyarrow]"), "uint64[pyarrow]"
    ),
}


def ints_as_64_bits(values: Series) -> Series:
    """An integer column narrower than 64 bits as the 64-bit integer of its
    sign, in its own storage; anything else as it is. A grouped sum or
    product of it is then 64 bits wide whatever the totals."""
    wide = _WIDE_INTS.get(str(values.dtype))
    return values if wide is None else values.astype(wide)


def float32_as_float64(values: Series) -> Series:
    """A float32 column as float64 in its own storage; anything else as it
    is.

    A sum or mean of float32 values is added up in float64 and rounded to
    float32 once, which gives the float32 nearest the true result. Eager
    adds in float32 and is off in the last bits for about a third of the
    groups of a large column; the kernels of the physical engine add in
    float64, so this is also what makes the evaluators agree.
    """
    wide = _WIDE.get(str(values.dtype))
    return values if wide is None else values.astype(wide)


def one_zero(ser: Series) -> Series:
    """A group key column with -0.0 read as 0.0 when it is an Arrow float
    column: eager groups those by their bits (two groups for the two
    zeros), unlike NumPy and masked floats, and unlike its own
    ``drop_duplicates``."""
    import pyarrow as pa

    arrow = getattr(ser.dtype, "pyarrow_dtype", None)
    if arrow is not None and pa.types.is_floating(arrow):
        # -0.0 + 0.0 is 0.0; NaN and nulls stay (the sum of a float32 is wider)
        return (ser + 0.0).astype(ser.dtype)
    return ser


def grouped_in_pandas(
    df: DataFrame,
    keys: list[str],
    named: NamedAggregates,
    quantiles: Quantiles,
    dtypes: dict[str, DtypeObj],
) -> DataFrame:
    """``df.groupby(keys, sort=False).agg(**named)`` plus one column per
    entry of ``quantiles`` (output name to ``(column, q, interpolation)``),
    indexed by the group keys in first-appearance
    order. ``dtypes`` is the planned type of each output.

    A quantile runs through ``SeriesGroupBy.quantile``, pandas' own grouped
    kernel, not through ``agg`` with a function called once per group, and
    comes back in its planned type: eager widens a grouped NumPy ``uint8``
    or ``float32`` quantile that the whole-column one keeps. A sum or mean
    of a float32 column is added up in float64 (``float32_as_float64``).
    """
    from pandas import DataFrame

    zeros = {key: one_zero(df[key]) for key in keys}
    if any(zeros[key] is not df[key] for key in keys):
        df = df.assign(**zeros)
    by = [df[key] for key in keys]
    columns = {}
    plain = {}
    for name, (column, func) in named.items():
        values = df[column]
        if func == "nunique":
            wide = one_zero(values)  # -0.0 and 0.0 are one value
        else:
            wide = float32_as_float64(values) if func in _ACCUMULATED else values
            if func in _TOTALS:
                wide = ints_as_64_bits(wide)
        if wide is values:
            plain[name] = (column, func)
        else:
            columns[name] = wide.groupby(by, sort=False).agg(func)
    for name, (column, q, interpolation) in quantiles.items():
        values = bools_as_integers(df[column])
        columns[name] = values.groupby(by, sort=False).quantile(
            q=q, interpolation=interpolation
        )
    for name, result in columns.items():
        planned = dtypes.get(name)
        if planned is not None and result.dtype != planned:
            columns[name] = result.astype(planned)
    if not plain:
        return DataFrame(columns)[[*named, *quantiles]]
    aggregated = df.groupby(keys, sort=False).agg(**plain)
    for name, result in columns.items():
        aggregated[name] = result
    return aggregated
