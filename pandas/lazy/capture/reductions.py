"""One value of many: how eager pandas' aggregates are written in a plan."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas import CategoricalDtype
from pandas.lazy.capture.file_objects import holds_decimals
from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.values import dtype_of
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype


REDUCTIONS = {
    "sum": "sum",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "count": "count",
    "std": "std",
    "var": "var",
    "median": "median",
    "nunique": "n_unique",
    "any": "any",
    "all": "all",
    "prod": "product",
}


_GROUPED_ONLY = {"first": "first", "last": "last"}


AGGREGATES = REDUCTIONS | _GROUPED_ONLY


# what they give for no rows at all, where that is not a missing value
WITHOUT_ROWS = {
    "sum": 0,
    "prod": 1,
    "count": 0,
    "nunique": 0,
    "any": False,
    "all": True,
}


# those whose group-by form takes no ``numeric_only``
ANY_TYPE = {"count", "nunique", "any", "all"}


_NUMBERS_ONLY = {"std", "var", "median", "prod"}


_NUMBERS_OR_BOOLEANS = {"sum", "mean", "any", "all"}


def check_rows(rows: Rows, trouble: Expr | None) -> None:
    """Leave it to eager pandas if ``trouble`` holds for a row."""
    if trouble is not None and any_row(rows, trouble):
        raise Unsupported("a row for which Python's answer is another one")


def missing_where(trouble: Expr | None, expr: Expr) -> Expr:
    """``expr`` in code that is not run: missing where Python raises an error."""
    if trouble is None:
        return expr
    return when(trouble).then(lit(None)).otherwise(expr)


def any_row(rows: Rows, test: Expr) -> bool:
    """Whether ``test`` holds for a row, which has to be known at once."""
    if not rows.has_value(test.any()):
        rows.compute()  # this and what comes next both read them
    return bool(rows.aggregate([test.any()])[0])


# the name of an aggregate, one with its ``ddof``, or a quantile
Reduction = str | float | tuple[str, int]


# those with a window form that is faster than eager's ``transform``, and those
# for which the engine does what eager does
WINDOWED = {"sum", "mean", "min", "max", "count", "std", "var"}
WINDOWED_BY_EAGER = {"median", "first", "last", "nunique"}


def has_window(func: Reduction) -> bool:
    name = func[0] if isinstance(func, tuple) else func
    return isinstance(name, float) or name in WINDOWED | WINDOWED_BY_EAGER


def reduce_by(rows: Rows, expr: Expr, func: object) -> Expr:
    """``expr`` reduced by the pandas aggregate ``func`` (see ``Reduction``)."""
    if isinstance(func, tuple):
        reduce_by(rows, expr, func[0])  # the same rules
        return aggregated(expr, func)
    if not isinstance(func, float) and (
        not isinstance(func, str) or func not in AGGREGATES
    ):
        raise Unsupported(f"aggregate {func!r}")
    dtype = dtype_of(rows, expr)
    if holds_decimals(dtype) and not isinstance(func, float):
        return aggregated(expr, func)
    if (
        (func in _NUMBERS_ONLY or isinstance(func, float)) and not holds_numbers(dtype)
    ) or (
        func in _NUMBERS_OR_BOOLEANS
        and not (holds_numbers(dtype) or dtype.is_boolean())
    ):
        raise Unsupported(f"{func} of a column that is not a number")
    if isinstance(dtype.to_pandas_dtype(), CategoricalDtype):
        raise Unsupported("an aggregate of a categorical")
    return aggregated(expr, func)


def aggregated(expr: Expr, func: Reduction) -> Expr:
    if isinstance(func, tuple):
        name, ddof = func
        return getattr(expr, name)(ddof=ddof)
    if isinstance(func, float):
        return expr.quantile(func)
    return getattr(expr, AGGREGATES[func])()


def quantile_of(q: object, interpolation: object) -> float:
    if not isinstance(q, (int, float)) or not 0 <= q <= 1 or interpolation != "linear":
        raise Unsupported("several quantiles, or not between two values")
    return float(q)


def refuse_objects(dtype: LazyDtype) -> None:
    if dtype.to_pandas_dtype() == object:
        raise Unsupported("a column of objects")


def refuse_unranked(dtype: LazyDtype) -> None:
    if not (holds_numbers(dtype) or dtype.is_datetime()):
        raise Unsupported("a rank of values that are not numbers or times")


def _over(expr: Expr, keys: list[str | Expr]) -> Expr:
    """``expr`` within the rows of equal ``keys``, or over all rows."""
    return expr.over(keys) if keys else expr


def ranks_over(
    value: Expr,
    keys: list[str | Expr],
    method: object,
    ascending: object,
    na_option: object,
    pct: object,
) -> Expr:
    """``Series.rank`` of ``value`` within the rows of equal ``keys``.

    ``value`` is a plain column if the ``method`` is "first".
    """
    if (
        method not in ("average", "min", "max", "dense", "first")
        or na_option != "keep"
        or not isinstance(ascending, bool)
        or not isinstance(pct, bool)
    ):
        raise Unsupported("a rank of missing values")
    shared = "min" if method == "first" else str(method)
    rank = _over(value.rank(shared, descending=not ascending), keys)
    if method == "first":  # equal values in the order of the rows
        rank = rank + value.row_number().over([*keys, value]) - 1
    if not pct:
        return rank
    return rank / _over(rank.max() if method == "dense" else value.count(), keys)
