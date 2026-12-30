"""
Conditions on Arrow columns, tested on the values where they lie.

A column with a view (``views.py``) can be read by the kernels for NumPy columns. The
condition holds for the same rows then if it only compares: arithmetic may differ, such
as a division by zero.
"""

from __future__ import annotations

from datetime import datetime
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_pieces import fill_missing

from pandas.lazy.backends.arrow.chunks import pieces_of_numbers
from pandas.lazy.backends.arrow.views import in_place
from pandas.lazy.backends.ledger import counted_in_numpy
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.expr_props import split_conjuncts
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.optimize.utils import collect_columns
from pandas.lazy.types import (
    LazyDtype,
    Schema,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pandas.lazy.backends.types import (
        ArrayDict,
        PyArrowArray,
    )
    from pandas.lazy.ir import IRNode

_COMPARISONS = {
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "and_",
    "or_",
}


def only_compares(node: IRNode) -> bool:
    """Whether a condition only compares columns with each other and with constants: if
    none has a missing value, it holds for the same rows in NumPy and in Arrow."""
    if isinstance(node, Call):
        if _is_one_of_some(node):
            return True
        return node.function in _COMPARISONS and all(map(only_compares, node.args))
    if isinstance(node, Literal):
        value = node.value
        if isinstance(value, (datetime, np.datetime64)):
            return bool(value == value) and getattr(value, "tzinfo", None) is None
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, np.integer)):
            # (Arrow has no whole number outside of these, NumPy compares with one)
            return -(2**63) <= int(value) < 2**63
        return isinstance(value, (float, np.floating)) and bool(value == value)
    return isinstance(node, FieldRef)


_KINDS = {"i": "whole", "u": "whole", "f": "fraction", "M": "time"}


def _compares_alike(node: IRNode, dtypes: Mapping[str, np.dtype]) -> bool:
    """Whether NumPy compares columns of ``dtypes`` as Arrow does, for a condition
    that ``only_compares``.

    Arrow refuses to compare a whole number with a fraction if digits would be
    lost, where NumPy rounds. A Python float is a float64 for Arrow and takes the
    type of a float32 column in NumPy, so that only Arrow tells 0.1 from the
    nearest float32.
    """
    if not isinstance(node, Call) or _is_one_of_some(node):
        return True
    if node.function in ("and_", "or_"):
        return all(_compares_alike(arg, dtypes) for arg in node.args)
    columns = [dtypes[arg.name] for arg in node.args if isinstance(arg, FieldRef)]
    if len({_KINDS.get(dtype.kind) for dtype in columns}) > 1:
        return False
    if any(dtype == np.float32 for dtype in columns):
        with np.errstate(over="ignore"):
            return all(
                float(np.float32(arg.value)) == arg.value
                for arg in node.args
                if isinstance(arg, Literal) and type(arg.value) is float
            )
    return True


def _is_one_of_some(node: Call) -> bool:
    """Whether a condition is ``isin`` of a column and whole numbers."""
    values = node.kwargs.get("values") if node.kwargs else None
    return (
        node.function == "isin"
        and len(node.args) == 1
        and isinstance(node.args[0], FieldRef)
        and set(node.kwargs) == {"values"}
        and isinstance(values, (list, tuple))
        and all(type(value) is int for value in values)
    )


def _whole_number_columns(condition: IRNode) -> set[str]:
    """The columns that ``condition`` looks for among whole numbers."""
    if not isinstance(condition, Call):
        return set()
    if _is_one_of_some(condition):
        return {condition.args[0].name}  # type: ignore[attr-defined]
    return set().union(*map(_whole_number_columns, condition.args))


def filtered_in_place(
    arrays: ArrayDict, condition: IRNode, schema: Schema | None
) -> tuple[ArrayDict, Schema | None]:
    """``arrays`` and their types with views in place of the Arrow columns that
    ``condition`` only compares: its tests then read them as NumPy columns."""
    if schema is None or type(arrays) is not dict:
        return arrays, schema
    seen: dict[str, np.ndarray] = {}
    others: set[str] = set()
    for part in split_conjuncts(condition):
        names: set[str] = set()
        collect_columns(part, names)
        here = {name: in_place(arrays.get(name)) for name in names}
        if (
            only_compares(part)
            and all(view is not None for view in here.values())
            and _compares_alike(part, {n: v.dtype for n, v in here.items()})  # type: ignore[union-attr]
        ):
            seen.update(here)  # type: ignore[arg-type]
        else:
            # (a view beside an Arrow column is compared as neither would be)
            others.update(names)
    whole = _whole_number_columns(condition)
    found = {}
    for name, view in seen.items():
        if name in others or name not in schema or not is_arrow(arrays[name]):
            continue
        # (NumPy compares an uint64 with an int64 as floats)
        if view.dtype == np.uint64:
            continue
        if name not in whole or view.dtype.kind in "iu":
            found[name] = view
    if not found:
        return arrays, schema
    types = {
        name: LazyDtype.from_pandas_dtype(view.dtype) for name, view in found.items()
    }
    return {**arrays, **found}, Schema({**schema.fields, **types})


def columns_in_place(
    condition: IRNode, columns: ArrayDict
) -> tuple[dict[str, np.ndarray], bool] | None:
    """``columns``, those that ``condition`` reads, as one-dimensional NumPy arrays, and
    whether some are views of Arrow columns, which have other types than the plan says.
    None if one has no view, or the condition may differ on it."""
    whole = _whole_number_columns(condition)
    found = {}
    for name, values in columns.items():
        seen = in_place(values)
        if seen is None or seen.ndim != 1:
            return None
        if seen is not values and seen.dtype == np.uint64:
            return None  # (NumPy compares it with an int64 as floats)
        if seen is not values and name in whole and seen.dtype.kind not in "iu":
            return None
        found[name] = seen
    if all(found[name] is columns[name] for name in found):
        return found, False
    dtypes = {name: seen.dtype for name, seen in found.items()}
    if only_compares(condition) and _compares_alike(condition, dtypes):
        return found, True
    return None


class FloatsWithGaps:
    """An Arrow column of float64 that gives a range of rows, or some of them, as NumPy
    floats, NaN for a missing one."""

    def __init__(self, arr: PyArrowArray) -> None:
        self._pieces = pieces_of_numbers(arr)

    def __getitem__(self, rows: slice) -> np.ndarray:
        return self.take(np.arange(rows.start, rows.stop, dtype=np.int64))

    def take(self, rows: np.ndarray) -> np.ndarray:
        start = perf_counter()
        out = np.empty(len(rows), dtype=np.float64)
        valid = np.empty((len(rows) + 7) // 8, dtype=np.uint8)
        missing = self._pieces.take(
            rows.astype(np.int64, copy=False), out.view(np.uint8), valid
        )
        if missing:
            fill_missing(valid, 0, out, np.nan)
        return counted_in_numpy(out, "values", copied=True, since=start)


def floats_with_gaps(
    condition: IRNode, columns: ArrayDict
) -> tuple[dict[str, FloatsWithGaps], bool] | None:
    """``columns_in_place`` for a condition on Arrow columns of float64 with missing
    values or in several pieces. NaN passes no comparison, as a missing value, but
    ``not_equal``."""
    if not only_compares(condition) or _has_call(condition, "not_equal"):
        return None
    if not all(
        is_arrow(column) and column.type == pa.float64() for column in columns.values()
    ):
        return None
    return {name: FloatsWithGaps(column) for name, column in columns.items()}, True


def _has_call(node: IRNode, function: str) -> bool:
    return isinstance(node, Call) and (
        node.function == function or any(_has_call(arg, function) for arg in node.args)
    )
