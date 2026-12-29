"""
Conditions on Arrow columns, tested on the values where they lie.

A column with a view (``views.py``) can be read by the kernels for NumPy columns. The
condition holds for the same rows then if it only compares: arithmetic may differ, such
as a division by zero.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.backends.arrow.views import (
    in_place,
    number_view,
)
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
    from pandas.lazy.backends.types import ArrayDict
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
        number = isinstance(value, (int, float, np.integer, np.floating))
        return number and not isinstance(value, bool) and bool(value == value)
    return isinstance(node, FieldRef)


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
    views: set[str] = set()
    others: set[str] = set()
    for part in split_conjuncts(condition):
        names: set[str] = set()
        collect_columns(part, names)
        (views if only_compares(part) else others).update(names)
    whole = _whole_number_columns(condition)
    found = {}
    for name in views - others:
        values = arrays.get(name)
        view = number_view(values) if is_arrow(values) else None
        # (NumPy compares an uint64 with an int64 as floats)
        if view is None or view.dtype == np.uint64 or name not in schema:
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
    viewed = any(found[name] is not columns[name] for name in found)
    return None if viewed and not only_compares(condition) else (found, viewed)
