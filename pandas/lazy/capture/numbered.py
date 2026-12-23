"""Categoricals of any type, such as the intervals of ``cut``, within a plan.

The engine groups, sorts and joins categoricals of text and numbers. For one of
another type the plan has a categorical of numbers, with the same codes, and
results get the categories back. Numbers from ``_FIRST`` on stand for them, a
range for each set of categories, so a type tells which ones it stands for.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    TypeGuard,
)

import numpy as np

from pandas import (
    Categorical,
    CategoricalDtype,
    CategoricalIndex,
    Index,
    Series,
    StringDtype,
)

from pandas.lazy.capture.labels import types_of

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.types import LazyDtype

_FIRST = -(2**62)
# numbers for one set of categories, and so the most that it may have
_RANGE = 2**20
# more categories than this are left to eager pandas
_MAX_CATEGORIES = 10_000

_numbers: dict[tuple[Any, ...], int] = {}
_categories: list[Index] = []


def holds_numbers(dtype: LazyDtype) -> bool:
    """Whether a column has numbers to compute with, which categories are not."""
    return dtype.is_numeric() and dtype.categorical is None


def is_numbered(dtype: object) -> TypeGuard[CategoricalDtype]:
    """Whether numbers stand for the categories of ``dtype``."""
    return (
        isinstance(dtype, CategoricalDtype)
        and dtype.categories.dtype == np.int64
        and len(dtype.categories) > 0
        and _FIRST <= dtype.categories[0] < _FIRST + _RANGE * len(_categories)
    )


def needs_numbers(dtype: object) -> TypeGuard[CategoricalDtype]:
    """Whether the engine does not know this type of categories."""
    if not isinstance(dtype, CategoricalDtype):
        return False
    stored = dtype.categories.dtype
    return not (
        isinstance(stored, StringDtype)
        or stored in (np.int64, np.float64, np.object_, np.bool_)
    )


def can_be_numbered(dtype: CategoricalDtype) -> bool:
    """Whether there are numbers for the categories of ``dtype``.

    No number would tell which type a set of no categories has.
    """
    return 0 < len(dtype.categories) <= _MAX_CATEGORIES


def in_numbers(dtype: CategoricalDtype) -> CategoricalDtype:
    """The type that stands for ``dtype`` in a plan."""
    categories = dtype.categories
    key = (str(categories.dtype), categories.name, *categories)
    at = _numbers.setdefault(key, len(_categories))
    if at == len(_categories):
        _categories.append(categories)
    first = _FIRST + at * _RANGE
    numbers = np.arange(first, first + len(categories))
    return CategoricalDtype(numbers, ordered=dtype.ordered)


def real_dtype(dtype: Any) -> Any:
    """``dtype``, or the one that it stands for."""
    if not is_numbered(dtype):
        return dtype
    numbers = dtype.categories.to_numpy() - _FIRST
    categories = _categories[int(numbers[0]) // _RANGE].take(numbers % _RANGE)
    return CategoricalDtype(categories, ordered=dtype.ordered)


def _recoded(values: Any, dtype: CategoricalDtype) -> Categorical:
    return Categorical.from_codes(values.codes, dtype=dtype, validate=False)


def numbered(df: DataFrame) -> DataFrame:
    """``df`` as a plan reads it."""
    changed = {
        at: in_numbers(dtype)
        for at, dtype in enumerate(types_of(df))
        if needs_numbers(dtype)
    }
    return _with_types(df, changed)


def with_categories(df: DataFrame) -> DataFrame:
    """A result of a plan with the categories that its numbers stand for."""
    changed = {
        at: real_dtype(dtype)
        for at, dtype in enumerate(types_of(df))
        if is_numbered(dtype)
    }
    return _with_types(df, changed)


def _with_types(df: DataFrame, changed: dict[int, CategoricalDtype]) -> DataFrame:
    if not changed:
        return df
    out = df.copy(deep=False)
    for at, dtype in changed.items():
        values = _recoded(df.iloc[:, at].array, dtype)
        out.isetitem(at, Series(values, index=df.index, copy=False))
    return out


def index_with_categories(index: Index) -> Index:
    if not is_numbered(index.dtype):
        return index
    values = _recoded(index.array, real_dtype(index.dtype))
    return CategoricalIndex(values, name=index.name)
