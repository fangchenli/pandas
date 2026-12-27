"""Which steps are for eager pandas to do at once.

To plan a step and to run a query take up to a millisecond, whatever the number of
rows. Of few rows eager pandas makes the result in less, so where every table of a
step has few rows, all of them ready, there is no plan to gain from.

The result must not tell which of the two made it. So only steps count whose types
and order are the same in both, whatever the values: not a left join, which keeps
whole numbers if every row has a match, or a sort by one column, whose ties eager
pandas leaves in any order.
"""

from __future__ import annotations

import functools
from types import (
    FunctionType,
    MethodType,
)
from typing import TYPE_CHECKING

import numpy as np

from pandas import (
    DataFrame,
    Grouper,
    Index,
    MultiIndex,
    NamedAgg,
    Series,
    StringDtype,
)
from pandas.lazy.capture import kinds
from pandas.lazy.capture.unrun import UNRUN

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import (
        Any,
        TypeGuard,
    )

    from pandas.core.groupby.groupby import BaseGroupBy
    from pandas.lazy.capture.base import Proxy

# a table with fewer rows is small (the tests of plans set it to 0)
SMALL_ROWS = 10_000
# rows of the one table times rows of the other: a join can give as many
_MOST_PAIRS = 1_000_000

SCALARS = {int, float, str, bool, bytes, complex, type(None), np.float64, np.int64}


def has_only_scalars(values: Iterable[object]) -> bool:
    """Whether nothing in a list can be a stand-in, at the cost of one look."""
    return SCALARS.issuperset(map(type, values))


def all_small(*values: object) -> bool:
    """Whether the tables among ``values`` are ready and have few rows."""
    return not UNRUN.get() and all(map(_is_small, values))


def _is_small(value: Any) -> bool:
    kind = type(value)
    if kind in SCALARS:
        return True
    if kind is kinds.frame or kind is kinds.series:
        return value._eager is not None and len(value._eager) < SMALL_ROWS
    if kind in (list, tuple, set):
        return has_only_scalars(value) or all(map(_is_small, value))
    if kind is dict:
        return all(map(_is_small, value.values()))
    if issubclass(kind, (DataFrame, Series, Index)):
        return len(value) < SMALL_ROWS
    if kind is np.ndarray:
        return value.size < SMALL_ROWS or value.ndim == 0
    return not issubclass(kind, (kinds.frame, kinds.series))


def is_small(owner: Proxy, *given: object) -> TypeGuard[Proxy]:
    """Whether eager pandas is to do a step of ``owner`` with the arguments."""
    return (
        type(owner) in (kinds.frame, kinds.series)
        and not UNRUN.get()
        and _is_small(owner)
        and all(map(_is_small, given))
    )


def gives_planned_type(
    owner: Proxy, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
) -> bool:
    """Whether eager pandas gives the method ``name`` of a small table the types and
    the order that a plan gives, whatever the values are."""
    table = owner._eager
    if any(map(_is_float_with_two_missing, _types(table))):
        return False
    if name == "merge":
        return (
            kwargs.get("how", "inner") == "inner"
            and len(args) < 2
            and 0 < _pairs(table, args, kwargs) <= _MOST_PAIRS
        )
    if name == "sort_values":  # by one column its sort is not stable
        by = args[0] if args else kwargs.get("by")
        return type(by) is list and len(by) > 1
    if name == "apply":
        by_column = kwargs.get("axis", args[1] if len(args) > 1 else 0) in (0, "index")
        if type(owner) is not kinds.frame or not by_column:
            return not has_function(args, kwargs)
        return True
    if name not in _SAME_TYPE or not same_rows(table, *args, *kwargs.values()):
        return False
    if name == "reset_index":  # object labels: the type comes from the values
        return not any(map(_is_object, _levels(table.index)))
    if name in ("set_index", "__getitem__", "drop", "pop", "groupby"):
        if table.ndim == 2 and _is_object(table.columns):
            return False
    if name == "groupby":
        by = args[0] if args else kwargs.get("by")
        if any(isinstance(k, Grouper) for k in (by if type(by) is list else [by])):
            return False  # eager pandas sorts the rows by time first
        return has_plain_types(table) and has_plain_types(getattr(by, "_eager", by))
    return True


# methods whose result has a type that follows from the types they are given
_SAME_TYPE = frozenset(
    """
    __getitem__ __setitem__ __delitem__ insert pop
    __add__ __sub__ __mul__ __truediv__ __mod__ __pow__
    __radd__ __rsub__ __rmul__ __rtruediv__ __rmod__ __rpow__
    __eq__ __ne__ __lt__ __le__ __gt__ __ge__
    __and__ __or__ __rand__ __ror__ __invert__ __neg__ __abs__
    abs all any assign astype between count drop drop_duplicates dropna
    duplicated eval groupby head idxmax idxmin isin isna isnull max mean median min
    notna notnull nunique quantile query rename reset_index round set_index std sum
    tail to_frame unique var
    """.split()
)

# the same of a group-by with plain types
_SAME_TYPE_GROUPS = frozenset(
    """
    __getitem__ all any count cumcount first get_group head idxmax idxmin last max
    mean median min ngroup nunique size std sum tail var
    """.split()
)


def same_rows(table: Any, *given: Any) -> bool:
    """Whether the Series and frames ``given`` have the index of the ``table``.

    Else a step puts the labels in line first, and what has no partner is missing.
    """
    for value in given:
        value = getattr(value, "_eager", value)
        if isinstance(value, (DataFrame, Series)) and not (
            value.index is table.index or value.index.equals(table.index)
        ):
            return False
    return True


def _is_object(labels: Index) -> bool:
    return isinstance(labels.dtype, np.dtype) and labels.dtype.kind == "O"


def _levels(index: Index) -> list[Index]:
    return list(index.levels) if isinstance(index, MultiIndex) else [index]


def has_plain_types(table: object) -> bool:
    """Whether the types of a table are ones that group-bys keep: small integers,
    objects and categories among others become something else."""
    return all(map(_is_plain, _types(table)))


def _types(table: object) -> list[object]:
    if isinstance(table, DataFrame):
        return [block.dtype for block in table._mgr.blocks]
    return [table.dtype] if isinstance(table, (Series, Index)) else []


def _is_float_with_two_missing(dtype: Any) -> bool:
    """Whether a column can hold NaN beside missing values: a plan sees one kind."""
    return not isinstance(dtype, np.dtype) and dtype.kind == "f"


def _is_plain(dtype: object) -> bool:
    if isinstance(dtype, np.dtype):
        return dtype.kind in "bM" or (dtype.kind in "if" and dtype.itemsize == 8)
    return dtype == StringDtype("pyarrow", na_value=np.nan)


def _pairs(left: Any, args: tuple[object, ...], kwargs: dict[str, Any]) -> int:
    """How many rows a join of small tables can have at most."""
    right: Any = args[0] if args else kwargs.get("right", kwargs.get("other"))
    pairs = len(left)
    for table in right if type(right) in (list, tuple) else [right]:
        pairs *= len(getattr(table, "_eager", table))
    return pairs


def is_of_pandas(func: object) -> bool:
    """Whether a function is one of pandas or NumPy, some of which eager pandas
    knows by identity."""
    module = getattr(func, "__module__", None) or ""
    return module.split(".")[0] in ("pandas", "numpy") and ".tests." not in module


def has_function(*values: object) -> bool:
    """Whether a function that the caller wrote is among ``values``."""
    for value in values:
        if type(value) in (list, tuple):
            found = has_function(*value)  # type: ignore[misc]
        elif type(value) is dict:
            found = has_function(*value.values())
        else:
            found = isinstance(value, (FunctionType, MethodType, functools.partial))
            found = found and not is_of_pandas(value)
        if found:
            return True
    return False


def groups_give_planned_type(
    groups: BaseGroupBy[Any],
    name: str,
    args: tuple[object, ...],
    kwargs: dict[str, Any],
) -> bool:
    """``gives_planned_type`` of a method of the ``groups`` of a small table."""
    if name in ("agg", "aggregate"):
        named = [*args, *kwargs.values()]
        return bool(named) and all(map(_names_totals, named))
    if name == "describe":  # takes a millisecond for each
        return groups.ngroups <= 5
    return name in _SAME_TYPE_GROUPS


def _names_totals(func: object) -> bool:
    if isinstance(func, str):
        return func in _SAME_TYPE_GROUPS
    if type(func) is dict:
        return all(map(_names_totals, func.values()))
    if type(func) is NamedAgg:
        return _names_totals(func.aggfunc)
    if type(func) is tuple and len(func) == 2:  # a column and its function
        return _names_totals(func[1])
    return type(func) is list and all(map(_names_totals, func))
