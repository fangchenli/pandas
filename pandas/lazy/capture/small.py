"""Which steps are for eager pandas to do at once.

To plan a step and to run a query take one to three milliseconds, whatever the number
of rows. Of few rows eager pandas makes the result in less, so where every table of a
step has few rows, all of them ready, there is no plan to gain from.

The result must not tell which of the two made it. So only steps count whose types
and order are the same in both, whatever the values, or can be made the same: a left
join keeps whole numbers if every row has a match, unless they are floats before it,
and a sort by one column leaves ties in any order, unless it is asked for a stable one.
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
    from collections.abc import (
        Iterable,
        Iterator,
    )
    from typing import (
        Any,
        TypeGuard,
    )

    from pandas.core.groupby.groupby import BaseGroupBy
    from pandas.core.window.rolling import BaseWindow
    from pandas.lazy.capture.base import Proxy

# a table with fewer rows is small (the tests of plans set it to 0)
SMALL_ROWS = 30_000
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
    the order that a plan gives, whatever the values are.

    For some steps it does with other arguments: see ``as_planned``.
    """
    table = owner._eager
    if any(map(_is_float_with_two_missing, _types(table))):
        return False
    if name in ("merge", "join"):
        return _can_join(table, name, args, kwargs)
    if name == "apply" and type(owner) is kinds.frame:
        by_column = kwargs.get("axis", args[1] if len(args) > 1 else 0) in (0, "index")
        return by_column or not has_function(args, kwargs)
    if name in _SAME_TYPE_IF_PLAIN:
        if len(table) == 0 or has_function(args, kwargs) or not has_plain_types(table):
            return False
        if name in ("shift", "diff"):
            if not _shifts_plainly(table, args, kwargs):
                return False
        if name in ("sort_index", "unstack") and table.index.nlevels > 2:
            return False
        if name == "map":
            kind = table.dtype.kind
            return kind not in "bMm" and _is_plain_map(_value(args, kwargs, "func"))
        if name == "pivot_table":
            return (
                not args
                and _makes_plain_table(**kwargs)
                and not _adds_int32(table, kwargs.get("aggfunc"))
            )
        if name in ("agg", "aggregate"):
            if table.ndim == 1 and table.dtype == "int32":
                return False  # which eager pandas makes Python's numbers
            return _name_totals(args, kwargs) and not _adds_int32(
                table, *args, *kwargs.values()
            )
        if name == "prod" and _adds_int32(table, name):
            return False
        if name in OPERATORS and len(args) == 1 and not kwargs and table.ndim == 2:
            row = getattr(args[0], "_eager", args[0])
            if isinstance(row, Series) and row.index.equals(table.columns):
                return table.columns.is_unique
    elif name not in _SAME_TYPE:
        return False
    if not same_rows(table, *args, *kwargs.values()):
        return False
    if name == "reset_index":  # object labels: the type comes from the values
        return not any(map(_is_object, _levels(table.index)))
    if name in ("set_index", "__getitem__", "drop", "pop", "groupby"):
        if table.ndim == 2 and _is_object(table.columns):
            return False
    if name == "groupby":
        if len(table) == 0:
            return False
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

OPERATORS = frozenset(
    """
    __add__ __sub__ __mul__ __truediv__ __radd__ __rsub__ __rmul__ __rtruediv__
    add sub mul div truediv
    """.split()
)

# the same if the types of the table are plain ones (see ``has_plain_types``)
_SAME_TYPE_IF_PLAIN = OPERATORS | frozenset(
    """
    agg aggregate apply bfill clip corr cumsum describe diff ffill fillna interpolate
    map mask melt nlargest nsmallest pivot_table prod rank rename_axis replace
    resample rolling shift sort_index sort_values unstack value_counts where
    """.split()
)

_TOTALS = frozenset("count max mean median min std sum var".split())
_MORE_TOTALS = frozenset(["first", "last", "nunique", "size"])  # of ``agg``

# the same of a group-by with plain types
_SAME_TYPE_GROUPS = _TOTALS | frozenset(
    """
    __getitem__ all any bfill cumcount cummax cummin cumprod cumsum diff ffill first
    get_group head idxmax idxmin last ngroup nlargest nth nunique pct_change prod
    quantile rank rolling sem shift size tail
    """.split()
)

# and of ``.str`` and ``.dt``; ``split`` gives lists, whose parts a plan knows as text
_OF_TEXT = frozenset(
    """
    __getitem__ capitalize cat center contains count endswith extract find fullmatch
    get isalpha isdigit len lower lstrip match pad removeprefix removesuffix repeat
    replace rstrip slice startswith strip swapcase title upper zfill
    """.split()
)
_OF_TIMES = frozenset(
    """
    ceil date day day_name dayofweek dayofyear days days_in_month floor hour
    is_month_end is_month_start isocalendar minute month month_name normalize quarter
    round second seconds strftime time total_seconds weekday year
    """.split()
)


def _value(args: tuple[object, ...], kwargs: dict[str, Any], name: str) -> object:
    return args[0] if args else kwargs.get(name)


def _is_plain_map(values: object) -> bool:
    if _types(getattr(values, "_eager", values)) == [np.dtype("int32")]:
        return False
    if type(values) is dict:
        types = set(map(type, values.values()))
        same = len(types) == 1 or types == {int, float}
        return same and len(set(map(type, values))) == 1
    return type(values) in (kinds.series, Series)


def _makes_plain_table(**options: Any) -> bool:
    return (
        options.keys() <= {"index", "columns", "values", "aggfunc", "fill_value"}
        and options.get("aggfunc", "mean") in _TOTALS
        and "index" in options
        and "values" in options
    )


def _name_totals(args: tuple[object, ...], kwargs: dict[str, Any]) -> bool:
    """Whether the arguments of ``agg`` are names of totals."""
    names = list(_names_in([*args, *kwargs.values()]))
    return bool(names) and all(
        isinstance(name, str) and (name in _TOTALS or name in _MORE_TOTALS)
        for name in names
    )


def _names_in(funcs: Iterable[object]) -> Iterator[object]:
    """The functions of ``agg``, or their names."""
    for func in funcs:
        if type(func) is dict:
            yield from _names_in(func.values())
        elif type(func) is list:
            yield from _names_in(func)
        elif type(func) is NamedAgg:
            yield func.aggfunc
        elif type(func) is tuple and len(func) == 2:  # a column and its function
            yield func[1]
        else:
            yield func


def as_planned(
    table: Any, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
    """The arguments, and the table, that make eager pandas give the type and the
    order of a plan. They hold no stand-in."""
    if name in ("sort_values", "sort_index"):
        # rows with one key stay in the order they were in
        kwargs = {"kind": "stable", **kwargs}
    elif name in ("merge", "join"):
        # whole numbers become floats also if every row finds a partner
        how = kwargs.get("how", "inner" if name == "merge" else "left")
        other = "right" if name == "merge" else "other"
        right = args[0] if args else kwargs[other]
        if how != "inner":
            keys = _keys_of(table, right, name, kwargs)
            if how in ("left", "outer"):
                right = _with_room(right, keys)
            if how in ("right", "outer"):
                table = _with_room(table, keys)
        args, kwargs = (right,), {k: v for k, v in kwargs.items() if k != other}
    return args, kwargs, table


def _with_room(table: Any, keys: list[object]) -> Any:
    """``table`` with types that have a place for a missing value, but for its keys."""
    if table.ndim == 1:
        types = {None: table.dtype}
    else:
        types = {k: t for k, t in table.dtypes.items() if k not in keys}
    # (True and False become objects beside a missing value, here as in a plan)
    wider = {name: "float64" for name, dtype in types.items() if dtype.kind == "i"}
    if not wider:
        return table
    return table.astype(wider if table.ndim == 2 else wider[None])


def _keys_of(
    left: DataFrame, right: Any, name: str, kwargs: dict[str, Any]
) -> list[object]:
    on = kwargs.get("on")
    if on is None:
        if name == "join":
            return []
        return [name for name in left.columns if name in right.columns]
    return on if type(on) is list else [on]


def _can_join(
    table: Any, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
) -> bool:
    options = {"on", "how", "suffixes" if name == "merge" else "lsuffix", "rsuffix"}
    options |= {"right", "other"}
    how = kwargs.get("how", "inner" if name == "merge" else "left")
    right: Any = args[0] if args else kwargs.get("right", kwargs.get("other"))
    right = getattr(right, "_eager", right)
    if not isinstance(right, (DataFrame, Series)) or len(args) > 1:
        return False
    if not 0 < len(table) * len(right) <= _MOST_PAIRS:
        return False
    if name == "merge" and how == "inner":
        return True
    return (
        kwargs.keys() <= options
        and how in ("left", "right", "outer")[: 3 if name == "merge" else 1]
        and has_plain_types(table)
        and has_plain_types(right)
        and _has_plain_labels(table)
        and _has_plain_labels(right)
    )


def _has_plain_labels(table: Any) -> bool:
    return table.ndim == 1 or (table.columns.is_unique and table.columns.nlevels == 1)


def is_small_call(name: str, args: tuple[object, ...], kwargs: dict[str, Any]) -> bool:
    """Whether eager pandas is to do a function of the module, with the types of a
    plan."""
    if name not in ("concat", "crosstab", "get_dummies") or not all_small(args, kwargs):
        return False
    tables: list[Any]
    if name == "concat":
        if len(args) != 1 or not isinstance(args[0], (list, tuple)):
            return False
        tables = [getattr(table, "_eager", table) for table in args[0]]
        if not kwargs.keys() <= {"axis", "ignore_index"}:
            return False
    else:
        tables = [getattr(table, "_eager", table) for table in args]
        if name == "crosstab" and (len(args) != 2 or kwargs):
            return False
    if not tables or len({type(table) for table in tables}) != 1:
        return False
    if not all(
        isinstance(table, (DataFrame, Series)) and len(table) and has_plain_types(table)
        for table in tables
    ):
        return False
    side_by_side = name == "crosstab" or kwargs.get("axis", 0) != 0
    return not side_by_side or same_rows(tables[0], *tables[1:])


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


def _has_booleans(table: object) -> bool:
    return any(getattr(dtype, "kind", None) == "b" for dtype in _types(table))


def _shifts_plainly(
    table: object, args: tuple[object, ...], kwargs: dict[str, Any]
) -> bool:
    """Not booleans, which become objects, or by no row, which leaves the type."""
    periods = args[0] if args else kwargs.get("periods", 1)
    return type(periods) is int and periods != 0 and not _has_booleans(table)


def _adds_int32(table: object, *names: object) -> bool:
    """Whether eager pandas adds whole numbers of 4 bytes, and keeps their type if it
    puts missing values between the sums, or none are missing."""
    types = _types(table)
    if not any(isinstance(dtype, np.dtype) and dtype == "int32" for dtype in types):
        return False
    return any(name in ("sum", "prod") for name in _names_in(names))


def _is_plain(dtype: object) -> bool:
    if isinstance(dtype, np.dtype):
        # whole numbers of 4 bytes are the years, months and hours of ``.dt``
        return dtype.kind in "bMm" or dtype in ("int64", "float64", "int32")
    return dtype == StringDtype("pyarrow", na_value=np.nan)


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
    if name != "__getitem__" and _adds_int32(
        groups._obj_with_exclusions, name, *args, *kwargs.values()
    ):
        return False
    if name in ("agg", "aggregate"):
        return _name_totals(args, kwargs)
    if name == "transform":
        return len(args) == 1 and not kwargs and args[0] in _TOTALS
    if name == "describe":  # takes a millisecond for each
        return groups.ngroups <= 5
    if name in ("shift", "diff"):
        if not _shifts_plainly(groups._selected_obj, args, kwargs):
            return False
    return name in _SAME_TYPE_GROUPS and not has_function(args, kwargs)


def windows_give_planned_type(
    windows: BaseWindow | BaseGroupBy[Any],
    name: str,
    args: tuple[object, ...],
    kwargs: dict[str, Any],
) -> bool:
    """The same of windows, or of bins of time."""
    if _adds_int32(windows.obj, name, *args, *kwargs.values()):
        return False
    if name in ("agg", "aggregate"):
        return _name_totals(args, kwargs)
    return name in _TOTALS


def accessor_gives_planned_type(
    _: object, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
) -> bool:
    """The same of ``.str`` and ``.dt``."""
    if name == "split":
        return kwargs.get("expand") is True
    return name in _OF_TEXT or name in _OF_TIMES
