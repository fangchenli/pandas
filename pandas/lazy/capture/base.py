"""
What stand-ins for frames and columns share, and the way back to eager pandas.

A method of a stand-in either adds to a plan or raises ``Unsupported``;
``captured`` turns the latter, and any argument the method does not declare,
into a call of the real pandas method on the materialized object. So a method
only has to be right about what it accepts.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import types
from typing import (
    TYPE_CHECKING,
    cast,
)
import warnings

import numpy as np
import pyarrow as pa

from pandas.errors import Pandas4Warning

from pandas import (
    DataFrame,
    Index,
    RangeIndex,
    Series,
)
from pandas.core.groupby.groupby import BaseGroupBy
from pandas.core.window.rolling import BaseWindow
from pandas.lazy.capture import kinds
from pandas.lazy.capture.labels import index_of
from pandas.lazy.capture.query import with_names
from pandas.lazy.capture.reductions import REDUCTIONS
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    reason,
)
from pandas.lazy.capture.small import (
    all_small,
    as_planned,
    gives_planned_type,
    groups_give_planned_type,
    has_only_scalars,
    is_of_pandas,
    is_small,
    same_rows,
    windows_give_planned_type,
)
from pandas.lazy.capture.unrun import (
    UNRUN,
    RowOfTotals,
    TableOfTotals,
)
from pandas.lazy.capture.values import (
    MissingColumn,
    check_stored,
    is_a_name,
    is_scalar,
)

from pandas.plotting import PlotAccessor

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )
    from typing import (
        Any,
        Self,
    )

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.indexing import Indexer
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.capture.session import Session
    from pandas.lazy.expr import Expr


# Methods whose result has the name of the frame's columns, as ``pivot`` and
# ``unstack`` give them one, and those that give up the names of both frames.
_CARRY_NAMES = frozenset(
    """
    __getitem__ __setitem__ __delitem__ pop insert copy assign drop rename __neg__
    __invert__ abs isna notna isnull notnull cumsum shift diff clip where mask
    replace fillna astype round sort_values sort_index head tail nlargest nsmallest
    drop_duplicates duplicated dropna reset_index droplevel set_index rename_axis
    query eval ffill bfill corr describe agg aggregate isin loc reindex
    __add__ __sub__ __mul__ __truediv__ __radd__ __rsub__ __rmul__ __rtruediv__
    __gt__ __ge__ __lt__ __le__ __eq__ __ne__
    div add sub mul truediv
    """.split()
)


_LOSE_NAMES = frozenset({"merge", "join", "melt"})


class Naming:
    """Lets a method plan frames whose columns have a name of their own.

    A plan knows nothing of that name (``df.columns.name``): the frames keep it,
    and other methods refuse them.
    """

    def __init__(self, frames: Iterable[object], name: Hashable) -> None:
        self._frames = [frame for frame in frames if isinstance(frame, kinds.frame)]
        self._name = name  # of the result
        self._before: list[bool] = []

    @classmethod
    def of(
        cls, method: str, owner: object, args: object = (), kwargs: Any = None
    ) -> Naming:
        """For a method of ``owner``."""
        kwargs = kwargs or {}
        if isinstance(owner, kinds.frame):
            owner._settle()  # (its columns may have got another name)
        name = owner._columns_name if isinstance(owner, kinds.frame) else None
        if method in _LOSE_NAMES:
            return cls([owner, *_proxies_in([args, kwargs])], None)
        if name is None or method not in _CARRY_NAMES | REDUCTIONS.keys():
            return cls([], None)
        renames = method == "rename_axis" and "columns" in kwargs
        return cls([owner], None if renames else name)

    def __enter__(self) -> Self:
        self._before = [frame._may_plan_names for frame in self._frames]
        for frame in self._frames:
            frame._may_plan_names = True
        return self

    def __exit__(self, *error: object) -> None:
        for frame, before in zip(self._frames, self._before, strict=True):
            frame._may_plan_names = before

    def named(self, result: Any) -> Any:
        """``result`` with the name, on its columns or on its totals."""
        if self._name is None:
            return result
        if isinstance(result, kinds.frame):
            result._name_columns(self._name)
        return result


class Now:
    """A result to compute at once; its errors are the engine's own."""

    def __init__(self, run: Callable[[], object]) -> None:
        self.run = run


def timed[F: Callable[..., object]](func: F) -> F:
    """Count the time of a method that may run something (see ``Lines``)."""

    @functools.wraps(func)
    def method(self: Any, *args: object, **kwargs: object) -> object:
        with self._session._lines:
            return func(self, *args, **kwargs)

    return cast("F", method)


# The methods with an argument ``inplace``, by whether they then give the frame.
_HAVE_INPLACE = {
    **dict.fromkeys(["bfill", "clip", "ffill", "fillna", "mask", "replace"], True),
    **dict.fromkeys(["where"], True),
    **dict.fromkeys(["drop", "drop_duplicates", "dropna", "eval", "query"], False),
    **dict.fromkeys(["rename", "rename_axis", "reset_index", "set_index"], False),
    **dict.fromkeys(["sort_index", "sort_values"], False),
}


def captured[F: Callable[..., object]](func: F) -> F:
    signature = inspect.signature(func)
    name = func.__name__

    @functools.wraps(func)
    def method(self: Proxy, *args: object, **kwargs: object) -> object:
        with self._session._lines:
            return tried(self, *args, **kwargs)

    gives_itself = _HAVE_INPLACE.get(name)

    def tried(self: Proxy, *args: object, **kwargs: object) -> object:
        if gives_itself is not None and isinstance(kwargs.get("inplace"), bool):
            if not gives_itself:
                warnings.warn(
                    f"The inplace keyword in {self._kind}.{name} is deprecated and "
                    "will be removed in a future version (PDEP-8).",
                    Pandas4Warning,
                    stacklevel=3,
                )
            if kwargs.pop("inplace"):
                self._take_over(tried(self, *args, **kwargs))
                return self if gives_itself else None
        if is_small(self, args, kwargs) and gives_planned_type(
            self, name, args, kwargs
        ):
            return self._at_once(name, args, kwargs)
        try:
            signature.bind(self, *args, **kwargs)
        except TypeError as err:
            return self._fallback(name, f"arguments: {err}", args, kwargs)
        naming = Naming.of(name, self, args, kwargs)
        try:
            with naming:
                result = func(self, *args, **kwargs)
        except MissingColumn:
            raise
        except REFUSALS as err:
            # eager gives its answer, or its own error
            return self._fallback(name, reason(err), args, kwargs)
        return naming.named(result.run() if isinstance(result, Now) else result)

    return cast("F", method)


def planned_method(kind: type, name: str) -> Callable[..., Any]:
    """The method without its way back to eager pandas."""
    return getattr(kind, name).__wrapped__


def unwrap(value: Any) -> Any:
    """``value`` with every proxy in it replaced by what it stands for."""
    if isinstance(value, (kinds.frame, kinds.series)):
        return value.to_pandas()
    if type(value) in (list, tuple, set):
        if has_only_scalars(value):
            return type(value)(value)
        return type(value)(unwrap(item) for item in value)
    if type(value) is dict:
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, CapturedClass):
        return value.real
    if isinstance(value, functools.partial):
        out = functools.partial(
            unwrap(value.func), *unwrap(value.args), **unwrap(value.keywords)
        )
        vars(out).update(vars(value))  # it may have been given a name
        return out
    if isinstance(value, (types.FunctionType, types.MethodType)):
        return _returning_pandas(value)
    return value


def _returning_pandas(func: Callable[..., object]) -> Callable[..., object]:
    """``func`` for eager pandas to call: what it makes may be captured."""
    if is_of_pandas(func):
        return func  # makes nothing captured

    @functools.wraps(func)
    def call(*args: object, **kwargs: object) -> object:
        return unwrap(func(*args, **kwargs))

    return call


def call_eager(
    session: Session,
    func: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, Any],
    owner: Proxy | None = None,
) -> Any:
    """Call into eager pandas with what the arguments stand for.

    ``owner``: what ``func`` is a method of.
    """
    with session._lines:
        given = () if owner is None else (owner,)
        return _called(session, func, args, kwargs, given)


def _called(
    session: Session,
    func: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, Any],
    given: tuple[Proxy, ...],
) -> Any:
    if kwargs.get("engine") == "numba":
        # compiles the caller's function, so that has to be the function itself
        return wrap(session, func(*args, **kwargs))
    for value in (*args, *kwargs.values()):
        if isinstance(value, kinds.series):
            value._compute_rows()
    result = func(*unwrap(args), **unwrap(kwargs))
    return wrap(session, result, [*given, *_proxies_in([args, kwargs])])


def _proxies_in(value: object) -> Iterator[Proxy]:
    if isinstance(value, Proxy):
        yield value
    elif type(value) in (list, tuple):
        items = cast("list[object]", value)
        if not has_only_scalars(items):
            for item in items:
                yield from _proxies_in(item)
    elif type(value) is dict:
        yield from _proxies_in([*value.values()])


def note_eager(
    session: Session, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
) -> None:
    """Record a function of pandas that is called with captured objects."""
    given = [*_proxies_in([args, kwargs])]
    if any(proxy._eager is None for proxy in given):
        session._record("fallback", f"pandas.{name}", "not captured")
    elif given:
        session._record("direct", f"pandas.{name}", "the rows were ready")


class CapturedClass:
    """A class of pandas in captured code, such as ``pd.DataFrame``.

    Calling it, or a constructor like ``from_dict``, takes and gives captured
    objects. ``isinstance`` accepts those too.
    """

    def __init__(self, session: Session, real: type) -> None:
        self._session = session
        self.real = real
        self.__name__ = real.__name__
        self.__doc__ = real.__doc__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if UNRUN.get() and self.real is DataFrame:
            data = args[0] if args else kwargs.get("data")
            table = TableOfTotals.of(data)
            totals = RowOfTotals.of(data) if table is None else table
            if totals is not None:
                return totals
            if len(args) == 1 and not kwargs and isinstance(data, dict):
                beside = _beside_each_other(data)
                if beside is not None:
                    return beside
        if UNRUN.get() and self.real is Series:
            values, labels, *_ = *args, *(None,) * 2
            totals = RowOfTotals.of_series(
                kwargs.get("data", values), kwargs.get("index", labels)
            )
            if totals is not None:
                return totals
        note_eager(self._session, self.__name__, args, kwargs)
        return call_eager(self._session, self.real, args, kwargs)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.real, name)
        if not callable(value):
            return value

        @functools.wraps(value)
        def call(*args: Any, **kwargs: Any) -> Any:
            if args and isinstance(args[0], Proxy) and not inspect.ismethod(value):
                return getattr(args[0], name)(*args[1:], **kwargs)
            return call_eager(self._session, value, args, kwargs)

        return call

    def __instancecheck__(self, value: object) -> bool:
        kind = {DataFrame: kinds.frame, Series: kinds.series}.get(self.real)
        return isinstance(value, self.real) or (
            kind is not None and isinstance(value, kind)
        )

    def __subclasscheck__(self, cls: type) -> bool:
        return issubclass(cls, self.real)

    def __mro_entries__(self, bases: tuple[object, ...]) -> tuple[type]:
        return (self.real,)

    def __or__(self, other: Any) -> Any:
        return self.real | unwrap(other)

    def __ror__(self, other: Any) -> Any:
        return unwrap(other) | self.real

    def __eq__(self, other: object) -> bool:
        return self.real is unwrap(other)

    def __hash__(self) -> int:
        return hash(self.real)

    def __repr__(self) -> str:
        return repr(self.real)


def wrap(session: Session, value: Any, given: Iterable[Proxy] = ()) -> Any:
    """``value`` captured. ``given``: what eager pandas made it of."""
    if type(value) is DataFrame:
        return kinds.frame(session, eager=value)
    if type(value) is Series:
        out = kinds.series(session, value.name, eager=value)
        for proxy in given:
            # the very index of the rows: each value belongs to one of them
            if proxy._eager is not None and (rows := proxy._rows_of(value)) is not None:
                out._made_of = rows
                break
        return out
    if issubclass(type(value), (BaseGroupBy, BaseWindow)):
        return EagerObject(session, value)
    return value


def _beside_each_other(data: dict[Hashable, Any]) -> CaptureFrame | None:
    """A frame of ``data``, if that is columns of the same rows."""
    values = [*data.values()]
    if not values or not all(isinstance(value, kinds.series) for value in values):
        return None
    try:
        plans = [value._plan() for value in values]
    except Unsupported:
        return None
    rows = plans[0][0]
    if any(other is not rows for other, _ in plans):
        return None
    columns = {name: expr for name, (_, expr) in zip(data, plans, strict=True)}
    return kinds.frame(values[0]._session, rows, columns)


def columns_beside(proxy: Proxy, out: DataFrame) -> CaptureFrame:
    """Columns made of the values of ``proxy``, as columns of its rows."""
    frame = kinds.frame(proxy._session, eager=out)
    rows = proxy._rows
    names = out.columns
    if (
        rows is not None
        and type(names) in (Index, RangeIndex)
        and index_of(names.tolist()).dtype == names.dtype  # which a plan gives them
    ):
        with contextlib.suppress(Unsupported):
            check_stored(out)
            columns = {
                name: rows.attach(f"part{at}", out.iloc[:, at])
                for at, name in enumerate(out.columns)
            }
            if len(columns) == len(out.columns):
                frame._columns = columns
                frame._rows = rows
    return frame


class EagerObject:
    """A group-by or a window that eager pandas computes, or its ``.str``.

    Its results are captured again, so that they combine with captured frames.
    """

    def __init__(self, session: Session, eager: Any) -> None:
        self._session = session
        self._eager = eager

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """What this stands for, as libraries ask with ``isinstance``."""
        return type(self._eager)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._eager, name)
        if name.startswith("_") or not callable(value):
            return wrap(self._session, value)
        return lambda *args, **kwargs: call_eager(self._session, value, args, kwargs)

    def __getitem__(self, key: Any) -> Any:
        return wrap(self._session, self._eager[unwrap(key)])

    def __iter__(self) -> Iterator[Any]:
        for item in self._eager:
            if isinstance(self._eager, BaseWindow):
                yield wrap(self._session, item)
            else:
                yield item[0], wrap(self._session, item[1])

    def __len__(self) -> int:
        return len(self._eager)


class SmallView(EagerObject):
    """Windows, bins of time, ``.str`` or ``.dt`` of a small table.

    Those of a plan take over for methods whose types follow from the values in eager
    pandas, and for functions of the caller.
    """

    def __init__(
        self,
        owner: Proxy,
        eager: Any,
        plan: Callable[[], Any],
        fits: Callable[[Any, str, tuple[object, ...], dict[str, Any]], bool],
        table: tuple[Any, int] | None = None,
    ) -> None:
        super().__init__(owner._session, eager)
        self._owner = owner
        self._plan = plan
        self._fits = fits
        # what this was made of, and how often it had been written to
        self._table = table or (owner._eager, owner._writes)

    def _planned(self) -> Any:
        """The same in a plan; None if there is none, or the table was written to."""
        owner, (table, writes) = self._owner, self._table
        if owner._eager is not table or owner._writes != writes:
            return None
        try:
            return self._plan()
        except (MissingColumn, *REFUSALS):
            return None

    def _view_of(self, eager: Any, plan: Callable[[Any], Any]) -> Any:
        """What a step gave: the windows of groups, or of a column, among others."""
        if not isinstance(eager, (BaseGroupBy, BaseWindow)):
            return wrap(self._session, eager, [self._owner])
        fits = windows_give_planned_type
        return SmallView(
            self._owner, eager, lambda: plan(self._planned()), fits, self._table
        )

    def __getattr__(self, name: str) -> Any:
        found = getattr(self._eager, name)
        if name.startswith("_"):
            return found
        if isinstance(found, (BaseGroupBy, BaseWindow)):
            return self[name]  # a column
        if not callable(found):
            if not self._fits(self._eager, name, (), {}):
                planned = self._planned()
                if planned is not None:
                    return getattr(planned, name)
            return wrap(self._session, found, [self._owner])

        def call(*args: Any, **kwargs: Any) -> Any:
            session = self._session
            with session._lines:
                if not self._fits(self._eager, name, args, kwargs) or not (
                    all_small(args, kwargs)
                    and same_rows(self._owner._eager, *args, *kwargs.values())
                ):
                    planned = self._planned()
                    if planned is not None:
                        return getattr(planned, name)(*args, **kwargs)
                    return call_eager(session, found, args, kwargs)
                session._record("direct", f"{self._what()}.{name}", "few rows")
                return self._view_of(
                    found(*unwrap(args), **unwrap(kwargs)),
                    lambda view: getattr(view, name)(*args, **kwargs),
                )

        return call

    def _what(self) -> str:
        return type(self._eager).__name__

    def __getitem__(self, key: Any) -> Any:
        return self._view_of(self._eager[unwrap(key)], lambda view: view[key])


class SmallGroups(SmallView):
    """The groups of a small table."""

    def __init__(
        self,
        owner: Proxy,
        eager: Any,
        plan: Callable[[], Any],
        key: Any = None,
        table: tuple[Any, int] | None = None,
    ) -> None:
        super().__init__(owner, eager, plan, groups_give_planned_type, table)
        self._key = key  # the columns taken from the groups

    def _what(self) -> str:
        return "GroupBy"

    def _see_writes(self) -> None:
        """Take over the table if a step put another in its place, as eager pandas
        writes to the one it has: the groups stay, the columns are the new ones."""
        owner, old = self._owner, self._eager
        if self._key is not None or type(owner) is not kinds.frame:
            return
        if owner._eager is None:
            owner.to_pandas()  # which keeps what it computes
        table = owner._eager
        if table is old.obj or len(table) != len(old.obj):
            return
        named = ("as_index", "sort", "group_keys", "observed", "dropna")
        options = {name: getattr(old, name) for name in named}
        self._eager = table.groupby(old._grouper, **options)
        self._eager.exclusions = old.exclusions

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_"):
            self._see_writes()
        return super().__getattr__(name)

    def __getitem__(self, key: Any) -> Any:
        self._see_writes()
        taken = self._eager[unwrap(key)]
        if self._key is not None:
            return wrap(self._session, taken)
        return SmallGroups(
            self._owner, taken, lambda: self._planned()[key], key, self._table
        )


def column_beside(value: Any, rows: Rows) -> Expr | None:
    """``value`` as a column of ``rows``, if it has the same rows in another
    order and the labels say which value belongs to which row."""
    if not isinstance(value, kinds.series) or value._home is None:
        return None
    before, home, expr = value._home
    if before or value._expr is None or home is not rows or not rows.has_unique_labels:
        return None
    return expr()


# what gives the values to something other than pandas, so needs all of them
_LEAVES_PANDAS = frozenset(
    [
        *("array", "equals", "info", "items", "iterrows", "itertuples"),
        *("memory_usage", "plot", "hist", "boxplot", "style", "values"),
        *(name for name in {*dir(DataFrame), *dir(Series)} if name[:3] == "to_"),
        *("tolist", "unique"),
    ]
) - {"to_frame", "to_pandas", "to_period", "to_timestamp"}


class _Plot:
    """``df.plot``, to be called or asked for a kind, such as ``df.plot.bar``."""

    def __init__(self, plot: PlotAccessor) -> None:
        self._plot = plot

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._plot(*unwrap(args), **unwrap(kwargs))

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._plot, name)
        return lambda *args, **kwargs: method(*unwrap(args), **unwrap(kwargs))


# totals of a Series that eager pandas gives as numbers of Python
_PLAIN_TOTALS = {"max", "median", "min", "nunique", "std", "var"}


def _as_numpy(name: str, total: float, dtype: object) -> object:
    """A total with the type that sums and means have, and all totals of a plan."""
    if name == "nunique":
        return np.int64(total)
    if not isinstance(dtype, np.dtype) or dtype.kind == "O":
        return total
    return np.float32(total) if dtype == np.float32 else np.array(total)[()]


# steps whose result is a new object, not one that somebody holds
_GIVE_NEW = frozenset(
    """
    __getitem__ __add__ __sub__ __mul__ __truediv__ __floordiv__ __mod__ __pow__
    __radd__ __rsub__ __rmul__ __rtruediv__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__
    __and__ __or__ __invert__ __neg__
    """.split()
)

# the methods that write to the frame or Series they are called on
_CHANGES_ITSELF = {"__delitem__", "__setitem__", "insert", "isetitem", "pop", "update"}


class Proxy:
    # a real frame leaves operators with a stand-in to the stand-in
    __pandas_priority__ = 5000

    _session: Session
    _kind: str
    _eager: Any
    copy: Callable[..., Any]
    # labels given to the caller, and the names they had then
    _lent: dict[str, tuple[Index, list[Hashable]]]
    _writes: int = 0  # how often a step wrote to ``_eager`` in place
    _picked: bool = False  # whether single rows of it were computed alone

    _held: Rows | None = None

    @property
    def _rows(self) -> Rows | None:
        return self._held

    @_rows.setter
    def _rows(self, rows: Rows | None) -> None:
        self._held = rows
        if rows is not None:
            rows.held_by(self)

    def _expressions(self) -> Iterable[Expr]:
        """What this has of its rows."""
        raise NotImplementedError

    def to_pandas(self) -> Any:
        raise NotImplementedError

    @timed
    def _fallback(
        self, name: str, why: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> Any:
        self._session._record("fallback", f"{self._kind}.{name}", why)
        self._compute_rows()
        eager = self.to_pandas()
        method = getattr(eager, name)
        if name in ("eval", "query"):
            kwargs = with_names(args[0] if args else kwargs.get("expr"), kwargs)
        result = call_eager(self._session, method, args, kwargs, self)
        if name in _CHANGES_ITSELF or kwargs.get("inplace") is True:
            self._become(eager)
        return result

    def _at_once(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
    ) -> Any:
        """A step on few rows, by eager pandas (see ``small``)."""
        self._session._record("direct", f"{self._kind}.{name}", "few rows")
        eager = self._at_hand()
        if name in ("eval", "query"):
            kwargs = with_names(args[0] if args else kwargs.get("expr"), kwargs)
        given, options = unwrap(args), unwrap(kwargs)
        if name in ("sort_values", "sort_index", "merge", "join"):
            given, options, eager = as_planned(eager, name, given, options)
        elif name in ("resample", "rolling"):
            eager = eager.copy(deep=False)  # which no later write changes
        result = getattr(eager, name)(*given, **options)
        if name in _CHANGES_ITSELF:
            self._become(eager)
            self._writes += 1
        if type(result) in (int, float) and name in _PLAIN_TOTALS:
            return _as_numpy(name, result, eager.dtype)
        if name == "groupby":
            return SmallGroups(self, result, lambda: self._grouped(*args, **kwargs))
        if isinstance(result, (BaseGroupBy, BaseWindow)):
            plan = functools.partial(planned_method(type(self), name), self)
            return SmallView(
                self,
                result,
                lambda: plan(*args, **kwargs),
                windows_give_planned_type,
            )
        if name == "map" and result.dtype.kind == "i":
            result = result.astype("float64")  # what a value without a match needs
        if name in _GIVE_NEW and type(result) is Series:
            # nobody else has it: no need to copy it
            out = kinds.series(self._session, result.name)
            out._eager = result
            out._made_of = self._rows_of(result)
            return out
        return wrap(self._session, result, [self])

    def _rows_of(self, made: Series) -> Rows | None:
        """The rows of this, if ``made`` has the very index of them: each value
        belongs to one."""
        same = self._rows is not None and made.index.is_(self._eager.index)
        return self._rows if same else None

    def _grouped(self, *args: Any, **kwargs: Any) -> Any:
        """``groupby`` as a plan."""
        raise NotImplementedError

    def _at_hand(self) -> Any:
        """The eager object itself, not a copy: a group-by made of it before sees
        what a step writes to it. Plans do not, as their rows have a copy."""
        self._settle()
        return self._eager

    def _become(self, eager: Any) -> None:
        raise NotImplementedError

    def _take_over(self, result: Any) -> None:
        """Stand for what a method gave, which had ``inplace=True``."""
        raise NotImplementedError

    def _compute_rows(self) -> None:
        """Before a step in eager pandas: see ``Rows.compute``."""

    def _ready(self) -> str:
        """Get the values; the kind of event it is to go on from them."""
        self._compute_rows()
        return "run" if self._eager is None else "direct"

    def _row_by_row(self, name: str, *args: object, **kwargs: object) -> Any:
        """A method that makes something of each row, called at once.

        It costs little, and its result is a column or columns of the same rows,
        from which the plan goes on.
        """
        kind = self._ready()
        out = getattr(self.to_pandas(), name)(*unwrap(args), **unwrap(kwargs))
        what = f"{self._kind}.{name}"
        self._session._record(kind, what, "of each row alone")
        if type(out) is DataFrame:
            return columns_beside(self, out)
        return wrap(self._session, out, [self])

    def _direct(self, what: str) -> None:
        """Record a step on the frame itself, which stops a plan if it has one."""
        if self._eager is None:
            self._session._record("fallback", what, "needs the rows of a plan")
        else:
            self._session._record("direct", what, "the rows were ready")

    def _lend(self, axis: str, labels: Index) -> Index:
        self._lent[axis] = labels, list(labels.names)
        return labels

    def _settle(self) -> None:
        """Take over names given to the labels, as in ``df.index.name = "day"``."""
        if not self._lent:
            return
        lent, self._lent = self._lent, {}
        for axis, (labels, names) in lent.items():
            if axis == "columns" and labels.nlevels == 1 and is_a_name(labels.name):
                cast("CaptureFrame", self)._name_columns(labels.name)
            elif list(labels.names) != names:
                eager = self.to_pandas()
                setattr(eager, axis, labels)
                self._become(eager)
            else:
                self._lent[axis] = labels, names

    def __finalize__(self, other: object, method: str | None = None, **kwargs: Any):  # type: ignore[no-untyped-def]
        """Attributes of ``other``, which functions of pandas pass on."""
        given = getattr(other, "_eager", None) if isinstance(other, Proxy) else other
        if given is not None:
            eager = self.to_pandas()
            passed = eager.copy(deep=False).__finalize__(given, method=method, **kwargs)
            if passed.attrs != eager.attrs or passed.flags != eager.flags:
                self._become(passed)
        return self

    @timed
    def _handed_out(self, name: str) -> Any:
        """An attribute whose owner is changed by what is written to it."""
        self._session._record("fallback", f"{self._kind}.{name}", "not captured")
        self._become(self.to_pandas())
        return getattr(self._eager, name)

    @property
    def flags(self) -> Any:
        return self._handed_out("flags")

    @property
    def attrs(self) -> dict[Hashable, Any]:
        return self._handed_out("attrs")

    @attrs.setter
    def attrs(self, value: Any) -> None:
        eager = self.to_pandas()
        eager.attrs = value
        self._become(eager)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """What this stands for, as libraries ask with ``isinstance``."""
        return {"DataFrame": DataFrame, "Series": Series}[self._kind]

    def __reduce__(self) -> Any:
        # another process has no plans of this one
        return self.to_pandas().__reduce_ex__(4)

    def __getattr__(self, name: str) -> Any:
        """Everything the proxy does not define runs in eager pandas."""
        cls = {"DataFrame": DataFrame, "Series": Series}[self._kind]
        if name in ("_mgr", "_flags", "_attrs") or (
            name[:1] == "_" != name[1:2] and hasattr(cls, name)
        ):
            # pandas reads it, of a frame that some library handed to it
            return getattr(self.to_pandas(), name)
        if name.startswith("_") or not hasattr(cls, name):
            raise AttributeError(f"'{self._kind}' object has no attribute '{name}'")
        if name in _LEAVES_PANDAS:
            self._session._record("run", f"{self._kind}.{name}", "result needed")
            value = getattr(self.to_pandas(), name)
            if isinstance(value, PlotAccessor):
                return _Plot(value)
            if not callable(value):
                return value
            return lambda *args, **kwargs: value(*unwrap(args), **unwrap(kwargs))
        if callable(getattr(cls, name)) and not isinstance(getattr(cls, name), type):
            return lambda *args, **kwargs: self._fallback(
                name, "not captured", args, kwargs
            )
        value = getattr(self.to_pandas(), name)  # none, where ``hasattr`` asks
        self._session._record("fallback", f"{self._kind}.{name}", "not captured")
        return wrap(self._session, value)

    @property
    def loc(self) -> Indexer:
        return kinds.indexer(self, "loc")

    @property
    def iloc(self) -> Indexer:
        return kinds.indexer(self, "iloc")

    @property
    def at(self) -> Indexer:
        return kinds.indexer(self, "at")

    @property
    def iat(self) -> Indexer:
        return kinds.indexer(self, "iat")

    def __repr__(self) -> str:
        return repr(self.to_pandas())

    def _repr_html_(self) -> str | None:
        eager = self.to_pandas()
        show = getattr(eager, "_repr_html_", None)
        return None if show is None else show()

    def __dir__(self) -> list[str]:
        """What eager pandas offers for completion: its own names and, for a frame,
        the columns that can be written as attributes. Nothing is run."""
        cls = {"DataFrame": DataFrame, "Series": Series}[self._kind]
        names = {name for name in dir(cls) if not name.startswith("_")}
        if self._kind == "DataFrame":
            names.update(
                label
                for label in self.columns
                if isinstance(label, str) and label.isidentifier()
            )
        return sorted(names)

    def _ipython_key_completions_(self) -> list[str]:
        """The columns, offered inside ``frame[``."""
        if self._kind != "DataFrame":
            return []
        return [label for label in self.columns if isinstance(label, str)]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        self._compute_rows()
        return self.to_pandas().__array__(dtype, copy=copy)

    def __arrow_array__(self, type: Any = None) -> pa.Array:
        return pa.array(self.to_pandas(), type=type)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> object:
        return self.to_pandas().__arrow_c_stream__(requested_schema)

    def __copy__(self) -> Any:
        return self.copy()

    def __deepcopy__(self, memo: object) -> Any:
        return self.copy()

    @timed
    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> Any:
        if UNRUN.get():
            from pandas.lazy.capture.unrun_numpy import planned_ufunc

            return planned_ufunc(ufunc, method, inputs, kwargs)
        given = [value for value in inputs if isinstance(value, Proxy)]
        if all_small(inputs, kwargs) and same_rows(given[0]._eager, *inputs):
            self._session._record("direct", f"numpy.{ufunc.__name__}", "few rows")
            made = getattr(ufunc, method)(*unwrap(inputs), **unwrap(kwargs))
            return wrap(self._session, made, given)
        kind, why = "fallback", "not captured"
        series = [value for value in inputs if isinstance(value, Proxy)]
        for value in series:
            value._compute_rows()
        if (
            method == "__call__"
            and not kwargs
            and (
                len(series) == 1
                or all(isinstance(value, kinds.series) for value in series)
            )
            and all(value._rows is series[0]._rows for value in series)
            and all(isinstance(value, Proxy) or is_scalar(value) for value in inputs)
        ):
            kind, why = series[0]._ready(), "of each row alone"
        self._session._record(kind, f"numpy.{ufunc.__name__}", why)
        result = getattr(ufunc, method)(*unwrap(inputs), **unwrap(kwargs))
        if kind != "fallback" and type(result) is DataFrame:
            return columns_beside(series[0], result)
        return wrap(self._session, result, _proxies_in(inputs))


def take_rows(self: Any, indices: Any, axis: Any = 0, **kwargs: Any) -> Any:
    """``iloc`` with positions."""
    if axis not in (0, "index", "rows") or kwargs:
        return self._fallback("take", "arguments", (indices, axis), kwargs)
    return self.iloc[np.asarray(unwrap(indices), dtype=np.intp)]


def pipe_to(self: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
    """The function gets the stand-in, so its own steps are captured too."""
    if not callable(func):
        why = "a function that takes the frame by name"
        return self._fallback("pipe", why, (func, *args), kwargs)
    return func(self, *args, **kwargs)
