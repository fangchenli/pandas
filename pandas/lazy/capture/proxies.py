"""
Stand-ins for DataFrame, Series and their group-by.

A method here either adds to a plan or raises ``Unsupported``; ``captured``
turns the latter, and any argument the method does not declare, into a call
of the real pandas method on the materialized object. So a method only has to
be right about what it accepts.
"""

from __future__ import annotations

import ast
from collections.abc import Hashable
import contextlib
import datetime
import functools
import inspect
import itertools
import operator
import re
import types
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
    cast,
)

import numpy as np
import pyarrow as pa

from pandas import (
    NA,
    Int64Dtype,
    ArrowDtype,
    CategoricalDtype,
    DataFrame,
    DatetimeTZDtype,
    Grouper,
    Index,
    MultiIndex,
    RangeIndex,
    Series,
    StringDtype,
    Timedelta,
    Timestamp,
    isna,
)
from pandas.api.extensions import ExtensionArray
from pandas.api.types import (
    is_number,
    pandas_dtype,
)
from pandas._libs.lib import no_default
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.dtypes import (
    BaseMaskedDtype,
    PeriodDtype,
)
from pandas.core.groupby.groupby import BaseGroupBy
from pandas.core.window.rolling import BaseWindow

from pandas.lazy.capture import (
    ahead,
    bins,
    parse,
    rowwise,
    query as text,
    udf,
)
from pandas.lazy.capture.rows import (
    RANGE,
    Groups,
    RowIndex,
    Rows,
    Unsupported,
    share_statistics,
    as_output,
    stored_names,
)
from pandas.lazy.capture.windows import (
    CaptureRolling,
    Window,
)
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.ir import FieldRef
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    import builtins
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Iterator,
    )

    from pandas.lazy.capture.session import Capture
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.plan import JoinHow
    from pandas.lazy.types import LazyDtype


_SCALARS = (
    bool,
    int,
    float,
    str,
    np.generic,
    datetime.datetime,
    datetime.timedelta,
)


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
    """.split()
)
_LOSE_NAMES = frozenset({"merge", "join"})


class Naming:
    """Lets a method plan frames whose columns have a name of their own.

    A plan knows nothing of that name (``df.columns.name``): the frames keep it,
    and other methods refuse them.
    """

    def __init__(self, frames: Iterable[object], name: Hashable) -> None:
        self._frames = [frame for frame in frames if isinstance(frame, CaptureFrame)]
        self._name = name  # of the result
        self._before: list[bool] = []

    @classmethod
    def of(
        cls, method: str, owner: object, args: object = (), kwargs: Any = None
    ) -> Naming:
        """For a method of ``owner``."""
        kwargs = kwargs or {}
        name = owner._columns_name if isinstance(owner, CaptureFrame) else None
        if method in _LOSE_NAMES:
            return cls([owner, *_proxies_in([args, kwargs])], None)
        if name is None or method not in _CARRY_NAMES | _REDUCTIONS.keys():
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
        if isinstance(result, CaptureFrame):
            result._name_columns(self._name)
        return result


class _Now:
    """A result to compute at once; its errors are the engine's own."""

    def __init__(self, run: Callable[[], object]) -> None:
        self.run = run


def _timed[F: Callable[..., object]](func: F) -> F:
    """Count the time of a method that may run something (see ``Lines``)."""

    @functools.wraps(func)
    def method(self: Any, *args: object, **kwargs: object) -> object:
        with self._session._lines:
            return func(self, *args, **kwargs)

    return cast("F", method)


def captured[F: Callable[..., object]](func: F) -> F:
    signature = inspect.signature(func)
    name = func.__name__

    @functools.wraps(func)
    def method(self: _Proxy, *args: object, **kwargs: object) -> object:
        with self._session._lines:
            return tried(self, *args, **kwargs)

    def tried(self: _Proxy, *args: object, **kwargs: object) -> object:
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
        except Unsupported as err:
            return self._fallback(name, str(err), args, kwargs)
        except Exception as err:
            # the plan refused it: eager gives its answer, or its own error
            return self._fallback(name, type(err).__name__, args, kwargs)
        return naming.named(result.run() if isinstance(result, _Now) else result)

    return cast("F", method)


def _planned(kind: type, name: str) -> Callable[..., Any]:
    """The method without its way back to eager pandas."""
    return getattr(kind, name).__wrapped__


class MissingColumn(KeyError):
    """A column that does not exist, raised on the line that names it."""


def unwrap(value: Any) -> Any:
    """``value`` with every proxy in it replaced by what it stands for."""
    if isinstance(value, (CaptureFrame, CaptureSeries)):
        return value.to_pandas()
    if type(value) in (list, tuple, set):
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
    module = func.__module__ or ""
    if module.split(".")[0] in ("pandas", "numpy") and ".tests." not in module:
        return func  # makes nothing captured, and pandas knows some by identity

    @functools.wraps(func)
    def call(*args: object, **kwargs: object) -> object:
        return unwrap(func(*args, **kwargs))

    return call


def call_eager(
    session: Capture,
    func: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, Any],
    owner: _Proxy | None = None,
) -> Any:
    """Call into eager pandas with what the arguments stand for.

    ``owner``: what ``func`` is a method of.
    """
    with session._lines:
        given = () if owner is None else (owner,)
        return _called(session, func, args, kwargs, given)


def _called(
    session: Capture,
    func: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, Any],
    given: tuple[_Proxy, ...],
) -> Any:
    if kwargs.get("engine") == "numba":
        # compiles the caller's function, so that has to be the function itself
        return wrap(session, func(*args, **kwargs))
    for value in (*args, *kwargs.values()):
        if isinstance(value, CaptureSeries):
            value._compute_rows()
    result = func(*unwrap(args), **unwrap(kwargs))
    return wrap(session, result, [*given, *_proxies_in([args, kwargs])])


def _proxies_in(value: object) -> Iterator[_Proxy]:
    if isinstance(value, _Proxy):
        yield value
    elif type(value) in (list, tuple):
        for item in cast("list[object]", value):
            yield from _proxies_in(item)
    elif type(value) is dict:
        yield from _proxies_in([*value.values()])


def note_eager(
    session: Capture, name: str, args: tuple[object, ...], kwargs: dict[str, Any]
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

    def __init__(self, session: Capture, real: type) -> None:
        self._session = session
        self.real = real
        self.__name__ = real.__name__
        self.__doc__ = real.__doc__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        note_eager(self._session, self.__name__, args, kwargs)
        return call_eager(self._session, self.real, args, kwargs)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.real, name)
        if not callable(value):
            return value

        @functools.wraps(value)
        def call(*args: Any, **kwargs: Any) -> Any:
            if args and isinstance(args[0], _Proxy) and not inspect.ismethod(value):
                return getattr(args[0], name)(*args[1:], **kwargs)
            return call_eager(self._session, value, args, kwargs)

        return call

    def __instancecheck__(self, value: object) -> bool:
        kind = {DataFrame: CaptureFrame, Series: CaptureSeries}.get(self.real)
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


def wrap(session: Capture, value: Any, given: Iterable[_Proxy] = ()) -> Any:
    """``value`` captured. ``given``: what eager pandas made it of."""
    if type(value) is DataFrame:
        return CaptureFrame(session, eager=value)
    if type(value) is Series:
        out = CaptureSeries(session, value.name, eager=value)
        for proxy in given:
            # the very index of the rows: each value belongs to one of them
            if (
                proxy._eager is not None
                and proxy._rows is not None
                and value.index.is_(proxy._eager.index)
            ):
                out._made_of = proxy._rows
                break
        return out
    if isinstance(value, (BaseGroupBy, BaseWindow)):
        return _EagerGroups(session, value)
    return value


class _EagerGroups:
    """A group-by or window that eager pandas computes.

    Its results are captured again, so that they combine with captured frames.
    """

    def __init__(self, session: Capture, eager: Any) -> None:
        self._session = session
        self._eager = eager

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


def _is_scalar(value: object) -> bool:
    return isinstance(value, _SCALARS) and not isna(value)


def _literal(value: object) -> Expr:
    if not _is_scalar(value):
        raise Unsupported(f"value of type {type(value).__name__}")
    return lit(value)


def _count_dtype(dtype: Any) -> Any:
    """How eager stores a count of rows of a column of type ``dtype``."""
    if isinstance(dtype, ArrowDtype):
        return ArrowDtype(pa.int64())
    if isinstance(dtype, BaseMaskedDtype) or (
        isinstance(dtype, StringDtype) and dtype.na_value is NA
    ):
        return Int64Dtype()
    return np.dtype("int64")


def _share_dtype(count: Any) -> Any:
    """How a share of the rows is stored where a count is stored as ``count``."""
    if isinstance(count, ArrowDtype):
        return ArrowDtype(pa.float64())
    return pandas_dtype("float64" if isinstance(count, np.dtype) else "Float64")


def _check_sort_kind(kind: object) -> None:
    """Every sort is stable here, whichever algorithm eager would use."""
    if kind not in ("quicksort", "mergesort", "heapsort", "stable"):
        raise Unsupported("an unknown kind of sort")


def _may_miss(dtype: LazyDtype) -> bool:
    """Whether a column may have missing values: a plan does not say for all."""
    kind = getattr(dtype.numpy_dtype, "kind", "O")
    return dtype.nullable or (kind in "mMO" and not dtype.is_string())


def _is_whole(dtype: LazyDtype) -> bool:
    """Whether values are NumPy integers, which cannot be missing."""
    stored = dtype.to_pandas_dtype()
    return isinstance(stored, np.dtype) and stored.kind in "iu"


def _is_a_name(value: object) -> bool:
    """Whether a plan's frame can keep ``value`` as the name of its columns."""
    return value is None or _is_label(value)


def _name_of(columns: Index) -> Hashable:
    """The name of the columns; those of several levels have no plan anyway."""
    return columns.name if columns.nlevels == 1 else None


def _number(dtype: LazyDtype, value: object) -> None:
    if not dtype.is_numeric() or not (_is_scalar(value) and is_number(value)):
        raise Unsupported("something that is not a number")


def _dtype(rows: Rows, expr: Expr) -> LazyDtype:
    plan = rows.reading([expr])
    schema = Schema.from_exprs((expr.alias("value"),), plan.schema)
    return schema["value"]


def _names(value: object) -> list[Hashable]:
    """``by=`` style arguments: a label or a list of labels."""
    items = value if isinstance(value, list) else [value]
    if not items or not all(_is_label(item) for item in items):
        raise Unsupported("labels that are not strings or integers")
    return cast("list[Hashable]", items)


def _beside(value: Any, rows: Rows) -> Expr | None:
    """``value`` as a column of ``rows``, if it has the same rows in another
    order and the labels say which value belongs to which row."""
    if not isinstance(value, CaptureSeries) or value._home is None:
        return None
    before, home, expr = value._home
    if before or value._expr is None or home is not rows or not rows.has_unique_labels:
        return None
    return expr()


def _levels(rows: Rows, level: Any) -> list[int]:
    """The positions of the levels of the index that ``level`` names."""
    names: list[Hashable] = [None]
    if rows.index.kind == "columns":
        names = [*rows.index.names]
    if level is None:
        return [*range(len(names))]
    found = set()
    for item in level if isinstance(level, (list, tuple)) else [level]:
        if type(item) is int and item not in names and -len(names) <= item < len(names):
            found.add(item % len(names))
        elif isinstance(item, str) and names.count(item) == 1:
            found.add(names.index(item))
        else:
            raise Unsupported("a level that is not in the index")
    return sorted(found)


def _is_label(value: object) -> bool:
    return isinstance(value, (str, int, np.integer)) and not isinstance(value, bool)


def _fits(dtype: LazyDtype, value: object) -> bool:
    """Whether a column of this type holds ``value`` as it is."""
    if not _is_scalar(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return dtype.is_boolean()
    if isinstance(value, str):
        return dtype.is_string()
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    kind = getattr(dtype.numpy_dtype, "kind", None)
    if kind == "f":
        return isinstance(value, (float, np.floating)) or abs(int(value)) < 2**53
    return dtype.is_numeric() and (
        isinstance(value, (int, np.integer)) and abs(int(value)) < 2**31
    )


def _is_missing(value: object) -> bool:
    return value is None or value is NA or (isinstance(value, float) and value != value)


def _missing(stored: Any) -> Expr:
    """No value; NaN keeps the engine in its fast code for NumPy floats."""
    return lit(np.nan) if getattr(stored, "kind", "") == "f" else lit(None)


def _may_equal(dtype: LazyDtype, value: object) -> bool:
    """Whether a value may be in a column of numbers or text.

    Raises if a plan would not compare them as eager does.
    """
    if _fits(dtype, value):
        return True
    if isinstance(value, str) or (
        dtype.is_string() and _is_scalar(value) and is_number(value)
    ):
        return False
    raise Unsupported("a value of another type than the column")


def _replacements(old: Any, new: Any) -> list[tuple[object, object]]:
    """The arguments of ``replace`` as pairs."""
    if type(old) is dict and new is no_default:
        pairs = list(old.items())
    elif new is no_default:
        raise Unsupported("no value to put in")
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        pairs = list(zip(old, new, strict=True))
    else:
        pairs = [(item, new) for item in (old if isinstance(old, list) else [old])]
    if not pairs or not all(
        _is_missing(item) or _is_scalar(item) for pair in pairs for item in pair
    ):
        raise Unsupported("something other than single values")
    if any(isinstance(item, (bool, np.bool_)) for pair in pairs for item in pair):
        raise Unsupported("true or false, which equal 1 and 0")
    return pairs


def _sample(dtypes: dict[Hashable, LazyDtype]) -> DataFrame:
    """Two rows of columns of these types: eager says what totals of them are."""
    if not all(
        dtype.is_numeric()
        or dtype.is_boolean()
        or (dtype.is_datetime() and len(dtypes) == 1)
        for dtype in dtypes.values()
    ):
        raise Unsupported("columns that are not numbers")
    return DataFrame(
        {
            label: Series([1, 0]).astype(dtype.to_pandas_dtype())
            for label, dtype in dtypes.items()
        }
    )


_DESCRIBED = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
_QUANTILES = {"25%": 0.25, "50%": 0.5, "75%": 0.75}

_PLAIN_KINDS = "biufMmO"


def _check_stored(df: DataFrame) -> None:
    """Refuse column types the engine is not known to read right."""
    for dtype in df.dtypes:
        if isinstance(dtype, np.dtype):
            if dtype.kind not in _PLAIN_KINDS or not dtype.isnative:
                raise Unsupported(f"a column of type {dtype.str}")
            if dtype.kind == "f" and dtype.itemsize not in (4, 8):
                raise Unsupported(f"a column of type {dtype}")
        elif isinstance(dtype, CategoricalDtype) and not (
            isinstance(dtype.categories.dtype, StringDtype)
            or dtype.categories.dtype in (np.int64, np.float64, np.object_, np.bool_)
        ):
            raise Unsupported("a categorical of another type of categories")
        elif not isinstance(
            dtype,
            (
                *(StringDtype, BaseMaskedDtype, ArrowDtype),
                *(CategoricalDtype, DatetimeTZDtype),
            ),
        ):
            raise Unsupported(f"a column of type {dtype}")


# what gives the values to something other than pandas, so needs all of them
_LEAVES_PANDAS = frozenset(
    [
        *("array", "equals", "info", "items", "iterrows", "itertuples"),
        *("memory_usage", "plot", "hist", "boxplot", "style", "values"),
        *(name for name in {*dir(DataFrame), *dir(Series)} if name[:3] == "to_"),
        *("tolist", "unique"),
    ]
) - {"to_frame", "to_pandas", "to_period", "to_timestamp"}

# the methods that write to the frame or Series they are called on
_CHANGES_ITSELF = {"__delitem__", "insert", "isetitem", "pop", "update"}


class _Proxy:
    _session: Capture
    _kind: str
    _eager: Any
    copy: Callable[..., Any]
    # labels given to the caller, and the names they had then
    _lent: dict[str, tuple[Index, list[Hashable]]]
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

    @_timed
    def _fallback(
        self, name: str, why: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> Any:
        self._session._record("fallback", f"{self._kind}.{name}", why)
        self._compute_rows()
        eager = self.to_pandas()
        method = getattr(eager, name)
        result = call_eager(self._session, method, args, kwargs, self)
        if name in _CHANGES_ITSELF or kwargs.get("inplace") is True:
            self._become(eager)
        return result

    def _become(self, eager: Any) -> None:
        raise NotImplementedError

    def _compute_rows(self) -> None:
        """Before a step in eager pandas: see ``Rows.compute``."""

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
            if axis == "columns" and labels.nlevels == 1 and _is_a_name(labels.name):
                cast("CaptureFrame", self)._name_columns(labels.name)
            elif list(labels.names) != names:
                eager = self.to_pandas()
                setattr(eager, axis, labels)
                self._become(eager)
            else:
                self._lent[axis] = labels, names

    @_timed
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

    def __getattr__(self, name: str) -> Any:
        """Everything the proxy does not define runs in eager pandas."""
        cls = {"DataFrame": DataFrame, "Series": Series}[self._kind]
        if name.startswith("_") or not hasattr(cls, name):
            raise AttributeError(f"'{self._kind}' object has no attribute '{name}'")
        if name in _LEAVES_PANDAS:
            self._session._record("run", f"{self._kind}.{name}", "result needed")
            value = getattr(self.to_pandas(), name)
            if not callable(value):
                return value
            return lambda *args, **kwargs: value(*unwrap(args), **unwrap(kwargs))
        if callable(getattr(cls, name)) and not isinstance(getattr(cls, name), type):
            return lambda *args, **kwargs: self._fallback(
                name, "not captured", args, kwargs
            )
        self._session._record("fallback", f"{self._kind}.{name}", "not captured")
        return wrap(self._session, getattr(self.to_pandas(), name))

    @property
    def loc(self) -> _Indexer:
        return _Indexer(self, "loc")

    @property
    def iloc(self) -> _Indexer:
        return _Indexer(self, "iloc")

    @property
    def at(self) -> _Indexer:
        return _Indexer(self, "at")

    @property
    def iat(self) -> _Indexer:
        return _Indexer(self, "iat")

    def __repr__(self) -> str:
        return repr(self.to_pandas())

    def _repr_html_(self) -> str | None:
        eager = self.to_pandas()
        return eager._repr_html_() if isinstance(eager, DataFrame) else None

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

    @_timed
    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> Any:
        self._session._record("fallback", f"numpy.{ufunc.__name__}", "not captured")
        for value in inputs:
            if isinstance(value, _Proxy):
                value._compute_rows()
        result = getattr(ufunc, method)(*unwrap(inputs), **unwrap(kwargs))
        return wrap(self._session, result, _proxies_in(inputs))


def _first_and_length(key: slice, owner: Any) -> tuple[int, int | None]:
    """The rows of a slice by position."""
    start, stop = 0 if key.start is None else key.start, key.stop
    if key.step not in (None, 1) or not all(
        type(bound) is int for bound in (start, 0 if stop is None else stop)
    ):
        raise Unsupported("a slice of labels, or with a step")
    if start < 0 or (stop is not None and stop < 0):
        start, stop, _ = key.indices(len(owner))
    return start, None if stop is None else max(stop - start, 0)


class _Indexer:
    """``loc`` / ``iloc`` / ``at`` / ``iat``."""

    def __init__(self, owner: _Proxy, name: str) -> None:
        self._owner = owner
        self._session = owner._session
        self._name = name
        self._axis: Any = None

    def __call__(self, axis: Any = None) -> _Indexer:
        """``df.loc(axis=0)``"""
        out = _Indexer(self._owner, self._name)
        out._axis = axis
        return out

    def _of(self, eager: Any) -> Any:
        if self._name == "[]":
            return eager
        indexer = getattr(eager, self._name)
        return indexer if self._axis is None else indexer(axis=self._axis)

    def __getitem__(self, key: Any) -> Any:
        owner = self._owner
        if self._axis is not None:
            return self._read(key)
        if callable(key):
            key = key(owner)
        elif type(key) is tuple:
            key = tuple(part(owner) if callable(part) else part for part in key)
        naming = Naming.of("loc", owner)
        with naming:
            return naming.named(self._item(owner, key))

    def _item(self, owner: Any, key: Any) -> Any:
        try:
            if isinstance(owner, CaptureFrame) and type(key) is tuple:
                if len(key) == 2 and isinstance(key[0], CaptureSeries):
                    if self._name == "iloc":
                        raise Unsupported("a mask of another kind")
                    kept = _planned(CaptureFrame, "__getitem__")(owner, key[0])
                    return _Indexer(kept, self._name)[:, key[1]]
                part = self._columns(owner, key)
                if part is not None:
                    owner, key = part
                    if type(key) is slice and key == slice(None):
                        return owner
            if isinstance(key, CaptureSeries):
                if self._name == "iloc":
                    raise Unsupported("a mask of another kind")
                kind = type(owner)
                return _planned(kind, "__getitem__")(owner, key)
            if self._name == "iloc" and type(key) is slice:
                return owner._slice(*_first_and_length(key, owner))
        except Exception:
            # no plan for it: eager does it, or raises
            owner, key = self._owner, key if owner is self._owner else None
            if key is None:
                raise
        return _Indexer(owner, self._name)._read(key)

    def _columns(
        self, owner: CaptureFrame, key: tuple[Any, ...]
    ) -> tuple[Any, Any] | None:
        """The columns that the second half of a key takes, and the first half.

        None if there is no such half: a tuple may be the label of one row.
        """
        if len(key) != 2:
            return None
        rows, columns = owner._plan()
        if len(rows._labels_index().columns) != 1 and not isinstance(
            key[0], (slice, CaptureSeries, np.ndarray)
        ):
            return None
        places = Series(range(len(columns)), index=owner.columns)
        found = getattr(places, self._name)[unwrap(key[1])]
        labels = list(columns)
        if isinstance(found, Series):
            names = [labels[place] for place in found]
            if not names or len(set(names)) != len(names):
                raise Unsupported("no columns, or one taken twice")
            out: Any = CaptureFrame(
                owner._session, rows, {n: columns[n] for n in names}
            )
        else:
            name = labels[found]
            out = CaptureSeries(owner._session, name, rows, columns[name])
        if owner._eager is not None:
            # as ready as the frame is
            out._eager = getattr(owner._eager, self._name)[:, unwrap(key[1])]
        return out, key[0]

    @_timed
    def _read(self, key: Any) -> Any:
        """Rows that are few, or picked from a frame that is ready."""
        owner = self._owner
        what = f"{owner._kind}.{self._name.strip('[]')}[]"
        owner._settle()
        if owner._eager is None and self._axis is None and not owner._picked:
            # once: more of them are had for less from the whole result
            owner._picked = True
            with contextlib.suppress(Exception):
                few, at = self._few(key)
                owner._session._record("run", what, "a few rows needed")
                return wrap(owner._session, self._of(few)[at])
        if type(key) is not int and not _is_scalar(key):
            owner._direct(what)
        elif owner._eager is None:
            owner._session._record("run", what, "result needed")
        return wrap(owner._session, self._of(owner.to_pandas())[unwrap(key)])

    def _few(self, key: Any) -> tuple[Any, Any]:
        """The rows that ``key`` names, computed alone, and the key for them."""
        owner: Any = self._owner
        frame = owner if isinstance(owner, CaptureFrame) else owner.to_frame("value")
        rows, columns = frame._plan()
        if self._name in ("iloc", "iat"):
            if type(key) is not int:
                raise Unsupported("several rows by position")
            few = frame._slice(key, 1) if key >= 0 else frame.tail(-key)
            key = max(key, 0) and 0 if key >= 0 else key
        elif rows.index.kind == "range":
            if type(key) is not int or key < 0:
                raise Unsupported("several labels")
            few = frame._slice(key, 1)
        else:
            labels = key if type(key) is list else [key]
            (stored,) = rows.index.columns
            level = col(stored)
            dtype = _dtype(rows, level)
            if not all(
                _fits(dtype, label)
                or (dtype.is_datetime() and type(label) is Timestamp and not label.tz)
                for label in labels
            ):
                raise Unsupported("labels of another type")
            mask = level == lit(key) if labels is not key else level.isin(labels)
            few = frame._derived(lambda ldf: ldf.filter(mask), by_label=True)
        out = few.to_pandas()
        return (out if frame is owner else out["value"].rename(owner.name)), key

    @_timed
    def __setitem__(self, key: Any, value: Any) -> None:
        owner = self._owner
        if (
            self._name == "loc"
            and self._axis is None
            and isinstance(owner, CaptureFrame)
        ):
            try:
                with Naming.of("loc", owner):
                    self._assign_where(owner, key, value)
                return
            except Exception:
                pass  # no plan for it: eager does it, or raises
        owner._direct(f"{owner._kind}.{self._name}[] =")
        eager = owner.to_pandas()
        self._of(eager)[unwrap(key)] = unwrap(value)
        owner._become(eager)

    @staticmethod
    def _assign_where(owner: CaptureFrame, key: Any, value: Any) -> None:
        """``df.loc[mask, "column"] = value``"""
        mask, label = key
        if not isinstance(mask, CaptureSeries) or not owner._has_columns(label):
            raise Unsupported("a key that is not a mask and a column")
        rows, columns = owner._plan()
        series = CaptureSeries(owner._session, label, rows, columns[label])
        owner[label] = series._choose(mask, value, keep=False)


def _pipe(self: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
    """The function gets the stand-in, so its own steps are captured too."""
    if not callable(func):
        why = "a function that takes the frame by name"
        return self._fallback("pipe", why, (func, *args), kwargs)
    return func(self, *args, **kwargs)


class CaptureFrame(_Proxy):
    """Stands in for a DataFrame.

    Holds a finished DataFrame, or named expressions over ``Rows``, or both
    once a planned frame has been computed.
    """

    _kind = "DataFrame"
    pipe = _pipe

    def __init__(
        self,
        session: Capture,
        rows: Rows | None = None,
        columns: dict[Hashable, Expr] | None = None,
        eager: DataFrame | None = None,
    ) -> None:
        self._session = session
        self._lent = {}
        self._rows = rows
        self._columns = columns or {}
        # Copy-on-Write: neither side sees what the other writes later
        self._eager = None if eager is None else eager.copy(deep=False)
        self._columns_name = None if eager is None else _name_of(eager.columns)
        self._may_plan_names = False
        if eager is not None and self._eager is not None:
            share_statistics(eager, self._eager)

    def _expressions(self) -> Iterable[Expr]:
        return self._columns.values()

    def _plan(self) -> tuple[Rows, dict[Hashable, Expr]]:
        """The frame as expressions over rows; starts a plan if it has none."""
        self._settle()
        if self._columns_name is not None and not self._may_plan_names:
            raise Unsupported("columns that have a name")
        if self._rows is None:
            df = self._eager
            assert df is not None
            labels = df.columns
            if not all(_is_label(label) for label in labels):
                raise Unsupported("column labels that are not strings or integers")
            if len(labels) == 0 or not labels.is_unique:
                raise Unsupported("no columns, or one label twice")
            if labels.dtype != Index(list(labels)).dtype:
                # as ``unstack`` makes them of categories, or of Arrow text
                raise Unsupported("column labels of a type of their own")
            if df.attrs:
                raise Unsupported("attrs")
            if not df.flags.allows_duplicate_labels:
                raise Unsupported("labels that must be unique")
            if type(df) is not DataFrame:
                raise Unsupported("a subclass of DataFrame")
            _check_stored(df)
            self._rows, self._columns = Rows.of_frame(df)
        return self._rows, self._columns

    def _name_columns(self, name: Hashable) -> None:
        self._columns_name = name
        if self._eager is not None:
            self._eager.columns = self._eager.columns.rename(name)

    def _become(self, eager: DataFrame) -> None:
        self._lent = {}
        self._columns_name = _name_of(eager.columns)
        self._rows, self._columns, self._eager = None, {}, eager

    def _derived(
        self,
        op: Callable[[LazyDataFrame], LazyDataFrame],
        *,
        keeps_labels: bool = False,
        by_label: bool = False,
    ) -> CaptureFrame:
        rows, columns = self._plan()
        new, named = rows.derive(
            columns, op, keeps_labels=keeps_labels, by_label=by_label
        )
        return CaptureFrame(self._session, new, named)

    def _stored(self, name: Hashable) -> str:
        """The column of the rows that holds ``name``."""
        rows, columns = self._plan()
        if name not in columns:
            # may be an index level, which eager accepts in ``by=``
            raise Unsupported(f"no column {name!r}")
        ir = columns[name]._ir
        return (
            ir.name if isinstance(ir, FieldRef) else rows.add(str(name), columns[name])
        )

    # --- results ---

    @_timed
    def to_pandas(self) -> DataFrame:
        """The DataFrame this stands for."""
        self._settle()
        if self._eager is None:
            assert self._rows is not None
            self._session._record("run", "DataFrame", "result needed")
            self._eager = self._rows.collect(self._columns)
            if self._columns_name is not None:
                self._name_columns(self._columns_name)
        return self._eager.copy(deep=False)

    @_timed
    def __len__(self) -> int:
        if self._eager is not None:
            return len(self._eager)
        assert self._rows is not None
        if self._rows._count is None:
            self._session._record("run", "len", "result needed")
        return _total(self._rows, None)

    @property
    def columns(self) -> Index:
        self._settle()
        if self._rows is None:
            assert self._eager is not None
            return self._lend("columns", self._eager.columns.view())
        return self._lend(
            "columns", Index(list(self._columns), name=self._columns_name)
        )

    @columns.setter
    def columns(self, labels: Any) -> None:
        names = list(labels)
        eager = self._eager
        if self._rows is not None and (
            type(labels) in (list, Index)
            and getattr(labels, "name", None) is None
            and len(names) == len(self._columns)
            and len(set(names)) == len(names)
            and all(_is_label(n) for n in names)
        ):
            self._columns = dict(zip(names, self._columns.values(), strict=True))
            self._columns_name = None
            if eager is not None:
                self._eager = eager.set_axis(names, axis=1)
            return
        eager = self.to_pandas()
        eager.columns = labels
        self._become(eager)

    @property
    @_timed
    def index(self) -> Index:
        self._settle()
        if self._rows is None or self._eager is not None:
            assert self._eager is not None
            return self._lend("index", self._eager.index.view())
        return self._lend("index", self._rows.labels().view())

    @index.setter
    def index(self, labels: Any) -> None:
        eager = self.to_pandas()
        eager.index = unwrap(labels)
        self._become(eager)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self), len(self.columns)

    @property
    def size(self) -> int:
        return len(self) * len(self.columns)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def empty(self) -> bool:
        return self.size == 0

    @property
    def dtypes(self) -> Series:
        if self._eager is not None:
            return self._eager.dtypes
        assert self._rows is not None
        types = {
            name: _dtype(self._rows, expr).to_pandas_dtype()
            for name, expr in self._columns.items()
        }
        return Series(types, dtype=object).rename_axis(self._columns_name)

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self.columns)

    def __contains__(self, key: object) -> bool:
        return key in self.columns

    def __bool__(self) -> bool:
        raise ValueError(
            "The truth value of a DataFrame is ambiguous. "
            "Use a.empty, a.bool(), a.item(), a.any() or a.all()."
        )

    # --- columns ---

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in self.columns:
            return self[name]
        return super().__getattr__(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if not name.startswith("_") and name not in ("columns", "index"):
            if name not in self.columns:
                eager = self.to_pandas()
                setattr(eager, name, unwrap(value))
                self._become(eager)
                return
            self[name] = value
            return
        object.__setattr__(self, name, value)

    def _can_filter(self, mask: CaptureSeries) -> bool:
        return (
            self._rows is not None
            and mask._rows is self._rows
            and mask._dtype().is_boolean()
        )

    def _has_columns(self, key: object) -> bool:
        names = key if isinstance(key, list) else [key]
        return bool(names) and all(
            _is_label(name) and name in self._columns for name in names
        )

    def _filter(self, mask: CaptureSeries) -> CaptureFrame:
        return self._filtered(mask._plan()[1])

    def _filter_outside(self, mask: CaptureSeries | np.ndarray) -> CaptureFrame:
        """Filtered by a mask of other rows, or by an array."""
        if self._eager is None:
            raise Unsupported("a mask from other rows")
        df = self._eager
        values = unwrap(mask)
        if isinstance(values, Series):
            if not values.index.equals(df.index):
                raise Unsupported("a mask with other labels")
            values = values.array
        if len(values) != len(df):
            raise Unsupported("a mask of another length")
        names = (f"mask {i}" for i in itertools.count())
        name = next(name for name in names if name not in df.columns)
        beside = df.assign(**{name: Series(values, index=df.index)})
        frame = CaptureFrame(self._session, eager=beside)
        _, columns = frame._plan()
        test = CaptureSeries(self._session, name, frame._rows, columns.pop(name))
        if not frame._can_filter(test):
            raise Unsupported("a key that is not a mask")
        return frame._filter(test)

    def _filtered(self, mask: Expr) -> CaptureFrame:
        rows, columns = self._plan()
        return CaptureFrame(self._session, *rows.filter(columns, mask))

    @captured
    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, CaptureSeries):
            if not self._can_filter(key):
                return self._filter_outside(key)
            return self._filter(key)
        rows, columns = self._plan()
        if isinstance(key, np.ndarray) and key.dtype == bool:
            return self._filter_outside(key)
        if type(key) is slice:
            # by position, unless the labels are of a kind that eager reads
            if rows.index.kind != "range" and not key == slice(None):
                return _Now(lambda: _Indexer(self, "[]")._read(key))
            return self._slice(*_first_and_length(key, self))
        if _is_label(key):
            if key not in columns:
                raise MissingColumn(key)
            return CaptureSeries(self._session, key, rows, columns[key])
        if type(key) is list:
            names = _names(key)
            missing = [name for name in names if name not in columns]
            if missing:
                raise MissingColumn(f"{missing} not in index")
            if len(set(names)) != len(names):
                raise Unsupported("a column taken twice")
            return CaptureFrame(self._session, rows, {n: columns[n] for n in names})
        raise Unsupported(f"key of type {type(key).__name__}")

    @_timed
    def __setitem__(self, key: Any, value: Any) -> None:
        try:
            with Naming.of("__setitem__", self):
                rows, columns = self._plan()
                if not _is_label(key):
                    raise Unsupported("a key that is not a column name")
                if isinstance(value, CaptureSeries) and value._rows is rows:
                    expr = value._plan()[1]
                elif _is_scalar(value):
                    expr = _literal(value)
                elif (moved := _beside(value, rows)) is not None:
                    expr = moved
                else:
                    expr = self._attached(key, value)
                if not isinstance(expr._ir, FieldRef):
                    expr = col(rows.add(str(key), expr))
        except Exception as err:
            why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            if self._eager is None:
                self._session._record("fallback", "DataFrame[] =", why)
            else:
                self._direct("DataFrame[] =")
            eager = self.to_pandas()
            eager[unwrap(key)] = unwrap(value)
            self._become(eager)
            return
        self._columns = {**columns, key: expr}
        self._eager = None

    @_timed
    def _attached(self, key: Hashable, value: Any) -> Expr:
        """A column that eager pandas makes of ``value`` for the labels here."""
        rows, _ = self._plan()
        what = "DataFrame[] ="
        if rows.is_ready:
            self._session._record("direct", what, "the rows were ready")
        else:
            self._session._record("fallback", what, "a column of other rows")
            rows.compute()
        labels = rows.labels()
        if len(labels) == 0:
            raise Unsupported("no rows, which take the labels of the column")
        column = DataFrame(index=labels)
        column[key] = unwrap(value)
        _check_stored(column)
        return rows.attach(str(key), column[key])

    def __delitem__(self, key: Any) -> None:
        self.pop(key)

    @captured
    def pop(self, item: Any) -> Any:
        out = _planned(CaptureFrame, "__getitem__")(self, item)
        if not isinstance(out, CaptureSeries) or len(self._columns) == 1:
            raise Unsupported("something that is not one of several columns")
        self._columns = {k: v for k, v in self._columns.items() if k != item}
        self._eager = None
        return out

    @captured
    def insert(self, loc: int, column: Any, value: Any) -> None:
        rows, columns = self._plan()
        if column in columns or not 0 <= loc <= len(columns):
            raise Unsupported("a column that exists, or no place for it")
        self[column] = value
        if self._rows is None:
            order = [name for name in self.columns if name != column]
            order.insert(loc, column)
            eager = self.to_pandas()
            self._become(eager[order])
            return
        names = [name for name in self._columns if name != column]
        names.insert(loc, column)
        self._columns = {name: self._columns[name] for name in names}

    def copy(self, deep: bool = True) -> CaptureFrame:
        out = CaptureFrame(self._session, self._rows, dict(self._columns))
        out._eager = None if self._eager is None else self._eager.copy(deep=False)
        out._columns_name = self._columns_name
        return out

    @captured
    def assign(self, **kwargs: Any) -> Any:
        out = self.copy()
        for name, value in kwargs.items():
            out[name] = value(out) if callable(value) else value
        return out

    @captured
    def drop(self, labels: Any = None, *, axis: Any = 0, columns: Any = None) -> Any:
        if columns is None and axis in (1, "columns"):
            columns, labels = labels, None
        if labels is not None or columns is None:
            raise Unsupported("dropping rows")
        gone = _names(list(columns) if isinstance(columns, Index) else columns)
        rows, mine = self._plan()
        missing = [name for name in gone if name not in mine]
        if missing:
            raise MissingColumn(f"{missing} not found in axis")
        kept = {name: expr for name, expr in mine.items() if name not in gone}
        if not kept:
            raise Unsupported("no column left")
        return CaptureFrame(self._session, rows, kept)

    @captured
    def rename(self, *, columns: Any) -> Any:
        rows, mine = self._plan()
        new = columns if callable(columns) else lambda name: columns.get(name, name)
        names = [new(name) for name in mine]
        if len(set(names)) != len(names) or not all(_is_label(name) for name in names):
            raise Unsupported("labels a plan cannot hold")
        renamed = dict(zip(names, mine.values(), strict=True))
        return CaptureFrame(self._session, rows, renamed)

    @captured
    def __neg__(self) -> Any:
        return self._each("__neg__")

    @captured
    def __invert__(self) -> Any:
        return self._each("__invert__")

    def __abs__(self) -> Any:
        return self.abs()

    def reindex(self, labels: Any = None, **kwargs: Any) -> Any:
        """Other columns are planned. Other rows are not: whether a label is
        there twice takes the index, and with that at hand eager is fast."""
        given = dict(kwargs)
        if labels is not None and given.pop("axis", 0) in (1, "columns"):
            labels, given["columns"] = None, labels
        if labels is None and list(given) == ["columns"]:
            with contextlib.suppress(Unsupported):
                with Naming.of("reindex", self) as naming:
                    return naming.named(self._with_columns(given["columns"]))
        self._direct("DataFrame.reindex")
        eager = self.to_pandas().reindex
        return call_eager(self._session, eager, (labels,), given)

    def _with_columns(self, columns: Any) -> CaptureFrame:
        rows, mine = self._plan()
        names = list(columns)
        if not names or getattr(columns, "name", None) is not None:
            raise Unsupported("no columns, or a name for them")
        if len(set(names)) != len(names) or not all(map(_is_label, names)):
            raise Unsupported("a column taken twice")
        picked = {name: mine.get(name, lit(np.nan)) for name in names}
        return CaptureFrame(self._session, rows, picked)

    @captured
    def ffill(self) -> Any:
        return self._each("ffill")

    @captured
    def bfill(self) -> Any:
        return self._each("bfill")

    @captured
    def query(self, expr: Any) -> Any:
        node = text.parse(expr)
        mask = self._evaluated(node)
        if not isinstance(mask, CaptureSeries) or not self._can_filter(mask):
            raise Unsupported("a text that is not a condition")
        return self._filter(mask)

    @captured
    def eval(self, expr: Any) -> Any:
        name, equals, rest = str(expr).partition("=")
        if equals and name.strip().isidentifier() and rest[:1] != "=":
            value = self._evaluated(text.parse(rest))
            return _planned(CaptureFrame, "assign")(self, **{name.strip(): value})
        out = self._evaluated(text.parse(expr))
        if not isinstance(out, CaptureSeries):
            raise Unsupported("a text that is not about columns")
        return out.rename(None)

    def _evaluated(self, node: ast.expr) -> Any:
        """What an expression of ``query`` gives, all of it planned."""
        rows, columns = self._plan()
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        named = {
            label: _Strict(self._session, label, rows, expr)
            for label, expr in columns.items()
            if label in used
        }
        return text.evaluate(node, named, text.caller())

    def _each(self, method: str, *args: object) -> CaptureFrame:
        """The Series method of that name on every column."""
        rows, columns = self._plan()
        out = {}
        for label, expr in columns.items():
            series = CaptureSeries(self._session, label, rows, expr)
            result = getattr(CaptureSeries, method).__wrapped__(series, *args)
            out[label] = result._plan()[1]
        return CaptureFrame(self._session, rows, out)

    @captured
    def isna(self) -> Any:
        return self._each("isna")

    @captured
    def notna(self) -> Any:
        return self._each("notna")

    isnull = isna
    notnull = notna

    @captured
    def abs(self) -> Any:
        return self._each("abs")

    @captured
    def cumsum(self) -> Any:
        return self._each("cumsum")

    @captured
    def shift(self, periods: int = 1) -> Any:
        return self._each("shift", periods)

    @captured
    def diff(self, periods: int = 1) -> Any:
        return self._each("diff", periods)

    @captured
    def isin(self, values: Any) -> Any:
        if not isinstance(values, (list, tuple, set)):
            raise Unsupported("values that are not a list")
        rows, columns = self._plan()
        out = {}
        for label, expr in columns.items():
            dtype = _dtype(rows, expr)
            series = CaptureSeries(self._session, label, rows, expr)
            fitting = [value for value in values if _may_equal(dtype, value)]
            found = _planned(CaptureSeries, "isin")(series, fitting or [None][:0])
            out[label] = found._plan()[1]
        return CaptureFrame(self._session, rows, out)

    @captured
    def clip(self, lower: Any = None, upper: Any = None) -> Any:
        return self._each("clip", lower, upper)

    @captured
    def apply(
        self,
        func: Any,
        axis: Any = 0,
        raw: bool = False,
        result_type: Any = None,
        args: tuple[Any, ...] = (),
        **kwargs: Any,
    ) -> Any:
        if (
            not callable(func)
            or isinstance(func, np.ufunc)
            or raw is not False
            or result_type is not None
            or {"by_row", "engine", "engine_kwargs"} & kwargs.keys()
        ):
            raise Unsupported("a function by name, or options")
        rows, columns = self._plan()
        if not columns:
            raise Unsupported("a frame without columns")
        if axis in (0, "index"):
            return _Now(lambda: self._each_column(func, args, kwargs))
        dtypes = {
            name: (expr, _dtype(rows, expr).to_pandas_dtype())
            for name, expr in columns.items()
        }
        expr, trouble = rowwise.of_rows(func, dtypes, *args, **kwargs)
        result = CaptureSeries(self._session, None, rows)._with(expr, None)
        if not rows.has_count():
            rows.compute()
        if rows.count() == 0:
            raise Unsupported("a function of no rows")
        _check_rows(rows, trouble)
        return result

    def _each_column(self, func: Any, args: Any, kwargs: Any) -> Any:
        """``func`` of the captured columns, as the caller would call it."""
        rows, columns = self._plan()
        session = self._session
        found = [
            func(CaptureSeries(session, name, rows, expr), *args, **kwargs)
            for name, expr in columns.items()
        ]
        if all(
            type(value) is CaptureSeries
            and value._rows is rows
            and value._expr is not None
            for value in found
        ):
            return CaptureFrame(
                session,
                rows,
                {name: value._expr for name, value in zip(columns, found, strict=True)},
            )
        values = [unwrap(value) for value in found]
        if all(_is_scalar(value) for value in values):
            out = Series(dict(enumerate(values)))
            out.index = Index(list(columns))
            return wrap(session, out, [self])
        # pandas puts them together; it asks for them column by column
        given = iter(values)
        out = self.to_pandas().apply(lambda _: next(given))
        return wrap(session, out, [self])

    @captured
    def where(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=True)

    @captured
    def mask(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=False)

    def _choose(self, cond: Any, other: Any, *, keep: bool) -> CaptureFrame:
        rows, columns = self._plan()
        if callable(cond):
            cond = cond(self)
        if (
            not isinstance(cond, CaptureFrame)
            or cond._rows is not rows
            or list(cond._columns) != list(columns)
        ):
            raise Unsupported("a condition of other rows or columns")
        others: dict[Hashable, Any] = dict.fromkeys(columns, other)
        if isinstance(other, CaptureFrame):
            if other._rows is not rows or list(other._columns) != list(columns):
                raise Unsupported("a frame of other rows or columns")
            others = {label: other[label] for label in columns}
        out = {}
        for label, expr in columns.items():
            series = CaptureSeries(self._session, label, rows, expr)
            chosen = series._choose(cond[label], others[label], keep=keep)
            out[label] = chosen._plan()[1]
        return CaptureFrame(self._session, rows, out)

    @captured
    def replace(self, to_replace: Any, value: Any = no_default) -> Any:
        rows, columns = self._plan()
        tables: dict[Hashable, Any] = {}
        if type(to_replace) is dict and any(
            isinstance(item, dict) for item in to_replace.values()
        ):
            # {column: {old: new}}
            tables = {name: _replacements(d, value) for name, d in to_replace.items()}
        else:
            tables = dict.fromkeys(columns, _replacements(to_replace, value))
        out = dict(columns)
        for label in columns.keys() & tables.keys():
            series = CaptureSeries(self._session, label, rows, columns[label])
            out[label] = series._replaced(tables[label])._plan()[1]
        return CaptureFrame(self._session, rows, out)

    # --- totals ---

    def _totals(
        self, names: list[str], columns: dict[Hashable, Expr]
    ) -> list[list[object]]:
        """For each aggregate, its value in every column, from one query."""
        rows = self._plan()[0]
        funcs = [_QUANTILES.get(name, name) for name in names]
        exprs = [_reduce(rows, e, func) for func in funcs for e in columns.values()]
        self._session._record("run", f"DataFrame.{names[0]}", "result needed")
        values = rows.aggregate(exprs)
        n = len(columns)
        return [values[i * n : (i + 1) * n] for i in range(len(names))]

    def _total(self, name: str, axis: Any, numeric_only: bool) -> Any:
        if axis not in (0, "index"):
            raise Unsupported("totals of rows")
        rows, columns = self._plan()
        dtypes = {label: _dtype(rows, expr) for label, expr in columns.items()}
        if numeric_only:
            columns = {
                label: expr
                for label, expr in columns.items()
                if dtypes[label].is_numeric() or dtypes[label].is_boolean()
            }
        if not columns:
            raise Unsupported("no columns")
        if name in ("count", "nunique"):
            stored = np.dtype("int64")
        else:
            sample = _sample({label: dtypes[label] for label in columns})
            stored = getattr(sample, name)().dtype
            if stored == object:
                raise Unsupported("columns of several types")
        if name in ("std", "var"):
            columns = {
                label: expr.cast(np.dtype("float64"))
                if dtypes[label].to_pandas_dtype() == np.bool_
                else expr
                for label, expr in columns.items()
            }
        (values,) = self._totals([name], columns)
        index = Index([*columns], name=self._columns_name)
        return CaptureSeries(
            self._session, None, eager=Series(values, index=index, dtype=stored)
        )

    @captured
    def agg(self, func: Any) -> Any:
        if isinstance(func, str) and func in _REDUCTIONS:
            return self._total(func, 0, False)
        if type(func) is not list or not all(
            isinstance(name, str) and name in _REDUCTIONS for name in func
        ):
            raise Unsupported("aggregates that are not a list of names")
        return self._summary(func, None)

    aggregate = agg

    def _summary(self, names: list[str], stored: Any) -> CaptureFrame:
        """A row for each aggregate, all of columns of numbers."""
        rows, columns = self._plan()
        if len(set(names)) != len(names) or not names:
            raise Unsupported("an aggregate asked for twice")
        sample = _sample({label: _dtype(rows, e) for label, e in columns.items()})
        types: Any = sample.agg(names).dtypes if stored is None else None
        lines = self._totals(names, columns)
        out = {
            label: Series(
                list(values),
                index=names,
                dtype=stored if types is None else types[label],
            )
            for label, *values in zip(columns, *lines, strict=True)
        }
        return CaptureFrame(self._session, eager=DataFrame(out))

    @captured
    def corr(self, method: str = "pearson", *, numeric_only: bool = False) -> Any:
        """By one product of matrices, where eager goes over each two columns."""
        if method != "pearson":
            raise Unsupported("a correlation of ranks, or by a function")
        rows, columns = self._plan()
        if numeric_only:
            dtypes = {label: _dtype(rows, expr) for label, expr in columns.items()}
            columns = {
                label: expr
                for label, expr in columns.items()
                if dtypes[label].is_numeric() or dtypes[label].is_boolean()
            }
        if not columns:
            raise Unsupported("no columns")
        numbers = {
            label: expr.cast(np.dtype("float64"))
            for label, expr in _numbers_of(rows, columns).items()
        }
        self._session._record("run", "DataFrame.corr", "result needed")
        values = rows.collect(numbers).to_numpy(np.float64, na_value=np.nan)
        labels = Index([*columns], name=self._columns_name)
        out = DataFrame(_correlations(values), index=labels, columns=labels)
        return CaptureFrame(self._session, eager=out)

    @captured
    def describe(self) -> Any:
        rows, columns = self._plan()
        dtypes = {
            label: _dtype(rows, expr).to_pandas_dtype()
            for label, expr in columns.items()
        }
        if any(
            not isinstance(dtype, np.dtype) or dtype.kind in "mMO"
            for dtype in dtypes.values()
            if not isinstance(dtype, (StringDtype, CategoricalDtype))
        ):
            raise Unsupported("columns that are not numbers or text")
        numbers = {
            label: expr
            for label, expr in columns.items()
            if dtypes[label] in (np.int64, np.int32, np.float64)
        }
        kinds = [getattr(dtype, "kind", "O") for dtype in dtypes.values()]
        if not numbers or len(numbers) != sum(kind in "iuf" for kind in kinds):
            raise Unsupported("no numbers, or numbers of other widths")
        frame = CaptureFrame(self._session, rows, numbers)
        return frame._summary(_DESCRIBED, np.dtype("float64"))

    @captured
    def fillna(self, value: Any) -> Any:
        rows, columns = self._plan()
        values = value if isinstance(value, dict) else dict.fromkeys(columns, value)
        out = dict(columns)
        for label in columns.keys() & values.keys():
            series = CaptureSeries(self._session, label, rows, columns[label])
            kind = getattr(series._dtype().numpy_dtype, "kind", "O")
            if series._dtype().nullable or kind not in "biu":
                filled = CaptureSeries.fillna.__wrapped__(series, values[label])  # type: ignore[attr-defined]
                out[label] = filled._plan()[1]
        return CaptureFrame(self._session, rows, out)

    @captured
    def astype(self, dtype: Any) -> Any:
        rows, columns = self._plan()
        dtypes = dtype if isinstance(dtype, dict) else dict.fromkeys(columns, dtype)
        if not dtypes.keys() <= columns.keys():
            raise Unsupported("a key that is not a column")
        out = dict(columns)
        for label, want in dtypes.items():
            series = CaptureSeries(self._session, label, rows, columns[label])
            cast_ = CaptureSeries.astype.__wrapped__(series, want)  # type: ignore[attr-defined]
            out[label] = cast_._plan()[1]
        return CaptureFrame(self._session, rows, out)

    # --- rows ---

    @captured
    def sort_values(
        self,
        by: Any,
        *,
        ascending: Any = True,
        kind: str = "stable",
        ignore_index: bool = False,
    ) -> Any:
        _check_sort_kind(kind)
        by = [self._stored(name) for name in _names(by)]
        if isinstance(ascending, bool):
            descending = [not ascending] * len(by)
        else:
            descending = [not up for up in ascending]
            if len(descending) != len(by):
                raise Unsupported("ascending of another length")
        rows, columns = self._plan()
        out = CaptureFrame(self._session, *rows.sort(columns, by, descending))
        return out.reset_index(drop=True) if ignore_index else out

    @captured
    def head(self, n: int = 5) -> Any:
        if not isinstance(n, int) or n < 0:
            raise Unsupported("a negative count")
        rows, columns = self._plan()
        return CaptureFrame(self._session, *rows.slice(columns, 0, n))

    def _slice(self, start: int, length: int | None) -> Any:
        rows, columns = self._plan()
        return CaptureFrame(self._session, *rows.slice(columns, start, length))

    @captured
    def rename_axis(
        self, mapper: Any = no_default, *, columns: Any = no_default
    ) -> Any:
        if columns is not no_default:
            if mapper is not no_default or not _is_a_name(columns):
                raise Unsupported("names of both axes")
            out = self.copy()
            out._name_columns(columns)
            return out
        rows, columns = self._plan()
        if not _is_label(mapper):
            raise Unsupported("a name that is not a label")
        labelled, index = rows.with_labels()
        if len(index.names) != 1:
            raise Unsupported("an index of several levels")
        index = RowIndex("columns", (mapper,), index.columns)
        return CaptureFrame(
            self._session,
            Rows(
                labelled,
                labelled,
                index,
                groups=rows.groups if rows.index.kind == "columns" else None,
            ),
            dict(columns),
        )

    @captured
    def tail(self, n: int = 5) -> Any:
        if not isinstance(n, int) or n < 0:
            raise Unsupported("a negative count")
        return self._derived(lambda ldf: ldf.tail(n))

    @captured
    def nlargest(self, n: int, columns: Any) -> Any:
        return self._extreme(n, columns, descending=True)

    @captured
    def nsmallest(self, n: int, columns: Any) -> Any:
        return self._extreme(n, columns, descending=False)

    def _extreme(self, n: int, columns: object, *, descending: bool) -> CaptureFrame:
        rows, values = self._plan()
        by = [self._stored(name) for name in _names(columns)]
        if n < 0 or not all(_dtype(rows, col(name)).is_numeric() for name in by):
            raise Unsupported("columns that are not numbers")
        rows, values = rows.sort(values, by, [descending] * len(by))
        return CaptureFrame(self._session, *rows.slice(values, 0, n))

    @captured
    def drop_duplicates(
        self, subset: Any = None, *, keep: Any = "first", ignore_index: bool = False
    ) -> Any:
        _, columns = self._plan()
        names = _names(list(columns) if subset is None else subset)
        if keep == "first":
            on = [self._stored(name) for name in names]
            out = self._derived(lambda ldf: ldf.distinct(*on))
        else:
            out = self._filtered(~self._repeats(names, keep))
        return out.reset_index(drop=True) if ignore_index else out

    @captured
    def duplicated(self, subset: Any = None, keep: Any = "first") -> Any:
        rows, columns = self._plan()
        names = _names(list(columns) if subset is None else subset)
        return CaptureSeries(self._session, None, rows, self._repeats(names, keep))

    def _repeats(self, names: list[Hashable], keep: object) -> Expr:
        """Whether a row's values are those of another row, one that is kept."""
        rows, columns = self._plan()
        if not all(name in columns for name in names):
            raise MissingColumn(names)
        named = {f"key{i}": columns[name] for i, name in enumerate(names)}
        split = _split_missing(rows, named)
        filled = [rows.as_column(name, expr) for name, expr in split.items()]
        keys: list[str | Expr] = [*filled]
        if keep is False:
            repeats = filled[-1].count().over(keys) > 1
        elif keep in ("first", "last"):
            place = rows.as_column("row", filled[-1].row_number())
            kept = place.min() if keep == "first" else place.max()
            repeats = place != kept.over(keys)
        else:
            raise Unsupported("an unknown row to keep")
        return repeats.cast(np.dtype("bool"))

    @captured
    def dropna(self, *, subset: Any = None, ignore_index: bool = False) -> Any:
        _, columns = self._plan()
        names = _names(list(columns) if subset is None else subset)
        if not all(name in columns for name in names):
            raise MissingColumn(names)
        mask = functools.reduce(
            operator.and_, [columns[name].is_not_null() for name in names]
        )
        out = self._filtered(mask)
        return out.reset_index(drop=True) if ignore_index else out

    # --- index ---

    @captured
    def reset_index(self, level: Any = None, *, drop: bool = False) -> Any:
        rows, columns = self._plan()
        levels = _levels(rows, level)
        kept = [i for i in range(rows.n_levels) if i not in levels]
        # the labels of groups are their keys, which stay among the columns
        groups = rows.groups if rows.index.kind == "columns" and not kept else None
        if drop and not kept:
            return CaptureFrame(
                self._session, Rows.unlabelled(rows.plain, rows.groups), dict(columns)
            )
        labelled, index = rows.with_labels()
        labels: dict[Hashable, Expr] = {}
        for i in [] if drop else levels:
            name, stored = index.names[i], index.columns[i]
            if name is None:
                name = "index" if len(index.names) == 1 else f"level_{i}"
                if name in columns:
                    name = "level_0"
            if name in labels or name in columns:
                raise Unsupported("an index name that is taken")
            if not _is_label(name):
                raise Unsupported("an index name that is not a label")
            labels[name] = col(stored)
        if not kept:
            out = Rows.unlabelled(labelled, groups)
        else:
            names, stored_as = zip(
                *((index.names[i], index.columns[i]) for i in kept), strict=True
            )
            out = Rows(labelled, labelled, RowIndex("columns", names, stored_as))
        return CaptureFrame(self._session, out, {**labels, **columns})

    @captured
    def droplevel(self, level: Any) -> Any:
        if len(_levels(self._plan()[0], level)) == self._plan()[0].n_levels:
            raise Unsupported("no level left")
        return self.reset_index(level, drop=True)

    @captured
    def rolling(self, window: Any, min_periods: Any = None, **kwargs: Any) -> Any:
        return CaptureRolling(self, Window.of(window, min_periods, **kwargs))

    @captured
    def join(self, other: Any, on: Any = None, how: JoinHow = "left") -> Any:
        if isinstance(other, Series):
            other = CaptureSeries(self._session, other.name, eager=other)
        elif isinstance(other, DataFrame):
            other = CaptureFrame(self._session, eager=other)
        if isinstance(other, CaptureSeries):
            other = other.to_frame()
        if not isinstance(other, CaptureFrame):
            raise Unsupported("several frames")
        if how != "left" and (how != "inner" or on is None):
            raise Unsupported(f"how={how!r}")
        rows, columns = self._plan()
        right, added = other._plan()
        if columns.keys() & added.keys():
            raise Unsupported("a column of both frames")
        labelled, index = right.with_labels()
        if len(index.columns) != 1:
            raise Unsupported("several levels")
        if on is None:
            if len(rows._labels_index().columns) != 1:
                raise Unsupported("several levels")
            left_plan, left_index = rows.with_labels()
            key: Expr = col(left_index.columns[0])
            left_type = left_plan.schema[left_index.columns[0]]
        elif _is_label(on) and on in columns:
            key = columns[on]
            left_type = _dtype(rows, key)
        else:
            raise Unsupported("a key that is not a column")
        (stored,) = index.columns
        if left_type.to_pandas_dtype() != labelled.schema[stored].to_pandas_dtype():
            raise Unsupported("keys of two types")
        taken = {*rows.plain.columns, *stored_names(columns).values()}
        free = (
            name
            for name in (f"joined {i}" for i in itertools.count())
            if name not in taken
        )
        left_key, right_key = next(free), next(free)
        names = dict(zip(added, free, strict=False))
        table = right._with_flags(labelled, added.values()).select(
            col(stored).alias(right_key),
            *(as_output(expr, names[label]) for label, expr in added.items()),
        )

        def join(ldf: LazyDataFrame) -> LazyDataFrame:
            return ldf.with_columns(key.alias(left_key)).join(
                table, left_on=left_key, right_on=right_key, how=how
            )

        return CaptureFrame(
            self._session,
            *rows.derive(
                {**columns, **{label: col(name) for label, name in names.items()}},
                join,
                by_label=on is None,
            ),
        )

    @captured
    def set_index(self, keys: Any, *, drop: bool = True, append: bool = False) -> Any:
        rows, columns = self._plan()
        names = _names(keys)
        left = {
            name: expr
            for name, expr in columns.items()
            if not drop or name not in names
        }
        if not left or len(set(names)) != len(names):
            raise Unsupported("no column left")
        if any(name not in columns for name in names):
            raise MissingColumn(f"{names} are in the columns")
        levels = [columns[name] for name in names]
        if append:
            labelled, before = rows.with_labels()
            rows = Rows(labelled, labelled, before)
            levels = [*map(col, before.columns), *levels]
            names = [*before.names, *names]
        index = RowIndex.of(names)
        labels = [
            expr.alias(stored)
            for expr, stored in zip(levels, index.columns, strict=True)
        ]
        names_left = stored_names(left)
        exprs = [as_output(expr, names_left[label]) for label, expr in left.items()]
        out = rows.reading([*labels, *exprs]).select(*labels, *exprs)
        return CaptureFrame(
            self._session,
            Rows(out, out, index),
            {label: col(name) for label, name in names_left.items()},
        )

    @captured
    def sort_index(self, *, ascending: bool = True, kind: str = "stable") -> Any:
        _check_sort_kind(kind)
        rows, _ = self._plan()
        if not isinstance(ascending, bool):
            raise Unsupported("ascending per level")
        if rows.index.kind == "range" and ascending:
            return self.copy()
        by = rows.with_labels()[1].columns
        return self._derived(
            lambda ldf: ldf.sort(*by, descending=not ascending), by_label=True
        )

    # --- several rows to one, or two frames to one ---

    @captured
    def groupby(
        self,
        by: Any = None,
        *,
        as_index: bool = True,
        sort: bool = True,
        dropna: bool = True,
        observed: bool = True,
        level: Any = None,
        group_keys: bool = True,
    ) -> Any:
        # group_keys says how eager labels what a function gives for a whole
        # group; the functions planned here give a value for one
        rows, columns = self._plan()
        if isinstance(by, Grouper):
            if not (as_index and sort and dropna) or level is not None:
                raise Unsupported("arguments beside a Grouper")
            return bins.grouped_by_time(self, by)
        given = by
        planned = None
        if level is None and (outside := self._keys_from_outside(by)) is not None:
            planned, by = outside
            rows, columns = planned
        index = dict(zip(rows.index.names, rows.index.columns, strict=False))
        keys: dict[Hashable, Expr] = {}
        excluded: set[Hashable] = set()
        if level is not None:
            if by is not None or rows.index.kind == "range":
                raise Unsupported("level and by, or a level of a default index")
            levels = level if isinstance(level, list) else [level]
            by = [
                rows.index.names[item] if isinstance(item, int) else item
                for item in levels
            ]
            columns = {}
        for item in by if isinstance(by, list) else [by]:
            if isinstance(item, CaptureSeries):
                if item._rows is not rows or item._expr is None:
                    raise Unsupported("a key from other rows")
                name, expr = item.name, item._expr
                if columns.get(name) is expr:
                    excluded.add(name)
            elif isinstance(item, Grouper):
                bins.check_grouper(item)
                name = item.key
                if name not in columns:
                    raise Unsupported("a Grouper of the index")
                expr = bins.bin_of(
                    columns[name], _dtype(rows, columns[name]), item.freq
                )
                excluded.add(name)
            else:
                name = item
                if not isinstance(name, Hashable) or name is None:
                    raise Unsupported("a key that is not a label")
                if name in columns:
                    expr = columns[name]
                    excluded.add(name)
                elif name in index and rows.index.names.count(name) == 1:
                    expr = col(index[name])
                else:
                    raise Unsupported("a key that is not a column")
            if not (_is_label(name) or name is None) or name in keys:
                raise Unsupported("a key without a name of its own")
            stored = _dtype(rows, expr).to_pandas_dtype()
            if (
                isinstance(stored, CategoricalDtype)
                and stored.categories.dtype == object
            ):
                raise Unsupported("categories of several types")
            if name is None and not as_index:
                raise Unsupported("a column of keys without a name")
            keys[name] = expr
        if not keys:
            raise Unsupported("no keys")
        return CaptureGroupBy(
            self,
            {
                "by": given,
                "level": level,
                "observed": observed,
                "group_keys": group_keys,
            },
            keys,
            None,
            as_index=as_index,
            sort=sort,
            dropna=dropna,
            excluded=excluded,
            planned=planned,
        )

    @captured
    def resample(self, rule: Any, *, on: Any = None, **kwargs: Any) -> Any:
        return bins.resample(self, self, rule, {"on": on, **kwargs})

    def _keys_from_outside(
        self, by: Any
    ) -> tuple[tuple[Rows, dict[Hashable, Expr]], list[Any]] | None:
        """Keys that are not columns, stored beside the frame's own columns.

        Arrays, a Series, and functions and dicts of the labels, as eager reads
        them. Gives the new plan and ``by`` in terms of it, or None if every
        key is a label or a captured column of these rows.
        """
        items = by if isinstance(by, list) else [by]
        if isinstance(by, list) and self._is_one_array(by):
            items = [np.asarray(by)]
        if not any(_is_outside_key(item) for item in items):
            return None
        rows, columns = self._plan()
        df = self.to_pandas()
        taken = set(columns)
        added: dict[str, Series] = {}
        keys: list[Any] = []
        for item in items:
            if _is_label(item):
                keys.append(item)
                continue
            if _is_column_of(item, df, columns):
                keys.append(item.name)
                continue
            stored = next(
                name
                for name in (f"key {i}" for i in itertools.count())
                if name not in taken
            )
            taken.add(stored)
            name, added[stored] = _key_values(unwrap(item), df)
            keys.append((name, stored))
        new = CaptureFrame(self._session, eager=df.assign(**added))
        rows, exprs = new._plan()
        keys = [
            CaptureSeries(self._session, key[0], rows, exprs[key[1]])
            if isinstance(key, tuple)
            else key
            for key in keys
        ]
        return (rows, {name: exprs[name] for name in columns}), keys

    def _is_one_array(self, by: list[Any]) -> bool:
        """Whether eager takes the list for the keys of the rows, not for columns."""
        rows, columns = self._plan()
        # the number of rows last: it may take a query
        return (
            all(_is_scalar(item) for item in by)
            and not all(item in columns or item in rows.index.names for item in by)
            and len(by) == len(self)
        )

    @captured
    def pivot_table(
        self,
        values: Any = None,
        index: Any = None,
        columns: Any = None,
        aggfunc: Any = "mean",
        fill_value: Any = None,
        sort: bool = True,
        observed: bool = True,
        dropna: bool = True,
    ) -> Any:
        """One plan for the cells; eager pandas lays them out."""
        rows, mine = self._plan()
        keys = [*_labels_of(index), *_labels_of(columns)]
        if not isinstance(aggfunc, str) or aggfunc not in _AGGREGATES:
            raise Unsupported("an aggregate that is not a name")
        if sort is not True or dropna is not True:
            raise Unsupported("arguments")
        if not keys or len(set(keys)) != len(keys) or not {*keys} <= {*mine}:
            raise Unsupported("keys that are not columns")
        if any(
            isinstance(_dtype(rows, mine[key]).to_pandas_dtype(), CategoricalDtype)
            for key in keys
        ):
            raise Unsupported("a categorical key")
        names = [name for name in mine if name not in keys]
        if values is not None:
            names = _labels_of(values)
        if not names or {*names} & {*keys} or not {*names} <= {*mine}:
            raise Unsupported("values that are not columns")
        grouped = _planned(CaptureFrame, "groupby")(self, keys, as_index=False)
        cells = grouped[names]._run(aggfunc, aggfunc)
        # each cell has one row now, which is what is ``first`` in it
        return _Now(
            lambda: wrap(
                self._session,
                cells.to_pandas().pivot_table(
                    values, index, columns, "first", fill_value, observed=observed
                ),
            )
        )

    @captured
    def merge(
        self,
        right: Any,
        how: JoinHow = "inner",
        on: Any = None,
        left_on: Any = None,
        right_on: Any = None,
        *,
        suffixes: Any = ("_x", "_y"),
    ) -> Any:
        if isinstance(right, DataFrame):
            right = CaptureFrame(self._session, eager=right)
        if not isinstance(right, CaptureFrame) or how not in (
            *("inner", "left", "right", "outer"),
        ):
            raise Unsupported(f"how={how!r}")
        if not all(isinstance(suffix, str) for suffix in suffixes):
            raise Unsupported("suffixes")
        if on is None and left_on is None and right_on is None:
            on = [name for name in self.columns if name in right.columns]
        keys = (
            {"on": _names(on)}
            if on is not None
            else {"left_on": _names(left_on), "right_on": _names(right_on)}
        )
        if keys.get("left_on") == keys.get("right_on") and on is None:
            keys = {"on": keys["left_on"]}
        elif on is None and any(
            a == b for a, b in zip(keys["left_on"], keys["right_on"], strict=True)
        ):
            raise Unsupported("some keys of one name and some of two")
        frames = []
        for frame in (self, right):
            rows, columns = frame._plan()
            names = stored_names(columns)
            if any(name != label for label, name in names.items()):
                raise Unsupported("column labels that are not strings")
            exprs = [as_output(expr, names[label]) for label, expr in columns.items()]
            frames.append(rows.reading(exprs).select(*exprs))
        if not all(
            name in frame.columns
            for frame, side in zip(frames, ("left_on", "right_on"), strict=True)
            for name in keys.get("on") or keys[side]
        ):
            raise Unsupported("a key that is not a column")
        for a, b in zip(
            keys.get("on") or keys["left_on"],
            keys.get("on") or keys["right_on"],
            strict=True,
        ):
            types = [
                f.schema[cast("str", n)].to_pandas_dtype()
                for f, n in zip(frames, (a, b), strict=True)
            ]
            if types[0] != types[1]:
                raise Unsupported("keys of two types")
        out = frames[0].join(
            frames[1], how=how, suffix=tuple(suffixes), **cast("dict[str, Any]", keys)
        )
        return CaptureFrame(
            self._session,
            Rows.unlabelled(out),
            {name: col(name) for name in out.columns},
        )


def _frame_operator(name: str) -> Callable[..., Any]:
    def method(self: CaptureFrame, other: Any) -> Any:
        rows, columns = self._plan()
        if isinstance(other, CaptureFrame):
            if other._rows is not rows or list(other._columns) != list(columns):
                raise Unsupported("a frame of other rows or columns")
            others = list(other._columns.values())
        elif isinstance(other, (CaptureSeries, Series)):
            values = unwrap(other)
            if values.dtype != np.float64 or list(values.index) != list(columns):
                raise Unsupported("a Series that has not a number for each column")
            # the mean of no rows is not a number, which is a value here
            others = [lit(value) for value in values.tolist()]
            columns = _numbers_of(rows, columns)
        else:
            dtypes = [_dtype(rows, expr) for expr in columns.values()]
            # int columns take any number: they give floats where eager does
            if not all(
                dtype.is_numeric() and _is_scalar(other) and is_number(other)
                for dtype in dtypes
            ):
                raise Unsupported("columns or a value that are not numbers")
            others = [_literal(other)] * len(columns)
        out = {}
        for (label, expr), rhs in zip(columns.items(), others, strict=True):
            left = CaptureSeries(self._session, label, rows, expr)
            right = CaptureSeries(self._session, label, rows, rhs)
            out[label] = _apply(name, left, right)
        return CaptureFrame(self._session, rows, out)

    method.__name__ = name
    return captured(method)


def _labels_of(value: Any) -> list[Hashable]:
    """The labels that an argument of ``pivot_table`` names."""
    if value is None:
        return []
    labels = value if type(value) is list else [value]
    if not all(_is_label(label) for label in labels):
        raise Unsupported("something that is not a label")
    return labels


def _numbers_of(rows: Rows, columns: dict[Hashable, Expr]) -> dict[Hashable, Expr]:
    """``columns`` as numbers, with true and false as 1 and 0."""
    out = {}
    for label, expr in columns.items():
        dtype = _dtype(rows, expr)
        if dtype.to_pandas_dtype() == np.bool_:
            expr = expr.cast(np.dtype("float64"))
        elif not dtype.is_numeric():
            raise Unsupported("a column that is not numbers")
        out[label] = expr
    return out


def _correlations(values: np.ndarray) -> np.ndarray:
    """What eager gives for columns without a missing value."""
    if len(values) == 0:
        raise Unsupported("no rows")
    with np.errstate(all="ignore"):
        # a column of one value has no correlation, whatever its mean rounds to
        one_value = values.max(axis=0) == values.min(axis=0)
        around = values - values.mean(axis=0)
        products = around.T @ around
        size = np.sqrt(np.diag(products))
        spread = size / np.sqrt(len(values))
        exact = spread > 1e-6 * np.abs(values).max(axis=0)
        size[one_value] = np.nan
        out = products / size / size[:, None]
    # missing or infinite values, squares too small or large for a float, or
    # values so close that the rounded mean matters
    exact &= size > 1e-100
    if not (np.isfinite(products).all() and exact[~one_value].all()):
        raise Unsupported("values that are missing, or very small, large or close")
    return np.clip(out, -1.0, 1.0)


def _apply(name: str, left: CaptureSeries, right: CaptureSeries) -> Expr:
    result = getattr(CaptureSeries, name).__wrapped__(left, right)
    return result._plan()[1]


_REDUCTIONS = {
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
_AGGREGATES = _REDUCTIONS | _GROUPED_ONLY
# what they give for no rows at all, where that is not a missing value
_WITHOUT_ROWS = {
    "sum": 0,
    "prod": 1,
    "count": 0,
    "nunique": 0,
    "any": False,
    "all": True,
}
# those whose group-by form takes no ``numeric_only``
_ANY_TYPE = {"count", "nunique", "any", "all"}
_NUMBERS_ONLY = {"std", "var", "median", "prod"}
_NUMBERS_OR_BOOLEANS = {"sum", "mean", "any", "all"}


def _check_rows(rows: Rows, trouble: Expr | None) -> None:
    """Leave it to eager pandas if ``trouble`` holds for a row."""
    if trouble is not None and _any_row(rows, trouble):
        raise Unsupported("a row for which Python's answer is another one")


def _any_row(rows: Rows, test: Expr) -> bool:
    """Whether ``test`` holds for a row, which has to be known at once."""
    if not rows.has_value(test.any()):
        rows.compute()  # this and what comes next both read them
    return bool(rows.aggregate([test.any()])[0])


def _total(rows: Rows, reduced: Expr | None) -> Any:
    """One value over ``rows`` (None: how many there are).

    Totals of the same rows that the calling code asks for next are computed
    in the same query (see ``ahead``).
    """
    known = rows.has_count() if reduced is None else rows.has_value(reduced)
    if not known:
        exprs, count = [] if reduced is None else [reduced], reduced is None
        for value, func in ahead.totals(_LOOKED_FOR, _read_ahead):
            if value._rows is not rows:
                continue
            if func == "len":
                count = True
            elif isinstance(value, CaptureSeries):
                try:
                    exprs.append(_reduce(rows, value._plan()[1], func))
                except Unsupported:
                    continue
        if len(exprs) + count > 1:
            try:
                rows.aggregate(exprs, with_count=count)
            except Exception:
                pass  # the one asked for alone, or its own error
    return rows.count() if reduced is None else rows.aggregate([reduced])[0]


_LOOKED_FOR = frozenset(_REDUCTIONS)


def _read_ahead(node: ast.expr, lookup: Callable[[str], Any]) -> Any:
    """The captured frame or column that an expression would give.

    None for whatever is not made of columns, numbers and operators. Nothing
    here runs a query, calls the user's code or records a fallback.
    """
    if isinstance(node, ast.Name):
        value = lookup(node.id)
        return value if isinstance(value, (CaptureFrame, CaptureSeries)) else None
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        frame = _read_ahead(node.value, lookup)
        if isinstance(node, ast.Attribute):
            label: object = node.attr
            if hasattr(CaptureFrame, node.attr):
                return None
        else:
            label = getattr(node.slice, "value", None)
        if not isinstance(frame, CaptureFrame) or not _is_label(label):
            return None
        if frame._rows is None or label not in frame._columns:
            return None
        return CaptureSeries(frame._session, label, frame._rows, frame._columns[label])
    if isinstance(node, ast.BinOp):
        left, op, right = node.left, node.op, node.right
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = node.left, node.comparators[0]
        op = node.ops[0]  # type: ignore[assignment]
    else:
        return None
    name = ahead.OPERATORS.get(type(op))
    if name is None:
        return None
    sides = [_operand_ahead(side, lookup) for side in (left, right)]
    if any(side is None for side in sides):
        return None
    if not isinstance(sides[0], CaptureSeries):
        if isinstance(node, ast.Compare):
            return None
        name, sides = f"r{name}", sides[::-1]
    if not isinstance(sides[0], CaptureSeries):
        return None
    try:
        return _planned(CaptureSeries, f"__{name}__")(*sides)
    except Exception:
        return None


def _operand_ahead(node: ast.expr, lookup: Callable[[str], Any]) -> Any:
    number = ahead.constant(node)
    if number is not None:
        return number
    if isinstance(node, ast.Name) and ahead.is_number(value := lookup(node.id)):
        return value
    value = _read_ahead(node, lookup)
    return value if isinstance(value, CaptureSeries) else None


_WINDOWED = {"sum", "mean", "min", "max", "count", "std", "var"}


def _reduce(rows: Rows, expr: Expr, func: object) -> Expr:
    """``expr`` reduced by the pandas aggregate called ``func``.

    A float is that quantile.
    """
    if not isinstance(func, float) and (
        not isinstance(func, str) or func not in _AGGREGATES
    ):
        raise Unsupported(f"aggregate {func!r}")
    dtype = _dtype(rows, expr)
    if (
        (func in _NUMBERS_ONLY or isinstance(func, float)) and not dtype.is_numeric()
    ) or (
        func in _NUMBERS_OR_BOOLEANS and not (dtype.is_numeric() or dtype.is_boolean())
    ):
        raise Unsupported(f"{func} of a column that is not a number")
    if isinstance(dtype.to_pandas_dtype(), CategoricalDtype):
        raise Unsupported("an aggregate of a categorical")
    return _aggregated(expr, func)


def _aggregated(expr: Expr, func: str | float) -> Expr:
    if isinstance(func, float):
        return expr.quantile(func)
    return getattr(expr, _AGGREGATES[func])()


def _quantile(q: object, interpolation: object) -> float:
    if not isinstance(q, (int, float)) or not 0 <= q <= 1 or interpolation != "linear":
        raise Unsupported("several quantiles, or not between two values")
    return float(q)


def _refuse_objects(dtype: LazyDtype) -> None:
    if dtype.to_pandas_dtype() == object:
        raise Unsupported("a column of objects")


def _refuse_unranked(dtype: LazyDtype) -> None:
    if not (dtype.is_numeric() or dtype.is_datetime()):
        raise Unsupported("a rank of values that are not numbers or times")


def _over(expr: Expr, keys: list[str | Expr]) -> Expr:
    """``expr`` within the rows of equal ``keys``, or over all rows."""
    return expr.over(keys) if keys else expr


def _ranks(
    value: Expr,
    keys: list[str | Expr],
    method: object,
    ascending: object,
    na_option: object,
    pct: object,
) -> Expr:
    """``Series.rank`` of ``value`` within the rows of equal ``keys``."""
    if (
        method not in ("average", "min", "max", "dense")
        or na_option != "keep"
        or not isinstance(ascending, bool)
        or not isinstance(pct, bool)
    ):
        raise Unsupported("a rank by order of appearance, or of missing values")
    rank = _over(value.rank(str(method), descending=not ascending), keys)
    if not pct:
        return rank
    return rank / _over(rank.max() if method == "dense" else value.count(), keys)


class CaptureSeries(_Proxy):
    """Stands in for a Series: an expression over ``Rows``, or a Series."""

    _kind = "Series"
    # the rows that eager pandas made this of, one value for each
    _made_of: Rows | None = None
    _is_new_text = False  # an expression that makes text, not a column yet
    _own_rows = False  # made for this Series, which came without a plan
    # For rows sorted by group: the levels before the labels of the rows they
    # were, those rows, and the values as a column of them.
    _home: tuple[int, Rows, Callable[[], Expr]] | None = None
    pipe = _pipe

    def __init__(
        self,
        session: Capture,
        name: Hashable,
        rows: Rows | None = None,
        expr: Expr | None = None,
        eager: Series | None = None,
    ) -> None:
        self._session = session
        self._lent = {}
        self.name = name
        self._rows = rows
        self._expr = expr
        self._eager = None if eager is None else eager.copy(deep=False)

    @property
    def _rows(self) -> Rows | None:
        if self._made_of is not None:
            # now that something reads it, a column of those rows
            rows, self._made_of = self._made_of, None
            values = self._eager
            with contextlib.suppress(Unsupported):
                _check_stored(values.to_frame("value"))
                self._expr = rows.attach("value", values)
                self._rows = rows
        return self._held

    @_rows.setter
    def _rows(self, rows: Rows | None) -> None:
        self._made_of = None
        self._held = rows
        if rows is not None:
            rows.held_by(self)

    def _expressions(self) -> Iterable[Expr]:
        return () if self._expr is None else (self._expr,)

    def _ready(self) -> builtins.str:
        """Get the values; the kind of event it is to go on from them."""
        self._compute_rows()
        return "run" if self._eager is None else "direct"

    def _parsed(self, what: builtins.str, read: Callable[[Series], Any]) -> Any:
        """What ``read`` makes of the values, beside them; None if it cannot."""
        kind = self._ready()
        out = read(self.to_pandas())
        if out is not None:
            self._session._record(kind, what, "text that may not be readable")
            return wrap(self._session, out, [self])
        return None

    def _plan(self) -> tuple[Rows, Expr]:
        """The values as an expression over rows; starts a plan if it has none."""
        if self._is_new_text and self._rows is not None and self._expr is not None:
            # a column of the plan, which can be kept
            self._expr = self._rows.as_column("text", self._expr)
            self._is_new_text = False
        self._settle()
        if self._rows is None or self._expr is None:
            series = self._eager
            assert series is not None
            if series.attrs or not series.flags.allows_duplicate_labels:
                raise Unsupported("attrs or flags")
            if type(series) is not Series:
                raise Unsupported("a subclass of Series")
            df = series.to_frame("value")
            _check_stored(df)
            self._rows, columns = Rows.of_frame(df)
            self._own_rows = True
            self._expr = columns["value"]
        return self._rows, self._expr

    def _dtype(self) -> LazyDtype:
        return _dtype(*self._plan())

    def _become(self, eager: Series) -> None:
        self._lent = {}
        self._rows, self._expr, self._eager = None, None, eager
        self.name = eager.name

    def _with(self, expr: Expr, name: Hashable) -> CaptureSeries:
        out = CaptureSeries(self._session, name, self._rows, expr)
        out._dtype()  # an expression the plan refuses fails here
        return out

    # --- results ---

    @_timed
    def to_pandas(self) -> Series:
        """The Series this stands for."""
        self._settle()
        if self._eager is None:
            rows, expr = self._plan()
            self._session._record("run", "Series", "result needed")
            self._eager = rows.collect({"value": expr})["value"]
        return self._eager.rename(self.name)

    @_timed
    def __len__(self) -> int:
        if self._eager is not None:
            return len(self._eager)
        rows, _ = self._plan()
        if rows._count is None:
            self._session._record("run", "len", "result needed")
        return _total(rows, None)

    @property
    def shape(self) -> tuple[int]:
        return (len(self),)

    @property
    def size(self) -> int:
        return len(self)

    @property
    def empty(self) -> bool:
        return len(self) == 0

    @property
    def ndim(self) -> int:
        return 1

    @property
    def dtype(self) -> Any:
        if self._eager is not None:
            return self._eager.dtype
        return self._dtype().to_pandas_dtype()

    def __iter__(self) -> Iterator[object]:
        return iter(self.to_pandas())

    def __contains__(self, key: object) -> bool:
        return key in self.to_pandas()

    def __getattr__(self, name: builtins.str) -> Any:
        if not name.startswith("_") and not hasattr(Series, name):
            if name in self.index:  # ``s.label``
                return self[name]
        return super().__getattr__(name)

    def __setattr__(self, name: builtins.str, value: Any) -> None:
        if not name.startswith("_") and name not in ("name", "index"):
            eager = self.to_pandas()
            setattr(eager, name, unwrap(value))
            self._become(eager)
            return
        object.__setattr__(self, name, value)

    def __bool__(self) -> bool:
        raise ValueError(
            "The truth value of a Series is ambiguous. "
            "Use a.empty, a.bool(), a.item(), a.any() or a.all()."
        )

    # --- element by element ---

    def _beside(self, other: CaptureSeries) -> tuple[CaptureSeries, CaptureSeries]:
        """Both as columns of the same rows, if they have the same labels."""
        if self._is_alone() and not other._is_alone():
            theirs, mine = other._beside(self)
            return mine, theirs
        rows, _ = self._plan()
        self._compute_rows()
        values = other.to_pandas()
        if not values.index.equals(rows.labels()):
            raise Unsupported("a Series with other labels")
        _check_stored(values.to_frame("value"))
        added = rows.attach("beside", values)
        return self, CaptureSeries(self._session, other.name, rows, added)

    def _is_alone(self) -> bool:
        """Whether the values are ready and not a column of some frame."""
        return self._eager is not None and (self._rows is None or self._own_rows)

    def _compute_rows(self) -> None:
        if self._eager is None and self._rows is not None:
            self._rows.compute()

    def _operand(self, other: object) -> tuple[Expr, Hashable]:
        rows, _ = self._plan()
        if isinstance(other, CaptureSeries):
            if other._rows is not rows or other._expr is None:
                raise Unsupported("a Series of other rows")
            return other._expr, self.name if other.name == self.name else None
        return _literal(other), self.name

    @captured
    def __getitem__(self, key: Any) -> Any:
        rows, expr = self._plan()
        if type(key) is slice and (rows.index.kind == "range" or key == slice(None)):
            return self._through("__getitem__", key)
        if (isinstance(key, CaptureSeries) and key._rows is not rows) or (
            isinstance(key, np.ndarray) and key.dtype == bool
        ):
            frame = CaptureFrame(self._session, rows, {"value": expr})
            if self._eager is not None:
                frame._eager = self._eager.to_frame("value")
            out = _only(frame._filter_outside(key))
            return CaptureSeries(self._session, self.name, *out)
        if not isinstance(key, CaptureSeries):
            return _Now(lambda: _Indexer(self, "[]")._read(key))
        if not key._dtype().is_boolean():
            raise Unsupported("a key that is not a mask")
        # under its own name, by which the optimizer finds it (see ``isin``)
        name = expr._ir.name if isinstance(expr._ir, FieldRef) else "value"
        frame = CaptureFrame(self._session, rows, {name: expr})._filter(key)
        return CaptureSeries(self._session, self.name, *_only(frame))

    @_timed
    def __setitem__(self, key: Any, value: Any) -> None:
        self._direct("Series[] =")
        eager = self.to_pandas()
        eager[unwrap(key)] = unwrap(value)
        self._become(eager)

    def copy(self, deep: bool = True) -> CaptureSeries:
        return CaptureSeries(
            self._session, self.name, self._rows, self._expr, self._eager
        )

    @captured
    def __invert__(self) -> Any:
        if not self._dtype().is_boolean():
            raise Unsupported("~ of a column that is not boolean")
        return self._with(~self._plan()[1], self.name)

    def __abs__(self) -> Any:
        return self.abs()

    @captured
    def __neg__(self) -> Any:
        if not self._dtype().is_numeric():
            raise Unsupported("- of a column that is not a number")
        return self._with(-self._plan()[1], self.name)

    @captured
    def abs(self) -> Any:
        return self._with(abs(self._plan()[1]), self.name)

    @captured
    def isna(self) -> Any:
        return self._with(self._plan()[1].is_null(), self.name)

    @captured
    def notna(self) -> Any:
        return self._with(self._plan()[1].is_not_null(), self.name)

    isnull = isna
    notnull = notna

    @captured
    def isin(self, values: Any) -> Any:
        if isinstance(values, (CaptureSeries, Series, Index, np.ndarray)):
            return self._is_among(values)
        items = list(values) if isinstance(values, (list, tuple, set)) else None
        if items is None or not all(_fits(self._dtype(), item) for item in items):
            raise Unsupported("values that are not a list of the column's type")
        return self._with(self._plan()[1].isin(items), self.name)

    def _is_among(self, values: Any) -> CaptureSeries:
        """Membership in the values of another column or array."""
        rows, expr = self._plan()
        if not isinstance(values, CaptureSeries) or values._rows is None:
            if getattr(values, "ndim", 1) != 1:
                raise Unsupported("values that are not one column")
            column = Series(unwrap(values)).to_frame("value").reset_index(drop=True)
            values = CaptureFrame(self._session, eager=column)["value"]
            listed = self._is_listed(column["value"])
            if listed is not None:
                return listed
        source, value = values._plan()
        dtypes = self._dtype(), values._dtype()
        if dtypes[0].to_pandas_dtype() != dtypes[1].to_pandas_dtype():
            raise Unsupported("values of another type")
        masked = isinstance(dtypes[0].to_pandas_dtype(), BaseMaskedDtype)
        if not masked and all(_may_miss(dtype) for dtype in dtypes):
            # They match each other in eager, except in masked columns, and in
            # no join. Whether there are any takes a query.
            self._session._record("run", "Series.isin", "missing values among them?")
            if source.aggregate([value.is_null().any()])[0]:
                raise Unsupported("missing values among the values")
        name = value._ir.name if isinstance(value._ir, FieldRef) else "value"
        plan = source.reading([value]).select(as_output(value, name))
        if _may_miss(dtypes[1]):
            # a left join, unlike a semi join, pairs missing keys
            plan = plan.filter(col(name).is_not_null())
        test = rows.member(expr, plan)
        return self._with(test.cast("boolean") if masked else test, self.name)

    def _is_listed(self, values: Series) -> CaptureSeries | None:
        """Membership in values that are ready, if they are few enough to list."""
        dtype = self._dtype()
        if (
            len(values) > _MAX_LISTED
            or values.dtype != dtype.to_pandas_dtype()
            or not (dtype.is_string() or values.dtype == np.int64)
            or not all(_fits(dtype, value) for value in values.tolist())
        ):
            return None
        return self._with(self._plan()[1].isin(values.tolist()), self.name)

    def reindex(self, *args: Any, **kwargs: Any) -> Any:
        self._direct("Series.reindex")  # see CaptureFrame.reindex
        return call_eager(self._session, self.to_pandas().reindex, args, kwargs)

    @captured
    def ffill(self) -> Any:
        return self._with(self._plan()[1].ffill(), self.name)

    @captured
    def bfill(self) -> Any:
        return self._with(self._plan()[1].bfill(), self.name)

    @captured
    def replace(self, to_replace: Any, value: Any = no_default) -> Any:
        return self._replaced(_replacements(to_replace, value))

    def _replaced(self, table: list[tuple[object, object]]) -> CaptureSeries:
        """Each old value of ``table`` as its new one, all at once."""
        rows, expr = self._plan()
        dtype = _dtype(rows, expr)
        stored = dtype.to_pandas_dtype()
        if not (dtype.is_numeric() or dtype.is_string()) or (stored == object):
            if dtype.is_boolean() or dtype.is_datetime():
                if all(isinstance(old, str) for old, _ in table):
                    return self  # nothing there to replace
            raise Unsupported("a column that is not numbers or text")
        chosen: Any = None
        for old, new in table:
            missing = _is_missing(old)
            if not missing and not _may_equal(dtype, old):
                continue
            if _is_missing(new):
                # None or NA can make a column of objects, and NaN is a number of
                # its own in some Arrow and masked columns
                if (
                    not isinstance(new, float)
                    or not (stored == "str" or getattr(stored, "kind", "") == "f")
                    or not isinstance(stored, (np.dtype, StringDtype))
                ):
                    raise Unsupported("a missing value of another type")
                then = _missing(stored)
            elif _fits(dtype, new):
                then = lit(new)
            else:
                raise Unsupported("a replacement of another type")
            test = expr.is_null() if missing else expr == lit(old)
            chosen = (when if chosen is None else chosen.when)(test).then(then)
        if chosen is None:
            return self
        return self._with(chosen.otherwise(expr).cast(stored), self.name)

    @captured
    def agg(self, func: Any) -> Any:
        if isinstance(func, str) and func in _REDUCTIONS:
            return self._value(func)
        return self._summed_up("agg", func)

    aggregate = agg

    @captured
    def describe(self) -> Any:
        return self._summed_up("describe")

    def _summed_up(self, method: builtins.str, *args: object) -> CaptureSeries:
        rows, expr = self._plan()
        frame = CaptureFrame(self._session, rows, {"value": expr})
        out = _planned(CaptureFrame, method)(frame, *args).to_pandas()["value"]
        return CaptureSeries(self._session, self.name, eager=out)

    @captured
    def between(self, left: Any, right: Any, inclusive: str = "both") -> Any:
        _literal(left), _literal(right)
        self._plan()
        if inclusive not in ("both", "neither", "left", "right"):
            raise Unsupported("an unknown kind of bounds")
        # as eager does; the engine has a faster path for these than for between
        above = self >= left if inclusive in ("both", "left") else self > left
        below = self <= right if inclusive in ("both", "right") else self < right
        return above & below

    @captured
    def fillna(self, value: Any) -> Any:
        rows, expr = self._plan()
        if isinstance(value, CaptureSeries) and value._rows is rows:
            other = value._plan()[1]
            if _dtype(rows, other).to_pandas_dtype() != self._dtype().to_pandas_dtype():
                raise Unsupported("values of another type")
            return self._with(expr.fill_null(other), self.name)
        if not _fits(self._dtype(), value):
            raise Unsupported("a value of another type")
        return self._with(expr.fill_null(value), self.name)

    @captured
    def clip(self, lower: Any = None, upper: Any = None) -> Any:
        for bound in (lower, upper):
            if bound is not None:
                _number(self._dtype(), bound)
        if lower is not None and upper is not None and lower > upper:
            lower, upper = upper, lower  # as eager does
        return self._with(self._plan()[1].clip(lower, upper), self.name)

    @captured
    def where(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=True)

    @captured
    def mask(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=False)

    def _choose(self, cond: object, other: object, *, keep: bool) -> CaptureSeries:
        """This column where ``cond`` is ``keep``, else ``other``."""
        rows, expr = self._plan()
        dtype = self._dtype()
        if not isinstance(cond, CaptureSeries) or cond._rows is not rows:
            raise Unsupported("a condition from other rows")
        if not cond._dtype().is_boolean() or cond._dtype().nullable:
            raise Unsupported("a condition that is not true or false")
        if not (dtype.is_numeric() or dtype.is_string()):
            raise Unsupported("a column that is not numbers or text")
        test = cond._plan()[1]
        if isinstance(other, CaptureSeries):
            if other._plan()[0] is not rows or (
                other._dtype().to_pandas_dtype() != dtype.to_pandas_dtype()
            ):
                raise Unsupported("replacements of other rows or another type")
            value = other._plan()[1]
        elif _is_missing(other):
            stored = dtype.to_pandas_dtype()
            if not (dtype.is_string() or getattr(stored, "kind", "") == "f"):
                raise Unsupported("a type without missing values")
            value = _missing(stored)
        elif _fits(dtype, other):
            value = lit(other)
        else:
            raise Unsupported("a replacement of another type")
        first, second = (expr, value) if keep else (value, expr)
        chosen = when(test).then(first).otherwise(second)
        return self._with(chosen.cast(dtype.to_pandas_dtype()), self.name)

    @captured
    def drop_duplicates(
        self, *, keep: Any = "first", ignore_index: bool = False
    ) -> Any:
        return self._through("drop_duplicates", keep=keep, ignore_index=ignore_index)

    @captured
    def duplicated(self, keep: Any = "first") -> Any:
        rows, expr = self._plan()
        frame = CaptureFrame(self._session, rows, {"value": expr})
        return self._with(frame._repeats(["value"], keep), self.name)

    @captured
    def sort_index(
        self, *, ascending: bool = True, kind: builtins.str = "stable"
    ) -> Any:
        _check_sort_kind(kind)
        return self._through("sort_index", ascending=ascending)

    @property
    @_timed
    def index(self) -> Index:
        self._settle()
        labels = self._plan()[0].labels() if self._eager is None else self._eager.index
        return self._lend("index", labels.view())

    @index.setter
    def index(self, labels: Any) -> None:
        eager = self.to_pandas()
        eager.index = unwrap(labels)
        self._become(eager)

    @captured
    def shift(self, periods: int = 1) -> Any:
        self._refuse_objects()
        if type(periods) is not int:
            raise Unsupported("several periods")
        return self._with(self._plan()[1].shift(periods), self.name)

    @captured
    def diff(self, periods: int = 1) -> Any:
        self._refuse_objects()
        if type(periods) is not int:
            raise Unsupported("periods that are not an integer")
        return self._with(self._plan()[1].diff(periods), self.name)

    def _refuse_objects(self) -> None:
        _refuse_objects(self._dtype())

    @captured
    def cumsum(self) -> Any:
        if not self._dtype().is_numeric():
            raise Unsupported("cumsum of a column that is not a number")
        return self._with(self._plan()[1].cum_sum(), self.name)

    @captured
    def astype(self, dtype: Any) -> Any:
        if self._eager is not None and isinstance(self._eager.dtype, PeriodDtype):
            out = None
            if dtype is str or (isinstance(dtype, str) and dtype == "str"):
                out = self._parsed("Series.astype", parse.periods_as_text)
            if out is None:
                raise Unsupported("periods to another type")
            return out
        have = self._dtype()
        want = (
            np.dtype(dtype)
            if dtype in (int, float) or isinstance(dtype, (str, np.dtype))
            else None
        )
        if want is not None and have.is_string():
            out = self._parsed("Series.astype", lambda s: parse.numbers(s, want))
            if out is not None:
                return out
        if want is None or want.kind not in "if" or have.na_semantics != "nan":
            raise Unsupported(f"astype({dtype!r})")
        old = have.to_pandas_dtype()
        if not isinstance(old, np.dtype) or old.kind not in "biuf":
            raise Unsupported(f"astype from {old}")
        if want.kind == "i" and (old.kind == "f" or old.itemsize > want.itemsize):
            raise Unsupported("a cast that can fail or wrap")
        return self._with(self._plan()[1].cast(want), self.name)

    def rename(self, index: Any = None, **kwargs: Any) -> Any:
        if kwargs or not (index is None or isinstance(index, str)):
            return self._fallback("rename", "arguments", (index,), kwargs)
        return CaptureSeries(self._session, index, self._rows, self._expr, self._eager)

    @property
    def str(self) -> _Accessor:
        return _Accessor(self, "str")

    @property
    def dt(self) -> _Accessor:
        return _Accessor(self, "dt")

    @captured
    def rank(
        self,
        *,
        method: builtins.str = "average",
        na_option: builtins.str = "keep",
        ascending: bool = True,
        pct: bool = False,
    ) -> Any:
        rows, value = self._plan()
        _refuse_unranked(_dtype(rows, value))
        ranks = _ranks(value, [], method, ascending, na_option, pct)
        return self._with(ranks, self.name)

    # --- to one value, or to other rows ---

    @captured
    def quantile(self, q: Any = 0.5, interpolation: builtins.str = "linear") -> Any:
        if isinstance(q, (list, tuple, np.ndarray)) and len(q):
            return self._quantiles([_quantile(one, interpolation) for one in q])
        return self._value(_quantile(q, interpolation))

    def _quantiles(self, places: list[float]) -> CaptureSeries:
        rows, expr = self._plan()
        if self._dtype().to_pandas_dtype() not in (np.float64, np.int64):
            raise Unsupported("several quantiles of another type")
        reduced = [_reduce(rows, expr, place) for place in places]
        self._session._record("run", "Series.quantile", "result needed")
        values = rows.aggregate(reduced)
        eager = Series(values, index=Index(places), name=self.name, dtype="float64")
        return CaptureSeries(self._session, self.name, eager=eager)

    def _value(self, func: builtins.str | float) -> _Now:
        rows, expr = self._plan()
        reduced = _reduce(rows, expr, func)
        name = "quantile" if isinstance(func, float) else func
        self._session._record("run", f"Series.{name}", "result needed")
        return _Now(lambda: _total(rows, reduced))

    def to_frame(self, name: Any = no_default) -> Any:
        label = self.name if name is no_default else name
        try:
            rows, expr = self._plan()
            if not _is_label(label):
                raise Unsupported("arguments")
        except Unsupported as err:
            return self._fallback("to_frame", str(err), (), {"name": name})
        return CaptureFrame(self._session, rows, {label: expr})

    @captured
    def reset_index(
        self, level: Any = None, *, drop: bool = False, name: Any = None
    ) -> Any:
        label = self.name if name is None else name
        rows, expr = self._plan()
        if drop:
            frame = CaptureFrame(self._session, rows, {"value": expr})
            out = frame.reset_index(level, drop=True)
            series = CaptureSeries(self._session, self.name, *_only(out))
            if self._home is not None and self._home[0]:
                before, home, moved = self._home
                if _levels(rows, level) == [*range(before)]:
                    series._home = 0, home, moved
            return series
        if not _is_label(label):
            raise Unsupported("a Series without a name")
        return CaptureFrame(self._session, rows, {label: expr}).reset_index(level)

    @captured
    def droplevel(self, level: Any) -> Any:
        if len(_levels(self._plan()[0], level)) == self._plan()[0].n_levels:
            raise Unsupported("no level left")
        return self.reset_index(level, drop=True)

    @captured
    def unstack(
        self, level: Any = -1, fill_value: Any = None, sort: bool = True
    ) -> Any:
        """The labels become columns, so this takes the values; eager pandas
        lays them out, and a plan can start from the result."""
        self._plan()

        def lay_out() -> Any:
            self._compute_rows()
            wide = self.to_pandas().unstack(level, fill_value, sort)
            return wrap(self._session, wide)

        return _Now(lay_out)

    @captured
    def rolling(self, window: Any, min_periods: Any = None, **kwargs: Any) -> Any:
        return CaptureRolling(self, Window.of(window, min_periods, **kwargs))

    @captured
    def head(self, n: int = 5) -> Any:
        return self._through("head", n)

    @captured
    def tail(self, n: int = 5) -> Any:
        return self._through("tail", n)

    def _slice(self, start: int, length: int | None) -> Any:
        rows, expr = self._plan()
        frame = CaptureFrame(self._session, rows, {"value": expr})
        return CaptureSeries(
            self._session, self.name, *_only(frame._slice(start, length))
        )

    @captured
    def rename_axis(self, mapper: Any) -> Any:
        return self._through("rename_axis", mapper)

    @captured
    def sort_values(
        self, *, ascending: bool = True, kind: builtins.str = "stable"
    ) -> Any:
        _check_sort_kind(kind)
        return self._through("sort_values", "value", ascending=ascending)

    @captured
    def dropna(self) -> Any:
        return self._through("dropna")

    @captured
    def nlargest(self, n: int = 5) -> Any:
        return self._through("nlargest", n, "value")

    @captured
    def nsmallest(self, n: int = 5) -> Any:
        return self._through("nsmallest", n, "value")

    def _through(
        self, method: builtins.str, *args: object, **kwargs: object
    ) -> CaptureSeries:
        """The frame method of that name on this one column."""
        rows, expr = self._plan()
        frame = CaptureFrame(self._session, rows, {"value": expr})
        out = _planned(CaptureFrame, method)(frame, *args, **kwargs)
        return CaptureSeries(self._session, self.name, *_only(out))

    @captured
    def value_counts(
        self,
        normalize: bool = False,
        sort: bool = True,
        ascending: bool = False,
        *,
        dropna: bool = True,
    ) -> Any:
        rows, expr = self._plan()
        if isinstance(self.dtype, CategoricalDtype):
            raise Unsupported("a categorical")
        index = RowIndex.of([self.name])
        stored = {index.columns[0]: expr}
        by = stored if dropna else _split_missing(rows, stored)
        # not a count of the key, which may be long text
        keys = rows.reading([expr]).select(
            *(value.alias(name) for name, value in by.items()), lit(1).alias("one")
        )
        counts = keys.group_by(*by).agg(col("one").count().alias("count"))
        if dropna and _may_miss(keys.schema[index.columns[0]]):
            counts = counts.filter(col(index.columns[0]).is_not_null())
        name, count = "count", col("count").cast(_count_dtype(self.dtype))
        if normalize:
            name, count = "proportion", col("count") / col("count").sum()
            count = count.cast(_share_dtype(_count_dtype(self.dtype)))
        counts = counts.select(*map(col, by), col("count"), count.alias("out"))
        if sort:
            counts = counts.sort("count", descending=not ascending)
        counts = _join_missing(counts, by, rows, stored)
        return CaptureSeries(
            self._session, name, Rows(counts, counts, index), col("out")
        )

    @captured
    def map(self, func: Any = None, na_action: Any = None) -> Any:
        """``func`` as a table of a few values, or traced (see ``rowwise``)."""
        if callable(func) and not isinstance(func, (CaptureSeries, Series)):
            if na_action not in (None, "ignore"):
                raise Unsupported("na_action")
            return self._each_value(func, (), {}, skip=na_action is not None)
        if na_action is not None:
            raise Unsupported("na_action with a table")
        stored = self._dtype().to_pandas_dtype()
        if isinstance(func, (CaptureSeries, Series)) and len(func) <= _MAX_MAPPED:
            table = unwrap(func)
            if not table.index.is_unique or table.index.hasnans:
                raise Unsupported("a table with a label twice, or a missing one")
            if table.dtype not in ("str", np.int64, np.float64):
                raise Unsupported("a table of another type")
            func = dict(zip(table.index.tolist(), table.tolist(), strict=True))
        if type(func) is not dict or not 0 < len(func) <= _MAX_MAPPED:
            raise Unsupported("a function, or a large table")
        found = Series(list(func.values()))
        text = self._dtype().is_string()
        if (
            not (isinstance(stored, np.dtype) and stored.kind in "iuf")
            and not (
                text and isinstance(stored, StringDtype) and stored.na_value is not NA
            )
        ) or not all(
            isinstance(key, str)
            if text
            else _is_scalar(key)
            and is_number(key)
            and not isinstance(key, (bool, np.bool_))
            for key in func
        ):
            raise Unsupported("keys of another type")
        # what is not in the dict becomes missing, so integers become floats
        if found.isna().any() or not (
            found.dtype == "str"
            or found.dtype.kind == "f"
            or (found.dtype.kind == "i" and (found.abs() < 2**53).all())
        ):
            raise Unsupported("values without a type for missing ones")
        value = self._plan()[1]
        chosen: Any = None
        for key, item in func.items():
            chosen = (when if chosen is None else chosen.when)(value == lit(key))
            chosen = chosen.then(lit(item))
        if found.dtype == "str":
            return self._with(chosen.otherwise(lit(None)).cast(found.dtype), self.name)
        return self._with(
            chosen.otherwise(lit(np.nan)).cast(np.dtype("float64")), self.name
        )

    @captured
    def apply(self, func: Any, args: tuple[Any, ...] = (), **kwargs: Any) -> Any:
        if not callable(func) or isinstance(func, np.ufunc) or "by_row" in kwargs:
            raise Unsupported("a function of the whole column")
        return self._each_value(func, args, kwargs)

    def _each_value(
        self, func: Any, args: Any, kwargs: Any, *, skip: bool = False
    ) -> CaptureSeries:
        rows, expr = self._plan()
        dtype = self._dtype().to_pandas_dtype()
        out, trouble = rowwise.of_values(func, expr, dtype, *args, skip=skip, **kwargs)
        result = self._with(out, self.name)
        _check_rows(rows, trouble)
        return result

    @captured
    def resample(self, rule: Any, **kwargs: Any) -> Any:
        rows, expr = self._plan()
        name = "value" if self.name is None else self.name
        if not _is_label(name):
            raise Unsupported("a name that is not a label")
        frame = CaptureFrame(self._session, rows, {name: expr})
        return bins.resample(self, frame, rule, kwargs)[name]

    def groupby(self, by: Any = None, **kwargs: Any) -> Any:
        items = by if isinstance(by, list) else [by]
        if not _is_label(self.name) or any(
            _is_label(item) and item == self.name for item in items
        ):
            # as_index and labels mean something else for a frame
            return self._fallback("groupby", "a key named as the column", (by,), kwargs)
        if kwargs.get("as_index", True) is not True:
            return self._fallback("groupby", "arguments", (by,), kwargs)
        try:
            if isinstance(by, CaptureSeries) and by._plan()[0] is not self._plan()[0]:
                mine, by = self._beside(by)
            else:
                mine = self
            rows, expr = mine._plan()
            frame = CaptureFrame(self._session, rows, {self.name: expr})
            grouped = _planned(CaptureFrame, "groupby")(frame, by, **kwargs)
        except Exception as err:
            why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            return self._fallback("groupby", why, (by,), kwargs)
        return grouped[self.name]


def _only(frame: CaptureFrame) -> tuple[Rows, Expr]:
    rows, columns = frame._plan()
    (expr,) = columns.values()
    return rows, expr


def _binary(name: str) -> Callable[..., Any]:
    op = getattr(operator, name.replace("__r", "__") if name in _REFLECTED else name)

    def method(self: CaptureSeries, other: Any) -> Any:
        if isinstance(other, Series):
            other = CaptureSeries(self._session, other.name, eager=other)
        if isinstance(other, CaptureSeries) and other._plan()[0] is not self._plan()[0]:
            self, other = self._beside(other)
        rhs, label = self._operand(other)
        lhs = self._plan()[1]
        if name in _LOGICAL and not (
            self._dtype().is_boolean() and _dtype(self._plan()[0], rhs).is_boolean()
        ):
            raise Unsupported("a logical operator on values that are not boolean")
        expr = op(rhs, lhs) if name in _REFLECTED else op(lhs, rhs)
        return self._with(expr, label)

    method.__name__ = name
    return captured(method)


_REFLECTED = {
    f"__r{name}__"
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and", "or")
}
_LOGICAL = {"__and__", "__or__", "__rand__", "__ror__"}
_ARITHMETIC = (
    *("__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__"),
    *("__mod__", "__pow__"),
)
_COMPARISONS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")
for _name in [
    *_ARITHMETIC,
    *_COMPARISONS,
    *("__and__", "__or__"),
    *sorted(_REFLECTED),
]:
    setattr(CaptureSeries, _name, _binary(_name))
CaptureSeries.__hash__ = None  # type: ignore[assignment]
for _name in [*_ARITHMETIC, *_COMPARISONS, *_LOGICAL, *_REFLECTED]:
    setattr(CaptureFrame, _name, _frame_operator(_name))
CaptureFrame.__hash__ = None  # type: ignore[assignment]


def _unplanned(name: str) -> Callable[..., Any]:
    def method(self: _Proxy, *args: Any, **kwargs: Any) -> Any:
        return self._fallback(name, "not captured", args, kwargs)

    method.__name__ = name
    return method


def _in_place(name: str) -> Callable[..., Any]:
    """``a += b`` changes the object, which other names may stand for too."""

    def method(self: Any, other: Any) -> Any:
        out = getattr(self, name.replace("__i", "__"))(other)
        if type(out) is not type(self):
            return out
        self._rows, self._eager = out._rows, out._eager
        if isinstance(self, CaptureFrame):
            self._columns = out._columns
        else:
            self._expr = out._expr
        return self

    method.__name__ = name
    return method


for _cls in (CaptureFrame, CaptureSeries):
    for _name in (
        *("__xor__", "__rxor__", "__divmod__", "__rdivmod__", "__matmul__"),
        *("__rmatmul__", "__pos__", "__round__", "__delitem__"),
    ):
        if _name not in vars(_cls):
            setattr(_cls, _name, _unplanned(_name))
    for _name in (*_ARITHMETIC, "__and__", "__or__", "__xor__"):
        _name = _name.replace("__", "__i", 1)
        setattr(_cls, _name, _in_place(_name))


def _reduction(name: str) -> Callable[..., Any]:
    def method(self: CaptureSeries) -> Any:
        return self._value(name)

    method.__name__ = name
    return captured(method)


def _frame_total(name: str) -> Callable[..., Any]:
    def method(self: CaptureFrame, *, axis: Any = 0, numeric_only: bool = False) -> Any:
        return self._total(name, axis, numeric_only)

    method.__name__ = name
    return captured(method)


for _name in _REDUCTIONS:
    setattr(CaptureSeries, _name, _reduction(_name))
    setattr(CaptureFrame, _name, _frame_total(_name))


class _Strict(CaptureSeries):
    """A column whose steps are planned or fail: none runs in eager pandas."""

    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        raise Unsupported(why)


class _Accessor:
    """``.str`` and ``.dt``."""

    _DT = frozenset(
        "year month day hour minute second dayofweek weekday dayofyear quarter".split()
    )

    def __init__(self, series: CaptureSeries, kind: str) -> None:
        self._series = series
        self._kind = kind

    def __getattr__(self, name: str) -> Any:
        series = self._series
        if series._expr is None:
            with contextlib.suppress(Unsupported):
                series._plan()
        if series._expr is not None:
            assert series._rows is not None
            dtype = _dtype(series._rows, series._expr)
            if self._kind == "dt" and name in self._DT and dtype.is_datetime():
                return series._with(getattr(series._expr.dt, name), series.name)
            if self._kind == "dt" and name in _LENGTHS_OF_TIME:
                parts = _length_of_time(name, series._expr, dtype)
                if parts is not None:
                    if name == "total_seconds":
                        return lambda: series._with(parts, series.name)
                    return series._with(parts, series.name)
            if name in ("strftime", "day_name", "month_name") and dtype.is_datetime():
                return functools.partial(self._as_text, name)
            if self._kind == "str" and name in ("split", "extract", "cat"):
                return functools.partial(getattr(self, f"_{name}"), series)
            methods = _StrMethods if self._kind == "str" else _DtMethods
            method = getattr(methods, name, None)
            if method is not None and (
                dtype.is_string()
                if self._kind == "str"
                else dtype.is_datetime()
                and not isinstance(dtype.to_pandas_dtype(), DatetimeTZDtype)
            ):

                def call(*args: Any, **kwargs: Any) -> Any:
                    try:
                        inspect.signature(method).bind(series._expr, *args, **kwargs)
                        expr = method(series._expr, *args, **kwargs)
                    except (TypeError, Unsupported):
                        return self._eager(name)(*args, **kwargs)
                    out = series._with(expr, series.name)
                    out._is_new_text = out._dtype().is_string()
                    return out

                return call
        return self._eager(name)

    def _as_text(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Times as text, by way of the different ones."""
        out = self._series._parsed(
            f"Series.dt.{name}",
            lambda times: parse.times_as_text(times, name, args, kwargs),
        )
        return self._eager(name)(*args, **kwargs) if out is None else out

    def _split(
        self,
        series: CaptureSeries,
        pat: Any = None,
        *,
        n: Any = -1,
        expand: Any = False,
        regex: Any = None,
    ) -> Any:
        kind = series._ready()
        pieces = parse.Pieces.of(series.to_pandas(), pat, n=n, regex=regex)
        given = {"n": n, "expand": expand, "regex": regex}
        if pieces is not None and expand is False:
            series._session._record(kind, "Series.str.split", "parts of text")
            return _SplitText(series, pieces, pat, given)
        out = pieces.frame() if pieces is not None and expand is True else None
        if out is None:
            return self._eager("split")(pat, **given)
        series._session._record(kind, "Series.str.split", "parts of text")
        return _columns_beside(series, out)

    def _extract(
        self, series: CaptureSeries, pat: Any, flags: Any = 0, expand: Any = True
    ) -> Any:
        kind = series._ready()
        values = series.to_pandas()
        found = parse.groups_of(values, pat, flags)
        if found is None or expand not in (True, False):
            return self._eager("extract")(pat, flags=flags, expand=expand)
        series._session._record(kind, "Series.str.extract", "parts of text")
        like = values.iloc[:1].str.extract(pat, flags=flags, expand=expand)
        if isinstance(like, Series):
            return wrap(series._session, found[0].rename(like.name), [series])
        out = DataFrame(dict(enumerate(found)), copy=False)
        out.columns = like.columns
        return _columns_beside(series, out)

    def _cat(
        self,
        series: CaptureSeries,
        others: Any = None,
        sep: Any = None,
        na_rep: Any = None,
        join: Any = "left",
    ) -> Any:
        items = others if type(others) is list else [others]
        rows, expr = series._plan()
        with contextlib.suppress(Unsupported):
            stored = series._dtype().to_pandas_dtype()
            if not all(
                isinstance(item, CaptureSeries)
                and item._plan()[0] is rows
                and item._dtype().to_pandas_dtype() == stored
                for item in items
            ) or not (sep is None or type(sep) is str):
                raise Unsupported("text of other rows")
            if na_rep is not None and type(na_rep) is not str:
                raise Unsupported("na_rep")
            parts = [expr, *(item._plan()[1] for item in items)]
            if na_rep is not None:
                parts = [part.fill_null(na_rep) for part in parts]
            out = parts[0]
            for part in parts[1:]:
                out = out + lit(sep) + part if sep else out + part
            result = series._with(out, series.name)
            result._is_new_text = True
            return result
        return self._eager("cat")(others, sep=sep, na_rep=na_rep, join=join)

    def _eager(self, name: str) -> Any:
        series = self._series
        what = f"Series.{self._kind}.{name}"
        series._session._record("fallback", what, "not captured")
        series._compute_rows()
        value = getattr(getattr(series.to_pandas(), self._kind), name)
        if not callable(value):
            return wrap(series._session, value, [series])
        return lambda *args, **kwargs: call_eager(
            series._session, value, args, kwargs, series
        )

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice) and key.step is None and self._kind == "str":
            return self.slice(key.start, key.stop)
        return self._eager("__getitem__")(key)


def _columns_beside(series: CaptureSeries, out: DataFrame) -> CaptureFrame:
    """Columns made of the values of ``series``, as columns of its rows."""
    frame = CaptureFrame(series._session, eager=out)
    rows = series._rows
    if rows is not None and type(out.columns) in (Index, RangeIndex):
        with contextlib.suppress(Unsupported):
            _check_stored(out)
            columns = {
                name: rows.attach(f"part{at}", out.iloc[:, at])
                for at, name in enumerate(out.columns)
            }
            if len(columns) == len(out.columns):
                frame._columns = columns
                frame._rows = rows
    return frame


class _SplitText(CaptureSeries):
    """``text.str.split(...)``: lists only if something asks for them.

    Most code goes on with ``.str[0]``, which takes no list.
    """

    def __init__(
        self,
        text: CaptureSeries,
        pieces: parse.Pieces,
        pat: object,
        given: dict[str, Any],
    ) -> None:
        self._text = text.to_pandas()
        self._pieces = pieces
        self._how = pat, given
        self._lists: Series | None = None
        super().__init__(text._session, text.name)
        self._made_from = [text]

    @property
    def _eager(self) -> Series:
        if self._lists is None:
            pat, given = self._how
            self._session._record("fallback", "Series.str.split", "lists needed")
            self._lists = self._text.str.split(pat, **given)
            self._lists.name = self.name
        return self._lists

    @_eager.setter
    def _eager(self, eager: Series | None) -> None:
        self._lists = eager

    @property
    def str(self) -> _Accessor:
        return _Accessor(self, "str") if self._lists is not None else _OfPieces(self)


class _OfPieces(_Accessor):
    """``.str`` of text that was split."""

    def __init__(self, series: _SplitText) -> None:
        super().__init__(series, "str")
        self._split_text = series

    def __getattr__(self, name: str) -> Any:
        return self._get if name == "get" else super().__getattr__(name)

    def _get(self, i: Any) -> Any:
        if type(i) is not int:
            return _Accessor(self._series, "str")._eager("get")(i)
        split = self._split_text
        out = split._pieces.get(i).rename(split.name)
        return wrap(split._session, out, split._made_from)

    def __getitem__(self, key: Any) -> Any:
        if type(key) is int:
            return self._get(key)
        return super().__getitem__(key)


_LENGTHS_OF_TIME = ("days", "total_seconds")


def _length_of_time(name: str, value: Expr, dtype: LazyDtype) -> Expr | None:
    """An attribute of times between times; None if they are not NumPy's."""
    stored = dtype.to_pandas_dtype()
    if not isinstance(stored, np.dtype) or stored.kind != "m":
        return None
    unit = cast("Any", np.datetime_data(stored)[0])
    if unit not in ("s", "ms", "us", "ns"):
        return None
    day = lit(Timedelta(days=1).as_unit(unit))
    second = lit(Timedelta(seconds=1).as_unit(unit))
    if name == "days":
        return value // day
    if unit == "ns":
        return None  # eager's ``%`` rounds long ones where a value is missing
    # Whole seconds and the rest each on their own, as eager does: one division
    # rounds a long time given in short units.
    return value // second + (value % second) / second


class _DtMethods:
    """The ``.dt`` methods that are captured, for times without a time zone."""

    @staticmethod
    def _unit(freq: object) -> str:
        if not isinstance(freq, str) or not re.fullmatch(r"\d*(D|h|min|s)", freq):
            raise Unsupported("a frequency that is not a fixed length of time")
        return freq

    @staticmethod
    def floor(time: Expr, freq: Any) -> Expr:
        return time.dt.floor(_DtMethods._unit(freq))

    @staticmethod
    def ceil(time: Expr, freq: Any) -> Expr:
        return time.dt.ceil(_DtMethods._unit(freq))

    @staticmethod
    def round(time: Expr, freq: Any) -> Expr:
        return time.dt.round(_DtMethods._unit(freq))

    @staticmethod
    def normalize(time: Expr) -> Expr:
        return time.dt.normalize()


class _StrMethods:
    """The ``.str`` methods that are captured, with pandas' own defaults."""

    @staticmethod
    def len(text: Expr) -> Expr:
        return text.str.len()

    @staticmethod
    def lower(text: Expr) -> Expr:
        return text.str.lower()

    @staticmethod
    def upper(text: Expr) -> Expr:
        return text.str.upper()

    @staticmethod
    def strip(text: Expr) -> Expr:
        return text.str.strip()

    @staticmethod
    def lstrip(text: Expr) -> Expr:
        return text.str.lstrip()

    @staticmethod
    def rstrip(text: Expr) -> Expr:
        return text.str.rstrip()

    @staticmethod
    def title(text: Expr) -> Expr:
        return text.str.title()

    @staticmethod
    def capitalize(text: Expr) -> Expr:
        return text.str.capitalize()

    @staticmethod
    def contains(text: Expr, pat: str, *, regex: bool = True) -> Expr:
        return text.str.contains(pat, regex=regex)

    @staticmethod
    def startswith(text: Expr, pat: str) -> Expr:
        return text.str.startswith(pat)

    @staticmethod
    def endswith(text: Expr, pat: str) -> Expr:
        return text.str.endswith(pat)

    @staticmethod
    def replace(text: Expr, pat: str, repl: str, *, regex: bool = False) -> Expr:
        return text.str.replace(pat, repl, regex=regex)

    @staticmethod
    def slice(text: Expr, start: int | None = None, stop: int | None = None) -> Expr:
        return text.str.slice(start, stop)


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def _masked(dtype: np.dtype) -> Any:
    """The type with a mask that holds the same integers or booleans."""
    return pandas_dtype(
        "boolean"
        if dtype.kind == "b"
        else str(dtype).replace("i", "I", 1)
        if dtype.kind == "i"
        else str(dtype).replace("ui", "UI", 1)
    )


def _split_missing(rows: Rows, keys: dict[str, Expr]) -> dict[str, Expr]:
    """``keys`` with those that may be missing as a flag and a filled value."""
    out: dict[str, Expr] = {}
    for name, expr in keys.items():
        lazy = _dtype(rows, expr)
        dtype = lazy.to_pandas_dtype()
        if not _may_miss(lazy):
            out[name] = expr
            continue
        kind = getattr(dtype, "kind", "O")
        filler: Any
        if lazy.is_string() and dtype != object:
            filler = ""
        elif kind == "M":
            filler = Timestamp(0, tz=getattr(dtype, "tz", None))
        elif kind == "m":
            filler = Timedelta(0)
        elif kind == "b":
            filler = False
        elif kind in "iu" or (kind == "f" and not isinstance(dtype, ArrowDtype)):
            filler = 0
        else:
            # Arrow's floats have both NaN and missing values
            raise Unsupported("dropna=False with keys that may be missing")
        out[f"{_MISSING}{name}"] = expr.is_null()
        out[name] = expr.fill_null(filler)
    return out


def _join_missing(
    ldf: LazyDataFrame, keys: dict[str, Expr], rows: Rows, stored: dict[str, Expr]
) -> LazyDataFrame:
    """Undo ``_split_missing`` on the columns of a result."""
    out = []
    for name in ldf.columns:
        if name.startswith(_MISSING):
            continue
        expr = col(name)
        if f"{_MISSING}{name}" in keys:
            dtype = _dtype(rows, stored[name]).to_pandas_dtype()
            missing = np.nan if getattr(dtype, "kind", "O") == "f" else None
            if not isinstance(dtype, np.dtype):
                missing = None
            chosen = when(col(f"{_MISSING}{name}")).then(lit(missing)).otherwise(expr)
            expr = chosen.cast(dtype).alias(name)
        out.append(expr)
    return ldf.select(*out)


# a flag for a missing key has the name of the key after this
_MISSING = "no "
_FLOAT64 = np.dtype("float64")
# entries of a dict given to ``Series.map`` that become one expression
_MAX_MAPPED = 32
# values given to ``Series.isin`` that are compared, not joined
_MAX_LISTED = 32


def _missing_unless(tests: list[Expr], column: CaptureSeries) -> CaptureSeries:
    """``column`` where every test holds, else a missing value of its storage."""
    dtype = column._dtype().to_pandas_dtype()
    if isinstance(dtype, np.dtype) and dtype.kind != "f":
        raise Unsupported("rows without a group, in a type without missing values")
    missing = lit(np.nan) if isinstance(dtype, np.dtype) else lit(None)
    test = functools.reduce(operator.and_, tests)
    chosen = when(test).then(column._plan()[1]).otherwise(missing)
    return column._with(chosen.cast(dtype), column.name)


def _is_outside_key(item: object) -> bool:
    if isinstance(item, CaptureSeries):
        return False
    return callable(item) or isinstance(
        item, (np.ndarray, Index, Series, ExtensionArray, dict)
    )


def _is_column_of(item: Any, df: DataFrame, columns: dict[Hashable, Expr]) -> bool:
    """Whether a key is a column of the frame, which eager leaves out then."""
    if isinstance(item, CaptureSeries):
        return item._expr is not None and columns.get(item.name) is item._expr
    if type(item) is not Series or not _is_label(item.name) or item.name not in df:
        return False
    return item._mgr.references_same_values(df[item.name]._mgr, 0)


def _key_values(item: Any, df: DataFrame) -> tuple[Hashable, Series]:
    """The name and the values of a key that eager's groupby takes."""
    name = getattr(item, "name", None) if isinstance(item, (Index, Series)) else None
    if isinstance(item, dict):
        item = item.get
    if callable(item) and not isinstance(item, (Index, Series, ExtensionArray)):
        item = df.index.map(item)
        name = item.name
    if isinstance(item, MultiIndex) or getattr(item, "ndim", 1) != 1:
        raise Unsupported("keys of several levels")
    if isinstance(item, Series):
        if not item.index.equals(df.index):
            raise Unsupported("keys with other labels")
        item = item.array
    if len(item) != len(df):
        raise Unsupported("a key of another length")
    return name, Series(item, index=df.index)


# what gives a value for each row, which is likely to go beside the rows
_GIVES_ROWS = frozenset(
    [
        *("transform", "ffill", "bfill", "fillna", "rolling", "expanding", "ewm"),
        *("rank", "shift", "diff", "pct_change", "ngroup", "cumcount"),
        *("cumsum", "cumprod", "cummin", "cummax"),
    ]
)


_WITHIN_GROUPS = frozenset(
    {
        *("cumsum", "cumprod", "cummin", "cummax", "shift", "diff", "rank"),
        *("ffill", "bfill"),
    }
)


class CaptureGroupBy:
    """Stands in for ``DataFrameGroupBy`` / ``SeriesGroupBy``."""

    def __init__(
        self,
        frame: CaptureFrame,
        given: dict[str, Any],
        keys: dict[Hashable, Expr],
        selection: Any,
        *,
        as_index: bool,
        sort: bool,
        dropna: bool = True,
        excluded: Collection[Hashable] = (),
        planned: tuple[Rows, dict[Hashable, Expr]] | None = None,
        columns: dict[Hashable, Expr] | None = None,
    ) -> None:
        # As in eager, the values are read when the aggregate runs and the keys
        # now: a column assigned in between is seen, unless it is a key.
        self._frame = frame
        self._rows = frame._rows
        self._given = given  # what eager's groupby is called with
        self._dropna = dropna
        self._keys = keys
        self._selection = selection
        self._as_index = as_index
        self._sort = sort
        self._excluded = excluded  # the columns that are keys
        # the rows with keys from outside, and the columns they were made of
        self._planned = planned
        self._columns = dict(frame._columns) if columns is None else columns

    def __getitem__(self, key: Any) -> Any:
        names = key if isinstance(key, list) else [key]
        if not all(_is_label(name) for name in names) or len(set(names)) < len(names):
            session = self._frame._session
            session._record("fallback", "GroupBy[]", "a key that is not labels")
            return wrap(session, self._eager_grouped()[unwrap(key)])
        for name in names:
            if name not in self._frame.columns:
                raise MissingColumn(f"Column not found: {name}")
        return CaptureGroupBy(
            self._frame,
            self._given,
            self._keys,
            key,
            as_index=self._as_index,
            sort=self._sort,
            dropna=self._dropna,
            excluded=self._excluded,
            planned=self._planned,
            columns=self._columns,
        )

    def _plan(self) -> tuple[Rows, dict[Hashable, Expr]]:
        rows, columns = self._frame._plan()
        if rows is not self._rows:
            raise Unsupported("the grouped frame was replaced")
        if self._planned is None:
            return rows, columns
        if columns.keys() != self._columns.keys() or any(
            expr is not self._columns[name] for name, expr in columns.items()
        ):
            raise Unsupported("a column assigned after grouping by an array")
        return self._planned

    def _values(self) -> list[Hashable]:
        if self._selection is None:
            return [n for n in self._frame._columns if n not in self._excluded]
        return _names(self._selection)

    @property
    def _session(self) -> Capture:
        return self._frame._session

    @_timed
    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        session = self._frame._session
        session._record("fallback", f"GroupBy.{name}", why)
        if name in _GIVES_ROWS and self._frame._eager is None and self._rows:
            self._rows.compute()
        attr = getattr(self._eager_grouped(), name)
        if not callable(attr):
            return wrap(session, attr)
        return call_eager(session, attr, args, kwargs)

    def _eager_grouped(self) -> Any:
        session = self._frame._session
        eager = self._frame
        given = dict(self._given)
        by = given["by"]
        items = by if isinstance(by, list) else [by]
        columns = eager._columns
        if self._selection is not None and all(
            _is_label(k) and k in columns for k in items
        ):
            # only what the group-by reads
            eager = eager[list(dict.fromkeys([*items, *_as_list(self._selection)]))]
        if any(isinstance(item, Grouper) for item in items):
            if any(columns.get(k) is not self._columns.get(k) for k in self._keys):
                # keys as they were when the group-by was made
                eager = CaptureFrame(session, self._rows, self._columns)
        elif self._planned is None and any(
            k in columns and columns[k] is not expr for k, expr in self._keys.items()
        ):
            given["level"] = None
            given["by"] = [
                CaptureSeries(session, name, self._rows, expr)
                for name, expr in self._keys.items()
            ]
        grouped: Any = eager.to_pandas().groupby(
            **unwrap({k: v for k, v in given.items() if v is not None}),
            as_index=self._as_index,
            sort=self._sort,
            dropna=self._dropna,
        )
        if self._selection is not None:
            grouped = grouped[self._selection]
        return grouped

    def _aggregate(
        self, outputs: dict[Hashable, tuple[Hashable | Expr, object]]
    ) -> CaptureFrame:
        """``outputs``: result column -> (value column, aggregate).

        A value is the label of a column or an expression over the rows.
        """
        rows, columns = self._plan()
        if not outputs:
            raise Unsupported("nothing to aggregate")
        index = RowIndex.of(self._keys)
        stored = dict(zip(index.columns, self._keys.values(), strict=True))
        values = {
            f"v{i}": value if isinstance(value, Expr) else columns[value]
            for i, (value, _) in enumerate(outputs.values())
        }
        for value, (_, func) in zip(values.values(), outputs.values(), strict=True):
            _reduce(rows, value, func)
        keys = self._split_missing(rows, stored)
        ldf = rows.reading(self._keys.values()).select(
            *(as_output(expr, name) for name, expr in {**keys, **values}.items())
        )
        funcs = [func for _, func in outputs.values()]
        reduced = [
            _aggregated(col(f"v{i}"), cast("str", func)).alias(f"out{i}")
            for i, func in enumerate(funcs)
        ]
        groups = None
        if self._has_every_category(rows):
            ldf = self._every_category(rows, stored, ldf, reduced, funcs)
        else:
            ldf = ldf.group_by(*keys).agg(*reduced)
            if self._sort and len(keys) == len(stored):
                groups = Groups.of(ldf, stored)
            if self._sort:
                ldf = ldf.sort(*keys)
        if len(keys) > len(stored):
            ldf = _join_missing(ldf, keys, rows, stored)
        named = {name: col(f"out{i}") for i, name in enumerate(outputs)}
        session = self._frame._session
        if self._as_index:
            return CaptureFrame(session, Rows(ldf, ldf, index, groups=groups), named)
        labels = {k: col(s) for k, s in zip(self._keys, stored, strict=True)}
        if labels.keys() & named.keys():
            raise Unsupported("an aggregate named like a key")
        rows = Rows(ldf, ldf, RANGE, groups=groups)
        return CaptureFrame(session, rows, {**labels, **named})

    def _split_missing(self, rows: Rows, keys: dict[str, Expr]) -> dict[str, Expr]:
        """``keys`` that the engine groups as eager does.

        It leaves out missing keys, as is eager's default. To keep them, such a
        key becomes two: whether it is missing, and a value without any.
        """
        return keys if self._dropna else _split_missing(rows, keys)

    def _has_every_category(self, rows: Rows) -> bool:
        """Whether there is a group for each category, with rows or without."""
        return self._given.get("observed", True) is not True and any(
            isinstance(_dtype(rows, expr).to_pandas_dtype(), CategoricalDtype)
            for expr in self._keys.values()
        )

    def _every_category(
        self,
        rows: Rows,
        keys: dict[str, Expr],
        values: LazyDataFrame,
        reduced: list[Expr],
        funcs: list[object],
    ) -> LazyDataFrame:
        """The aggregates for each combination of the values of the keys.

        Those are all categories, with rows or without, and the values of the
        other keys that occur together.
        """
        if not self._sort:
            raise Unsupported("unsorted groups for every category")
        if not self._dropna:
            raise Unsupported("dropna=False with a group for every category")
        levels = []
        others = {}
        for name, expr in keys.items():
            dtype = _dtype(rows, expr).to_pandas_dtype()
            if isinstance(dtype, CategoricalDtype):
                level = DataFrame({name: Series(dtype.categories, dtype=dtype)})
                levels.append(level.lazy())  # type: ignore[no-untyped-call]
            else:
                others[name] = expr
        if others:
            # as they occur together, also with a category that is missing
            stored = [as_output(expr, name) for name, expr in others.items()]
            known = [col(name).is_not_null() for name in others]
            occur = rows.reading(others.values()).select(*stored)
            occur = occur.filter(functools.reduce(operator.and_, known)).distinct()
            levels.insert(0, occur)
        grid = functools.reduce(lambda a, b: a.join(b, how="cross"), levels)
        found = values.group_by(*keys).agg(*reduced)
        types = {}
        # The join gives groups without rows a missing value, for which NumPy's
        # integers would become floats.
        for i, func in enumerate(funcs):
            dtype = found.schema[f"out{i}"].to_pandas_dtype()
            if isinstance(dtype, np.dtype) and dtype.kind in "iub":
                if func in _WITHOUT_ROWS:
                    types[f"out{i}"] = dtype
                elif dtype.kind == "b":
                    raise Unsupported("booleans of groups without rows")
        held = [
            col(f"out{i}").cast(_masked(types[f"out{i}"])).alias(f"out{i}")
            if f"out{i}" in types
            else col(f"out{i}")
            for i in range(len(funcs))
        ]
        found = found.select(*map(col, keys), lit(1).alias("found"), *held)
        joined = grid.join(found, on=list(keys), how="left").sort(*keys)
        out = []
        for i, func in enumerate(funcs):
            name = f"out{i}"
            value = col(name)
            if func in _WITHOUT_ROWS:
                value = (
                    when(col("found").is_not_null())
                    .then(value)
                    .otherwise(lit(_WITHOUT_ROWS[func]))
                    .cast(types.get(name, found.schema[name].to_pandas_dtype()))
                    .alias(name)
                )
            out.append(value)
        return joined.select(*map(col, keys), *out)

    def _window_keys(self, rows: Rows) -> list[str | Expr]:
        """The keys to compute windows over, without missing values to keep."""
        named = {f"key{i}": expr for i, expr in enumerate(self._keys.values())}
        split = self._split_missing(rows, named)
        return [rows.as_column(name, expr) for name, expr in split.items()]

    def _size_dtype(self) -> Any:
        """How a count of rows is stored: as the one column it is asked of."""
        if self._one_column():
            return _count_dtype(self._frame[self._selection].dtype)
        return np.dtype("int64")

    def _one_column(self) -> bool:
        return self._selection is not None and not isinstance(self._selection, list)

    def _run(self, name: str, func: object) -> Any:
        out = self._summarize({c: (c, func) for c in self._values()})
        if self._one_column() and self._as_index:
            return CaptureSeries(
                self._frame._session,
                self._selection,
                out._rows,
                out._columns[self._selection],
            )
        return out

    def agg(self, func: Any = None, *args: Any, **kwargs: Any) -> Any:
        try:
            if args:
                raise Unsupported("arguments of the aggregate")
            if func is None and self._selection is None:
                return self._summarize({out: (c, f) for out, (c, f) in kwargs.items()})
            if kwargs:
                raise Unsupported("named aggregates of a column")
            if isinstance(func, dict) and not self._one_column():
                return self._summarize({c: (c, f) for c, f in func.items()})
            if isinstance(func, list) and self._one_column() and self._as_index:
                if not all(isinstance(f, str) for f in func):
                    raise Unsupported("aggregates that are not names")
                if len(set(func)) != len(func):
                    raise Unsupported("an aggregate named twice")
                return self._aggregate({f: (self._selection, f) for f in func})
            return self._run("agg", func)
        except Exception as err:
            why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            given = () if func is None else (func, *args)
            return self._fallback("agg", why, given, kwargs)

    aggregate = agg

    # --- functions, traced (see ``udf``) ---

    def _trace(self) -> udf.Trace:
        rows, _ = self._plan()
        keys = self._window_keys(rows)

        def over(column: CaptureSeries, func: str) -> CaptureSeries:
            if func not in _WINDOWED:
                raise Unsupported("a function without a window form")
            expr = _reduce(rows, column._plan()[1], func).over(keys)
            return column._with(expr, column.name)

        def within(column: CaptureSeries, name: str, *args: Any, **kw: Any) -> Any:
            frame = CaptureFrame(
                self._frame._session, rows, {"value": column._plan()[1]}
            )
            grouped = CaptureGroupBy(
                frame,
                {},
                self._keys,
                "value",
                as_index=True,
                sort=self._sort,
                dropna=self._dropna,
            )
            if name == "rolling":  # (the window, the function, its ddof)
                window, func, ddof = args
                expr = grouped._rolled(window, rows, column._plan()[1], func, ddof)
                return column._with(expr, column.name)
            out = _planned(CaptureGroupBy, name)(grouped, *args, **kw)
            return out._with(out._plan()[1], column.name)

        return udf.Trace(
            lambda column, func: _reduce(rows, column._plan()[1], func), over, within
        )

    def _group_column(
        self, trace: udf.Trace, name: Hashable, *, window: bool = False
    ) -> udf.Column:
        rows, columns = self._plan()
        series = CaptureSeries(self._frame._session, name, rows, columns[name])
        return udf.Column(
            trace, series, window=window, of_frame=window and not self._one_column()
        )

    def _summarize(
        self, outputs: dict[Hashable, tuple[Hashable, object]]
    ) -> CaptureFrame:
        """``_aggregate`` where an aggregate may also be a function."""
        if not any(callable(func) for _, func in outputs.values()):
            return self._aggregate(dict(outputs))
        trace = self._trace()
        values: dict[Hashable, udf.Value] = {}
        for name, (column, func) in outputs.items():
            group = self._group_column(trace, column)
            if callable(func):
                value = trace.run(func, group)
            else:
                value = trace.reduce(group._series, cast("str", func))
            if type(value) is not udf.Value:
                raise Unsupported("a function that does not give a value per group")
            values[name] = value
        return self._traced(trace, values)

    def _traced(
        self, trace: udf.Trace, values: dict[Hashable, udf.Value]
    ) -> CaptureFrame:
        out = self._aggregate(
            {
                f"out{i}": (column._plan()[1], func)
                for i, (column, func) in enumerate(trace.aggregates)
            }
        )
        assert out._rows is not None
        keys: dict[Hashable, Expr] = {}
        if not self._as_index:
            keys = {name: out._columns[name] for name in self._keys}
        if keys.keys() & values.keys():
            raise Unsupported("an aggregate named like a key")
        columns = {**keys, **{name: value._expr for name, value in values.items()}}
        for expr in columns.values():
            _dtype(out._rows, expr)  # an expression the plan refuses fails here
        return CaptureFrame(self._frame._session, out._rows, columns)

    @captured
    def apply(self, func: Any) -> Any:
        if isinstance(func, str):
            if func not in _AGGREGATES:
                raise Unsupported("apply of a method's name")
            return self._run("apply", func)
        if not callable(func) or not self._as_index:
            raise Unsupported("apply with as_index=False")
        trace = self._trace()
        columns = {name: self._group_column(trace, name) for name in self._values()}
        one = self._one_column()
        group = columns[self._selection] if one else udf.Rows(trace, columns)
        value = trace.run(func, group)
        session = self._frame._session
        if type(value) is udf.Value:
            out = self._traced(trace, {"value": value})
            name = self._selection if one else None
            return CaptureSeries(session, name, out._rows, out._columns["value"])
        if one or type(value) is not Series or value.name is not None:
            raise Unsupported("a function that does not give a value per group")
        values = dict(value.items())
        if (
            not values
            or len(values) < len(value)
            or value.index.name is not None
            or not all(_is_label(name) for name in values)
            or not all(type(item) is udf.Value for item in values.values())
        ):
            raise Unsupported("a function that does not give a row of values")
        out = self._traced(trace, values)
        rows, exprs = out._plan()
        # each row was one Series, which has one type for its numbers
        types = [_dtype(rows, expr) for expr in exprs.values()]
        stored = {dtype.to_pandas_dtype() for dtype in types}
        if len(stored) > 1:
            if not all(dtype.is_numeric() for dtype in types):
                raise Unsupported("a row of values of several types")
            common = find_common_type(list(stored))
            exprs = {name: expr.cast(common) for name, expr in exprs.items()}
        return CaptureFrame(session, rows, exprs)

    def size(self) -> Any:
        try:
            if not self._as_index:
                raise Unsupported("size with as_index=False")
            frame = CaptureFrame(
                self._frame._session,
                self._plan()[0],
                {"value": lit(1)},
            )
            grouped = CaptureGroupBy(
                frame,
                self._given,
                self._keys,
                None,
                as_index=True,
                sort=self._sort,
                dropna=self._dropna,
            )
            out = grouped._aggregate({"value": ("value", "count")})
            assert out._rows is not None
            stored = out._rows.add(
                "size", out._columns["value"].cast(self._size_dtype())
            )
            name = self._selection if self._one_column() else None
            return CaptureSeries(self._frame._session, name, out._rows, col(stored))
        except Exception as err:
            why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            return self._fallback("size", why, (), {})

    # --- as many rows as before ---

    def _windows(
        self, window: Callable[[LazyDtype, Expr, list[str | Expr]], Expr]
    ) -> Any:
        """The selected columns, each through ``window(its type, it, keys)``."""
        rows, columns = self._plan()
        keys = self._window_keys(rows)
        session = self._frame._session
        out = {
            name: CaptureSeries(session, name, rows, columns[name])._with(
                window(_dtype(rows, columns[name]), columns[name], keys), name
            )
            for name in self._values()
        }
        if any(_is_whole(series._dtype()) for series in out.values()):
            outside = [
                key.is_null()
                for key in self._keys.values()
                if self._dropna and _may_miss(_dtype(rows, key))
            ]
            if outside and _any_row(rows, functools.reduce(operator.or_, outside)):
                # the plan says integers, but rows without a group are NaN
                out = {
                    name: series._with(series._plan()[1].cast(_FLOAT64), name)
                    if _is_whole(series._dtype())
                    else series
                    for name, series in out.items()
                }
        if self._one_column():
            return out[self._selection]
        if not out:
            raise Unsupported("no column left")
        exprs = {name: series._plan()[1] for name, series in out.items()}
        return CaptureFrame(session, rows, exprs)

    @captured
    def transform(self, func: Any = None) -> Any:
        if isinstance(func, str) and func in _WITHIN_GROUPS:
            return _planned(CaptureGroupBy, func)(self)
        if callable(func):
            return self._transform_by(func)
        if func not in _WINDOWED:
            raise Unsupported("a function without a window form")
        rows, _ = self._plan()
        return self._windows(lambda _, expr, keys: _reduce(rows, expr, func).over(keys))

    @captured
    def rank(
        self,
        method: str = "average",
        ascending: bool = True,
        na_option: str = "keep",
        pct: bool = False,
    ) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            _refuse_unranked(dtype)
            return _ranks(expr, keys, method, ascending, na_option, pct)

        return self._windows(window)

    def _transform_by(self, func: Callable[..., object]) -> Any:
        rows, _ = self._plan()
        out: dict[Hashable, CaptureSeries] = {}
        for name in self._values():
            trace = self._trace()
            value = trace.run(func, self._group_column(trace, name, window=True))
            if type(value) is udf.Value:
                series = value.beside_rows()
            elif type(value) is udf.Column:
                series = value._series
            else:
                raise Unsupported("a function that does not give a value per row")
            if self._dropna and any(
                _may_miss(_dtype(rows, key)) for key in self._keys.values()
            ):
                # rows without a group have no value, whatever the function gives
                series = _missing_unless(
                    [key.is_not_null() for key in self._keys.values()], series
                )
            out[name] = series
        if self._one_column():
            return out[self._selection]
        exprs = {name: series._plan()[1] for name, series in out.items()}
        return CaptureFrame(self._frame._session, rows, exprs)

    def _running(self, name: str) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            if name == "cum_sum" and dtype.to_pandas_dtype() == np.bool_:
                expr = expr.cast(np.dtype("int64"))
            elif not dtype.is_numeric():
                raise Unsupported(f"{name} of a column that is not a number")
            return getattr(expr, name)().over(keys)

        return self._windows(window)

    @captured
    def cumsum(self) -> Any:
        return self._running("cum_sum")

    @captured
    def cumprod(self) -> Any:
        return self._running("cum_prod")

    @captured
    def cummin(self) -> Any:
        return self._running("cum_min")

    @captured
    def cummax(self) -> Any:
        return self._running("cum_max")

    @captured
    def shift(self, periods: int = 1) -> Any:
        return self._windows(
            lambda dtype, expr, keys: self._shifted(dtype, expr, keys, periods)
        )

    def _shifted(
        self, dtype: LazyDtype, expr: Expr, keys: list[str | Expr], periods: object
    ) -> Expr:
        _refuse_objects(dtype)
        if type(periods) is not int:
            raise Unsupported("several periods")
        moved = expr.lag(periods) if periods >= 0 else expr.lead(-periods)
        # the engine's lag has missing values of its own, whatever the storage
        stored = _dtype(self._plan()[0], expr.shift(periods)).to_pandas_dtype()
        return moved.over(keys).cast(stored)

    @captured
    def diff(self, periods: int = 1) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            times = getattr(dtype.to_pandas_dtype(), "kind", "") == "M"
            if not (dtype.is_numeric() or times):
                raise Unsupported("diff of a column that is not numbers or times")
            return expr - self._shifted(dtype, expr, keys, periods)

        return self._windows(window)

    @captured
    def resample(self, rule: Any, *, on: Any = None, **kwargs: Any) -> Any:
        return bins.resample_groups(self, rule, {"on": on, **kwargs})

    @captured
    def rolling(self, window: Any, min_periods: Any = None, **kwargs: Any) -> Any:
        return CaptureRolling(self, Window.of(window, min_periods, **kwargs))

    def _rolled(
        self, window: Window, rows: Rows, expr: Expr, func: str, ddof: int = 1
    ) -> Expr:
        """Windows within the groups, each beside the row that it ends at."""
        keys = self._window_keys(rows)
        out = window.over(rows, expr, func, keys, ddof)
        return self._in_a_group(rows, out)

    def _in_a_group(self, rows: Rows, expr: Expr) -> Expr:
        """``expr``, missing for the rows that ``dropna`` leaves out."""
        tests = [
            key.is_not_null()
            for key in self._keys.values()
            if self._dropna and _may_miss(_dtype(rows, key))
        ]
        if not tests:
            return expr
        column = CaptureSeries(self._frame._session, None, rows, expr)
        return _missing_unless(tests, column)._plan()[1]

    @captured
    def ffill(self, limit: int | None = None) -> Any:
        return self._filled("ffill", limit)

    @captured
    def bfill(self, limit: int | None = None) -> Any:
        return self._filled("bfill", limit)

    def _filled(self, name: str, limit: object) -> Any:
        if limit is not None and (type(limit) is not int or limit < 1):
            raise Unsupported("a limit that is not a positive integer")
        rows, _ = self._plan()

        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            _refuse_objects(dtype)
            if _may_miss(dtype):
                expr = getattr(expr, name)(limit=limit).over(keys)
            return self._in_a_group(rows, expr)

        return self._windows(window)

    @captured
    def head(self, n: int = 5) -> Any:
        rows, columns = self._plan()
        if type(n) is not int or n < 0 or self._planned is not None:
            raise Unsupported("rows from the end, or keys that are not columns")
        keys = self._window_keys(rows)
        place = next(iter(self._keys.values())).row_number().over(keys)
        first = rows.as_column("place", place) <= n
        if self._dropna:
            for key in self._keys.values():
                if _may_miss(_dtype(rows, key)):
                    first = first & key.is_not_null()
        if self._selection is not None:
            columns = {name: columns[name] for name in _names(self._selection)}
        out = CaptureFrame(self._frame._session, *rows.filter(columns, first))
        return out[self._selection] if self._one_column() else out

    def _of_numbers(self) -> CaptureGroupBy:
        """This without the columns that ``numeric_only=True`` leaves out."""
        rows, columns = self._plan()
        if self._one_column():
            raise Unsupported("numeric_only for one column")
        dtypes = {name: _dtype(rows, columns[name]) for name in self._values()}
        return self[
            [
                name
                for name, dtype in dtypes.items()
                if dtype.is_numeric() or dtype.is_boolean()
            ]
        ]

    @captured
    def cumcount(self) -> Any:
        rows, _ = self._plan()
        keys = self._window_keys(rows)
        key = next(iter(self._keys.values()))
        rows_so_far = key.row_number().over(keys) - 1
        return CaptureSeries(self._frame._session, None, rows, rows_so_far)

    # --- one row for each group, or for each of its values ---

    @captured
    def quantile(self, q: Any = 0.5, interpolation: str = "linear") -> Any:
        return self._run("quantile", _quantile(q, interpolation))

    @captured
    def value_counts(
        self,
        normalize: bool = False,
        sort: bool = True,
        ascending: bool = False,
        dropna: bool = True,
        bins: None = None,
    ) -> Any:
        rows, columns = self._plan()
        if bins is not None:
            raise Unsupported("bins")
        values = {name: columns[name] for name in self._values()}
        if not self._sort:
            raise Unsupported("groups in another order")
        if not values or values.keys() & self._keys.keys():
            raise Unsupported("counts of a key")
        if any(
            isinstance(_dtype(rows, expr).to_pandas_dtype(), CategoricalDtype)
            for expr in (*self._keys.values(), *values.values())
        ):
            raise Unsupported("a categorical")
        index = RowIndex.of([*self._keys, *values])
        stored = dict(
            zip(index.columns, [*self._keys.values(), *values.values()], strict=True)
        )
        names = index.columns[: len(self._keys)]
        keys = self._split_missing(rows, {name: stored[name] for name in names})
        counted = {n: expr for n, expr in stored.items() if n not in names}
        if not dropna:
            counted = _split_missing(rows, counted)
        by = {**keys, **counted}
        counts = (
            rows.reading(stored.values())
            .select(
                *(as_output(expr, name) for name, expr in by.items()),
                lit(1).alias("one"),
            )
            .group_by(*by)
            .agg(col("one").count().alias("count"))
        )
        label = "proportion" if normalize else "count"
        value = col("count").cast(self._size_dtype())
        if normalize:
            value = col("count") / col("count").sum().over(list(keys))
            value = value.cast(_share_dtype(self._size_dtype()))
        counts = counts.select(*map(col, by), col("count"), value.alias("out"))
        order = {
            **dict.fromkeys(keys, False),
            **({"count": not ascending} if sort else {}),
        }
        counts = counts.sort(*order, descending=list(order.values()))
        counts = _join_missing(counts, by, rows, stored)
        session = self._frame._session
        if self._as_index:
            return CaptureSeries(
                session, label, Rows(counts, counts, index), col("out")
            )
        labels = {
            name: col(column)
            for name, column in zip(index.names, index.columns, strict=True)
        }
        if label in labels:
            raise Unsupported("counts named like a key")
        out = Rows(counts, counts, RANGE)
        return CaptureFrame(session, out, {**labels, label: col("out")})

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _AGGREGATES:

            def reduce(*args: Any, **kwargs: Any) -> Any:
                try:
                    if args or kwargs.keys() - {"numeric_only"}:
                        raise Unsupported("arguments")
                    if kwargs:
                        if kwargs["numeric_only"] is not True or name in _ANY_TYPE:
                            raise Unsupported("arguments")
                        return self._of_numbers()._run(name, name)
                    return self._run(name, name)
                except Exception as err:
                    why = (
                        str(err) if isinstance(err, Unsupported) else type(err).__name__
                    )
                    return self._fallback(name, why, args, kwargs)

            return reduce
        if name in self._frame.columns:
            return self[name]
        return lambda *args, **kwargs: self._fallback(
            name, "not captured", args, kwargs
        )

    def __len__(self) -> int:
        session = self._frame._session
        session._record("fallback", "GroupBy.__len__", "not captured")
        return len(self._eager_grouped())

    def __iter__(self) -> Iterator[Any]:
        session = self._frame._session
        session._record("fallback", "GroupBy.__iter__", "not captured")
        return iter(_EagerGroups(session, self._eager_grouped()))
