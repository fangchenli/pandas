"""Stand-ins for a Series."""

from __future__ import annotations

import contextlib
from dataclasses import replace
import functools
import operator
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas._libs.lib import no_default

from pandas.core.dtypes.dtypes import (
    BaseMaskedDtype,
    PeriodDtype,
)

from pandas import (
    NA,
    ArrowDtype,
    CategoricalDtype,
    Index,
    Series,
    StringDtype,
)
from pandas.api.types import (
    is_number,
    pandas_dtype,
)
from pandas.lazy.backends import text_reading as parse
from pandas.lazy.capture import (
    bins,
    categories,
    kinds,
    rowwise,
    unrun_labels,
    unrun_tables,
    unrun_wide,
)
from pandas.lazy.capture.accessors import Accessor
from pandas.lazy.capture.base import (
    EagerObject,
    Now,
    Proxy,
    SmallView,
    call_eager,
    captured,
    pipe_to,
    planned_method,
    take_rows,
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.file_objects import (
    holds_dates,
    holds_decimals,
)
from pandas.lazy.capture.indexing import Indexer
from pandas.lazy.capture.labels import table
from pandas.lazy.capture.later_errors import cast_here
from pandas.lazy.capture.numbered import (
    holds_numbers,
)
from pandas.lazy.capture.reductions import (
    REDUCTIONS,
    aggregated,
    check_rows,
    missing_where,
    quantile_of,
    ranks_over,
    reduce_by,
    refuse_objects,
    refuse_unranked,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    RowIndex,
    Rows,
    Unsupported,
    as_output,
    free_names,
    planned_dtype,
    reason,
    with_new_numbers,
)
from pandas.lazy.capture.small import (
    accessor_gives_planned_type,
    gives_planned_type,
    has_plain_types,
    is_small,
    same_rows,
)
from pandas.lazy.capture.totals import total_of
from pandas.lazy.capture.unique import is_unique
from pandas.lazy.capture.unrun import (
    UNRUN,
    ListOfUnknowns,
    RowOfTotals,
    Unknown,
)
from pandas.lazy.capture.unrun_filled import interpolated
from pandas.lazy.capture.unrun_text import as_category
from pandas.lazy.capture.values import (
    FLOAT64,
    MAX_LISTED,
    MAX_MAPPED,
    can_store,
    check_number,
    check_sort_kind,
    check_type,
    count_dtype,
    count_rows,
    dtype_of,
    fits,
    is_label,
    is_missing,
    is_object_boolean,
    is_scalar,
    is_whole,
    join_missing,
    level_numbers,
    literal,
    may_equal,
    may_miss,
    missing_value,
    refuse_numbered,
    replacements,
    share_dtype,
    split_missing,
    stored_as,
    stored_literal,
    stored_type,
    with_every_category,
)
from pandas.lazy.capture.windows import (
    CaptureRolling,
    Window,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
)

if TYPE_CHECKING:
    import builtins
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )
    from typing import Any

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.session import Session
    from pandas.lazy.types import LazyDtype


# Rows keep every column that was added to them. Code that makes one from a NumPy
# array in a loop goes on in eager pandas from here.
_MOST_ADDED = 32


class CaptureSeries(Proxy):
    """Stands in for a Series: an expression over ``Rows``, or a Series."""

    _kind = "Series"
    # the rows that eager pandas made this of, one value for each
    _made_of: Rows | None = None
    # the times and the freq, of periods that are written as text
    _periods: tuple[CaptureSeries, builtins.str] | None = None
    _is_new_text = False  # an expression that makes text, not a column yet
    _own_rows = False  # made for this Series, which came without a plan
    # For rows sorted by group: the levels before the labels of the rows they
    # were, those rows, and the values as a column of them.
    _home: tuple[int, Rows, Callable[[], Expr]] | None = None
    # For labels that pick rows: those rows, and what gives columns of them picked.
    _picks: tuple[Rows, Callable[[dict[Hashable, Expr]], Any]] | None = None
    pipe = pipe_to
    take = take_rows

    def __init__(
        self,
        session: Session,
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
            if rows.n_added >= _MOST_ADDED:
                return self._held
            with contextlib.suppress(Unsupported):
                check_type(values.dtype)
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

    def _named(self) -> Iterable[tuple[None, Expr]]:
        """As of a frame; the column is used whatever its name is."""
        return ((None, expr) for expr in self._expressions())

    def _parsed(
        self,
        what: builtins.str,
        read: Callable[[Series], Any],
        why: builtins.str = "text that may not be readable",
    ) -> Any:
        """What ``read`` makes of the values, beside them; None if it cannot."""
        kind = self._ready()
        out = read(self.to_pandas())
        if out is not None:
            self._session._record(kind, what, why)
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
            check_type(series.dtype)
            df = table([series], ["value"], series.index)
            self._rows, columns = Rows.of_frame(df)
            self._own_rows = True
            self._expr = columns["value"]
        return self._rows, self._expr

    def _dtype(self) -> LazyDtype:
        return dtype_of(*self._plan())

    def _has_gaps(self, step: builtins.str) -> bool:
        """Whether a value is missing, which takes a query."""
        rows, expr = self._plan()
        if not planned_dtype(rows, expr).nullable:
            return False
        self._session._record("run", step, "missing values in it?")
        return bool(rows.aggregate([expr.is_null().any()])[0])

    def _as_bool(self, step: builtins.str) -> CaptureSeries:
        """True, False and NaN of objects as the NumPy bools that eager has where
        none is missing, for a step that means something else with objects."""
        rows, expr = self._plan()
        if not is_object_boolean(rows, expr):
            return self
        if UNRUN.get():
            # nothing can be asked: NULL then, where eager raises an error
            return self._as_masked()
        if self._has_gaps(step):
            raise Unsupported("True, False and NaN in a column of objects")
        return self._with(expr.fill_null(False).cast(bool), self.name)

    def _as_masked(self) -> CaptureSeries:
        """True, False and NaN of objects as the masked booleans that a plan holds,
        for a step that gives eager's answer for both."""
        rows, expr = self._plan()
        if not is_object_boolean(rows, expr):
            return self
        return self._with(expr.cast("boolean"), self.name)

    def _become(self, eager: Series) -> None:
        self._lent = {}
        self._rows, self._expr, self._eager = None, None, eager
        self._picks = None
        self.name = eager.name

    def _at_hand(self) -> Series:
        eager = super()._at_hand()
        if eager.name is not self.name:
            eager = self._eager = eager.rename(self.name)
        return eager

    def _take_over(self, result: CaptureSeries) -> None:
        self._lent = {}
        self._rows, self._expr = result._rows, result._expr
        self._eager, self._picks = result._eager, result._picks
        self.name = result.name

    def _as_frame(self, name: Hashable = "value") -> CaptureFrame:
        """The plan of a frame of this one column."""
        rows, expr = self._plan()
        return kinds.frame(self._session, rows, {name: expr})

    def _of_frame(self, frame: CaptureFrame) -> CaptureSeries:
        """The column that a method made of ``_as_frame()``, with this name."""
        rows, columns = frame._plan()
        (expr,) = columns.values()
        return CaptureSeries(self._session, self.name, rows, expr)

    def _with(self, expr: Expr, name: Hashable) -> CaptureSeries:
        out = CaptureSeries(self._session, name, self._rows, expr)
        out._dtype()  # an expression the plan refuses fails here
        return out

    # --- results ---

    @timed
    def to_pandas(self, *, ignore_index: bool = False) -> Series:
        """The Series this stands for.

        ``ignore_index``: numbered from 0 instead of by the numbers that its
        rows had before (see ``capture``).
        """
        self._settle()
        if ignore_index:
            if self._eager is None:
                rows, expr = self._plan()
                numbered = rows.renumbered()
                if numbered is not rows:
                    out = CaptureSeries(self._session, self.name, numbered, expr)
                    return out.to_pandas()
            return with_new_numbers(self.to_pandas())
        if self._eager is None:
            rows, expr = self._plan()
            self._session._record("run", "Series", "result needed")
            self._eager = rows.collect({"value": expr})["value"]
        return self._eager.rename(self.name)

    @timed
    def __len__(self) -> int:
        if self._eager is not None:
            return len(self._eager)
        rows, _ = self._plan()
        if rows._count is None:
            self._session._record("run", "len", "result needed")
        return total_of(rows, None)

    @property
    def shape(self) -> tuple[int]:
        return (self.size,)

    @property
    def size(self) -> int:
        if UNRUN.get():
            return cast("int", self._plan()[0].unknown_count())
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
        if is_object_boolean(*self._plan()) and not UNRUN.get():
            if not self._has_gaps("Series.dtype"):
                return np.dtype(bool)  # objects only beside a missing value
        return stored_type(self._dtype())

    def __iter__(self) -> Iterator[object]:
        return iter(self.to_pandas() if self._eager is None else self._eager)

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
        check_type(values.dtype)
        if rows.n_added >= _MOST_ADDED:
            raise Unsupported("one more column beside many")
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
        refuse_numbered(self._dtype())
        return literal(other), self.name

    @captured
    def __getitem__(self, key: Any) -> Any:
        rows, expr = self._plan()
        if type(key) is slice and rows.has_ready(expr):
            self._session._record("direct", "Series[slice]", "the rows were ready")
            return wrap(self._session, self.to_pandas()[key])
        if type(key) is slice and (rows.index.kind == "range" or key == slice(None)):
            return self._through("__getitem__", key)
        if (isinstance(key, CaptureSeries) and key._rows is not rows) or (
            isinstance(key, np.ndarray) and key.dtype == bool
        ):
            frame = self._as_frame()
            if self._eager is not None:
                frame._eager = self._eager.to_frame("value")
            return self._of_frame(frame._filter_outside(key))
        if not isinstance(key, CaptureSeries):
            return Now(lambda: Indexer(self, "[]")._read(key))
        key = key._as_bool("Series.__getitem__")
        if not key._dtype().is_boolean():
            raise Unsupported("a key that is not a mask")
        # under its own name, by which the optimizer finds it (see ``isin``)
        name = expr._ir.name if isinstance(expr._ir, FieldRef) else "value"
        return self._of_frame(self._as_frame(name)._filter(key))

    @timed
    def __setitem__(self, key: Any, value: Any) -> None:
        if is_small(self, key, value) and same_rows(self._eager, key, value):
            self._at_once("__setitem__", (key, value), {})
            return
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
        self = self._as_bool("Series.__invert__")
        if not self._dtype().is_boolean():
            raise Unsupported("~ of a column that is not boolean")
        return self._with(~self._plan()[1], self.name)

    def __abs__(self) -> Any:
        return self.abs()

    @captured
    def __neg__(self) -> Any:
        if not holds_numbers(self._dtype()):
            raise Unsupported("- of a column that is not a number")
        return self._with(-self._plan()[1], self.name)

    @captured
    def round(self, decimals: int = 0) -> Any:
        if UNRUN.get():
            return self._rounded(decimals)
        return self._row_by_row("round", decimals)

    def _rounded(self, decimals: object) -> CaptureSeries:
        """``round`` as a plan."""
        dtype = self._dtype()
        if type(decimals) is not int or decimals < 0 or not holds_numbers(dtype):
            raise Unsupported("a number of decimals below 0, or for each row")
        if is_whole(dtype):
            return self
        return self._with(self._plan()[1].round(decimals), self.name)

    @captured
    def abs(self) -> Any:
        if isinstance(self._dtype().to_pandas_dtype(), CategoricalDtype):
            raise Unsupported("abs of a categorical")
        return self._with(abs(self._plan()[1]), self.name)

    @captured
    def isna(self) -> Any:
        return self._with(self._plan()[1].is_null(), self.name)

    @captured
    def notna(self) -> Any:
        return self._with(self._plan()[1].is_not_null(), self.name)

    isnull = isna
    notnull = notna

    def unique(self) -> Any:
        if UNRUN.get():
            return ListOfUnknowns(self)
        return self.__getattr__("unique")()

    def tolist(self) -> Any:
        if UNRUN.get():
            return ListOfUnknowns(self)
        return self.__getattr__("tolist")()

    to_list = tolist

    @captured
    def isin(self, values: Any) -> Any:
        if isinstance(values, (ListOfUnknowns, unrun_labels.Labels)):
            values = values.series
        if isinstance(values, (CaptureSeries, Series, Index, np.ndarray)):
            return self._is_among(values)
        items = list(values) if isinstance(values, (list, tuple, set, range)) else None
        if (
            items is None
            or any(isinstance(item, Unknown) for item in items)
            or not all(fits(self._dtype(), item) for item in items)
        ):
            raise Unsupported("values that are not a list of the column's type")
        return self._with(self._plan()[1].isin(items), self.name)

    def _is_among(self, values: Any) -> CaptureSeries:
        """Membership in the values of another column or array."""
        rows, expr = self._plan()
        if not isinstance(values, CaptureSeries) or values._rows is None:
            if getattr(values, "ndim", 1) != 1:
                raise Unsupported("values that are not one column")
            column = Series(unwrap(values)).to_frame("value").reset_index(drop=True)
            values = kinds.frame(self._session, eager=column)["value"]
            listed = self._is_listed(column["value"])
            if listed is not None:
                return listed
        source, value = values._plan()
        dtypes = self._dtype(), values._dtype()
        if dtypes[0].to_pandas_dtype() != dtypes[1].to_pandas_dtype():
            raise Unsupported("values of another type")
        masked = isinstance(dtypes[0].to_pandas_dtype(), BaseMaskedDtype)
        # (SQL's text pairs missing keys, so there it takes no look)
        missing_match = UNRUN.get() and not masked
        if (
            not missing_match
            and not masked
            and all(may_miss(dtype) for dtype in dtypes)
        ):
            # They match each other in eager, except in masked columns, and in
            # no join. Whether there are any takes a query.
            self._session._record("run", "Series.isin", "missing values among them?")
            if source.aggregate([value.is_null().any()])[0]:
                raise Unsupported("missing values among the values")
        name = value._ir.name if isinstance(value._ir, FieldRef) else "value"
        plan = source.reading([value]).select(as_output(value, name))
        if may_miss(dtypes[1]) and not missing_match:
            # a left join, unlike a semi join, pairs missing keys
            plan = plan.filter(col(name).is_not_null())
        test = rows.member(expr, plan)
        return self._with(test.cast("boolean") if masked else test, self.name)

    def _is_listed(self, values: Series) -> CaptureSeries | None:
        """Membership in values that are ready, if they are few enough to list."""
        dtype = self._dtype()
        if (
            len(values) > MAX_LISTED
            or values.dtype != dtype.to_pandas_dtype()
            or not (dtype.is_string() or values.dtype == np.int64)
            or not all(fits(dtype, value) for value in values.tolist())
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
    def interpolate(self, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:
            raise Unsupported("arguments of interpolate")
        rows, expr = self._plan()
        return self._with(interpolated(rows, expr, None), self.name)

    @captured
    def bfill(self) -> Any:
        return self._with(self._plan()[1].bfill(), self.name)

    @captured
    def replace(self, to_replace: Any, value: Any = no_default) -> Any:
        return self._replaced(replacements(to_replace, value))

    def _replaced(self, table: list[tuple[object, object]]) -> CaptureSeries:
        """Each old value of ``table`` as its new one, all at once."""
        rows, expr = self._plan()
        dtype = dtype_of(rows, expr)
        stored = dtype.to_pandas_dtype()
        if not (dtype.is_numeric() or dtype.is_string()) or (stored == object):
            if dtype.is_boolean() or dtype.is_datetime():
                if all(isinstance(old, str) for old, _ in table):
                    return self  # nothing there to replace
            raise Unsupported("a column that is not numbers or text")
        chosen: Any = None
        for old, new in table:
            missing = is_missing(old)
            if not missing and not may_equal(dtype, old):
                continue
            if is_missing(new):
                # None or NA can make a column of objects, and NaN is a number of
                # its own in some Arrow and masked columns
                if (
                    not isinstance(new, float)
                    or not (stored == "str" or getattr(stored, "kind", "") == "f")
                    or not isinstance(stored, (np.dtype, StringDtype))
                ):
                    raise Unsupported("a missing value of another type")
                then = missing_value(stored)
            elif can_store(dtype, new):
                then = literal(new)
            else:
                raise Unsupported("a replacement of another type")
            test = expr.is_null() if missing else expr == literal(old)
            chosen = (when if chosen is None else chosen.when)(test).then(then)
        if chosen is None:
            return self
        return self._with(chosen.otherwise(expr).cast(stored), self.name)

    @captured
    def agg(self, func: Any) -> Any:
        if isinstance(func, str) and func in REDUCTIONS:
            return self._value(func)
        return self._summed_up("agg", func)

    aggregate = agg

    @captured
    def describe(self, percentiles: Any = None) -> Any:
        if UNRUN.get():
            table = unrun_tables.described(self._as_frame("value"), percentiles)
            totals = dict(zip(table.labels, table.columns["value"], strict=True))
            return RowOfTotals(totals, self.name)
        if percentiles is not None:
            raise Unsupported("percentiles")
        return self._summed_up("describe")

    def _summed_up(self, method: builtins.str, *args: Any) -> Any:
        if UNRUN.get() and method == "agg" and type(args[0]) is list:
            return RowOfTotals({name: self.agg(name) for name in args[0]}, self.name)
        planned = planned_method(kinds.frame, method)
        out = planned(self._as_frame(), *args).to_pandas()["value"]
        return CaptureSeries(self._session, self.name, eager=out)

    @captured
    def between(self, left: Any, right: Any, inclusive: str = "both") -> Any:
        literal(left), literal(right)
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
            mine, given = self._dtype(), dtype_of(rows, other)
            if mine.to_pandas_dtype() == np.float64 and is_whole(given):
                other, given = other.cast("float64"), mine
            if given.to_pandas_dtype() != mine.to_pandas_dtype():
                raise Unsupported("values of another type")
            return self._with(expr.fill_null(other), self.name)
        if is_object_boolean(rows, expr) and type(value) in (bool, np.bool_):
            # booleans from here on: eager keeps the objects, which it has for
            # the missing values alone, and then takes ``~`` for one of numbers
            return self._with(
                expr.fill_null(literal(bool(value))).cast(bool), self.name
            )
        if not can_store(self._dtype(), value):
            raise Unsupported("a value of another type")
        return self._with(
            expr.fill_null(stored_literal(self._dtype(), value)), self.name
        )

    @captured
    def clip(self, lower: Any = None, upper: Any = None) -> Any:
        for bound in (lower, upper):
            if bound is not None:
                check_number(self._dtype(), bound)
        if isinstance(lower, Unknown) or isinstance(upper, Unknown):
            return self._clipped(lower, upper)
        if lower is not None and upper is not None and lower > upper:
            lower, upper = upper, lower  # as eager does
        return self._with(self._plan()[1].clip(lower, upper), self.name)

    def _clipped(self, lower: Any, upper: Any) -> Any:
        """``clip``, where only the rows can tell a bound."""
        if lower is not None and upper is not None:
            raise Unsupported("two bounds, of which either may be the lower one")
        value = self._plan()[1]
        bound = literal(upper if lower is None else lower)
        beyond = value > bound if lower is None else value < bound
        return self._with(when(beyond).then(bound).otherwise(value), self.name)

    @captured
    def where(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=True)

    @captured
    def mask(self, cond: Any, other: Any = None) -> Any:
        return self._choose(cond, other, keep=False)

    def _looked_up(self, table: CaptureSeries) -> CaptureSeries:
        """``map`` with a column by its labels."""
        there, value = table._plan()
        if there.index.kind != "columns" or len(there.index.columns) != 1:
            raise Unsupported("a table without a column of labels")
        rows, key = self._plan()
        label = col(there.index.columns[0])
        plan = there.reading([label, value]).select(
            label.alias("key"), as_output(value, "value")
        )
        dtypes = plan.schema["key"], self._dtype()
        if dtypes[0].to_pandas_dtype() != dtypes[1].to_pandas_dtype():
            raise Unsupported("labels of another type")
        if is_unique(plan._plan, {"key"}):
            found = col(rows.add("found", rows.found_in(key, plan)))
            return self._with(found, self.name)
        dtype = replace(plan.schema["value"], nullable=True)
        call = Call("lookup", (key._ir,), {"table": plan._plan, "dtype": dtype})
        return self._with(Expr(call), self.name)

    def _choose(self, cond: object, other: object, *, keep: bool) -> CaptureSeries:
        """This column where ``cond`` is ``keep``, else ``other``."""
        rows, expr = self._plan()
        dtype = self._dtype()
        if not isinstance(cond, CaptureSeries) or cond._rows is not rows:
            raise Unsupported("a condition from other rows")
        if not cond._dtype().is_boolean() or cond._dtype().nullable:
            raise Unsupported("a condition that is not true or false")
        if not (dtype.is_numeric() or dtype.is_string() or dtype.objects):
            raise Unsupported("a column that is not numbers or text")
        test = cond._plan()[1]
        stored = dtype.to_pandas_dtype()
        if isinstance(other, CaptureSeries):
            if other._plan()[0] is not rows or (
                other._dtype().to_pandas_dtype() != dtype.to_pandas_dtype()
                or other._dtype().objects != dtype.objects
            ):
                raise Unsupported("replacements of other rows or another type")
            value = other._plan()[1]
        elif is_missing(other):
            if dtype.objects is not None:
                chosen = when(test if keep else ~test).then(expr).otherwise(None)
                return self._with(chosen, self.name)
            if UNRUN.get() and isinstance(stored, np.dtype) and stored.kind in "iu":
                # (eager pandas keeps the type if no row is left out)
                expr, stored = expr.cast(FLOAT64), FLOAT64
            elif not (dtype.is_string() or getattr(stored, "kind", "") == "f"):
                raise Unsupported("a type without missing values")
            value = missing_value(stored)
        elif can_store(dtype, other):
            value = stored_literal(dtype, other)
        elif holds_decimals(dtype):
            raise Unsupported(
                "a replacement beside decimals that is none: use a whole number or a "
                "Decimal, or column.astype(float) first"
            )
        else:
            raise Unsupported("a replacement of another type")
        first, second = (expr, value) if keep else (value, expr)
        chosen = when(test).then(first).otherwise(second)
        if dtype.is_string():
            schema = rows.reading([chosen]).schema
            return self._with(stored_as(chosen, stored, schema), self.name)
        if dtype.objects is not None:
            return self._with(chosen, self.name)
        return self._with(chosen.cast(stored), self.name)

    @captured
    def drop_duplicates(
        self, *, keep: Any = "first", ignore_index: bool = False
    ) -> Any:
        return self._through("drop_duplicates", keep=keep, ignore_index=ignore_index)

    @captured
    def duplicated(self, keep: Any = "first") -> Any:
        repeats = self._as_frame()._repeats(["value"], keep)
        return self._with(repeats, self.name)

    @captured
    def sort_index(
        self, *, ascending: bool = True, kind: builtins.str = "stable"
    ) -> Any:
        check_sort_kind(kind)
        return self._through("sort_index", ascending=ascending)

    @property
    @timed
    def index(self) -> Index:
        if UNRUN.get():
            return cast("Index", unrun_labels.Labels(self))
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
        refuse_objects(self._dtype())

    @captured
    def cumsum(self) -> Any:
        if not holds_numbers(self._dtype()):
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
        if (dtype == "category" and not UNRUN.get()) or isinstance(
            dtype, CategoricalDtype
        ):
            return self._parsed(
                "Series.astype",
                lambda values: categories.of_values(values, dtype),
                "the categories of the values",
            )
        if is_object_boolean(*self._plan()):
            if dtype is bool or (
                isinstance(dtype, (str, np.dtype)) and dtype == "bool"
            ):
                # a missing value is True, as for any object that is not empty
                filled = self._plan()[1].fill_null(lit(True))
                return self._with(filled.cast(bool), self.name)
            if isinstance(dtype, str) and dtype == "boolean":
                return self._as_masked()
            raise Unsupported(f"astype({dtype!r}) of True, False and NaN")
        have = self._dtype()
        if dtype is bool and have.to_pandas_dtype() == bool:
            return self._with(self._plan()[1], self.name)
        if (
            not UNRUN.get()
            and isinstance(self.dtype, CategoricalDtype)
            and (dtype is str or dtype == "str")
        ):
            out = self._parsed("Series.astype", categories.as_text)
            if out is not None:
                return out
        if UNRUN.get():
            return self._cast_unrun(have, dtype)
        want = (
            np.dtype(dtype)
            if dtype in (int, float)
            or (isinstance(dtype, (str, np.dtype)) and dtype != "category")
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
            # which can fail, and then has to at this line
            return self._row_by_row("astype", want)
        return self._with(self._plan()[1].cast(want), self.name)

    def _cast_unrun(self, have: LazyDtype, dtype: Any) -> CaptureSeries:
        """``astype`` as a plan. A value that cannot be cast is an error when the query
        runs; a database raises too, or gives NULL."""
        old = have.to_pandas_dtype()
        if not isinstance(dtype, type) and dtype == old:
            return self
        if have.objects is not None:
            return self._objects_as(have, dtype)
        numbers = have.categorical is None and (have.is_numeric() or have.is_boolean())
        whole = numbers and np.dtype(have.numpy_dtype).kind in "iu"
        if dtype is str or (isinstance(dtype, str) and dtype == "str"):
            if have.categorical is not None:
                return self._with(self._plan()[1].cast("str"), self.name)
            if have.is_string():
                return self
            if not whole:
                raise Unsupported(f"text of values of type {old}")
            return self._with(self._plan()[1].cast("str"), self.name)
        if dtype == "category" and have.is_string():
            if have.categorical is not None or old == object:
                return self  # (they are categories)
            return self._with(as_category(self._plan()[1]), self.name)
        if have.categorical is not None and is_text(dtype):
            return self._with(self._plan()[1].cast(dtype), self.name)
        try:
            want = pandas_dtype(dtype)
        except TypeError as err:
            raise Unsupported(f"astype({dtype!r}): {err}") from None
        if isinstance(want, np.dtype) and want.kind == "M" and have.is_datetime():
            zone = getattr(getattr(old, "pyarrow_dtype", old), "tz", None)
            if zone is None:
                return self._with(self._plan()[1].cast(want), self.name)
        masked = isinstance(want, BaseMaskedDtype)
        if not (
            (masked and numbers and (want.kind != "b" or have.is_boolean()))
            or (isinstance(want, np.dtype) and want.kind in "iuf")
            or (want == bool and whole and not may_miss(have))
        ) or not (numbers or have.is_string()):
            raise Unsupported(f"astype({dtype!r}) from {old}")
        return self._with(cast_here(self._plan()[1], want, "astype"), self.name)

    def _objects_as(self, have: LazyDtype, dtype: Any) -> CaptureSeries:
        """``astype`` of decimals or dates, as a plan."""
        try:
            want = pandas_dtype(dtype)
        except TypeError as err:
            raise Unsupported(f"astype({dtype!r}): {err}") from None
        number = want.kind in "iuf" and isinstance(want, (np.dtype, BaseMaskedDtype))
        if holds_decimals(have) and number:
            return self._with(cast_here(self._plan()[1], want, "astype"), self.name)
        if holds_dates(have) and (
            (isinstance(want, np.dtype) and want.kind == "M") or want == "str"
        ):
            return self._with(self._plan()[1].cast(want), self.name)
        raise Unsupported(f"astype({dtype!r}) of a column of {have.objects} objects")

    def rename(self, index: Any = None, **kwargs: Any) -> Any:
        if kwargs or not (index is None or isinstance(index, str)):
            return self._fallback("rename", "arguments", (index,), kwargs)
        return CaptureSeries(self._session, index, self._rows, self._expr, self._eager)

    @property
    def str(self) -> Accessor:
        return self._accessor("str")

    @property
    def dt(self) -> Accessor:
        return self._accessor("dt")

    def _accessor(self, name: builtins.str) -> Any:
        """``.str`` or ``.dt``: of eager pandas if there are few rows."""
        planned = Accessor(self, name)
        if (
            self._periods is None
            and is_small(self)
            and len(self._eager)
            and has_plain_types(self._eager)
        ):
            eager = getattr(self._at_hand(), name)
            return SmallView(self, eager, lambda: planned, accessor_gives_planned_type)
        return planned

    @property
    def cat(self) -> categories.CategoryAccessor:
        if not isinstance(self.dtype, CategoricalDtype):
            return self.to_pandas().cat  # which raises
        return categories.CategoryAccessor(self)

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
        refuse_unranked(dtype_of(rows, value))
        if method == "first":
            value = rows.as_column("ranked", value)
        ranks = ranks_over(value, [], method, ascending, na_option, pct)
        return self._with(ranks, self.name)

    # --- to one value, or to other rows ---

    @captured
    def quantile(self, q: Any = 0.5, interpolation: builtins.str = "linear") -> Any:
        if isinstance(q, (list, tuple, np.ndarray)) and len(q):
            return self._quantiles([quantile_of(one, interpolation) for one in q])
        return self._value(quantile_of(q, interpolation))

    @captured
    def item(self) -> Any:
        """The value of the one row; a database raises if there are more."""
        rows, expr = self._plan()
        if not UNRUN.get():
            raise Unsupported("a value that is needed at once")
        one = self._as_frame()._derived(lambda ldf: ldf)
        rows, columns = one._plan()
        return rows.unknown(columns["value"])

    def _quantiles(self, places: list[float]) -> Any:
        if UNRUN.get():
            return RowOfTotals(
                {place: self.quantile(place) for place in places}, self.name
            )
        rows, expr = self._plan()
        if self._dtype().to_pandas_dtype() not in (np.float64, np.int64):
            raise Unsupported("several quantiles of another type")
        reduced = [reduce_by(rows, expr, place) for place in places]
        self._session._record("run", "Series.quantile", "result needed")
        values = rows.aggregate(reduced)
        eager = Series(values, index=Index(places), name=self.name, dtype="float64")
        return CaptureSeries(self._session, self.name, eager=eager)

    def _value(self, func: builtins.str | float) -> Any:
        if self._made_of is not None and not isinstance(func, float):
            # ready, and needs no column of the rows that it was made of
            self._session._record("direct", f"Series.{func}", "the values were ready")
            return getattr(self.to_pandas(), func)()
        rows, expr = self._plan()
        if UNRUN.get() and isinstance(func, float) and self._dtype().is_datetime():
            return Now(lambda: rows.unknown(aggregated(expr, func)))
        reduced = reduce_by(rows, expr, func)
        if UNRUN.get():
            return Now(lambda: rows.unknown(reduced))
        name = "quantile" if isinstance(func, float) else func
        self._session._record("run", f"Series.{name}", "result needed")
        return Now(lambda: total_of(rows, reduced))

    def to_frame(self, name: Any = no_default) -> Any:
        if is_small(self):
            return self._at_once("to_frame", (), {"name": name})
        label = self.name if name is no_default else name
        try:
            if not is_label(label):
                raise Unsupported("arguments")
            return self._as_frame(label)
        except Unsupported as err:
            return self._fallback("to_frame", str(err), (), {"name": name})

    @captured
    def reset_index(
        self, level: Any = None, *, drop: bool = False, name: Any = None
    ) -> Any:
        label = self.name if name is None else name
        label = 0 if label is None else label  # as eager calls it
        rows, _ = self._plan()
        if drop:
            series = self._of_frame(self._as_frame().reset_index(level, drop=True))
            if self._home is not None and self._home[0]:
                before, home, moved = self._home
                if level_numbers(rows, level) == [*range(before)]:
                    series._home = 0, home, moved
            return series
        if not is_label(label):
            raise Unsupported("a Series without a name")
        return self._as_frame(label).reset_index(level)

    @captured
    def droplevel(self, level: Any) -> Any:
        if len(level_numbers(self._plan()[0], level)) == self._plan()[0].n_levels:
            raise Unsupported("no level left")
        return self.reset_index(level, drop=True)

    @captured
    def unstack(
        self, level: Any = -1, fill_value: Any = None, sort: bool = True
    ) -> Any:
        """The labels become columns, so this takes the values; eager pandas
        lays them out, and a plan can start from the result."""
        self._plan()
        if UNRUN.get():
            return unrun_wide.unstack(self, level, fill_value, sort)

        def lay_out() -> Any:
            self._compute_rows()
            wide = self.to_pandas().unstack(level, fill_value, sort)
            return wrap(self._session, wide)

        return Now(lay_out)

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
        return self._of_frame(self._as_frame()._slice(start, length))

    @captured
    def rename_axis(self, mapper: Any) -> Any:
        return self._through("rename_axis", mapper)

    @captured
    def sort_values(
        self, *, ascending: bool = True, kind: builtins.str = "stable"
    ) -> Any:
        check_sort_kind(kind)
        return self._through("sort_values", "value", ascending=ascending)

    @captured
    def dropna(self, *, axis: Any = 0, how: Any = None, **kwargs: Any) -> Any:
        known = axis in (0, "index") and how in (None, "any", "all")
        if not known or not kwargs.keys() <= {"ignore_index"}:
            raise Unsupported("arguments")
        return self._through("dropna", **kwargs)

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
        planned = planned_method(kinds.frame, method)
        return self._of_frame(planned(self._as_frame(), *args, **kwargs))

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
        index = RowIndex.of([self.name])
        of_all = isinstance(self.dtype, CategoricalDtype)
        if of_all and rows.has_ready(expr):
            # one count of small numbers, which no plan does for less
            self._session._record("direct", "Series.value_counts", "a categorical")
            eager = self.to_pandas().value_counts(
                normalize=normalize, sort=sort, ascending=ascending, dropna=dropna
            )
            return wrap(self._session, eager)
        if of_all and not dropna and may_miss(self._dtype()):
            raise Unsupported("missing values beside every category")
        stored = {index.columns[0]: expr}
        by = stored if dropna else split_missing(rows, stored)
        counts = count_rows(rows, by)
        if dropna and may_miss(dtype_of(rows, expr)):
            counts = counts.filter(col(index.columns[0]).is_not_null())
        planned = self._dtype().to_pandas_dtype()
        if isinstance(planned, CategoricalDtype):
            counts = with_every_category(counts, index.columns[0], planned)
        name, count = (
            "count",
            stored_as(col("count"), count_dtype(self.dtype), counts.schema),
        )
        if normalize:
            name, count = "proportion", col("count") / col("count").sum()
            count = count.cast(share_dtype(count_dtype(self.dtype)))
        counts = counts.select(*map(col, by), col("count"), count.alias("out"))
        if sort:
            counts = counts.sort("count", descending=not ascending)
        counts = join_missing(counts, by, rows, stored)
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
        if UNRUN.get() and isinstance(func, CaptureSeries):
            return self._looked_up(func)
        stored = self._dtype().to_pandas_dtype()
        if isinstance(func, (CaptureSeries, Series)) and len(func) <= MAX_MAPPED:
            table = unwrap(func)
            if not table.index.is_unique or table.index.hasnans:
                raise Unsupported("a table with a label twice, or a missing one")
            if table.dtype not in ("str", np.int64, np.float64):
                raise Unsupported("a table of another type")
            func = dict(zip(table.index.tolist(), table.tolist(), strict=True))
        if type(func) is not dict or not 0 < len(func) <= MAX_MAPPED:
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
            else is_scalar(key)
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
        if UNRUN.get():
            return self._with(missing_where(trouble, out), self.name)
        result = self._with(out, self.name)
        check_rows(rows, trouble)
        return result

    @captured
    def resample(self, rule: Any, **kwargs: Any) -> Any:
        rows, expr = self._plan()
        name = "value" if self.name is None else self.name
        if not is_label(name):
            raise Unsupported("a name that is not a label")
        frame = kinds.frame(self._session, rows, {name: expr})
        return bins.resample(self, frame, rule, kwargs)[name]

    @timed
    def groupby(self, by: Any = None, **kwargs: Any) -> Any:
        if is_small(self, by, kwargs) and gives_planned_type(
            self, "groupby", (by,), kwargs
        ):
            return self._at_once("groupby", (by,), kwargs)
        return self._grouped(by, **kwargs)

    def _grouped(self, by: Any = None, **kwargs: Any) -> Any:
        items = by if isinstance(by, list) else [by]
        if self.name is None and (by is not None or "level" in kwargs):
            index = self._eager.index if self._rows is None else self._rows.index
            taken = {*index.names}
            for item in items:
                label = getattr(item, "name", item)
                taken |= {label} if is_label(label) else set()
            name = next(free_names("value", taken))
            return Unnamed(self.rename(name).groupby(by, **kwargs), name)
        if not is_label(self.name) or any(
            is_label(item) and item == self.name for item in items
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
            frame = kinds.frame(self._session, rows, {self.name: expr})
            grouped = planned_method(kinds.frame, "groupby")(frame, by, **kwargs)
        except REFUSALS as err:
            why = reason(err)
            return self._fallback("groupby", why, (by,), kwargs)
        return grouped[self.name]


class Unnamed:
    """The groups of a Series without a name, which has one in the plan."""

    def __init__(self, grouped: Any, name: Hashable) -> None:
        self._grouped = grouped
        self._name = name

    def _restored(self, out: Any) -> Any:
        if isinstance(out, CaptureSeries):
            return out.rename(None) if out.name == self._name else out
        if isinstance(
            out, (kinds.groupby, CaptureRolling, bins.CaptureBins, EagerObject)
        ):
            return Unnamed(out, self._name)
        return out

    def __getattr__(self, attr: builtins.str) -> Any:
        value = getattr(self._grouped, attr)
        if attr.startswith("_") or not callable(value):
            return self._restored(value)
        return lambda *args, **kwargs: self._restored(value(*args, **kwargs))

    def __iter__(self) -> Iterator[Any]:
        for label, part in self._grouped:
            yield label, self._restored(part)

    def __len__(self) -> int:
        return len(self._grouped)


class Strict(CaptureSeries):
    """A column whose steps are planned or fail: none runs in eager pandas."""

    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        raise Unsupported(why)


class SplitText(CaptureSeries):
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
    def str(self) -> Accessor:
        return Accessor(self, "str") if self._lists is not None else _OfPieces(self)


class _OfPieces(Accessor):
    """``.str`` of text that was split."""

    def __init__(self, series: SplitText) -> None:
        super().__init__(series, "str")
        self._split_text = series

    def __getattr__(self, name: str) -> Any:
        return self._get if name == "get" else super().__getattr__(name)

    def _get(self, i: Any) -> Any:
        if type(i) is not int:
            return Accessor(self._series, "str")._eager("get")(i)
        split = self._split_text
        out = split._pieces.get(i).rename(split.name)
        return wrap(split._session, out, split._made_from)

    def __getitem__(self, key: Any) -> Any:
        if type(key) is int:
            return self._get(key)
        return super().__getitem__(key)


def missing_unless(tests: list[Expr], column: CaptureSeries) -> CaptureSeries:
    """``column`` where every test holds, else a missing value of its storage."""
    if not tests:
        return column
    dtype = column._dtype().to_pandas_dtype()
    if isinstance(dtype, np.dtype) and dtype.kind != "f":
        raise Unsupported("rows without a group, in a type without missing values")
    test = functools.reduce(operator.and_, tests)
    chosen = when(test).then(column._plan()[1]).otherwise(missing_value(dtype))
    return column._with(chosen.cast(dtype), column.name)


kinds.series = CaptureSeries

kinds.split_text = SplitText


def is_text(dtype: object) -> bool:
    """Whether ``dtype`` is one of the types of text."""
    return isinstance(dtype, StringDtype) or (
        isinstance(dtype, ArrowDtype) and dtype.type is str
    )
