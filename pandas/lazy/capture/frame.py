"""A stand-in for a DataFrame."""

from __future__ import annotations

import ast
import contextlib
import functools
import operator
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas._libs.lib import no_default

from pandas import (
    CategoricalDtype,
    DataFrame,
    Grouper,
    Index,
    Series,
    StringDtype,
    concat,
)
from pandas.api import types as api
from pandas.api.types import (
    is_integer,
    is_list_like,
)
from pandas.core.methods.describe import reorder_columns
from pandas.lazy.backends.text_reading import text_of_array
from pandas.lazy.capture import (
    bins,
    joins,
    kinds,
    query as text,
    rowwise,
    unrun_labels,
    unrun_tables,
)
from pandas.lazy.capture.base import (
    Naming,
    Now,
    Proxy,
    call_eager,
    captured,
    column_beside,
    pipe_to,
    planned_method,
    take_rows,
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.correlations import (
    correlations,
    on_threads,
)
from pandas.lazy.capture.group_keys import Keys
from pandas.lazy.capture.indexing import Indexer
from pandas.lazy.capture.labels import index_of
from pandas.lazy.capture.numbered import (
    holds_numbers,
)
from pandas.lazy.capture.reductions import (
    REDUCTIONS,
    check_rows,
    missing_where,
    reduce_by,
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
    stored_names,
    with_new_numbers,
)
from pandas.lazy.capture.running import share_statistics
from pandas.lazy.capture.series import (
    CaptureSeries,
    Strict,
)
from pandas.lazy.capture.small import (
    is_small,
    same_rows,
)
from pandas.lazy.capture.totals import total_of
from pandas.lazy.capture.unrun import (
    UNRUN,
    ByPosition,
    RowOfTotals,
)
from pandas.lazy.capture.unrun_text import Parts
from pandas.lazy.capture.values import (
    DESCRIBED,
    QUANTILES,
    MissingColumn,
    as_names,
    check_sort_kind,
    check_stored,
    dtype_of,
    first_and_length,
    is_a_name,
    is_label,
    is_object_boolean,
    is_scalar,
    level_numbers,
    literal,
    may_equal,
    may_miss,
    name_of,
    numbers_of,
    numbers_only,
    replacements,
    sample_frame,
    split_missing,
    stored_type,
)
from pandas.lazy.capture.windows import (
    CaptureRolling,
    Window,
)
from pandas.lazy.expr import (
    lit,
    when,
)
from pandas.lazy.ir import FieldRef

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )
    from typing import Any

    from pandas.lazy.capture.session import Session
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.plan import JoinHow


# Rows keep each column that was ever added to them, for expressions over it.
# A frame with as many leaves them and starts a plan from its values.
_MAX_ADDED = 30


class CaptureFrame(Proxy):
    """Stands in for a DataFrame.

    Holds a finished DataFrame, or named expressions over ``Rows``, or both
    once a planned frame has been computed.
    """

    _kind = "DataFrame"
    pipe = pipe_to
    take = take_rows

    def __init__(
        self,
        session: Session,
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
        self._columns_name = None if eager is None else name_of(eager.columns)
        self._may_plan_names = False
        if eager is not None and self._eager is not None:
            share_statistics(eager, self._eager)

    def _expressions(self) -> Iterable[Expr]:
        return self._columns.values()

    def _named(self) -> Iterable[tuple[Hashable, Expr]]:
        """The columns with the names that code picks them by."""
        return self._columns.items()

    def _plan(self) -> tuple[Rows, dict[Hashable, Expr]]:
        """The frame as expressions over rows; starts a plan if it has none."""
        self._settle()
        if (
            self._columns_name is not None
            and not self._may_plan_names
            and not UNRUN.get()
        ):
            raise Unsupported("columns that have a name")
        if self._rows is None:
            df = self._eager
            assert df is not None
            labels = df.columns
            if not all(is_label(label) for label in labels):
                raise Unsupported("column labels that are not strings or integers")
            if len(labels) == 0 or not labels.is_unique:
                raise Unsupported("no columns, or one label twice")
            if labels.dtype != index_of(labels.tolist()).dtype:
                # as ``unstack`` makes them of categories, or of Arrow text
                raise Unsupported("column labels of a type of their own")
            if df.attrs:
                raise Unsupported("attrs")
            if not df.flags.allows_duplicate_labels:
                raise Unsupported("labels that must be unique")
            if type(df) is not DataFrame:
                raise Unsupported("a subclass of DataFrame")
            check_stored(df)
            self._rows, self._columns = Rows.of_frame(df)
        return self._rows, self._columns

    def _name_columns(self, name: Hashable) -> None:
        self._columns_name = name
        if self._eager is not None:
            self._eager.columns = self._eager.columns.rename(name)

    def _become(self, eager: DataFrame) -> None:
        self._lent = {}
        self._columns_name = name_of(eager.columns)
        self._rows, self._columns, self._eager = None, {}, eager

    def _take_over(self, result: CaptureFrame) -> None:
        self._lent = {}
        self._columns_name = result._columns_name
        self._rows, self._columns = result._rows, dict(result._columns)
        self._eager = result._eager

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

    @timed
    def to_pandas(self, *, ignore_index: bool = False) -> DataFrame:
        """The DataFrame this stands for.

        ``ignore_index``: numbered from 0 instead of by the numbers that its
        rows had before (see ``capture``).
        """
        self._settle()
        if ignore_index:
            if self._eager is None:
                assert self._rows is not None
                rows = self._rows.renumbered()
                if rows is not self._rows:
                    out = CaptureFrame(self._session, rows, self._columns)
                    out._columns_name = self._columns_name
                    return out.to_pandas()
            return with_new_numbers(self.to_pandas())
        if self._eager is None:
            assert self._rows is not None
            self._session._record("run", "DataFrame", "result needed")
            self._eager = self._rows.collect(self._columns)
            if self._columns_name is not None:
                self._name_columns(self._columns_name)
        return self._eager.copy(deep=False)

    @timed
    def __len__(self) -> int:
        if self._eager is not None:
            return len(self._eager)
        assert self._rows is not None
        if self._rows._count is None:
            self._session._record("run", "len", "result needed")
        return total_of(self._rows, None)

    @property
    def columns(self) -> Index:
        self._settle()
        if self._rows is None:
            assert self._eager is not None
            return self._lend("columns", self._eager.columns.view())
        return self._lend("columns", index_of(self._columns, self._columns_name))

    @columns.setter
    def columns(self, labels: Any) -> None:
        names = list(labels)
        eager = self._eager
        if self._rows is not None and (
            type(labels) in (list, Index)
            and getattr(labels, "name", None) is None
            and len(names) == len(self._columns)
            and len(set(names)) == len(names)
            and all(is_label(n) for n in names)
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
    @timed
    def index(self) -> Index:
        if UNRUN.get():
            return cast("Index", unrun_labels.Labels(self))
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
        if UNRUN.get():
            return cast("int", self._plan()[0].unknown_count()), len(self.columns)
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
        gaps = [
            expr.is_null().any()
            for expr in self._columns.values()
            if planned_dtype(self._rows, expr).object_in_eager
            and planned_dtype(self._rows, expr).nullable
        ]
        if len(gaps) > 1 and not UNRUN.get():
            # one query for all: each column then knows its answer
            self._rows.aggregate(gaps)
        types = {
            name: CaptureSeries(self._session, name, self._rows, expr).dtype
            if is_object_boolean(self._rows, expr)
            else stored_type(dtype_of(self._rows, expr))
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
        if (
            not name.startswith("__")
            and "_columns" in vars(self)
            and not hasattr(DataFrame, name)
            and name not in ("_mgr", "_flags", "_attrs")
            and name in self.columns
        ):
            return self[name]  # such as ``_merge``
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
            is_label(name) and name in self._columns for name in names
        )

    def _filter(self, mask: CaptureSeries) -> CaptureFrame:
        return self._filtered(mask._plan()[1])

    def _filter_outside(self, mask: CaptureSeries | np.ndarray) -> CaptureFrame:
        """Filtered by a mask of other rows, or by an array."""
        if self._eager is None:
            raise Unsupported("a mask from other rows")
        df = self._eager
        values = unwrap(mask)
        if kinds.is_real_series(values):
            if not values.index.equals(df.index):
                raise Unsupported("a mask with other labels")
            values = values.array
        if len(values) != len(df):
            raise Unsupported("a mask of another length")
        name = next(free_names("mask ", df.columns))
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
            if key._rows is self._rows and self._rows is not None:
                key = key._as_bool("DataFrame.__getitem__")
            if not self._can_filter(key):
                return self._filter_outside(key)
            return self._filter(key)
        rows, columns = self._plan()
        if isinstance(key, np.ndarray) and key.dtype == bool:
            return self._filter_outside(key)
        if type(key) is slice:
            # by position, unless the labels are of a kind that eager reads
            if rows.index.kind != "range" and not key == slice(None):
                return Now(lambda: Indexer(self, "[]")._read(key))
            return self._slice(*first_and_length(key, self))
        if is_label(key):
            if key not in columns:
                raise MissingColumn(key)
            return CaptureSeries(self._session, key, rows, columns[key])
        if type(key) is list:
            names = as_names(key)
            missing = [name for name in names if name not in columns]
            if missing:
                raise MissingColumn(f"{missing} not in index")
            if len(set(names)) != len(names):
                raise Unsupported("a column taken twice")
            return CaptureFrame(self._session, rows, {n: columns[n] for n in names})
        raise Unsupported(f"key of type {type(key).__name__}")

    @timed
    def __setitem__(self, key: Any, value: Any) -> None:
        if is_small(self, key, value) and same_rows(self._eager, key, value):
            self._at_once("__setitem__", (key, value), {})
            return
        try:
            with Naming.of("__setitem__", self):
                rows, columns = self._plan()
                if isinstance(key, list) and isinstance(value, Parts):
                    for at, label in enumerate(key):
                        self[label] = value[at]
                    return
                if UNRUN.get() and isinstance(key, list):
                    self._set_columns(key, value)
                    return
                if not is_label(key):
                    raise Unsupported("a key that is not a column name")
                if isinstance(value, ByPosition):
                    value = value.beside(rows)
                if isinstance(value, CaptureSeries) and value._rows is rows:
                    expr = value._plan()[1]
                elif is_scalar(value):
                    expr = literal(value)
                elif (moved := column_beside(value, rows)) is not None:
                    expr = moved
                else:
                    expr = self._attached(key, value)
                if not isinstance(expr._ir, FieldRef):
                    expr = col(rows.add(str(key), expr))
        except REFUSALS as err:
            why = reason(err)
            if self._eager is None:
                self._session._record("fallback", "DataFrame[] =", why)
            else:
                self._direct("DataFrame[] =")
            eager = self.to_pandas()
            eager[unwrap(key)] = text_of_array(unwrap(value))
            self._become(eager)
            return
        self._columns = {**columns, key: expr}
        self._eager = None
        if key in columns and rows.n_added > _MAX_ADDED and not UNRUN.get():
            # a loop that writes one column again and again
            self._become(self.to_pandas())

    @timed
    def _set_columns(self, names: list[Any], value: Any) -> None:
        """``df[["a", "b"]] = ...``: by position, whatever the names of ``value``."""
        rows, columns = self._plan()
        if len({*names}) < len(names) or not all(map(is_label, names)):
            raise Unsupported("keys that are not column names")
        exprs: list[Any]
        if api.is_scalar(value):  # (also a missing value)
            exprs = [value] * len(names)
        elif isinstance(value, CaptureFrame) and value._plan()[0] is rows:
            given = value._plan()[1].values()
            if len(given) != len(names):
                raise Unsupported("another number of columns")
            exprs = [CaptureSeries(self._session, None, rows, expr) for expr in given]
        else:
            raise Unsupported("columns of other rows")
        for name, one in zip(names, exprs, strict=True):
            self[name] = one

    def _attached(self, key: Hashable, value: Any) -> Expr:
        """A column that eager pandas makes of ``value`` for the labels here."""
        rows, _ = self._plan()
        if UNRUN.get() and isinstance(value, CaptureSeries):
            return unrun_labels.beside(rows, value)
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
        column[key] = text_of_array(unwrap(value))
        check_stored(column)
        return rows.attach(str(key), column[key])

    def __delitem__(self, key: Any) -> None:
        self.pop(key)

    @captured
    def pop(self, item: Any) -> Any:
        out = planned_method(CaptureFrame, "__getitem__")(self, item)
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
    def drop(
        self,
        labels: Any = None,
        *,
        axis: Any = 0,
        index: Any = None,
        columns: Any = None,
    ) -> Any:
        if labels is not None and index is None and columns is None:
            if axis in (1, "columns"):
                columns, labels = labels, None
            elif axis in (0, "index"):
                index, labels = labels, None
        if labels is not None or (index is None) == (columns is None):
            raise Unsupported("dropping rows and columns")
        if index is not None:
            return self._without_labels(index)
        gone = as_names(list(columns) if isinstance(columns, Index) else columns)
        rows, mine = self._plan()
        missing = [name for name in gone if name not in mine]
        if missing:
            raise MissingColumn(f"{missing} not found in axis")
        kept = {name: expr for name, expr in mine.items() if name not in gone}
        if not kept:
            raise Unsupported("no column left")
        return CaptureFrame(self._session, rows, kept)

    def _without_labels(self, labels: Any) -> CaptureFrame:
        if UNRUN.get():
            return unrun_labels.without(self, labels)
        rows, _ = self._plan()
        kind = self._ready()
        have = rows.labels()
        gone = Index(unwrap(labels) if is_list_like(labels) else [labels])
        if len(gone) == 0:
            gone = have[:0]
        if have.nlevels > 1 or gone.dtype != have.dtype or not have.is_unique:
            raise Unsupported("labels of another type, or that several rows have")
        at = have.get_indexer(gone)
        if (at < 0).any():
            raise Unsupported("a label that no row has")
        self._session._record(kind, "DataFrame.drop", "the rows of labels")
        kept = np.ones(len(have), dtype=bool)
        kept[at] = False
        return self._filtered(rows.attach("kept", Series(kept)))

    @captured
    def rename(self, *, columns: Any) -> Any:
        rows, mine = self._plan()
        new = columns if callable(columns) else lambda name: columns.get(name, name)
        names = [new(name) for name in mine]
        if len(set(names)) != len(names) or not all(is_label(name) for name in names):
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
        if len(set(names)) != len(names) or not all(map(is_label, names)):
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
            return planned_method(CaptureFrame, "assign")(self, **{name.strip(): value})
        out = self._evaluated(text.parse(expr))
        if not isinstance(out, CaptureSeries):
            raise Unsupported("a text that is not about columns")
        return out

    def _evaluated(self, node: ast.expr) -> Any:
        """What an expression of ``query`` gives, all of it planned."""
        rows, columns = self._plan()
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        named = {
            label: Strict(self._session, label, rows, expr)
            for label, expr in columns.items()
            if label in used
        }
        return text.evaluate(node, named, text.caller())

    def _changed(
        self,
        labels: Iterable[Hashable],
        change: Callable[[Hashable, CaptureSeries], CaptureSeries],
    ) -> CaptureFrame:
        """With ``change(label, column)`` for each column in ``labels``."""
        rows, columns = self._plan()
        out = dict(columns)
        for label in labels:
            series = CaptureSeries(self._session, label, rows, columns[label])
            out[label] = change(label, series)._plan()[1]
        return CaptureFrame(self._session, rows, out)

    def _each(self, method: str, *args: object) -> CaptureFrame:
        """The Series method of that name on every column."""
        planned = planned_method(CaptureSeries, method)
        return self._changed(self._plan()[1], lambda _, series: planned(series, *args))

    @captured
    def isna(self) -> Any:
        return self._each("isna")

    @captured
    def notna(self) -> Any:
        return self._each("notna")

    isnull = isna
    notnull = notna

    @captured
    def round(self, decimals: Any = 0) -> Any:
        if UNRUN.get():
            return self._each("round", decimals)
        return self._row_by_row("round", decimals)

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

        def test(_: Hashable, series: CaptureSeries) -> CaptureSeries:
            dtype = series._dtype()
            fitting = [value for value in values if may_equal(dtype, value)]
            return planned_method(CaptureSeries, "isin")(series, fitting)

        return self._changed(self._plan()[1], test)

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
            return Now(lambda: self._each_column(func, args, kwargs))
        dtypes = {
            name: (expr, dtype_of(rows, expr).to_pandas_dtype())
            for name, expr in columns.items()
        }
        expr, trouble = rowwise.of_rows(func, dtypes, *args, **kwargs)
        result = CaptureSeries(self._session, None, rows)
        if UNRUN.get():
            return result._with(missing_where(trouble, expr), None)
        result = result._with(expr, None)
        if not rows.has_count():
            rows.compute()
        if rows.count() == 0:
            raise Unsupported("a function of no rows")
        check_rows(rows, trouble)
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
        if all(is_scalar(value) for value in values):
            out = Series(dict(enumerate(values)))
            out.index = index_of(columns)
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
        return self._changed(
            columns,
            lambda label, series: series._choose(cond[label], others[label], keep=keep),
        )

    @captured
    def replace(self, to_replace: Any, value: Any = no_default) -> Any:
        _, columns = self._plan()
        tables: dict[Hashable, Any]
        if type(to_replace) is dict and any(
            isinstance(item, dict) for item in to_replace.values()
        ):
            # {column: {old: new}}
            tables = {name: replacements(d, value) for name, d in to_replace.items()}
        else:
            tables = dict.fromkeys(columns, replacements(to_replace, value))
        return self._changed(
            columns.keys() & tables.keys(),
            lambda label, series: series._replaced(tables[label]),
        )

    # --- totals ---

    def _totals(
        self, names: list[str], columns: dict[Hashable, Expr]
    ) -> list[list[object]]:
        """For each aggregate, its value in every column, from one query."""
        rows = self._plan()[0]
        funcs = [QUANTILES.get(name, name) for name in names]
        exprs = [reduce_by(rows, e, func) for func in funcs for e in columns.values()]
        self._session._record("run", f"DataFrame.{names[0]}", "result needed")
        values = rows.aggregate(exprs)
        n = len(columns)
        return [values[i * n : (i + 1) * n] for i in range(len(names))]

    def _total(self, name: str, axis: Any, numeric_only: bool) -> Any:
        if axis not in (0, "index"):
            if axis not in (1, "columns"):
                raise Unsupported("a total of all values")
            with contextlib.suppress(Unsupported):
                self._plan()  # for the totals to become a column of these rows
            only = {"numeric_only": True} if numeric_only else {}
            if UNRUN.get() and name in ("sum", "mean", "count"):
                return self._totals_of_rows(name, numeric_only)
            return self._row_by_row(name, axis=1, **only)
        rows, columns = self._plan()
        if numeric_only:
            columns = numbers_only(rows, columns)
        if not columns:
            raise Unsupported("no columns")
        dtypes = {label: dtype_of(rows, expr) for label, expr in columns.items()}
        if name in ("count", "nunique"):
            stored = np.dtype("int64")
        else:
            sample = sample_frame(dtypes)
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
        if UNRUN.get():
            func = QUANTILES.get(name, name)
            return RowOfTotals(
                {
                    label: rows.unknown(reduce_by(rows, expr, func))
                    for label, expr in columns.items()
                },
                index_name=self._columns_name,
            )
        (values,) = self._totals([name], columns)
        index = index_of(columns, self._columns_name)
        return CaptureSeries(
            self._session, None, eager=Series(values, index=index, dtype=stored)
        )

    def _totals_of_rows(self, name: str, numeric_only: bool) -> CaptureSeries:
        """``sum(axis=1)`` and others as a plan. They skip missing values."""
        rows, columns = self._plan()
        if numeric_only:
            columns = numbers_only(rows, columns)
        numbers = all(holds_numbers(dtype_of(rows, e)) for e in columns.values())
        if not columns or not (numbers or name == "count"):
            raise Unsupported("columns that are not numbers")
        there = (e.is_not_null().cast(np.dtype("int64")) for e in columns.values())
        count = total = functools.reduce(operator.add, there)
        if name != "count":
            parts = [
                expr.fill_null(0) if may_miss(dtype_of(rows, expr)) else expr
                for expr in columns.values()
            ]
            total = functools.reduce(operator.add, parts)
        if name == "mean":
            total = when(count > lit(0)).then(total / count).otherwise(lit(None))
        return CaptureSeries(self._session, None, rows)._with(total, None)

    @captured
    def agg(self, func: Any) -> Any:
        if isinstance(func, str) and func in REDUCTIONS:
            return self._total(func, 0, False)
        if UNRUN.get() and type(func) is dict:
            return RowOfTotals({name: self[name].agg(f) for name, f in func.items()})
        if type(func) is not list or not all(
            isinstance(name, str) and name in REDUCTIONS for name in func
        ):
            raise Unsupported("aggregates that are not a list of names")
        return self._summary(func, None)

    aggregate = agg

    def _summary(self, names: list[str], stored: Any) -> Any:
        """A row for each aggregate, all of columns of numbers."""
        if UNRUN.get():
            return unrun_tables.summary(self, names)
        rows, columns = self._plan()
        if len(set(names)) != len(names) or not names:
            raise Unsupported("an aggregate asked for twice")
        sample = sample_frame(
            {label: dtype_of(rows, e) for label, e in columns.items()}
        )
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
        return self._correlated("corr", numeric_only)

    @captured
    def cov(self, *, numeric_only: bool = False) -> Any:
        if UNRUN.get():
            raise Unsupported("covariances")
        return self._correlated("cov", numeric_only)

    def _correlated(self, name: str, numeric_only: bool) -> Any:
        rows, columns = self._plan()
        if numeric_only:
            columns = numbers_only(rows, columns)
        if not columns:
            raise Unsupported("no columns")
        if UNRUN.get():
            return unrun_tables.correlations(self, columns)
        numbers = numbers_of(rows, columns)
        self._session._record("run", f"DataFrame.{name}", "result needed")
        table = rows.collect(numbers)
        values = [
            column.to_numpy()
            if isinstance(column.dtype, np.dtype)
            else column.to_numpy(np.float64, na_value=np.nan)
            for _, column in table.items()
        ]
        labels = index_of(columns, self._columns_name)
        found = correlations(values, name == "cov")
        out = DataFrame(found, index=labels, columns=labels)
        return CaptureFrame(self._session, eager=out)

    @captured
    def describe(self, percentiles: Any = None) -> Any:
        if UNRUN.get():
            return unrun_tables.described(self, percentiles)
        if percentiles is not None:
            raise Unsupported("percentiles")
        rows, columns = self._plan()
        dtypes = {
            label: dtype_of(rows, expr).to_pandas_dtype()
            for label, expr in columns.items()
        }
        if any(
            not isinstance(dtype, np.dtype) or dtype.kind == "O"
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
        out = frame._summary(DESCRIBED, np.dtype("float64"))
        times = {
            label: expr
            for (label, expr), kind in zip(columns.items(), kinds, strict=True)
            if kind in "mM"
        }
        if not times:
            return out
        # each column by eager pandas, side by side
        table = rows.collect(times)
        found: dict[Hashable, Series] = dict(out.to_pandas().items())
        found.update(
            zip(
                times,
                on_threads(
                    lambda at: table.iloc[:, at].describe(), range(table.shape[1])
                ),
                strict=True,
            )
        )
        parts = [found[label] for label in columns if label in found]
        whole = concat(parts, axis=1, ignore_index=True, sort=False)
        whole = whole.reindex(reorder_columns(parts))
        labels = [label for label in columns if label in found]
        whole.columns = index_of(labels, self._columns_name)
        return CaptureFrame(self._session, eager=whole)

    @captured
    def fillna(self, value: Any) -> Any:
        _, columns = self._plan()
        values = value if isinstance(value, dict) else dict.fromkeys(columns, value)

        def fill(label: Hashable, series: CaptureSeries) -> CaptureSeries:
            dtype = series._dtype()
            if not dtype.nullable and getattr(dtype.numpy_dtype, "kind", "O") in "biu":
                return series  # nothing is missing, whatever the value is
            return planned_method(CaptureSeries, "fillna")(series, values[label])

        return self._changed(columns.keys() & values.keys(), fill)

    @captured
    def astype(self, dtype: Any) -> Any:
        _, columns = self._plan()
        dtypes = dtype if isinstance(dtype, dict) else dict.fromkeys(columns, dtype)
        if not dtypes.keys() <= columns.keys():
            raise Unsupported("a key that is not a column")
        planned = planned_method(CaptureSeries, "astype")
        return self._changed(
            dtypes, lambda label, series: planned(series, dtypes[label])
        )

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
        check_sort_kind(kind)
        by = [self._stored(name) for name in as_names(by)]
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
            if mapper is not no_default or not is_a_name(columns):
                raise Unsupported("names of both axes")
            out = self.copy()
            out._name_columns(columns)
            return out
        rows, columns = self._plan()
        if not is_label(mapper):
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
        by = [self._stored(name) for name in as_names(columns)]
        if n < 0 or not all(holds_numbers(dtype_of(rows, col(name))) for name in by):
            raise Unsupported("columns that are not numbers")
        rows, values = rows.sort(values, by, [descending] * len(by))
        return CaptureFrame(self._session, *rows.slice(values, 0, n))

    @captured
    def drop_duplicates(
        self, subset: Any = None, *, keep: Any = "first", ignore_index: bool = False
    ) -> Any:
        _, columns = self._plan()
        names = as_names(list(columns) if subset is None else subset)
        if keep == "first":
            on = [self._stored(name) for name in names]
            out = self._derived(lambda ldf: ldf.distinct(*on))
        else:
            out = self._filtered(~self._repeats(names, keep))
        return out.reset_index(drop=True) if ignore_index else out

    @captured
    def duplicated(self, subset: Any = None, keep: Any = "first") -> Any:
        rows, columns = self._plan()
        names = as_names(list(columns) if subset is None else subset)
        return CaptureSeries(self._session, None, rows, self._repeats(names, keep))

    def _repeats(self, names: list[Hashable], keep: object) -> Expr:
        """Whether a row's values are those of another row, one that is kept."""
        rows, columns = self._plan()
        if not all(name in columns for name in names):
            raise MissingColumn(names)
        named = {f"key{i}": columns[name] for i, name in enumerate(names)}
        split = split_missing(rows, named)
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
    def dropna(
        self,
        *,
        axis: Any = 0,
        how: Any = None,
        thresh: Any = None,
        subset: Any = None,
        ignore_index: bool = False,
    ) -> Any:
        if how not in ("any", "all", None) or (how is not None and thresh is not None):
            raise Unsupported("arguments")
        if thresh is not None and not is_integer(thresh):
            raise Unsupported("arguments")
        _, columns = self._plan()
        if axis in (1, "columns"):
            if subset is not None or ignore_index:
                raise Unsupported("columns dropped by some of the rows")
            counts = self.count().to_pandas()
            least = 1 if how == "all" else len(self) if thresh is None else thresh
            return self[[name for name in columns if counts[name] >= least]]
        if axis not in (0, "index", "rows"):
            raise Unsupported("arguments")
        names = as_names(list(columns) if subset is None else subset)
        if not all(name in columns for name in names):
            raise MissingColumn(names)
        known = [columns[name].is_not_null() for name in names]
        if thresh is None:
            mask = functools.reduce(
                operator.or_ if how == "all" else operator.and_, known
            )
        else:
            parts = [when(one).then(lit(1)).otherwise(lit(0)) for one in known]
            mask = functools.reduce(operator.add, parts) >= lit(int(thresh))
        out = self._filtered(mask)
        return out.reset_index(drop=True) if ignore_index else out

    # --- index ---

    @captured
    def reset_index(self, level: Any = None, *, drop: bool = False) -> Any:
        rows, columns = self._plan()
        levels = level_numbers(rows, level)
        kept = [i for i in range(rows.n_levels) if i not in levels]
        # the labels of groups are their keys, which stay among the columns
        groups = rows.groups if rows.index.kind == "columns" and not kept else None
        if drop and not kept:
            out = rows.relabelled(rows.plain, None, rows.groups)
            return CaptureFrame(self._session, out, dict(columns))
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
            if not is_label(name):
                raise Unsupported("an index name that is not a label")
            labels[name] = col(stored)
        if not kept:
            out = rows.relabelled(labelled, None, groups)
        else:
            names, stored_as = zip(
                *((index.names[i], index.columns[i]) for i in kept), strict=True
            )
            out = rows.relabelled(labelled, RowIndex("columns", names, stored_as))
        return CaptureFrame(self._session, out, {**labels, **columns})

    @captured
    def droplevel(self, level: Any) -> Any:
        if len(level_numbers(self._plan()[0], level)) == self._plan()[0].n_levels:
            raise Unsupported("no level left")
        return self.reset_index(level, drop=True)

    @captured
    def rolling(self, window: Any, min_periods: Any = None, **kwargs: Any) -> Any:
        return CaptureRolling(self, Window.of(window, min_periods, **kwargs))

    @captured
    def join(self, other: Any, on: Any = None, how: JoinHow = "left") -> Any:
        return joins.join(self, other, on, how)

    @captured
    def set_index(self, keys: Any, *, drop: bool = True, append: bool = False) -> Any:
        rows, columns = self._plan()
        names = as_names(keys)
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
            rows = rows.relabelled(labelled, before)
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
        check_sort_kind(kind)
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
        self._plan()
        one = by[0] if type(by) is list and len(by) == 1 else by
        if isinstance(one, Grouper):
            if not (as_index and sort and dropna) or level is not None:
                raise Unsupported("arguments beside a Grouper")
            return bins.grouped_by_time(self, one, by)
        keys = Keys.of(self, by, level)
        if None in keys.exprs and not as_index:
            raise Unsupported("a column of keys without a name")
        given = {
            "by": by,
            "level": level,
            "observed": observed,
            "group_keys": group_keys,
        }
        return kinds.groupby(
            self,
            given,
            keys.exprs,
            None,
            as_index=as_index,
            sort=sort,
            dropna=dropna,
            excluded=keys.of_columns,
            planned=keys.planned,
        )

    def _grouped(self, *args: Any, **kwargs: Any) -> Any:
        return planned_method(CaptureFrame, "groupby")(self, *args, **kwargs)

    @captured
    def resample(self, rule: Any, *, on: Any = None, **kwargs: Any) -> Any:
        return bins.resample(self, self, rule, {"on": on, **kwargs})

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
        indicator: Any = False,
        validate: Any = None,
    ) -> Any:
        given = right, how, on, left_on, right_on, suffixes
        return joins.merge(self, *given, indicator=indicator, validate=validate)


kinds.frame = CaptureFrame
