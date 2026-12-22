"""A stand-in for a DataFrame."""

from __future__ import annotations

import ast
from collections.abc import Hashable
import contextlib
import functools
import itertools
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
    MultiIndex,
    Series,
    StringDtype,
)
from pandas.api.extensions import ExtensionArray
from pandas.lazy.capture import (
    bins,
    kinds,
    query as text,
    rowwise,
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
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.indexing import Indexer
from pandas.lazy.capture.reductions import (
    AGGREGATES,
    REDUCTIONS,
    check_rows,
    reduce_by,
)
from pandas.lazy.capture.rows import (
    RowIndex,
    Rows,
    Unsupported,
    as_output,
    share_statistics,
    stored_names,
)
from pandas.lazy.capture.series import (
    CaptureSeries,
    Strict,
)
from pandas.lazy.capture.totals import total_of
from pandas.lazy.capture.values import (
    DESCRIBED,
    QUANTILES,
    MissingColumn,
    as_names,
    check_sort_kind,
    check_stored,
    correlations,
    dtype_of,
    first_and_length,
    is_a_name,
    is_label,
    is_scalar,
    labels_of,
    level_numbers,
    literal,
    may_equal,
    name_of,
    numbers_of,
    replacements,
    sample_frame,
    split_missing,
)
from pandas.lazy.capture.windows import (
    CaptureRolling,
    Window,
)
from pandas.lazy.expr import (
    col,
    lit,
)
from pandas.lazy.ir import FieldRef

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )
    from typing import Any

    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.plan import JoinHow


class CaptureFrame(Proxy):
    """Stands in for a DataFrame.

    Holds a finished DataFrame, or named expressions over ``Rows``, or both
    once a planned frame has been computed.
    """

    _kind = "DataFrame"
    pipe = pipe_to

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
        self._columns_name = None if eager is None else name_of(eager.columns)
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
            if not all(is_label(label) for label in labels):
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
            name: dtype_of(self._rows, expr).to_pandas_dtype()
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
        try:
            with Naming.of("__setitem__", self):
                rows, columns = self._plan()
                if not is_label(key):
                    raise Unsupported("a key that is not a column name")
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

    @timed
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
    def drop(self, labels: Any = None, *, axis: Any = 0, columns: Any = None) -> Any:
        if columns is None and axis in (1, "columns"):
            columns, labels = labels, None
        if labels is not None or columns is None:
            raise Unsupported("dropping rows")
        gone = as_names(list(columns) if isinstance(columns, Index) else columns)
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
        return out.rename(None)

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
            dtype = dtype_of(rows, expr)
            series = CaptureSeries(self._session, label, rows, expr)
            fitting = [value for value in values if may_equal(dtype, value)]
            found = planned_method(CaptureSeries, "isin")(series, fitting or [None][:0])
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
            return Now(lambda: self._each_column(func, args, kwargs))
        dtypes = {
            name: (expr, dtype_of(rows, expr).to_pandas_dtype())
            for name, expr in columns.items()
        }
        expr, trouble = rowwise.of_rows(func, dtypes, *args, **kwargs)
        result = CaptureSeries(self._session, None, rows)._with(expr, None)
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
            tables = {name: replacements(d, value) for name, d in to_replace.items()}
        else:
            tables = dict.fromkeys(columns, replacements(to_replace, value))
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
        funcs = [QUANTILES.get(name, name) for name in names]
        exprs = [reduce_by(rows, e, func) for func in funcs for e in columns.values()]
        self._session._record("run", f"DataFrame.{names[0]}", "result needed")
        values = rows.aggregate(exprs)
        n = len(columns)
        return [values[i * n : (i + 1) * n] for i in range(len(names))]

    def _total(self, name: str, axis: Any, numeric_only: bool) -> Any:
        if axis not in (0, "index"):
            raise Unsupported("totals of rows")
        rows, columns = self._plan()
        dtypes = {label: dtype_of(rows, expr) for label, expr in columns.items()}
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
            sample = sample_frame({label: dtypes[label] for label in columns})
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
        if isinstance(func, str) and func in REDUCTIONS:
            return self._total(func, 0, False)
        if type(func) is not list or not all(
            isinstance(name, str) and name in REDUCTIONS for name in func
        ):
            raise Unsupported("aggregates that are not a list of names")
        return self._summary(func, None)

    aggregate = agg

    def _summary(self, names: list[str], stored: Any) -> CaptureFrame:
        """A row for each aggregate, all of columns of numbers."""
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
        rows, columns = self._plan()
        if numeric_only:
            dtypes = {label: dtype_of(rows, expr) for label, expr in columns.items()}
            columns = {
                label: expr
                for label, expr in columns.items()
                if dtypes[label].is_numeric() or dtypes[label].is_boolean()
            }
        if not columns:
            raise Unsupported("no columns")
        numbers = {
            label: expr.cast(np.dtype("float64"))
            for label, expr in numbers_of(rows, columns).items()
        }
        self._session._record("run", "DataFrame.corr", "result needed")
        values = rows.collect(numbers).to_numpy(np.float64, na_value=np.nan)
        labels = Index([*columns], name=self._columns_name)
        out = DataFrame(correlations(values), index=labels, columns=labels)
        return CaptureFrame(self._session, eager=out)

    @captured
    def describe(self) -> Any:
        rows, columns = self._plan()
        dtypes = {
            label: dtype_of(rows, expr).to_pandas_dtype()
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
        return frame._summary(DESCRIBED, np.dtype("float64"))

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
        if n < 0 or not all(dtype_of(rows, col(name)).is_numeric() for name in by):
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
    def dropna(self, *, subset: Any = None, ignore_index: bool = False) -> Any:
        _, columns = self._plan()
        names = as_names(list(columns) if subset is None else subset)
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
        levels = level_numbers(rows, level)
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
            if not is_label(name):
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
        if len(level_numbers(self._plan()[0], level)) == self._plan()[0].n_levels:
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
        elif is_label(on) and on in columns:
            key = columns[on]
            left_type = dtype_of(rows, key)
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
                    columns[name], dtype_of(rows, columns[name]), item.freq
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
            if not (is_label(name) or name is None) or name in keys:
                raise Unsupported("a key without a name of its own")
            stored = dtype_of(rows, expr).to_pandas_dtype()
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
        return kinds.groupby(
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
            if is_label(item):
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
            all(is_scalar(item) for item in by)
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
        keys = [*labels_of(index), *labels_of(columns)]
        if not isinstance(aggfunc, str) or aggfunc not in AGGREGATES:
            raise Unsupported("an aggregate that is not a name")
        if sort is not True or dropna is not True:
            raise Unsupported("arguments")
        if not keys or len(set(keys)) != len(keys) or not {*keys} <= {*mine}:
            raise Unsupported("keys that are not columns")
        if any(
            isinstance(dtype_of(rows, mine[key]).to_pandas_dtype(), CategoricalDtype)
            for key in keys
        ):
            raise Unsupported("a categorical key")
        names = [name for name in mine if name not in keys]
        if values is not None:
            names = labels_of(values)
        if not names or {*names} & {*keys} or not {*names} <= {*mine}:
            raise Unsupported("values that are not columns")
        grouped = planned_method(CaptureFrame, "groupby")(self, keys, as_index=False)
        cells = grouped[names]._run(aggfunc, aggfunc)
        # each cell has one row now, which is what is ``first`` in it
        return Now(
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
            {"on": as_names(on)}
            if on is not None
            else {"left_on": as_names(left_on), "right_on": as_names(right_on)}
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
    if type(item) is not Series or not is_label(item.name) or item.name not in df:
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


kinds.frame = CaptureFrame
