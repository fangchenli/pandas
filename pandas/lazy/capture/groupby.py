"""A stand-in for a group-by of a frame or of one of its columns."""

from __future__ import annotations

import copy
import functools
import operator
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas import (
    CategoricalDtype,
    DataFrame,
    Grouper,
    NamedAgg,
    Series,
)
from pandas.api.typing import (
    DataFrameGroupBy,
    SeriesGroupBy,
)
from pandas.lazy.capture import (
    bins,
    group_functions,
    kinds,
)
from pandas.lazy.capture.base import (
    EagerObject,
    call_eager,
    captured,
    planned_method,
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.reductions import (
    AGGREGATES,
    ANY_TYPE,
    WINDOWED,
    WINDOWED_BY_EAGER,
    WITHOUT_ROWS,
    aggregated,
    any_row,
    check_rows,
    quantile_of,
    ranks_over,
    reduce_by,
    refuse_objects,
    refuse_unranked,
)
from pandas.lazy.capture.rows import (
    RANGE,
    REFUSALS,
    Groups,
    RowIndex,
    Rows,
    Unsupported,
    as_output,
    reason,
)
from pandas.lazy.capture.series import (
    CaptureSeries,
    missing_unless,
)
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.values import (
    FLOAT64,
    MissingColumn,
    as_list,
    as_names,
    count_dtype,
    count_rows,
    dtype_of,
    is_label,
    is_whole,
    join_missing,
    masked_dtype,
    may_miss,
    numbers_only,
    share_dtype,
    split_missing,
    stored_as,
    stored_type,
)
from pandas.lazy.capture.windows import (
    CaptureRolling,
    Window,
    group_after_group,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Hashable,
        Iterator,
    )
    from typing import Any

    from pandas.lazy.capture.session import Session
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.ir import FieldRef
    from pandas.lazy.types import LazyDtype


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

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """What this stands for, as libraries ask with ``isinstance``."""
        whole = self._selection is None or isinstance(self._selection, list)
        return DataFrameGroupBy if whole else SeriesGroupBy

    def __getitem__(self, key: Any) -> Any:
        names = key if isinstance(key, list) else [key]
        if not all(is_label(name) for name in names) or len(set(names)) < len(names):
            session = self._session
            session._record("fallback", "GroupBy[]", "a key that is not labels")
            return wrap(session, self._eager_grouped()[unwrap(key)])
        for name in names:
            if name not in self._frame.columns:
                raise MissingColumn(f"Column not found: {name}")
        out = copy.copy(self)
        out._selection = key
        if not isinstance(key, list):
            # as in eager, one column is taken from the frame now
            out._frame = self._frame.copy()
        return out

    def _of_values(self, rows: Rows, value: Expr) -> CaptureGroupBy:
        """``value`` as the one column of these groups."""
        return CaptureGroupBy(
            CaptureFrame(self._session, rows, {"value": value}),
            {},
            self._keys,
            "value",
            as_index=True,
            sort=self._sort,
            dropna=self._dropna,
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
        return as_names(self._selection)

    @property
    def _session(self) -> Session:
        return self._frame._session

    @timed
    def _fallback(self, name: str, why: str, args: Any, kwargs: Any) -> Any:
        session = self._session
        session._record("fallback", f"GroupBy.{name}", why)
        if name in _GIVES_ROWS and self._frame._eager is None and self._rows:
            self._rows.compute()
        attr = getattr(self._eager_grouped(), name)
        if not callable(attr):
            return wrap(session, attr)
        return call_eager(session, attr, args, kwargs)

    def _eager_grouped(self) -> Any:
        session = self._session
        eager = self._frame
        given = dict(self._given)
        by = given["by"]
        items = by if isinstance(by, list) else [by]
        columns = eager._columns
        replaced = eager._rows is not self._rows
        if self._selection is not None and all(
            is_label(k) and k in columns for k in items
        ):
            # only what the group-by reads
            eager = eager[list(dict.fromkeys([*items, *as_list(self._selection)]))]
        if any(isinstance(item, Grouper) for item in items):
            if replaced or any(
                columns.get(k) is not self._columns.get(k) for k in self._keys
            ):
                # keys as they were when the group-by was made
                eager = CaptureFrame(session, self._rows, self._columns)
        elif self._planned is None and (
            replaced
            or any(
                k in columns and columns[k] is not expr
                for k, expr in self._keys.items()
            )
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
            reduce_by(rows, value, func)
        keys = self._split_missing(rows, stored)
        ldf = rows.reading([*self._keys.values(), *values.values()]).select(
            *(as_output(expr, name) for name, expr in {**keys, **values}.items())
        )
        funcs = [func for _, func in outputs.values()]
        reduced = [
            aggregated(col(f"v{i}"), cast("str", func)).alias(f"out{i}")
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
            ldf = join_missing(ldf, keys, rows, stored)
        named = {name: col(f"out{i}") for i, name in enumerate(outputs)}
        session = self._session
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
        return keys if self._dropna else split_missing(rows, keys)

    def _has_every_category(self, rows: Rows) -> bool:
        """Whether there is a group for each category, with rows or without."""
        return self._given.get("observed", True) is not True and any(
            isinstance(stored_type(dtype_of(rows, expr)), CategoricalDtype)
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
        found = values.group_by(*keys).agg(*reduced)
        # The join gives groups without rows a missing value, for which NumPy's
        # integers would become floats.
        held: list[Expr] = []
        out: list[Expr] = []
        for i, func in enumerate(funcs):
            name = f"out{i}"
            value, dtype = col(name), found.schema[name].to_pandas_dtype()
            of_numpy = isinstance(dtype, np.dtype) and dtype.kind in "iub"
            if func not in WITHOUT_ROWS:
                if of_numpy and dtype.kind == "b":
                    raise Unsupported("booleans of groups without rows")
                held.append(value)
                out.append(value)
                continue
            held.append(
                value.cast(masked_dtype(cast("np.dtype", dtype))).alias(name)
                if of_numpy
                else value
            )
            there = when(col("found").is_not_null()).then(value)
            filled = there.otherwise(lit(WITHOUT_ROWS[func]))
            out.append(filled.cast(dtype).alias(name))
        found = found.select(*map(col, keys), lit(1).alias("found"), *held)
        joined = _grid(rows, keys).join(found, on=list(keys), how="left")
        return joined.sort(*keys).select(*map(col, keys), *out)

    def _window_keys(self, rows: Rows) -> list[str | Expr]:
        """The keys to compute windows over, without missing values to keep."""
        named = {f"key{i}": expr for i, expr in enumerate(self._keys.values())}
        split = self._split_missing(rows, named)
        return [rows.as_column(name, expr) for name, expr in split.items()]

    def _key_tests(self, rows: Rows) -> list[Expr]:
        """What holds for a row that is in a group: each key that may be missing
        is there, if ``dropna`` leaves such rows out."""
        if not self._dropna:
            return []
        return [
            key.is_not_null()
            for key in self._keys.values()
            if may_miss(dtype_of(rows, key))
        ]

    def _size_dtype(self) -> Any:
        """How a count of rows is stored: as the one column it is asked of."""
        if self._one_column():
            return count_dtype(self._frame[self._selection].dtype)
        return np.dtype("int64")

    def _one_column(self) -> bool:
        return self._selection is not None and not isinstance(self._selection, list)

    def _run(self, name: str, func: object) -> Any:
        out = group_functions.summarize(self, {c: (c, func) for c in self._values()})
        if self._one_column() and self._as_index:
            return CaptureSeries(
                self._session,
                self._selection,
                out._rows,
                out._columns[self._selection],
            )
        return out

    def agg(self, func: Any = None, *args: Any, **kwargs: Any) -> Any:
        try:
            if args:
                raise Unsupported("arguments of the aggregate")
            if func == "size" and not kwargs:
                return self.size()  # also of a frame, for which it is one count
            if func is None and self._selection is None:
                return group_functions.summarize(
                    self, {out: _column_and_function(f) for out, f in kwargs.items()}
                )
            if kwargs and not (func is None and self._one_column()):
                raise Unsupported("arguments of the aggregate")
            if kwargs:
                return group_functions.summarize(
                    self, {out: (self._selection, f) for out, f in kwargs.items()}
                )
            if isinstance(func, dict) and not self._one_column():
                return group_functions.summarize(
                    self, {c: (c, f) for c, f in func.items()}
                )
            if isinstance(func, list) and self._one_column() and self._as_index:
                names = _names_of(func)
                return group_functions.summarize(
                    self,
                    {n: (self._selection, f) for n, f in zip(names, func, strict=True)},
                )
            return self._run("agg", func)
        except REFUSALS as err:
            why = reason(err)
            given = () if func is None else (func, *args)
            return self._fallback("agg", why, given, kwargs)

    aggregate = agg

    # functions of a group (see ``udf``)
    apply = captured(group_functions.apply)
    filter = captured(group_functions.filter)

    def size(self) -> Any:
        try:
            if not self._as_index:
                raise Unsupported("size with as_index=False")
            out = self._aggregate({"value": (lit(1), "count")})
            assert out._rows is not None
            value = out._columns["value"]
            schema = out._rows.reading([value]).schema
            size = stored_as(value, self._size_dtype(), schema)
            if size is not value:
                size = col(out._rows.add("size", size))
            name = self._selection if self._one_column() else None
            return CaptureSeries(self._session, name, out._rows, size)
        except REFUSALS as err:
            why = reason(err)
            return self._fallback("size", why, (), {})

    # --- as many rows as before ---

    def _windows(
        self, window: Callable[[LazyDtype, Expr, list[str | Expr]], Expr]
    ) -> Any:
        """The selected columns, each through ``window(its type, it, keys)``."""
        rows, columns = self._plan()
        keys = self._window_keys(rows)
        session = self._session
        out = {
            name: CaptureSeries(session, name, rows, columns[name])._with(
                window(dtype_of(rows, columns[name]), columns[name], keys), name
            )
            for name in self._values()
        }
        if any(is_whole(series._dtype()) for series in out.values()):
            tests = self._key_tests(rows)
            if tests and any_row(rows, ~functools.reduce(operator.and_, tests)):
                # the plan says integers, but rows without a group are NaN
                out = {
                    name: series._with(series._plan()[1].cast(FLOAT64), name)
                    if is_whole(series._dtype())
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
            return planned_method(CaptureGroupBy, func)(self)
        if callable(func):
            return group_functions.transform(self, func)
        rows, _ = self._plan()
        if func == "size" and self._one_column():
            size = CaptureSeries(
                self._session, self._selection, rows, self._count(rows)
            )
            return missing_unless(self._key_tests(rows), size)
        if func not in WINDOWED and (
            func not in WINDOWED_BY_EAGER or rows.is_ready  # nothing to save
        ):
            raise Unsupported("a function without a window form")
        return self._windows(
            lambda _, expr, keys: reduce_by(rows, expr, func).over(keys)
        )

    @captured
    def rank(
        self,
        method: str = "average",
        ascending: bool = True,
        na_option: str = "keep",
        pct: bool = False,
    ) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            refuse_unranked(dtype)
            if method == "first":
                expr = self._plan()[0].as_column("ranked", expr)
            return ranks_over(expr, keys, method, ascending, na_option, pct)

        return self._windows(window)

    def _running(self, name: str) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            if name == "cum_sum" and dtype.to_pandas_dtype() == np.bool_:
                expr = expr.cast(np.dtype("int64"))
            elif not holds_numbers(dtype):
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
        refuse_objects(dtype)
        if type(periods) is not int:
            raise Unsupported("several periods")
        moved = expr.lag(periods) if periods >= 0 else expr.lead(-periods)
        if dtype.to_pandas_dtype() == bool:
            # True, False and a missing value: objects in eager, as the plan knows
            return moved.over(keys)
        # the engine's lag has missing values of its own, whatever the storage
        stored = dtype_of(self._plan()[0], expr.shift(periods)).to_pandas_dtype()
        return moved.over(keys).cast(stored)

    @captured
    def diff(self, periods: int = 1) -> Any:
        def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
            times = getattr(dtype.to_pandas_dtype(), "kind", "") == "M"
            if not (holds_numbers(dtype) or times):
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
        column = CaptureSeries(self._session, None, rows, expr)
        return missing_unless(self._key_tests(rows), column)._plan()[1]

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
            refuse_objects(dtype)
            if may_miss(dtype):
                expr = getattr(expr, name)(limit=limit).over(keys)
            return self._in_a_group(rows, expr)

        return self._windows(window)

    def _filtered(self, rows: Rows, test: Expr) -> Any:
        """The rows for which ``test`` holds, of those that are in a group."""
        _, columns = self._plan()
        if self._planned is not None:
            raise Unsupported("keys that are not columns")
        test = functools.reduce(operator.and_, [test, *self._key_tests(rows)])
        if self._selection is not None:
            columns = {name: columns[name] for name in as_names(self._selection)}
        out = CaptureFrame(self._session, *rows.filter(columns, test))
        return out[self._selection] if self._one_column() else out

    def _number(self, rows: Rows) -> Expr:
        """The number of each row within its group, from one."""
        keys = self._window_keys(rows)
        return next(iter(self._keys.values())).row_number().over(keys)

    def _count(self, rows: Rows) -> Expr:
        """The number of rows in the group of each row."""
        key = next(iter(self._keys.values()))
        one = key.is_null().cast(np.dtype("int64"))  # of a column, for a window
        return one.count().over(self._window_keys(rows))

    @captured
    def head(self, n: int = 5) -> Any:
        rows, _ = self._plan()
        if type(n) is not int or n < 0:
            raise Unsupported("all rows but some")
        return self._filtered(rows, rows.as_column("place", self._number(rows)) <= n)

    @captured
    def tail(self, n: int = 5) -> Any:
        rows, _ = self._plan()
        if type(n) is not int or n < 0:
            raise Unsupported("all rows but some")
        return self._filtered(rows, self._count(rows) - self._number(rows) < n)

    @captured
    def nth(self, n: Any) -> Any:
        rows, _ = self._plan()
        if type(n) is not int:
            raise Unsupported("several places")
        place = lit(n + 1) if n >= 0 else self._count(rows) + lit(n + 1)
        return self._filtered(rows, self._number(rows) == place)

    @captured
    def nlargest(self, n: int = 5, keep: str = "first") -> Any:
        return self._ends(n, keep, descending=True)

    @captured
    def nsmallest(self, n: int = 5, keep: str = "first") -> Any:
        return self._ends(n, keep, descending=False)

    def _ends(self, n: int, keep: str, *, descending: bool) -> Any:
        rows, columns = self._plan()
        if not self._one_column() or type(n) is not int or n < 0 or keep != "first":
            raise Unsupported("the largest rows, or a count from the other end")
        value = columns[self._selection]
        refuse_unranked(dtype_of(rows, value))
        out, named = group_after_group(self, {"value": value}, descending)
        keys = [col(name) for name in out.index.columns[: len(self._keys)]]
        if not self._dropna:
            keys = [*self._split_missing(out, dict(enumerate(keys))).values()]  # type: ignore[arg-type]
        place = keys[0].row_number().over(list(keys))
        out, named = out.filter(named, out.as_column("place", place) <= n)
        return CaptureSeries(self._session, self._selection, out, named["value"])

    @captured
    def idxmax(self) -> Any:
        return self._labels_of("max")

    @captured
    def idxmin(self) -> Any:
        return self._labels_of("min")

    def _labels_of(self, func: str) -> Any:
        """The label of the first row with the largest or smallest value of its
        group. ``loc`` with these takes the rows themselves (see ``picked``).
        """
        rows, columns = self._plan()
        if rows.is_ready:
            # a cheap step, and few rows to pick from those at hand
            self._session._record("direct", f"GroupBy.idx{func}", "the rows were ready")
            eager = getattr(self._eager_grouped(), f"idx{func}")
            return call_eager(self._session, eager, (), {})
        if (
            not (self._one_column() and self._as_index and self._sort and self._dropna)
            or self._planned is not None
            or self._has_every_category(rows)
        ):
            raise Unsupported("several columns, or options of the group-by")
        value = columns[self._selection]
        stored = dtype_of(rows, value).to_pandas_dtype()
        if not isinstance(stored, np.dtype) or stored.kind not in "ifMm":
            raise Unsupported("the place of a value of this type")
        if rows.n_levels > 1 or not rows.has_unique_labels:
            raise Unsupported("labels of several levels, or that are there twice")
        self._refuse_groups_without(rows, value)
        keys = self._window_keys(rows)
        value = rows.as_column("ordered", value)
        tests = [value == getattr(value, func)().over(keys), *self._key_tests(rows)]
        largest = functools.reduce(operator.and_, tests)

        def picked(columns: dict[Hashable, Expr]) -> tuple[Rows, dict[Hashable, Expr]]:
            """The rows that have these labels, in the order of the groups."""
            by: dict[Hashable, Expr] = {
                ("key", i): key for i, key in enumerate(self._keys.values())
            }
            out, named = rows.filter({**by, **columns}, largest)
            first = named["key", 0].row_number().over([named[name] for name in by])
            out, named = out.filter(named, out.as_column("place", first) == lit(1))
            order = [cast("FieldRef", named[name]._ir).name for name in by]
            return out.sort(named, order, [False] * len(by))

        out, named = picked({})
        ldf, labels = out.with_labels()
        index = RowIndex.of(self._keys, ldf.columns)
        ldf = ldf.select(
            *(
                expr.alias(name)
                for name, expr in zip(index.columns, named.values(), strict=True)
            ),
            col(labels.columns[0]).alias("out"),
        )
        series = CaptureSeries(
            self._session, self._selection, Rows(ldf, ldf, index), col("out")
        )
        series._picks = rows, picked
        return series

    def _refuse_groups_without(self, rows: Rows, value: Expr) -> None:
        """For a group without a value, eager raises an error."""
        if UNRUN.get():
            return
        if not may_miss(dtype_of(rows, value)) or not any_row(rows, value.is_null()):
            return
        counts = value.count().over(self._window_keys(rows))
        tests = [counts == lit(0), *self._key_tests(rows)]
        check_rows(rows, functools.reduce(operator.and_, tests))

    def _of_numbers(self) -> CaptureGroupBy:
        """This without the columns that ``numeric_only=True`` leaves out."""
        rows, columns = self._plan()
        if self._one_column():
            raise Unsupported("numeric_only for one column")
        values = {name: columns[name] for name in self._values()}
        return self[[*numbers_only(rows, values)]]

    @captured
    def cumcount(self, ascending: bool = True) -> Any:
        rows, _ = self._plan()
        number = self._number(rows)
        others = number - 1 if ascending else self._count(rows) - number
        return CaptureSeries(self._session, None, rows, others)

    # --- one row for each group, or for each of its values ---

    @captured
    def quantile(self, q: Any = 0.5, interpolation: str = "linear") -> Any:
        return self._run("quantile", quantile_of(q, interpolation))

    @captured
    def sem(self) -> Any:
        spread = self._run("sem", "std")
        return spread / self._run("sem", "count") ** 0.5

    @captured
    def describe(self) -> Any:
        rows, columns = self._plan()
        if not self._one_column() or not self._as_index:
            raise Unsupported("a table of several columns")
        dtype = dtype_of(rows, columns[self._selection])
        if dtype.to_pandas_dtype() not in (np.float64, np.int64):
            raise Unsupported("a column that is not plain numbers")
        funcs = {
            "count": "count",
            "mean": "mean",
            "std": "std",
            "min": "min",
            "25%": 0.25,
            "50%": 0.5,
            "75%": 0.75,
            "max": "max",
        }
        out = self._aggregate({n: (self._selection, f) for n, f in funcs.items()})
        rows, columns = out._plan()
        floats = {name: expr.cast(FLOAT64) for name, expr in columns.items()}
        return CaptureFrame(self._session, rows, floats)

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
            isinstance(stored_type(dtype_of(rows, expr)), CategoricalDtype)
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
            counted = split_missing(rows, counted)
        by = {**keys, **counted}
        counts = count_rows(rows, by)
        label = "proportion" if normalize else "count"
        value = stored_as(col("count"), self._size_dtype(), counts.schema)
        if normalize:
            value = col("count") / col("count").sum().over(list(keys))
            value = value.cast(share_dtype(self._size_dtype()))
        counts = counts.select(*map(col, by), col("count"), value.alias("out"))
        order = {
            **dict.fromkeys(keys, False),
            **({"count": not ascending} if sort else {}),
        }
        counts = counts.sort(*order, descending=list(order.values()))
        counts = join_missing(counts, by, rows, stored)
        session = self._session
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
        if name in AGGREGATES:

            def reduce(*args: Any, **kwargs: Any) -> Any:
                try:
                    if args or kwargs.keys() - {"numeric_only"}:
                        raise Unsupported("arguments")
                    if kwargs:
                        if kwargs["numeric_only"] is not True or name in ANY_TYPE:
                            raise Unsupported("arguments")
                        return self._of_numbers()._run(name, name)
                    return self._run(name, name)
                except REFUSALS as err:
                    why = reason(err)
                    return self._fallback(name, why, args, kwargs)

            return reduce
        if name in self._frame.columns:
            return self[name]
        return lambda *args, **kwargs: self._fallback(
            name, "not captured", args, kwargs
        )

    def __len__(self) -> int:
        session = self._session
        session._record("fallback", "GroupBy.__len__", "not captured")
        return len(self._eager_grouped())

    def __iter__(self) -> Iterator[Any]:
        session = self._session
        session._record("fallback", "GroupBy.__iter__", "not captured")
        return iter(EagerObject(session, self._eager_grouped()))


def _column_and_function(named: Any) -> tuple[Hashable, Any]:
    """Those of ``agg(out=named)``."""
    if isinstance(named, NamedAgg):
        if named.args or named.kwargs:
            raise Unsupported("arguments of the aggregate")
        return named.column, named.aggfunc
    if type(named) is not tuple or len(named) != 2:
        raise Unsupported("something other than a column and its function")
    return named


def _names_of(funcs: list[object]) -> list[str]:
    """What eager calls the results of several aggregates of a column."""
    names = [
        func if isinstance(func, str) else getattr(func, "__name__", None)
        for func in funcs
    ]
    unnamed = "<lambda>"
    if len(names) > 1:
        places = iter(range(len(names)))
        names = [f"<lambda_{next(places)}>" if n == unnamed else n for n in names]
    if len(set(names)) < len(names) or None in names:
        raise Unsupported("an aggregate named twice, or without a name")
    return cast("list[str]", names)


def _grid(rows: Rows, keys: dict[str, Expr]) -> LazyDataFrame:
    """Each combination of the categories of the keys that have them and of the
    values that the other keys have together."""
    levels: list[LazyDataFrame] = []
    others = {}
    for name, expr in keys.items():
        dtype = dtype_of(rows, expr).to_pandas_dtype()
        if isinstance(dtype, CategoricalDtype):
            level = DataFrame({name: Series(dtype.categories, dtype=dtype)})
            levels.append(level.lazy())  # type: ignore[no-untyped-call]
        else:
            others[name] = expr
    if others:
        # as they occur together, also with a category that is missing
        occur = rows.reading(others.values()).select(
            *(as_output(expr, name) for name, expr in others.items())
        )
        there = [col(name).is_not_null() for name in others]
        occur = occur.filter(functools.reduce(operator.and_, there))
        levels.insert(0, occur.distinct())
    return functools.reduce(lambda a, b: a.join(b, how="cross"), levels)


kinds.groupby = CaptureGroupBy
