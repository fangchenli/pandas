"""A stand-in for a group-by of a frame or of one of its columns."""

from __future__ import annotations

import functools
import operator
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas.core.dtypes.cast import find_common_type

from pandas import (
    CategoricalDtype,
    DataFrame,
    Grouper,
    Series,
)
from pandas.lazy.capture import (
    bins,
    kinds,
    udf,
)
from pandas.lazy.capture.base import (
    EagerGroups,
    call_eager,
    captured,
    planned_method,
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.reductions import (
    AGGREGATES,
    ANY_TYPE,
    WINDOWED,
    WITHOUT_ROWS,
    aggregated,
    any_row,
    quantile_of,
    ranks_over,
    reduce_by,
    refuse_objects,
    refuse_unranked,
)
from pandas.lazy.capture.rows import (
    RANGE,
    Groups,
    RowIndex,
    Rows,
    Unsupported,
    as_output,
)
from pandas.lazy.capture.series import (
    CaptureSeries,
    missing_unless,
)
from pandas.lazy.capture.values import (
    FLOAT64,
    MissingColumn,
    as_list,
    as_names,
    count_dtype,
    dtype_of,
    is_label,
    is_whole,
    join_missing,
    masked_dtype,
    may_miss,
    share_dtype,
    split_missing,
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

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Hashable,
        Iterator,
    )
    from typing import Any

    from pandas.lazy.capture.session import Capture
    from pandas.lazy.frame import LazyDataFrame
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

    def __getitem__(self, key: Any) -> Any:
        names = key if isinstance(key, list) else [key]
        if not all(is_label(name) for name in names) or len(set(names)) < len(names):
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
        return as_names(self._selection)

    @property
    def _session(self) -> Capture:
        return self._frame._session

    @timed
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
            is_label(k) and k in columns for k in items
        ):
            # only what the group-by reads
            eager = eager[list(dict.fromkeys([*items, *as_list(self._selection)]))]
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
            reduce_by(rows, value, func)
        keys = self._split_missing(rows, stored)
        ldf = rows.reading(self._keys.values()).select(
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
        return keys if self._dropna else split_missing(rows, keys)

    def _has_every_category(self, rows: Rows) -> bool:
        """Whether there is a group for each category, with rows or without."""
        return self._given.get("observed", True) is not True and any(
            isinstance(dtype_of(rows, expr).to_pandas_dtype(), CategoricalDtype)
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
            dtype = dtype_of(rows, expr).to_pandas_dtype()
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
                if func in WITHOUT_ROWS:
                    types[f"out{i}"] = dtype
                elif dtype.kind == "b":
                    raise Unsupported("booleans of groups without rows")
        held = [
            col(f"out{i}").cast(masked_dtype(types[f"out{i}"])).alias(f"out{i}")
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
            if func in WITHOUT_ROWS:
                value = (
                    when(col("found").is_not_null())
                    .then(value)
                    .otherwise(lit(WITHOUT_ROWS[func]))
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
            return count_dtype(self._frame[self._selection].dtype)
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
            if func not in WINDOWED:
                raise Unsupported("a function without a window form")
            expr = reduce_by(rows, column._plan()[1], func).over(keys)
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
            out = planned_method(CaptureGroupBy, name)(grouped, *args, **kw)
            return out._with(out._plan()[1], column.name)

        return udf.Trace(
            lambda column, func: reduce_by(rows, column._plan()[1], func), over, within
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
            dtype_of(out._rows, expr)  # an expression the plan refuses fails here
        return CaptureFrame(self._frame._session, out._rows, columns)

    @captured
    def apply(self, func: Any) -> Any:
        if isinstance(func, str):
            if func not in AGGREGATES:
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
            or not all(is_label(name) for name in values)
            or not all(type(item) is udf.Value for item in values.values())
        ):
            raise Unsupported("a function that does not give a row of values")
        out = self._traced(trace, values)
        rows, exprs = out._plan()
        # each row was one Series, which has one type for its numbers
        types = [dtype_of(rows, expr) for expr in exprs.values()]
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
                window(dtype_of(rows, columns[name]), columns[name], keys), name
            )
            for name in self._values()
        }
        if any(is_whole(series._dtype()) for series in out.values()):
            outside = [
                key.is_null()
                for key in self._keys.values()
                if self._dropna and may_miss(dtype_of(rows, key))
            ]
            if outside and any_row(rows, functools.reduce(operator.or_, outside)):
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
            return self._transform_by(func)
        if func not in WINDOWED:
            raise Unsupported("a function without a window form")
        rows, _ = self._plan()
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
            return ranks_over(expr, keys, method, ascending, na_option, pct)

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
                may_miss(dtype_of(rows, key)) for key in self._keys.values()
            ):
                # rows without a group have no value, whatever the function gives
                series = missing_unless(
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
        refuse_objects(dtype)
        if type(periods) is not int:
            raise Unsupported("several periods")
        moved = expr.lag(periods) if periods >= 0 else expr.lead(-periods)
        # the engine's lag has missing values of its own, whatever the storage
        stored = dtype_of(self._plan()[0], expr.shift(periods)).to_pandas_dtype()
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
            if self._dropna and may_miss(dtype_of(rows, key))
        ]
        if not tests:
            return expr
        column = CaptureSeries(self._frame._session, None, rows, expr)
        return missing_unless(tests, column)._plan()[1]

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
                if may_miss(dtype_of(rows, key)):
                    first = first & key.is_not_null()
        if self._selection is not None:
            columns = {name: columns[name] for name in as_names(self._selection)}
        out = CaptureFrame(self._frame._session, *rows.filter(columns, first))
        return out[self._selection] if self._one_column() else out

    def _of_numbers(self) -> CaptureGroupBy:
        """This without the columns that ``numeric_only=True`` leaves out."""
        rows, columns = self._plan()
        if self._one_column():
            raise Unsupported("numeric_only for one column")
        dtypes = {name: dtype_of(rows, columns[name]) for name in self._values()}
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
        return self._run("quantile", quantile_of(q, interpolation))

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
            isinstance(dtype_of(rows, expr).to_pandas_dtype(), CategoricalDtype)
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
            value = value.cast(share_dtype(self._size_dtype()))
        counts = counts.select(*map(col, by), col("count"), value.alias("out"))
        order = {
            **dict.fromkeys(keys, False),
            **({"count": not ascending} if sort else {}),
        }
        counts = counts.sort(*order, descending=list(order.values()))
        counts = join_missing(counts, by, rows, stored)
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
        return iter(EagerGroups(session, self._eager_grouped()))


kinds.groupby = CaptureGroupBy
