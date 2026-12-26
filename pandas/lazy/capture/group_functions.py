"""``agg``, ``apply``, ``transform`` and ``filter`` with functions of a group.

``udf`` calls the function; here its result becomes a plan.
"""

from __future__ import annotations

import functools
import operator
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.core.dtypes.cast import find_common_type

from pandas import Series
from pandas.lazy.capture.unrun import (
    UNRUN,
)
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import planned_method
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.group_columns import (
    Column,
    Frame,
)
from pandas.lazy.capture.group_values import Value
from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.reductions import (
    AGGREGATES,
    check_rows,
    missing_where,
)
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.series import (
    CaptureSeries,
    missing_unless,
)
from pandas.lazy.capture.udf import Trace
from pandas.lazy.capture.unrun_filled import interpolated
from pandas.lazy.capture.values import (
    as_names,
    count_dtype,
    dtype_of,
    is_label,
)
from pandas.lazy.capture.ways import leaves

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
    )
    from typing import Any

    from pandas.lazy.capture.groupby import CaptureGroupBy
    from pandas.lazy.expr import Expr


def _trace(grouped: CaptureGroupBy, *, window: bool = False) -> Trace:
    rows, _ = grouped._plan()

    def within(column: CaptureSeries, name: str, *args: Any, **kw: Any) -> Any:
        one = grouped._of_values(rows, column._plan()[1])
        if name == "rolling":  # (the window, the function, its ddof)
            size, func, ddof = args
            expr = one._rolled(size, rows, column._plan()[1], func, ddof)
            return column._with(expr, column.name)
        if name == "interpolate":
            if args or kw:
                raise Unsupported("arguments of interpolate")
            keys = one._window_keys(rows)
            return column._with(interpolated(rows, column._plan()[1], keys), None)
        out = planned_method(kinds.groupby, name)(one, *args, **kw)
        return out._with(out._plan()[1], column.name)

    keys, tests = grouped._window_keys(rows), grouped._key_tests(rows)
    return Trace(rows, keys, within, tests, window=window)


def _group_column(grouped: CaptureGroupBy, trace: Trace, name: Hashable) -> Column:
    rows, columns = grouped._plan()
    series = CaptureSeries(grouped._session, name, rows, columns[name])
    of_frame = trace.window and not grouped._one_column()
    return Column(trace, series, of_frame=of_frame)


def summarize(
    grouped: CaptureGroupBy, outputs: dict[Hashable, tuple[Hashable, object]]
) -> CaptureFrame:
    """``_aggregate`` where an aggregate may also be a function."""
    if not any(callable(func) or func == "size" for _, func in outputs.values()):
        return grouped._aggregate(dict(outputs))
    trace = _trace(grouped)
    values: dict[Hashable, Expr] = {}
    unrun = UNRUN.get()
    for name, (column, func) in outputs.items():
        group = _group_column(grouped, trace, column)
        if callable(func):
            values[name] = trace.joined(trace.run(func, group))
            if unrun and trace.troubles:  # (each function has its own)
                trouble = functools.reduce(operator.or_, trace.troubles)
                values[name] = missing_where(trouble, values[name])
                trace.troubles.clear()
        else:
            value = trace.by_name(group._series, cast("str", func))
            values[name] = value._expr
            if func == "size":
                stored = count_dtype(group._series._dtype().to_pandas_dtype())
                values[name] = value._expr.cast(stored)
    return _traced(grouped, trace, values)


def _traced(
    grouped: CaptureGroupBy, trace: Trace, values: dict[Hashable, Expr]
) -> CaptureFrame:
    out = grouped._aggregate(
        {f"out{i}": aggregate for i, aggregate in enumerate(trace.aggregates)}
    )
    assert out._rows is not None
    if trace.troubles:
        trouble = functools.reduce(operator.or_, trace.troubles)
        if UNRUN.get():
            values = {n: missing_where(trouble, expr) for n, expr in values.items()}
        else:
            check_rows(out._rows, trouble)
    keys: dict[Hashable, Expr] = {}
    if not grouped._as_index:
        keys = {name: out._columns[name] for name in grouped._keys}
    if keys.keys() & values.keys():
        raise Unsupported("an aggregate named like a key")
    columns = {**keys, **values}
    for expr in columns.values():
        dtype_of(out._rows, expr)  # an expression the plan refuses fails here
    return CaptureFrame(grouped._session, out._rows, columns)


def _traced_beside_rows(grouped: CaptureGroupBy, trace: Trace, value: Expr) -> Expr:
    """``value``, unless it is another one in eager pandas for some rows."""
    if trace.troubles:
        trouble = functools.reduce(operator.or_, trace.troubles)
        if UNRUN.get():
            return missing_where(trace.beside_rows(trouble), value)
        tests = [trace.beside_rows(trouble), *grouped._key_tests(trace.rows)]
        check_rows(trace.rows, functools.reduce(operator.and_, tests))
    dtype_of(trace.rows, value)
    return value


def transform(grouped: CaptureGroupBy, func: Callable[..., object]) -> Any:
    rows, _ = grouped._plan()
    out: dict[Hashable, CaptureSeries] = {}
    for name in grouped._values():
        trace = _trace(grouped, window=True)
        tree = trace.run(func, _group_column(grouped, trace, name))
        expr = _traced_beside_rows(grouped, trace, trace.joined_beside_rows(tree))
        series = CaptureSeries(grouped._session, name, rows, expr)
        # rows without a group have no value, whatever the function gives
        out[name] = missing_unless(grouped._key_tests(rows), series)
    if grouped._one_column():
        return out[grouped._selection]
    exprs = {name: series._plan()[1] for name, series in out.items()}
    return CaptureFrame(grouped._session, rows, exprs)


def apply(grouped: CaptureGroupBy, func: Any) -> Any:
    if isinstance(func, str):
        if func not in AGGREGATES:
            raise Unsupported("apply of a method's name")
        return grouped._run("apply", func)
    if not callable(func) or not grouped._as_index:
        raise Unsupported("apply with as_index=False")
    trace = _trace(grouped)
    columns = {name: _group_column(grouped, trace, name) for name in grouped._values()}
    one = grouped._one_column()
    group = columns[grouped._selection] if one else Frame(trace, columns)
    value = trace.run(func, group)
    session = grouped._session
    if type(value) is not Series:
        out = _traced(grouped, trace, {"value": trace.joined(value)})
        name = grouped._selection if one else None
        return CaptureSeries(session, name, out._rows, out._columns["value"])
    if one or value.name is not None:
        raise Unsupported("a function that does not give a value per group")
    values = dict(value.items())
    if (
        not values
        or len(values) < len(value)
        or value.index.name is not None
        or not all(is_label(name) for name in values)
        or not all(type(item) is Value for item in values.values())
    ):
        raise Unsupported("a function that does not give a row of values")
    out = _traced(grouped, trace, {n: item._expr for n, item in values.items()})
    rows, exprs = out._plan()
    # each row was one Series, which has one type for its numbers
    types = [dtype_of(rows, expr) for expr in exprs.values()]
    stored = {dtype.to_pandas_dtype() for dtype in types}
    if len(stored) > 1:
        if not all(holds_numbers(dtype) for dtype in types):
            raise Unsupported("a row of values of several types")
        common = find_common_type(list(stored))
        exprs = {name: expr.cast(common) for name, expr in exprs.items()}
    return CaptureFrame(session, rows, exprs)


def filter(grouped: CaptureGroupBy, func: Any) -> Any:
    rows, columns = grouped._plan()
    trace = _trace(grouped)
    trace.window = True
    one = grouped._one_column()
    names = [grouped._selection] if one else as_names(grouped._selection or [*columns])
    group: Any = {name: _group_column(grouped, trace, name) for name in names}
    for column in group.values():
        column._of_frame, column._like = False, Series
    tree = trace.run(func, group[grouped._selection] if one else Frame(trace, group))
    if any(type(leaf) is Column for leaf in leaves(tree)):
        raise Unsupported("a function that does not give one answer")
    test = _traced_beside_rows(grouped, trace, trace.joined_beside_rows(tree))
    if not dtype_of(rows, test).is_boolean():
        raise Unsupported("a filter that is not true or false")
    return grouped._filtered(rows, test)
