"""
Steps that the planner does not know, made of steps that it knows.

``capture`` and ``to_query`` have some steps as one node or function, for which a
database has an own word: the value beside a key of another table, a window of time
within groups, a correlation, a row for each bin of time. Before such a query runs
here, ``lowered`` puts joins, and sources that are computed when they are read, in
their place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas.errors import InvalidIndexError

from pandas import (
    Index,
    Series,
    Timedelta,
)
from pandas.lazy.expr import (
    Expr,
    col,
)
from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    AllBins,
    Join,
    LogicalPlan,
    Project,
    with_fields,
    with_inputs,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.types import Schema
from pandas.lazy.walk import each_node
from pandas.lazy.when_run import (
    RowsWhenRun,
    SourceWhenRun,
    collected,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas import DataFrame
    from pandas.lazy.ir import IRNode


def lowered(plan: LogicalPlan) -> LogicalPlan:
    """``plan`` without the steps that only ``to_query`` knows, or itself."""
    if not any(map(_is_unknown, each_node(plan))):
        return plan
    done: dict[int, LogicalPlan] = {}

    def visit(node: LogicalPlan) -> LogicalPlan:
        if id(node) not in done:
            new = with_inputs(node, visit)
            done[id(node)] = _lowered_node(new) if _is_unknown(new) else new
        return done[id(node)]

    return visit(plan)


def _is_unknown(node: LogicalPlan) -> bool:
    return isinstance(node, AllBins) or any(
        True for expr in _exprs_of(node) for _ in _calls_in(expr._ir)
    )


def _exprs_of(node: LogicalPlan) -> Iterator[Expr]:
    for value in node.__dict__.values():
        for item in value if type(value) is tuple else (value,):
            if type(item) is Expr:
                yield item


def _calls_in(ir: IRNode) -> Iterator[Call]:
    """The calls that are lowered, those within others first."""
    if type(ir) is FieldRef:
        return
    for child in child_nodes(ir) or ():
        yield from _calls_in(child)
    if isinstance(ir, Call) and (
        ir.function in ("lookup", "corr", "as_category")
        or _window_by_time(ir) is not None
    ):
        yield ir


def _window_by_time(ir: Call) -> Call | None:
    """The call of ``rolling_time`` that is taken over groups by ``ir``."""
    if ir.function != "window":
        return None
    (inner,) = ir.args
    is_it = isinstance(inner, Call) and inner.function == "rolling_time"
    return inner if is_it else None  # type: ignore[return-value]


def _lowered_node(node: LogicalPlan) -> LogicalPlan:
    if isinstance(node, AllBins):
        return _source("bins", _EveryBin(node), node.resolve_schema())
    if isinstance(node, Aggregate) and any(
        call.function == "corr"
        for expr in node.agg_exprs
        for call in _calls_in(expr._ir)
    ):
        return _with_correlations(node)
    names, out = node.resolve_schema().names, _without_categories(node)
    while True:
        calls = {id(call): call for e in _exprs_of(out) for call in _calls_in(e._ir)}
        ready = [
            call
            for call in calls.values()
            if not any(True for arg in call.args for _ in _calls_in(arg))
        ]
        if not ready:
            break
        out = _with_columns_for(out, ready)
    if out.resolve_schema().names != names:
        out = Project(out, tuple(map(col, names)))
    return out


def _without_categories(node: LogicalPlan) -> LogicalPlan:
    """``node`` with text in the place of text as categories, whose values and order
    are the same."""
    texts = {
        id(call): call.args[0]
        for expr in _exprs_of(node)
        for call in _calls_in(expr._ir)
        if call.function == "as_category"
    }
    return _with_replaced(node, texts) if texts else node


def _with_columns_for(node: LogicalPlan, calls: list[Call]) -> LogicalPlan:
    """``node`` that reads columns in the place of ``calls``."""
    (below,) = node.children()
    taken = {*below.resolve_schema().names}
    if isinstance(node, (Project, Aggregate)):
        # (what a computed source does not need to have)
        read = set().union(*map(get_referenced_columns, _exprs_of(node)))
        kept = [name for name in below.resolve_schema().names if name in read]
        if kept and len(kept) < len(taken):
            below = Project(below, tuple(map(col, kept)))
    columns: dict[int, IRNode] = {}
    windows: dict[str, Call] = {}
    for call in calls:
        name = _free("found", taken)
        columns[id(call)] = FieldRef(name)
        if call.function == "lookup":
            below = _with_found(below, call, name, taken)
        else:
            windows[name] = call
    if windows:
        below = _with_windows(below, windows)
    return _with_replaced(with_inputs(node, lambda _: below), columns)


def _with_replaced(node: LogicalPlan, new_nodes: dict[int, IRNode]) -> LogicalPlan:
    return with_fields(
        node,
        **{
            name: new
            for name, value in node.__dict__.items()
            if (new := _replaced(value, new_nodes)) is not value
        },
    )


def _free(base: str, taken: set[str]) -> str:
    n = len(taken)
    while f"__{base}_{n}" in taken:
        n += 1
    taken.add(f"__{base}_{n}")
    return f"__{base}_{n}"


def _replaced(value: object, new: dict[int, IRNode]) -> object:
    """An expression, or a tuple with some, with ``new`` nodes, by ids of old ones."""
    if type(value) is Expr:
        return _with_nodes(value, new)
    if type(value) is tuple and any(type(item) is Expr for item in value):
        out = tuple(_replaced(item, new) for item in value)
        return value if all(map(_same, out, value)) else out
    return value


def _with_nodes(expr: Expr, new: dict[int, IRNode]) -> Expr:
    def of(ir: IRNode) -> IRNode:
        return of(new[id(ir)]) if id(ir) in new else with_child_nodes(ir, of)

    ir = of(expr._ir)
    return expr if ir is expr._ir else Expr(ir)


def _same(a: object, b: object) -> bool:
    return a is b


def _all_of(plan: LogicalPlan) -> tuple[Expr, ...]:
    return tuple(map(col, plan.resolve_schema().names))


def _frame(plan: LogicalPlan) -> LazyDataFrame:
    return LazyDataFrame(plan, plan.resolve_schema())


def _source(name: str, rows: RowsWhenRun, schema: Schema) -> LogicalPlan:
    rows.name = name
    return SourceWhenRun(rows, schema)


# --- the value beside a key of another table ---


def _with_found(
    below: LogicalPlan, call: Call, name: str, taken: set[str]
) -> LogicalPlan:
    """The rows of ``below``, with what ``call`` finds as a column ``name``."""
    table = call.kwargs["table"]
    schema = table.resolve_schema()
    key = _free("key", taken)
    renamed = Project(table, (col("key").alias(key), col("value").alias(name)))
    source = _source(
        "table",
        _UniqueKeys(_frame(renamed), key),
        Schema({key: schema["key"], name: schema["value"]}),
    )
    keyed = Project(below, (*_all_of(below), Expr(call.args[0]).alias(key)))
    joined = Join(keyed, source, on=(key,), how="left")
    return Project(joined, (*_all_of(below), col(name)))


@dataclass
class _UniqueKeys(RowsWhenRun):
    """A table in which each key is once, as pandas needs to look them up."""

    frame: LazyDataFrame
    key: str

    def _run(self) -> DataFrame:
        rows = collected(self.frame)
        if not Index(rows[self.key]).is_unique:
            raise InvalidIndexError(
                "Reindexing only valid with uniquely valued Index objects"
            )
        return rows


# --- windows of a length of time ---


def _with_windows(below: LogicalPlan, calls: dict[str, Call]) -> LogicalPlan:
    schema = below.resolve_schema()
    fields = {name: schema[name] for name in schema.names}
    fields |= {name: infer_expr_dtype(call, schema) for name, call in calls.items()}
    return _source("windows", _Windows(_frame(below), calls), Schema(fields))


@dataclass
class _Windows(RowsWhenRun):
    """The rows of ``frame``, and a column for each of ``calls``."""

    frame: LazyDataFrame
    calls: dict[str, Call]

    def _run(self) -> DataFrame:
        shown, given = self.frame.columns, {}
        for name, call in self.calls.items():
            value, time = cast("Call", call.args[0]).args
            by = call.kwargs["partition_by"]
            for i, ir in enumerate((value, time, *by)):
                given[f"{name}_{i}"] = Expr(ir)
        rows = collected(
            self.frame.with_columns(*(e.alias(name) for name, e in given.items()))
        )
        out = rows[shown]
        for name, call in self.calls.items():
            n_keys = len(call.kwargs["partition_by"])
            value, time, *by = (f"{name}_{i}" for i in range(2 + n_keys))
            how = cast("Call", call.args[0]).kwargs
            found = _rolled(rows[[value, time, *by]], value, time, by, **how)
            out = out.assign(**{name: found.array})
        return out


def _rolled(
    rows: DataFrame,
    value: str,
    time: str,
    by: list[str],
    function: str,
    length: Timedelta,
    min_periods: int | None,
) -> Series:
    """``function`` of the rows less than ``length`` before each row."""
    one = "one"
    period = f"{length // Timedelta(microseconds=1)}us"
    windows = (
        rows.assign(**{one: 1.0}).lazy().rolling(time, period=period, by=by or None)
    )
    counted = one if function == "count" else value
    out = collected(
        windows.agg(
            getattr(col(value), function)().alias("out"),
            col(counted).count().alias("n"),
        )
    )
    least = min_periods
    if least is None:
        least = 0 if function == "count" else 1
    return out["out"].where(out["n"] >= least)


# --- correlations ---


def _with_correlations(node: Aggregate) -> LogicalPlan:
    """One row: the correlations, which are computed together, and the rest."""
    if node.group_by:
        raise NotImplementedError("a correlation within groups")
    schema = node.input.resolve_schema()
    columns: dict[str, tuple[str, Expr]] = {}  # by their text
    found: dict[int, IRNode] = {}
    pairs: dict[str, tuple[str, str]] = {}
    others: list[Expr] = []
    shown: list[Expr] = []
    for expr in node.agg_exprs:
        calls = [call for call in _calls_in(expr._ir) if call.function == "corr"]
        if not calls:
            others.append(expr)
            shown.append(col(extract_output_name(expr)))
            continue
        for call in calls:
            pair = []
            for ir in call.args:
                name = f"x{len(columns)}"
                pair.append(columns.setdefault(repr(ir), (name, Expr(ir)))[0])
            name = f"__corr_{len(pairs)}"
            pairs[name] = pair[0], pair[1]
            found[id(call)] = FieldRef(name)
        shown.append(_with_nodes(expr, found))
    given = tuple(expr.alias(name) for name, expr in columns.values())
    first = next(
        iter(_calls_in(next(e for e in node.agg_exprs if e not in others)._ir))
    )
    dtype = infer_expr_dtype(first, schema)
    out = _source(
        "correlations",
        _Correlations(_frame(Project(node.input, given)), pairs),
        Schema(dict.fromkeys(pairs, dtype)),
    )
    if others:
        out = Join(Aggregate(node.input, (), tuple(others)), out, how="cross")
    return Project(out, tuple(shown))


@dataclass
class _Correlations(RowsWhenRun):
    frame: LazyDataFrame
    pairs: dict[str, tuple[str, str]]

    def _run(self) -> DataFrame:
        from pandas import DataFrame

        table = collected(self.frame).corr()
        return DataFrame({name: [table.at[pair]] for name, pair in self.pairs.items()})


# --- every bin of time ---


class _EveryBin(RowsWhenRun):
    def __init__(self, node: AllBins) -> None:
        self._node = node

    def _run(self) -> DataFrame:
        node = self._node
        rows = collected(_frame(node.input))
        rows = rows.dropna(subset=[node.first, node.last], ignore_index=True)
        first, last = rows[node.first], rows[node.last]
        start, end = (x.to_numpy("datetime64[us]") for x in (first, last))
        number, unit = node.step
        kept = "M" if unit == "MONTH" else "us"
        start, end = (x.astype(f"datetime64[{kept}]") for x in (start, end))
        by = np.timedelta64(number, {"MONTH": "M", "DAY": "D"}.get(unit, "s"))  # type: ignore[call-overload]
        by = by.astype(f"timedelta64[{kept}]")
        count = (end - start) // by + 1
        at = np.repeat(np.arange(len(rows)), count)
        nth = np.arange(len(at)) - np.repeat(np.cumsum(count) - count, count)
        times = Series((start[at] + nth * by).astype("datetime64[us]"))
        out = rows.drop(columns=[node.first, node.last]).take(at)
        out = out.reset_index(drop=True)
        return out.assign(**{node.time: times.astype(first.dtype)})
