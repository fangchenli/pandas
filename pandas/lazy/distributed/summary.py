"""
Functions that read other rows than their own, computed where the rows are.

A running total, a shift or ``x - x.mean()`` needs little from the other
partitions: a few values, and the few rows next to its own. Each partition
returns that as its summary, the summaries of all are combined on one worker,
and what each partition gets back (``Received``) is added to its rows:

- whole-column aggregates become literals. They are computed in two halves,
  as those of an aggregate node are (``split.py``).
- the rows before and after are put around the partition's own, the function
  runs over all of them, and the rows added are dropped again.
- for a function of all rows before, one value stands for them. The rows added
  have it in place of their own (the largest value so far, for ``cum_max``),
  or it is added to the function's result (a running total).

What runs on a partition is an ordinary logical plan each time.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

import numpy as np

import pandas as pd
from pandas.lazy.distributed.frames import together
from pandas.lazy.distributed.split import split_node
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    DataFrameSource,
    Filter,
    Limit,
    Project,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.distributed.split import SplitNode
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import Schema

_PREFIX = "__summary_"
# marks the partition's own rows among the ones around them
_OWN = _PREFIX + "own__"
_ONE = _PREFIX + "one__"
_PREDICATE = _PREFIX + "predicate__"

# the number of rows a function reads: its keyword, and what to subtract
_REACH = {
    "shift": ("periods", 0),
    "diff": ("periods", 0),
    "pct_change": ("periods", 0),
    "lag": ("n", 0),
    "lead": ("n", 0),
}

# What stands for all rows before (or after, for "first") in the rows added:
# the partition's aggregate that gives it
_STANDS_FOR = {"cum_max": "max", "cum_min": "min", "ffill": "last", "bfill": "first"}


class _NotSummedUpError(Exception):
    """An expression whose need of other rows is not summed up here."""


@dataclass(frozen=True)
class Received:
    """What a partition gets back for its summary."""

    before: DataFrame
    after: DataFrame
    # the values of the names that ``Summary`` put into the expressions
    values: dict[str, object]


class Summary:
    """The summary that the expressions of ``node`` need, and the node as
    computed with it."""

    def __init__(self, node: Project | Filter) -> None:
        self.node = node
        self.schema: Schema = node.input.resolve_schema()
        if any(str(name).startswith(_PREFIX) for name in self.schema.names):
            raise _NotSummedUpError
        self.n_before = self.n_after = 0
        # columns computed for the functions, by name: the expression, and
        # what the rows added have in it ("rows" for their own values)
        self.columns: dict[str, tuple[Expr, str]] = {}
        # arguments of whole-column aggregates and the aggregates over them
        self.arguments: dict[str, Expr] = {}
        self.aggregates: dict[str, Expr] = {}
        # numbers that depend on the partitions before: name -> (the total of
        # them, the column it is of)
        self.carried: dict[str, tuple[str, str]] = {}
        exprs = (node.predicate,) if isinstance(node, Filter) else node.exprs
        self.exprs = [self._rewritten(expr._ir) for expr in exprs]
        self.halves = self._split_aggregates()

    # -- the expressions ---------------------------------------------------

    @property
    def reads_neighbours(self) -> bool:
        return bool(self.columns or self.carried)

    def _rewritten(self, ir: IRNode) -> IRNode:
        """``ir`` with columns and named values in place of what needs other
        rows."""
        if isinstance(ir, Alias):
            return Alias(self._rewritten(ir.arg), ir.name)
        if isinstance(ir, Cast):
            return Cast(self._rewritten(ir.arg), ir.target_dtype)
        if not isinstance(ir, Call):
            return ir
        if ir.function == "window" and not ir.kwargs.get("partition_by"):
            return self._rewritten(ir.args[0])
        if ir.is_aggregate:
            return self._aggregate(ir)
        if ir.function in _FUNCTIONS or ir.function.startswith("rolling_"):
            return self._carry(ir)._ir
        return replace(
            ir,
            args=tuple(map(self._rewritten, ir.args)),
            kwargs={key: self._rewritten_kwarg(v) for key, v in ir.kwargs.items()},
        )

    def _rewritten_kwarg(self, value: object) -> object:
        if isinstance(value, (tuple, list)):
            return type(value)(map(self._rewritten_kwarg, value))
        if isinstance(value, dict):
            return {key: self._rewritten_kwarg(v) for key, v in value.items()}
        if isinstance(value, (FieldRef, Literal, Alias, Cast, Call)):
            return self._rewritten(value)
        return value

    def _aggregate(self, ir: Call) -> FieldRef:
        args = []
        for arg in ir.args:
            name = _named(self.arguments, Expr(arg), "argument")
            args.append(FieldRef(name))
        return FieldRef(
            _named(self.aggregates, Expr(replace(ir, args=tuple(args))), "value")
        )

    def _split_aggregates(self) -> SplitNode | None:
        if not self.aggregates:
            return None
        halves = split_node(self._aggregate_over(self.node.input))
        if halves is None:
            raise _NotSummedUpError
        return halves

    def check_types(self, source: Schema) -> None:
        """Raise when the rows do not have the types planned for them.

        The planned type of a window over missing keys is an integer, and its
        values are floats. The casts here would change its missing values."""
        read = set(self.schema.names)
        if isinstance(self.node, Project):
            read = set().union(*map(get_referenced_columns, self.node.exprs))
        for name in self.schema.names:
            if name not in read:
                continue
            planned = self.schema[name].to_pandas_dtype()
            if (found := source[name].to_pandas_dtype()) != planned:
                raise NotImplementedError(
                    f"{name!r} is {found} where {planned} was planned"
                )

    def _aggregate_over(self, source: LogicalPlan) -> Aggregate:
        return Aggregate(self._arguments_of(source), (), _aliased(self.aggregates))

    def _arguments_of(self, source: LogicalPlan) -> LogicalPlan:
        return Project(source, _aliased(self.arguments))

    def _carry(self, ir: Call) -> Expr:
        """A function of the rows around, over the columns added for it."""
        function = ir.function
        if function == "row_index":
            before = self._carried("rows", self._column(lit(1), "rows"))
            shifted = Expr(replace(ir, kwargs={"offset": 0})) + before
            return (shifted + ir.kwargs.get("offset", 0)).cast("int64")
        arg = Expr(ir.args[0]) if ir.args else lit(1)
        if function == "row_number":
            before = self._carried("rows", self._column(lit(1), "rows"))
            return (Expr(ir) + before).cast("int64")
        if function in ("cum_sum", "cum_prod", "cum_mean"):
            return self._running_total(ir, arg)
        if function in _STANDS_FOR and ir.kwargs.get("limit") is None:
            if infer_expr_dtype(arg._ir, self.schema).categorical is not None:
                raise _NotSummedUpError
            if function == "bfill":
                self.n_after = max(self.n_after, 1)
            else:
                self.n_before = max(self.n_before, 1)
            column = self._column(arg, _STANDS_FOR[function])
            return Expr(replace(ir, args=(FieldRef(column),)))

        if function in ("ffill", "bfill"):
            reach = ir.kwargs["limit"] * (1 if function == "ffill" else -1)
        elif function in _REACH:
            reach = ir.kwargs[_REACH[function][0]]
            reach = -reach if function == "lead" else reach
        else:
            window = ir.kwargs["window"]
            if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
                raise _NotSummedUpError
            reach = max(int(window) - 1, 0)
        self.n_before = max(self.n_before, reach)
        self.n_after = max(self.n_after, -reach)
        args = tuple(FieldRef(self._column(Expr(a), "rows")) for a in ir.args)
        return Expr(replace(ir, args=args))

    def _running_total(self, ir: Call, arg: Expr) -> Expr:
        dtype = infer_expr_dtype(arg._ir, self.schema)
        if not (dtype.is_numeric() or dtype.is_boolean()):
            raise _NotSummedUpError
        kind = "product" if ir.function == "cum_prod" else "sum"
        column = self._column(arg, kind)
        before = self._carried(kind, column)
        if kind == "product":
            total = col(column).cum_prod() * before
        else:
            total = col(column).cum_sum() + before
        if ir.function == "cum_mean":
            valid = when(arg.is_not_null()).then(1).otherwise(0)
            counted = self._column(valid, "sum")
            total = total / (col(counted).cum_sum() + self._carried("sum", counted))
        wanted = infer_expr_dtype(ir, self.schema).to_pandas_dtype()
        return total.cast(wanted)

    def _column(self, expr: Expr, added: str) -> str:
        for name, (have, how) in self.columns.items():
            if how == added and repr(have._ir) == repr(expr._ir):
                return name
        name = f"{_PREFIX}column_{len(self.columns)}__"
        self.columns[name] = (expr, added)
        return name

    def _carried(self, total: str, column: str) -> Expr:
        name = f"{_PREFIX}{total}_before_{column}"
        self.carried[name] = (total, column)
        return col(name)

    # -- what a partition returns ------------------------------------------

    def summaries(self, source: LogicalPlan) -> dict[str, LogicalPlan]:
        """The plans over a partition's rows that make its summary."""
        plans: dict[str, LogicalPlan] = {}
        if self.halves is not None:
            plans["aggregates"] = self.halves.partial(self._arguments_of(source), ())
        if self.reads_neighbours:
            rows = self._with_columns(source)
            plans["first"] = Limit(rows, self.n_after)
            plans["last"] = Limit(rows, self.n_before, -1)
            totals = {_ONE: col(_OWN).count()}
            for name, (_, added) in self.columns.items():
                if added != "rows":
                    totals[name] = Expr(
                        Call(added, (FieldRef(name),), is_aggregate=True)
                    )
            plans["totals"] = Aggregate(rows, (), _aliased(totals))
        return plans

    def _with_columns(self, source: LogicalPlan) -> LogicalPlan:
        read = set().union(*(get_referenced_columns(Expr(ir)) for ir in self.exprs))
        if isinstance(self.node, Filter):
            read = set(self.schema.names)
        kept = [name for name in self.schema.names if name in read]
        columns = {name: expr for name, (expr, _) in self.columns.items()}
        own = {**columns, _OWN: lit(True)}
        return Project(source, (*map(col, kept), *_aliased(own)))

    # -- on the worker that combines them ----------------------------------

    def merged_aggregates(self, summaries: list[dict[str, DataFrame]]) -> LogicalPlan:
        """The plan whose one row has the whole-column aggregates."""
        assert self.halves is not None
        states = together([summary["aggregates"] for summary in summaries])
        return self.halves.merge(DataFrameSource(states), ())

    def received(
        self, summaries: list[dict[str, DataFrame]], aggregates: DataFrame | None
    ) -> list[Received]:
        """What each partition gets, given ``merged_aggregates``' result."""
        values = {}
        if aggregates is not None:
            values = {name: aggregates[name].iloc[0] for name in self.aggregates}
        if not self.reads_neighbours:
            nothing = pd.DataFrame()
            return [Received(nothing, nothing, values) for _ in summaries]
        totals = [summary["totals"].iloc[0] for summary in summaries]
        result = []
        for i in range(len(summaries)):
            before = _some_rows([s["last"] for s in summaries[:i]], -self.n_before)
            after = _some_rows([s["first"] for s in summaries[i + 1 :]], self.n_after)
            numbers = {
                name: self._total_before(how, column, totals[:i], len(before))
                for name, (how, column) in self.carried.items()
            }
            result.append(
                Received(
                    self._standing_in(before, totals[:i]),
                    self._standing_in(after, totals[i + 1 :]),
                    {**values, **numbers},
                )
            )
        return result

    def _total_before(
        self, how: str, column: str, totals: list[pd.Series], n_added: int
    ) -> float | np.number:
        if how == "rows":
            # the rows added are counted by the function itself
            return int(sum(total[_ONE] for total in totals)) - n_added
        combine = np.multiply if how == "product" else np.add
        value: float | np.number = 1 if how == "product" else 0
        # a running total of integers wraps around, as NumPy's does
        with np.errstate(all="ignore"):
            for total in totals:
                if not pd.isna(total[column]) or isinstance(total[column], float):
                    value = combine(value, total[column])
        return value

    def _standing_in(self, rows: DataFrame, totals: list[pd.Series]) -> DataFrame:
        """``rows`` with the columns that stand for all rows on their side."""
        rows = rows.copy()
        rows[_OWN] = False
        for name, (_, added) in self.columns.items():
            if added == "rows" or not len(rows):
                continue
            if added in ("sum", "product"):
                value = int(added == "product")
            else:
                known = [t[name] for t in totals if not pd.isna(t[name])]
                if not known:
                    continue  # the rows have no value either
                if added in ("max", "min"):
                    value = max(known) if added == "max" else min(known)
                else:
                    value = known[-1 if added == "last" else 0]
            dtype = rows[name].dtype
            rows[name] = pd.Series([value] * len(rows), index=rows.index, dtype=dtype)
        return rows

    # -- the node, on a partition ------------------------------------------

    def with_values(self, values: dict[str, object]) -> list[Expr]:
        return [Expr(_with_literals(ir, values)) for ir in self.exprs]

    def computed(self, source: LogicalPlan, received: Received) -> LogicalPlan:
        """The node over the partition ``source``, with the rows around it."""
        around: list[LogicalPlan] = [self._with_columns(source)]
        if len(received.before):
            around.insert(0, DataFrameSource(received.before))
        if len(received.after):
            around.append(DataFrameSource(received.after))
        rows = Concat(tuple(around)) if len(around) > 1 else around[0]
        exprs = self.with_values(received.values)
        if isinstance(self.node, Filter):
            names = self.schema.names
            exprs = [*map(col, names), exprs[0].alias(_PREDICATE)]
            own = Filter(Project(rows, (*exprs, col(_OWN))), col(_OWN))
            return Project(Filter(own, col(_PREDICATE)), tuple(map(col, names)))
        exprs = self.typed(exprs, rows.resolve_schema())
        names = [extract_output_name(expr) for expr in exprs]
        own = Filter(Project(rows, (*exprs, col(_OWN))), col(_OWN))
        return Project(own, tuple(map(col, names)))

    def typed(self, exprs: list[Expr], schema: Schema) -> list[Expr]:
        """``exprs`` with the types that the node plans for them: a literal
        may have another one than the aggregate it stands for."""
        planned = self.node.resolve_schema()
        result = []
        for expr, ours in zip(exprs, self.exprs, strict=True):
            name = extract_output_name(Expr(ours))
            wanted = planned[name].to_pandas_dtype()
            ir = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            if infer_expr_dtype(ir, schema).to_pandas_dtype() != wanted:
                expr = Expr(ir).cast(wanted).alias(name)
            result.append(expr)
        return result


_FUNCTIONS = frozenset(
    {*_REACH, *_STANDS_FOR, "row_index", "row_number", "cum_sum", "cum_prod"}
    | {"cum_mean"}
)


def summary_of(node: LogicalPlan) -> Summary | None:
    """The summary that lets ``node`` run on partitions of consecutive rows,
    or None when it is not known how."""
    if not isinstance(node, (Project, Filter)):
        return None
    try:
        return Summary(node)
    except _NotSummedUpError:
        return None


def _named(to: dict[str, Expr], expr: Expr, what: str) -> str:
    """The name in ``to`` of ``expr``."""
    for name, have in to.items():
        if repr(have._ir) == repr(expr._ir):
            return name
    name = f"{_PREFIX}{what}_{len(to)}__"
    to[name] = expr
    return name


def _aliased(exprs: dict[str, Expr]) -> tuple[Expr, ...]:
    return tuple(expr.alias(name) for name, expr in exprs.items())


def _some_rows(frames: list[DataFrame], n: int) -> DataFrame:
    """The first ``n`` rows of ``frames``, or the last ``-n``."""
    if not frames or n == 0:
        return pd.DataFrame()
    rows = together(frames)
    return (rows.head(n) if n > 0 else rows.tail(-n)).reset_index(drop=True)


def _with_literals(ir: IRNode, values: dict[str, object]) -> IRNode:
    if isinstance(ir, FieldRef):
        if ir.name not in values:
            return ir
        value = values[ir.name]
        return Literal(None if value is pd.NA or value is pd.NaT else value)
    if isinstance(ir, Alias):
        return Alias(_with_literals(ir.arg, values), ir.name)
    if isinstance(ir, Cast):
        return Cast(_with_literals(ir.arg, values), ir.target_dtype)
    if isinstance(ir, Call):
        return replace(
            ir,
            args=tuple(_with_literals(arg, values) for arg in ir.args),
            kwargs={k: _literals_in_kwarg(v, values) for k, v in ir.kwargs.items()},
        )
    return ir


def _literals_in_kwarg(value: object, values: dict[str, object]) -> object:
    if isinstance(value, (tuple, list)):
        return type(value)(_literals_in_kwarg(v, values) for v in value)
    if isinstance(value, dict):
        return {key: _literals_in_kwarg(v, values) for key, v in value.items()}
    if isinstance(value, (FieldRef, Alias, Cast, Call)):
        return _with_literals(value, values)
    return value
