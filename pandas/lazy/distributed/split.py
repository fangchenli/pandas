"""
A node computed as two: a first half on each partition, whose small result
moves, and a second half that merges those results.

Both halves are ordinary logical plans that the single-node engine runs, so
no operator knows that it computes half of something. For an aggregate the
first half's result is a table of states (``sum`` and ``count`` for a mean)
with one row per group.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

import numpy as np

from pandas.lazy.distributed.properties import (
    MERGEABLE_AGGREGATES,
    plain_columns,
)
from pandas.lazy.expr import (
    Expr,
    col,
    extract_output_name,
    lit,
    when,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Distinct,
    Filter,
    GroupByHead,
    Limit,
    Project,
    TopK,
)
from pandas.lazy.type_inference import (
    float_in_storage,
    infer_expr_dtype,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

# Aggregates whose partial results are values of the column (or truth
# values) and merge by the aggregate itself, whatever the column's type
_SELECTING = frozenset({"min", "max", "first", "last", "any", "all"})

# the names of the columns made here start with this
_PREFIX = "__split_"
# in the first half of an aggregate without keys: a column of ones, and its
# sum, the number of rows the partition had
_ONE = _PREFIX + "one__"
_ROWS = _PREFIX + "rows__"


_Half: TypeAlias = "Callable[[LogicalPlan, tuple[str, ...]], LogicalPlan]"


@dataclass(frozen=True)
class SplitNode:
    """The two halves, each given its input and the columns of it that are
    row positions (``positions.py``), which its output has too."""

    partial: _Half
    merge: _Half


def split_node(node: LogicalPlan) -> SplitNode | None:
    """The halves of ``node``, or None when it has to see all rows of a
    group (or of the input) at once."""
    if isinstance(node, Aggregate):
        return _split_aggregate(node)
    if isinstance(node, Distinct):
        # equal rows have different positions
        subset = node.subset or tuple(node.input.resolve_schema().names)
        return _twice(replace(node, subset=subset))
    if isinstance(node, (GroupByHead, TopK)):
        return _twice(node)
    if isinstance(node, Limit) and node.offset < 0:
        # the last ``n`` rows are among the last ``n`` of each partition
        return _twice(node)
    if isinstance(node, Limit):
        return _twice(node, replace(node, n=node.n + node.offset, offset=0))
    return None


def _twice(
    node: Distinct | GroupByHead | Limit | TopK,
    first: Distinct | GroupByHead | Limit | TopK | None = None,
) -> SplitNode:
    """``node`` (or ``first``) on each partition and ``node`` once more: the
    result over some rows has all of them that the result over every row
    needs. They keep their columns, positions included."""
    partial = first if first is not None else node
    return SplitNode(
        lambda source, positions: replace(partial, input=source),
        lambda states, positions: replace(node, input=states),
    )


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


class _NoSplitError(Exception):
    """An aggregate that is not computed from states here."""


class _States:
    """The columns of both halves of an aggregate, filled in one aggregate
    at a time. An ``Aggregate`` node reads bare columns only, so whatever is
    computed for it is a column of a projection below it."""

    def __init__(self, schema: Schema, keys: list[str]) -> None:
        self.schema = schema
        self.keys = keys
        # first half: columns computed from the rows, and their aggregates
        self.inputs: dict[str, Expr] = {}
        self.partial: dict[str, Expr] = {}
        # second half: columns computed from the states, in rounds because
        # one round reads the columns of the last, and their aggregates
        self.derived: tuple[dict[str, Expr], ...] = ({}, {}, {})
        self.merged: dict[str, Expr] = {}

    def final(self, ir: IRNode) -> Expr:
        """The value of the aggregate ``ir`` from the merged states."""
        if isinstance(ir, Alias):
            ir = ir.arg
        if (
            not isinstance(ir, Call)
            or ir.function not in MERGEABLE_AGGREGATES
            or not ir.kwargs.keys() <= {"ddof"}
            or len(ir.args) != 1
            or not isinstance(ir.args[0], FieldRef)
        ):
            raise _NoSplitError
        function, column = ir.function, ir.args[0].name
        if function in _SELECTING:
            state = self._add(self.partial, _aggregate(function, col(column)))
            return self._add(self.merged, _aggregate(function, state))
        if function == "count":
            return self._total(column)

        dtype = self.schema[column]
        kind = _number_kind(dtype)
        if kind is None:
            raise _NoSplitError
        if function in ("sum", "product"):
            if self.keys and kind == "i" and _is_narrow(dtype):
                # a group's sum has the column's width when it fits and 64
                # bits when not, which the sums of its parts do not tell
                raise _NoSplitError
            values = self._floats(column) if kind == "f" else col(column)
            state = self._add(self.partial, _aggregate(function, values))
            if kind == "i":
                return self._add(self.merged, _aggregate(function, state))
            if function == "sum":
                return self._sum_of_floats(state)
            # no value at all is missing (over a whole Arrow column) or 1
            count = self._add(self.partial, col(column).count())
            return self._keeping_nan(function, state, state.is_null() & (count > 0))
        if function == "mean":
            # also of integers: a sum of floats does not wrap around
            total = self._add(self.partial, self._floats(column).sum())
            return self._sum_of_floats(total) / self._total(column)
        missing = float("nan") if dtype.na_semantics == "nan" else None
        return self._spread(function, column, ir.kwargs.get("ddof", 1), missing)

    def _spread(
        self, function: str, column: str, ddof: int, missing: float | None
    ) -> Expr:
        """std or var: the squared deviations from each partition's mean,
        moved to the mean of all partitions."""
        values = self._floats(column)
        count = self._add(self.partial, col(column).count())
        mean = self._add(self.partial, values.mean())
        spread = self._add(self.partial, values.var(ddof=0))
        product, counted = (count * mean).sum(), count.sum()
        if self.keys:
            by: list[str | Expr] = list(self.keys)
            product, counted = product.over(by), counted.over(by)
        centre = self._add(self.derived[0], product / counted)
        shifted = count * (spread + (mean - centre) * (mean - centre))
        # a partition without a value of the group adds nothing
        shifted = when(count > 0).then(shifted).otherwise(0.0)
        squares = self._add(self.derived[1], shifted)
        free = self._total(column) - ddof
        total = self._sum_of_floats(squares, round_=2)
        result = when(free > 0).then(total / free).otherwise(missing)
        return result**0.5 if function == "std" else result

    def _floats(self, column: str) -> Expr:
        """``column`` as float64 in its own storage: float32 states would
        round once more."""
        wanted = float_in_storage(self.schema[column]).to_pandas_dtype()
        if self.schema[column].to_pandas_dtype() == wanted:
            return col(column)
        return self._add(self.inputs, col(column).cast(wanted))

    def _total(self, column: str) -> Expr:
        """The number of values of ``column``."""
        count = self._add(self.partial, col(column).count())
        return self._add(self.merged, count.sum())

    def _sum_of_floats(self, state: Expr, round_: int = 0) -> Expr:
        # a sum over no values is 0, so a missing one is a NaN
        return self._keeping_nan("sum", state, state.is_null(), round_)

    def _keeping_nan(
        self, function: str, state: Expr, is_nan: Expr, round_: int = 0
    ) -> Expr:
        """The merged ``state``, or NaN when one of the states is NaN and not
        merely missing: the result of ``inf - inf`` or ``inf * 0``, which
        merging would take for a missing value and skip."""
        value = self._add(self.merged, _aggregate(function, state))
        flag = self._add(self.derived[round_], when(is_nan).then(1).otherwise(0))
        n_nan = self._add(self.merged, flag.sum())
        return when(n_nan == 0).then(value).otherwise(float("nan"))

    def _add(self, to: dict[str, Expr], expr: Expr) -> Expr:
        """The column of ``to`` that holds ``expr``."""
        for name, have in to.items():
            if repr(have._ir) == repr(expr._ir):
                return col(name)
        steps = (self.inputs, self.partial, *self.derived, self.merged)
        step = next(i for i, columns in enumerate(steps) if columns is to)
        name = f"{_PREFIX}{step}_{len(to)}__"
        to[name] = expr
        return col(name)


def _aggregate(function: str, column: Expr) -> Expr:
    return Expr(Call(function, (column._ir,), is_aggregate=True))


def _number_kind(dtype: LazyDtype) -> str | None:
    """ "i", "f", or None for a type whose sums are not split."""
    if dtype.numpy_dtype is None or not (dtype.is_numeric() or dtype.is_boolean()):
        return None
    kind = np.dtype(dtype.numpy_dtype).kind
    if kind in "iub":
        return "i"
    return "f" if kind == "f" else None


def _is_narrow(dtype: LazyDtype) -> bool:
    """An integer type of less than 64 bits."""
    return np.dtype(dtype.numpy_dtype).kind in "iu" and (
        np.dtype(dtype.numpy_dtype).itemsize < 8
    )


def _with_columns(
    source: LogicalPlan, keep: Iterable[str], columns: dict[str, Expr]
) -> LogicalPlan:
    """``source``'s columns ``keep`` and the computed ``columns``."""
    if not columns:
        return source
    computed = (expr.alias(name) for name, expr in columns.items())
    return Project(source, (*map(col, keep), *computed))


def _split_aggregate(node: Aggregate) -> SplitNode | None:
    schema = node.input.resolve_schema()
    keys = [extract_output_name(expr) for expr in node.group_by]
    if len(plain_columns(node.group_by)) < len(keys):
        return None
    if any(str(name).startswith(_PREFIX) for name in (*schema.names, *keys)):
        return None  # split already, or a name a state would have
    states = _States(schema, keys)
    try:
        finals = [(extract_output_name(e), states.final(e._ir)) for e in node.agg_exprs]
    except _NoSplitError:
        return None

    if not keys:
        # over no rows an aggregate is one row of nothing, which would count
        # as a group (and make integers floats)
        states.inputs[_ONE] = lit(1)
        states.partial[_ROWS] = col(_ONE).sum()
    read = {column for column, _ in plain_columns(node.group_by)}
    for expr in states.partial.values():
        read |= get_referenced_columns(expr)
    kept = [name for name in schema.names if name in read]

    def partial(source: LogicalPlan, positions: tuple[str, ...]) -> LogicalPlan:
        source = _with_columns(source, (*kept, *positions), states.inputs)
        aggregates = tuple(e.alias(name) for name, e in states.partial.items())
        aggregates += _of_first_row(positions)
        result: LogicalPlan = Aggregate(source, node.group_by, aggregates)
        return result if keys else Filter(result, col(_ROWS) > 0)

    def merged(source: LogicalPlan, positions: tuple[str, ...]) -> Aggregate:
        for columns in states.derived:
            source = _with_columns(source, source.resolve_schema().names, columns)
        by = tuple(map(col, keys))
        aggregates = tuple(e.alias(name) for name, e in states.merged.items())
        return Aggregate(source, by, aggregates + _of_first_row(positions))

    # a value computed in float64 goes back to the type the node has. That is
    # decided by the planned types: the smallest of no integers is a NaN in
    # the states, and stays one
    planned = merged(partial(node.input, ()), ()).resolve_schema()
    out = node.resolve_schema()
    exprs = [col(key) for key in keys]
    for name, value in finals:
        wanted = out[name].to_pandas_dtype()
        if infer_expr_dtype(value._ir, planned).to_pandas_dtype() != wanted:
            value = value.cast(wanted)
        exprs.append(value.alias(name))

    def merge(source: LogicalPlan, positions: tuple[str, ...]) -> LogicalPlan:
        return Project(merged(source, positions), (*exprs, *map(col, positions)))

    return SplitNode(partial, merge)


def _of_first_row(positions: tuple[str, ...]) -> tuple[Expr, ...]:
    """A group's position: its first row's. Rows are in the order of their
    positions within a partition."""
    return tuple(col(name).first().alias(name) for name in positions)
