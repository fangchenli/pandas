"""
What expressions and plan nodes need from the way rows are split.

Both analyses fail closed: a function this module does not know needs every
row on one worker, and a node it does not know is taken to observe the
order of its input.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import TYPE_CHECKING

from pandas.core.dtypes.common import is_integer_dtype

from pandas.lazy.expr_props import (
    ROW_WISE_FUNCTIONS,
    child_nodes,
    is_order_transparent,
    is_row_wise,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    Distinct,
    Filter,
    Join,
    Limit,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TopK,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import Schema

# Aggregates that can be computed per partition and merged from a state of
# fixed size: mean from (sum, count), std and var from (count, mean, sum of
# squared deviations), first and last from (value, row position).
MERGEABLE_AGGREGATES = frozenset(
    {
        "sum",
        "count",
        "min",
        "max",
        "mean",
        "std",
        "var",
        "first",
        "last",
        "any",
        "all",
        "product",
    }
)

# Functions of a row and the rows before (or after) it that a partition can
# compute from its own rows and a short summary of the partitions next to
# it: a running total, the last valid value, the last few rows.
CARRY_FUNCTIONS = frozenset(
    {
        "shift",
        "lag",
        "lead",
        "diff",
        "pct_change",
        "row_number",
        "row_index",
        "cum_sum",
        "cum_max",
        "cum_min",
        "cum_prod",
        "cum_mean",
        "ffill",
        "bfill",
        "rolling_apply",
        "rolling_argmax",
        "rolling_argmin",
        "rolling_corr",
        "rolling_count",
        "rolling_cov",
        "rolling_kurt",
        "rolling_max",
        "rolling_mean",
        "rolling_median",
        "rolling_min",
        "rolling_quantile",
        "rolling_rank",
        "rolling_skew",
        "rolling_std",
        "rolling_sum",
        "rolling_var",
    }
)


@dataclass
class Needs:
    """What the expressions of one projection or filter need. All empty:
    each row is computed from itself."""

    # carry functions, which read neighbouring rows in row order
    carries: list[str] = field(default_factory=list)
    # whole-column aggregates, whose one value goes to every row
    aggregates: list[str] = field(default_factory=list)
    # False when one of them is the first or last value in row order
    aggregates_order_free: bool = True
    # the partition keys of each window
    windows: list[frozenset[str]] = field(default_factory=list)
    # functions that need every row in one place
    everything: list[str] = field(default_factory=list)


def expression_needs(exprs: Iterable[Expr]) -> Needs:
    """What ``exprs``, computed together, need from the split."""
    needs = Needs()
    for expr in exprs:
        _add_needs(expr._ir, needs)
    return needs


def _add_needs(ir: IRNode, needs: Needs) -> None:
    if isinstance(ir, (FieldRef, Literal)):
        return
    if isinstance(ir, (Alias, Cast)):
        _add_needs(ir.arg, needs)
        return
    if not isinstance(ir, Call):
        needs.everything.append(type(ir).__name__)
        return
    children = child_nodes(ir) or ()
    if ir.function == "window":
        _add_window(ir, needs)
    elif (
        ir.function not in ROW_WISE_FUNCTIONS
        and children
        and not any(map(_reads_columns, children))
    ):
        # of a constant: that of one row, or (``over()``) of as many as there are, and
        # so not what the workers' own results add up to
        needs.everything.append(ir.function)
    elif ir.is_aggregate:
        if ir.function in MERGEABLE_AGGREGATES and all(map(is_row_wise, children)):
            needs.aggregates.append(ir.function)
            if not is_order_transparent(ir):
                needs.aggregates_order_free = False
        else:
            needs.everything.append(ir.function)
    elif ir.function in ROW_WISE_FUNCTIONS:
        for child in children:
            _add_needs(child, needs)
    elif ir.function in CARRY_FUNCTIONS and all(map(is_row_wise, children)):
        needs.carries.append(ir.function)
    else:
        needs.everything.append(ir.function)


def _reads_columns(ir: IRNode) -> bool:
    return isinstance(ir, FieldRef) or any(map(_reads_columns, child_nodes(ir) or ()))


def _add_window(ir: Call, needs: Needs) -> None:
    keys = ir.kwargs.get("partition_by") or ()
    if not keys:
        # one group of all rows: the same as the expression without over()
        for arg in ir.args:
            _add_needs(arg, needs)
        return
    # (a worker has the rows of its groups, not the rows beside them or all of them)
    if not all(isinstance(key, FieldRef) for key in keys) or not all(
        is_row_wise(arg) for call in ir.args for arg in child_nodes(call) or ()
    ):
        needs.everything.append("window")
        return
    # with all rows of a group on one worker, in order, any function of the
    # group can run there
    needs.windows.append(frozenset(key.name for key in keys))


# ---------------------------------------------------------------------------
# Rounding
# ---------------------------------------------------------------------------

# Functions of several rows whose result is one of their values, or counts
# them. Any other that returns a float may add floats, and the last digits of
# a sum depend on how the workers divided the rows.
_EXACT = frozenset(
    {
        "all",
        "any",
        "bfill",
        "count",
        "cum_max",
        "cum_min",
        "dense_rank",
        "diff",
        "ffill",
        "first",
        "lag",
        "last",
        "lead",
        "max",
        "median",
        "min",
        "n_unique",
        "pct_change",
        "quantile",
        "rank",
        "rolling_argmax",
        "rolling_argmin",
        "rolling_count",
        "rolling_max",
        "rolling_median",
        "rolling_min",
        "rolling_quantile",
        "rolling_rank",
        "row_index",
        "row_number",
        "shift",
    }
)


def may_round(ir: IRNode, schema: Schema) -> bool:
    """Whether the last digits of ``ir`` can depend on how rows are divided."""
    if is_row_wise(ir):
        return False
    below = child_nodes(ir)
    if below is None:
        return True
    if isinstance(ir, Call) and ir.function not in ROW_WISE_FUNCTIONS | _EXACT:
        dtype = infer_expr_dtype(ir, schema).to_pandas_dtype()
        if not is_integer_dtype(dtype):
            return True
    return any(may_round(child, schema) for child in below)


# ---------------------------------------------------------------------------
# Row order
# ---------------------------------------------------------------------------


def plain_columns(exprs: Iterable[Expr]) -> list[tuple[str, str]]:
    """(input column, output name) of each bare or renamed column."""
    pairs = []
    for expr in exprs:
        ir = expr._ir
        name = None
        if isinstance(ir, Alias):
            name, ir = ir.name, ir.arg
        if isinstance(ir, FieldRef):
            pairs.append((ir.name, name if name is not None else ir.name))
    return pairs


def row_identity(node: LogicalPlan) -> frozenset[str] | None:
    """Columns whose values together differ between any two rows of
    ``node``'s output, or None when no such columns are known. Empty for an
    output of one row."""
    if isinstance(node, Aggregate):
        keys = plain_columns(node.group_by)
        if len(keys) < len(node.group_by):
            return None
        return frozenset(name for _, name in keys)
    if isinstance(node, Distinct):
        return frozenset(node.subset or node.resolve_schema().names)
    if isinstance(node, (Filter, Limit, Sort, TopK)):
        return row_identity(node.input)
    if isinstance(node, Join) and node.how in ("semi", "anti"):
        return row_identity(node.left)
    if isinstance(node, Project):
        inner = row_identity(node.input)
        if inner is None:
            return None
        renamed = dict(plain_columns(node.exprs))
        if not inner <= renamed.keys():
            return None
        return frozenset(renamed[name] for name in inner)
    return None


def order_observed(root: LogicalPlan, ordered: bool = True) -> dict[int, bool]:
    """For each node (by ``id``): does anything see its output's row order?

    The result itself does unless ``ordered`` is False, because ``collect``
    returns eager's order. A node shared by several consumers is observed when
    any of them sees it.
    """
    observed: dict[int, bool] = {}

    def visit(node: LogicalPlan, seen: bool) -> None:
        before = observed.get(id(node))
        if before is not None and before >= seen:
            return
        observed[id(node)] = seen
        for child, child_seen in _input_order_observed(node, seen):
            visit(child, child_seen)

    visit(root, ordered)
    return observed


def _input_order_observed(
    node: LogicalPlan, seen: bool
) -> list[tuple[LogicalPlan, bool]]:
    if isinstance(node, (Sort, TopK)):
        # stable: rows with equal keys keep their input order
        identity = row_identity(node.input)
        by = {column for column, _ in plain_columns(node.by)}
        in_order = all(is_order_transparent(e._ir) for e in node.by)
        return [(node.input, not in_order or identity is None or not identity <= by)]
    if isinstance(node, Aggregate):
        # groups come in the order of their first rows
        in_order = all(is_order_transparent(e._ir) for e in node.agg_exprs)
        return [(node.input, not in_order or (seen and bool(node.group_by)))]
    if isinstance(node, Project):
        in_order = all(is_order_transparent(e._ir) for e in node.exprs)
        return [(node.input, seen or not in_order)]
    if isinstance(node, Filter):
        return [(node.input, seen or not is_order_transparent(node.predicate._ir))]
    if isinstance(node, Distinct):
        # with a subset, the first row of each value is kept
        return [(node.input, seen or node.subset is not None)]
    if isinstance(node, Join):
        # a semi or anti join only asks whether the right side has the key
        right = seen and node.how not in ("semi", "anti")
        return [(node.left, seen), (node.right, right)]
    if isinstance(node, AsofJoin):
        # of right rows with equal keys, the last one matches
        return [(node.left, seen), (node.right, True)]
    if isinstance(node, (Concat, SetIndex)):
        return [(child, seen) for child in node.children()]
    if isinstance(node, ResetIndex):
        # the index may be the row number
        return [(node.input, seen or not node.drop)]
    return [(child, True) for child in node.children()]
