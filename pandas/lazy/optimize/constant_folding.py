"""Optimizer pass: constants computed while planning, conditions without them."""

from __future__ import annotations

from dataclasses import replace
import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import split_operands
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.optimize.base import ExpressionPass
from pandas.lazy.optimize.predicates import all_of
from pandas.lazy.optimize.utils import (
    counted_column,
    extract_output_name,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    DataFrameSource,
    Filter,
    Join,
    LogicalPlan,
    Project,
    with_fields,
)
from pandas.lazy.types import column_names
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from pandas.lazy.types import Schema


def _never_missing(schema: Schema, name: str) -> bool:
    """A NumPy int / uint / bool column: no value can be missing."""
    if name not in schema:
        return False
    dtype = schema[name]
    return (
        not dtype.nullable
        and dtype.arrow_type is None
        and dtype.pandas_dtype is None
        and dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iub"
    )


def _fixed_width_numpy(schema: Schema, name: str) -> bool:
    """A plain NumPy number, bool, datetime or timedelta column (not a
    masked one: its count is counted as masked)."""
    if name not in schema:
        return False
    dtype = schema[name]
    return (
        dtype.arrow_type is None
        and dtype.pandas_dtype is None
        and dtype.na_semantics == "nan"
        and dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iubfmM"
    )


def _counts_on_read_columns(
    source: LogicalPlan, group_by: tuple[Expr, ...], agg_exprs: tuple[Expr, ...]
) -> tuple[Expr, ...] | None:
    """``count(x)`` of a column that cannot miss a value counts rows, so it
    may count any other such column instead: one the aggregate reads
    anyway, which leaves ``x`` unread (ClickBench's COUNT(*) is
    ``count(WatchID)``; q31 gathered 8 bytes a kept row for it). None when
    nothing changes."""
    counted = {
        i: name
        for i, e in enumerate(agg_exprs)
        if (name := counted_column(e._ir)) is not None
    }
    if not counted:
        return None
    aggregated: set[str] = set()
    for i, e in enumerate(agg_exprs):
        if i not in counted:
            aggregated |= get_referenced_columns(e)
    read = set(aggregated)
    for e in group_by:
        read |= get_referenced_columns(e)
    if all(name in read for name in counted.values()) or any(
        isinstance(node, (Join, Concat)) for node in each_node(source)
    ):
        return None
    if source.may_hide_missing():
        return None
    schema = source.resolve_schema()
    # (an aggregated column, not a key: a count of a join's one side is
    # pushed below the join, ``eager_agg``)
    stand_in = next((c for c in sorted(aggregated) if _never_missing(schema, c)), None)
    if stand_in is None:
        # a group key: a group's rows all hold its (present) key, so the
        # key's count is the group's size (q43 counts rows by minute)
        stand_in = next(
            (
                e._ir.name
                for e in group_by
                if isinstance(e._ir, FieldRef)
                and _fixed_width_numpy(schema, e._ir.name)
            ),
            None,
        )
    if stand_in is None:
        # a column that a filter just below reads
        stand_in = next(
            (c for c in sorted(_tested_columns(source)) if _never_missing(schema, c)),
            None,
        )
    if stand_in is None:
        return None
    replaced = [
        i
        for i, name in counted.items()
        if name not in read | {stand_in} and _never_missing(schema, name)
    ]
    if not replaced:
        return None
    new_exprs = list(agg_exprs)
    for i in replaced:
        out = extract_output_name(agg_exprs[i])
        new_exprs[i] = Expr(
            Alias(Call("count", (FieldRef(stand_in),), is_aggregate=True), out)
        )
    return tuple(new_exprs)


def _tested_columns(plan: LogicalPlan) -> set[str]:
    """The columns that the filters read that ``plan`` ends in, before or after row-wise
    projections."""
    tested: set[str] = set()
    while isinstance(plan, (Filter, Project)):
        if isinstance(plan, Filter):
            tested |= get_referenced_columns(plan.predicate)
        plan = plan.input
    return tested


def selects_whole_frame(plan: Project) -> bool:
    """Whether ``plan`` is every column of an unnarrowed frame source, in
    order, unrenamed."""
    source = plan.input
    if not isinstance(source, DataFrameSource) or source.columns is not None:
        return False
    names = column_names(source.df.columns)
    if len(plan.exprs) != len(names):
        return False
    for expr, name in zip(plan.exprs, names, strict=True):
        ir = expr._ir
        if not isinstance(ir, FieldRef) or ir.name != name:
            return False
    return True


class ConstantFolding(ExpressionPass):
    """
    Evaluate constant expressions at optimization time.

    Transforms:
        lit(1) + lit(2) -> lit(3)
        lit("hello") + lit(" world") -> lit("hello world")
        lit(True) & lit(False) -> lit(False)

    This reduces runtime computation and enables further optimizations.
    """

    def visit_project(self, plan: Project) -> LogicalPlan:
        if selects_whole_frame(plan):
            # ``df.lazy()``: every column of the frame as it is. Gone before
            # the other passes walk its expressions (one per column: 105 for
            # ClickBench's table, on every query)
            return plan.input
        return super().visit_project(plan)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        plan = self._with_exprs(plan, "group_by", "agg_exprs")
        counts = _counts_on_read_columns(plan.input, plan.group_by, plan.agg_exprs)
        return plan if counts is None else with_fields(plan, agg_exprs=counts)

    def rewrite_ir(self, node: IRNode) -> IRNode:
        """Recursively fold constants in an IR node."""
        if isinstance(node, (Literal, FieldRef)):
            return node

        elif isinstance(node, Alias):
            new_arg = self.rewrite_ir(node.arg)
            if new_arg is not node.arg:
                return Alias(new_arg, node.name)
            return node

        elif isinstance(node, Cast):
            new_arg = self.rewrite_ir(node.arg)
            # If casting a literal, try to fold
            if isinstance(new_arg, Literal):
                try:
                    folded = self._cast_literal(new_arg.value, node.target_dtype)
                    if folded is not None:
                        return Literal(folded)
                except (ValueError, TypeError):
                    pass
            if new_arg is not node.arg:
                return replace(node, arg=new_arg)
            return node

        elif isinstance(node, Call):
            # First, fold children
            new_args = tuple(self.rewrite_ir(arg) for arg in node.args)

            # Check if all args are literals AND kwargs doesn't contain non-Literal
            # IR nodes (kwargs can contain plain Python values or IR nodes)
            kwargs_are_constant = self._kwargs_are_constant(node.kwargs)
            if (
                all(isinstance(arg, Literal) for arg in new_args)
                and kwargs_are_constant
            ):
                folded = self._fold_call(node.function, new_args, node.kwargs)
                if folded is not None:
                    return folded

            if new_args != node.args:
                return Call(node.function, new_args, node.kwargs, node.is_aggregate)
            return node

        return node

    def _cast_literal(self, value: Any, target_dtype: Any) -> Any:
        """Cast a literal value to a target dtype."""

        if hasattr(target_dtype, "numpy_dtype"):
            target_dtype = target_dtype.numpy_dtype

        if target_dtype == np.dtype("int64"):
            return int(value)
        elif target_dtype == np.dtype("float64"):
            return float(value)
        elif target_dtype == np.dtype("bool"):
            return bool(value)

        return None

    def _kwargs_are_constant(self, kwargs: dict[Any, Any]) -> bool:
        """
        Check if all kwargs values are constant (no non-Literal IR nodes).

        kwargs can contain:
        - Plain Python values (int, str, bool, etc.) - always constant
        - IR nodes - only constant if they are Literal nodes
        - Tuples/lists of the above

        Returns True if kwargs can be considered constant for folding purposes.
        """
        for value in kwargs.values():
            if isinstance(value, IRNode):
                if not isinstance(value, Literal):
                    return False
            elif isinstance(value, (tuple, list)):
                for item in value:
                    if isinstance(item, IRNode) and not isinstance(item, Literal):
                        return False
        return True

    def _fold_call(
        self,
        function: str,
        args: tuple[IRNode, ...],
        kwargs: dict[Any, Any] | None = None,
    ) -> IRNode | None:
        """Try to fold a function call with literal arguments."""
        # Extract values from literals
        values = [arg.value for arg in args if isinstance(arg, Literal)]
        if len(values) != len(args):
            return None

        try:
            result = self._evaluate_function(function, values)
            if result is not None:
                return Literal(result)
        except (ValueError, TypeError, ZeroDivisionError, ArithmeticError):
            pass

        return None

    def _evaluate_function(self, function: str, values: list[Any]) -> Any:
        """Evaluate a function with literal values."""
        if len(values) == 0:
            return None

        if len(values) == 1:
            v = values[0]
            # Unary operations
            if function == "negate":
                return -v
            elif function == "abs":
                return abs(v)
            elif function == "invert":
                return not v

        elif len(values) == 2:
            a, b = values
            # Binary arithmetic
            if function == "add":
                return a + b
            elif function == "subtract":
                return a - b
            elif function == "multiply":
                return a * b
            elif function == "divide":
                if b == 0:
                    return None  # Don't fold division by zero
                return a / b
            elif function == "floor_divide":
                if b == 0:
                    return None
                return a // b
            elif function == "modulo":
                if b == 0:
                    return None
                return a % b
            elif function == "power":
                return a**b
            # Comparison
            elif function == "equal":
                return a == b
            elif function == "not_equal":
                return a != b
            elif function == "less":
                return a < b
            elif function == "greater":
                return a > b
            elif function == "less_equal":
                return a <= b
            elif function == "greater_equal":
                return a >= b
            # Logical
            elif function == "and_":
                return a and b
            elif function == "or_":
                return a or b

        return None


def folded(predicate: IRNode) -> Expr:
    """The condition ``predicate`` with its constants put together (``'s' = 'w'`` is
    False) and each part of an AND or OR once."""
    return Expr(_without_constants(ConstantFolding().rewrite_ir(predicate)))


def _present(node: IRNode) -> list[IRNode] | None:
    """The conditions under which ``node`` is not missing, for what SQL makes of a key
    that may be: ``CASE WHEN NOT k IS NULL THEN coalesce(k, 0) END``."""
    if not isinstance(node, Call):
        return None
    if node.function == "fill_null" and not node.kwargs:
        value = node.args[1]
        filled = isinstance(value, Literal) and isinstance(value.value, (int, str))
        return [] if filled else None
    if node.function == "case_when":
        cases, otherwise = node.kwargs.get("cases", ()), node.kwargs.get("otherwise")
        if (
            len(cases) == 1
            and isinstance(otherwise, Literal)
            and otherwise.value is None
        ):
            ((condition, value),) = cases
            rest = _present(value)
            return None if rest is None else [_without_constants(condition), *rest]
    return None


def _without_constants(node: IRNode) -> IRNode:
    if isinstance(node, Call) and len(node.args) == 1:
        (arg,) = node.args
        if node.function == "is_not_null" and (parts := _present(arg)) is not None:
            return all_of(parts)._ir if parts else Literal(True)
        if node.function == "invert" and isinstance(arg, Call):
            if arg.function == "is_null":
                return Call("is_not_null", arg.args)
    for function, neutral in (("and_", True), ("or_", False)):
        parts = split_operands(node, function)
        if len(parts) == 1:
            continue
        kept: dict[str, IRNode] = {}
        for part in map(_without_constants, parts):
            if not (isinstance(part, Literal) and isinstance(part.value, bool)):
                kept.setdefault(repr(part), part)
            elif part.value is not neutral:
                return part
        if not kept:
            return Literal(neutral)
        return functools.reduce(lambda x, y: Call(function, (x, y)), kept.values())
    return node
