"""
Optimization passes for lazy pandas.

This module contains all the optimization pass implementations:
- ConstantFolding: Evaluate constant expressions at compile time
- FilterFusion: Combine consecutive filters
- PredicatePushdown: Push filters toward data sources
- ProjectionPruning: Remove unused columns
- LimitPushdown: Push limits toward sources
- SortLimitToTopK: Combine Sort+Limit into TopK
- CommonSubexpressionElimination: Eliminate duplicate computations
- DeadCodeElimination: Remove identity projections
- AggregatePushdown: Push aggregations through projections

All passes use PlanVisitor base class to reduce boilerplate.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    is_row_wise,
    split_conjuncts,
    split_operands,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.cardinality import estimate_selectivity
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    build_project_lineage,
    can_push_predicate_through_join,
    can_push_predicate_through_project,
    counted_column,
    extract_output_name,
    get_referenced_columns,
    get_source_column_name,
    rewrite_predicate_through_project,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    Sort,
    TopK,
    join_merged_keys,
    with_inputs,
)
from pandas.lazy.type_inference import (
    infer_expr_dtype,
    is_value_dependent,
    may_miss_by_value,
)

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from pandas.lazy.optimize.utils import JoinColumnMapping
    from pandas.lazy.types import Schema

# A condition that keeps more of the rows than this is not worth a move.
MOST_KEPT = 0.9


def _exprs_changed(new_exprs: tuple[Expr, ...], old_exprs: tuple[Expr, ...]) -> bool:
    """Whether an expression rewrite pass produced a changed expression tuple.

    Rewrite helpers return the *same* Expr object when nothing changed and a
    new Expr when they rewrite, so change detection uses object identity.
    ``new_exprs != old_exprs`` cannot be used: ``Expr.__eq__`` is overloaded to
    build a comparison expression (never a bool), so tuple ``!=`` would always
    report "equal" and silently discard every rewrite.
    """
    return len(new_exprs) != len(old_exprs) or any(
        n is not o for n, o in zip(new_exprs, old_exprs, strict=True)
    )


# =============================================================================
# ConstantFolding Pass
# =============================================================================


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


def _joins_below(plan: LogicalPlan) -> bool:
    """Whether a join or a concat feeds ``plan``."""
    stack = [plan]
    while stack:
        node = stack.pop()
        if isinstance(node, (Join, Concat)):
            return True
        stack.extend(node.children())
    return False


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
    if all(name in read for name in counted.values()) or _joins_below(source):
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
        return None
    new_exprs = list(agg_exprs)
    for i, name in counted.items():
        if name in read or not _never_missing(schema, name):
            continue
        out = extract_output_name(agg_exprs[i])
        new_exprs[i] = Expr(
            Alias(Call("count", (FieldRef(stand_in),), is_aggregate=True), out)
        )
    return tuple(new_exprs)


def _selects_whole_frame(plan: Project) -> bool:
    """Whether ``plan`` is every column of an unnarrowed frame source, in
    order, unrenamed."""
    source = plan.input
    if not isinstance(source, DataFrameSource) or source.columns is not None:
        return False
    names = source.df.columns
    if len(plan.exprs) != len(names):
        return False
    for expr, name in zip(plan.exprs, names, strict=True):
        ir = expr._ir
        if not isinstance(ir, FieldRef) or ir.name != name:
            return False
    return True


class ConstantFolding(PlanVisitor):
    """
    Evaluate constant expressions at optimization time.

    Transforms:
        lit(1) + lit(2) -> lit(3)
        lit("hello") + lit(" world") -> lit("hello world")
        lit(True) & lit(False) -> lit(False)

    This reduces runtime computation and enables further optimizations.
    """

    def visit_project(self, plan: Project) -> LogicalPlan:
        if _selects_whole_frame(plan):
            # ``df.lazy()``: every column of the frame as it is. Gone before
            # the other passes walk its expressions (one per column: 105 for
            # ClickBench's table, on every query)
            return plan.input
        new_input = self.visit(plan.input)
        new_exprs = tuple(self._fold_expr(e) for e in plan.exprs)
        if new_input is not plan.input or _exprs_changed(new_exprs, plan.exprs):
            return Project(new_input, new_exprs)
        return plan

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)
        new_pred = self._fold_expr(plan.predicate)
        if new_input is not plan.input or new_pred is not plan.predicate:
            return Filter(new_input, new_pred)
        return plan

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        new_input = self.visit(plan.input)
        new_group_by = tuple(self._fold_expr(e) for e in plan.group_by)
        new_agg_exprs = tuple(self._fold_expr(e) for e in plan.agg_exprs)
        new_agg_exprs = (
            _counts_on_read_columns(new_input, new_group_by, new_agg_exprs)
            or new_agg_exprs
        )
        if (
            new_input is not plan.input
            or _exprs_changed(new_group_by, plan.group_by)
            or _exprs_changed(new_agg_exprs, plan.agg_exprs)
        ):
            return Aggregate(new_input, new_group_by, new_agg_exprs)
        return plan

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        new_input = self.visit(plan.input)
        new_by = tuple(self._fold_expr(e) for e in plan.by)
        if new_input is not plan.input or _exprs_changed(new_by, plan.by):
            return Sort(new_input, new_by, plan.descending)
        return plan

    def visit_topk(self, plan: TopK) -> LogicalPlan:
        new_input = self.visit(plan.input)
        new_by = tuple(self._fold_expr(e) for e in plan.by)
        if new_input is not plan.input or _exprs_changed(new_by, plan.by):
            return TopK(new_input, plan.k, new_by, plan.descending)
        return plan

    def _fold_expr(self, expr: Expr) -> Expr:
        """Fold constants in an expression."""

        new_ir = self._fold_ir(expr._ir)
        if new_ir is not expr._ir:
            return Expr(new_ir)
        return expr

    def _fold_ir(self, node: IRNode) -> IRNode:
        """Recursively fold constants in an IR node."""
        if isinstance(node, (Literal, FieldRef)):
            return node

        elif isinstance(node, Alias):
            new_arg = self._fold_ir(node.arg)
            if new_arg is not node.arg:
                return Alias(new_arg, node.name)
            return node

        elif isinstance(node, Cast):
            new_arg = self._fold_ir(node.arg)
            # If casting a literal, try to fold
            if isinstance(new_arg, Literal):
                try:
                    folded = self._cast_literal(new_arg.value, node.target_dtype)
                    if folded is not None:
                        return Literal(folded)
                except (ValueError, TypeError):
                    pass
            if new_arg is not node.arg:
                return Cast(new_arg, node.target_dtype)
            return node

        elif isinstance(node, Call):
            # First, fold children
            new_args = tuple(self._fold_ir(arg) for arg in node.args)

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


# =============================================================================
# FilterFusion Pass
# =============================================================================


class FilterFusion(PlanVisitor):
    """
    Combine consecutive Filter nodes into a single filter.

    Transforms:
        Filter(Filter(x, p1), p2) -> Filter(x, p1 AND p2)

    This simplifies the plan and makes subsequent optimizations easier.
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        # First, transform the input
        new_input = self.visit(plan.input)

        # Check if input is also a Filter. An order- or whole-input-dependent
        # outer predicate (cum_sum, x > x.mean()) must only see the rows the
        # inner filter kept, so it stays a separate filter. So does one that a
        # dropped row could make fail.
        if (
            isinstance(new_input, Filter)
            and is_row_wise(plan.predicate._ir)
            and not is_value_dependent(
                plan.predicate._ir, new_input.input.resolve_schema()
            )
        ):
            # Combine predicates with AND

            combined_predicate = Expr(
                Call(
                    "and_",
                    (new_input.predicate._ir, plan.predicate._ir),
                )
            )
            return Filter(new_input.input, combined_predicate)

        # Input changed but isn't a Filter
        if new_input is not plan.input:
            return Filter(new_input, plan.predicate)
        return plan


# =============================================================================
# PredicatePushdown Pass
# =============================================================================


def _and_predicates(first: Expr | None, second: Expr) -> Expr:
    """``first AND second``, without the conditions of ``second`` that ``first`` has
    or implies."""
    if first is None:
        return second
    known = {repr(part) for part in split_conjuncts(first._ir)}
    new = [part for part in split_conjuncts(second._ir) if repr(part) not in known]
    if not new or _implies(first._ir, second._ir):
        return first
    return all_of([first._ir, *new])


def _implies(known: IRNode, test: IRNode) -> bool:
    """Whether ``test``, an OR, holds wherever ``known`` does: one of the conditions
    of ``known`` is an OR of which each part has all that a part of ``test`` asks for.
    (What an OR above several joins implies for a table is found once at each join.)
    """
    wanted = _parts_of_or(test)
    if len(wanted) < 2:
        return False
    for condition in split_conjuncts(known):
        parts = _parts_of_or(condition)
        if len(parts) > 1 and all(any(w <= p for w in wanted) for p in parts):
            return True
    return False


def _parts_of_or(node: IRNode) -> list[set[str]]:
    """The parts of an OR, each as the set of its conditions (as text)."""
    parts = split_operands(node, "or_")
    if len(parts) < 2:
        return []
    return [{repr(condition) for condition in split_conjuncts(p)} for p in parts]


def all_of(parts: list[IRNode]) -> Expr:
    """The conjunction of ``parts``."""
    return Expr(functools.reduce(lambda x, y: Call("and_", (x, y)), parts))


def is_never_true(predicate: Expr) -> bool:
    """Whether ``predicate`` was found to keep no row."""
    return isinstance(predicate._ir, Literal) and predicate._ir.value is False


def keeps_nothing(plan: LogicalPlan) -> bool:
    """Whether a filter that is never true leaves ``plan`` without rows."""
    while isinstance(plan, (Project, Sort, Filter)):
        if isinstance(plan, Filter) and is_never_true(plan.predicate):
            return True
        plan = plan.input
    return False


def folded(predicate: IRNode) -> Expr:
    """The condition ``predicate`` with its constants put together (``'s' = 'w'`` is
    False) and each part of an AND or OR once."""
    return Expr(_without_constants(ConstantFolding()._fold_ir(predicate)))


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


def _drops_rows(plan: LogicalPlan) -> bool:
    """Whether a filter below ``plan`` sees rows that one above does not
    (a filter also goes below nodes that change their columns or order)."""
    if isinstance(plan, (ParquetSource, CSVSource)):
        return plan.predicate is not None
    return isinstance(plan, (Filter, Join))


def rejoin(join: Join, left: LogicalPlan, right: LogicalPlan) -> Join:
    """``join`` over new inputs."""
    return dataclasses.replace(join, left=left, right=right)


class PredicatePushdown(PlanVisitor):
    """
    Push Filter nodes closer to data sources.

    This reduces the amount of data processed by subsequent operations.

    Conservative MVP implementation:
    - Only pushes through Project if ALL predicate columns are pass-through
    - Does not push through Aggregate (filter on aggregate result stays)
    - Pushes through Sort, Limit, Distinct (schema-preserving)
    - Pushes through Join to appropriate side when possible
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        # First transform the input
        new_input = self.visit(plan.input)

        # Try to push the filter down
        return self._push_filter(new_input, plan.predicate)

    def _derive_or_predicate(
        self, predicate: Expr, side_columns: dict[str, str]
    ) -> Expr | None:
        """Side-only predicate implied by an OR of conjunctions, or None.

        For ``(a1 & b1) | (a2 & b2) | ...`` where the ``a`` parts reference only
        one join side, ``a1 | a2 | ...`` is implied (any surviving row
        satisfies some disjunct, hence that disjunct's side-only part).
        Returns None unless the predicate is a 2+-way OR and EVERY disjunct
        contributes at least one side-only conjunct (otherwise the derived
        predicate would not be implied). Column names are mapped back to the
        side's input names via ``side_columns`` (output -> input).
        """
        disjuncts = split_operands(predicate._ir, "or_")
        if len(disjuncts) < 2:
            return None
        available = set(side_columns)
        derived_disjuncts = []
        for d in disjuncts:
            side_only = [
                c
                for c in split_conjuncts(d)
                if get_referenced_columns(Expr(c)) <= available
            ]
            if not side_only:
                return None
            derived_disjuncts.append(
                functools.reduce(lambda x, y: Call("and_", (x, y)), side_only)
            )
        derived = functools.reduce(lambda x, y: Call("or_", (x, y)), derived_disjuncts)
        mapping = {out: inp for out, inp in side_columns.items() if out != inp}
        if mapping:
            derived = substitute_columns(derived, mapping)
        return Expr(derived)

    def _push_filter(self, input_plan: LogicalPlan, predicate: Expr) -> LogicalPlan:
        """
        Try to push a filter down through the input plan.

        Returns either:
        - A new plan with filter pushed down
        - Filter(input_plan, predicate) if cannot push
        """

        if isinstance(input_plan, Project):
            # Below a projection the filter removes rows before the
            # projection sees them, which changes every order- or
            # whole-input-dependent column it computes (shift, x - x.mean()).
            if not all(is_row_wise(e._ir) for e in input_plan.exprs):
                return Filter(input_plan, predicate)
            return self._push_filter_through_project(input_plan, predicate)
        if not is_row_wise(predicate._ir):
            # an order- or whole-input-dependent predicate (x > x.mean())
            # must see exactly the rows it saw before; only a row-wise
            # projection is transparent to it
            return Filter(input_plan, predicate)

        if _drops_rows(input_plan):
            schema = input_plan.resolve_schema()
            stays: list[IRNode] = []
            goes: list[IRNode] = []
            for part in split_conjuncts(predicate._ir):
                (stays if is_value_dependent(part, schema) else goes).append(part)
            if stays:
                # what a dropped row could make fail stays above
                if goes:
                    input_plan = self._push_filter(input_plan, all_of(goes))
                return Filter(input_plan, all_of(stays))

        if isinstance(input_plan, Filter):
            # Combine filters and try to push the combined filter
            return self._push_filter(
                input_plan.input, _and_predicates(input_plan.predicate, predicate)
            )

        if isinstance(input_plan, Sort):
            # (a key like a running sum reads the rows the filter removes)
            if not all(is_row_wise(e._ir) for e in input_plan.by):
                return Filter(input_plan, predicate)
            new_input = self._push_filter(input_plan.input, predicate)
            return Sort(new_input, input_plan.by, input_plan.descending)

        if isinstance(input_plan, Distinct) and input_plan.subset is None:
            # A filter commutes with a full-row distinct, but NOT with a subset
            # distinct: subset-distinct keeps the first row per subset key, so
            # filtering first can change which row survives.
            new_input = self._push_filter(input_plan.input, predicate)
            return Distinct(new_input, input_plan.subset)

        if isinstance(input_plan, Join):
            return self._push_filter_through_join(input_plan, predicate)

        if isinstance(input_plan, ParquetSource):
            # Push predicate into ParquetSource for pushdown to Parquet reader
            return ParquetSource(
                path=input_plan.path,
                columns=input_plan.columns,
                predicate=_and_predicates(input_plan.predicate, predicate),
                dtype_backend=input_plan.dtype_backend,
                pieces=input_plan.pieces,
                # the file's schema is read once for the source, not again
                # for each node rewritten from it
                _parquet_schema=input_plan._parquet_schema,
                _unknown=input_plan._unknown,
            )

        if isinstance(input_plan, CSVSource):
            # Push predicate into CSVSource for filtering after read
            return dataclasses.replace(
                input_plan, predicate=_and_predicates(input_plan.predicate, predicate)
            )

        if isinstance(input_plan, Concat):
            # Push filter through Concat to all inputs
            # This enables predicate pushdown to each source independently
            new_inputs = tuple(
                self._push_filter(inp, predicate) for inp in input_plan.inputs
            )
            # (an input that keeps no row still has a say in the types)
            kept = tuple(inp for inp in new_inputs if not keeps_nothing(inp))
            if 0 < len(kept) < len(new_inputs):
                schema = input_plan.resolve_schema()
                rest = kept[0] if len(kept) == 1 else Concat(kept)
                if rest.resolve_schema() == schema:
                    return rest
            return Concat(new_inputs)

        # Not below a Limit or TopK (it would change which rows they keep),
        # an Aggregate (the filter is on its result), a subset Distinct, a
        # source without pushdown or an unknown node
        return Filter(input_plan, predicate)

    def _push_filter_through_project(
        self, input_plan: Project, predicate: Expr
    ) -> LogicalPlan:
        """``predicate`` below a row-wise projection, in terms of the
        projection's input columns; above it when it cannot be rewritten."""
        lineage = build_project_lineage(input_plan)
        goes: list[IRNode] = []
        stays: list[IRNode] = []
        for part in split_conjuncts(predicate._ir):
            can_push, col_mapping = can_push_predicate_through_project(
                get_referenced_columns(Expr(part)), lineage
            )
            below = (
                substitute_columns(part, col_mapping)
                if can_push
                # a computed column: `filter(a_plus_b > 10)` goes through
                # `with_columns(a_plus_b = col("a") + col("b"))`
                else rewrite_predicate_through_project(part, lineage, max_complexity=20)
            )
            if below is None:
                stays.append(part)
            else:
                goes.append(below)
        if not goes:
            return Filter(input_plan, predicate)
        pushed = folded(all_of(goes)._ir)
        below_plan = input_plan.input
        if not (isinstance(pushed._ir, Literal) and pushed._ir.value is True):
            below_plan = (
                Filter(below_plan, pushed)
                if is_never_true(pushed)
                else self._push_filter(below_plan, pushed)
            )
        out = Project(below_plan, input_plan.exprs)
        return Filter(out, all_of(stays)) if stays else out

    def _push_filter_through_join(
        self, input_plan: Join, predicate: Expr
    ) -> LogicalPlan:
        """``predicate`` on the side of the join that has all its columns
        (join-type aware); for an inner join, also what it implies for each
        side."""
        pred_cols = get_referenced_columns(predicate)
        join_mapping = build_join_column_mapping(input_plan)
        can_left, can_right, _left_cols, _right_cols = can_push_predicate_through_join(
            pred_cols, join_mapping, join_how=input_plan.how
        )

        if can_left != can_right:
            # Push to that side only
            side_columns = (
                join_mapping.left_columns if can_left else join_mapping.right_columns
            )
            col_mapping = {
                out: inp
                for out, inp in side_columns.items()
                if out in pred_cols or inp in pred_cols
            }
            new_pred = Expr(substitute_columns(predicate._ir, col_mapping))
            if can_left:
                left = input_plan.left
                if input_plan.how in ("semi", "anti") and MOST_KEPT < (
                    estimate_selectivity(new_pred._ir, left.column_statistics)
                ):
                    # The join leaves fewer rows to copy
                    return Filter(input_plan, predicate)
                return rejoin(
                    input_plan,
                    self._push_filter(left, new_pred),
                    input_plan.right,
                )
            return rejoin(
                input_plan,
                input_plan.left,
                self._push_filter(input_plan.right, new_pred),
            )

        if input_plan.how == "inner":
            derived = self._push_implied_through_join(
                input_plan, predicate, join_mapping
            )
            if derived is not None:
                return derived

        # Cannot push through Join
        return Filter(input_plan, predicate)

    def _push_implied_through_join(
        self, input_plan: Join, predicate: Expr, join_mapping: JoinColumnMapping
    ) -> LogicalPlan | None:
        """Push what ``predicate`` implies for each side of an inner join;
        None when it implies nothing for either.

        For an OR of conjunctions a weaker side-only predicate is still
        implied: each disjunct must hold for a surviving row, so OR(over
        disjuncts, AND(of that disjunct's side-only conjuncts)) can be
        pushed below the join while the original filter stays above (classic
        predicate derivation: TPC-H q19's brand/container/size OR shrinks
        the part side ~50x before the join). Inner joins only: derivation
        changes which rows match, which outer joins observe via
        null-extension.
        """
        conjuncts = split_conjuncts(predicate._ir)
        left_avail = set(join_mapping.left_columns)
        right_avail = set(join_mapping.right_columns)
        new_left = input_plan.left
        new_right = input_plan.right
        remainder = []
        changed = False

        def _mapped(ir: IRNode, side_columns: dict[str, str]) -> Expr:
            mapping = {out: inp for out, inp in side_columns.items() if out != inp}
            return Expr(substitute_columns(ir, mapping) if mapping else ir)

        for c in conjuncts:
            cols = get_referenced_columns(Expr(c))
            if cols <= left_avail:
                # Side-only conjunct: push fully; for inner joins the
                # surviving rows all satisfy it, so it can be dropped
                # from the upper filter.
                new_left = self._push_filter(
                    new_left, _mapped(c, join_mapping.left_columns)
                )
                changed = True
                continue
            if cols <= right_avail:
                new_right = self._push_filter(
                    new_right, _mapped(c, join_mapping.right_columns)
                )
                changed = True
                continue
            # Mixed-side conjunct: stays above, but an OR of
            # conjunctions still implies weaker side-only predicates
            # that can be pushed in ADDITION (kept above too).
            d_left = self._derive_or_predicate(Expr(c), join_mapping.left_columns)
            if d_left is not None:
                new_left = self._push_filter(new_left, d_left)
                changed = True
            d_right = self._derive_or_predicate(Expr(c), join_mapping.right_columns)
            if d_right is not None:
                new_right = self._push_filter(new_right, d_right)
                changed = True
            remainder.append(c)

        if not changed:
            return None
        new_join = rejoin(input_plan, new_left, new_right)
        if not remainder:
            return new_join
        return Filter(new_join, all_of(remainder))


# =============================================================================
# ProjectionPruning Pass
# =============================================================================


def _columns_to_read(
    plan: ParquetSource | CSVSource, needed: set[str]
) -> tuple[str, ...]:
    """The columns of a file source that ``needed`` or the source's own
    predicate read, in the file's column order (not sorted: that would
    reorder the collected output when nothing downstream pins the column
    order)."""
    if plan.predicate is not None:
        needed = needed | get_referenced_columns(plan.predicate)
    return tuple(c for c in plan.resolve_schema().names if c in needed)


def _input_needs(
    plan: Filter | Aggregate | Sort | TopK | Limit | Distinct, needed: set[str]
) -> set[str]:
    """The columns of its input a one-input node reads, when ``needed`` of
    its own output are read above it."""
    if isinstance(plan, Filter):
        return needed | get_referenced_columns(plan.predicate)
    if isinstance(plan, Aggregate):
        # an aggregate's output is its own: it reads what it groups and sums
        read: set[str] = set()
        for expr in (*plan.group_by, *plan.agg_exprs):
            read |= get_referenced_columns(expr)
        return read
    if isinstance(plan, (Sort, TopK)):
        read = set(needed)
        for expr in plan.by:
            read |= get_referenced_columns(expr)
        return read
    if isinstance(plan, Distinct):
        if plan.subset:
            return needed | set(plan.subset)
        # without a subset every column decides what is distinct
        return set(plan.input.resolve_schema().names)
    return needed  # Limit


def columns_read(plan: LogicalPlan) -> dict[int, set[str]]:
    """id of each node of ``plan`` -> its columns that the nodes above it read."""
    order: list[LogicalPlan] = []
    seen: set[int] = set()

    def walk(node: LogicalPlan) -> None:
        if id(node) not in seen:
            seen.add(id(node))
            for child in node.children():
                walk(child)
            order.append(node)

    walk(plan)
    read: dict[int, set[str]] = {id(node): set() for node in order}
    read[id(plan)] = set(plan.resolve_schema().names)
    for node in reversed(order):
        needed = read[id(node)]
        if isinstance(node, Join):
            left, right = ProjectionPruning()._compute_join_required(node, needed)
            read[id(node.left)] |= left
            read[id(node.right)] |= right
        elif isinstance(node, Project):
            for expr in node.exprs:
                read[id(node.input)] |= get_referenced_columns(expr)
        elif isinstance(node, (Filter, Aggregate, Sort, TopK, Limit, Distinct)):
            read[id(node.input)] |= _input_needs(node, needed)
        elif isinstance(node, Concat):
            for source in node.inputs:
                read[id(source)] |= needed
        else:
            for source in node.children():
                read[id(source)] |= set(source.resolve_schema().names)
    return read


def _names_change(join: Join, pruned: Join, needed: set[str]) -> bool:
    """Whether a column of ``needed`` is not the same one in both joins."""
    before, after = build_join_column_mapping(join), build_join_column_mapping(pruned)
    left, right = after.left_columns, after.right_columns
    n_columns = len(pruned.left.resolve_schema().names)
    if len(left) < n_columns or left.keys() & right.keys():
        return True
    return any(
        before.left_columns.get(name) != left.get(name)
        or before.right_columns.get(name) != right.get(name)
        for name in needed
    )


def _only(plan: LogicalPlan, names: set[str]) -> LogicalPlan:
    """The columns ``names`` of ``plan``."""
    kept = [name for name in plan.resolve_schema().names if name in names]
    if len(kept) == len(plan.resolve_schema().names):
        return plan
    return Project(plan, tuple(Expr(FieldRef(name)) for name in kept))


class ProjectionPruning(PlanVisitor):
    """
    Remove unnecessary columns from projections.

    Algorithm:
    1. Start at root with output columns as "needed"
    2. Walk down the tree, computing required columns at each level
    3. Modify Project nodes to only include required expressions
    """

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._visit_memo = {}
        # Shared-subtree handling: pruning is context-dependent (required
        # columns flow top-down), so a naive recursion rebuilds a shared
        # subtree once per parent — destroying the DAG identity that
        # subplan caching (PhysicalCachedSubplan) depends on. Measured
        # consequence: q15's shared `rev` computed twice through different
        # paths with different float summation orders, so its
        # total_revenue == max equality returned EMPTY at SF-300. Shared
        # non-source nodes are pruned ONCE against their full output
        # schema (the safe union of every parent's needs) and memoized by
        # identity. Sources stay per-parent (a shared scan must still
        # narrow to each consumer's columns).
        #
        # "Full output schema" is safe but wasteful: q21's shared
        # ``late = lineitem.filter(...)`` then gathers all 16 lineitem
        # columns (3.8M rows, strings included) to serve parents that read
        # two. So prune in rounds: each round records the union of what the
        # parents of every shared node asked for, and the next round prunes
        # that node to the union (narrowed with a Project when the node
        # itself would keep more). Needs only shrink between rounds, so this
        # converges; it stops at the first round with no change.
        self._parent_counts: dict[int, int] = {}
        seen: set[int] = set()

        def walk(n: LogicalPlan) -> None:
            nid = id(n)
            self._parent_counts[nid] = self._parent_counts.get(nid, 0) + 1
            if nid in seen:
                return
            seen.add(nid)
            for c in n.children():
                walk(c)

        walk(plan)
        # Start with all output columns as needed
        output_cols = set(plan.resolve_schema().names)
        self._shared_needs: dict[int, frozenset[str]] = {}
        result = plan
        for _ in range(4):
            self._shared_memo: dict[int, LogicalPlan] = {}
            self._recorded: dict[int, set[str]] = {}
            result = self._prune(plan, output_cols)
            recorded = {k: frozenset(v) for k, v in self._recorded.items()}
            if recorded == self._shared_needs:
                break
            self._shared_needs = recorded
        return result

    def _prune(self, plan: LogicalPlan, needed: set[str]) -> LogicalPlan:
        nid = id(plan)
        if self._parent_counts.get(nid, 0) >= 2 and not isinstance(
            plan, (DataFrameSource, ParquetSource, CSVSource)
        ):
            self._recorded.setdefault(nid, set()).update(needed)
            cached = self._shared_memo.get(nid)
            if cached is None:
                cached = self._prune_shared(plan)
                self._shared_memo[nid] = cached
            return cached
        return self._prune_impl(plan, needed)

    def _prune_shared(self, plan: LogicalPlan) -> LogicalPlan:
        """Prune a shared node to the union of its parents' needs."""
        names = plan.resolve_schema().names
        union = self._shared_needs.get(id(plan))
        if union is None or not union or set(names) <= union:
            return self._prune_impl(plan, set(names))
        pruned = self._prune_impl(plan, set(union))
        keep = [n for n in names if n in union]
        if list(pruned.resolve_schema().names) == keep:
            return pruned
        return Project(pruned, tuple(Expr(FieldRef(n)) for n in keep))

    def _prune_impl(self, plan: LogicalPlan, needed: set[str]) -> LogicalPlan:
        """Recursively prune the plan."""

        if isinstance(plan, DataFrameSource):
            # Narrow the source to what is read: a filter above it gathers
            # every column it is handed, which on a wide frame costs far
            # more than the query itself.
            have = plan.resolve_schema().names
            keep = tuple(name for name in have if name in needed)
            if not keep:
                # nothing is read (a bare row count): one column carries
                # the row count
                keep = tuple(have[:1])
            if len(keep) == len(have):
                return plan
            return plan.narrowed(keep)

        elif isinstance(plan, ParquetSource):
            # Push column selection into ParquetSource
            # Only select columns that are actually needed
            columns_to_read = _columns_to_read(plan, needed)
            if columns_to_read and columns_to_read != plan.columns:
                return ParquetSource(
                    path=plan.path,
                    columns=columns_to_read,
                    predicate=plan.predicate,
                    limit=plan.limit,
                    dtype_backend=plan.dtype_backend,
                    pieces=plan.pieces,
                    _parquet_schema=plan._parquet_schema,
                    _unknown=plan._unknown,
                )
            return plan

        elif isinstance(plan, CSVSource):
            # Push column selection into CSVSource
            # Only select columns that are actually needed
            columns_to_read = _columns_to_read(plan, needed)
            if columns_to_read and columns_to_read != plan.columns:
                return dataclasses.replace(plan, columns=columns_to_read)
            return plan

        elif isinstance(plan, Project):
            # Filter expressions to only those producing needed columns
            new_exprs = []
            child_needed: set[str] = set()

            for expr in plan.exprs:
                output_name = extract_output_name(expr)
                if output_name in needed:
                    new_exprs.append(expr)
                    child_needed |= get_referenced_columns(expr)

            if not new_exprs:
                # Edge case: nothing needed? Keep at least one column
                new_exprs = [plan.exprs[0]]
                child_needed = get_referenced_columns(plan.exprs[0])

            new_input = self._prune(plan.input, child_needed)

            # Only create new Project if something changed
            if len(new_exprs) != len(plan.exprs) or new_input is not plan.input:
                return Project(new_input, tuple(new_exprs))
            return plan

        elif isinstance(plan, (Filter, Aggregate, Sort, TopK, Limit, Distinct)):
            child_needed = _input_needs(plan, needed)
            return with_inputs(plan, lambda child: self._prune(child, child_needed))

        elif isinstance(plan, Join):
            left_needed, right_needed = self._compute_join_required(plan, needed)

            new_left = self._prune(plan.left, left_needed)
            new_right = self._prune(plan.right, right_needed)

            if new_left is plan.left and new_right is plan.right:
                return plan
            pruned = dataclasses.replace(plan, left=new_left, right=new_right)
            if _names_change(plan, pruned, needed):
                # an input keeps a column for itself (a sort's key) that now has the
                # name of one of the other side
                pruned = dataclasses.replace(
                    plan,
                    left=_only(new_left, left_needed),
                    right=_only(new_right, right_needed),
                )
            return pruned

        elif isinstance(plan, Concat):
            # Push projection requirements to all inputs
            names = plan.resolve_schema().names
            if names and needed.isdisjoint(names):
                # (one column, the same of each, carries the row count)
                needed = {names[0]}
            new_inputs = tuple(self._prune(inp, needed) for inp in plan.inputs)
            if any(
                new is not old for new, old in zip(new_inputs, plan.inputs, strict=True)
            ):
                return Concat(self._same_columns(plan, new_inputs))
            return plan

        # any other node takes all that its input has, which need not be all that
        # is read below it (a reset_index of a few columns of a file)
        return with_inputs(
            plan, lambda child: self._prune(child, set(child.resolve_schema().names))
        )

    @staticmethod
    def _same_columns(
        plan: Concat, inputs: tuple[LogicalPlan, ...]
    ) -> tuple[LogicalPlan, ...]:
        """The pruned ``inputs`` of ``plan`` with its columns that they all have:
        one that has to keep a column for itself (a sort's key) may hand on
        more than the others, or under another name (without a join's suffix)."""
        names = [set(source.resolve_schema().names) for source in inputs]
        common = set(plan.resolve_schema().names).intersection(*names)
        kept = tuple(
            Expr(FieldRef(name))
            for name in plan.resolve_schema().names
            if name in common
        )
        return tuple(
            source if own == common else Project(source, kept)
            for source, own in zip(inputs, names, strict=True)
        )

    def _compute_join_required(
        self, join: Join, needed_downstream: set[str]
    ) -> tuple[set[str], set[str]]:
        """Compute columns required from each side of a join."""
        left_schema = join.left.resolve_schema()
        right_schema = join.right.resolve_schema()

        left_required: set[str] = set()
        right_required: set[str] = set()

        # Join keys are always required
        if join.on:
            for col in join.on:
                left_required.add(col)
                right_required.add(col)
        elif join.left_on and join.right_on:
            left_required |= set(join.left_on)
            right_required |= set(join.right_on)

        # Map downstream columns back to source sides
        origin = build_join_column_mapping(join)
        merged = join_merged_keys(join)
        for col in needed_downstream:
            source = origin.left_columns.get(col, origin.right_columns.get(col))
            if source is None:
                continue
            if source in left_schema.names and source in right_schema.names:
                # a column that both sides have gets its suffix only as long as
                # both have it (a key that comes out once is there already)
                if source not in merged:
                    left_required.add(source)
                    right_required.add(source)
            elif source in left_schema.names:
                left_required.add(source)
            else:
                right_required.add(source)

        # A key that both sides have is left without a suffix if the other side drops
        # it: not if another column has that name then.
        keys = (left_required | right_required) & set(left_schema.names)
        keys = (keys & set(right_schema.names)) - set(merged)
        taken = set(needed_downstream)
        while keys:
            both = (left_required & right_required) - set(merged)
            taken |= {name + suffix for name in both for suffix in join.suffix}
            again = {key for key in keys - both if key in taken}
            if not again:
                break
            left_required |= again
            right_required |= again

        return left_required, right_required


# =============================================================================
# LimitPushdown Pass
# =============================================================================


class LimitPushdown(PlanVisitor):
    """
    Push Limit nodes closer to data sources where safe.

    Can push through:
    - Project whose expressions are all row-wise (schema change doesn't
      affect row count)

    Cannot push through:
    - Filter (would change which rows are selected)
    - Aggregate (would change aggregation results)
    - Sort (need all rows to sort before limiting)
    - Join (would change join results)
    - Distinct (need all rows to find unique ones)
    """

    def visit_limit(self, plan: Limit) -> LogicalPlan:
        new_input = self.visit(plan.input)
        return self._push_limit(new_input, plan.n, plan.offset)

    def _push_limit(self, input_plan: LogicalPlan, n: int, offset: int) -> LogicalPlan:
        """Try to push a limit down through the input plan."""
        if isinstance(input_plan, Project):
            if not all(is_row_wise(e._ir) for e in input_plan.exprs):
                # a window, a cumulative or a row index reads other rows:
                # it has to see them all before any are cut
                return Limit(input_plan, n, offset)
            new_input = self._push_limit(input_plan.input, n, offset)
            return Project(new_input, input_plan.exprs)

        elif isinstance(input_plan, Limit):
            # Combine limits carefully - only safe when both are simple head() ops
            # with no offset (offset=0 means head, offset=-1 means tail, offset>0
            # means skip)
            #
            # Safe to combine: head(50).head(10) -> head(10)
            # NOT safe to combine:
            #   - head(50).tail(10) - need rows 40-49, not rows 0-9
            #   - tail(50).head(10) - need first 10 of last 50
            #   - head(50).skip(5).head(10) - need rows 5-14
            if offset == 0 and input_plan.offset == 0:
                # Both are simple head() with no offset - can combine
                combined_n = min(n, input_plan.n)
                return Limit(input_plan.input, combined_n, 0)
            # Otherwise, keep both limits - cannot safely combine
            return Limit(input_plan, n, offset)

        elif isinstance(input_plan, ParquetSource) and offset == 0:
            # Push the limit into the scan: enables early read
            # termination and the direct small-limit ParquetFile path
            # (head(1000) over a multi-file glob reads ~6 ms of one file
            # instead of paying the Dataset scanner's ~50 ms readahead
            # startup). The Limit node is kept - the scan's limit is an
            # upper bound on rows read; the Limit enforces exactness.
            scan_limit = n if input_plan.limit is None else min(n, input_plan.limit)
            new_source = dataclasses.replace(input_plan, limit=scan_limit)
            return Limit(new_source, n, offset)

        # Cannot push through other nodes
        return Limit(input_plan, n, offset)


# =============================================================================
# SortLimitToTopK Pass
# =============================================================================


class SortLimitToTopK(PlanVisitor):
    """
    Combine Sort followed by Limit into a TopK operation.

    Transforms:
        Limit(Sort(x, by, desc), k) -> TopK(x, k, by, desc)

    TopK can be evaluated more efficiently than full sort + limit:
    - Uses heap-based selection: O(n log k) vs O(n log n)
    - Lower memory usage: only keep k elements in memory
    - Better cache behavior for large datasets
    """

    def visit_limit(self, plan: Limit) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if input is a Sort (the pattern we're looking for)
        if isinstance(new_input, Sort) and plan.offset == 0:
            # Transform Sort + Limit -> TopK
            return TopK(
                new_input.input,
                plan.n,
                new_input.by,
                new_input.descending,
            )

        if new_input is not plan.input:
            return Limit(new_input, plan.n, plan.offset)
        return plan


# =============================================================================
# Common Subexpression Elimination (CSE) Pass
# =============================================================================

# Volatile functions that should never be CSE'd because they may return
# different values each time they're called, even with the same inputs.
VOLATILE_FUNCTIONS = frozenset(
    {
        "row_index",  # Returns position, changes per row
        "row_number",  # Window function, context-dependent
        "random",  # Non-deterministic
        "now",  # Time-dependent
        "today",  # Date-dependent
        "uuid",  # Unique per call
    }
)


def _is_volatile(ir: IRNode) -> bool:
    """
    Check if an IR node contains any volatile (non-deterministic) functions.

    Volatile functions should never be CSE'd because they may return different
    values each time they're called.
    """
    if isinstance(ir, Call) and ir.function in VOLATILE_FUNCTIONS:
        return True
    # every operand, keyword ones too (a case_when's branches)
    return any(_is_volatile(child) for child in child_nodes(ir) or ())


class CommonSubexpressionElimination(PlanVisitor):
    """
    Identify and eliminate common subexpressions.

    When the same expression appears multiple times in a Project node,
    we can compute it once and reuse the result.

    Implementation uses a two-stage projection pattern:
        Stage 1: Project(input, cse_defs + passthrough_cols_needed_for_final)
        Stage 2: Project(stage1, original_exprs_rewritten_to_use_cse_refs)

    This ensures that internal __cse_* columns never leak to user-visible output.

    Volatile functions (row_index, random, now, etc.) are excluded from CSE
    because they may return different values each time they're called.

    Note: This is a simplified CSE that works within a single Project node.
    A more sophisticated version could track expressions across nodes.
    """

    def __init__(self) -> None:
        self._cse_counter = 0

    def _next_cse_name(self, reserved: AbstractSet[str] = frozenset()) -> str:
        """Generate a CSE temp column name not present in ``reserved``.

        Without the reserved check a ``__cse_N`` name can collide with an
        existing user column that is passed through stage 1, so the CSE ref
        would resolve to the user's column instead of the computed value.
        """
        while True:
            name = f"__cse_{self._cse_counter}"
            self._cse_counter += 1
            if name not in reserved:
                return name

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._visit_memo = {}
        self._cse_counter = 0  # Reset counter for each optimization run
        return self.visit(plan)

    def visit_project(self, plan: Project) -> LogicalPlan:
        new_input = self.visit(plan.input)
        result = self._eliminate_cse_in_project(new_input, plan.exprs)
        if result is not None:
            return result
        if new_input is not plan.input:
            return Project(new_input, plan.exprs)
        return plan

    def _eliminate_cse_in_project(
        self, input_plan: LogicalPlan, exprs: tuple[Expr, ...]
    ) -> LogicalPlan | None:
        """
        Find and eliminate common subexpressions using two-stage projection.

        Returns a new plan if CSE was applied, or None if no CSE was found.

        Two-stage approach:
        1. Stage 1: Compute CSE values + passthrough columns needed by final exprs
        2. Stage 2: Project the final user-visible columns using CSE refs

        This ensures __cse_* columns are internal and never leak to output.
        """

        # Build a map of IR node fingerprints to their occurrences
        ir_to_exprs: dict[str, list[tuple[int, Expr, IRNode]]] = {}

        for i, expr in enumerate(exprs):
            ir = expr._ir
            if isinstance(ir, Alias):
                core_ir = ir.arg
            else:
                core_ir = ir

            # Only consider non-trivial expressions
            if isinstance(core_ir, (FieldRef, Literal)):
                continue

            # Skip volatile functions - they must not be CSE'd
            if _is_volatile(core_ir):
                continue

            fingerprint = self._fingerprint_ir(core_ir)
            if fingerprint not in ir_to_exprs:
                ir_to_exprs[fingerprint] = []
            ir_to_exprs[fingerprint].append((i, expr, core_ir))

        # Find duplicates (expressions that appear more than once)
        duplicates = {
            fp: occurrences
            for fp, occurrences in ir_to_exprs.items()
            if len(occurrences) > 1
        }

        if not duplicates:
            return None

        # Build CSE definitions and track which columns from input we need
        cse_defs: list[Expr] = []  # __cse_N = expr definitions
        cse_mapping: dict[str, str] = {}  # fingerprint -> __cse_N name
        input_cols_needed: set[str] = set()

        reserved = set(input_plan.resolve_schema().names)
        for fingerprint, occurrences in duplicates.items():
            cse_name = self._next_cse_name(reserved)
            cse_mapping[fingerprint] = cse_name

            # Use the core IR from the first occurrence
            _, _, core_ir = occurrences[0]
            cse_def = Expr(Alias(core_ir, cse_name))
            cse_defs.append(cse_def)

            # Track input columns needed by this CSE expression
            input_cols_needed |= get_referenced_columns(cse_def)

        # Build the final (Stage 2) expressions by rewriting CSE occurrences
        final_exprs: list[Expr] = []
        for i, expr in enumerate(exprs):
            ir = expr._ir
            if isinstance(ir, Alias):
                core_ir = ir.arg
                output_name = ir.name
            else:
                core_ir = ir
                output_name = None

            # Check if this expression matches a CSE'd subexpression
            if not isinstance(core_ir, (FieldRef, Literal)) and not _is_volatile(
                core_ir
            ):
                fingerprint = self._fingerprint_ir(core_ir)
                if fingerprint in cse_mapping:
                    cse_name = cse_mapping[fingerprint]
                    if output_name is not None:
                        # Preserve the original alias: __cse_N -> original_name
                        final_exprs.append(Expr(Alias(FieldRef(cse_name), output_name)))
                    else:
                        # No alias, just reference the CSE column
                        final_exprs.append(Expr(FieldRef(cse_name)))
                    continue

            # Not a CSE'd expression - keep original and track its input deps
            final_exprs.append(expr)
            input_cols_needed |= get_referenced_columns(expr)

        # Stage 1: Compute CSE values + passthrough columns needed by final
        # We need to pass through input columns that final_exprs reference
        stage1_exprs: list[Expr] = list(cse_defs)

        # Add passthrough columns for non-CSE expressions in final
        input_schema = input_plan.resolve_schema()
        stage1_exprs.extend(
            Expr(FieldRef(col_name))
            for col_name in sorted(input_cols_needed)
            if col_name in input_schema
        )

        stage1 = Project(input_plan, tuple(stage1_exprs))

        # Stage 2: Project final user-visible columns
        stage2 = Project(stage1, tuple(final_exprs))

        return stage2

    def _fingerprint_ir(self, ir: IRNode) -> str:
        """Create a fingerprint string for an IR node."""
        if isinstance(ir, FieldRef):
            return f"FieldRef({ir.name})"
        elif isinstance(ir, Literal):
            return f"Literal({ir.value!r})"
        elif isinstance(ir, Alias):
            return f"Alias({self._fingerprint_ir(ir.arg)},{ir.name})"
        elif isinstance(ir, Call):
            args_fp = ",".join(self._fingerprint_ir(a) for a in ir.args)
            # kwargs must be part of the fingerprint: case_when carries its
            # branches (cases/otherwise) entirely in kwargs with empty args, so
            # ignoring kwargs makes two different case_when expressions collide
            # and CSE wrongly merges them. is_aggregate likewise distinguishes
            # e.g. sum(x) from x.
            kwargs_fp = ",".join(
                f"{k}={self._fingerprint_value(ir.kwargs[k])}"
                for k in sorted(ir.kwargs)
            )
            return (
                f"Call({ir.function},[{args_fp}],{{{kwargs_fp}}},agg={ir.is_aggregate})"
            )
        elif isinstance(ir, Cast):
            return f"Cast({self._fingerprint_ir(ir.arg)},{ir.target_dtype})"
        else:
            return repr(ir)

    def _fingerprint_value(self, value: Any) -> str:
        """Fingerprint a kwargs value, which may be an IR node, a (nested)
        tuple/list of values, or a plain Python value."""
        if isinstance(value, IRNode):
            return self._fingerprint_ir(value)
        if isinstance(value, (tuple, list)):
            return "(" + ",".join(self._fingerprint_value(v) for v in value) + ")"
        return repr(value)


# =============================================================================
# Dead Code Elimination Pass
# =============================================================================


def _sources_of_columns(plan: LogicalPlan) -> dict[str, str] | None:
    """The column that each output of a Project holds, if it only selects and renames
    columns; None for others."""
    if not isinstance(plan, Project):
        return None
    pairs = [renamed_column(e) for e in plan.exprs]
    if any(pair is None or "*" in pair for pair in pairs):
        return None
    return dict(pair for pair in pairs if pair is not None)


def _read_from(expr: Expr, sources: dict[str, str]) -> Expr:
    """``expr`` with its columns read from their ``sources``, under the same name."""
    node = substitute_columns(expr._ir, sources)
    if isinstance(node, FieldRef) and node is not expr._ir:
        node = Alias(node, extract_output_name(expr))
    return Expr(node)


def _reads_no_star(exprs: tuple[Expr, ...]) -> bool:
    """No entry of ``exprs`` reads every column (``*``), which would see
    the columns an inner selection dropped."""
    return not any("*" in get_referenced_columns(e) for e in exprs)


class DeadCodeElimination(PlanVisitor):
    """
    Remove unreachable or useless code from the plan.

    This pass identifies and removes:
    1. Filter nodes with constant True predicate (no filtering needed)
    2. Project nodes that don't change anything (identity projections)
    3. Sort nodes with zero columns (no-op)
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if predicate is constant True
        pred_ir = plan.predicate._ir
        if isinstance(pred_ir, Literal) and pred_ir.value is True:
            # Filter with True predicate is dead code
            return new_input

        if new_input is not plan.input:
            return Filter(new_input, plan.predicate)
        return plan

    def visit_project(self, plan: Project) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if this is an identity projection
        if self._is_identity_projection(plan):
            return new_input

        sources = _sources_of_columns(new_input)
        if sources is not None and _reads_no_star(plan.exprs):
            # Project(exprs, Project(plain columns, X)) -> Project(exprs, X):
            # the inner selection changes no value (a lift above a join leaves
            # one); a group-by over a join chain is planned from the Project
            # right over the chain (eager-style q10: 51 ms with both, 38 merged)
            assert isinstance(new_input, Project)
            exprs = tuple(_read_from(e, sources) for e in plan.exprs)
            merged = Project(new_input.input, exprs)
            return merged.input if self._is_identity_projection(merged) else merged

        if new_input is not plan.input:
            return Project(new_input, plan.exprs)
        return plan

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Check if sorting by zero columns (no-op)
        if len(plan.by) == 0:
            return new_input

        if new_input is not plan.input:
            return Sort(new_input, plan.by, plan.descending)
        return plan

    def _is_identity_projection(self, project: Project) -> bool:
        """Check if a Project is an identity transformation."""
        input_schema = project.input.resolve_schema()
        input_names = input_schema.names

        if len(project.exprs) != len(input_names):
            return False

        for expr, expected_name in zip(project.exprs, input_names, strict=False):
            ir = expr._ir
            if isinstance(ir, FieldRef):
                if ir.name != expected_name:
                    return False
            elif isinstance(ir, Alias):
                if ir.name != expected_name:
                    return False
                if not isinstance(ir.arg, FieldRef):
                    return False
                if ir.arg.name != expected_name:
                    return False
            else:
                return False

        return True


# =============================================================================
# Aggregate Pushdown Pass
# =============================================================================


class AggregatePushdown(PlanVisitor):
    """
    Push aggregations closer to data sources where safe.

    Transforms:
        Aggregate(Project(source, exprs), group_by, aggs)
        -> Project(Aggregate(source, group_by', aggs'), exprs')
        (when group_by and agg columns are pass-through in Project)

        Filter(Project(Aggregate), test) -> Project(Filter(Aggregate, test'))
        (the Project that the first one leaves; a test of a distinct count is part
        of the group-by when it is right above it)
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)
        sources = _sources_of_columns(new_input)
        if (
            sources is not None
            and isinstance(new_input, Project)
            and isinstance(new_input.input, Aggregate)
            and _reads_no_star((plan.predicate,))
        ):
            test = Expr(substitute_columns(plan.predicate._ir, sources))
            return Project(Filter(new_input.input, test), new_input.exprs)
        return plan if new_input is plan.input else Filter(new_input, plan.predicate)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Try to push aggregate through Project
        if isinstance(new_input, Project):
            pushed = self._push_aggregate_through_project(
                new_input, plan.group_by, plan.agg_exprs
            )
            if pushed is not None:
                return pushed

        if new_input is not plan.input:
            return Aggregate(new_input, plan.group_by, plan.agg_exprs)
        return plan

    def _push_aggregate_through_project(
        self,
        project: Project,
        group_by: tuple[Expr, ...],
        agg_exprs: tuple[Expr, ...],
    ) -> LogicalPlan | None:
        """Try to push an Aggregate through a Project."""

        lineage = build_project_lineage(project)

        # Collect all columns needed by group_by and agg_exprs
        needed_cols: set[str] = set()
        col_mapping: dict[str, str] = {}

        # Check group_by columns
        for expr in group_by:
            cols = get_referenced_columns(expr)
            for col_name in cols:
                source_name = get_source_column_name(lineage, col_name)
                if source_name is None:
                    return None
                col_mapping[col_name] = source_name
                needed_cols.add(source_name)

        # Check agg_exprs columns
        for expr in agg_exprs:
            cols = get_referenced_columns(expr)
            for col_name in cols:
                source_name = get_source_column_name(lineage, col_name)
                if source_name is None:
                    return None
                col_mapping[col_name] = source_name
                needed_cols.add(source_name)

        # All columns are pass-through or simple renames - we can push!
        new_group_by = tuple(
            Expr(substitute_columns(e._ir, col_mapping)) for e in group_by
        )
        new_agg_exprs = tuple(
            Expr(substitute_columns(e._ir, col_mapping)) for e in agg_exprs
        )

        # A renamed key is named after its source below the Project, so
        # it can clash with an aggregate's output name or with another key
        # read from the same source column: leave such an aggregate above.
        key_names = [extract_output_name(e) for e in new_group_by]
        pushed_names = key_names + [extract_output_name(e) for e in new_agg_exprs]
        if len(set(pushed_names)) != len(pushed_names):
            return None

        pushed_agg = Aggregate(project.input, new_group_by, new_agg_exprs)

        # Build output Project for renaming
        output_exprs: list[Expr] = []
        needs_rename = False

        for orig_expr, pushed_name in zip(group_by, key_names, strict=True):
            orig_name = extract_output_name(orig_expr)
            if orig_name != pushed_name:
                needs_rename = True
                output_exprs.append(Expr(Alias(FieldRef(pushed_name), orig_name)))
            else:
                output_exprs.append(Expr(FieldRef(orig_name)))

        for orig_expr in agg_exprs:
            orig_name = extract_output_name(orig_expr)
            output_exprs.append(Expr(FieldRef(orig_name)))

        if needs_rename:
            return Project(pushed_agg, tuple(output_exprs))
        return pushed_agg


# =============================================================================
# ExpressionSimplification Pass
# =============================================================================


class ExpressionSimplification(PlanVisitor):
    """
    Simplify algebraic expressions to reduce runtime computation.

    Every rewrite below is applied only when the result keeps the original
    expression's dtype (``int / 1`` is float, ``bool + 0`` is int, an Arrow
    ``int8 * 1`` is int64), see ``_keeps_dtype``.

    Identity-with-Literal Transformations:
        x * 1 -> x           x / 1 -> x
        x + 0 -> x           x - 0 -> x
        x ** 1 -> x          x ** 0 -> 1
        (x * 0 -> 0 is never applied: NaN * 0 is NaN.)

    Logical Transformations (always safe with boolean literals):
        x & True -> x        x & False -> False
        x | False -> x       x | True -> True
        !!x -> x             --x -> x (double negation)

    De Morgan's Laws:
        !(a & b) -> !a | !b
        !(a | b) -> !a & !b

    Self-referential Transformations (only for non-nullable integer types):
        x - x -> 0           (safe for non-nullable integers, no NaN)
        x == x -> True       (safe for non-nullable integers)
        x != x -> False      (safe for non-nullable integers)
        x < x -> False       (safe for non-nullable integers)
        x > x -> False       (safe for non-nullable integers)
        x <= x -> True       (safe for non-nullable integers)
        x >= x -> True       (safe for non-nullable integers)
        x & x -> x           (safe for non-nullable booleans)
        x | x -> x           (safe for non-nullable booleans)

    Note: Self-referential patterns are NOT safe for:
        - Floating-point types (NaN behavior)
        - Nullable types (pd.NA behavior)
        - x / x (even integers: 0/0 is undefined)

    This pass complements ConstantFolding, which only handles
    expressions where ALL operands are constants.
    """

    def __init__(self) -> None:
        self._current_schema: Schema | None = None
        self._may_hide_missing = False

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._may_hide_missing = plan.may_hide_missing()
        return super().optimize(plan)

    def visit_project(self, plan: Project) -> LogicalPlan:
        new_input = self.visit(plan.input)
        # Set schema context for expression simplification
        self._current_schema = new_input.resolve_schema()
        new_exprs = tuple(self._simplify_expr(e) for e in plan.exprs)
        if new_input is not plan.input or _exprs_changed(new_exprs, plan.exprs):
            return Project(new_input, new_exprs)
        return plan

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)
        # Set schema context for expression simplification
        self._current_schema = new_input.resolve_schema()
        new_pred = self._simplify_expr(plan.predicate)
        if new_input is not plan.input or new_pred is not plan.predicate:
            return Filter(new_input, new_pred)
        return plan

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        new_input = self.visit(plan.input)
        # Set schema context for expression simplification
        self._current_schema = new_input.resolve_schema()
        new_group_by = tuple(self._simplify_expr(e) for e in plan.group_by)
        new_agg_exprs = tuple(self._simplify_expr(e) for e in plan.agg_exprs)
        if (
            new_input is not plan.input
            or _exprs_changed(new_group_by, plan.group_by)
            or _exprs_changed(new_agg_exprs, plan.agg_exprs)
        ):
            return Aggregate(new_input, new_group_by, new_agg_exprs)
        return plan

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        new_input = self.visit(plan.input)
        # Set schema context for expression simplification
        self._current_schema = new_input.resolve_schema()
        new_by = tuple(self._simplify_expr(e) for e in plan.by)
        if new_input is not plan.input or _exprs_changed(new_by, plan.by):
            return Sort(new_input, new_by, plan.descending)
        return plan

    def visit_topk(self, plan: TopK) -> LogicalPlan:
        new_input = self.visit(plan.input)
        # Set schema context for expression simplification
        self._current_schema = new_input.resolve_schema()
        new_by = tuple(self._simplify_expr(e) for e in plan.by)
        if new_input is not plan.input or _exprs_changed(new_by, plan.by):
            return TopK(new_input, plan.k, new_by, plan.descending)
        return plan

    def _simplify_expr(self, expr: Expr) -> Expr:
        """Simplify an expression."""

        new_ir = self._simplify_ir(expr._ir)
        if new_ir is not expr._ir:
            return Expr(new_ir)
        return expr

    def _simplify_ir(self, node: IRNode) -> IRNode:
        """Recursively simplify an IR node."""
        if isinstance(node, (Literal, FieldRef)):
            return node

        elif isinstance(node, Alias):
            new_arg = self._simplify_ir(node.arg)
            if new_arg is not node.arg:
                return Alias(new_arg, node.name)
            return node

        elif isinstance(node, Cast):
            new_arg = self._simplify_ir(node.arg)
            if new_arg is not node.arg:
                return Cast(new_arg, node.target_dtype)
            return node

        elif isinstance(node, Call):
            # First, simplify children
            new_args = tuple(self._simplify_ir(arg) for arg in node.args)

            if new_args != node.args:
                node = Call(node.function, new_args, node.kwargs, node.is_aggregate)

            comparisons = self._between_as_comparisons(node)
            if comparisons is not None and self._keeps_dtype(node, comparisons):
                return comparisons

            # Try algebraic simplification
            simplified = self._simplify_call(node.function, new_args, node.kwargs)
            # The unary rewrites (double negation, De Morgan) keep the dtype by
            # construction; a binary identity can change it.
            if simplified is not None and (
                len(new_args) != 2 or self._keeps_dtype(node, simplified)
            ):
                return simplified
            return node

        return node

    _BETWEEN = {
        "both": ("greater_equal", "less_equal"),
        "neither": ("greater", "less"),
        "left": ("greater_equal", "less"),
        "right": ("greater", "less_equal"),
    }

    def _between_as_comparisons(self, node: Call) -> IRNode | None:
        """``x.between(a, b)`` of a number column and number bounds as the
        two comparisons it is (eager computes it so). The filter kernels
        know comparisons (a range test over 6M rows: 3 ms against 18 for
        the ``between`` kernel)."""
        if node.function != "between" or len(node.args) != 1:
            return None
        (arg,) = node.args
        kwargs = node.kwargs
        tests = self._BETWEEN.get(kwargs.get("inclusive", "both"))
        bounds = (kwargs.get("left"), kwargs.get("right"))
        if (
            tests is None
            or not isinstance(arg, FieldRef)
            or not all(
                isinstance(b, (int, float, np.integer, np.floating))
                and not isinstance(b, (bool, np.bool_))
                for b in bounds
            )
            or not self._is_plain_number(arg)
        ):
            return None
        low = Call(tests[0], (arg, Literal(bounds[0])), {})
        high = Call(tests[1], (arg, Literal(bounds[1])), {})
        return Call("and_", (low, high), {})

    def _keeps_dtype(self, original: Call, replacement: IRNode) -> bool:
        """True if ``replacement`` is typed as ``original`` is.

        The identities are only value identities: ``int / 1`` is float,
        ``bool + 0`` is int, ``int8[pyarrow] * 1`` is ``int64[pyarrow]`` and
        ``float ** 0`` is float, so each rewrite must keep the call's dtype.
        Nullability only matters where it selects the storage (masked
        ints and bools); a float or datetime column stores its nulls as
        NaN/NaT either way.
        """
        if self._current_schema is None:
            return False
        try:
            before = infer_expr_dtype(original, self._current_schema)
            after = infer_expr_dtype(replacement, self._current_schema)
        except (KeyError, TypeError, ValueError):
            return False
        if before == after:
            return True
        np_dtype = before.numpy_dtype
        return (
            before.arrow_type is None
            and np_dtype is not None
            and np_dtype.kind in "fmMO"
            and dataclasses.replace(before, nullable=False)
            == dataclasses.replace(after, nullable=False)
        )

    def _is_plain_number(self, node: IRNode) -> bool:
        """Whether ``node`` is known to be an integer or float column (not
        a boolean, a datetime, a timedelta or text)."""
        if self._current_schema is None:
            return False
        try:
            dtype = infer_expr_dtype(node, self._current_schema)
        except (KeyError, TypeError, ValueError):
            return False
        if dtype.arrow_type is not None:
            return pa.types.is_integer(dtype.arrow_type) or pa.types.is_floating(
                dtype.arrow_type
            )
        return dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype).kind in (
            "iuf"
        )

    def _simplify_call(
        self, function: str, args: tuple[IRNode, ...], kwargs: dict[Any, Any]
    ) -> IRNode | None:
        """Try to simplify a function call algebraically."""
        if len(args) != 2:
            # Also handle unary simplifications
            if len(args) == 1:
                return self._simplify_unary(function, args[0])
            return None

        left, right = args

        # Check for self-referential patterns (x op x)
        # Only safe for non-nullable, non-floating-point types
        if self._ir_equal(left, right):
            result = self._simplify_self_op(function, left)
            if result is not None:
                return result

        # Check for identity patterns with literals
        left_is_lit = isinstance(left, Literal)
        right_is_lit = isinstance(right, Literal)

        if not (left_is_lit or right_is_lit):
            return None

        if function in ("multiply", "divide", "add", "subtract", "power"):
            # ``x * 1`` is ``x`` for a number only: eager refuses a datetime
            # times 1, and ``True`` is not the number 1 to a timedelta
            literal, other = (left, right) if left_is_lit else (right, left)
            value = literal.value if isinstance(literal, Literal) else None
            if isinstance(value, (bool, np.bool_)) or not (
                isinstance(other, Literal) or self._is_plain_number(other)
            ):
                return None

        # Multiplication simplifications. Note: x * 0 -> 0 is intentionally NOT
        # applied — it is unsafe for floating/nullable columns, where
        # NaN * 0 == NaN and inf * 0 == NaN (and NA * 0 == NA), not 0.
        if function == "multiply":
            if isinstance(right, Literal):
                if right.value == 1:
                    return left  # x * 1 -> x
            if isinstance(left, Literal):
                if left.value == 1:
                    return right  # 1 * x -> x

        # Division simplifications
        elif function == "divide":
            if isinstance(right, Literal) and right.value == 1:
                return left  # x / 1 -> x

        # Addition simplifications
        elif function == "add":
            if isinstance(right, Literal) and right.value == 0:
                return left  # x + 0 -> x
            if isinstance(left, Literal) and left.value == 0:
                return right  # 0 + x -> x

        # Subtraction simplifications
        elif function == "subtract":
            if isinstance(right, Literal) and right.value == 0:
                return left  # x - 0 -> x

        # Power simplifications
        elif function == "power":
            if isinstance(right, Literal):
                if right.value == 1:
                    return left  # x ** 1 -> x
                if right.value == 0:
                    return Literal(1)  # x ** 0 -> 1

        # Logical AND simplifications
        elif function == "and_":
            if isinstance(right, Literal):
                if right.value is True:
                    return left  # x & True -> x
                if right.value is False:
                    return Literal(False)  # x & False -> False
            if isinstance(left, Literal):
                if left.value is True:
                    return right  # True & x -> x
                if left.value is False:
                    return Literal(False)  # False & x -> False

        # Logical OR simplifications
        elif function == "or_":
            if isinstance(right, Literal):
                if right.value is False:
                    return left  # x | False -> x
                if right.value is True:
                    return Literal(True)  # x | True -> True
            if isinstance(left, Literal):
                if left.value is False:
                    return right  # False | x -> x
                if left.value is True:
                    return Literal(True)  # True | x -> True

        return None

    def _simplify_unary(self, function: str, arg: IRNode) -> IRNode | None:
        """Simplify unary operations."""
        # Double negation elimination: !!x -> x
        if function == "invert":
            if (
                isinstance(arg, Call)
                and arg.function == "invert"
                and len(arg.args) == 1
            ):
                return arg.args[0]

            # De Morgan's Laws: !(a & b) -> !a | !b, !(a | b) -> !a & !b
            if isinstance(arg, Call) and len(arg.args) == 2:
                if arg.function == "and_":
                    # !(a & b) -> !a | !b
                    left_inverted = Call("invert", (arg.args[0],))
                    right_inverted = Call("invert", (arg.args[1],))
                    return Call("or_", (left_inverted, right_inverted))
                elif arg.function == "or_":
                    # !(a | b) -> !a & !b
                    left_inverted = Call("invert", (arg.args[0],))
                    right_inverted = Call("invert", (arg.args[1],))
                    return Call("and_", (left_inverted, right_inverted))

        # Double negate elimination: --x -> x
        elif function == "negate":
            if (
                isinstance(arg, Call)
                and arg.function == "negate"
                and len(arg.args) == 1
            ):
                return arg.args[0]

        return None

    def _simplify_self_op(self, function: str, operand: IRNode) -> IRNode | None:
        """
        Simplify operations where both operands are the same (x op x).

        SAFETY: Only applies to non-nullable, non-floating-point types.
        This is critical because:
            - NaN - NaN = NaN (not 0)
            - NaN / NaN = NaN (not 1)
            - NaN == NaN = False (not True)
            - pd.NA has similar 3-valued logic issues

        Patterns (when safe):
            x - x -> 0           (NOT x / x, since 0/0 is undefined)
            x == x -> True
            x != x -> False
            x < x -> False
            x > x -> False
            x <= x -> True
            x >= x -> True
            x & x -> x           (boolean idempotence)
            x | x -> x           (boolean idempotence)
        """
        # Check if the operand type is safe for self-referential optimization
        if not self._is_safe_for_self_op(operand, function):
            return None

        # Arithmetic self-cancellation (NOT division - 0/0 is undefined)
        if function == "subtract":
            return Literal(0)  # x - x -> 0

        # Comparison tautologies/contradictions
        elif function == "equal":
            return Literal(True)  # x == x -> True

        elif function == "not_equal":
            return Literal(False)  # x != x -> False

        elif function == "less":
            return Literal(False)  # x < x -> False

        elif function == "greater":
            return Literal(False)  # x > x -> False

        elif function == "less_equal":
            return Literal(True)  # x <= x -> True

        elif function == "greater_equal":
            return Literal(True)  # x >= x -> True

        # Logical idempotence (for non-nullable booleans)
        elif function == "and_":
            return operand  # x & x -> x

        elif function == "or_":
            return operand  # x | x -> x

        return None

    def _is_safe_for_self_op(self, node: IRNode, function: str) -> bool:
        """
        Check if a node's dtype is safe for self-referential optimization.

        Safe types are:
        - Non-nullable integer types (no NaN, no pd.NA)
        - Non-nullable boolean types (for logical operations)

        Unsafe types are:
        - Floating-point types (can have NaN)
        - Nullable types (can have pd.NA)
        - String types (comparison semantics may vary)
        - Object types (unknown behavior)
        """

        # Need schema context to determine dtype
        if self._current_schema is None or self._may_hide_missing:
            return False
        if may_miss_by_value(node, self._current_schema):
            return False

        try:
            dtype = infer_expr_dtype(node, self._current_schema)
        except (KeyError, TypeError):
            # Cannot determine dtype - not safe
            return False

        # Reject nullable types
        if dtype.nullable:
            return False

        # For logical operations, require boolean type
        if function in {"and_", "or_"}:
            return dtype.is_boolean()

        # For arithmetic/comparison operations, require non-float numeric
        if dtype.is_numeric() and dtype.numpy_dtype is not None:
            # Only allow integer types (no NaN possible)
            return np.issubdtype(dtype.numpy_dtype, np.integer)

        return False

    def _ir_equal(self, a: IRNode, b: IRNode) -> bool:
        """
        Check if two IR nodes are structurally equal.

        This is a conservative equality check that returns True only when
        the nodes are guaranteed to produce the same result.
        """
        if type(a) is not type(b):
            return False

        if isinstance(a, Literal) and isinstance(b, Literal):
            return a.value == b.value

        elif isinstance(a, FieldRef) and isinstance(b, FieldRef):
            return a.name == b.name

        elif isinstance(a, Alias) and isinstance(b, Alias):
            return a.name == b.name and self._ir_equal(a.arg, b.arg)

        elif isinstance(a, Cast) and isinstance(b, Cast):
            return a.target_dtype == b.target_dtype and self._ir_equal(a.arg, b.arg)

        elif isinstance(a, Call) and isinstance(b, Call):
            if (
                a.function != b.function
                or len(a.args) != len(b.args)
                or a.kwargs != b.kwargs
            ):
                return False
            return all(
                self._ir_equal(aa, bb) for aa, bb in zip(a.args, b.args, strict=True)
            )

        return False
