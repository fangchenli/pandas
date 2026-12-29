"""Optimizer passes for filters: consecutive ones as one, near to the source."""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
    split_operands,
)
from pandas.lazy.ir import (
    Call,
    IRNode,
    Literal,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.cardinality import estimate_selectivity
from pandas.lazy.optimize.constant_folding import folded
from pandas.lazy.optimize.predicates import (
    MOST_KEPT,
    all_of,
    and_predicates,
    is_never_true,
    keeps_nothing,
)
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    build_project_lineage,
    can_push_predicate_through_join,
    can_push_predicate_through_project,
    get_referenced_columns,
    rewrite_predicate_through_project,
    substitute_columns,
)
from pandas.lazy.plan import (
    Concat,
    CSVSource,
    Distinct,
    Filter,
    Join,
    LogicalPlan,
    ParquetSource,
    Project,
    Sort,
    with_fields,
)
from pandas.lazy.type_inference import is_value_dependent

if TYPE_CHECKING:
    from pandas.lazy.optimize.utils import JoinColumnMapping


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

        return with_fields(plan, input=new_input)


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
                input_plan.input, and_predicates(input_plan.predicate, predicate)
            )

        if isinstance(input_plan, Sort):
            # (a key like a running sum reads the rows the filter removes)
            if not all(is_row_wise(e._ir) for e in input_plan.by):
                return Filter(input_plan, predicate)
            new_input = self._push_filter(input_plan.input, predicate)
            return with_fields(input_plan, input=new_input)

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
                predicate=and_predicates(input_plan.predicate, predicate),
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
                input_plan, predicate=and_predicates(input_plan.predicate, predicate)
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
        if not goes or (stays and not is_row_wise(predicate._ir)):
            # (what stays must see the rows that the others would drop)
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
