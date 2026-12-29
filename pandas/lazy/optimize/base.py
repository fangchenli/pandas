"""
Base classes for query optimization.

This module provides:
- OptimizationPass: Abstract base class for optimization passes
- PlanVisitor: Base class with visitor pattern for plan traversal
- Optimizer: Coordinates multiple optimization passes
"""

from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.optimize.utils import rewritten
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
    with_fields,
    with_inputs,
)

if TYPE_CHECKING:
    from pandas.lazy.ir import IRNode

# the method of a pass for each kind of node (a pass has those it needs). Nodes of
# other modules, such as the rows of a recursive query, are kept as they are
_METHODS: dict[type[LogicalPlan], str] = {
    DataFrameSource: "visit_source",
    ParquetSource: "visit_file",
    CSVSource: "visit_file",
    Project: "visit_project",
    Filter: "visit_filter",
    Aggregate: "visit_aggregate",
    Sort: "visit_sort",
    Limit: "visit_limit",
    Distinct: "visit_distinct",
    GroupByHead: "visit_group_by_head",
    Join: "visit_join",
    TopK: "visit_topk",
    SetIndex: "visit_set_index",
    ResetIndex: "visit_reset_index",
    Concat: "visit_concat",
    AsofJoin: "visit_asof_join",
    TimeRolling: "visit_time_rolling",
}


class OptimizationPass(ABC):
    """Base class for optimization passes."""

    @abstractmethod
    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        """
        Transform a plan, returning optimized version.

        Parameters
        ----------
        plan : LogicalPlan
            The plan to optimize.

        Returns
        -------
        LogicalPlan
            The optimized plan (may be same object if no changes).
        """


class PlanVisitor(OptimizationPass):
    """
    Base class for optimization passes using the visitor pattern.

    A subclass has a method for each kind of node that it changes (``_METHODS``
    names them); the other nodes are kept, over their inputs after the visit.

    Example
    -------
    class MyPass(PlanVisitor):
        def visit_filter(self, plan: Filter) -> LogicalPlan:
            plan = self.over_visited(plan)
            # ... custom logic ...
            return plan
    """

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        """Apply the visitor to transform the plan."""
        self._visit_memo: dict[int, LogicalPlan] = {}
        return self.visit(plan)

    def visit(self, plan: LogicalPlan) -> LogicalPlan:
        """
        Dispatch to the appropriate visit_* method based on node type.

        Memoized per ``optimize()`` run by input-node identity: LazyFrame
        reuse makes plans DAGs (one subtree object, several parents), and an
        unmemoized rebuild visits each parent's copy separately — returning
        two distinct rebuilt objects and silently destroying the sharing that
        common-subplan caching (PhysicalCachedSubplan) depends on. With the
        memo, an identical input node maps to the identical output object, so
        the DAG survives every pass.

        Parameters
        ----------
        plan : LogicalPlan
            The plan node to visit.

        Returns
        -------
        LogicalPlan
            The transformed plan node.
        """
        memo = getattr(self, "_visit_memo", None)
        if memo is not None:
            cached = memo.get(id(plan))
            if cached is not None:
                return cached
        result = self._dispatch(plan)
        if memo is not None:
            memo[id(plan)] = result
        return result

    def _dispatch(self, plan: LogicalPlan) -> LogicalPlan:
        # (by the exact type, which none of the nodes shares with another: a chain of
        # isinstance took most of the planning of a small query)
        name = _METHODS.get(type(plan))
        if name is None:
            return plan
        method = getattr(self, name, None)
        return with_inputs(plan, self.visit) if method is None else method(plan)

    def over_visited[PlanT: LogicalPlan](self, plan: PlanT) -> PlanT:
        """``plan`` over its inputs after their visit."""
        return with_inputs(plan, self.visit)


class ExpressionPass(PlanVisitor):
    """A pass that rewrites the expressions of a plan, one at a time."""

    def rewrite_ir(self, node: IRNode) -> IRNode:
        """The expression in place of ``node``, or ``node`` itself."""
        raise NotImplementedError

    def reads(self, source: LogicalPlan) -> None:
        """Called before the expressions over the columns of ``source``."""

    def rewrite_expr(self, expr: Expr) -> Expr:
        new = self.rewrite_ir(expr._ir)
        return expr if new is expr._ir else Expr(new)

    def _with_exprs[PlanT: (Project, Aggregate, Sort, TopK)](
        self, plan: PlanT, *names: str
    ) -> PlanT:
        """``plan`` over its visited input, with its fields ``names`` rewritten."""
        plan = self.over_visited(plan)
        self.reads(plan.input)
        changed = {}
        for name in names:
            old = getattr(plan, name)
            if (new := rewritten(old, self.rewrite_expr)) is not old:
                changed[name] = new
        return with_fields(plan, **changed) if changed else plan

    def visit_project(self, plan: Project) -> LogicalPlan:
        return self._with_exprs(plan, "exprs")

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        plan = self.over_visited(plan)
        self.reads(plan.input)
        return with_fields(plan, predicate=self.rewrite_expr(plan.predicate))

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        return self._with_exprs(plan, "group_by", "agg_exprs")

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        return self._with_exprs(plan, "by")

    def visit_topk(self, plan: TopK) -> LogicalPlan:
        return self._with_exprs(plan, "by")


class Optimizer:
    """
    Coordinates optimization passes.

    Parameters
    ----------
    passes : list[OptimizationPass] or None
        Custom list of passes. If None, uses default passes.
    """

    def __init__(self, passes: list[OptimizationPass] | None = None) -> None:
        self.passes = passes if passes is not None else self._default_passes()

    def _default_passes(self) -> list[OptimizationPass]:
        """
        Default optimization pass ordering.

        IMPORTANT: Order matters! Rationale for each position:

        Phase 1 - Normalize expressions early:
        1. ConstantFolding - Evaluate constants first to simplify expressions
        2. ExpressionSimplification - Algebraic simplifications (x*1->x, etc.)

        Phase 2 - Make filters simple and close to source:
        3. FilterFusion - Combine filters so pushdown sees single filters
        4. PredicatePushdown - Push filters down while plan is still wide
           (before projection pruning removes columns that filters might need)
        5. AggregatePushdown - Push aggregates through pass-through projects

        Phase 3 - Prune columns late (after we know what's needed):
        6. ProjectionPruning - After pushdown, so we don't prune needed columns
        7. LimitPushdown - After pruning; push limits toward sources
        8. SortLimitToTopK - After limit pushdown, combine Sort+Limit into TopK

        Phase 4 - Structural cleanups at the end:
        9. CommonSubexpressionElimination - Late because folding/simplification
           increases exact matches. Uses two-stage projection to hide temps.
        10. DeadCodeElimination - After structural rewrites to remove no-ops
            introduced by earlier passes (e.g., identity projections from CSE)
        11. FindMissing - The types of the columns that are read after all

        There is no backend-selection phase: storage decides which kernels
        run, so no pass inserts NumPy <-> Arrow conversions.
        """
        # Import here to avoid circular imports
        # Cost-based join reordering (``compute.lazy.join_reorder``, on by
        # default) only rewrites order-free blocks it is confident about
        # (see join_reorder.py).
        from pandas import get_option
        from pandas.lazy.optimize.aggregate_pushdown import AggregatePushdown
        from pandas.lazy.optimize.antijoin import AntiJoinRewrite
        from pandas.lazy.optimize.common_subexpressions import (
            CommonSubexpressionElimination,
        )
        from pandas.lazy.optimize.computed_early import ComputedEarly
        from pandas.lazy.optimize.constant_folding import ConstantFolding
        from pandas.lazy.optimize.constant_keys import ConstantKeyRemoval
        from pandas.lazy.optimize.dead_code import DeadCodeElimination
        from pandas.lazy.optimize.eager_agg import EagerCountAggregation
        from pandas.lazy.optimize.early_groups import EarlyGroups
        from pandas.lazy.optimize.equal_keys import EqualKeys
        from pandas.lazy.optimize.few_keys_first import FewKeysFirst
        from pandas.lazy.optimize.filter_pushdown import (
            FilterFusion,
            PredicatePushdown,
        )
        from pandas.lazy.optimize.find_missing import FindMissing
        from pandas.lazy.optimize.first_rows import FirstRows
        from pandas.lazy.optimize.group_filters import GroupFilters
        from pandas.lazy.optimize.join_reorder import (
            JoinReorder,
            SemiJoinsLater,
        )
        from pandas.lazy.optimize.joins_of_unions import JoinsOfUnions
        from pandas.lazy.optimize.key_sets import KeySets
        from pandas.lazy.optimize.left_joins import (
            InnerForLeft,
            LeftJoinsLater,
        )
        from pandas.lazy.optimize.limit_pushdown import (
            LimitPushdown,
            SortLimitToTopK,
        )
        from pandas.lazy.optimize.matched_first import MatchedFirst
        from pandas.lazy.optimize.one_row_groups import OneRowGroups
        from pandas.lazy.optimize.one_row_joins import OneRowJoinsLater
        from pandas.lazy.optimize.project_lift import ProjectAboveJoin
        from pandas.lazy.optimize.projection_pruning import ProjectionPruning
        from pandas.lazy.optimize.semijoin import (
            SemiJoinReduction,
            SemiJoinSides,
        )
        from pandas.lazy.optimize.shifted_sums import ShiftedSumRewrite
        from pandas.lazy.optimize.simplify import ExpressionSimplification
        from pandas.lazy.optimize.skipped_parts import SkippedPartsFirst
        from pandas.lazy.optimize.smaller_groups_first import SmallerGroupsFirst
        from pandas.lazy.optimize.totals_of_unions import TotalsOfUnions
        from pandas.lazy.optimize.unseen_sort import UnseenSortRemoval

        join_reorder_enabled = bool(get_option("compute.lazy.join_reorder"))

        passes: list[OptimizationPass] = [
            # Phase 1: Normalize expressions
            ConstantFolding(),
            ExpressionSimplification(),
            # Phase 2: Push filters toward sources
            FilterFusion(),
            # a selection between two joins hides the join chain (before
            # pushdown, so filters above the selection reach the joins)
            ProjectAboveJoin(),
            # a sort under a join's right side that no row order shows
            UnseenSortRemoval(),
            PredicatePushdown(),
            # a left join whose rows without a match a filter drops
            InnerForLeft(),
            # what they say of a join's keys, on its other side
            EqualKeys(),
            # and below the group-bys whose keys they are about
            GroupFilters(),
            AggregatePushdown(),
            # sum(x + c) for several constants c: one sum and one count
            ShiftedSumRewrite(),
        ]
        if join_reorder_enabled:
            # After pushdown (relation sizes reflect filters) and before pruning
            # (join tree still intact). Bails to the original order on ambiguity.
            # (joins by keys of the left table alone, before its left join)
            passes += [LeftJoinsLater(), JoinReorder()]
        passes += [
            # a join that drops most rows of a union, before the union
            JoinsOfUnions(),
            # joins that only repeat the keys of a semi join's right side
            KeySets(),
            # keys made of a small table's texts, before its join
            ComputedEarly(),
            # Phase 3: Prune and limit
            ProjectionPruning(),
            LimitPushdown(),
            SortLimitToTopK(),
            # rows that a filter on a row number drops, before the sort
            FirstRows(),
            # left join + "right key is null" under a consumer that reads
            # only left columns is an anti-join
            AntiJoinRewrite(),
            # what a group-by reads, by the keys of smaller ones joined to it
            SmallerGroupsFirst(),
            # After pruning, so the reducing side carries only the columns
            # the join already needs
            SemiJoinReduction(),
            # After it: a small table still filters what is grouped (q20)
            *([SemiJoinsLater()] if join_reorder_enabled else []),
            SemiJoinSides(),
            EagerCountAggregation(),
            # the one row of a scalar subquery, joined to the groups
            OneRowJoinsLater(),
            # aggregates with conditions: group before these, and before joins
            EarlyGroups(),
            # an aggregate without keys for each input of a union
            TotalsOfUnions(),
            # a group-by that puts no rows together
            OneRowGroups(),
            # a constant among the keys of a group-by is no key
            ConstantKeyRemoval(),
            # rows without a match in any of several left joins, before these
            MatchedFirst(),
            # joins that leave few keys of a file, before it
            *([FewKeysFirst()] if join_reorder_enabled else []),
            # a file that a join reads in part, before its other joins
            SkippedPartsFirst(),
            # Phase 4: Structural cleanups
            CommonSubexpressionElimination(),
            DeadCodeElimination(),
            FindMissing(),
        ]
        return passes

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        """
        Apply all optimization passes.

        Parameters
        ----------
        plan : LogicalPlan
            The plan to optimize.

        Returns
        -------
        LogicalPlan
            The optimized plan.
        """
        for pass_ in self.passes:
            plan = pass_.optimize(plan)
        return plan
