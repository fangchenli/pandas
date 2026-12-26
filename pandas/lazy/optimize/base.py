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
from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

# Built once on first dispatch (function-local import keeps the module-load
# order cycle-free: plan.py imports optimize only function-locally).
_DISPATCH_TABLE: dict[type, str] | None = None


def _dispatch_table() -> dict[type, str]:
    global _DISPATCH_TABLE
    if _DISPATCH_TABLE is None:
        _DISPATCH_TABLE = {
            DataFrameSource: "visit_source",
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
    return _DISPATCH_TABLE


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

    Subclasses can override specific visit_* methods to customize behavior
    for particular node types, while the default implementation handles
    recursive traversal.

    This eliminates the boilerplate of manually recursing through all node
    types in each optimization pass.

    Example
    -------
    class MyPass(PlanVisitor):
        def visit_filter(self, plan: Filter) -> LogicalPlan:
            # Custom filter handling
            new_input = self.visit(plan.input)
            # ... custom logic ...
            return Filter(new_input, plan.predicate)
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
        # Exact-type -> visit-method dispatch, built once and cached. All plan
        # nodes subclass LogicalPlan directly (no inter-node inheritance), so an
        # exact type() lookup is correct and avoids both the per-call import and
        # the linear isinstance chain that dominated trivial-query collect()
        # overhead (see lazy_dev/docs/MATERIALIZATION_EXPERIMENT.md Part IV). getattr
        # resolves the (possibly subclass-overridden) visit_* method at runtime.
        method = _dispatch_table().get(type(plan))
        if method is None:
            return self._visit_default(plan)  # unknown node type
        return getattr(self, method)(plan)

    def _visit_default(self, plan: LogicalPlan) -> LogicalPlan:
        """
        Default handler for unknown node types.

        Tries to handle nodes with standard children() interface.
        """
        return plan

    # ==========================================================================
    # Default visit methods - subclasses override these
    # ==========================================================================

    def visit_source(self, plan: DataFrameSource) -> LogicalPlan:
        """Visit a DataFrameSource node. Default: return unchanged."""
        return plan

    def visit_project(self, plan: Project) -> LogicalPlan:
        """Visit a Project node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Project(new_input, plan.exprs)
        return plan

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        """Visit a Filter node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Filter(new_input, plan.predicate)
        return plan

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        """Visit an Aggregate node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Aggregate(new_input, plan.group_by, plan.agg_exprs)
        return plan

    def visit_sort(self, plan: Sort) -> LogicalPlan:
        """Visit a Sort node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Sort(new_input, plan.by, plan.descending)
        return plan

    def visit_limit(self, plan: Limit) -> LogicalPlan:
        """Visit a Limit node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Limit(new_input, plan.n, plan.offset)
        return plan

    def visit_distinct(self, plan: Distinct) -> LogicalPlan:
        """Visit a Distinct node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return Distinct(new_input, plan.subset)
        return plan

    def visit_group_by_head(self, plan: GroupByHead) -> LogicalPlan:
        """Visit a GroupByHead node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return GroupByHead(new_input, plan.group_by, plan.n)
        return plan

    def visit_asof_join(self, plan: AsofJoin) -> LogicalPlan:
        """Visit an AsofJoin node. Default: recurse into both inputs. No
        pass moves anything through it: its result depends on every row of
        both sides and on their order."""
        new_left = self.visit(plan.left)
        new_right = self.visit(plan.right)
        if new_left is not plan.left or new_right is not plan.right:
            return AsofJoin(new_left, new_right, plan.spec)
        return plan

    def visit_time_rolling(self, plan: TimeRolling) -> LogicalPlan:
        """Visit a TimeRolling node. Default: recurse into the input. No
        pass moves anything through it: a row's window is made of its
        neighbours."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return TimeRolling(new_input, plan.spec)
        return plan

    def visit_join(self, plan: Join) -> LogicalPlan:
        """Visit a Join node. Default: recurse into both inputs."""
        new_left = self.visit(plan.left)
        new_right = self.visit(plan.right)
        if new_left is not plan.left or new_right is not plan.right:
            return replace(plan, left=new_left, right=new_right)
        return plan

    def visit_topk(self, plan: TopK) -> LogicalPlan:
        """Visit a TopK node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return TopK(new_input, plan.k, plan.by, plan.descending)
        return plan

    def visit_set_index(self, plan: SetIndex) -> LogicalPlan:
        """Visit a SetIndex node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return SetIndex(new_input, plan.keys, plan.drop)
        return plan

    def visit_reset_index(self, plan: ResetIndex) -> LogicalPlan:
        """Visit a ResetIndex node. Default: recurse into input."""
        new_input = self.visit(plan.input)
        if new_input is not plan.input:
            return ResetIndex(new_input, plan.drop)
        return plan

    def visit_concat(self, plan: Concat) -> LogicalPlan:
        """Visit a Concat node. Default: recurse into all inputs."""
        new_inputs = tuple(self.visit(inp) for inp in plan.inputs)
        if any(a is not b for a, b in zip(new_inputs, plan.inputs, strict=True)):
            return Concat(new_inputs)
        return plan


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
        from pandas.lazy.optimize.antijoin import AntiJoinRewrite
        from pandas.lazy.optimize.constant_keys import ConstantKeyRemoval
        from pandas.lazy.optimize.eager_agg import EagerCountAggregation
        from pandas.lazy.optimize.early_groups import EarlyGroups
        from pandas.lazy.optimize.equal_keys import EqualKeys
        from pandas.lazy.optimize.find_missing import FindMissing
        from pandas.lazy.optimize.first_rows import FirstRows
        from pandas.lazy.optimize.group_filters import GroupFilters
        from pandas.lazy.optimize.join_reorder import (
            JoinReorder,
            SemiJoinsLater,
        )
        from pandas.lazy.optimize.key_sets import KeySets
        from pandas.lazy.optimize.one_row_joins import OneRowJoinsLater
        from pandas.lazy.optimize.passes import (
            AggregatePushdown,
            CommonSubexpressionElimination,
            ConstantFolding,
            DeadCodeElimination,
            ExpressionSimplification,
            FilterFusion,
            LimitPushdown,
            PredicatePushdown,
            ProjectionPruning,
            SortLimitToTopK,
        )
        from pandas.lazy.optimize.project_lift import ProjectAboveJoin
        from pandas.lazy.optimize.semijoin import (
            SemiJoinReduction,
            SemiJoinSides,
        )
        from pandas.lazy.optimize.shifted_sums import ShiftedSumRewrite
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
            passes.append(JoinReorder())
        passes += [
            # joins that only repeat the keys of a semi join's right side
            KeySets(),
            # Phase 3: Prune and limit
            ProjectionPruning(),
            LimitPushdown(),
            SortLimitToTopK(),
            # rows that a filter on a row number drops, before the sort
            FirstRows(),
            # left join + "right key is null" under a consumer that reads
            # only left columns is an anti-join
            AntiJoinRewrite(),
            # After pruning, so the reducing side carries only the columns
            # the join already needs
            SemiJoinReduction(),
            # After it: a small table still filters what is grouped (q20)
            *([SemiJoinsLater()] if join_reorder_enabled else []),
            SemiJoinSides(),
            EagerCountAggregation(),
            # aggregates with conditions: group before these, and before joins
            EarlyGroups(),
            # an aggregate without keys for each input of a union
            TotalsOfUnions(),
            # a constant among the keys of a group-by is no key
            ConstantKeyRemoval(),
            # the one row of a scalar subquery, joined to the groups
            OneRowJoinsLater(),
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
