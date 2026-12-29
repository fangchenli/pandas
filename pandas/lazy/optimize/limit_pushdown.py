"""Optimizer passes for limits: near to the source, and with a sort as a top-k."""

from __future__ import annotations

import dataclasses

from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    Sort,
    TopK,
    with_fields,
)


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
                new_input.any_ties,
            )

        return with_fields(plan, input=new_input)
