"""
Cost-based join reordering.

A maximal block of inner equi-joins is commutative and associative, so its
relations may be joined in any order without changing the result (column order
is normalized downstream by name-based references). Picking a good order is
what keeps intermediate results small — the single biggest lever for multi-join
pipelines (a measured ~5x on a star join, enough to overtake Polars, which does
not cost-reorder multi-way joins at all).

Approach (greedy left-deep, System-R cardinality):

1. Flatten a connected block of inner joins into relations + join-graph edges.
2. Greedily build a left-deep tree: start from the smallest relation, then
   repeatedly add the *connected* relation whose join yields the smallest
   estimated output (``|L join R| = |L||R| / max(NDV_L, NDV_R)``).
3. Never introduce a cross product (only connected relations are candidates);
   bail to the original order on any ambiguity.

**On by default** (``compute.lazy.join_reorder``), behind a strict confidence
gate. Per Leis et al. (VLDB 2015) the estimate quality dominates, and the
sampled-NDV model here can *under*estimate a fact column's NDV, so a rewrite
only happens when the greedy order's estimated cost is under ``_CONFIDENCE``
of the written order's. Greedy runs from every start relation (not only the
smallest), and a multi-key lookup into a smaller relation counts its key
combination as unique-ish (partsupp's composite primary key). Correctness is
never at risk — inner joins are commutative/associative and the block is left
in its original order whenever a guard trips — only runtime can regress.
Closing the remaining gap needs reliable distinct-count estimation
(HyperLogLog-class) and bushy enumeration (GOO); see ROADMAP.md.

The model is conservative within those limits: floors at 1 row, NDV capped at
the relation's row count, and the least-selective single key per edge.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pandas.lazy.expr_props import is_order_transparent
from pandas.lazy.ir import Alias, FieldRef
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Join,
    LogicalPlan,
    Project,
    Sort,
    TopK,
)

if TYPE_CHECKING:
    from pandas.lazy.expr import Expr


# Fallback relation size when a source cannot be estimated.
_DEFAULT_ROWS = 10_000

# Skip reordering (and its cardinality sampling) unless some relation is at
# least this large — below it the joins are cheap and the planning cost of
# estimating NDVs would not pay for itself.
_MIN_REORDER_ROWS = 50_000

# Rewrite only when the greedy order's estimated total intermediate size is
# below this fraction of the input order's. Measured on TPC-H SF-1: the
# rewrites at <= 0.09 (q2, q7, q11) win 25-47%; those at 0.33 and 0.48 (q8,
# q20) lose 30-40%, as the sampled estimates are only reliable for gross
# differences.
_CONFIDENCE = 0.2


def _order_free_joins(plan: LogicalPlan) -> set[int]:
    """ids of top joins whose output row order cannot reach the result:
    each feeds (through filters and projections) an aggregate whose groups
    are then fully ordered by a sort or top-k on all of its group keys
    (TPC-H q7). Group order otherwise follows first appearance, which a
    different join order would change."""

    def name(e: Expr) -> str | None:
        ir = e._ir.arg if isinstance(e._ir, Alias) else e._ir
        return ir.name if isinstance(ir, FieldRef) else None

    out: set[int] = set()
    stack = [plan]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children())
        if not isinstance(node, (Sort, TopK)):
            continue
        sort_keys = {name(e) for e in node.by}
        # what sees the order of the groups or of the join's rows
        above = list(node.by)
        agg = node.input
        while isinstance(agg, (Filter, Project)):
            above.extend(agg.exprs if isinstance(agg, Project) else (agg.predicate,))
            agg = agg.input
        if not isinstance(agg, Aggregate) or not agg.group_by:
            continue
        group_keys = {name(e) for e in agg.group_by}
        if None in group_keys or not group_keys <= sort_keys:
            continue
        # first/last and the like read the join's row order
        if not all(is_order_transparent(e._ir) for e in (*above, *agg.agg_exprs)):
            continue
        child = agg.input
        transparent = True
        while isinstance(child, (Filter, Project)):
            exprs = child.exprs if isinstance(child, Project) else (child.predicate,)
            transparent = transparent and all(
                is_order_transparent(e._ir) for e in exprs
            )
            child = child.input
        if transparent and isinstance(child, Join):
            out.add(id(child))
    return out


class JoinReorder(PlanVisitor):
    """Reorder maximal inner-join blocks by estimated cardinality."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._visit_memo = {}
        # Per-run schema cache keyed by id() — reset each call so reused object
        # ids from a previous plan can never return stale column sets.
        self._COLS_CACHE = {}
        self._order_free = _order_free_joins(plan)
        return self.visit(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        # A new join order changes the row order (eager's is the written
        # left-deep cascade), so only blocks whose order nothing observes
        # are reordered.
        if plan.how == "inner" and id(plan) in self._order_free:
            block = self._collect_block(plan)
            if block is not None:
                relations, edges = block
                if len(relations) >= 3:
                    rebuilt = self._reorder(relations, edges)
                    if rebuilt is not None:
                        return rebuilt
        # Not a reorderable block (or a guard tripped): default recursion so
        # nested blocks and non-join inputs are still optimized.
        return super().visit_join(plan)

    # -- block extraction ---------------------------------------------------
    def _join_keys(self, node: Join) -> list[tuple[str, str]] | None:
        """(left_col, right_col) pairs for a simple equi-join, else None."""
        if node.on is not None:
            return [(c, c) for c in node.on]
        if node.left_on is not None and node.right_on is not None:
            if len(node.left_on) != len(node.right_on):
                return None
            return list(zip(node.left_on, node.right_on, strict=True))
        return None

    def _collect_block(
        self, node: LogicalPlan
    ) -> tuple[list[LogicalPlan], list[tuple[int, int, str, str]]] | None:
        """Flatten a connected inner-join block.

        Returns ``(relations, edges)`` where ``relations`` is a list of leaf
        subplans (each already optimized) and ``edges`` is a list of
        ``(left_rel_idx, right_rel_idx, left_col, right_col)``. Returns ``None``
        to signal "bail" (keep the original order).
        """
        if not (isinstance(node, Join) and node.how == "inner"):
            # Leaf relation — optimize its internals (may reorder nested blocks).
            return [self.visit(node)], []

        keys = self._join_keys(node)
        if keys is None:
            return [self.visit(node)], []

        left = self._collect_block(node.left)
        right = self._collect_block(node.right)
        if left is None or right is None:
            return None
        lrels, ledges = left
        rrels, redges = right
        offset = len(lrels)

        new_edges = []
        for lk, rk in keys:
            li = self._find_rel(lrels, lk)
            ri = self._find_rel(rrels, rk)
            if li is None or ri is None:
                return None  # key not attributable to exactly one relation
            new_edges.append((li, offset + ri, lk, rk))

        relations = lrels + rrels
        edges = (
            list(ledges)
            + [(i + offset, j + offset, a, b) for (i, j, a, b) in redges]
            + new_edges
        )
        return relations, edges

    def _find_rel(self, relations: list[LogicalPlan], col: str) -> int | None:
        """Index of the single relation whose schema has ``col``; else None."""
        hits = [i for i, r in enumerate(relations) if col in self._cols(r)]
        return hits[0] if len(hits) == 1 else None

    _COLS_CACHE: dict[Any, Any] = {}

    def _cols(self, rel: LogicalPlan) -> frozenset[str]:
        key = id(rel)
        cached = self._COLS_CACHE.get(key)
        if cached is None:
            cached = frozenset(rel.resolve_schema().names)
            self._COLS_CACHE[key] = cached
        return cached

    # -- cardinality --------------------------------------------------------
    def _rows(self, rel: LogicalPlan) -> int:
        n = rel.estimate_row_count()
        return max(1, n if n else _DEFAULT_ROWS)

    def _ndv(self, rel: LogicalPlan, col: str, rows: int) -> int:
        """NDV of ``col`` in ``rel``, capped at the relation's row count."""
        stats = rel.column_statistics(col)
        ndv = stats.ndv if stats is not None and stats.ndv else None
        if not ndv:
            # Unknown: assume moderately selective but never below 1 row.
            return max(1, min(rows, max(1, rows // 10)))
        return max(1, min(int(ndv), rows))

    def _join_card(self, left_rows: int, right_rows: int, key_divisor: int) -> int:
        return max(1, int(left_rows * right_rows / max(1, key_divisor)))

    def _edges_between(
        self, joined: set[int], j: int, edges: list[tuple[int, int, str, str]]
    ) -> list[tuple[str, str]]:
        """Key pairs (left_col_on_joined_side, right_col_on_j) linking j to the
        already-joined set."""
        pairs = []
        for a, b, lk, rk in edges:
            if a in joined and b == j:
                pairs.append((lk, rk))
            elif b in joined and a == j:
                pairs.append((rk, lk))
        return pairs

    # -- greedy reorder -----------------------------------------------------
    def _reorder(
        self, relations: list[LogicalPlan], edges: list[tuple[int, int, str, str]]
    ) -> LogicalPlan | None:
        n = len(relations)

        # Guard: every non-key column must belong to exactly one relation, or
        # suffix assignment (_x/_y) could change with order. Bail otherwise.
        key_cols = set()
        for _, _, lk, rk in edges:
            key_cols.add(lk)
            key_cols.add(rk)
        seen: dict[str, int] = {}
        for r in relations:
            for c in self._cols(r):
                if c in key_cols:
                    continue
                seen[c] = seen.get(c, 0) + 1
                if seen[c] > 1:
                    return None

        rows = [self._rows(r) for r in relations]

        # Gate: only worth the cardinality-sampling cost when a big relation is
        # involved (small joins are fast regardless of order).
        if max(rows) < _MIN_REORDER_ROWS:
            return None

        # Greedy left-deep from every start relation; keep the cheapest
        # order under the same total-intermediate-size model (starting from
        # the smallest relation alone walks q9 from nation through all of
        # lineitem before the selective part filter).
        order = None
        best_cost = float("inf")
        for start in range(n):
            cand = self._greedy_from(relations, edges, rows, start)
            if cand is None:
                continue
            cost = self._order_cost(relations, edges, rows, cand)
            if cost < best_cost:
                order, best_cost = cand, cost
        if order is None:
            return None  # disconnected block; don't synthesize a cross join

        # If greedy reproduced the input order exactly, no point rewriting.
        if order == list(range(n)):
            return None

        # Confidence gate: greedy is left-deep and myopic, so it can pick an
        # order whose *total* estimated cost is actually worse than the input's
        # (it gets forced down a chain that blows up — e.g. a restrictive
        # filtered dimension that wants to stay a small separate subtree, which
        # only bushy plans capture). Evaluate both orders with the same model
        # and only rewrite when greedy is *confidently* cheaper, so estimate
        # noise can't trigger a regression on an already-good hand-written order.
        greedy_cost = self._order_cost(relations, edges, rows, order)
        input_cost = self._order_cost(relations, edges, rows, list(range(n)))
        if greedy_cost >= input_cost * _CONFIDENCE:
            return None

        return self._build_left_deep(relations, edges, order)

    def _greedy_from(
        self,
        relations: list[LogicalPlan],
        edges: list[tuple[int, int, str, str]],
        rows: list[int],
        start: int,
    ) -> list[int] | None:
        """Left-deep order growing from ``start`` by the smallest next join
        output; None when the block is disconnected."""
        n = len(relations)
        joined = {start}
        order = [start]
        cur_rows = rows[start]
        while len(joined) < n:
            best = None  # (j, est)
            for j in range(n):
                if j in joined:
                    continue
                kps = self._edges_between(joined, j, edges)
                if not kps:
                    continue  # not connected -> would be a cross product
                est = self._join_card(
                    cur_rows,
                    rows[j],
                    self._divisor(relations, joined, j, kps, cur_rows, rows),
                )
                if best is None or est < best[1]:
                    best = (j, est)
            if best is None:
                return None
            j, est = best
            joined.add(j)
            order.append(j)
            cur_rows = est
        return order

    def _divisor(
        self,
        relations: list[LogicalPlan],
        joined: set[int],
        j: int,
        kps: list[tuple[str, str]],
        cur_rows: int,
        rows: list[int],
    ) -> int:
        """Join-size divisor: the largest key NDV on either side. With
        several keys (partsupp's (partkey, suppkey)) the new relation's key
        combination is taken as the product of its NDVs, capped at its rows,
        rather than the least selective single key, which made a composite
        primary-key join look like a 4x fan-out. Only when the new relation
        is the smaller side, as a key it is looked up by."""
        divisor = 1
        combo = 1
        for lk, rk in kps:
            # NDV of the joined-side key: from whichever joined relation
            # provides it (capped at the current intermediate size).
            lndv = self._key_ndv(relations, joined, lk, cur_rows)
            rndv = self._ndv(relations[j], rk, rows[j])
            divisor = max(divisor, lndv, rndv)
            combo *= max(1, rndv)
        if len(kps) > 1 and rows[j] <= cur_rows:
            # only for a lookup into the smaller side: a larger side (the
            # lineitem fact) may repeat each key combination many times
            divisor = max(divisor, min(combo, rows[j]))
        return divisor

    def _order_cost(
        self,
        relations: list[LogicalPlan],
        edges: list[tuple[int, int, str, str]],
        rows: list[int],
        order: list[int],
    ) -> float:
        """Total estimated intermediate size for a left-deep ``order`` (sum of
        each join's output rows). ``inf`` if the order is disconnected."""
        joined = {order[0]}
        cur = rows[order[0]]
        total = 0.0
        for j in order[1:]:
            pairs = self._edges_between(joined, j, edges)
            if not pairs:
                return float("inf")
            divisor = self._divisor(relations, joined, j, pairs, cur, rows)
            cur = self._join_card(cur, rows[j], divisor)
            total += cur
            joined.add(j)
        return total

    def _key_ndv(
        self, relations: list[LogicalPlan], joined: set[int], col: str, cur_rows: int
    ) -> int:
        for i in joined:
            if col in self._cols(relations[i]):
                return self._ndv(relations[i], col, cur_rows)
        return max(1, cur_rows // 10)

    def _build_left_deep(
        self,
        relations: list[LogicalPlan],
        edges: list[tuple[int, int, str, str]],
        order: list[int],
    ) -> LogicalPlan:
        built = {order[0]}
        tree: LogicalPlan = relations[order[0]]
        for j in order[1:]:
            pairs = self._edges_between(built, j, edges)
            left_keys = tuple(lk for lk, _ in pairs)
            right_keys = tuple(rk for _, rk in pairs)
            # Preserve `on`-style when every key has the same name on both sides
            # (keeps a single key column, matching the original schema).
            if left_keys == right_keys:
                tree = Join(tree, relations[j], on=left_keys, how="inner")
            else:
                tree = Join(
                    tree,
                    relations[j],
                    left_on=left_keys,
                    right_on=right_keys,
                    how="inner",
                )
            built.add(j)
        return tree
