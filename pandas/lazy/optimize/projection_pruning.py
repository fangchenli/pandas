"""Optimizer pass: only the columns that something reads."""

from __future__ import annotations

import dataclasses
import operator

from pandas.lazy.expr import Expr
from pandas.lazy.ir import FieldRef
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.unseen_sort import unique_on
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    extract_output_name,
    get_referenced_columns,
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
    with_fields,
    with_inputs,
)
from pandas.lazy.walk import reader_counts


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


def _aggregates_read(plan: Aggregate, needed: set[str]) -> tuple[Expr, ...]:
    """The aggregates of ``plan`` that ``needed`` has; one if it has none."""
    read = [expr for expr in plan.agg_exprs if extract_output_name(expr) in needed]
    return tuple(read or plan.agg_exprs[:1])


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
        for expr in (*plan.group_by, *_aggregates_read(plan, needed)):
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
                if extract_output_name(expr) in needed:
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


def _adds_nothing(join: Join, needed: set[str]) -> bool:
    """Whether ``needed`` of a left join are the columns of its left table as they
    are: nothing of the right one is read, and it has each key once, so every row
    of the left comes out once (a lookup whose value nobody reads)."""
    if join.how != "left":
        return False
    keys = frozenset(right for _, right in join.key_pairs())
    if not keys or not unique_on(join.right, keys):
        return False
    origin = build_join_column_mapping(join)
    before, after = join.left.resolve_schema(), join.resolve_schema()
    return all(
        origin.left_columns.get(name) == name
        and name in before
        and before[name] == after[name]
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
        self._readers = reader_counts(plan)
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
        if self._readers[nid] > 1 and not isinstance(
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
            if isinstance(plan, Aggregate):
                aggs = _aggregates_read(plan, needed)
                if len(aggs) < len(plan.agg_exprs):
                    plan = dataclasses.replace(plan, agg_exprs=aggs)
            return with_inputs(plan, lambda child: self._prune(child, child_needed))

        elif isinstance(plan, Join):
            if _adds_nothing(plan, needed):
                return self._prune(plan.left, set(needed))
            left_needed, right_needed = self._compute_join_required(plan, needed)

            new_left = self._prune(plan.left, left_needed)
            new_right = self._prune(plan.right, right_needed)

            pruned = with_fields(plan, left=new_left, right=new_right)
            if pruned is not plan and _names_change(plan, pruned, needed):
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
            if any(map(operator.is_not, new_inputs, plan.inputs)):
                return Concat(self.same_columns(plan, new_inputs))
            return plan

        # any other node takes all that its input has, which need not be all that
        # is read below it (a reset_index of a few columns of a file)
        return with_inputs(
            plan, lambda child: self._prune(child, set(child.resolve_schema().names))
        )

    @staticmethod
    def same_columns(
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
            if source in left_schema and source in right_schema:
                # a column that both sides have gets its suffix only as long as
                # both have it (a key that comes out once is there already)
                if source not in merged:
                    left_required.add(source)
                    right_required.add(source)
            elif source in left_schema:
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
