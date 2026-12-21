"""
The strategy of each logical node when its input is split across workers.

Bottom up, every node becomes one or two steps and the exchanges they need,
given where the rows of its inputs are (``Placement``). In order of
preference: run on each partition as it is; run a first half on each
partition and merge (aggregates, distinct, top-k); move the rows so that
those that belong together share a worker (joins, sorts, windows); and for a
node with no strategy here, one worker with every row, which is always
correct and shows up in ``DistributedPlan.fallbacks``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pandas.lazy import cost
from pandas.lazy.distributed.plan import (
    ONE_WORKER,
    ROW_POSITION,
    DistributedPlan,
    Exchange,
    Placement,
    Step,
)
from pandas.lazy.distributed.properties import (
    expression_needs,
    order_observed,
    plain_columns,
)
from pandas.lazy.distributed.split import split_node
from pandas.lazy.distributed.summary import summary_of
from pandas.lazy.expr import col
from pandas.lazy.expr_props import (
    is_order_transparent,
    is_row_wise,
)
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
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    from pandas.lazy.distributed.plan import (
        ExchangeKind,
        Role,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.plan import LogicalPlan

# Which input of a join may be sent whole to every worker: not one whose
# unmatched rows are in the result, because every worker would add them.
_RIGHT_CAN_BROADCAST = frozenset({"inner", "left", "semi", "anti", "cross"})
_LEFT_CAN_BROADCAST = frozenset({"inner", "right", "cross"})


def plan_distributed(plan: LogicalPlan) -> DistributedPlan:
    """Cut a logical plan (best an optimized one) into stages."""
    planner = _Planner(plan)
    root = planner.step(plan)
    result = None
    if root.placement.split:
        result = planner.move(root, "gather", why="result", ordered=True)
    return DistributedPlan(root, result)


class _Planner:
    def __init__(self, root: LogicalPlan) -> None:
        self._observed = order_observed(root)
        # a subplan with several consumers is planned, and run, once
        self._steps: dict[int, Step] = {}

    def step(self, node: LogicalPlan) -> Step:
        """The last step of ``node``."""
        step = self._steps.get(id(node))
        if step is None:
            step = self._steps[id(node)] = self._plan(node)
        return step

    def _plan(self, node: LogicalPlan) -> Step:
        if isinstance(node, (ParquetSource, CSVSource, DataFrameSource)):
            # a frame in memory is on the worker that holds it
            split = not isinstance(node, DataFrameSource)
            return self._whole(node, (), Placement(split))
        inputs = [self.step(child) for child in node.children()]
        if not any(step.placement.split for step in inputs):
            return self._whole(node, tuple(inputs), ONE_WORKER)
        strategy = _STRATEGIES.get(type(node))
        if strategy is None:
            return self._on_one(node, f"no strategy for {type(node).__name__}")
        return strategy(self, node)

    # -- building blocks ---------------------------------------------------

    def _whole(
        self,
        node: LogicalPlan,
        inputs: tuple[Step | Exchange, ...],
        placement: Placement,
        role: Role = "whole",
        ordered: bool | None = None,
    ) -> Step:
        if ordered is None:
            ordered = self._observed[id(node)]
        return Step(node, inputs, placement, role, node.estimate_row_count(), ordered)

    def move(
        self,
        step: Step,
        kind: ExchangeKind,
        keys: Iterable[str] = (),
        *,
        ordered: bool | None = None,
        why: str = "",
        descending: tuple[bool, ...] = (),
    ) -> Exchange:
        """Move ``step``'s output. ``ordered`` says whether its row order is
        seen downstream; None looks its node up."""
        if ordered is None:
            ordered = step.ordered
        return Exchange(step, kind, tuple(keys), ordered, why, descending)

    def _on_one(self, node: LogicalPlan, reason: str) -> Step:
        """``node`` on one worker, with every row of its inputs."""
        inputs = tuple(
            self.move(step, "gather") if step.placement.split else step
            for step in map(self.step, node.children())
        )
        step = self._whole(node, inputs, ONE_WORKER)
        return replace(step, fallback=reason)

    def _merged(
        self,
        node: Aggregate | Distinct | GroupByHead | TopK | Limit,
        keys: Iterable[str] = (),
    ) -> Step:
        """``node`` on each partition, then once more over those results:
        on one worker, or on every worker for the ``keys`` hashed to it."""
        ordered = self._observed[id(node.input)]
        source = self.step(node.input)
        placement = Placement(True, in_order=source.placement.in_order)
        partial = self._whole(node, (source,), placement, "partial", ordered)
        keys = tuple(keys)
        small = partial.rows is not None and partial.rows <= cost.MERGE_ON_ONE_MAX_ROWS
        if not keys or small:
            moved = self.move(partial, "gather")
            return self._whole(node, (moved,), ONE_WORKER, "merge")
        moved = self.move(partial, "hash", keys)
        return self._whole(node, (moved,), moved.placement, "merge")

    def _computed(
        self,
        node: Project | Filter | ResetIndex,
        exprs: tuple[Expr, ...],
        rename: Callable[[Placement], Placement],
        carries: tuple[str, ...] = (),
    ) -> Step:
        """``node``, one row out per row in, or fewer: on the partitions
        where they are, after whatever its expressions need."""
        needs = expression_needs(exprs)
        needs.carries.extend(carries)
        if needs.everything:
            names = ", ".join(dict.fromkeys(needs.everything))
            return self._on_one(node, f"{names} needs every row")
        source: Step | Exchange = self.step(node.input)
        assert isinstance(source, Step)
        placement = source.placement
        if needs.windows:
            shared = frozenset.intersection(*needs.windows)
            if not shared:
                return self._on_one(node, "windows without a common key")
            if needs.carries:
                return self._on_one(node, "windows beside functions of all rows")
            if needs.aggregates:
                return self._on_one(node, "windows beside whole-column aggregates")
            if not _placed_within(placement, shared):
                source = self.move(source, "hash", sorted(shared))
                placement = source.placement
        elif needs.carries or needs.aggregates:
            names = ", ".join(dict.fromkeys(needs.carries + needs.aggregates))
            if not isinstance(node, ResetIndex) and summary_of(node) is None:
                return self._on_one(node, f"no summary for {names}")
            in_order = needs.carries or not needs.aggregates_order_free
            if in_order and not placement.in_order:
                source = self._consecutive(source, f"for {names}")
                placement = source.placement
            source = self.move(source, "summary", why=names)
        return self._whole(node, (source,), rename(placement))

    def _consecutive(self, source: Step, why: str) -> Step:
        """``source``'s rows in runs of consecutive rows, for a function that
        reads the rows next to its own."""
        moved = self.move(source, "range", (ROW_POSITION,), ordered=True, why=why)
        names = source.node.resolve_schema().names
        same = Project(source.node, tuple(map(col, names)))
        return self._whole(same, (moved,), moved.placement, ordered=True)

    # -- strategies --------------------------------------------------------

    def _project(self, node: Project) -> Step:
        renames = plain_columns(node.exprs)
        return self._computed(
            node, node.exprs, lambda placement: _renamed(placement, renames)
        )

    def _filter(self, node: Filter) -> Step:
        return self._computed(node, (node.predicate,), lambda placement: placement)

    def _reset_index(self, node: ResetIndex) -> Step:
        # the index may be the row number, which counts the rows before
        carries = () if node.drop else ("row_index",)
        return self._computed(node, (), lambda placement: placement, carries)

    def _set_index(self, node: SetIndex) -> Step:
        source = self.step(node.input)
        return self._whole(node, (source,), source.placement)

    def _concat(self, node: Concat) -> Step:
        # a partition has a run of rows of each input, one after the other
        inputs = tuple(self.step(child) for child in node.inputs)
        return self._whole(node, inputs, Placement(True, in_order=False))

    def _aggregate(self, node: Aggregate) -> Step:
        keys = [column for column, _ in plain_columns(node.group_by)]
        if len(keys) < len(node.group_by):
            return self._on_one(node, "computed group keys")
        source = self.step(node.input)
        renames = plain_columns(node.group_by)
        if keys and _placed_within(source.placement, keys):
            # every group is on one worker already
            return self._whole(node, (source,), _renamed(source.placement, renames))
        # the first value of a group is not in the partition with the group's
        # first row when that one is missing there
        order_free = all(is_order_transparent(e._ir) for e in node.agg_exprs)
        if split_node(node) is not None and (source.placement.in_order or order_free):
            return self._merged(node, (name for _, name in renames))
        if not keys:
            return self._on_one(node, "an aggregate over all rows that does not merge")
        moved = self.move(source, "hash", keys, why="aggregates that do not merge")
        return self._whole(node, (moved,), _renamed(moved.placement, renames))

    def _distinct(self, node: Distinct) -> Step:
        keys = node.subset or tuple(node.input.resolve_schema().names)
        source = self.step(node.input)
        if _placed_within(source.placement, keys):
            return self._whole(node, (source,), source.placement)
        return self._merged(node, keys)

    def _group_by_head(self, node: GroupByHead) -> Step:
        keys = [column for column, _ in plain_columns(node.group_by)]
        if len(keys) < len(node.group_by):
            return self._on_one(node, "computed group keys")
        source = self.step(node.input)
        if _placed_within(source.placement, keys):
            return self._whole(node, (source,), source.placement)
        return self._merged(node, keys)

    def _top_k(self, node: TopK) -> Step:
        if not all(is_row_wise(expr._ir) for expr in node.by):
            return self._on_one(node, "sort keys that are not row-wise")
        return self._merged(node)

    def _limit(self, node: Limit) -> Step:
        # each partition's first ``offset + n`` rows (last ``n`` for a tail)
        # contain the ones the whole output needs
        return self._merged(node)

    def _sort(self, node: Sort) -> Step:
        if not all(is_row_wise(expr._ir) for expr in node.by):
            return self._on_one(node, "sort keys that are not row-wise")
        source = self.step(node.input)
        if source.rows is not None and source.rows <= cost.MERGE_ON_ONE_MAX_ROWS:
            return self._whole(node, (self.move(source, "gather"),), ONE_WORKER)
        named = plain_columns(node.by)
        if len(named) == len(node.by):
            keys = [column for column, _ in named]
        else:
            keys = [repr(expr) for expr in node.by]
        moved = self.move(source, "range", keys, descending=tuple(node.descending))
        return self._whole(node, (moved,), moved.placement)

    def _join(self, node: Join) -> Step:
        left, right = self.step(node.left), self.step(node.right)
        pairs = _key_pairs(node)
        if not pairs and node.how != "cross":
            return self._on_one(node, "a join without keys")

        # both inputs already placed by matching keys, or one of them placed
        # by some of the join keys: at most the other one has to move
        if _placed_alike(left.placement, right.placement, pairs):
            return self._joined(node, left, right, pairs)
        if keys := _matching_keys(left.placement, pairs):
            return self._joined(node, left, self.move(right, "hash", keys), pairs)
        flipped = [(theirs, ours) for ours, theirs in pairs]
        if keys := _matching_keys(right.placement, flipped):
            return self._joined(node, self.move(left, "hash", keys), right, pairs)

        # an input that is on one worker cannot be the one that stays
        candidates = []
        if node.how in _RIGHT_CAN_BROADCAST and left.placement.split:
            candidates.append(right)
        if node.how in _LEFT_CAN_BROADCAST and right.placement.split:
            candidates.append(left)
        candidates.sort(key=_size)
        if candidates and (
            not pairs or _size(candidates[0]) <= cost.BROADCAST_MAX_ROWS
        ):
            if candidates[0] is right:
                return self._joined(node, left, self.move(right, "broadcast"), pairs)
            return self._joined(node, self.move(left, "broadcast"), right, pairs)
        if not pairs:
            return self._on_one(node, "a cross join")
        return self._joined(
            node,
            self.move(left, "hash", (ours for ours, _ in pairs)),
            self.move(right, "hash", (theirs for _, theirs in pairs)),
            pairs,
        )

    def _joined(
        self,
        node: Join,
        left: Step | Exchange,
        right: Step | Exchange,
        pairs: list[tuple[str, str]],
    ) -> Step:
        return self._whole(
            node, (left, right), _join_placement(node, left, right, pairs)
        )

    def _asof_join(self, node: AsofJoin) -> Step:
        left, right = self.step(node.left), self.step(node.right)
        spec = node.spec
        if left.placement.split and _size(right) <= cost.BROADCAST_MAX_ROWS:
            # one row out per left row, in the left order
            moved = self.move(right, "broadcast")
            placement = Placement(True, in_order=left.placement.in_order)
            return self._whole(node, (left, moved), placement)
        if not spec.left_by:
            return self._on_one(node, "an as-of join of two large inputs without by")
        inputs = (
            self.move(left, "hash", spec.left_by),
            self.move(right, "hash", spec.right_by),
        )
        return self._whole(node, inputs, Placement(True, in_order=False))

    def _time_rolling(self, node: TimeRolling) -> Step:
        by = node.spec.by
        if not by:
            return self._on_one(node, "a time window without by")
        source: Step | Exchange = self.step(node.input)
        if not _placed_within(source.placement, by):
            assert isinstance(source, Step)
            source = self.move(source, "hash", by)
        # the by columns are in the output under their names
        kept = [(name, name) for name in by]
        return self._whole(node, (source,), _renamed(source.placement, kept))


_STRATEGIES: dict[type, Callable[..., Step]] = {
    Project: _Planner._project,
    Filter: _Planner._filter,
    Aggregate: _Planner._aggregate,
    Sort: _Planner._sort,
    Limit: _Planner._limit,
    Distinct: _Planner._distinct,
    GroupByHead: _Planner._group_by_head,
    TopK: _Planner._top_k,
    Join: _Planner._join,
    AsofJoin: _Planner._asof_join,
    TimeRolling: _Planner._time_rolling,
    SetIndex: _Planner._set_index,
    ResetIndex: _Planner._reset_index,
    Concat: _Planner._concat,
}


# ---------------------------------------------------------------------------
# Placements
# ---------------------------------------------------------------------------


def _size(step: Step) -> float:
    """Estimated rows; an unknown size counts as large."""
    return float("inf") if step.rows is None else step.rows


def _placed_within(placement: Placement, columns: Iterable[str]) -> bool:
    """True if rows with equal values in all of ``columns`` share a worker."""
    columns = set(columns)
    return bool(placement.keys) and all(entry & columns for entry in placement.keys)


def _renamed(placement: Placement, renames: list[tuple[str, str]]) -> Placement:
    """``placement`` of an output that has only the renamed input columns.
    Without one of its keys the rows are where they were, but no column says
    where."""
    keys = tuple(
        frozenset(name for column, name in renames if column in entry)
        for entry in placement.keys
    )
    return Placement(placement.split, keys if all(keys) else (), placement.in_order)


def _key_pairs(node: Join) -> list[tuple[str, str]]:
    if node.on is not None:
        return [(key, key) for key in node.on]
    return list(zip(node.left_on or (), node.right_on or (), strict=True))


def _placed_alike(
    left: Placement, right: Placement, pairs: list[tuple[str, str]]
) -> bool:
    """True if the rows of both inputs that match are on the same worker."""
    return (
        bool(left.keys)
        and len(left.keys) == len(right.keys)
        and all(
            any(a in left_entry and b in right_entry for a, b in pairs)
            for left_entry, right_entry in zip(left.keys, right.keys, strict=True)
        )
    )


def _matching_keys(placed: Placement, pairs: list[tuple[str, str]]) -> list[str]:
    """The other input's keys that put its rows where ``placed`` has the
    matching ones; empty when ``placed`` is not by keys of the join."""
    keys = []
    for entry in placed.keys:
        other = next((theirs for ours, theirs in pairs if ours in entry), None)
        if other is None:
            return []
        keys.append(other)
    return keys


def _join_placement(
    node: Join,
    left: Step | Exchange,
    right: Step | Exchange,
    pairs: list[tuple[str, str]],
) -> Placement:
    """Where a join leaves its rows, by the names of its output."""
    left_broadcast = isinstance(left, Exchange) and left.kind == "broadcast"
    right_broadcast = isinstance(right, Exchange) and right.kind == "broadcast"
    stays = right.placement if left_broadcast else left.placement
    # rows come in the left input's order (the right one's for how="right")
    ordered_by = right_broadcast if node.how != "right" else left_broadcast
    in_order = ordered_by and stays.in_order

    left_names, right_names = _output_names(node)
    # the columns that hold a row's key value: not those of an input whose
    # rows can be missing from a result row
    from_left = node.how in ("inner", "left", "semi", "anti", "cross")
    from_right = node.how in ("inner", "right", "cross")
    keys = []
    for i, entry in enumerate(stays.keys):
        names = set()
        ours = set() if left_broadcast else set(entry)
        theirs = set(entry) if left_broadcast else set()
        if not (left_broadcast or right_broadcast):
            theirs |= right.placement.keys[i]
        if node.how == "inner":
            ours |= {a for a, b in pairs if b in theirs}
            theirs |= {b for a, b in pairs if a in ours}
        if from_left:
            names |= {left_names[name] for name in ours if name in left_names}
        if from_right:
            names |= {right_names[name] for name in theirs if name in right_names}
        # the one column of an ``on`` key has the value of whichever input
        # has the row
        merged = set(node.on or ())
        if from_right:
            names |= theirs & merged
        elif node.how == "outer":
            names |= ours & theirs & merged
        keys.append(frozenset(names))
    return Placement(True, tuple(keys) if all(keys) else (), in_order)


def _output_names(node: Join) -> tuple[dict[str, str], dict[str, str]]:
    """Each input's columns to their names in the result."""
    left = node.left.resolve_schema().names
    if node.how in ("semi", "anti"):
        return {name: name for name in left}, {}
    right = node.right.resolve_schema().names
    merged = set(node.on or ())
    overlap = (set(left) & set(right)) - merged
    return (
        {n: n + node.suffix[0] if n in overlap else n for n in left},
        {
            n: n + node.suffix[1] if n in overlap else n
            for n in right
            if n not in merged
        },
    )
