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

from dataclasses import (
    fields,
    replace,
)
import io
import pickle
from typing import TYPE_CHECKING

from pandas.lazy import cost
from pandas.lazy.distributed.csv_files import with_csv_pieces
from pandas.lazy.distributed.kept import KeptSource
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
from pandas.lazy.distributed.sizes import Sizes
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
        Mapping,
    )

    from pandas.lazy.distributed.csv_files import NullColumns
    from pandas.lazy.distributed.plan import (
        ExchangeKind,
        Role,
        Stage,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.plan import LogicalPlan

# Which input of a join may be sent whole to every worker: not one whose
# unmatched rows are in the result, because every worker would add them.
_RIGHT_CAN_BROADCAST = frozenset({"inner", "left", "semi", "anti", "cross"})
_LEFT_CAN_BROADCAST = frozenset({"inner", "right", "cross"})


def plan_distributed(
    plan: LogicalPlan,
    rows: Mapping[int, int] | None = None,
    *,
    ordered: bool = True,
    strict: bool = False,
    null_columns: NullColumns | None = None,
) -> DistributedPlan:
    """Cut a logical plan (best an optimized one) into stages.

    ``rows`` has the numbers of rows that are known, by the id of the node.
    ``ordered`` and ``strict`` are ``order="stable"`` and ``strict`` of
    ``collect``. ``null_columns`` has the columns of CSV files, by path, that
    raised ``ColumnHasNulls``.
    """
    nodes = with_csv_pieces(plan, null_columns or {})
    rows = {id(nodes[node]): n for node, n in (rows or {}).items() if node in nodes}
    return Planner(nodes[id(plan)], rows, ordered=ordered, strict=strict).plan()


class Planner:
    """Plans a query, and again with what is known once stages have run.

    Started stages stay as they are. The rest is planned as if it were new,
    from where the rows of those stages are and how many they turned out to
    be.
    """

    def __init__(
        self,
        root: LogicalPlan,
        rows: Mapping[int, int] | None = None,
        n_partitions: int | None = None,
        *,
        ordered: bool = True,
        strict: bool = False,
    ) -> None:
        self._root = root
        self._ordered = ordered
        self._strict = strict
        self._n = n_partitions
        self._given = dict(rows or {})
        self._observed = order_observed(root, ordered)
        # scans that read the same rows, by the id of each to all of them
        self._alike = _equal_scans(root)
        for scans in self._alike.values():
            seen = any(self._observed[id(scan)] for scan in scans)
            self._observed[id(scans[0])] = seen
        # a subplan with several consumers is planned, and run, once
        self._steps: dict[int, Step] = {}
        # by node, the first half of those computed in two
        self._partials: dict[int, Step] = {}
        # by the step whose rows they put in order
        self._ordering: dict[Step, Step] = {}
        # of started stages: the last steps with their numbers, all steps
        self._started: dict[Step, int] = {}
        self._kept: set[Step] = set()
        # of finished stages, by the last step
        self._rows: dict[Step, int] = {}
        self._sizes = Sizes(self._given)
        # steps whose size decides whether another input has to move
        self._apart: set[Step] = set()

    def again(self, n_partitions: int) -> Planner:
        """A planner of the same query that has not started."""
        return Planner(
            self._root,
            self._given,
            n_partitions,
            ordered=self._ordered,
            strict=self._strict,
        )

    def plan(self) -> DistributedPlan:
        root = self.step(self._root)
        result = None
        if root.placement.split:
            result = self.move(root, "gather", why="result", ordered=self._ordered)
        apart = frozenset(self._apart)
        return DistributedPlan(
            root, result, dict(self._started), apart, self, self._strict
        )

    def start(self, stage: Stage) -> None:
        """Keep ``stage`` in the plans from now on."""
        self._started[stage.root] = stage.number
        others = {read.root for read in stage.reads}

        def keep(step: Step) -> None:
            self._kept.add(step)
            for item in step.inputs:
                if isinstance(item, Step) and item not in others:
                    keep(item)

        keep(stage.root)

    def finish(self, stage: Stage, rows: int) -> None:
        """Take note of the rows ``stage`` returned, for the next ``plan``."""
        self._rows[stage.root] = rows
        known = dict(self._given)
        for step, n in self._rows.items():
            if step.role == "partial":
                # the second half returns no more than that
                estimate = self._sizes.rows(step.node)
                n = n if estimate is None else min(n, estimate)
                known.setdefault(id(step.node), n)
            else:
                for node in self._alike.get(id(step.node), [step.node]):
                    known[id(node)] = n
        self._sizes = Sizes(known)
        kept = self._kept
        self._steps = {i: step for i, step in self._steps.items() if step in kept}
        self._partials = {i: s for i, s in self._partials.items() if s in kept}
        self._ordering = {i: s for i, s in self._ordering.items() if s in kept}
        self._apart &= kept

    def step(self, node: LogicalPlan) -> Step:
        """The last step of ``node``."""
        if (scans := self._alike.get(id(node))) is not None:
            node = scans[0]
        step = self._steps.get(id(node))
        if step is None:
            step = self._steps[id(node)] = self._plan(node)
        return step

    def _size(self, step: Step) -> float:
        """The rows of ``step``; an unknown size counts as large."""
        rows = self._rows.get(step, step.rows)
        return float("inf") if rows is None else rows

    def _plan(self, node: LogicalPlan) -> Step:
        if isinstance(node, (ParquetSource, CSVSource, DataFrameSource)):
            # a frame in memory is on the worker that holds it, and the first
            # rows of a file are not known to be in one part of it
            split = not isinstance(node, DataFrameSource) and not (
                isinstance(node, CSVSource) and node.n_rows is not None
            )
            return self._whole(node, (), Placement(split))
        if isinstance(node, KeptSource):
            return self._whole(node, (), node.kept.placement)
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
        return Step(node, inputs, placement, role, self._sizes.rows(node), ordered)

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
        partial = self._partials.get(id(node))
        if partial is None:
            partial = self._whole(node, (source,), placement, "partial", ordered)
            self._partials[id(node)] = partial
        keys = tuple(keys)
        small = self._size(partial) <= cost.MERGE_ON_ONE_MAX_ROWS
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
        if source not in self._ordering:
            moved = self.move(source, "range", (ROW_POSITION,), ordered=True, why=why)
            names = source.node.resolve_schema().names
            same = Project(source.node, tuple(map(col, names)))
            step = self._whole(same, (moved,), moved.placement, ordered=True)
            self._ordering[source] = step
        return self._ordering[source]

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
        if self._size(source) <= cost.MERGE_ON_ONE_MAX_ROWS:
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
            if node.how in _LEFT_CAN_BROADCAST and self._stays(right, left):
                return self._joined(node, self.move(left, "broadcast"), right, pairs)
            return self._joined(node, left, self.move(right, "hash", keys), pairs)
        flipped = [(theirs, ours) for ours, theirs in pairs]
        if keys := _matching_keys(right.placement, flipped):
            if node.how in _RIGHT_CAN_BROADCAST and self._stays(left, right):
                return self._joined(node, left, self.move(right, "broadcast"), pairs)
            return self._joined(node, self.move(left, "hash", keys), right, pairs)

        # an input that is on one worker cannot be the one that stays
        candidates = []
        if node.how in _RIGHT_CAN_BROADCAST and left.placement.split:
            candidates.append(right)
        if node.how in _LEFT_CAN_BROADCAST and right.placement.split:
            candidates.append(left)
        candidates.sort(key=self._size)
        if candidates and (
            not pairs
            or self._broadcasts(
                candidates[0], left if candidates[0] is right else right
            )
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

    def _stays(self, step: Step, placed: Step) -> bool:
        """Whether the rows of ``step`` stay where they are, and those of
        ``placed`` go to every partition, although moving only the rows of
        ``step`` would do.

        When the size of ``placed`` is an estimate, it is made to be known
        before ``step`` moves (``run.py`` waits for it)."""
        if self._n is None or not step.placement.split:
            return False
        rows = self._size(placed)
        if placed not in self._rows and rows <= self._size(step):
            self._apart.add(placed)
        most = cost.BROADCAST_MAX_ROWS * cost.BROADCAST_MAX_FACTOR
        return rows <= most and rows * self._n <= self._size(step)

    def _broadcasts(self, small: Step, other: Step) -> bool:
        """Whether to send ``small`` to every partition, so that the rows of
        ``other`` can stay where they are."""
        rows = self._size(small)
        if rows <= cost.BROADCAST_MAX_ROWS:
            return True
        return (
            self._n is not None
            and rows <= cost.BROADCAST_MAX_ROWS * cost.BROADCAST_MAX_FACTOR
            and rows * self._n <= self._size(other)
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
        if left.placement.split and self._size(right) <= cost.BROADCAST_MAX_ROWS:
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


def _equal_scans(root: LogicalPlan) -> dict[int, list[LogicalPlan]]:
    """For each file scan that ``root`` has several times, by ``id``, all of
    them. What they return is stored, and moved, once."""
    scans: dict[bytes, list[LogicalPlan]] = {}
    done: set[int] = set()

    def visit(node: LogicalPlan) -> None:
        if id(node) in done:
            return
        done.add(id(node))
        if isinstance(node, (ParquetSource, CSVSource)):
            # not ``==``, which takes 1 and True as equal. Scans that are
            # equal and pickle differently are read twice, as written.
            written = [
                (field.name, getattr(node, field.name))
                for field in fields(node)
                if not field.name.startswith("_")
            ]
            file = io.BytesIO()
            pickler = pickle.Pickler(file)
            # the same bytes whether or not equal parts are one object
            pickler.fast = True
            try:
                pickler.dump((type(node), written))
            except (pickle.PicklingError, TypeError, AttributeError):
                return
            scans.setdefault(file.getvalue(), []).append(node)
        for child in node.children():
            visit(child)

    visit(root)
    return {id(scan): same for same in scans.values() if len(same) > 1 for scan in same}


_STRATEGIES: dict[type, Callable[..., Step]] = {
    Project: Planner._project,
    Filter: Planner._filter,
    Aggregate: Planner._aggregate,
    Sort: Planner._sort,
    Limit: Planner._limit,
    Distinct: Planner._distinct,
    GroupByHead: Planner._group_by_head,
    TopK: Planner._top_k,
    Join: Planner._join,
    AsofJoin: Planner._asof_join,
    TimeRolling: Planner._time_rolling,
    SetIndex: Planner._set_index,
    ResetIndex: Planner._reset_index,
    Concat: Planner._concat,
}


# ---------------------------------------------------------------------------
# Placements
# ---------------------------------------------------------------------------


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
