"""
The keys of a join applied to a file before its rows move.

The workers that scan a file send its rows to others when a join or a group-by
needs them there. Many of those rows are dropped later, by a join whose other
input has few of the keys. In TPC-H q9 all of ``lineitem`` moves for the join to
``partsupp``, and only one part in 18 is green::

    Join(on part)                        Join(on part)
      Join(on part, supplier)              Join(on part, supplier)
        lineitem                             Semi join(on part)
        partsupp                               lineitem
      green parts                              green parts
                                             Semi join(on part)
                                               partsupp
                                               green parts
                                           green parts

The parts are read once and sent to every worker. In one process there is no need
for this: the engine gives the keys of finished joins to the scans itself, also where
a stage has both.

How many groups pass a filter on their aggregates is not known before they are made. In
TPC-H q18 they are 1 order in 24,000, and without them all orders move to meet their
customers. The join of such a table is *optional*: the scan waits for the table, and the
planner leaves the join out when the table turns out to have many rows.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from pandas.lazy import cost
from pandas.lazy.distributed.properties import plain_columns
from pandas.lazy.distributed.sizes import Sizes
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.optimize.utils import build_join_column_mapping
from pandas.lazy.plan import (
    Aggregate,
    CSVSource,
    Filter,
    Join,
    ParquetSource,
    Project,
    with_inputs,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.expr import Expr
    from pandas.lazy.plan import LogicalPlan

# A table sent to every worker for its keys has at most this share of the rows of the
# file, and what it needs to be computed reads files of at most the second share: the
# scan waits for it.
_KEYS_MOST = 0.1
_READS_MOST = 0.5
# and by the estimate it leaves at most this share of them
_KEPT_MOST = 0.35


def with_keys_first(
    root: LogicalPlan,
) -> tuple[dict[int, LogicalPlan], list[LogicalPlan]]:
    """By ``id``, what each node of ``root`` becomes with semi joins at the scans of
    large files, and the joins that are optional. Nodes without one below them stay the
    same."""
    found = _Finder(root).found
    new: dict[int, LogicalPlan] = {}
    optional: list[LogicalPlan] = []

    def visit(node: LogicalPlan) -> LogicalPlan:
        if id(node) not in new:
            made = with_inputs(node, visit)
            for keys in found.get(id(node), []):
                table = visit(keys.table)
                made = Join(
                    made,
                    table,
                    left_on=keys.columns,
                    right_on=keys.of_table,
                    how="semi",
                )
                if keys.optional:
                    optional.append(made)
            new[id(node)] = made
        return new[id(node)]

    visit(root)
    return new, optional


@dataclass(frozen=True)
class _Keys:
    """Rows of a file are only needed if their ``columns`` are in those ``of_table``
    of ``table``, the other input of a join above."""

    table: LogicalPlan
    columns: tuple[str, ...]
    of_table: tuple[str, ...]
    optional: bool = False


class _Finder:
    """What to apply to each file, by the ``id`` of its scan.

    No two wait for each other: a file in one input of a join waits for the other
    input, and never the other way round as well.
    """

    def __init__(self, root: LogicalPlan) -> None:
        self.found: dict[int, list[_Keys]] = {}
        self._sizes = Sizes({})
        joins = [node for node in each_node(root) if isinstance(node, Join)]
        self._readers = reader_counts(root) if joins else Counter()
        for join in joins:
            if pairs := join.key_pairs():
                self._look_at(join, *zip(*pairs, strict=True))

    def _look_at(
        self, join: Join, ours: tuple[str, ...], theirs: tuple[str, ...]
    ) -> None:
        # the rows of an input without a match must not be in the result
        if join.how in ("inner", "left", "semi", "anti") and self._add(
            join.right, theirs, join.left, ours
        ):
            return
        if join.how in ("inner", "right", "semi"):
            self._add(join.left, ours, join.right, theirs)

    def _add(
        self,
        large: LogicalPlan,
        columns: tuple[str, ...],
        table: LogicalPlan,
        of_table: tuple[str, ...],
    ) -> bool:
        """Note the files of ``large`` that the keys of ``table`` are applied to."""
        if self._add_optional(large, columns, table, of_table):
            return True
        size = self._sizes.of(table)
        if (
            size is None
            or size.kept > _KEPT_MOST
            or size.rows > cost.BROADCAST_MAX_ROWS * cost.BROADCAST_MAX_FACTOR
        ):
            return False
        reads = [
            self._rows(node)
            for node in each_node(table)
            if isinstance(node, (ParquetSource, CSVSource))
        ]
        added = False
        # one of more rows is not sent to every worker for the join itself
        moves = size.rows > cost.BROADCAST_MAX_ROWS
        for scan, names in self._files(large, columns, moves):
            rows = self._rows(scan)
            if (
                rows >= cost.KEYS_FIRST_MIN_ROWS
                and size.rows <= rows * _KEYS_MOST
                and max(reads, default=0) <= rows * _READS_MOST
                and _same_types(scan, names, table, of_table)
            ):
                new = _Keys(table, names, of_table)
                self.found.setdefault(id(scan), []).append(new)
                added = True
        return added

    def _add_optional(
        self,
        large: LogicalPlan,
        columns: tuple[str, ...],
        table: LogicalPlan,
        of_table: tuple[str, ...],
    ) -> bool:
        """The same for the groups of a file that pass a filter on their aggregates."""
        source = _source_of_chosen_groups(table)
        if source is None:
            return False
        added = False
        for scan, names in self._files(large, columns, False):
            if (
                self._rows(scan) >= cost.KEYS_FIRST_MIN_ROWS
                # (rows of one file are read, and can be moved, once for both)
                and scan.path != source.path
                and _same_types(scan, names, table, of_table)
            ):
                new = _Keys(table, names, of_table, optional=True)
                self.found.setdefault(id(scan), []).append(new)
                added = True
        return added

    def _rows(self, node: LogicalPlan) -> float:
        """The rows of ``node`` by the estimate, those of a file as it is stored."""
        size = self._sizes.of(node)
        if size is None:
            return math.inf
        file = isinstance(node, (ParquetSource, CSVSource))
        return size.unfiltered if file else size.rows

    def _files(
        self, node: LogicalPlan, columns: tuple[str, ...], moves: bool
    ) -> Iterator[tuple[ParquetSource | CSVSource, tuple[str, ...]]]:
        """The scans below ``node`` whose rows move before they get there, and which
        may lose those with other keys than ``node`` needs, with the names of its
        ``columns`` there."""
        if self._readers[id(node)] > 1:
            return  # others need the rows
        if isinstance(node, (ParquetSource, CSVSource)):
            # (the first rows of a file are not the first with these keys)
            first = node.limit if isinstance(node, ParquetSource) else node.n_rows
            if moves and first is None:
                yield node, columns
        elif isinstance(node, Filter):
            if is_row_wise(node.predicate._ir):
                yield from self._files(node.input, columns, moves)
        elif isinstance(node, Project):
            if all(is_row_wise(expr._ir) for expr in node.exprs):
                yield from self._through(node.input, node.exprs, columns, moves)
        elif isinstance(node, Aggregate):
            # whole groups are left out
            yield from self._through(node.input, node.group_by, columns, True)
        elif isinstance(node, Join):
            yield from self._through_join(node, columns, moves)

    def _through(
        self,
        node: LogicalPlan,
        exprs: tuple[Expr, ...],
        columns: tuple[str, ...],
        moves: bool,
    ) -> Iterator[tuple[ParquetSource | CSVSource, tuple[str, ...]]]:
        names = {name: column for column, name in plain_columns(exprs)}
        if names.keys() >= set(columns):
            yield from self._files(node, tuple(names[c] for c in columns), moves)

    def _through_join(
        self, join: Join, columns: tuple[str, ...], moves: bool
    ) -> Iterator[tuple[ParquetSource | CSVSource, tuple[str, ...]]]:
        origins = build_join_column_mapping(join)
        left, right = dict(origins.left_columns), dict(origins.right_columns)
        if join.how in ("inner", "semi"):
            # the keys are equal in both inputs
            others = dict(join.key_pairs())
            back = {theirs: ours for ours, theirs in others.items()}
            from_left = {n: others[c] for n, c in left.items() if c in others}
            from_right = {n: back[c] for n, c in right.items() if c in back}
            left, right = left | from_right, right | from_left
        smaller = min(self._rows(join.left), self._rows(join.right))
        moves = moves or smaller > cost.BROADCAST_MAX_ROWS
        for node, names, sides in (
            (join.left, left, ("inner", "left", "semi", "anti", "cross")),
            (join.right, right, ("inner", "right", "semi", "cross")),
        ):
            if join.how in sides and names.keys() >= set(columns):
                yield from self._files(node, tuple(names[c] for c in columns), moves)


def _same_types(
    scan: LogicalPlan,
    columns: tuple[str, ...],
    table: LogicalPlan,
    of_table: tuple[str, ...],
) -> bool:
    ours, theirs = scan.resolve_schema(), table.resolve_schema()
    return all(
        ours[a].to_pandas_dtype() == theirs[b].to_pandas_dtype()
        for a, b in zip(columns, of_table, strict=True)
    )


def _source_of_chosen_groups(node: LogicalPlan) -> ParquetSource | CSVSource | None:
    """The file whose groups ``node`` is, if a filter on them may leave only a few."""
    filtered = False
    while isinstance(node, (Project, Filter)):
        filtered = filtered or isinstance(node, Filter)
        node = node.input
    if not filtered or not isinstance(node, Aggregate):
        return None
    node = node.input
    while isinstance(node, (Project, Filter)):
        node = node.input
    return node if isinstance(node, (ParquetSource, CSVSource)) else None
