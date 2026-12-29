"""
Rows that match one of several left joins, before what is made of them.

TPC-DS q78 groups the store sales of a year by item and customer, joins those of the
web and of the catalog to them, and keeps the groups that one of the two has::

    Filter(web > 0 OR catalog > 0)
      Join(left)
        Join(left)
          Aggregate(store sales)
          Aggregate(web sales)
        Aggregate(catalog sales)

A group without a match in either is dropped, so the store sales are first cut to the
items and customers that the web or catalog sales have, and those then to the ones that
are left of the store sales. Of 5 million groups 700 are made.

The filter need not say so of a single join (``InnerForLeft`` takes care of that).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.constant_folding import folded
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.optimize.left_joins import fails_if_missing
from pandas.lazy.optimize.predicates import all_of
from pandas.lazy.optimize.projection_pruning import ProjectionPruning
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    build_project_lineage,
    collect_columns,
    reads_no_star,
    replace_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Distinct,
    Filter,
    Join,
    Project,
    with_fields,
)
from pandas.lazy.walk import (
    each_node,
    reader_counts,
)

if TYPE_CHECKING:
    from collections import Counter

    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan

# Rows that make it worth looking their keys up in the other tables first
_CUT_MIN_ROWS = 100_000
# The most of them that are expected to match
_MOST_MATCHED = 0.05


class MatchedFirst(PlanVisitor):
    """Cut the tables of several left joins to the keys that a filter above asks for."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        left_joins = [
            node
            for node in each_node(plan)
            if isinstance(node, Join) and node.how == "left"
        ]
        if len(left_joins) < 2:
            return plan
        self._readers = reader_counts(plan)
        return super().optimize(plan)

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        return _cut(plan, self._readers) or self.over_visited(plan)


@dataclass
class _Rows:
    """The rows that a table is made of: those of ``node``, reached through ``above``
    (the nodes over it, the topmost first), where its keys are the columns ``keys``.
    Rows that fail one of ``filters`` are in none of the table's rows."""

    node: LogicalPlan
    keys: dict[str, str]
    above: list[LogicalPlan]
    filters: list[IRNode]

    def those_of(self, others: LogicalPlan, names: list[str]) -> LogicalPlan:
        """The rows whose keys are among those of ``others``, in columns ``names``."""
        on = tuple(self.keys.values())
        return Join(
            self.node,
            others,
            left_on=on,
            right_on=tuple(names),
            how="semi",
            may_keep_more=True,
        )

    def keys_alone(self) -> LogicalPlan:
        """The keys, as columns with the names that they have in the result."""
        rows = self.node
        if self.filters:
            rows = Filter(rows, all_of(self.filters))
        exprs = (Expr(Alias(FieldRef(c), name)) for name, c in self.keys.items())
        return ProjectionPruning().optimize(Project(rows, tuple(exprs)))

    def rebuilt(self, node: LogicalPlan) -> LogicalPlan:
        """The table made of ``node`` instead."""
        for parent in reversed(self.above):
            node = with_fields(
                parent, **{"left" if isinstance(parent, Join) else "input": node}
            )
        return node


def _cut(plan: Filter, readers: Counter[int]) -> LogicalPlan | None:
    """``plan`` with fewer rows below its left joins, if it asks for a match in one of
    several and few rows are expected to have one."""
    joins: list[Join] = []
    node = plan.input
    while isinstance(node, Join) and node.how == "left" and readers[id(node)] == 1:
        joins.append(node)
        node = node.left
    if not joins or not is_row_wise(plan.predicate._ir):
        return None
    asked = _asked(plan, joins)
    if len(asked) < 2 or readers[id(node)] != 1:
        return None
    # the keys that all of these joins have, by their name in the first table
    pairs = [_keys_in_first(joins, i) for i in asked]
    keys = [k for k in pairs[0] if all(k in others for others in pairs[1:])]
    first = _rows_of(node, {k: k for k in keys}, readers)
    if first is None:
        return None
    others = [
        _rows_of(joins[i].right, {k: known[k] for k in first.keys}, readers)
        for i, known in zip(asked, pairs, strict=True)
    ]
    found = [rows for rows in others if rows is not None]
    if len(found) < len(others):
        return None
    names = [k for k in first.keys if all(k in rows.keys for rows in found)]
    if not names:
        return None
    for rows in (first, *found):
        rows.keys = {k: rows.keys[k] for k in names}
    if not _worth_it(first, found) or not _same_types(found):
        return None
    matched = first.those_of(Concat(tuple(r.keys_alone() for r in found)), names)
    left = first.rebuilt(matched)
    exprs = (Expr(Alias(FieldRef(first.keys[k]), k)) for k in names)
    wanted = Project(matched, tuple(exprs))
    cut = dict(zip(asked, found, strict=True))
    for i in reversed(range(len(joins))):
        right = joins[i].right
        if i in cut:
            right = cut[i].rebuilt(cut[i].those_of(wanted, names))
        left = with_fields(joins[i], left=left, right=right)
    return Filter(left, plan.predicate)


def _asked(plan: Filter, joins: list[Join]) -> list[int]:
    """The joins of which a row needs a match in at least one to pass the filter."""
    # the columns that each join adds, by their name above all of them
    names = {name: name for name in plan.input.resolve_schema().names}
    added: list[dict[str, str]] = []
    for join in joins:
        origin = build_join_column_mapping(join)
        added.append(
            {top: name for top, name in names.items() if name in origin.right_columns}
        )
        names = {
            top: origin.left_columns[name]
            for top, name in names.items()
            if name in origin.left_columns
        }
    best: list[int] = []
    for part in split_conjuncts(plan.predicate._ir):
        read: set[str] = set()
        collect_columns(part, read)
        asked = [i for i, columns in enumerate(added) if read & columns.keys()]
        filled = {top: name for i in asked for top, name in added[i].items()}
        if fails_if_missing(part, filled) and (not best or len(asked) < len(best)):
            best = asked
    return best


def _keys_in_first(joins: list[Join], i: int) -> dict[str, str]:
    """The keys of ``joins[i]`` that are columns of the first table, by their name
    there, and those of its right side."""
    out = {}
    for name, other in joins[i].key_pairs():
        below: str | None = name
        for join in joins[i + 1 :]:
            if below is not None:
                below = build_join_column_mapping(join).left_columns.get(below)
        if below is not None:
            out[below] = other
    return out


def _rows_of(
    plan: LogicalPlan, keys: dict[str, str], readers: Counter[int]
) -> _Rows | None:
    """The rows furthest down in ``plan`` that still have some of its ``keys``: all
    nodes above keep or drop them by that key as a whole."""
    exprs: dict[str, IRNode] = {k: FieldRef(name) for k, name in keys.items()}
    filters: list[IRNode] = []
    above: list[LogicalPlan] = []
    found = None
    while True:
        plain = {k: e.name for k, e in exprs.items() if isinstance(e, FieldRef)}
        if plain:
            found = _Rows(plan, plain, list(above), list(filters))
        if not exprs or readers[id(plan)] != 1:
            return found
        by: dict[str, IRNode] | None = None  # (the same names below)
        if isinstance(plan, Filter):
            if not is_row_wise(plan.predicate._ir):
                return found
            filters.append(plan.predicate._ir)
        elif isinstance(plan, Project):
            if not (reads_no_star(plan.exprs) and _all_row_wise(plan.exprs)):
                return found
            by = build_project_lineage(plan)
        elif isinstance(plan, Aggregate):
            if not (plan.group_by and _all_row_wise(plan.group_by)):
                return found
            by = build_project_lineage(Project(plan.input, plan.group_by))
        elif isinstance(plan, Distinct):
            if plan.subset is not None:
                by = {name: FieldRef(name) for name in plan.subset}
        elif isinstance(plan, Join) and plan.how in ("left", "semi", "anti"):
            origin = build_join_column_mapping(plan).left_columns
            by = {name: FieldRef(there) for name, there in origin.items()}
        else:
            return found
        if by is not None:
            exprs = _read_from(exprs, by)
            kept = _read_from(dict(enumerate(filters)), by)
            filters = list(kept.values())
        exprs = {k: _of_present(e, filters) for k, e in exprs.items()}
        above.append(plan)
        plan = plan.left if isinstance(plan, Join) else plan.input


def _all_row_wise(exprs: tuple[Expr, ...]) -> bool:
    return all(is_row_wise(e._ir) for e in exprs)


def _read_from[Key](
    exprs: dict[Key, IRNode], by: dict[str, IRNode]
) -> dict[Key, IRNode]:
    """``exprs`` with what ``by`` has for their columns; without those that read others,
    or none."""
    out = {}
    for key, expr in exprs.items():
        read: set[str] = set()
        collect_columns(expr, read)
        if read and read <= by.keys():
            out[key] = replace_columns(expr, by)
    return out


def _of_present(node: IRNode, filters: list[IRNode]) -> IRNode:
    """A key without what SQL adds to one that may be missing, ``CASE WHEN NOT x IS NULL
    THEN coalesce(x, 0) END``: ``x`` in the rows that pass ``filters``."""
    present = {repr(folded(test)._ir) for test in filters}
    if isinstance(node, Call) and node.function == "case_when":
        cases, otherwise = node.kwargs.get("cases", ()), node.kwargs.get("otherwise")
        if len(cases) != 1 or not (
            isinstance(otherwise, Literal) and otherwise.value is None
        ):
            return node
        ((test, value),) = cases
        test = folded(test)._ir
        if not (isinstance(test, Literal) and test.value is True):
            column = _of_present(value, [test])
            return node if column is value else column
        node = value
    if isinstance(node, Call) and node.function == "fill_null":
        column = node.args[0]
        if repr(Call("is_not_null", (column,))) in present:
            return column
    return node


def _same_types(tables: list[_Rows]) -> bool:
    """Whether each key has one type in all tables, so that a union keeps it."""
    schemas = [rows.node.resolve_schema() for rows in tables]
    for k in tables[0].keys:
        types = [
            schema[rows.keys[k]].as_nullable()
            for rows, schema in zip(tables, schemas, strict=True)
        ]
        if types[0].categorical or any(dtype != types[0] for dtype in types[1:]):
            return False
    return True


def _worth_it(first: _Rows, others: list[_Rows]) -> bool:
    """Whether few rows of ``first`` are expected to have a key of ``others``."""
    rows = rows_of_joins(first.node)
    if rows is None or rows < _CUT_MIN_ROWS:
        return False
    different = 1.0
    for name in first.keys.values():
        stats = first.node.column_statistics(name)
        if stats is None or not stats.ndv:
            return False
        different *= stats.ndv
    held = 0.0
    for table in others:
        there = rows_of_joins(table.node)
        if there is None:
            return False
        held += there
    return held <= _MOST_MATCHED * different
