"""
The first rows of each group, before the sort that numbers them.

``ROW_NUMBER() OVER (PARTITION BY p ORDER BY o) <= k`` is a sort by ``p, o``, a row
number and a filter, and so is ``RANK()``. Most rows can be dropped before the sort: a
row with ``k`` smaller ``o`` in its ``p`` has a higher number whatever follows, and no
row that is left gets another one (TPC-DS q67 sorts 1,100 rows of 570,000). The filter
``may_be_first`` put there may keep more, as the one above the sort stays. Above
``col(o).rank().over(p)``, which has no sort, it saves ranking all rows.
"""

from __future__ import annotations

import dataclasses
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
    IRNode,
    Literal,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import (
    build_project_lineage,
    rewrite_predicate_through_project,
)
from pandas.lazy.plan import (
    Filter,
    Project,
    Sort,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

# More first rows than this for each group are not looked for.
_MOST_ROWS = 10_000


@dataclasses.dataclass(frozen=True)
class _Window:
    """A row number or rank of the rows by ``partition``: of the value ``of``, or in
    the order of the rows (None). Rows with the same ``ties`` have the number of the
    first of them."""

    partition: frozenset[str]
    of: str | None = None
    descending: bool = False
    ties: frozenset[str] = frozenset()


class FirstRows(PlanVisitor):
    """Drop the rows that a filter on a row number or rank drops before the sort."""

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        visited = super().visit_filter(plan)
        if not isinstance(visited, Filter):
            return visited
        projects: list[Project] = []
        below = visited.input
        while isinstance(below, Project):
            projects.append(below)
            below = below.input
        for part in split_conjuncts(visited.predicate._ir):
            bound = _bound(part)
            if bound is None:
                continue
            name, k = bound
            limited = _limited(below, projects, name, k)
            if limited is not None:
                for project in reversed(projects):
                    limited = Project(limited, project.exprs)
                return Filter(limited, visited.predicate)
        return visited


def _bound(part: IRNode) -> tuple[str, int] | None:
    """``(x, k)`` if ``part`` is true for no whole number ``x`` above ``k``."""
    if not (isinstance(part, Call) and len(part.args) == 2):
        return None
    column, limit = part.args
    if not (isinstance(column, FieldRef) and isinstance(limit, Literal)):
        return None
    value = limit.value
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    k = {"less": value - 1, "less_equal": value, "equal": value}.get(part.function)
    return None if k is None or not 1 <= k <= _MOST_ROWS else (column.name, k)


def _limited(
    source: LogicalPlan, projects: list[Project], name: str, k: int
) -> LogicalPlan | None:
    """``source``, below ``projects``, without rows for which their column ``name``, a
    row number or rank, is above ``k``; None if it is none."""
    # Column of the projection looked at -> the column of ``source`` it is, or the
    # window. Any other function of several rows would miss the dropped ones.
    plain: dict[str, str] = {n: n for n in source.resolve_schema().names}
    windows: dict[str, _Window] = {}
    for project in reversed(projects):
        now, found = {}, {}
        for expr in project.exprs:
            ir = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            out = extract_output_name(expr)
            if isinstance(ir, FieldRef):
                if ir.name in plain:
                    now[out] = plain[ir.name]
                if ir.name in windows:
                    found[out] = windows[ir.name]
            elif not is_row_wise(ir):
                window = _window(ir, plain, windows)
                if window is None:
                    return None
                found[out] = window
        plain, windows = now, found
    wanted = windows.get(name)
    if wanted is None or any(
        dataclasses.replace(w, ties=wanted.ties) != wanted for w in windows.values()
    ):
        return None
    if wanted.of is not None:
        test = _test(source, wanted.of, wanted, k, wanted.descending, False)
        return None if test is None else Filter(source, test)
    if not isinstance(source, Sort):
        return None
    ties = [w.ties for w in windows.values() if w.ties]
    test = _test_of_sort(source, wanted, ties, k)
    if test is None:
        return None
    return dataclasses.replace(source, input=Filter(source.input, test))


def _window(
    ir: IRNode, plain: dict[str, str], windows: dict[str, _Window]
) -> _Window | None:
    """The row number or rank that ``ir`` is, over plain columns; None for any other
    window."""
    if not (isinstance(ir, Call) and ir.function == "window"):
        return None
    inner, partition = ir.args[0], ir.kwargs.get("partition_by", ())
    if (
        set(ir.kwargs) - {"partition_by"}
        or not isinstance(inner, Call)
        or not partition
    ):
        return None
    keys = set()
    for key in partition:
        if not (isinstance(key, FieldRef) and key.name in plain):
            return None
        keys.add(plain[key.name])
    arg = inner.args[0] if inner.args else None
    if inner.function == "row_number":
        return _Window(frozenset(keys))
    if not isinstance(arg, FieldRef):
        return None
    if inner.function == "min":
        # RANK(): the smallest row number of the rows that tie
        number = windows.get(arg.name)
        if number is not None and number.of is None and number.partition <= keys:
            return dataclasses.replace(number, ties=frozenset(keys))
        return None
    if inner.function == "rank" and arg.name in plain:
        # (each of these is above k for a value with k smaller ones)
        if inner.kwargs.get("method", "min") in ("min", "max", "average"):
            descending = not inner.kwargs.get("ascending", True)
            return _Window(frozenset(keys), plain[arg.name], descending)
    return None


def _test_of_sort(
    plan: Sort, window: _Window, ties: list[frozenset[str]], k: int
) -> Expr | None:
    """The filter below ``plan``, which puts the rows of each partition in order. The
    rows with the same ``ties`` must have the same value: all of them stay or go."""
    source = plan.input
    order = []
    for by, descending in zip(plan.by, plan.descending, strict=True):
        if not isinstance(by._ir, FieldRef):
            return None
        if by._ir.name not in window.partition:
            order.append((by._ir.name, descending))
    if not order:
        return None
    (first, descending), *rest = order
    by_value, missing_first = descending, False
    if rest and _made_of(source, first) == Call(
        "is_null", (_made_of(source, rest[0][0]),)
    ):
        # ORDER BY x NULLS FIRST is a sort by ``x IS NULL`` and x
        (first, by_value), missing_first = rest[0], descending
    if not all(_determined(source, first, names) for names in ties):
        return None
    return _test(source, first, window, k, by_value, missing_first)


def _determined(plan: LogicalPlan, name: str, by: frozenset[str]) -> bool:
    """Whether rows with the same values in the columns ``by`` have the same in
    ``name``: it is one of them, or what SQL groups by for it, ``coalesce(x, 0)`` and
    ``x IS NULL``."""
    if name in by:
        return True
    value = _made_of(plan, name)
    keys = [_made_of(plan, key) for key in by]
    return Call("is_null", (value,)) in keys and any(
        isinstance(key, Call) and key.function == "fill_null" and key.args[0] == value
        for key in keys
    )


def _made_of(plan: LogicalPlan, name: str) -> IRNode:
    """The column ``name`` as computed below the projections that ``plan`` begins
    with."""
    node: IRNode = FieldRef(name)
    while isinstance(plan, Project):
        lineage = build_project_lineage(plan)
        below = rewrite_predicate_through_project(node, lineage)
        if below is None:
            break
        node, plan = below, plan.input
    return node


def _test(
    plan: LogicalPlan,
    name: str,
    window: _Window,
    k: int,
    descending: bool,
    missing_first: bool,
) -> Expr | None:
    dtype = plan.resolve_schema()[name]
    if dtype.categorical or dtype.category not in ("numeric", "datetime", "boolean"):
        return None
    options = {"k": k, "descending": descending, "missing_first": missing_first}
    keys = tuple(FieldRef(key) for key in sorted(window.partition))
    return Expr(Call("may_be_first", (FieldRef(name), *keys), options))
