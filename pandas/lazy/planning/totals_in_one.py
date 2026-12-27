"""
Totals of the same joins under different conditions on one table, taken together.

TPC-DS q88 counts the sales of each of eight half hours, with a subquery for each: eight
times all sales are joined to the store, the customers' households and the half hour's
rows of the table of times. ``totals_in_one`` joins them once, to the rows of all eight,
and each count takes those of its own::

    Aggregate(count(id))                 Aggregate(sum(value1), sum(value2))
      Join(sales, times[hour == 8])        Project(holds1 & has id, holds2 & has id)
    Aggregate(count(id))                     Join(sales, times[holds1 | holds2])
      Join(sales, times[hour == 9])

Only where the joins leave few of the rows: each aggregate asks for its condition in all
that are left. (The conditions of TPC-DS q9 are on the sales, all of which are in one:
fifteen totals in one pass took four times as long.)
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING

from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
    unaliased,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
    fresh_names,
    renamed_column,
)
from pandas.lazy.optimize.join_reorder import (
    all_rows,
    rows_of_joins,
)
from pandas.lazy.optimize.predicates import all_of
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    build_project_lineage,
    get_referenced_columns,
    replace_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    Join,
    ParquetSource,
    Project,
    with_fields,
)
from pandas.lazy.planning.numbering import (
    Numbering,
    named,
    with_others,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.plan import LogicalPlan

# The joins must leave fewer rows than this share of those of the largest table, times
# the number of aggregates
_MOST_ROWS = 0.5
# Smaller tables are read in less time than this takes to find out
_MIN_ROWS = 50_000

_FUNCTIONS = frozenset({"count", "sum", "mean", "min", "max"})

# a column, by its table (a number for its rows) and its number there
_Column = tuple[int, int]


def totals_in_one(plan: LogicalPlan) -> LogicalPlan:
    """``plan`` with one aggregate for those of the same joins but for the conditions on
    one table."""
    totals = [
        node
        for node in each_node(plan)
        if isinstance(node, Aggregate) and not node.group_by and _joins(node.input)
    ]
    if len(totals) < 2:
        return plan
    numbers = Numbering()
    alike: dict[Hashable, list[tuple[_Total, int]]] = {}
    for node in totals:
        total = _Total.of(node, numbers)
        if total is not None:
            for table in total.tables:
                if (key := total.but_for(table, numbers)) is not None:
                    alike.setdefault(key, []).append((total, table))
    others: dict[int, LogicalPlan] = {}
    for found in sorted(alike.values(), key=len, reverse=True):
        left = [each for each in found if id(each[0].plan) not in others]
        if len(left) > 1 and _is_worth_it([total for total, _ in left]):
            others |= _together(left, numbers) or {}
    return with_others(plan, others) if others else plan


def _joins(plan: LogicalPlan) -> bool:
    while isinstance(plan, Project):
        plan = plan.input
    return isinstance(plan, Join) and plan.how == "inner"


@dataclass
class _Total:
    """An aggregate without keys over inner joins."""

    plan: Aggregate
    # the tables that are joined, by the numbers of their rows
    tables: dict[int, LogicalPlan]
    # the columns that the joins make equal
    keys: list[tuple[_Column, _Column]]
    # where the columns that it reads come from, by name
    columns: dict[str, _Column | IRNode]

    @classmethod
    def of(cls, plan: Aggregate, numbers: Numbering) -> _Total | None:
        for expr in plan.agg_exprs:
            call = unaliased(expr._ir)
            if (
                not isinstance(call, Call)
                or call.function not in _FUNCTIONS
                or call.kwargs
                or not all(isinstance(arg, FieldRef) for arg in call.args)
                or len(call.args) != 1
            ):
                return None
        total = cls(plan, {}, [], {})
        columns = total._add(plan.input, numbers)
        if columns is None:
            return None
        total.columns = columns
        return total

    def _add(
        self, plan: LogicalPlan, numbers: Numbering
    ) -> dict[str, _Column | IRNode] | None:
        """Add the tables and keys of ``plan``; where its columns come from. None if
        there is something else than joins, or a table twice."""
        if isinstance(plan, Project) and _joins(plan):
            below = self._add(plan.input, numbers)
            if below is None:
                return None
            columns: dict[str, _Column | IRNode] = {}
            for expr in plan.exprs:
                pair = renamed_column(expr)
                node = unaliased(expr._ir)
                if pair is not None and pair[1] in below:
                    columns[pair[0]] = below[pair[1]]
                elif isinstance(node, Literal):
                    columns[extract_output_name(expr)] = node
                else:
                    return None
            return columns
        if isinstance(plan, Join) and plan.how == "inner" and plan.key_pairs():
            left, right = self._add(plan.left, numbers), self._add(plan.right, numbers)
            if left is None or right is None:
                return None
            for a, b in plan.key_pairs():
                key, other_key = left[a], right[b]
                if isinstance(key, IRNode) or isinstance(other_key, IRNode):
                    return None
                self.keys.append((key, other_key))
            origins = build_join_column_mapping(plan)
            return {n: left[a] for n, a in origins.left_columns.items()} | {
                n: right[b] for n, b in origins.right_columns.items()
            }
        rows = numbers.rows(plan)
        if rows in self.tables:
            return None
        self.tables[rows] = plan
        return {name: (rows, n) for name, n in numbers.columns(plan).items()}

    def but_for(self, table: int, numbers: Numbering) -> Hashable:
        """What this total has in common with others that have other conditions on
        ``table``; None if there is no condition on it."""
        before, tests = numbers.conditions(table)
        if not tests or before in self.tables:
            return None
        tables = frozenset(before if t == table else t for t in self.tables)
        classes: list[frozenset[_Column]] = []
        for pair in self.keys:
            members = frozenset((before if t == table else t, n) for t, n in pair)
            apart = [known for known in classes if not known & members]
            members = members.union(*(known for known in classes if known & members))
            classes = [*apart, members]
        return before, tables, frozenset(classes)


def _is_worth_it(totals: list[_Total]) -> bool:
    most = max(all_rows(table) for table in totals[0].tables.values())
    left = [rows_of_joins(total.plan.input) for total in totals]
    return most >= _MIN_ROWS and all(
        rows is not None and rows * len(totals) < _MOST_ROWS * most for rows in left
    )


def _together(
    alike: list[tuple[_Total, int]], numbers: Numbering
) -> dict[int, LogicalPlan] | None:
    """What to put in place of each aggregate of ``alike``, which come with the table
    that they have different conditions on."""
    one, table = alike[0]
    before, _ = numbers.conditions(table)
    taken = {n for node in each_node(one.plan) for n in node.resolve_schema().names}
    flags = fresh_names([f"holds {i}" for i in range(len(alike))], taken)
    joined = _of_all(one, alike, flags, numbers)
    if joined is None:
        return None
    # the columns that the aggregates read, by where they come from
    names = {
        (before if source[0] == table else source[0], source[1]): name
        for name, source in one.columns.items()
        if isinstance(source, tuple)
    }
    inputs: list[Expr] = []
    aggregates: list[Expr] = []
    others: dict[int, LogicalPlan] = {}
    results = []
    used = {*taken, *flags}
    for (total, its_table), flag in zip(alike, flags, strict=True):
        outputs = []
        for expr in total.plan.agg_exprs:
            call = unaliased(expr._ir)
            assert isinstance(call, Call) and isinstance(call.args[0], FieldRef)
            source = total.columns[call.args[0].name]
            if isinstance(source, tuple):
                place = before if source[0] == its_table else source[0], source[1]
                if place not in names:
                    return None
                source = FieldRef(names[place])
            value, function = _of_those(FieldRef(flag), source, call.function)
            read, made = fresh_name("value", used), fresh_name("total", used)
            used |= {read, made}
            inputs.append(Expr(Alias(value, read)))
            made_of = Call(function, (FieldRef(read),), is_aggregate=True)
            aggregates.append(Expr(Alias(made_of, made)))
            outputs.append(Expr(Alias(FieldRef(made), extract_output_name(expr))))
        results.append((total.plan, tuple(outputs)))
    result = Aggregate(Project(joined, tuple(inputs)), (), tuple(aggregates))
    for plan, exprs in results:
        others[id(plan)] = Project(result, exprs)
        # (the least of whole numbers has another type where some are missing)
        if others[id(plan)].resolve_schema().fields != plan.resolve_schema().fields:
            return None
    return others


def _of_those(flag: IRNode, value: IRNode, function: str) -> tuple[IRNode, str]:
    """What to aggregate, and how, for ``function`` of ``value`` where ``flag`` is
    true. (No whole numbers with missing ones among them, which have another type.)"""
    if function == "count":
        counted = Call("and_", (flag, Call("is_not_null", (value,))))
        return Cast(counted, "int64"), "sum"
    otherwise = Literal(0 if function == "sum" else None)
    kwargs = {"cases": ((flag, value),), "otherwise": otherwise}
    return Call("case_when", (), kwargs), function


def _of_all(
    one: _Total,
    alike: list[tuple[_Total, int]],
    flags: list[str],
    numbers: Numbering,
) -> LogicalPlan | None:
    """The joins of ``one`` with the rows that meet the conditions of any of ``alike``,
    and in the columns ``flags`` which conditions each row meets."""
    tables = [total.tables[table] for total, table in alike]
    before, _ = numbers.conditions(alike[0][1])
    parts = [_conditions(table) for table in tables]
    if any(numbers.rows(source) != before for source, _ in parts):
        return None
    read = set(numbers.columns(tables[0]).values())
    for source, test in parts:
        columns = numbers.columns(source)
        read |= {columns[name] for name in get_referenced_columns(Expr(test))}
    below = numbers.with_columns(parts[0][0], read)
    if below is None:
        return None
    names = {number: name for name, number in numbers.columns(below).items()}
    tests = []
    for its_source, test in parts:
        columns = numbers.columns(its_source)
        used = get_referenced_columns(Expr(test))
        tests.append(substitute_columns(test, {n: names[columns[n]] for n in used}))
    any_of = Expr(functools.reduce(lambda x, y: Call("or_", (x, y)), tests))
    kept = [named(FieldRef(names[n]), x) for x, n in numbers.columns(tables[0]).items()]
    # (where a test is neither true nor false, the row does not meet it)
    holds = [Call("fill_null", (test, Literal(False))) for test in tests]
    kept += [Expr(Alias(test, flag)) for test, flag in zip(holds, flags, strict=True)]
    filtered = Project(Filter(below, any_of), tuple(kept))
    return _with_flags(one.plan.input, tables[0], filtered, flags)


def _conditions(plan: LogicalPlan) -> tuple[LogicalPlan, IRNode]:
    """What is below the filters and selections of ``plan``, and all these filters."""
    tests: list[IRNode] = []
    while True:
        if isinstance(plan, Filter):
            tests.append(plan.predicate._ir)
        elif isinstance(plan, Project):
            made = build_project_lineage(plan)
            tests = [replace_columns(test, made) for test in tests]
        else:
            break
        plan = plan.input
    if isinstance(plan, ParquetSource) and plan.predicate is not None:
        tests.append(plan.predicate._ir)
        read = {*plan.resolve_schema().names, *get_referenced_columns(plan.predicate)}
        names = tuple(name for name in plan.file_schema().names if name in read)
        plan = with_fields(plan, predicate=None, columns=names)
    return plan, all_of(tests)._ir


def _with_flags(
    plan: LogicalPlan, table: LogicalPlan, other: LogicalPlan, flags: list[str]
) -> LogicalPlan:
    """``plan``, joins, with ``other`` in place of ``table``, and its ``flags`` among
    the columns."""
    if plan is table:
        return other
    if isinstance(plan, Project) and _joins(plan):
        below = _with_flags(plan.input, table, other, flags)
        if below is plan.input:
            return plan
        return Project(below, (*plan.exprs, *(Expr(FieldRef(flag)) for flag in flags)))
    if isinstance(plan, Join) and plan.how == "inner":
        left = _with_flags(plan.left, table, other, flags)
        right = _with_flags(plan.right, table, other, flags)
        if left is plan.left and right is plan.right:
            return plan
        return with_fields(plan, left=left, right=right)
    return plan
