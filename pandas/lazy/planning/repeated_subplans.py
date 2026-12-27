"""
Group-bys, distincts and semi joins that a query has several times: computed once.

A query in SQL often has the same subquery twice, and each copy has names of its own
for its columns (TPC-DS q65 sums the sales of each item and store for its averages, and
again to compare them with these). ``share_repeats`` finds such copies whatever their
columns are called: ``_Numbering`` gives each set of rows and each column a number, and
two that must be equal the same one. The planner then runs the plan that all copies
read once (``PhysicalCachedSubplan``).

Aggregates of the same groups are also computed together if they are different ones:
TPC-DS q9 takes a count and two averages of the sales in each range of quantities.

Not inner joins: their rows would be held for all readers, which mostly takes longer
than to join them again in batches, right into the group-by above.
"""

from __future__ import annotations

from datetime import (
    date,
    time,
    timedelta,
)
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np

from pandas import (
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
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
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    Limit,
    ParquetSource,
    Project,
    Sort,
    TopK,
    with_fields,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
        Hashable,
    )

    from pandas.lazy.plan import LogicalPlan


def share_repeats(plan: LogicalPlan, with_semi_joins: bool = True) -> LogicalPlan:
    """``plan`` with one node for all copies of a group-by or distinct, and of a semi
    or anti join if ``with_semi_joins``."""

    def may_be_shared(node: LogicalPlan) -> bool:
        if isinstance(node, Join):
            return with_semi_joins and node.how in ("semi", "anti")
        return isinstance(node, (Aggregate, Distinct))

    if sum(map(may_be_shared, each_node(plan))) < 2:
        return plan
    numbers = _Numbering()
    done: set[int] = set()
    while True:
        copies: dict[int, list[LogicalPlan]] = {}
        for node in each_node(plan):
            if may_be_shared(node):
                copies.setdefault(numbers.rows(node), []).append(node)
        # (the largest first, which have the smaller ones in them: rows get their
        # number after those that they are made from)
        repeated = [n for n in copies if len(copies[n]) > 1 and n not in done]
        if not repeated:
            return plan
        done.add(largest := max(repeated))
        plan = _Replaced(numbers.together(copies[largest])).optimize(plan)


# types whose values are told apart by their text
_PLAIN = (
    *(bool, int, float, str, bytes, np.generic, Decimal),
    *(date, time, timedelta, Timestamp, Timedelta),
)


class _Replaced(PlanVisitor):
    """Other nodes in place of some, by id."""

    def __init__(self, others: dict[int, LogicalPlan]) -> None:
        self.others = others

    def visit(self, plan: LogicalPlan) -> LogicalPlan:
        return super().visit(self.others.get(id(plan), plan))


class _Unknown(Exception):
    """An expression that is not looked into."""


class _Numbering:
    """
    Numbers for the rows of plans and for their columns.

    Two plans with the same number for their rows have the same rows in the same
    order, though maybe not the same columns of them. Columns with the same number have
    the same values in such rows.
    """

    def __init__(self) -> None:
        self._numbers: dict[Hashable, int] = {}
        # by the id of a node: the node, its rows, and its columns by name
        self._known: dict[int, tuple[LogicalPlan, int, dict[str, int]]] = {}
        # the rows that conditions were asked of, and the conditions
        self._filtered: dict[int, tuple[int, frozenset[Hashable]]] = {}
        # how a column is computed: the expression, and the columns that it names
        self._computed: dict[int, tuple[IRNode, dict[str, int]]] = {}
        self._aggregated: dict[int, tuple[IRNode, dict[str, int]]] = {}
        # the name of a column in a table or file
        self._in_source: dict[int, str] = {}

    def rows(self, plan: LogicalPlan) -> int:
        return self._look_at(plan)[0]

    def columns(self, plan: LogicalPlan) -> dict[str, int]:
        return self._look_at(plan)[1]

    def together(self, copies: list[LogicalPlan]) -> dict[int, LogicalPlan]:
        """What to put in place of each of ``copies`` (by id), which have the same rows:
        one plan with the columns of all, and a selection of its columns above."""
        columns = [set(self.columns(plan).values()) for plan in copies]
        most = max(range(len(copies)), key=lambda i: (len(columns[i]), -i))
        one = self._with_columns(copies[most], set().union(*columns)) or copies[most]
        names = {number: name for name, number in self.columns(one).items()}
        others = {}
        for plan, numbers in zip(copies, columns, strict=True):
            if plan is one or not numbers <= names.keys():
                continue
            if self.columns(plan) == self.columns(one) and list(
                self.columns(plan)
            ) == list(self.columns(one)):
                others[id(plan)] = one
            else:
                others[id(plan)] = Project(
                    one,
                    tuple(
                        _named(FieldRef(names[number]), name)
                        for name, number in self.columns(plan).items()
                    ),
                )
        return others

    def _number(self, *key: Hashable) -> int:
        return self._numbers.setdefault(key, len(self._numbers))

    def _look_at(self, plan: LogicalPlan) -> tuple[int, dict[str, int]]:
        if id(plan) not in self._known:
            try:
                rows, columns = self._numbered(plan)
            except _Unknown:
                rows, columns = self._unlike_others(plan)
            self._known[id(plan)] = plan, rows, columns
        return self._known[id(plan)][1:]

    def _unlike_others(self, plan: LogicalPlan) -> tuple[int, dict[str, int]]:
        rows = self._number("node", id(plan))
        names = plan.resolve_schema().names
        return rows, {name: self._number(rows, name) for name in names}

    def _numbered(self, plan: LogicalPlan) -> tuple[int, dict[str, int]]:
        if isinstance(plan, (DataFrameSource, ParquetSource)):
            return self._of_source(plan)
        if isinstance(plan, Join):
            return self._of_join(plan)
        if isinstance(plan, Concat):
            return self._of_concat(plan)
        if not isinstance(
            plan, (Project, Filter, Aggregate, Distinct, Sort, TopK, Limit)
        ):
            raise _Unknown
        rows, columns = self._look_at(plan.input)
        if isinstance(plan, Project):
            return self._of_project(plan, rows, columns)
        if isinstance(plan, Filter):
            return self._of_filter(plan.predicate, rows, columns), columns
        if isinstance(plan, Aggregate):
            return self._of_aggregate(plan, rows, columns)
        if isinstance(plan, Distinct):
            read = plan.subset or tuple(columns)
            keys = frozenset(columns[name] for name in read)
            return self._number("distinct", rows, keys), columns
        if isinstance(plan, Limit):
            return self._number("limit", rows, plan.n, plan.offset), columns
        by = tuple(self._value(expr._ir, rows, columns) for expr in plan.by)
        most = plan.k if isinstance(plan, TopK) else None
        return self._number("sort", rows, by, plan.descending, most), columns

    def _of_source(
        self, plan: DataFrameSource | ParquetSource
    ) -> tuple[int, dict[str, int]]:
        schema = plan.resolve_schema()
        if isinstance(plan, DataFrameSource):
            rows = self._number("frame", id(plan.df))
            columns = {name: self._number(rows, name) for name in schema.names}
        else:
            if plan.pieces is not None:
                raise _Unknown
            file = self._number("file", plan.path, plan.dtype_backend)
            everything = {
                name: self._number(file, name, repr(dtype))
                for name, dtype in plan.file_schema().fields.items()
            }
            rows = file
            if plan.predicate is not None:
                rows = self._of_filter(plan.predicate, rows, everything)
            if plan.limit is not None:
                rows = self._number("limit", rows, plan.limit, 0)
            columns = {name: everything[name] for name in schema.names}
            self._in_source |= {n: name for name, n in everything.items()}
        self._in_source |= {number: name for name, number in columns.items()}
        return rows, columns

    def _of_project(
        self, plan: Project, rows: int, columns: dict[str, int]
    ) -> tuple[int, dict[str, int]]:
        values = {
            extract_output_name(expr): self._value(expr._ir, rows, columns)
            for expr in plan.exprs
        }
        if not all(is_row_wise(expr._ir) for expr in plan.exprs):
            # (one row, if all of them are aggregates)
            rows = self._number("computed", rows, tuple(values.values()))
        return rows, values

    def _of_filter(self, test: Expr, rows: int, columns: dict[str, int]) -> int:
        if not is_row_wise(test._ir):
            return self._number("filter", rows, self._expression(test._ir, columns))
        before, tests = self._filtered.get(rows, (rows, frozenset()))
        tests |= {self._expression(part, columns) for part in split_conjuncts(test._ir)}
        rows = self._number("rows where", before, tests)
        self._filtered[rows] = before, tests
        return rows

    def _of_aggregate(
        self, plan: Aggregate, rows: int, columns: dict[str, int]
    ) -> tuple[int, dict[str, int]]:
        keys = [self._value(key._ir, rows, columns) for key in plan.group_by]
        groups = self._number("group", rows, tuple(keys))
        values = {
            extract_output_name(key): self._number("key", groups, number)
            for key, number in zip(plan.group_by, keys, strict=True)
        }
        for expr in plan.agg_exprs:
            node = unaliased(expr._ir)
            number = self._number("of", groups, self._expression(node, columns))
            self._aggregated.setdefault(number, (node, columns))
            values[extract_output_name(expr)] = number
        return groups, values

    def _of_join(self, plan: Join) -> tuple[int, dict[str, int]]:
        left, left_columns = self._look_at(plan.left)
        right, right_columns = self._look_at(plan.right)
        keys = tuple((left_columns[a], right_columns[b]) for a, b in plan.key_pairs())
        rows = self._number("join", plan.how, plan.any_order, left, right, keys)
        if plan.how in ("semi", "anti"):
            return rows, left_columns
        origins = build_join_column_mapping(plan)
        columns = {
            name: self._number("left", rows, left_columns[source])
            for name, source in origins.left_columns.items()
        } | {
            name: self._number("right", rows, right_columns[source])
            for name, source in origins.right_columns.items()
        }
        # (a key that both sides have holds the values of both)
        return rows, {
            name: self._number("merged", columns[name])
            if name in origins.join_columns
            else columns[name]
            for name in plan.resolve_schema().names
        }

    def _of_concat(self, plan: Concat) -> tuple[int, dict[str, int]]:
        inputs = [self._look_at(part) for part in plan.inputs]
        rows = self._number("concat", *(rows for rows, _ in inputs))
        return rows, {
            name: self._number(
                "concat", rows, *(columns[name] for _, columns in inputs)
            )
            for name in plan.resolve_schema().names
        }

    def _value(self, node: IRNode, rows: int, columns: dict[str, int]) -> int:
        """The number of the column that ``node`` computes from ``columns``."""
        node = unaliased(node)
        if isinstance(node, FieldRef) and node.name in columns:
            return columns[node.name]
        value = self._expression(node, columns)
        if not is_row_wise(node):
            return self._number("computed", rows, value)
        number = self._number("computed", None, value)
        self._computed.setdefault(number, (node, columns))
        return number

    def _expression(self, node: object, columns: dict[str, int]) -> Hashable:
        """``node`` with numbers in place of the names of columns."""
        if isinstance(node, FieldRef):
            if node.name not in columns:
                raise _Unknown  # (such as "*")
            return "column", columns[node.name]
        if isinstance(node, Alias):
            return self._expression(node.arg, columns)
        if isinstance(node, Literal):
            return "literal", _constant(node.value), repr(node.dtype)
        if isinstance(node, Cast):
            return "cast", self._expression(node.arg, columns), repr(node.target_dtype)
        if isinstance(node, Call):
            named = sorted(node.kwargs.items())
            return (
                node.function,
                node.is_aggregate,
                tuple(self._expression(arg, columns) for arg in node.args),
                tuple((key, self._expression(value, columns)) for key, value in named),
            )
        if isinstance(node, (tuple, list)):
            return tuple(self._expression(item, columns) for item in node)
        if isinstance(node, IRNode):
            raise _Unknown
        return _constant(node)

    def _with_columns(self, plan: LogicalPlan, wanted: set[int]) -> LogicalPlan | None:
        """``plan`` with at least the columns ``wanted`` of its rows; None if they
        cannot be added."""
        missing = wanted - set(self.columns(plan).values())
        if not missing:
            return plan
        if isinstance(plan, Aggregate):
            return self._with_aggregates(plan, missing)
        if isinstance(plan, (DataFrameSource, ParquetSource)) and (
            missing <= self._in_source.keys()
        ):
            read = {self._in_source[number] for number in missing}
            read |= set(self.columns(plan))
            if isinstance(plan, DataFrameSource):
                in_order = [name for name in plan.df.columns if name in read]
                return plan.narrowed(tuple(in_order))
            in_order = [name for name in plan.file_schema().names if name in read]
            return with_fields(plan, columns=tuple(in_order))
        if isinstance(plan, Join) and plan.how in ("semi", "anti"):
            left = self._with_columns(plan.left, wanted)
            return left and with_fields(plan, left=left)
        computed = missing & self._computed.keys()
        if isinstance(plan, Filter) and not computed:
            below = self._with_columns(plan.input, wanted)
            return below and with_fields(plan, input=below)
        if not isinstance(plan, Project) and not computed:
            return None
        source = plan.input if isinstance(plan, Project) else plan
        needed = missing - computed
        for number in computed:
            needed |= _columns_read(*self._computed[number])
        below = self._with_columns(source, needed)
        if below is None or self.rows(below) != self.rows(plan):
            return None
        exprs = (
            list(plan.exprs)
            if isinstance(plan, Project)
            else [Expr(FieldRef(name)) for name in self.columns(plan)]
        )
        names = {number: name for name, number in self.columns(below).items()}
        added = [
            self._computed[number]
            if number in computed
            else (FieldRef(names[number]), self.columns(below))
            for number in sorted(missing)
        ]
        exprs += self._made_from(below, added, self.columns(plan).keys())
        return Project(below, tuple(exprs))

    def _with_aggregates(self, plan: Aggregate, missing: set[int]) -> Aggregate | None:
        if not missing <= self._aggregated.keys():
            return None
        aggregates = [self._aggregated[number] for number in sorted(missing)]
        needed = set().union(*(_columns_read(*each) for each in aggregates))
        below = self._with_columns(plan.input, needed)
        if below is None:
            return None
        more = self._made_from(below, aggregates, self.columns(plan).keys())
        return with_fields(plan, input=below, agg_exprs=plan.agg_exprs + tuple(more))

    def _made_from(
        self,
        plan: LogicalPlan,
        added: list[tuple[IRNode, dict[str, int]]],
        taken: Collection[str],
    ) -> list[Expr]:
        """Each expression ``added`` over ``plan``, under new names. With each come the
        numbers of the columns that it names."""
        names = {number: name for name, number in self.columns(plan).items()}
        used = {*taken, *names.values()}
        made = []
        for node, columns in added:
            read = get_referenced_columns(Expr(node))
            node = substitute_columns(node, {n: names[columns[n]] for n in read})
            used.add(name := fresh_name("shared", used))
            made.append(_named(node, name))
        return made


def _columns_read(node: IRNode, columns: dict[str, int]) -> set[int]:
    return {columns[name] for name in get_referenced_columns(Expr(node))}


def _named(node: IRNode, name: str) -> Expr:
    if isinstance(node, FieldRef) and node.name == name:
        return Expr(node)
    return Expr(Alias(node, name))


def _constant(value: object) -> Hashable:
    """``value`` in a form that only equal ones have."""
    if value is None or isinstance(value, _PLAIN):
        return type(value), repr(value)
    return "object", id(value)
