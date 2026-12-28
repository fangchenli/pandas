"""Rows of one relation that go with rows of another: joins, EXISTS and IN.

The engine joins as pandas does, where a missing key matches a missing key. In SQL
it matches nothing, so the rows without a key are left out of one side first.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
from sqlglot import exp

from pandas.lazy.expr import (
    col,
    lit,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.ir import FieldRef
from pandas.lazy.plan import Join
from pandas.lazy.sql_frontend.binder import (
    all_of,
    column_node,
    parts_of,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    text_of,
)
from pandas.lazy.sql_frontend.kinds import (
    Val,
)
from pandas.lazy.sql_frontend.names import Relation
from pandas.lazy.sql_frontend.values import Values
from pandas.lazy.sql_frontend.zones import in_one_type

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Sequence,
    )
    from typing import Literal

    from pandas.lazy.expr import Expr
    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.names import (
        Names,
        Table,
    )

_COMPARISONS = (exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)
SWAPPED: dict[type[exp.Expr], type[exp.Expr]] = {
    exp.NEQ: exp.NEQ,
    exp.LT: exp.GT,
    exp.LTE: exp.GTE,
    exp.GT: exp.LT,
    exp.GTE: exp.LTE,
}


def _about(nodes: Sequence[exp.Expr], table: Table) -> set[exp.Expr]:
    """Those of ``nodes`` that read ``table`` alone, in the names of its columns."""

    def named(node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Column):
            return column_node(table.labels[node.name])
        return node

    return {
        node.copy().transform(named)
        for node in nodes
        if all(
            part.name in table.labels
            for part in parts_of(node)
            if isinstance(part, exp.Column)
        )
    }


@dataclass
class Condition:
    """When a row of the left side goes with one of the right side: all pairs of
    ``keys`` are equal, and all of ``rest`` hold."""

    keys: list[tuple[exp.Expr, exp.Expr]]
    rest: list[exp.Expr]


def split_condition(
    statement: Statement,
    nodes: Sequence[exp.Expr],
    left: set[str],
    right: set[str],
) -> Condition:
    keys, rest = [], []
    for node in nodes:
        if isinstance(node, exp.EQ) and not statement.has_subquery(node):
            a, b = (statement.references(side) for side in (node.this, node.expression))
            if a and b and a <= left and b <= right:
                keys.append((node.this, node.expression))
                continue
            if a and b and a <= right and b <= left:
                keys.append((node.expression, node.this))
                continue
        rest.append(node)
    return Condition(keys, rest)


class Matcher:
    """Joins ``right`` to ``left``. ``left.frame`` may gain helper columns."""

    def __init__(
        self,
        statement: Statement,
        left: Relation,
        right: Relation,
        condition: Condition,
    ) -> None:
        self.statement = statement
        self.names: Names = statement.names
        self.left = left
        self.right = right
        self.condition = condition
        self.left_keys: list[str] = []
        self.right_keys: list[str] = []
        # pairs that may both be missing
        self._unsafe: list[tuple[str, str]] = []
        for a, b in condition.keys:
            self._add_key(a, b)

    def values(self, relation: Relation) -> Values:
        return Values(relation, self.names, self.statement.subqueries)

    def _add_key(self, a: exp.Expr, b: exp.Expr) -> None:
        left, right = self.values(self.left), self.values(self.right)
        x, y = left.column(a), right.column(b)
        kinds = {left.kind(x), right.kind(y)}
        if "nested" in kinds:
            raise UnsupportedSQLError(f"a join on lists or structs: {text_of(a)}")
        if len(kinds) > 1:
            if kinds <= {"time", "date", "object"}:
                x, y = (
                    Val(side.moment(value), value.may_miss)
                    for side, value in ((left, x), (right, y))
                )
                x, y = as_arrow_times((left, x), (right, y))
            elif kinds == {"int", "float"}:
                x, y = left.as_float(x), right.as_float(y)
            elif not kinds <= {"text", "object"}:
                raise SQLError(
                    f"cannot join {' with '.join(sorted(kinds))}: {a.sql()} = {b.sql()}"
                )
        elif kinds == {"time"}:
            x, y = _times_alike((left, x), (right, y))
        elif kinds == {"bool"}:
            # (pandas cannot merge a NumPy key with a masked one that has a NULL)
            x = Val(left.with_room(x.expr), x.may_miss)
            y = Val(right.with_room(y.expr), y.may_miss)
        self.left_keys.append(self._named(self.left, x, self.left_keys))
        self.right_keys.append(self._named(self.right, y, self.right_keys))
        # (the joined table first: it is mostly the shorter one to look through)
        if y.missing and x.missing:
            self._unsafe.append((self.left_keys[-1], self.right_keys[-1]))

    def _named(self, relation: Relation, value: Val, taken: list[str]) -> str:
        node = value.expr._ir
        if isinstance(node, FieldRef) and node.name not in taken:
            return node.name
        name = self.names.fresh("key", value.may_miss)
        relation.add(value.expr.alias(name))
        return name

    def _right_with_keys(self) -> LazyDataFrame:
        """The right side without the rows that match nothing."""
        frame = self.right.frame
        for _, key in self._unsafe:
            frame = frame.filter(col(key).is_not_null())
        return frame

    def pairs(self) -> Relation:
        """Every left row beside every right row that goes with it."""
        right = self._right_with_keys()
        if self.left_keys:
            frame = self.left.frame.join(
                right, left_on=self.left_keys, right_on=self.right_keys
            )
            join = frame._plan
            assert isinstance(join, Join)
            # (the rows have no order in SQL, so the optimizer orders the joins)
            frame = LazyDataFrame(replace(join, any_order=True), frame._schema)
        else:
            frame = self.left.frame.join(right, how="cross")
        joined = Relation(frame, [*self.left.columns, *self.right.columns])
        if self.condition.rest:
            joined.filter(self.values(joined).definite(all_of(self.condition.rest)))
        return joined

    # ----------------------------------------------------------------------
    # joins
    # ----------------------------------------------------------------------

    def left_join(self) -> Relation:
        right_names = self.right.frame.columns
        if self.condition.rest or not self.left_keys:
            row, same_row = self._number_rows(self.left)
            pairs = self.pairs().frame.select(
                col(row).alias(same_row), *(col(name) for name in right_names)
            )
            frame = self.left.frame.join(
                pairs, left_on=row, right_on=same_row, how="left"
            )
        else:
            frame = self.left.frame.join(
                self._right_with_keys(),
                left_on=self.left_keys,
                right_on=self.right_keys,
                how="left",
            )
        self.names.set_missing(right_names)
        return Relation(frame, [*self.left.columns, *self.right.columns])

    def full_join(self) -> Relation:
        columns = [*self.left.columns, *self.right.columns]
        left_names, right_names = self.left.frame.columns, self.right.frame.columns
        left, right = self.left.frame, self.right.frame
        left_keys, right_keys = self.left_keys, self.right_keys
        if self.condition.rest or not left_keys:
            # each left row beside the numbers of the right rows that go with it;
            # -1 is the number of none
            row, same_row = self._number_rows(self.left)
            number, matched = self._number_rows(self.right)
            pairs = self.pairs().frame.select(
                col(row).alias(same_row), col(number).alias(matched)
            )
            left = self.left.frame.join(
                pairs, left_on=row, right_on=same_row, how="left"
            ).with_columns(col(matched).fill_null(-1).cast("int64").alias(matched))
            right = self.right.frame
            left_keys, right_keys = [matched], [number]
        elif self._unsafe:
            # a key more, which differs where the others are missing
            a, b = self.names.fresh("key", False), self.names.fresh("key", False)
            left = left.with_columns(_no_key(x for x, _ in self._unsafe).alias(a))
            no_key = _no_key(y for _, y in self._unsafe)
            right = right.with_columns((-no_key).alias(b))
            left_keys, right_keys = [*left_keys, a], [*right_keys, b]
        frame = left.join(right, left_on=left_keys, right_on=right_keys, how="outer")
        self.names.set_missing([*left_names, *right_names])
        return Relation(frame.select(*left_names, *right_names), columns)

    def _number_rows(self, relation: Relation) -> tuple[str, str]:
        name = self.names.fresh("row", False)
        relation.frame = relation.frame.with_row_index(name)
        return name, self.names.fresh("row", False)

    # ----------------------------------------------------------------------
    # EXISTS
    # ----------------------------------------------------------------------

    def keep(self, how: Literal["semi", "anti"]) -> None:
        """Keep the left rows with (without) a right row."""
        if self.condition.rest:
            if self._is_another_row():
                self._keep_by_count(how)
                return
            extreme = self._extreme()
            if extreme is not None:
                self._join_grouped(extreme[0], "inner" if how == "semi" else "left")
                test = self.values(self.left).definite(extreme[1])
                self.left.filter(test if how == "semi" else ~test)
                return
            row, same_row = self._number_rows(self.left)
            matched = self.pairs().frame.select(col(row).alias(same_row))
            self.left.frame = _semi(self.left.frame, matched, [row], [same_row], how)
        elif not self.left_keys:
            some = self.flag()
            self.left.filter(some if how == "semi" else ~some)
        else:
            self.left.frame = _semi(
                self.left.frame,
                self._right_with_keys().select(*dict.fromkeys(self.right_keys)),
                self.left_keys,
                self.right_keys,
                how,
            )

    def flag(self) -> Expr:
        """Whether a left row has a right row, as a column that is never missing."""
        if self.condition.rest:
            extreme = self._extreme()
            if extreme is not None:
                self._join_grouped(extreme[0], "left")
                return self.values(self.left).definite(extreme[1])
            row, same_row = self._number_rows(self.left)
            found = self.pairs().frame.select(col(row).alias(same_row)).distinct()
            left_on, right_on = [row], [same_row]
        elif not self.left_keys:
            count = self.names.fresh("rows", False)
            number = self.right.frame.select(lit(1).alias(count))
            self.left.frame = self.left.frame.join(
                number.agg(col(count).count().alias(count)), how="cross"
            )
            return col(count) > 0
        else:
            left_on, right_on = self.left_keys, self.right_keys
            found = self._right_with_keys().select(*dict.fromkeys(right_on)).distinct()
        mark = self.names.fresh("found", True)
        self.left.frame = self.left.frame.join(
            found.with_columns(lit(1).alias(mark)),
            left_on=left_on,
            right_on=right_on,
            how="left",
        )
        return col(mark).is_not_null()

    def _join_grouped(
        self, grouped: LazyDataFrame, how: Literal["inner", "left"]
    ) -> None:
        self.left.frame = self.left.frame.join(
            grouped, left_on=self.left_keys, right_on=self.right_keys, how=how
        )
        if how == "left":
            self.names.set_missing(grouped.columns)

    def _is_another_row(self) -> bool:
        """Whether the condition is ``b.key = a.key AND b.x <> a.x`` where a and b
        are the same table, and the row of a is itself among the rows of b."""
        condition, right = self.condition, self.right
        if len(condition.rest) != 1 or not condition.keys or not right.is_whole:
            return False
        node = condition.rest[0]
        if not isinstance(node, exp.NEQ):
            return False
        x, y = node.this, node.expression
        pairs = [*condition.keys, (y, x) if x.name in right.names else (x, y)]
        if not all(isinstance(side, exp.Column) for pair in pairs for side in pair):
            return False
        there = right.tables[0]
        same = [table for table in self.left.tables if table.origin == there.origin]
        for here in same:
            if (
                all(
                    here.labels.get(a.name, a) == there.labels.get(b.name)
                    and not self.names.may_miss(a.name)
                    for a, b in pairs
                )
                and _about(right.held, there) <= _about(self.left.held, here)
                and self.values(right).kind(self.values(right).column(pairs[-1][1]))
                in ("int", "float", "time", "text")
            ):
                return True
        return False

    def _keep_by_count(self, how: Literal["semi", "anti"]) -> None:
        """Keep the rows that are not the only one of their key (or those that
        are), as ``_is_another_row`` found."""
        node = self.condition.rest[0]
        x = node.this if node.this.name in self.right.names else node.expression
        count = self.names.fresh("values", False)
        grouped = self.right.frame.group_by(*self.right_keys).agg(
            col(x.name).n_unique().alias(count)
        )
        wanted = col(count) > 1 if how == "semi" else col(count) == 1
        self._join_grouped(grouped.filter(wanted).select(*self.right_keys), "inner")

    def _extreme(self) -> tuple[LazyDataFrame, exp.Expr] | None:
        """For one comparison beside the keys: the smallest and largest value of
        each key on the right, and the test of them that says whether any value
        passes. (Of the values of a key, one is unequal to x if the smallest or
        the largest is, and one is less than x if the smallest is.)"""
        if len(self.condition.rest) != 1 or not self.left_keys:
            return None
        node = self.condition.rest[0]
        if not isinstance(node, _COMPARISONS) or self.statement.has_subquery(node):
            return None
        kind: type[exp.Expr] = type(node)
        here, there = node.this, node.expression
        if self.statement.references(here) & self.left.names:
            here, there, kind = there, here, SWAPPED[kind]
        if (
            not self.statement.references(here)
            or not self.statement.references(here) <= self.right.names
            or not self.statement.references(there) <= self.left.names
        ):
            return None
        value = self.values(self.right).column(here)
        if self.values(self.right).kind(value) not in ("int", "float", "time"):
            return None
        column = self.names.fresh("value", value.may_miss)
        self.right.add(value.expr.alias(column))
        low, high = (self.names.fresh(name, value.may_miss) for name in ("low", "high"))
        parts = []
        if kind in (exp.NEQ, exp.LT, exp.LTE):
            parts.append((col(column).min().alias(low), column_node(low)))
        if kind in (exp.NEQ, exp.GT, exp.GTE):
            parts.append((col(column).max().alias(high), column_node(high)))
        grouped = self.right.frame.group_by(*self.right_keys).agg(
            *(expr for expr, _ in parts)
        )
        tests = [kind(this=side, expression=there) for _, side in parts]
        test = (
            tests[0] if len(tests) == 1 else exp.Or(this=tests[0], expression=tests[1])
        )
        return grouped, test


def _times_alike(*sides: tuple[Values, Val]) -> list[Val]:
    """Times to join on: pandas does not merge Arrow's timestamps with its own, so
    both become Arrow's, in the finer unit."""
    alike = in_one_type(*sides)
    sides = tuple((values, x) for (values, _), x in zip(sides, alike, strict=True))
    storages = {values.dtype(x.expr).na_semantics == "arrow" for values, x in sides}
    if len(storages) == 1:
        return [value for _, value in sides]
    return as_arrow_times(*sides)


def as_arrow_times(*sides: tuple[Values, Val]) -> list[Val]:
    alike = in_one_type(*sides)
    sides = tuple((values, x) for (values, _), x in zip(sides, alike, strict=True))
    dtypes = [values.dtype(value.expr) for values, value in sides]
    kinds = [
        dtype.arrow_type or pa.from_numpy_dtype(np.dtype(dtype.numpy_dtype))
        for dtype in dtypes
        if dtype.arrow_type is not None or dtype.numpy_dtype is not None
    ]
    if len(kinds) < len(sides):
        raise SQLError("cannot join times to values of another type")
    # (a date has no unit)
    units = [getattr(kind, "unit", "s") for kind in kinds]
    unit = max(units, key=["s", "ms", "us", "ns"].index)
    return [
        Val(value.expr.cast(f"timestamp[{unit}][pyarrow]"), value.may_miss)
        for _, value in sides
    ]


def _no_key(names: Iterable[str]) -> Expr:
    """1 where one of the columns is missing, else 0."""
    first, *others = names
    missing = col(first).is_null()
    for name in others:
        missing = missing | col(name).is_null()
    return missing.cast("int64")


def _semi(
    left: LazyDataFrame,
    right: LazyDataFrame,
    left_on: Sequence[str],
    right_on: Sequence[str],
    how: Literal["semi", "anti"],
) -> LazyDataFrame:
    plan = Join(
        left._plan,
        right._plan,
        left_on=tuple(left_on),
        right_on=tuple(right_on),
        how=how,
    )
    return LazyDataFrame(plan, plan.resolve_schema())


def same_rows(
    left: LazyDataFrame, right: LazyDataFrame, how: Literal["semi", "anti"]
) -> LazyDataFrame:
    """INTERSECT and EXCEPT, where NULL is equal to NULL: the engine's own rule."""
    return _semi(left, right, left.columns, right.columns, how)
