"""
Functions given to a group-by, traced instead of called for each group.

``groupby(k)["v"].agg(lambda s: s.max() - s.min())`` calls the function with a
stand-in for "the rows of one group". Every reduction it makes becomes an
aggregate of the plan, and arithmetic on the results is computed after it::

    max(v) as out0, min(v) as out1  per group;  out0 - out1

A part of the rows (``g[g["w"] > 0]["v"]``) becomes a value that is missing, or
changes nothing, for the other rows. A branch on a value of the group is taken
both ways (see ``ways``).

Python cannot be asked what else the function did, so its code is read first
(see ``user_code``), and anything that would read the rows themselves
(iterating, an array) or that is not listed here marks the trace as failed. The
mark stays even if the function catches the error, and the real function then
runs in eager pandas. It also does where a group turns out to be one that the
plan has another answer for (``Trace.troubles``).
"""

from __future__ import annotations

import builtins
import functools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import Series
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.group_columns import (
    REDUCED,
    Column,
    Frame,
    kept_where,
)
from pandas.lazy.capture.group_values import (
    FLOAT64,
    INT64,
    TEXT,
    Stand,
    Value,
    is_missing_value,
    kind_of,
    reduced_kind,
)
from pandas.lazy.capture.reductions import (
    has_window,
    reduce_by,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    key_of,
    reason,
)
from pandas.lazy.capture.user_code import usable
from pandas.lazy.capture.values import (
    dtype_of,
    is_whole,
)
from pandas.lazy.capture.ways import (
    Branch,
    Ways,
    leaves,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)
from pandas.lazy.expr_props import with_child_nodes
from pandas.lazy.ir import FieldRef

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.capture.reductions import Reduction
    from pandas.lazy.capture.rows import Rows as PlanRows
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.ir import IRNode


# what eager's groupby takes for a function of a Series
CALLED: dict[object, str] = {
    **{getattr(np, name): name for name in ("sum", "mean", "max", "min")},
    **{getattr(Series, name): name for name in REDUCED},
}


class Trace(Ways):
    """The aggregates that one call of a group-by needs."""

    def __init__(
        self,
        rows: PlanRows,
        keys: list[str | Expr],
        within: Callable[..., CaptureSeries],
        tests: list[Expr],
        *,
        window: bool = False,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.window = window  # whether the rows are the result (``transform``)
        self.within = within
        self.aggregates: list[tuple[Expr, Reduction]] = []
        self._keys = keys
        self._tests = tests  # what holds for a row that is in a group

    # --- what the aggregates are ---

    def reduce(self, expr: Expr, func: Reduction, kind: str) -> Value:
        try:
            reduce_by(self.rows, expr, func)  # raises if the engine cannot
        except REFUSALS as err:
            self.fail(reason(err))
        key = key_of(expr._ir)
        for i, (other, name) in enumerate(self.aggregates):
            if name == func and (
                other is expr or (key is not None and key_of(other._ir) == key)
            ):
                break
        else:
            i = len(self.aggregates)
            self.aggregates.append((expr, func))
        return Value(self, col(f"out{i}"), kind, python=func == "nunique")

    def size(self, where: Expr | None = None) -> Value:
        """How many rows a group has, of those for which ``where`` holds."""
        if where is None:
            out = self.reduce(lit(1), "count", "i")
        else:
            out = self.reduce(where, "sum", "i")
        out._python = True
        return out

    def by_name(self, column: CaptureSeries, func: str) -> Value:
        """The aggregate that eager calls ``func``."""
        if func == "size":
            return self.size()
        expr = column._plan()[1]
        kind = kind_of(dtype_of(self.rows, expr).to_pandas_dtype())
        return self.reduce(expr, func, reduced_kind(kind, func))

    def _over(self, expr: Expr, func: Reduction) -> Expr:
        if not has_window(func):
            self.fail("a function without a window form")
        out = reduce_by(self.rows, self._a_column(expr), func).over(self._keys)
        dtype = dtype_of(self.rows, out)
        if self._tests and is_whole(dtype):
            # integers all the same, though rows without a group have none
            out = out.fill_null(0).cast(dtype.to_pandas_dtype())
        return out

    def _a_column(self, expr: Expr) -> Expr:
        """``expr``; a constant as one for each row, as windows need columns."""
        if any(_field_names(expr._ir)):
            return expr
        key = self._keys[0]
        key = key if isinstance(key, Expr) else col(key)
        return key.is_null().cast(INT64)

    def beside_rows(self, expr: Expr) -> Expr:
        """An expression over the aggregates, for every row of the groups."""

        def visit(node: IRNode) -> IRNode:
            if isinstance(node, FieldRef):
                at = int(node.name.removeprefix("out"))
                return self._over(*self.aggregates[at])._ir
            return with_child_nodes(node, visit)

        return Expr(visit(expr._ir))

    # --- places among the rows of a group ---

    def place(self, where: Expr | None, at: int) -> Expr:
        """Whether a row is number ``at`` of its group, from the end if negative,
        counting those for which ``where`` holds."""
        keys = self._keys
        if where is not None:
            keys = [*keys, self.rows.as_column("where", where)]
        one = self._a_column(lit(1))
        number = one.row_number().over(keys)
        if at < 0:
            here = number == one.count().over(keys) + lit(at + 1)
        else:
            here = number == lit(at + 1)
        return here if where is None else where & here

    def largest(self, value: Expr, where: Expr | None, func: str) -> Expr:
        """Whether a row has the largest or the smallest ``value``."""
        value = self.rows.as_column("ordered", value)
        kept = value if where is None else kept_where(where, value, self.rows)
        same = value == getattr(kept, func)().over(self._keys)
        return same if where is None else where & same

    def commonest(self, value: Expr, where: Expr | None) -> tuple[Expr, Expr]:
        """How often the value of a row occurs in its group, and whether no
        other one does more often."""
        value = self.rows.as_column("counted", value)
        there = value.is_not_null()
        where = there if where is None else where & there
        where = functools.reduce(operator.and_, self._tests, where)
        keys = [*self._keys, self.rows.as_column("where", where), value]
        times = when(where).then(self._a_column(lit(1)).count().over(keys))
        count = self.rows.as_column("times", times.otherwise(lit(0)).cast(INT64))
        return count, where & (count == count.max().over(self._keys))

    # --- calling the function ---

    def run(self, func: Callable[..., object], group: Stand) -> object:
        """What ``func`` returns for the stand-in ``group``: what it gives, or
        a ``Branch``."""
        name = CALLED.get(func) if _is_hashable(func) else None
        if name is not None:
            return self.grow(lambda: getattr(group, name)(), [])
        copied = usable(
            func,
            {
                "len": self._len,
                "float": self._float,
                "int": self._int,
                "isinstance": self._isinstance,
            },
        )
        return self.grow(lambda: copied(group), [])

    def _len(self, value: Any) -> Any:
        return value._length() if type(value) in (Column, Frame) else len(value)

    def _float(self, value: Any = 0.0) -> Any:
        return value._as_float() if type(value) is Value else float(value)

    def _int(self, value: Any = 0) -> Any:
        return value._as_int() if type(value) is Value else int(value)

    def _isinstance(self, value: Any, kinds: Any) -> bool:
        def real(kind: Any) -> Any:
            if type(kind) is tuple:
                return tuple(map(real, kind))
            if getattr(kind, "__self__", None) is self:
                return getattr(builtins, kind.__name__.removeprefix("_"))
            return kind

        if issubclass(type(value), Stand) and value._like is None:
            self.fail("the type of a value of a group")
        return isinstance(value, real(kinds))

    # --- what it gave ---

    def joined(self, tree: object) -> Expr:
        """The ways through a function as one expression over the aggregates."""
        given = leaves(tree)
        if not isinstance(tree, (Value, Branch)) or any(
            type(leaf) is Column for leaf in given
        ):
            raise Unsupported("a function that does not give a value per group")
        return self._join(tree, given, lambda expr: expr)

    def joined_beside_rows(self, tree: object) -> Expr:
        """The same for every row, where it may also be a column."""
        given = leaves(tree)
        if any(type(leaf) is Column and leaf._where is not None for leaf in given):
            raise Unsupported("some of the rows of a group, for every row")
        if not isinstance(tree, (Value, Column, Branch)):
            raise Unsupported("a function that does not give a value per row")
        return self._join(tree, given, self.beside_rows)

    def _join(
        self, tree: object, given: list[object], of_value: Callable[[Expr], Expr]
    ) -> Expr:
        def stored(leaf: Any) -> Expr:
            if type(leaf) is Value:
                return of_value(leaf._expr)
            if type(leaf) is Column:
                return leaf._expr
            raise Unsupported("a function that gives something else than a value")

        if len(given) == 1:
            return stored(tree)
        kinds = {
            "missing" if is_missing_value(leaf) else Value.of(self, leaf)._kind
            for leaf in given
            if type(leaf) is not Column
        }
        for leaf in given:
            if type(leaf) is Column:
                dtype = dtype_of(self.rows, stored(leaf)).to_pandas_dtype()
                kinds.add(kind_of(dtype))
        target: Any
        if kinds == {"b"}:
            target = np.dtype("bool")
        elif kinds == {"i"}:
            target = INT64
        elif kinds <= {"i", "f", "missing"} and kinds != {"missing"}:
            target = FLOAT64
        elif kinds <= {"s", "missing"} and "s" in kinds:
            target = TEXT
        else:
            raise Unsupported("a function that gives values of two types")

        def build(tree: object) -> Expr:
            if isinstance(tree, Branch):
                chosen = when(of_value(tree.test)).then(build(tree.first))
                return chosen.otherwise(build(tree.second)).cast(target)
            if is_missing_value(tree):
                return lit(np.nan) if target == FLOAT64 else lit(None).cast(target)
            if type(tree) in (Value, Column):
                return stored(tree).cast(target)
            return Value.of(self, tree)._expr.cast(target)

        return build(tree)


def _field_names(node: IRNode) -> list[str]:
    names: list[str] = []

    def visit(node: IRNode) -> IRNode:
        if isinstance(node, FieldRef):
            names.append(node.name)
        return with_child_nodes(node, visit)

    visit(node)
    return names


def _is_hashable(value: object) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True
