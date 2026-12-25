"""
Date columns of files held as Arrow dates.

Eager pandas reads a date column of a file as ``datetime.date`` objects, and so do the
results of a query. Making the objects takes longer than parsing the dates, and a filter
or a group-by of objects several times longer than one of Arrow dates. So the engine
holds such a column as Arrow dates, and the objects are made for the result, wherever
all that the query does with the column gives the same for both.
"""

from __future__ import annotations

import datetime
from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    renamed_column,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    CSVSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    ParquetSource,
    Project,
    Sort,
    TopK,
    join_merged_keys,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

    # The date columns of files, as (id of the source, name), that the values of a
    # column come from
    Origins: TypeAlias = frozenset[tuple[int, str]]
    Columns: TypeAlias = dict[str, Origins]

_NONE: Origins = frozenset()

# What is the same for dates and objects where a missing result counts as False
# (``!=`` is not: a missing date is unequal to any)
_COMPARISONS = {"equal", "less", "less_equal", "greater", "greater_equal"}
_KEEP_THE_TYPE = {"min", "max", "first", "last"}
_COUNTS = {"count", "n_unique"}


def with_arrow_dates(plan: LogicalPlan) -> tuple[LogicalPlan, dict[str, LazyDtype]]:
    """``plan`` with the date columns of its files held as Arrow dates where nothing but
    the time shows it, and the types that the result has for columns that are of another
    type in this plan: the dates, and counts of them."""
    uses = _Uses()
    result = uses.columns(plan)
    held = uses.held()
    if not held:
        return plan, {}
    new = _WithArrowDates(held).optimize(plan)
    before, after = plan.resolve_schema(), new.resolve_schema()
    types = {}
    for name in before.names:
        if name not in after or after[name] == before[name]:
            continue
        if not result.get(name, _NONE) & held and (
            before[name].to_pandas_dtype() != np.dtype(np.int64)
            or after[name].arrow_type != pa.int64()
            or after[name].nullable
        ):
            # (only a count may be of another type)
            return plan, {}
        types[name] = before[name]
    return new, types


class _WithArrowDates(PlanVisitor):
    def __init__(self, held: Origins) -> None:
        self._held: dict[int, set[str]] = {}
        for source, name in held:
            self._held.setdefault(source, set()).add(name)

    def _visit_default(self, plan: LogicalPlan) -> LogicalPlan:
        names = self._held.get(id(plan))
        if names and isinstance(plan, (ParquetSource, CSVSource)):
            return plan.with_arrow_dates(names)
        return plan


class _Uses:
    """What a plan does with the date columns of its files."""

    def __init__(self) -> None:
        self._columns: dict[int, Columns] = {}
        self._found: set[tuple[int, str]] = set()
        # columns that have to be objects
        self._objects: set[tuple[int, str]] = set()
        # columns that are all held as dates, or none of them
        self._alike: list[Origins] = []

    def held(self) -> Origins:
        """The columns that can be held as Arrow dates."""
        changed = True
        while changed:
            changed = False
            for group in self._alike:
                if group & self._objects and not group <= self._objects:
                    self._objects |= group
                    changed = True
        return frozenset(self._found - self._objects)

    def columns(self, plan: LogicalPlan) -> Columns:
        """The columns of ``plan`` that hold dates."""
        found = self._columns.get(id(plan))
        if found is None:
            found = self._columns[id(plan)] = self._columns_of(plan)
        return found

    def _columns_of(self, plan: LogicalPlan) -> Columns:
        if isinstance(plan, (ParquetSource, CSVSource)):
            names = plan.date_columns()
            origins = {name: frozenset({(id(plan), name)}) for name in names}
            self._found |= {(id(plan), name) for name in names}
            if plan.predicate is not None:
                self._test(plan.predicate._ir, origins)
            if plan.columns is None:
                return origins
            return {name: origins[name] for name in plan.columns if name in origins}
        inputs = [self.columns(child) for child in plan.children()]
        if isinstance(plan, Join):
            return self._joined(plan, *inputs)
        if isinstance(plan, Concat):
            return {
                name: self._as_one(columns.get(name, _NONE) for columns in inputs)
                for name in {name for columns in inputs for name in columns}
            }
        if len(inputs) == 1:
            columns = inputs[0]
            if isinstance(plan, Project):
                return self._projected(plan.exprs, columns)
            if isinstance(plan, Aggregate):
                keys = self._projected(plan.group_by, columns)
                return {**keys, **self._aggregated(plan.agg_exprs, columns)}
            if isinstance(plan, Filter):
                self._test(plan.predicate._ir, columns)
                return columns
            if isinstance(plan, (Sort, TopK)):
                self._projected(plan.by, columns)
                return columns
            if isinstance(plan, GroupByHead):
                self._projected(plan.group_by, columns)
                return columns
            if isinstance(plan, (Distinct, Limit)):
                return columns
        # (another node: whatever it does)
        for columns in inputs:
            self._as_objects(columns.values())
        return {}

    def _as_objects(self, columns: Iterable[Origins]) -> None:
        self._objects.update(*columns)

    def _as_one(self, columns: Iterable[Origins]) -> Origins:
        """The origins of values that are put together or compared."""
        each = list(columns)
        group = _NONE.union(*each)
        if not all(each):
            self._as_objects([group])
        elif len(group) > 1:
            self._alike.append(group)
        return group

    def _joined(self, plan: Join, left: Columns, right: Columns) -> Columns:
        merged = join_merged_keys(plan)
        left_on = plan.on or plan.left_on or ()
        right_on = plan.on or plan.right_on or ()
        pairs = {
            (one, other): self._as_one([left.get(one, _NONE), right.get(other, _NONE)])
            for one, other in zip(left_on, right_on, strict=True)
            if one in left or other in right
        }
        if plan.how in ("semi", "anti"):
            return left
        out = {name: pairs[name, name] for name in merged if (name, name) in pairs}
        names = [set(side.resolve_schema().names) for side in plan.children()]
        both = names[0] & names[1]
        for columns, suffix in zip((left, right), plan.suffix, strict=True):
            for name, origins in columns.items():
                if name not in merged:
                    out[name + suffix if name in both else name] = origins
        return out

    def _projected(self, exprs: Iterable[Expr], columns: Columns) -> Columns:
        out: Columns = {}
        for expr in exprs:
            pair = renamed_column(expr)
            if pair is None:
                self._compute(expr._ir, columns)
            elif pair[1] in columns:
                out[pair[0]] = columns[pair[1]]
        return out

    def _aggregated(self, exprs: Iterable[Expr], columns: Columns) -> Columns:
        out: Columns = {}
        for expr in exprs:
            node = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
            if (
                isinstance(node, Call)
                and node.function in _KEEP_THE_TYPE | _COUNTS
                and len(node.args) == 1
                and isinstance(node.args[0], FieldRef)
                and not node.kwargs
            ):
                name = node.args[0].name
                if name in columns and node.function in _KEEP_THE_TYPE:
                    out[extract_output_name(expr)] = columns[name]
            else:
                self._compute(node, columns)
        return out

    def _compute(self, node: IRNode, columns: Columns) -> None:
        """Dates in an expression are objects, but for the keys of a window."""
        if isinstance(node, Call) and node.function == "window":
            keys = node.kwargs.get("partition_by") or ()
            if set(node.kwargs) == {"partition_by"} and all(
                isinstance(key, FieldRef) for key in keys
            ):
                for arg in node.args:
                    self._compute(arg, columns)
                return
        if isinstance(node, FieldRef) and node.name in columns:
            self._as_objects([columns[node.name]])
        for child in child_nodes(node) or ():
            self._compute(child, columns)

    def _test(self, node: IRNode, columns: Columns) -> None:
        """A condition on rows, of which a missing result counts as False."""
        if isinstance(node, Call):
            if node.function in ("and_", "or_"):
                for arg in node.args:
                    self._test(arg, columns)
                return
            if node.function in _COMPARISONS and all(map(_is_date, node.args)):
                self._as_one(
                    columns.get(arg.name, _NONE)
                    for arg in node.args
                    if isinstance(arg, FieldRef)
                )
                return
            if (
                node.function in ("isin", "between", "is_null", "is_not_null")
                and len(node.args) == 1
                and isinstance(node.args[0], FieldRef)
                and all(type(value) is datetime.date for value in _constants(node))
            ):
                return
        self._compute(node, columns)


def _is_date(node: IRNode) -> bool:
    """Whether ``node`` may be a date: a column, or a constant that is one."""
    if isinstance(node, Literal):
        return type(node.value) is datetime.date
    return isinstance(node, FieldRef)


def _constants(node: Call) -> Iterator[object]:
    if node.function == "isin":
        yield from node.kwargs.get("values", (None,))
    elif node.function == "between":
        yield node.kwargs.get("left")
        yield node.kwargs.get("right")
