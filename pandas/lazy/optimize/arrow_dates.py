"""
Date columns of files held as Arrow dates.

Eager pandas reads a date column of a file as ``datetime.date`` objects, and so do the
results of a query. Making the objects takes longer than parsing the dates, and a filter
or a group-by of objects several times longer than one of Arrow dates. So the engine
holds such a column as Arrow dates, and the objects are made for the result, wherever
all that the query does with the column gives the same for both.

Conditions on dates differ where a date is missing: that of objects is True or False
(``!=`` is True), that of Arrow dates is missing. Unless only a filter sees it, such a
condition is completed, so that all that follows is as for objects.
"""

from __future__ import annotations

import dataclasses
import datetime
from typing import (
    TYPE_CHECKING,
    TypeAlias,
)

import numpy as np
import pyarrow as pa

from pandas.core.dtypes.common import pandas_dtype
from pandas.core.dtypes.dtypes import ArrowDtype

from pandas.core.arrays.string_ import StringDtype
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import extract_output_name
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
        Callable,
        Iterable,
    )

    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

    # The date columns of files, as (id of the source, name), that the values of a
    # column come from
    Origins: TypeAlias = frozenset[tuple[int, str]]
    Columns: TypeAlias = dict[str, Origins]

_NONE: Origins = frozenset()

# What is the same for dates and objects where a missing result counts as False
_COMPARISONS = {"equal", "less", "less_equal", "greater", "greater_equal"}
_KEEP_THE_TYPE = {"min", "max", "first", "last"}
_COUNTS = {"count", "n_unique"}
# Calls that give dates, all of whose arguments are dates
_DATES = {"shift", "fill_null", "coalesce", "cum_min", "cum_max", *_KEEP_THE_TYPE}


def with_arrow_dates(plan: LogicalPlan) -> tuple[LogicalPlan, dict[str, LazyDtype]]:
    """``plan`` with the date columns of its files held as Arrow dates where nothing but
    the time shows it, and the types that the result has for columns that are of another
    type in this plan: the dates, and counts of them."""
    uses = _Uses()
    uses.columns(plan)
    held = uses.held()
    if not held:
        return plan, {}
    uses = _Uses(held)
    result = uses.columns(plan)
    new = _WithArrowDates(held, uses.changed).optimize(plan)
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
    def __init__(self, held: Origins, changed: dict[int, dict[str, object]]) -> None:
        self._held: dict[int, set[str]] = {}
        for source, name in held:
            self._held.setdefault(source, set()).add(name)
        self._changed = changed

    def _dispatch(self, plan: LogicalPlan) -> LogicalPlan:
        new = super()._dispatch(plan)
        changed = self._changed.get(id(plan))
        if changed:
            new = dataclasses.replace(new, **changed)  # type: ignore[type-var]
        names = self._held.get(id(plan))
        if names and isinstance(new, (ParquetSource, CSVSource)):
            return new.with_arrow_dates(names)
        return new


class _Uses:
    """What a plan does with the date columns of its files, and its expressions with
    those columns ``held`` as Arrow dates."""

    def __init__(self, held: Origins = _NONE) -> None:
        self._held = held
        # the new values of the fields of plan nodes, by the node's id
        self.changed: dict[int, dict[str, object]] = {}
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
                self._filtered(plan, plan.predicate, origins)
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
                return self._projected(plan, "exprs", columns)
            if isinstance(plan, Aggregate):
                keys = self._projected(plan, "group_by", columns)
                return {**keys, **self._aggregated(plan, columns)}
            if isinstance(plan, Filter):
                self._filtered(plan, plan.predicate, columns)
                return columns
            if isinstance(plan, (Sort, TopK)):
                self._projected(plan, "by", columns)
                return columns
            if isinstance(plan, GroupByHead):
                self._projected(plan, "group_by", columns)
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

    def _change(
        self, plan: LogicalPlan, field: str, old: list[Expr], new: list[IRNode]
    ) -> None:
        if any(node is not expr._ir for node, expr in zip(new, old, strict=True)):
            exprs = type(getattr(plan, field))(map(Expr, new))
            self.changed.setdefault(id(plan), {})[field] = exprs

    def _projected(self, plan: LogicalPlan, field: str, columns: Columns) -> Columns:
        out: Columns = {}
        exprs = list(getattr(plan, field))
        new = []
        for expr in exprs:
            node, origins = self._value(expr._ir, columns)
            new.append(node)
            if origins and isinstance(node, (Alias, FieldRef)):
                out[extract_output_name(node)] = origins
        self._change(plan, field, exprs, new)
        return out

    def _aggregated(self, plan: Aggregate, columns: Columns) -> Columns:
        out: Columns = {}
        exprs = list(plan.agg_exprs)
        new = []
        for expr in exprs:
            top = expr._ir
            node = top.arg if isinstance(top, Alias) else top
            if isinstance(node, Call) and node.is_aggregate:
                # (the type of a count: see ``with_arrow_dates``)
                node, origins, _ = self._call(node, columns)
                if origins:
                    out[extract_output_name(expr)] = origins
            else:
                self._only_objects(node, columns)
            new.append(_in_place_of(top, node))
        self._change(plan, "agg_exprs", exprs, new)
        return out

    def _filtered(self, plan: LogicalPlan, predicate: Expr, columns: Columns) -> None:
        node = self._test(predicate._ir, columns)
        if node is not predicate._ir:
            self.changed.setdefault(id(plan), {})["predicate"] = Expr(node)

    def _only_objects(self, node: IRNode, columns: Columns) -> None:
        if isinstance(node, FieldRef) and node.name in columns:
            self._as_objects([columns[node.name]])
        for child in child_nodes(node) or ():
            self._only_objects(child, columns)

    def _test(self, node: IRNode, columns: Columns) -> IRNode:
        """A condition on rows, of which a missing result counts as False."""
        if isinstance(node, Call):
            if node.function in ("and_", "or_"):
                return with_child_nodes(node, lambda arg: self._test(arg, columns))
            if node.function in _COMPARISONS or node.function in ("isin", "between"):
                return self._call(node, columns)[0]
        node, dates = self._value(node, columns)
        self._as_objects([dates])
        return node

    def _value(self, node: IRNode, columns: Columns) -> tuple[IRNode, Origins]:
        """A node of the same values as ``node`` has for objects, and the columns that
        its dates come from (none if it is not of dates)."""
        if isinstance(node, FieldRef):
            return node, columns.get(node.name, _NONE)
        if isinstance(node, Alias):
            arg, origins = self._value(node.arg, columns)
            return _in_place_of(node, arg), origins
        if isinstance(node, Cast):
            arg, origins = self._value(node.arg, columns)
            if origins and not _casts_alike(node.target_dtype):
                self._as_objects([origins])
            return _in_place_of(node, arg), _NONE
        if isinstance(node, Call):
            node, origins, complete = self._call(node, columns)
            return (node if complete is None else complete(node)), origins
        return node, _NONE

    def _call(
        self, node: Call, columns: Columns
    ) -> tuple[Call, Origins, Callable[[IRNode], IRNode] | None]:
        """A call for dates held in Arrow, the origins of its dates, and what makes of
        its result that for objects."""
        function = node.function
        if function == "window":
            return self._window(node, columns)
        found: dict[int, Origins] = {}

        def visit(arg: IRNode) -> IRNode:
            new, origins = self._value(arg, columns)
            found[id(arg)] = origins
            return new

        new = with_child_nodes(node, visit)
        assert isinstance(new, Call)
        origins = _NONE.union(*found.values())
        if not origins:
            return new, _NONE, None

        def alike(values: Iterable[IRNode], *, missing: bool = False) -> bool:
            """Whether all values are dates, held alike."""
            groups = []
            for value in values:
                if isinstance(value, Literal):
                    if type(value.value) is not datetime.date and not (
                        missing and value.value is None
                    ):
                        return False
                else:
                    groups.append(found[id(value)])
            self._as_one(groups)
            return all(groups)

        held = bool(origins & self._held)
        one = len(node.args) == 1
        if function in _COMPARISONS or function == "not_equal":
            if alike(node.args):
                missing = function == "not_equal"
                return new, _NONE, (lambda x: _complete(x, missing)) if held else None
        elif function in ("isin", "between") and one:
            if _all_dates(node):
                return new, _NONE, (lambda x: _complete(x, False)) if held else None
        elif function in ("is_null", "is_not_null"):
            return new, _NONE, None
        elif function == "case_when":
            cases = node.kwargs["cases"]
            values = [value for _, value in cases]
            if node.kwargs.get("otherwise") is not None:
                values.append(node.kwargs["otherwise"])
            origins = _NONE.union(*(found.get(id(v), _NONE) for v in values))
            if not origins:
                return new, _NONE, None
            if alike(values, missing=True):
                return new, origins, None
        elif function in _DATES:
            fill = node.kwargs.get("fill_value")
            if alike(node.args, missing=function == "coalesce") and (
                fill is None or type(fill) is datetime.date
            ):
                return new, origins, None
        elif function in _COUNTS and one:
            return new, _NONE, (lambda x: Cast(x, "int64")) if held else None
        elif function == "dt_date" and one:
            dates = new.args[0]
            return new, origins, (lambda _: dates) if held else None
        elif function.startswith("dt_") and one:
            # (as for objects: the parts of a timestamp at midnight)
            times = Cast(new.args[0], "datetime64[s]")
            if function == "dt_normalize":
                return new, _NONE, (lambda _: times) if held else None
            if held:
                new = dataclasses.replace(new, args=(times,))
            return new, _NONE, None
        elif function == "rank" and one:
            return new, _NONE, (lambda x: Cast(x, "float64")) if held else None
        self._as_objects([origins])
        return new, _NONE, None

    def _window(
        self, node: Call, columns: Columns
    ) -> tuple[Call, Origins, Callable[[IRNode], IRNode] | None]:
        inner = node.args[0]
        if (
            len(node.args) != 1
            or not isinstance(inner, Call)
            or set(node.kwargs) != {"partition_by"}
        ):
            self._only_objects(node, columns)
            return node, _NONE, None
        new, origins, complete = self._call(inner, columns)
        if inner.function in _COUNTS:
            # (missing in rows with a missing key, so the type is not known)
            if complete is not None and inner.function == "count":
                known = Call("is_not_null", new.args)
                new = dataclasses.replace(new, function="sum", args=(known,))
            complete = None
        keys = node.kwargs["partition_by"]
        new_keys = tuple(self._value(key, columns)[0] for key in keys)
        if new is not inner or any(
            a is not b for a, b in zip(keys, new_keys, strict=True)
        ):
            kwargs = {**node.kwargs, "partition_by": new_keys}
            node = dataclasses.replace(node, args=(new,), kwargs=kwargs)
        return node, origins, complete


def _in_place_of(node: IRNode, arg: IRNode) -> IRNode:
    """``node`` (an alias or a cast) of ``arg``, or ``arg`` for another node."""
    if not isinstance(node, (Alias, Cast)):
        return arg
    return node if arg is node.arg else dataclasses.replace(node, arg=arg)


def _complete(node: IRNode, missing: bool) -> IRNode:
    """An Arrow condition as a NumPy one, ``missing`` where a date is missing."""
    return Cast(Call("fill_null", (node, Literal(missing))), "bool")


def _casts_alike(target: object) -> bool:
    """Whether dates and objects give the same in a type."""
    try:
        dtype = pandas_dtype(target)
    except TypeError:
        return False
    if isinstance(dtype, ArrowDtype):
        kind = dtype.pyarrow_dtype
        return pa.types.is_date32(kind) or pa.types.is_timestamp(kind)
    return isinstance(dtype, StringDtype) or getattr(dtype, "kind", None) == "M"


def _all_dates(node: Call) -> bool:
    """Whether the constants of an ``isin`` or a ``between`` are dates."""
    if node.function == "isin":
        values = [v for v in node.kwargs.get("values", (0,)) if v is not None]
    else:
        values = [node.kwargs.get("left"), node.kwargs.get("right")]
    return all(type(value) is datetime.date for value in values)
