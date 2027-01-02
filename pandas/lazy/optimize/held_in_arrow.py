"""
Date and decimal columns of files held in Arrow.

Eager pandas reads a DATE or DECIMAL column of a file as ``datetime.date`` or
``decimal.Decimal`` objects, and so do the results of a query. Making the objects takes
longer than reading the values, and a filter or a group-by of objects several times
longer than one of Arrow's values. So the engine holds such a column in Arrow, and the
objects are made for the result, wherever all that the query does with the column gives
the same for both.

Conditions differ where a value is missing: that of objects is True or False (``!=`` is
True), that of Arrow's values is missing. Unless only a filter sees it, such a condition
is completed, so that all that follows is as for objects.

Sums, differences and products of decimals have every digit in Arrow, and those of
``Decimal`` objects the 28 digits of Python's context. The two are the same while no
result has more digits, which the smallest and largest value of each column tell
(the statistics of the files' footers): the results are followed as ranges of whole
numbers of the last place. The columns are cast to the digits they hold, since
Arrow's type of a product has the digits of both types and may have no more than 38.
"""

from __future__ import annotations

import dataclasses
import datetime
from decimal import Decimal
import math
from typing import (
    TYPE_CHECKING,
    ClassVar,
    TypeAlias,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.dtypes.common import pandas_dtype
from pandas.core.dtypes.dtypes import ArrowDtype

from pandas.core.arrays.string_ import StringDtype
from pandas.lazy.backends.arrow.decimals import held_by
from pandas.lazy.expr import (
    Expr,
    when,
)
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

    # The date (or decimal) columns of files, as (id of the source, name), that the
    # values of a column come from
    Origins: TypeAlias = frozenset[tuple[int, str]]
    Columns: TypeAlias = dict[str, Origins]

_NONE: Origins = frozenset()

# What is the same for dates and objects where a missing result counts as False
_COMPARISONS = {"equal", "less", "less_equal", "greater", "greater_equal"}
# Comparisons of order, and what each says from the other side
_ORDERS = {name: name for name in _COMPARISONS - {"equal"}}
_TURNED = {
    "less": "greater",
    "less_equal": "greater_equal",
    "greater": "less",
    "greater_equal": "less_equal",
}
# What ``between`` asks of each of its ends
_ENDS = {"left": "greater", "right": "less"}
_KNOWN = {"is_null", "is_not_null"}
_KEEP_THE_TYPE = {"min", "max", "first", "last"}
_COUNTS = {"count", "n_unique"}
# Calls that give values of their arguments, if all of those are of the kind
_VALUES = {"shift", "fill_null", "coalesce", *_KEEP_THE_TYPE}
_ARITHMETIC = {"add", "subtract", "multiply"}
# The digits of Python's context for Decimal objects: a result of more is rounded
_EXACT_DIGITS = 28
# The digits of a value of which fewer than 2**63 add up within a ``decimal128``
_SUMMED_DIGITS = 19

# The start of the name of an origin of computed values (no column has it)
_COMPUTED = "\0"

# The smallest and the largest value, as whole numbers of the last place
Range: TypeAlias = tuple[int, int]


class _Dates:
    """What is the same for Arrow dates and ``datetime.date`` objects."""

    # calls that give such values, beside ``_VALUES``
    values: ClassVar[set[str]] = {"cum_min", "cum_max"}
    # the functions under ``.dt`` take them
    parts = True
    # sums, differences and products of them are the same in Arrow
    arithmetic = False

    def columns(self, source: ParquetSource | CSVSource) -> dict[str, pa.DataType]:
        return dict.fromkeys(source.date_columns(), pa.date32())

    def ranges(self, source: ParquetSource | CSVSource) -> dict[str, Range]:
        """The smallest and largest value of columns, where the files tell."""
        return {}

    def among(self, value: object, kind: pa.DataType) -> bool:
        """Whether a constant among the values is one of them."""
        return type(value) is datetime.date

    def compared(
        self, value: object, kind: pa.DataType, how: str | None = None
    ) -> object:
        """A constant as it is compared with the values; None if Arrow would not
        answer as the objects do. ``how`` is the comparison of the values with it,
        if it is one of order."""
        return value if type(value) is datetime.date else None

    def casts_alike(self, target: object) -> bool:
        """Whether Arrow's values and the objects give the same in a type."""
        try:
            dtype = pandas_dtype(target)
        except TypeError:
            return False
        if isinstance(dtype, ArrowDtype):
            kind = dtype.pyarrow_dtype
            return pa.types.is_date32(kind) or pa.types.is_timestamp(kind)
        return isinstance(dtype, StringDtype) or getattr(dtype, "kind", None) == "M"


class _Decimals:
    """What is the same for Arrow decimals of one type and ``Decimal`` objects."""

    # (no running extremes of Arrow decimals)
    values: ClassVar[set[str]] = set()
    parts = False
    arithmetic = True

    def columns(self, source: ParquetSource | CSVSource) -> dict[str, pa.DataType]:
        return source.decimal_columns()

    def ranges(self, source: ParquetSource | CSVSource) -> dict[str, Range]:
        return source.decimal_extremes() if isinstance(source, ParquetSource) else {}

    def among(self, value: object, kind: pa.DataType) -> bool:
        # (a Decimal shows its digits and its sign: 0 among hundredths stays 0, not
        # 0.00, and -0.00 stays negative)
        if not isinstance(value, Decimal) or self.compared(value, kind) is None:
            return False
        sign, _, exponent = value.as_tuple()
        return exponent == -kind.scale and not (sign and not value)

    def compared(
        self, value: object, kind: pa.DataType, how: str | None = None
    ) -> object:
        # (a NumPy integer does not compare with a Decimal)
        if isinstance(value, float) and how is not None:
            value = _beside_float(value, kind.scale, how)
        elif isinstance(value, int):
            value = Decimal(int(value))
        if not isinstance(value, Decimal) or not held_by(value, kind):
            return None  # (Arrow may have no type for both)
        return value

    def casts_alike(self, target: object) -> bool:
        # (``decimals_as_floats``; the text of a small Decimal has an exponent)
        try:
            dtype = pandas_dtype(target)
        except TypeError:
            return False
        return isinstance(dtype, np.dtype) and dtype.kind == "f" and dtype.itemsize >= 4


def held_in_arrow(plan: LogicalPlan) -> tuple[LogicalPlan, dict[str, LazyDtype]]:
    """``plan`` with the date and decimal columns of its files held in Arrow where
    nothing but the time shows it, and the types that the result has for columns that
    are of another type in this plan: those columns, and counts of them."""
    plan, types = _held(plan, _Dates())
    plan, more = _held(plan, _Decimals())
    return plan, {**more, **types}


def _held(
    plan: LogicalPlan, kind: _Dates | _Decimals
) -> tuple[LogicalPlan, dict[str, LazyDtype]]:
    uses = _Uses(kind)
    uses.columns(plan)
    held = uses.held()
    if not held:
        return plan, {}
    uses = _Uses(kind, held)
    result = uses.columns(plan)
    new = _HeldInArrow(held, uses.types, uses.changed, uses.above).optimize(plan)
    before, after = plan.resolve_schema(), new.resolve_schema()
    types = {}
    for name in before.names:
        if name not in after or _alike(after[name], before[name]):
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


def _alike(one: LazyDtype, other: LazyDtype) -> bool:
    """Whether a column of the two types is the same in a result. (Objects may be
    missing whatever the type says.)"""
    both = np.dtype(object)
    return one == other or (
        one.arrow_type is None
        and other.arrow_type is None
        and one.to_pandas_dtype() == both
        and other.to_pandas_dtype() == both
    )


class _HeldInArrow(PlanVisitor):
    def __init__(
        self,
        held: Origins,
        types: dict[tuple[int, str], pa.DataType],
        changed: dict[int, dict[str, object]],
        above: dict[int, tuple[Expr, ...]],
    ) -> None:
        self._above = above
        self._held: dict[int, dict[str, pa.DataType]] = {}
        for source, name in held:
            if not name.startswith(_COMPUTED):
                self._held.setdefault(source, {})[name] = types[source, name]
        self._changed = changed

    def _dispatch(self, plan: LogicalPlan) -> LogicalPlan:
        new = super()._dispatch(plan)
        changed = self._changed.get(id(plan))
        if changed:
            new = dataclasses.replace(new, **changed)  # type: ignore[type-var]
        above = self._above.get(id(plan))
        if above:
            return Project(new, above)
        types = self._held.get(id(plan))
        if types and isinstance(new, (ParquetSource, CSVSource)):
            return new.held_in_arrow(types)
        return new


class _Uses:
    """What a plan does with the date (or decimal) columns of its files, and its
    expressions with those columns ``held`` in Arrow."""

    def __init__(self, kind: _Dates | _Decimals, held: Origins = _NONE) -> None:
        self._kind = kind
        self._held = held
        # the Arrow types of the columns, and of values computed from them (which
        # are held if the columns are: the key is that of the expression)
        self.types: dict[tuple[int, str], pa.DataType] = {}
        self._ranges: dict[tuple[int, str], Range] = {}
        # the new values of the fields of plan nodes, by the node's id
        self.changed: dict[int, dict[str, object]] = {}
        # the expressions of a projection to put above a plan node
        self.above: dict[int, tuple[Expr, ...]] = {}
        self._columns: dict[int, Columns] = {}
        self._found: set[tuple[int, str]] = set()
        # columns that have to be objects
        self._objects: set[tuple[int, str]] = set()
        # columns that are all held as dates, or none of them
        self._alike: list[Origins] = []

    def held(self) -> Origins:
        """The columns that can be held in Arrow."""
        changed = True
        while changed:
            changed = False
            for group in self._alike:
                if group & self._objects and not group <= self._objects:
                    self._objects |= group
                    changed = True
        return frozenset(self._found - self._objects)

    def columns(self, plan: LogicalPlan) -> Columns:
        """The columns of ``plan`` that hold values of the kind."""
        found = self._columns.get(id(plan))
        if found is None:
            found = self._columns[id(plan)] = self._columns_of(plan)
        return found

    def _columns_of(self, plan: LogicalPlan) -> Columns:
        if isinstance(plan, (ParquetSource, CSVSource)):
            names = self._kind.columns(plan)
            origins = {name: frozenset({(id(plan), name)}) for name in names}
            self._found |= {(id(plan), name) for name in names}
            self.types.update({(id(plan), name): names[name] for name in names})
            if self._kind.arithmetic:
                told = self._kind.ranges(plan)
                for name, kind in names.items():
                    most = 10**kind.precision - 1
                    self._ranges[id(plan), name] = told.get(name, (-most, most))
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
        if not all(each) or len({self.types[origin] for origin in group}) > 1:
            self._as_objects([group])
        elif len(group) > 1:
            self._alike.append(group)
        return group

    def _type_of(self, group: Origins) -> pa.DataType | None:
        """The Arrow type of the columns of ``group``, if they have one."""
        types = {self.types[origin] for origin in group}
        return types.pop() if len(types) == 1 else None

    def _joined(self, plan: Join, left: Columns, right: Columns) -> Columns:
        merged = join_merged_keys(plan)
        pairs = {
            (one, other): self._as_one([left.get(one, _NONE), right.get(other, _NONE)])
            for one, other in plan.key_pairs()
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
        # what is made of the aggregates above them, and the counts it needs
        above: list[IRNode] = []
        counts: list[Expr] = []
        taken = {
            *plan.resolve_schema().names,
            *plan.children()[0].resolve_schema().names,
        }
        for expr in exprs:
            top = expr._ir
            node = top.arg if isinstance(top, Alias) else top
            name = extract_output_name(expr)
            value: IRNode = FieldRef(name)
            if isinstance(node, Call) and node.is_aggregate:
                function = node.function
                node, origins, complete = self._call(node, columns)
                if origins:
                    out[name] = origins
                if complete is not None and function in _OF_SUMS:
                    number = _fresh_name(taken)
                    counted = dataclasses.replace(node, function="count")
                    counts.append(Expr(Alias(counted, number)))
                    top = Alias(node, name)
                    node = dataclasses.replace(node, function="sum")
                    value = Alias(_OF_SUMS[function](value, FieldRef(number)), name)
                # (the type of a count: see ``held_in_arrow``)
            else:
                self._only_objects(node, columns)
            new.append(_in_place_of(top, node))
            above.append(value)
        if counts:
            # (an aggregate node holds aggregates of columns and nothing else)
            keys = [FieldRef(extract_output_name(key)) for key in plan.group_by]
            changed = self.changed.setdefault(id(plan), {})
            changed["agg_exprs"] = (*map(Expr, new), *counts)
            self.above[id(plan)] = tuple(map(Expr, [*keys, *above]))
        else:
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
            if node.function in _COMPARISONS | _KNOWN | {"isin", "between"}:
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
            if origins and not self._kind.casts_alike(node.target_dtype):
                self._as_objects([origins])
            return _in_place_of(node, arg), _NONE
        if isinstance(node, Call):
            node, origins, complete = self._call(node, columns)
            return (node if complete is None else complete(node)), origins
        return node, _NONE

    def _call(
        self, node: Call, columns: Columns
    ) -> tuple[Call, Origins, Callable[[IRNode], IRNode] | None]:
        """A call for values held in Arrow, the origins of its values, and what makes
        of its result that for objects."""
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
            """Whether all values are of the kind, held alike."""
            values = list(values)
            groups = [found[id(v)] for v in values if not isinstance(v, Literal)]
            kind = self._type_of(self._as_one(groups))
            if kind is None or not all(groups):
                return False
            return all(
                (missing and value.value is None) or self._kind.among(value.value, kind)
                for value in values
                if isinstance(value, Literal)
            )

        held = bool(origins & self._held)
        one = len(node.args) == 1
        if function in _COMPARISONS or function == "not_equal":
            compared = self._compared(new, [found[id(arg)] for arg in node.args])
            if compared is not None:
                missing = function == "not_equal"
                if not held:
                    return new, _NONE, None
                return compared, _NONE, lambda x: _complete(x, missing)
        elif function in ("isin", "between") and one:
            compared = self._among(new, origins)
            if compared is not None:
                if not held:
                    return new, _NONE, None
                return compared, _NONE, lambda x: _complete(x, False)
        elif function in _KNOWN:
            # (a NumPy bool, as of objects: what follows may not take Arrow's)
            return new, _NONE, (_as_numpy_bool if held else None)
        elif function == "case_when":
            cases = node.kwargs["cases"]
            values = [value for _, value in cases]
            if node.kwargs.get("otherwise") is not None:
                values.append(node.kwargs["otherwise"])
            origins = _NONE.union(*(found.get(id(v), _NONE) for v in values))
            if not origins:
                return new, _NONE, None
            if alike(values, missing=True):
                return new, self._with_constants(node, origins, values), None
        elif function in _VALUES or function in self._kind.values:
            fill = node.kwargs.get("fill_value")
            values = list(node.args) if fill is None else [*node.args, Literal(fill)]
            if alike(values, missing=function == "coalesce"):
                return new, self._with_constants(node, origins, values), None
        elif function in _ARITHMETIC and self._kind.arithmetic:
            sides = [found[id(arg)] for arg in node.args]
            computed = self._computed(node, new, sides, held)
            if computed is not None:
                return (*computed, None)
        elif function in ("negate", "abs") and one and self._kind.arithmetic:
            signed = self._signed(node, origins)
            if signed is not None:
                return new, signed, None
        elif function in ("sum", "mean") and one and self._kind.arithmetic:
            if self._adds_up(origins):
                if not held:
                    return new, _NONE, None
                return new, _NONE, lambda x: _of_sum(x, function)
        elif function in _COUNTS and one:
            return new, _NONE, (lambda x: Cast(x, "int64")) if held else None
        elif function == "dt_date" and one and self._kind.parts:
            dates = new.args[0]
            return new, origins, (lambda _: dates) if held else None
        elif function.startswith("dt_") and one and self._kind.parts:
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

    def _range_of(self, group: Origins) -> Range:
        ranges = [self._ranges[origin] for origin in group]
        return min(low for low, _ in ranges), max(high for _, high in ranges)

    def _new_values(
        self, node: Call, of: Origins, kind: pa.DataType, within: Range
    ) -> Origins:
        """The origin of values that ``node`` computes from those of ``of``: held in
        Arrow if and only if they are."""
        key = (id(node), _COMPUTED + str(hash(tuple(sorted(of)))))
        self.types[key] = kind
        self._ranges[key] = within
        self._found.add(key)
        self._alike.append(of | {key})
        return frozenset({key})

    def _with_constants(
        self, node: Call, origins: Origins, values: Iterable[IRNode]
    ) -> Origins:
        """The origins of values that are those of ``origins`` or constants."""
        constants = [
            _as_whole_number(value.value)
            for value in values
            if isinstance(value, Literal) and isinstance(value.value, Decimal)
        ]
        kind = self._type_of(origins)
        if not self._kind.arithmetic or not constants or kind is None:
            return origins
        numbers = [number for number, _ in constants]
        low, high = self._range_of(origins)
        within = min(low, *numbers), max(high, *numbers)
        return self._new_values(node, origins, kind, within)

    def _computed(
        self, node: Call, new: Call, sides: list[Origins], held: bool
    ) -> tuple[Call, Origins] | None:
        """A sum, difference or product of decimals in Arrow, with the columns in the
        digits that they hold, and the origin of its values. None if ``Decimal``
        objects may give another result, or Arrow none."""
        kinds, ranges, args = [], [], []
        for arg, origins in zip(new.args, sides, strict=True):
            if isinstance(arg, Literal):
                constant = _as_decimal(arg.value)
                if constant is None:
                    return None
                number, kind = _as_whole_number(constant)
                within = (number, number)
                if held and constant is not arg.value:
                    arg = Literal(constant)  # (a whole number: Arrow's are wider)
            else:
                stored = self._type_of(self._as_one([origins]))
                if stored is None:
                    return None
                within = self._range_of(origins)
                kind = _with_digits_of(within, stored)
                if held and kind != stored:
                    arg = Cast(arg, ArrowDtype(kind))
            kinds.append(kind)
            ranges.append(within)
            args.append(arg)
        try:
            empty = [pa.nulls(0, kind) for kind in kinds]
            result = pc.call_function(node.function, empty).type
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            return None  # (more digits than an Arrow decimal has)
        reach = _range_of_result(node.function, kinds, ranges)
        if reach is None or _digits(reach) > _EXACT_DIGITS:
            return None
        origins = _NONE.union(*sides)
        return (
            dataclasses.replace(new, args=tuple(args)),
            self._new_values(node, origins, result, reach),
        )

    def _signed(self, node: Call, origins: Origins) -> Origins | None:
        """The origin of the negated or absolute values of ``origins``."""
        kind = self._type_of(self._as_one([origins]))
        low, high = self._range_of(origins) if kind is not None else (0, 0)
        if kind is None or _digits((low, high)) > _EXACT_DIGITS:
            return None  # (Python rounds these too)
        if node.function == "negate":
            within = (-high, -low)
        else:
            within = (
                (0 if low <= 0 <= high else min(abs(low), abs(high))),
                max(abs(low), abs(high)),
            )
        return self._new_values(node, origins, kind, within)

    def _adds_up(self, origins: Origins) -> bool:
        """Whether Arrow adds up the values of ``origins`` with every digit."""
        kind = self._type_of(self._as_one([origins]))
        return kind is not None and _digits(self._range_of(origins)) <= _SUMMED_DIGITS

    def _compared(self, node: Call, sides: list[Origins]) -> Call | None:
        """A comparison with its constant as Arrow takes it; None if the two sides are
        not values held alike, or Arrow would not answer as the objects do."""
        columns = [
            origins
            for origins, arg in zip(sides, node.args, strict=True)
            if not isinstance(arg, Literal)
        ]
        kind = self._type_of(self._as_one(columns))
        if kind is None or not all(columns):
            return None
        args = []
        for place, arg in enumerate(node.args):
            if isinstance(arg, Literal):
                # (of order: the values on the left, the constant on the right)
                how = (_ORDERS if place else _TURNED).get(node.function)
                value = self._kind.compared(arg.value, kind, how)
                if value is None:
                    return None
                if value is not arg.value:
                    arg = Literal(value)
            args.append(arg)
        if all(a is b for a, b in zip(args, node.args, strict=True)):
            return node
        return dataclasses.replace(node, args=tuple(args))

    def _among(self, node: Call, origins: Origins) -> Call | None:
        """An ``isin`` or a ``between`` with its constants as Arrow takes them; None
        if Arrow would not answer as the objects do."""
        kind = self._type_of(origins)
        names = ["values"] if node.function == "isin" else ["left", "right"]
        if kind is None or not all(name in node.kwargs for name in names):
            return None
        kwargs = dict(node.kwargs)
        for name in names:
            given = kwargs[name]
            if node.function == "isin":
                values = [
                    v if v is None else self._kind.compared(v, kind) for v in given
                ]
                if any(
                    v is None and g is not None
                    for v, g in zip(values, given, strict=True)
                ):
                    return None
                kwargs[name] = type(given)(values)
            else:
                ends = node.kwargs.get("inclusive", "both")
                how = _ENDS[name] + ("_equal" if ends in ("both", name) else "")
                kwargs[name] = self._kind.compared(given, kind, how)
                if kwargs[name] is None:
                    return None
        return dataclasses.replace(node, kwargs=kwargs)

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


def _as_numpy_bool(node: IRNode) -> IRNode:
    return Cast(node, "bool")


def _beside_float(value: float, scale: int, how: str) -> Decimal | None:
    """The decimal of ``scale`` places that answers a comparison of such decimals
    with a float as the float does. Python compares the two exactly, and 0.05 as a
    float is a little more than 0.05: ``>= 0.05`` is ``>= Decimal("0.06")`` for
    hundredths."""
    if not math.isfinite(value):
        return None
    above, below = value.as_integer_ratio()
    above *= 10**scale
    # (the whole numbers of the last place at and next to the float)
    low = above // below
    high = -(-above // below)
    whole = low if how in ("greater", "less_equal") else high
    digits = tuple(int(digit) for digit in str(abs(whole)))
    return Decimal((int(whole < 0), digits, -scale))


def _as_decimal(value: object) -> Decimal | None:
    """A constant as the ``Decimal`` that Arrow computes with as Python does; None
    for another value."""
    if type(value) is int:
        value = Decimal(value)
    if not isinstance(value, Decimal) or not value.is_finite():
        return None
    sign, _, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    if exponent > 0 or (sign and not value):
        # (1E+2 has no digit of the ones, and Arrow no negative zero)
        return None
    return value


def _as_whole_number(value: Decimal) -> tuple[int, pa.DataType]:
    """``value`` as a whole number of its last place, and its Arrow type."""
    kind = pa.scalar(value).type
    return int(value.scaleb(kind.scale)), kind


def _digits(within: Range) -> int:
    return len(str(max(abs(within[0]), abs(within[1]))))


def _with_digits_of(within: Range, kind: pa.DataType) -> pa.DataType:
    """The type of the decimals of ``kind`` with no more digits than the values
    ``within`` have."""
    digits = max(_digits(within), kind.scale, 1)
    return pa.decimal128(digits, kind.scale) if digits < kind.precision else kind


def _range_of_result(
    function: str, kinds: list[pa.DataType], ranges: list[Range]
) -> Range | None:
    """The smallest and largest result of ``function`` for values in ``ranges``, as
    whole numbers of the result's last place. None if a product may be the negative
    zero of Python, which Arrow does not have."""
    (low, high), (other_low, other_high) = ranges
    if function == "multiply":
        if (low <= 0 <= high and other_low < 0) or (
            other_low <= 0 <= other_high and low < 0
        ):
            return None
        products = [a * b for a in (low, high) for b in (other_low, other_high)]
        return min(products), max(products)
    # (in the places of the one that has more)
    scale = max(kind.scale for kind in kinds)
    by, other_by = (10 ** (scale - kind.scale) for kind in kinds)
    low, high, other_low, other_high = (
        low * by,
        high * by,
        other_low * other_by,
        other_high * other_by,
    )
    if function == "add":
        return low + other_low, high + other_high
    return low - other_high, high - other_low


def _with_function(node: IRNode, function: str) -> IRNode:
    """An aggregate, or one over a window, as another aggregate of the same values."""
    assert isinstance(node, Call)
    if node.function == "window":
        inner = _with_function(node.args[0], function)
        return dataclasses.replace(node, args=(inner, *node.args[1:]))
    return dataclasses.replace(node, function=function)


def _sum_of_objects(total: IRNode, number: IRNode) -> IRNode:
    """A sum of Arrow decimals as that of ``Decimal`` objects: the whole number 0
    where ``number``, that of the values, is 0."""
    zero = Expr(Cast(Literal(0), "object"))
    return when(Expr(number) == 0).then(zero).otherwise(Expr(Cast(total, "object")))._ir


def _mean_of_sum(total: IRNode, number: IRNode) -> IRNode:
    """The mean of Arrow decimals as the float nearest to their sum, divided by their
    number."""
    return Call("divide", (Cast(total, "float64"), Cast(number, "float64")))


# What is made of a sum of Arrow decimals and the number of the values
_OF_SUMS = {"sum": _sum_of_objects, "mean": _mean_of_sum}


def _of_sum(node: IRNode, function: str) -> IRNode:
    """``function`` (a sum or a mean) of Arrow decimals, ``node`` being it in Arrow,
    as objects have it."""
    total = _with_function(node, "sum")
    return _OF_SUMS[function](total, _with_function(node, "count"))


def _fresh_name(taken: set[str]) -> str:
    """A name for a column that no column of ``taken`` has, which gets it."""
    number = 0
    while f"__number_{number}__" in taken:
        number += 1
    taken.add(f"__number_{number}__")
    return f"__number_{number}__"
