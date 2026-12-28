"""
Group rows once before conditions split them, and before joins if possible.

A pivot in SQL adds up a column under one condition after the other: ``sum(CASE WHEN
d_day_name = 'Sunday' THEN price END)``, and so on for each day. Every sum passes over
all rows of the join of sales and dates. With one row for each date (or day name) the
conditions are asked of few rows. The pass finds such aggregates and puts a group-by
below them, whose keys are the columns that the rest of the query needs. It goes below
the joins if they keep most rows::

    Aggregate(week, sum(when(day == "Sunday").then(price)), ...)
      Join(date = d_date)
        sales
        dates

    Aggregate(week, sum(when(day == "Sunday").then(total)), ...)
      Join(date = d_date)
        Aggregate(date, sum(price) as total)
          sales
        dates

The same is done where a joined table gives keys: TPC-DS q11 adds up what each customer
paid, by eight columns of the customer's. With one row for each customer and year these
are looked up and compared once, not for each of ten million sales. So does a distinct
of texts (q38, q87). Numbers are cheap to compare, but looking them up still takes more
time than adding up by the number that the table is joined by (q23).

A join may repeat the rows of a group: each of them counts as often as before. The
groups come in the same order, that of their first rows. Sums of floats are added in
another order, as they are by several threads (TPC-DS q2, q43, q59, q66; Yan & Larson,
"Eager Aggregation and Lazy Aggregation", VLDB 1995).
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from enum import Enum
from functools import partial
import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import (
    Expr,
    col,
    lit,
    when,
)
from pandas.lazy.expr_props import (
    child_nodes,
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
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
    renamed_column,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.cardinality import wanted_values
from pandas.lazy.optimize.join_reorder import (
    FILES,
    all_rows,
    rows_of_joins,
)
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.repeats import share_of_different
from pandas.lazy.optimize.tested_values import (
    distinct_values,
    tested_value,
)
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
    replace_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Concat,
    Distinct,
    Filter,
    Join,
    Project,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

# Rows times conditions that make a second group-by worth it
_EARLY_MIN_ROWS = 100_000
# The same where the reason are keys of a joined table: fewer are looked up in less time
# than the second group-by takes
_KEYS_MIN_ROWS = 300_000
# The same for a distinct, which compares the texts themselves
_DISTINCT_MIN_ROWS = 20_000
# Aggregates with a condition, of which there have to be several
_MIN_CONDITIONS = 2
# Rows for each of the first groups, or more
_ROWS_PER_GROUP = 20
# The same where the reason are keys of a joined table that are texts
_ROWS_PER_TEXT = 4
# The same where they are numbers, which are looked up in less time, and the most groups
# with so few rows
_ROWS_PER_NUMBER = 8
_MOST_FOR_NUMBERS = 1_000_000
# The most groups by several numbers of a file, whose rows are grouped in batches: a
# batch has to have more rows than there are groups
_MOST_IN_BATCHES = 150_000
# What it costs to group a row and to have one more group, in rows that a join reads
_ROW_COST = 2
_GROUP_COST = 4


class _Reason(Enum):
    """Why rows are grouped early."""

    CONDITIONS = "conditions"
    TEXTS = "texts that a joined table gives as keys"
    NUMBERS = "other keys that it gives"

    @property
    def min_rows(self) -> int:
        return _EARLY_MIN_ROWS if self is _Reason.CONDITIONS else _KEYS_MIN_ROWS

    def is_worth(self, groups: float, rows: float) -> bool:
        """Whether so many rows are to become so many groups."""
        if self is _Reason.TEXTS:
            return groups * _ROWS_PER_TEXT <= rows
        if groups * _ROWS_PER_GROUP <= rows:
            return True
        return (
            self is _Reason.NUMBERS
            and groups <= _MOST_FOR_NUMBERS
            and groups * _ROWS_PER_NUMBER <= rows
        )


# Larger expressions are not looked into
_MOST_NODES = 500
_FUNCTIONS = frozenset({"sum", "count", "min", "max"})


class EarlyGroups(PlanVisitor):
    """A group-by below aggregates with conditions, and below joins."""

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        plan = self.over_visited(plan)
        return _grouped_early(plan) or _averaged_late(plan) or plan

    def visit_distinct(self, plan: Distinct) -> LogicalPlan:
        plan = self.over_visited(plan)
        return _distinct_early(plan) or plan


def _grouped_early(plan: Aggregate) -> LogicalPlan | None:
    if not plan.group_by:
        return None
    computed = _computed_below(plan.input)
    if computed is None:
        return None
    below, inputs = computed
    found = _read(plan, below, inputs)
    if found is None:
        return None
    keys, aggregates = found
    conditions = sum(a.has_condition for a in aggregates)
    reason = _Reason.CONDITIONS
    if conditions < _MIN_CONDITIONS:
        if not aggregates or not _joins_keys(below, keys):
            return None
        reason = (
            _Reason.TEXTS if _joins_keys(below, keys, texts=True) else _Reason.NUMBERS
        )
    rows = rows_of_joins(below, counted=reason is _Reason.CONDITIONS)
    if rows is None or rows * max(conditions, 1) < reason.min_rows:
        return None
    place = _best_place(below, keys, aggregates, reason)
    if place is None and reason is _Reason.CONDITIONS:
        by_value = _by_tested_value(below, keys, aggregates)
        if by_value is not None:
            below, aggregates = by_value
            place = _best_place(below, keys, aggregates, reason)
    out = None if place is None else _in_two(plan, below, keys, aggregates, place)
    return None if out is None else _of_types(out, plan.resolve_schema())


def _by_tested_value(
    below: LogicalPlan, keys: dict[str, IRNode], aggregates: list[_Aggregated]
) -> tuple[LogicalPlan, list[_Aggregated]] | None:
    """``tested_value`` for the conditions of ``aggregates``."""
    conditions = [c for a in aggregates for c, _ in a.cases if c is not None]
    kept = _columns_of(keys.values()).union(
        *(_columns_of(a.values()) for a in aggregates)
    )
    found = tested_value(below, conditions, kept)
    if found is None:
        return None
    below, tests = found[0], iter(found[1])
    return below, [
        replace(a, cases=tuple((c and next(tests), value) for c, value in a.cases))
        for a in aggregates
    ]


def _averaged_late(plan: Aggregate) -> LogicalPlan | None:
    """``plan`` with its means from sums and counts, if these are grouped early."""
    calls = {extract_output_name(e): _value(e._ir) for e in plan.agg_exprs}
    means = {
        name: call.args[0].name
        for name, call in calls.items()
        if isinstance(call, Call)
        and call.function == "mean"
        and not call.kwargs
        and isinstance(call.args[0], FieldRef)
    }
    if not means:
        return None
    schema = plan.input.resolve_schema()
    taken = {*schema.names, *plan.resolve_schema().names}
    # what is added up of each column, and the names of its sum and count
    added, parts = [], {}
    for column in dict.fromkeys(means.values()):
        if not _is_number(schema[column]) or is_decimal(schema[column]):
            return None  # (the mean of decimals is one)
        value, names = column, []
        if not is_float64(schema[column]):
            # (a sum of integers may not fit)
            value = fresh_name("early float", taken)
            rounded = Cast(FieldRef(column), "float64", rounds=True)
            added.append(Expr(rounded).alias(value))
            taken.add(value)
        for function in ("sum", "count"):
            names.append(fresh_name(f"mean {function}", taken))
            taken.add(names[-1])
        parts[column] = value, *names
    exprs = [e for e in plan.agg_exprs if extract_output_name(e) not in means]
    for column, (value, total, count) in parts.items():
        exprs += [col(value).sum().alias(total), col(column).count().alias(count)]
    source = plan.input
    if added:
        source = Project(source, (*map(col, schema.names), *added))
    out = _grouped_early(Aggregate(source, plan.group_by, tuple(exprs)))
    if out is None:
        return None
    wanted = list(plan.group_by)
    for name in calls:
        if name in means:
            _, total, count = parts[means[name]]
            mean = when(col(count) > 0).then(col(total) / col(count))
            wanted.append(mean.otherwise(lit(None)).alias(name))
        else:
            wanted.append(col(name))
    return _of_types(Project(out, tuple(wanted)), plan.resolve_schema())


def _distinct_early(plan: Distinct) -> LogicalPlan | None:
    """``plan`` with the rows of a joined table made distinct before the join."""
    if plan.subset is not None:
        return None
    computed = _computed_below(plan.input)
    below, keys = computed or (plan, None)
    if keys is None or not all(map(is_row_wise, keys.values())):
        return None
    if not _joins_keys(below, keys, texts=True):
        return None
    rows = rows_of_joins(below)
    if rows is None or rows < _DISTINCT_MIN_ROWS:
        return None
    place = _best_place(below, keys, [], _Reason.TEXTS)
    if place is None:
        return None
    names = sorted(_read_of(place, keys, []))
    joined_again = _joined_again(place, _distinct_rows(place.node, names))
    if joined_again is None:
        return None
    exprs = tuple(_named(node, name) for name, node in keys.items())
    return Distinct(Project(joined_again, exprs))


def _distinct_rows(plan: LogicalPlan, names: list[str]) -> LogicalPlan:
    """The distinct rows of the columns ``names`` of ``plan``. If a smaller table that
    is joined there gives one that is no number, such as the date of a day, the rows are
    told apart by the number that the table is joined by, and it is joined again."""

    def rows(source: LogicalPlan, columns: Iterable[str]) -> LogicalPlan:
        return Project(source, tuple(map(col, columns)))

    by_values = Distinct(rows(plan, names))
    if not isinstance(plan, Join) or plan.how != "inner" or len(plan.key_pairs()) != 1:
        return by_values
    sides = [plan.left, plan.right]
    small = int(_largest_table(plan.left) >= _largest_table(plan.right))
    ours, theirs = (sides[i].resolve_schema() for i in (1 - small, small))
    keys = plan.key_pairs()[0]
    our_key, their_key = keys[1 - small], keys[small]
    found = [n for n in theirs.names if n in names and n != their_key]
    if (
        all(_is_plain(theirs[name]) for name in found)
        or not _is_plain(ours[our_key])
        or set(ours.names)
        & set(theirs.names) - {our_key if our_key == their_key else ""}
    ):
        return by_values
    # (not where few values belong to many keys, as a category does to its items)
    values = _combinations(sides[small], set(found))
    if values is None or values * 2 < (rows_of_joins(sides[small]) or math.inf):
        return by_values

    def joined(large: LogicalPlan, columns: list[str]) -> LogicalPlan:
        inputs = [large, large]
        inputs[small] = rows(sides[small], columns)
        return replace(plan, left=inputs[0], right=inputs[1])

    first = [n for n in names if n not in found and n != our_key]
    distinct = Distinct(rows(joined(sides[1 - small], [their_key]), [our_key, *first]))
    return rows(joined(distinct, [their_key, *found]), names)


def _is_plain(dtype: LazyDtype) -> bool:
    """Whether values are compared as numbers, those of NumPy or its times."""
    return dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype).kind in "iufmM"


def _joins_keys(
    plan: LogicalPlan, keys: dict[str, IRNode], texts: bool = False
) -> bool:
    """Whether the smaller table of a join on top of ``plan`` gives one of the ``keys``,
    if ``texts`` one that is a text."""
    names = _columns_of(keys.values())
    if texts:
        schema = plan.resolve_schema()
        names = {name for name in names if schema[name].category == "string"}
    while names and isinstance(plan, Join) and plan.how == "inner":
        origin = build_join_column_mapping(plan)
        larger, smaller = origin.left_columns, origin.right_columns
        left_is_larger = _largest_table(plan.left) >= _largest_table(plan.right)
        if not left_is_larger:
            larger, smaller = smaller, larger
        if names & smaller.keys():
            return True
        names = {larger[name] for name in names}
        plan = plan.left if left_is_larger else plan.right
    return False


def _largest_table(plan: LogicalPlan) -> int:
    """The rows of the largest table that is read below ``plan``."""
    return max(all_rows(node) for node in each_node(plan) if not node.children())


def _of_types(plan: LogicalPlan, wanted: Schema) -> LogicalPlan | None:
    """``plan`` with its columns in the ``wanted`` types; None for other than numbers.
    (A sum of the constant 1 is of NumPy, the numbers of an Arrow column's rows are
    not.)"""
    schema = plan.resolve_schema()
    exprs = []
    for name in wanted.names:
        dtype = wanted[name].to_pandas_dtype()
        same = schema[name].to_pandas_dtype() == dtype
        if not same and not (schema[name].is_numeric() and wanted[name].is_numeric()):
            return None
        exprs.append(col(name) if same else col(name).cast(dtype).alias(name))
    if all(isinstance(e._ir, FieldRef) for e in exprs):
        return plan
    return Project(plan, tuple(exprs))


def _computed_below(
    plan: LogicalPlan,
) -> tuple[LogicalPlan, dict[str, IRNode] | None] | None:
    """The first node below ``plan`` that is no projection, and the columns of
    ``plan`` computed from it (None: they are its own). None if one of them would be
    a very large expression: each projection may read a column many times."""
    inputs: dict[str, IRNode] | None = None
    while isinstance(plan, Project):
        exprs = {extract_output_name(e): _value(e._ir) for e in plan.exprs}
        if inputs is None:
            inputs = exprs
        else:
            sizes = {name: _size(ir, {}) for name, ir in exprs.items()}
            if any(_size(ir, sizes) > _MOST_NODES for ir in inputs.values()):
                return None
            inputs = {n: replace_columns(ir, exprs) for n, ir in inputs.items()}
        plan = plan.input
    return plan, inputs


def _size(node: IRNode, sizes: Mapping[str, int]) -> int:
    """The nodes of ``node`` with expressions of these ``sizes`` for its columns."""
    if isinstance(node, FieldRef):
        return sizes.get(node.name, 1)
    return 1 + sum(_size(child, sizes) for child in child_nodes(node) or ())


def _value(node: IRNode) -> IRNode:
    return node.arg if isinstance(node, Alias) else node


@dataclass
class _Aggregated:
    """One aggregate: ``function`` of ``value``, which holds where ``cases`` say so."""

    name: str
    function: str
    cases: tuple[tuple[IRNode | None, IRNode], ...]
    otherwise: IRNode

    @property
    def has_condition(self) -> bool:
        return self.cases[0][0] is not None

    def conditions(self) -> set[str]:
        return _columns_of(c for c, _ in self.cases if c is not None)

    def values(self) -> list[IRNode]:
        """What is read of the rows; constants are not."""
        nodes = [value for _, value in self.cases] + [self.otherwise]
        return [node for node in nodes if not isinstance(node, Literal)]


_MISSING = Literal(None)


def _read(
    plan: Aggregate, below: LogicalPlan, inputs: dict[str, IRNode] | None
) -> tuple[dict[str, IRNode], list[_Aggregated]] | None:
    """The keys of ``plan`` and its aggregates, of the columns of ``below``."""

    def computed(name: str) -> IRNode:
        return FieldRef(name) if inputs is None else inputs[name]

    keys = {}
    for expr in plan.group_by:
        pair = renamed_column(expr)
        if pair is None or pair[0] != pair[1]:
            return None
        keys[pair[1]] = computed(pair[1])
    schema = below.resolve_schema()
    aggregates = []
    for expr in plan.agg_exprs:
        call = _value(expr._ir)
        if (
            not isinstance(call, Call)
            or call.function not in _FUNCTIONS
            or call.kwargs
            or len(call.args) != 1
            or not isinstance(call.args[0], FieldRef)
        ):
            return None
        node = computed(call.args[0].name)
        cases: tuple[tuple[IRNode | None, IRNode], ...] = ((None, node),)
        otherwise: IRNode = _MISSING
        if isinstance(node, Call) and node.function == "case_when":
            cases = tuple((c, _value(v)) for c, v in node.kwargs["cases"])
            otherwise = _value(node.kwargs.get("otherwise") or _MISSING)
        elif isinstance(node, FieldRef) and call.function == "count":
            if never_missing(below, node.name):
                cases = ((None, Literal(1)),)  # (it counts the rows)
        found = _Aggregated(extract_output_name(expr), call.function, cases, otherwise)
        aggregates.append(found)
        if not is_row_wise(node):
            return None
        for part in (v for _, v in (*cases, (None, otherwise))):
            if not _has_state(part, found.function, schema):
                return None
    if not all(map(is_row_wise, keys.values())):
        return None
    return keys, aggregates


def _has_state(value: IRNode, function: str, schema: Schema) -> bool:
    """Whether the aggregate of a value follows from those of groups of its rows."""
    if isinstance(value, Literal):
        number = isinstance(value.value, (int, float)) and value.dtype is None
        whole = number and not isinstance(value.value, (bool, np.bool_))
        return value.value is None or (whole and math.isfinite(value.value))
    if function == "count":
        return True
    return _is_number(infer_expr_dtype(value, schema))


def _is_number(dtype: LazyDtype) -> bool:
    """Integers, float64 of NumPy and Arrow, and decimals. (The sums of narrower floats
    would be rounded twice, and a masked one may be NaN or missing.)"""
    if dtype.categorical is not None or not dtype.is_numeric() or dtype.is_boolean():
        return False
    if dtype.numpy_dtype is None:
        return dtype.arrow_type is not None
    kind = np.dtype(dtype.numpy_dtype).kind
    if kind == "f":
        return dtype.numpy_dtype == np.float64 and dtype.na_semantics != "na"
    return kind in "iu"


def is_decimal(dtype: LazyDtype) -> bool:
    return dtype.arrow_type is not None and pa.types.is_decimal(dtype.arrow_type)


def is_float64(dtype: LazyDtype) -> bool:
    return str(dtype.arrow_type or dtype.numpy_dtype) in ("float64", "double")


def _columns_of(nodes: Iterable[IRNode]) -> set[str]:
    return {name for node in nodes for name in get_referenced_columns(Expr(node))}


# ---------------------------------------------------------------------------
# Where the first group-by goes
# ---------------------------------------------------------------------------


@dataclass
class _Place:
    """``node``, whose rows are grouped, is read through ``joins`` (each with whether
    it is their left side) by the aggregate, which calls its columns ``names``."""

    node: LogicalPlan
    joins: tuple[tuple[Join, bool], ...]
    names: dict[str, str]
    # the keys that the joins have on this side, and whether a row in which one is
    # missing is in none of their results
    join_keys: dict[str, bool]


def _best_place(
    below: LogicalPlan,
    keys: dict[str, IRNode],
    aggregates: list[_Aggregated],
    reason: _Reason,
) -> _Place | None:
    """The place that is estimated to cost least; None if there is none with few
    groups, or none at which a group-by keeps the rows it has to. If joined tables that
    give keys are the ``reason``, these joins are to come after it."""
    best, least = None, math.inf
    # (the limits for the other reasons were measured with the lower estimates)
    counted = reason is _Reason.CONDITIONS
    for place in _places(below, keys, aggregates):
        if reason is not _Reason.CONDITIONS and not (
            _keep_all_rows(place)
            and not _joins_keys(
                place.node, _still(place, keys), texts=reason is _Reason.TEXTS
            )
        ):
            continue
        if reason is _Reason.NUMBERS and isinstance(_below_rows(place.node), Join):
            continue  # (a chain of joins looks more numbers up in little time)
        rows = rows_of_joins(place.node, counted)
        if rows is None:
            continue
        read = _read_of(place, keys, aggregates)
        groups = _combinations(place.node, read, counted)
        if reason is _Reason.TEXTS and not (groups and reason.is_worth(groups, rows)):
            groups = rows * share_of_different(place.node, read)
        if groups is None or not reason.is_worth(groups, rows):
            continue
        if reason is _Reason.NUMBERS and groups > _MOST_IN_BATCHES and len(read) > 1:
            if any(isinstance(node, FILES) for node in each_node(place.node)):
                continue
        kept, _ = _group_columns(place, keys, aggregates)
        if aggregates and not all(kept.values()):
            continue
        cost = _rows_joined(place.node) + rows * _ROW_COST + groups * _GROUP_COST
        if cost < least:
            best, least = place, cost
    return best


def _below_rows(plan: LogicalPlan) -> LogicalPlan:
    """What the filters and projections on top of ``plan`` read."""
    while isinstance(plan, (Filter, Project)):
        plan = plan.input
    return plan


def _keep_all_rows(place: _Place) -> bool:
    """Whether the joins after a place are with whole tables. (Another may drop most
    rows, more than an estimate tells, and then the rows are not to be grouped before
    it: TPC-H q18 asks for the 57 orders of 1,500,000 with a sum above 300.)"""
    for join, is_left in place.joins:
        other = join.right if is_left else join.left
        while isinstance(other, Project):
            other = other.input
        if other.children() or getattr(other, "predicate", None) is not None:
            return False
    return True


def _still(place: _Place, keys: dict[str, IRNode]) -> dict[str, IRNode]:
    """The columns of the ``keys`` that a place has."""
    names = _columns_of(keys.values())
    return {n: FieldRef(place.names[n]) for n in names if n in place.names}


def _places(
    below: LogicalPlan, keys: dict[str, IRNode], aggregates: list[_Aggregated]
) -> Iterator[_Place]:
    """``below``, and the inputs of joins that have all the aggregated values."""
    values = _columns_of(node for a in aggregates for node in a.values())
    others = _columns_of(keys.values()).union(*(a.conditions() for a in aggregates))
    place = _Place(below, (), {name: name for name in values | others}, {})
    while True:
        yield place
        join = place.node
        if not isinstance(join, Join) or join.how != "inner":
            return
        on = join.on or join.left_on, join.on or join.right_on
        origin = build_join_column_mapping(join)
        left_first = _largest_table(join.left) >= _largest_table(join.right)
        for is_left in (left_first, not left_first):
            source = origin.left_columns if is_left else origin.right_columns
            if all(place.names[name] in source for name in values):
                break
        else:
            return
        here, there = on if is_left else on[::-1]
        other = join.right if is_left else join.left
        if not here or not there:
            return
        join_keys = {
            source[k]: drops for k, drops in place.join_keys.items() if k in source
        }
        for key, other_key in zip(here, there, strict=True):
            drops = never_missing(other, other_key)
            join_keys[key] = join_keys.get(key, False) or drops
        place = _Place(
            join.left if is_left else join.right,
            (*place.joins, (join, is_left)),
            {t: source[name] for t, name in place.names.items() if name in source},
            join_keys,
        )


def _group_columns(
    place: _Place, keys: dict[str, IRNode], aggregates: list[_Aggregated]
) -> tuple[dict[str, bool], dict[str, IRNode]]:
    """What the rows of a place are grouped by: its columns that are read after it,
    with whether a row may be left out where one is missing (as a group-by does), and
    the keys of the aggregate that are computed at the place."""
    names = place.names
    kept = dict(place.join_keys)
    computed = {}
    read = set().union(*(a.conditions() for a in aggregates))
    for name, node in keys.items():
        columns = _columns_of([node])
        if isinstance(node, FieldRef):
            if node.name in names:
                kept[names[node.name]] = True
        elif columns and columns <= names.keys():
            computed[name] = substitute_columns(node, names)
        else:
            read |= columns
    for name in read & names.keys():
        column = names[name]
        kept[column] = kept.get(column, False) or never_missing(place.node, column)
    for column, drops in kept.items():
        kept[column] = drops or never_missing(place.node, column)
    return kept, computed


def _read_of(
    place: _Place, keys: dict[str, IRNode], aggregates: list[_Aggregated]
) -> set[str]:
    """The columns of a place that say which group a row is in."""
    kept, computed = _group_columns(place, keys, aggregates)
    return kept.keys() | _columns_of(computed.values())


def _rows_joined(plan: LogicalPlan) -> float:
    """The rows that the joins on top of ``plan`` read, but for their smaller sides."""
    total = 0.0
    while isinstance(plan, (Filter, Join, Project)):
        if not isinstance(plan, Join):
            plan = plan.input
            continue
        left, right = (rows_of_joins(side) or 0.0 for side in (plan.left, plan.right))
        total += max(left, right)
        plan = plan.left if left >= right else plan.right
    return total


def _combinations(
    plan: LogicalPlan, names: set[str], counted: bool = False
) -> float | None:
    """The most combinations of values that columns can have, by the distinct values of
    each and the rows of the tables they are from; None if that is not known."""
    if not names:
        return 1.0
    found: float | None = None
    if isinstance(plan, Filter):
        wanted = map(wanted_values, split_conjuncts(plan.predicate._ir))
        few = {n: len(values) for n, values in filter(None, wanted) if n in names}
        found = _combinations(plan.input, names - few.keys(), counted)
        if found is not None:
            found *= math.prod(few.values())
    elif isinstance(plan, Project):
        sources = {extract_output_name(e): e._ir for e in plan.exprs}
        read, computed = _columns_and_values(
            plan.input, [_value(sources[n]) for n in names]
        )
        found = _combinations(plan.input, read, counted)
        found = None if found is None else found * computed
    elif isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti"):
        origin = build_join_column_mapping(plan)
        found = 1.0
        for side, columns in (
            (plan.left, origin.left_columns),
            (plan.right, origin.right_columns),
        ):
            read = {columns[n] for n in names if n in columns}
            part = _combinations(side, read, counted)
            if part is None:
                return None
            found *= part
    elif isinstance(plan, Concat):
        parts = [_combinations(node, names, counted) for node in plan.inputs]
        known = [part for part in parts if part is not None]
        return sum(known) if len(known) == len(parts) else None
    else:
        found = 1.0
        for name in names:
            stats = plan.column_statistics(name)
            if stats is None or not stats.ndv:
                return None
            found *= stats.ndv
    # (what a join itself estimates is the rows of its smaller side)
    rows = rows_of_joins(plan, counted)
    return found if rows is None or found is None else min(found, rows)


def _columns_and_values(
    plan: LogicalPlan, nodes: list[IRNode]
) -> tuple[set[str], float]:
    """The columns of ``plan`` that ``nodes`` read, but for numbers computed from
    several of them (``tested_value``): the combinations of these."""
    read: set[str] = set()
    combinations = 1.0
    for node in nodes:
        columns = _columns_of([node])
        if len(columns) > 1 and isinstance(node, Call):
            if node.function == "is_null":
                continue  # (it goes with the number, or few rows have it)
            number = node.args[0] if node.function == "coalesce" else node
            values = distinct_values(plan, number)
            if values is not None:
                combinations *= values
                continue
        read |= columns
    return read, combinations


# ---------------------------------------------------------------------------
# The two group-bys
# ---------------------------------------------------------------------------


class _States:
    """The columns that the first group-by reads and makes."""

    def __init__(self, place: _Place, taken: set[str], rows_of: str) -> None:
        self.names = place.names
        self.taken = taken
        self.rows_of = rows_of
        self.inputs: dict[str, IRNode] = {}
        self.aggregates: dict[str, IRNode] = {}

    def of(self, function: str, value: IRNode) -> FieldRef:
        """The aggregate of ``value`` in each of the first groups."""
        value = substitute_columns(value, self.names)
        column = self._add(self.inputs, value, "early value")
        call = Call(function, (FieldRef(column),), is_aggregate=True)
        return FieldRef(self._add(self.aggregates, call, f"early {function}"))

    def rows(self) -> FieldRef:
        # (no row of a group misses a key)
        call = Call("count", (FieldRef(self.rows_of),), is_aggregate=True)
        return FieldRef(self._add(self.aggregates, call, "early rows"))

    def _add(self, to: dict[str, IRNode], node: IRNode, base: str) -> str:
        for name, known in to.items():
            if known == node:
                return name
        name = fresh_name(base, self.taken)
        self.taken.add(name)
        to[name] = node
        return name


def _in_two(
    plan: Aggregate,
    below: LogicalPlan,
    keys: dict[str, IRNode],
    aggregates: list[_Aggregated],
    place: _Place,
) -> LogicalPlan | None:
    """``plan`` with its rows grouped at ``place`` first."""
    taken = set(plan.resolve_schema().names).union(below.resolve_schema().names, keys)
    for join, _ in place.joins:
        for side in (join.left, join.right):
            taken.update(side.resolve_schema().names)
    kept, computed = _group_columns(place, keys, aggregates)
    of_key = {name: fresh_name(f"early {name}", taken) for name in computed}
    taken.update(of_key.values())
    by = [*(n for n in place.node.resolve_schema().names if n in kept)]
    by += of_key.values()
    if not by or len(set(of_key.values())) < len(of_key):
        return None

    schema = below.resolve_schema()
    states = _States(place, taken, by[0])
    inputs = {}
    functions = {}
    unsure = {}
    for a in aggregates:
        inputs[a.name] = _of_states(a, partial(_state, states, a.function))
        functions[a.name] = "sum" if a.function == "count" else a.function
        if a.function == "sum" and any(_may_be_nan(v, schema) for v in a.values()):
            unsure[a.name] = flag = fresh_name("early nan", taken)
            taken.add(flag)
            inputs[flag] = _of_states(a, partial(_is_nan, states))
            functions[flag] = "sum"
    if not states.aggregates:
        return None  # the aggregates read constants alone

    first = [Expr(FieldRef(n)) for n in by if n in kept]
    first += [_named(node, of_key[name]) for name, node in computed.items()]
    first += [_named(node, name) for name, node in states.inputs.items()]

    def grouped(rows: LogicalPlan) -> LogicalPlan:
        made = tuple(_named(call, name) for name, call in states.aggregates.items())
        return Aggregate(Project(rows, tuple(first)), tuple(map(col, by)), made)

    node = place.node
    if isinstance(node, Concat):
        joined: LogicalPlan = Concat(tuple(map(grouped, node.inputs)))
    else:
        joined = grouped(node)
    joined_again = _joined_again(place, joined)
    if joined_again is None:
        return None

    exprs = [
        _named(FieldRef(of_key[name]) if name in of_key else node, name)
        for name, node in keys.items()
    ]
    exprs += [_named(node, name) for name, node in inputs.items()]
    calls = {
        n: Call(f, (FieldRef(n),), is_aggregate=True) for n, f in functions.items()
    }
    out: LogicalPlan = Aggregate(
        Project(joined_again, tuple(exprs)),
        plan.group_by,
        tuple(_named(call, name) for name, call in calls.items()),
    )
    if unsure:
        # (NaN in NumPy columns)
        missing = lit(None)
        values = [
            when(col(unsure[a.name]) == 0).then(col(a.name)).otherwise(missing)
            if a.name in unsure
            else col(a.name)
            for a in aggregates
        ]
        named = (v.alias(a.name) for a, v in zip(aggregates, values, strict=True))
        out = Project(out, (*plan.group_by, *named))
    return out


def _joined_again(place: _Place, plan: LogicalPlan) -> LogicalPlan | None:
    """``plan`` in the place of its node below the joins; None if a column would have
    another name after them."""
    for join, is_left in reversed(place.joins):
        left, right = (plan, join.right) if is_left else (join.left, plan)
        above = replace(join, left=left, right=right)
        if not _same_names(join, above, is_left):
            return None
        plan = above
    return plan


def _of_states(a: _Aggregated, state: Callable[[IRNode], IRNode]) -> IRNode:
    """What an aggregate reads of the first groups, given what it is of a value."""
    if not a.has_condition:
        return state(a.cases[0][1])
    cases = tuple((condition, state(value)) for condition, value in a.cases)
    return Call("case_when", (), {"cases": cases, "otherwise": state(a.otherwise)})


def _state(states: _States, function: str, value: IRNode) -> IRNode:
    if not isinstance(value, Literal):
        return states.of(function, value)
    if function == "count":
        return Literal(0) if value.value is None else states.rows()
    if function == "sum" and value.value:
        return (Expr(value) * Expr(states.rows()))._ir
    return value


def _is_nan(states: _States, value: IRNode) -> IRNode:
    """1 where a sum is NaN, as that of both infinities is. (The sum of no value is 0,
    but the second group-by would take NaN for a missing one.)"""
    if isinstance(value, Literal):
        return Literal(0)
    total = Expr(states.of("sum", value))
    return when(total.is_null()).then(1).otherwise(0)._ir


def _may_be_nan(value: IRNode, schema: Schema) -> bool:
    return infer_expr_dtype(value, schema).numpy_dtype == np.float64


def _named(node: IRNode, name: str) -> Expr:
    return Expr(Alias(node, name))


def _same_names(join: Join, above: Join, is_left: bool) -> bool:
    """Whether the columns that ``above`` still has are called as in ``join`` (a suffix
    goes with the other column of that name)."""
    old, new = build_join_column_mapping(join), build_join_column_mapping(above)
    here, now = old.left_columns, new.left_columns
    there, there_now = old.right_columns, new.right_columns
    if not is_left:
        here, now, there, there_now = there, there_now, here, now
    was = {source: name for name, source in here.items()}
    return there == there_now and all(
        was.get(source, name) == name for name, source in now.items()
    )
