"""
The right side of a semi or anti join as a set of keys.

Such a join only asks which keys the right side has, not how often or in which order.
Two joins below it that repeat rows are not needed then:

- An inner join whose columns all come from one side but for its keys is a semi join.
- Rows of one table joined with each other on ``k``, of which those with two different
  ``x`` are kept, give the ``k`` that have more than one ``x``: a group-by whose
  smallest ``x`` is less than the largest.

Nor is a Distinct below it, also not one further down that only such joins read.

TPC-DS q95 asks for orders that were sent from two warehouses in both ways; the joins
of the sales of an order with each other had 9 million rows for 720 thousand sales.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.compat._optional import import_optional_dependency

from pandas.lazy.expr import (
    Expr,
    col,
)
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
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_names,
    renamed_column,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.join_reorder import rows_of_joins
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    DataFrameSource,
    Distinct,
    Filter,
    Join,
    ParquetSource,
    Project,
    Sort,
    is_number_cast,
    with_fields,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.types import _cheap_has_nulls

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

pa = import_optional_dependency("pyarrow")

# A join is rewritten if a key is there about this many times on the side that is
# not needed, or more.
_MIN_REPEATS = 2


class KeySets(PlanVisitor):
    """Joins below a semi or anti join that only repeat its keys."""

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        # (a plan that is read twice is still one after it)
        self._sets: dict[tuple[int, frozenset[str]], LogicalPlan] = {}
        return super().optimize(plan)

    def visit_join(self, plan: Join) -> LogicalPlan:
        plan = self.over_visited(plan)
        if plan.how not in ("semi", "anti"):
            return plan
        keys = plan.on or plan.right_on or ()
        return with_fields(plan, right=self._as_set(plan.right, frozenset(keys)))

    def _as_set(self, plan: LogicalPlan, names: frozenset[str]) -> LogicalPlan:
        """A plan whose columns ``names`` have the same rows as those of ``plan``, but
        for how often and in which order; ``plan`` itself if there is none better."""
        if not names:
            return plan  # (a constant is read: only whether there are rows matters)
        known = self._sets.get((id(plan), names))
        if known is None:
            known = self._sets[id(plan), names] = self._found(plan, names)
        return known

    def _found(self, plan: LogicalPlan, names: frozenset[str]) -> LogicalPlan:
        if isinstance(plan, Project):
            exprs = tuple(e for e in plan.exprs if _output(e) in names)
            if len(exprs) != len(names) or not all(is_row_wise(e._ir) for e in exprs):
                return plan
            read = {name for e in exprs for name in get_referenced_columns(e)}
            below = self._as_set(plan.input, frozenset(read))
            return plan if below is plan.input else Project(below, exprs)
        if isinstance(plan, Filter):
            if not is_row_wise(plan.predicate._ir):
                return plan
            several = _keys_of_several(plan, names)
            if several is not None:
                return several
            tested = get_referenced_columns(plan.predicate)
            below = self._as_set(plan.input, names | tested)
            return with_fields(plan, input=below)
        if isinstance(plan, Sort) or (
            isinstance(plan, Distinct) and plan.subset is None
        ):
            below = self._as_set(plan.input, names)
            return plan if below is plan.input else below
        if isinstance(plan, Join) and plan.how == "inner":
            return self._as_semi_join(plan, names) or self._of_sets(plan, names)
        if isinstance(plan, Join) and plan.how in ("semi", "anti"):
            on = {left for left, _ in plan.key_pairs()}
            left = self._as_set(plan.left, names | on)
            return with_fields(plan, left=left)
        return plan

    def _of_sets(self, plan: Join, names: frozenset[str]) -> LogicalPlan:
        """An inner join with the rows that each side has, however often."""
        left_on, right_on = _keys(plan)
        both = {*plan.left.resolve_schema().names} & {
            *plan.right.resolve_schema().names
        }
        if not left_on or not both <= {*(plan.on or ())}:
            return plan  # (names with a suffix, which another input may not get)
        origin = build_join_column_mapping(plan)
        read = [
            {columns[name] for name in names & columns.keys()} | set(on)
            for columns, on in (
                (origin.left_columns, left_on),
                (origin.right_columns, right_on),
            )
        ]
        left = self._as_set(plan.left, frozenset(read[0]))
        right = self._as_set(plan.right, frozenset(read[1]))
        return with_fields(plan, left=left, right=right)

    def _as_semi_join(self, plan: Join, names: frozenset[str]) -> LogicalPlan | None:
        """An inner join of which only columns of one side are read."""
        left_on, right_on = _keys(plan)
        if not left_on:
            return None
        origin = build_join_column_mapping(plan)
        if origin.left_columns.keys() & origin.right_columns.keys():
            return None
        sides = [
            (plan.left, left_on, origin.left_columns),
            (plan.right, right_on, origin.right_columns),
        ]
        for (side, on, here), (other, other_on, there) in (sides, sides[::-1]):
            if not (names <= here.keys() | _keys_there(there, other_on)):
                continue
            exprs = _taken_from(side, on, here, other, other_on, there, names)
            if exprs is None:
                continue
            # (a side that is another as a set may have lost its Distinct)
            keys = self._as_set(other, frozenset(other_on))
            if keys is other and not _repeats(other, other_on):
                continue
            read = {name for e in exprs for name in get_referenced_columns(e)}
            kept = self._as_set(side, frozenset(read) | set(on))
            joined = Join(kept, keys, left_on=on, right_on=other_on, how="semi")
            return Project(joined, exprs)
        return None


def _keys(join: Join) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The keys of either side."""
    pairs = join.key_pairs()
    return tuple(left for left, _ in pairs), tuple(right for _, right in pairs)


def _output(expr: Expr) -> str | None:
    try:
        return extract_output_name(expr)
    except ValueError:
        return None


def _keys_there(columns: dict[str, str], on: tuple[str, ...]) -> set[str]:
    return {name for name, source in columns.items() if source in on}


def _taken_from(
    side: LogicalPlan,
    on: tuple[str, ...],
    here: dict[str, str],
    other: LogicalPlan,
    other_on: tuple[str, ...],
    there: dict[str, str],
    names: frozenset[str],
) -> tuple[Expr, ...] | None:
    """The columns ``names`` of the join from ``side`` alone: a key of the other side
    is the key here, if both have one type."""
    exprs = []
    for name in sorted(names):
        source = here.get(name)
        if source is None:
            source = on[other_on.index(there[name])]
            types = side.resolve_schema()[source], other.resolve_schema()[there[name]]
            if types[0] != types[1]:
                return None
        exprs.append(col(source) if source == name else col(source).alias(name))
    return tuple(exprs)


def _repeats(plan: LogicalPlan, keys: tuple[str, ...]) -> bool:
    """Whether a key is in several rows of ``plan``, by the estimates."""
    rows = rows_of_joins(plan)
    distinct = 1
    for key in keys:
        stats = plan.column_statistics(key)
        if stats is None or not stats.ndv:
            return False
        distinct *= stats.ndv
    return rows is not None and rows >= _MIN_REPEATS * distinct


def _keys_of_several(plan: Filter, names: frozenset[str]) -> LogicalPlan | None:
    """The keys that have several values of a column, for a filter ``x != y`` above a
    join of a table with itself (module docstring)."""
    join = plan.input
    ir = plan.predicate._ir
    if not (
        isinstance(join, Join)
        and join.how == "inner"
        and isinstance(ir, Call)
        and ir.function == "not_equal"
        and all(isinstance(arg, FieldRef) for arg in ir.args)
    ):
        return None
    left_on, right_on = _keys(join)
    origin = build_join_column_mapping(join)
    left_columns, right_columns = origin.left_columns, origin.right_columns
    x, y = (arg.name for arg in ir.args if isinstance(arg, FieldRef))
    if x not in left_columns:
        x, y = y, x
    if x not in left_columns or y not in right_columns or not left_on:
        return None
    if left_columns.keys() & right_columns.keys():
        return None
    a, b = left_columns[x], right_columns[y]
    here = _on_table(join.left, (a, *left_on))
    there = _on_table(join.right, (b, *right_on))
    if here is None or there is None or here[1] != there[1]:
        return None
    if not _same_rows(here[0], there[0]) or not _repeats(join.left, left_on):
        return None
    # (a missing key is no key of a group-by; a missing value is unequal to all in
    # NumPy, and no row of a filter where it is NA)
    if not all(never_missing(join.left, key) for key in left_on):
        return None
    if not (_is_na(join.left, a) or never_missing(join.left, a)):
        return None
    if not _has_an_order(join.left.resolve_schema()[a]):
        return None
    source = {name: left_columns[name] for name in names if name in left_columns}
    for name in names - source.keys():
        if right_columns.get(name) not in right_on:
            return None
        source[name] = left_on[right_on.index(right_columns[name])]
    if not set(source.values()) <= set(left_on):
        return None
    low, high = fresh_names(("low", "high"), left_on)
    grouped = Aggregate(
        join.left,
        tuple(col(key) for key in left_on),
        (col(a).min().alias(low), col(a).max().alias(high)),
    )
    several = Filter(grouped, col(low) < col(high))
    return Project(
        several, tuple(col(source[name]).alias(name) for name in sorted(names))
    )


def _on_table(
    plan: LogicalPlan, names: tuple[str, ...]
) -> tuple[LogicalPlan, tuple[str, ...]] | None:
    """The plan below selections of columns, and what it calls ``names``."""
    while isinstance(plan, Project):
        sources = dict(filter(None, map(renamed_column, plan.exprs)))
        if not all(name in sources for name in names):
            return None
        names = tuple(sources[name] for name in names)
        plan = plan.input
    return plan, names


def _same_rows(a: LogicalPlan, b: LogicalPlan) -> bool:
    """Whether two plans are the same table with the same filters."""
    if a is b:
        return True
    if isinstance(a, Filter) and isinstance(b, Filter):
        return a.predicate._ir == b.predicate._ir and _same_rows(a.input, b.input)
    if isinstance(a, DataFrameSource) and isinstance(b, DataFrameSource):
        return a.df is b.df
    if isinstance(a, ParquetSource) and isinstance(b, ParquetSource):
        # (their columns may differ)
        same = [
            (
                p.path,
                p.pieces,
                p.limit,
                None if p.predicate is None else p.predicate._ir,
            )
            for p in (a, b)
        ]
        return same[0] == same[1]
    return False


def _has_an_order(dtype: LazyDtype) -> bool:
    """Whether the smallest of some unequal values is less than the largest."""
    if dtype.categorical or (
        # (an Arrow float may hold NaN, which is not missing)
        dtype.arrow_type is not None and _is_floating(dtype)
    ):
        return False
    return dtype.category in ("numeric", "datetime", "string")


def _is_na(plan: LogicalPlan, name: str) -> bool:
    """Whether a missing value of a column is NA: a comparison with it is no match."""
    dtype = plan.resolve_schema()[name]
    return dtype.na_semantics in ("na", "arrow") and not _is_floating(dtype)


def _is_floating(dtype: LazyDtype) -> bool:
    if dtype.arrow_type is not None:
        return pa.types.is_floating(dtype.arrow_type)
    return dtype.numpy_dtype is not None and dtype.numpy_dtype.kind == "f"


def never_missing(plan: LogicalPlan, name: str) -> bool:
    """Whether a column has no missing value: integers and booleans of NumPy, columns
    whose frame or file says that it has none, or what a filter ``is_not_null`` kept."""
    while isinstance(plan, (Project, Filter, Join, Distinct, Sort, Aggregate)):
        if isinstance(plan, Filter):
            if _keeps_present(plan.predicate, name):
                return True
            plan = plan.input
        elif isinstance(plan, (Distinct, Sort)):
            plan = plan.input
        elif isinstance(plan, Aggregate):
            if name in map(_output, plan.group_by):
                return True  # (a group with a missing key is dropped)
            break
        elif isinstance(plan, Project):
            node = next(e._ir for e in plan.exprs if _output(e) == name)
            node = node.arg if isinstance(node, Alias) else node
            if isinstance(node, Cast) and is_number_cast(node, plan.input):
                node = node.arg
            if not isinstance(node, FieldRef):
                return _always_there(node, plan.input)
            plan, name = plan.input, node.name
        else:
            # the side the column is from, if the join adds no missing value to it
            origin = build_join_column_mapping(plan)
            if name in origin.left_columns and plan.how not in ("right", "outer"):
                plan, name = plan.left, origin.left_columns[name]
            elif name in origin.right_columns and plan.how in ("inner", "right"):
                plan, name = plan.right, origin.right_columns[name]
            else:
                return False
    dtype = plan.resolve_schema()[name]
    if isinstance(plan, DataFrameSource) and not _is_floating(dtype):
        if dtype.arrow_type is not None or dtype.na_semantics == "na":
            values = plan.df[name].array
            # (categories and text in Python objects do not know it)
            known = hasattr(values, "_pa_array") or hasattr(values, "_mask")
            return known and not _cheap_has_nulls(values)
    if isinstance(plan, ParquetSource):
        if plan.predicate is not None and _keeps_present(plan.predicate, name):
            return True
        stats = plan.column_statistics(name)
        # (the count of a file leaves out the NaN of floats)
        if stats is not None and stats.null_count == 0 and not _is_floating(dtype):
            return True
    whole = dtype.numpy_dtype is not None and dtype.numpy_dtype.kind in "iub"
    return whole and not dtype.nullable and not plan.may_hide_missing()


def is_plain_int_key(plan: LogicalPlan, name: str) -> bool:
    """Whether column ``name`` of ``plan`` holds integers and no missing value, in NumPy
    or in Arrow: a key that the integer kernels of joins and group-bys take as it is."""
    dtype = plan.resolve_schema().fields.get(name)
    if dtype is None:
        return False
    if dtype.arrow_type is not None:
        kind = dtype.arrow_type
        whole = pa.types.is_integer(kind) and not pa.types.is_uint64(kind)
        return dtype.na_semantics != "na" and whole and never_missing(plan, name)
    return (
        not dtype.nullable
        and dtype.numpy_dtype is not None
        and dtype.numpy_dtype.kind in "iu"
        and not plan.may_hide_missing()
    )


def _always_there(node: IRNode, plan: LogicalPlan) -> bool:
    """``never_missing`` for a value computed from columns of ``plan``."""
    if isinstance(node, Literal):
        return node.value is not None and node.value == node.value
    if isinstance(node, FieldRef):
        return never_missing(plan, node.name)
    if not isinstance(node, Call):
        return False
    if node.function in ("is_null", "is_not_null"):
        return True
    if node.function not in ("coalesce", "fill_null", "add", "subtract", "multiply"):
        return False
    dtype = infer_expr_dtype(node, plan.resolve_schema())
    there = [_always_there(arg, plan) for arg in node.args]
    if node.function in ("coalesce", "fill_null"):
        # (NaN is a value for Arrow)
        return any(there) and (dtype.arrow_type is None or not _is_floating(dtype))
    # (a float may be the NaN of inf - inf)
    return all(there) and dtype.is_numeric() and not _is_floating(dtype)


def _keeps_present(predicate: Expr, name: str) -> bool:
    return any(
        isinstance(test, Call)
        and test.function == "is_not_null"
        and test.args == (FieldRef(name),)
        for test in split_conjuncts(predicate._ir)
    )
