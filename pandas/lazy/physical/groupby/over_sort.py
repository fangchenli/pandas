"""
A group-by right above a sort of a table too large to hold, such as the last
price of each day.

Of the sort's order a group-by sees two things: which row of a group is its
first or last, and, where that is seen, the order of the groups. So the table
is not sorted. The sort leaves the plan (``over_sorts``), and its keys come
with the rows as columns (``PhysicalHashAggregate.sorted_by``). The rows are
split by a hash of the group keys (``KeyParts``); in each part they are ranked
by the sort's keys, ties in the order of the input as in the sort, and each
aggregate that depends on the order is the value at the smallest or largest
rank of the group. The groups are sorted at the end by the keys of their
first rows, where their order is seen. A distinct, which keeps the first row of
each key, is a group-by of the same kind (physical/distinct_stream.py).

Where the groups repeat, a batch is cut down first: only a row that is the
first or last of its group for some aggregate can count later. The partial
results of the other aggregates are put on the group's first row.
"""

from __future__ import annotations

import dataclasses
import functools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.naming import (
    fresh_name,
    fresh_names,
)
from pandas.lazy.physical.base import (
    SELECTION_COL,
    PhysicalMaterialize,
    PrecomputedInput,
)
from pandas.lazy.physical.by_parts import KeyParts
from pandas.lazy.physical.children import with_inputs
from pandas.lazy.physical.fused import projected_schema
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby.partials import (
    _Plan,
    _plan,
    _with_floats,
    merged,
    part_group_by,
    shaped,
    takes_batches,
)
from pandas.lazy.physical.join.memory import base_scan
from pandas.lazy.physical.late import n_rows
from pandas.lazy.physical.partitions import (
    _storable,
    key_hashes,
)
from pandas.lazy.physical.project_filter import PhysicalProject
from pandas.lazy.physical.sort_limit import (
    PhysicalDistinct,
    PhysicalSort,
    multikey_sort_indices,
    sorts_in_parts,
)
from pandas.lazy.physical.sort_stream import sorted_stream

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        PhysicalPlan,
    )
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate

# What a part takes while it is worked on, as a multiple of its rows
_WORK_FACTOR = 4
# Batches are cut down when that leaves at most this share of the first one
_CUT_RATIO = 2


# --------------------------------------------------------------------------
# The plan


def over_sorts(plan: PhysicalPlan, context: ExecutionContext) -> PhysicalPlan:
    """``plan`` with each group-by and distinct that is right above a sort of a Parquet
    scan too big to read whole above the scan, the sort's keys as columns."""
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate

    if (
        context.memory_budget is None
        or context.spill_enabled
        or context.preserve_index
        or context.user_set_index
        or context.source_index_read
    ):
        return plan
    parents: dict[int, int] = {}
    stack = [plan]
    while stack:
        node = stack.pop()
        for child in node.children():
            parents[id(child)] = parents.get(id(child), 0) + 1
            if parents[id(child)] == 1:
                stack.append(child)
    done: dict[int, PhysicalPlan] = {}

    def visit(node: PhysicalPlan) -> PhysicalPlan:
        if id(node) in done:
            return done[id(node)]
        new = node
        if isinstance(node, (PhysicalHashAggregate, PhysicalDistinct)):
            new = _over_sort(node, parents, context) or node
        if new is node:
            children = node.children()
            inputs = [visit(child) for child in children]
            if any(a is not b for a, b in zip(children, inputs, strict=True)):
                new = with_inputs(node, inputs)
        done[id(node)] = new
        return new

    return visit(plan)


def _over_sort(
    node: PhysicalHashAggregate | PhysicalDistinct,
    parents: dict[int, int],
    context: ExecutionContext,
) -> PhysicalPlan | None:
    """``node`` over the input of the sort below it, or None."""
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate

    budget = context.memory_budget
    assert budget is not None
    if node.sorted_by:
        return None
    if isinstance(node, PhysicalHashAggregate) and (
        not node.group_by or node.coded_keys or not takes_batches(node)
    ):
        return None
    # the sort, below at most one projection
    below = node.input
    exprs: tuple[Expr, ...] | None = None
    while not isinstance(below, PhysicalSort):
        if parents.get(id(below), 0) != 1:
            return None
        if isinstance(below, PhysicalProject) and exprs is None:
            exprs = below.exprs
        elif not isinstance(below, PhysicalMaterialize):
            return None
        below = below.children()[0]
    source = below.input
    scan = base_scan(source)
    if (
        parents.get(id(below), 0) != 1
        or scan is None
        or scan.limit is not None
        or below.check_ties
        or not sorts_in_parts(below)
        or not budget.too_big_to_read_whole(scan.decoded_size())
        or not all(is_row_wise(e._ir) for e in exprs or ())
    ):
        return None
    schema = source.output_schema
    if exprs is None:
        read = set(schema.names)
        if isinstance(node, PhysicalHashAggregate):
            read = {n for e in (*node.group_by, *node.agg_exprs) for n in _reads(e)}
        exprs = tuple(Expr(FieldRef(name)) for name in schema.names if name in read)
    # the sort's keys: columns read anyway, or more columns
    at = {
        e._ir.name if isinstance(e._ir, FieldRef) else None: extract_output_name(e)
        for e in exprs
    }
    added = []
    names = fresh_names(
        [f"__by_{i}__" for i in range(len(below.by))],
        {*schema.names, *map(extract_output_name, exprs)},
    )
    sorted_by: list[tuple[str, bool]] = []
    for expr, name, descending in zip(below.by, names, below.descending, strict=True):
        ir = expr._ir.arg if isinstance(expr._ir, Alias) else expr._ir
        if isinstance(ir, FieldRef) and ir.name in at:
            name = at[ir.name]
        else:
            added.append(Expr(Alias(ir, name)))
        if name not in (given for given, _ in sorted_by):
            sorted_by.append((name, descending))
    columns = tuple(extract_output_name(e) for e in exprs)
    exprs = (*exprs, *added)
    projected = projected_schema(exprs, schema)
    if projected is None:
        return None
    changes: dict[str, Any] = {}
    if isinstance(node, PhysicalDistinct):
        changes["subset"] = node.subset or columns
    return dataclasses.replace(
        node,
        input=PhysicalProject(source, exprs, projected),
        sorted_by=tuple(sorted_by),
        **changes,
    )


def _reads(expr: Expr) -> set[str]:
    from pandas.lazy.optimize.utils import get_referenced_columns

    return get_referenced_columns(expr)


# --------------------------------------------------------------------------
# The run


def sorted_group_batches(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    first: ArrayDict,
    batches: Iterator[ArrayDict],
    context: ExecutionContext,
) -> Iterator[ArrayDict] | None:
    """The groups of ``node`` over the ``batches`` of its sort's input, in
    batches (one at least); None when a column like that of ``first``, the
    first batch, cannot be held in parts."""
    by = [name for name, _ in node.sorted_by]
    positions = [s for s in specs if s[2] in ("first", "last")]
    others = [s for s in specs if s[2] not in ("first", "last")]
    held = [*group_cols, *by, *(col for _, col, _ in specs)]
    plan = None
    if all(name in first and _storable(first[name], True) for name in held):
        plan = _plan(node, group_cols, others, first)
    if plan is None:
        return None
    if plan.first_row is None:
        node.order_dropped.seen = True
    return _SortedGroups(node, plan, specs, positions, context).run(batches)


def _missing(arr: ArrayLike) -> np.ndarray | None:
    """Which values of ``arr`` are missing; None when none is."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind == "f":
            missing = np.isnan(arr)
        elif arr.dtype.kind in "mM":
            missing = np.isnat(arr)
        else:
            return None
        return missing if missing.any() else None
    if not arr.null_count:
        return None
    return np.asarray(pc.is_null(arr))


def _added(arr: ArrayLike, func: str) -> ArrayLike:
    """``arr`` in the type its sum has, so that rows and partial sums mix. A
    missing value adds nothing: NaN is a partial sum of infinities of both signs
    (``merged``)."""
    if isinstance(arr, np.ndarray) and arr.dtype.kind == "f":
        missing = _missing(arr)
        neutral = arr.dtype.type(func == "product")
        return arr if missing is None else np.where(missing, neutral, arr)
    if not isinstance(arr, np.ndarray) and pa.types.is_floating(arr.type):
        return arr.fill_null(float(func == "product"))
    if func == "product":
        return arr
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind in "bi":
            return arr.astype(np.int64, copy=False)
        return arr.astype(np.uint64, copy=False) if arr.dtype.kind == "u" else arr
    if pa.types.is_boolean(arr.type) or pa.types.is_signed_integer(arr.type):
        return arr.cast(pa.int64())
    return arr.cast(pa.uint64()) if pa.types.is_integer(arr.type) else arr


def _taken_or_missing(
    arr: ArrayLike, rows: np.ndarray, found: np.ndarray | None
) -> ArrayLike:
    """``arr`` at ``rows``, missing where not ``found``."""
    if found is None or found.all():
        return take_all_columns({"a": arr}, rows, late=False)["a"]
    if not isinstance(arr, np.ndarray):
        return arr.take(pa.array(rows, mask=~found))
    out = arr[rows]
    if arr.dtype.kind == "f":
        out[~found] = np.nan
    else:
        out.view(np.int64)[~found] = np.iinfo(np.int64).min  # NaT
    return out


@dataclasses.dataclass
class _Ranked:
    """The groups of some rows: a table of their keys and merged aggregates,
    each one's first row, and for each first or last the row it is found at
    and whether there is one (None: always)."""

    table: ArrayDict
    first: np.ndarray
    found: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]]


class _SortedGroups:
    def __init__(
        self,
        node: PhysicalHashAggregate,
        plan: _Plan,
        specs: list[AggSpec],
        positions: list[AggSpec],
        context: ExecutionContext,
    ) -> None:
        self.node = node
        self.context = context
        self.by = node.sorted_by
        self.positions = positions
        self.first_row = plan.first_row
        self.group_cols = plan.group_cols
        # (a key of the groups does not tell the rows of one apart)
        self.within = [b for b in self.by if b[0] not in self.group_cols]
        # what the rows hold of the other aggregates, and what merges it
        self.partial = [s for s in plan.partial or () if s[0] != self.first_row]
        self.merge = [s for s in plan.merge or () if s[0] != self.first_row]
        self.may_cut = plan.partial is not None and all(
            func in ("sum", "count", "min", "max") for _, _, func in self.partial
        )
        if plan.partial is None:
            self.merge = list(plan.specs)
        self.plan = dataclasses.replace(plan, specs=specs)
        self.helper = dataclasses.replace(
            node, having=None, keys_only=False, top_groups=None, sorted_by=()
        )
        self.rank, self.at_first, self.at_last = fresh_names(
            ["__rank__", "__first__", "__last__"],
            {*self.group_cols, *(c for _, c, _ in specs), *(o for o, _, _ in specs)},
        )

    # -- rows -------------------------------------------------------------

    def _rows(self, batch: ArrayDict, offset: int) -> ArrayDict:
        """What is held of the rows of a batch from input row ``offset`` on."""
        names = [*self.group_cols, *(b for b, _ in self.by)]
        names += [col for _, col, _ in self.positions]
        if self.plan.partial is None:
            names += [col for _, col, _ in self.merge]
        source = _with_floats(batch, self.plan.floats)
        out: ArrayDict = {name: batch[name] for name in names}
        for name, col, func in self.partial:
            arr = source[col]
            if func in ("sum", "product"):
                arr = _added(arr, func)
            elif func == "count":
                missing = _missing(arr)
                n = len(arr)
                arr = np.ones(n, np.int64) if missing is None else 1 - missing
            out[name] = arr
        if self.first_row is not None:
            n = n_rows(batch)
            out[self.first_row] = np.arange(offset, offset + n, dtype=np.int64)
        selection = batch.get(SELECTION_COL)
        if selection is not None:
            rows = np.flatnonzero(np.asarray(selection, dtype=bool))
            if len(rows) < n_rows(batch):
                out = dict(take_all_columns(out, rows, late=False))
        return out

    def _ranked(self, rows: ArrayDict) -> _Ranked:
        """The groups of ``rows``, which are in the order of the input."""
        n = n_rows(rows)
        order = None
        rank = np.arange(n, dtype=np.int64)
        if self.within:
            order = np.asarray(
                multikey_sort_indices(
                    [rows[name] for name, _ in self.within],
                    tuple(descending for _, descending in self.within),
                )
            )
            rank = np.empty(n, dtype=np.int64)
            rank[order] = np.arange(n, dtype=np.int64)
        arrays: ArrayDict = {name: rows[name] for name in self.group_cols}
        arrays |= {col: rows[col] for _, col, _ in self.merge}
        arrays[self.rank] = rank
        specs: list[AggSpec] = [*self.merge, (self.at_first, self.rank, "min")]
        if any(func == "last" for _, _, func in self.positions):
            specs.append((self.at_last, self.rank, "max"))
        # a first or last skips missing values: the rank of the others
        skipping: dict[tuple[str, str], str] = {}
        ranks: dict[str, str | None] = {}
        for _, col, func in self.positions:
            if (col, func) in skipping:
                continue
            if col not in ranks:
                missing = _missing(rows[col])
                ranks[col] = None
                if missing is not None:
                    ranks[col] = name = fresh_name(f"{self.rank}{col}", set(arrays))
                    arrays[name] = np.where(missing, np.nan, rank)
            of_some = ranks[col]
            if of_some is None:
                skipping[col, func] = self.at_first if func == "first" else self.at_last
            else:
                skipping[col, func] = out = f"{of_some}{func}"
                specs.append((out, of_some, "min" if func == "first" else "max"))

        def group(arrays: ArrayDict, specs: list[AggSpec]) -> ArrayDict:
            context = self.context.clone_for_subplan()
            return part_group_by(self.helper, self.group_cols, arrays, specs, context)

        # (without partial results these are aggregates of the rows)
        n_merged = len(self.merge) if self.partial else 0
        table = merged(
            arrays, specs[:n_merged], lambda a, s: group(a, [*s, *specs[n_merged:]])
        )

        def rows_at(ranks: ArrayLike) -> np.ndarray:
            at = np.asarray(ranks).astype(np.intp, copy=False)
            return at if order is None else order[at]

        found: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}
        for key, name in skipping.items():
            at = np.asarray(table[name])
            there = None if at.dtype.kind in "iu" else ~np.isnan(at)
            if there is not None:
                at = np.where(there, at, 0)
            found[key] = rows_at(at), there
        return _Ranked(table, rows_at(table[self.at_first]), found)

    def _cut(self, rows: ArrayDict) -> ArrayDict:
        """The ``rows`` that may still count, in their order."""
        if not n_rows(rows):
            return rows
        ranked = self._ranked(rows)
        n = len(ranked.first)
        groups = np.arange(n)
        kept, of = [ranked.first], [groups]
        for at, there in ranked.found.values():
            kept.append(at if there is None else at[there])
            of.append(groups if there is None else groups[there])
        # (the first of a row's entries: the one as the group's first, if any)
        at, entry = np.unique(np.concatenate(kept), return_index=True)
        group = np.concatenate(of)[entry]
        leads = entry < n
        out = dict(take_all_columns(rows, at, late=False))
        for name, _, func in self.merge:
            values = take_all_columns({"a": ranked.table[name]}, group, late=False)["a"]
            if func == "sum" and not leads.all():
                if isinstance(values, np.ndarray):
                    values = np.where(leads, values, np.zeros(1, values.dtype))
                else:
                    values = pc.if_else(leads, values, pa.scalar(None, values.type))
            out[name] = values
        return out

    def _finish(self, rows: ArrayDict) -> ArrayDict:
        """The groups of the ``rows`` of a part."""
        ranked = self._ranked(rows)
        out: ArrayDict = {name: ranked.table[name] for name in self.group_cols}
        for name, _, _ in self.merge:
            out[name] = ranked.table[name]
        for name, col, func in self.positions:
            out[name] = _taken_or_missing(rows[col], *ranked.found[col, func])
        if self.first_row is not None:
            leading = {self._key(i): rows[b] for i, (b, _) in enumerate(self.by)}
            leading[self.first_row] = rows[self.first_row]
            out |= take_all_columns(leading, ranked.first, late=False)
        return out

    @staticmethod
    def _key(i: int) -> str:
        return f"__lead_{i}__"

    # -- run --------------------------------------------------------------

    def run(self, batches: Iterator[ArrayDict]) -> Iterator[ArrayDict]:
        budget = self.context.memory_budget
        assert budget is not None
        with KeyParts(
            functools.partial(key_hashes, keys=self.group_cols),
            budget,
            reduce=self._cut if self.may_cut else None,
            in_place=False,
        ) as split:
            offset = 0
            cuts: bool | None = None if self.may_cut else False
            none: ArrayDict = {}
            for batch in batches:
                none = none or {name: arr[:0] for name, arr in batch.items()}
                if cuts is None:
                    rows = self._rows(batch, offset)
                    few = self._cut(rows)
                    cuts = n_rows(few) * _CUT_RATIO <= n_rows(rows)
                    split.add(few if cuts else rows)
                else:
                    split.add(batch, functools.partial(self._held, offset, cuts))
                offset += n_rows(batch)
            results = split.results(self._finish, _WORK_FACTOR)
            if self.first_row is not None:
                keys = [self._key(i) for i in range(len(self.by))] + [self.first_row]
                descending = (*(d for _, d in self.by), False)

                def order(arrays: ArrayDict) -> np.ndarray:
                    return np.asarray(
                        multikey_sort_indices([arrays[k] for k in keys], descending)
                    )

                lead = (operator.itemgetter(keys[0]), descending[0])
                results = sorted_stream(results, order, budget, None, keys, lead)
            found = False
            for piece in results:
                if n_rows(piece):
                    found = True
                    yield shaped(self.node, self.plan, piece, self.context)
            if not found:
                node = dataclasses.replace(
                    self.node,
                    input=PrecomputedInput(none, schema=self.node.input.output_schema),
                    sorted_by=(),
                )
                yield node._execute(self.context)

    def _held(self, offset: int, cuts: bool, batch: ArrayDict) -> ArrayDict:
        rows = self._rows(batch, offset)
        return self._cut(rows) if cuts else rows
