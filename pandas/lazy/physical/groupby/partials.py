"""
Partial tables: how the aggregates of a group-by over batches are made of each
batch and merged (``_Plan``), and the group-by of one part of the rows.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.convert import (
    get_array_backend,
    mask_nan_to_null,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.naming import (
    fresh_name,
    fresh_names,
)
from pandas.lazy.physical.base import SELECTION_COL
from pandas.lazy.physical.groupby.coded import part_aggregates
from pandas.lazy.physical.late import (
    raw_items,
    with_late,
)
from pandas.lazy.physical.partitions import storable

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate


# aggregate -> (partial function, merge function)
_MERGES = {
    "sum": ("sum", "sum"),
    "count": ("count", "sum"),
    "min": ("min", "min"),
    "max": ("max", "max"),
    "first": ("first", "first"),
    "last": ("last", "last"),
    "any": ("any", "any"),
    "all": ("all", "all"),
    "product": ("product", "product"),
}

# aggregates whose merge adds values up: numbers only (a sum of text joins it)
_ADDS = {"sum", "product"}


def takes_batches(node: PhysicalHashAggregate) -> bool:
    """Whether ``node`` can take its input as ``StreamedBatches``: every
    aggregate a plain ``Call(FieldRef)``, and no keys a join chain below
    leaves for it to gather. (Keys a chain codes come as the same codes
    in every batch, decoded once at the end.)"""
    if node.deferred_keys:
        return False
    for expr in node.agg_exprs:
        ir = expr._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if not (
            isinstance(ir, Call)
            and ir.is_aggregate
            and ir.args
            and isinstance(ir.args[0], FieldRef)
        ):
            return False
    return all(isinstance(e._ir, FieldRef) for e in node.group_by)


def _number(arr: ArrayLike) -> bool:
    if isinstance(arr, np.ndarray):
        return arr.dtype.kind in "iufbm"
    t = arr.type
    return (
        pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_boolean(t)
        or pa.types.is_decimal(t)
        or pa.types.is_duration(t)
    )


@dataclass
class _Plan:
    """What each batch is turned into, and how the pieces become the
    result."""

    group_cols: list[str]
    specs: list[AggSpec]
    # the column of each group's first input row, None when the group
    # order is not seen (``PhysicalHashAggregate.order_free``)
    first_row: str | None
    # merging partials: (partial output, input col, partial func) and
    # (partial output, partial output, merge func); None keeps the rows
    partial: list[AggSpec] | None
    merge: list[AggSpec] | None
    # mean output -> (partial sum, partial count)
    means: dict[str, tuple[str, str]]
    # other output -> its partial column
    names: dict[str, str] = dataclasses.field(default_factory=dict)
    # a 64-bit integer column a mean sums -> its values in float64, made
    # for each batch (``_with_floats``)
    floats: dict[str, str] = dataclasses.field(default_factory=dict)


def _plan(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    batch: ArrayDict,
) -> _Plan | None:
    """The plan for ``specs`` over batches like ``batch``; None when the
    batches have to be joined into whole columns after all (a column no
    spill file holds, keys a hash cannot place)."""
    relevant = list(dict.fromkeys([*group_cols, *(c for _, c, _ in specs)]))
    if any(c not in batch for c in relevant):
        return None
    if not all(storable(batch[c], c in group_cols) for c in relevant):
        return None
    taken = {*relevant, *(out for out, _, _ in specs), SELECTION_COL}
    first_row = None
    if not node.order_free:
        first_row = fresh_name("__first_row__", taken)
        taken.add(first_row)
    decomposable = not node._quantiles() and not node._agg_arguments()
    for _, col, func in specs:
        arr = batch[col]
        if func == "mean":
            ok = (
                arr.dtype.kind in "biu" or arr.dtype == np.float64
                if isinstance(arr, np.ndarray)
                else _arrow_number(arr)
            )
        elif func in _MERGES:
            ok = func not in _ADDS or _number(arr)
        else:
            ok = False
        decomposable = decomposable and ok
    if not decomposable:
        if not group_cols:
            return None
        return _Plan(group_cols, specs, first_row, None, None, {})
    partial: list[AggSpec] = []
    merge: list[AggSpec] = []
    means: dict[str, tuple[str, str]] = {}
    names: dict[str, str] = {}
    floats: dict[str, str] = {}
    for out, col, func in specs:
        if func == "mean":
            s, c = fresh_names([f"__sum_{out}__", f"__count_{out}__"], taken)
            taken.update((s, c))
            means[out] = (s, c)
            summed = col
            arr = batch[col]
            if not isinstance(arr, np.ndarray) or (
                arr.dtype.kind in "iu" and arr.dtype.itemsize == 8
            ):
                # a partial sum of 64-bit integers can wrap where the mean
                # (summed in float64) does not: ClickBench's mean of UserID
                if col not in floats:
                    floats[col] = fresh_name(f"__float_{col}__", taken)
                    taken.add(floats[col])
                summed = floats[col]
            partial += [(s, summed, "sum"), (c, summed, "count")]
            merge += [(s, s, "sum"), (c, c, "sum")]
        else:
            p = fresh_name(f"__part_{out}__", taken)
            taken.add(p)
            names[out] = p
            partial.append((p, col, _MERGES[func][0]))
            merge.append((p, p, _MERGES[func][1]))
    if group_cols and first_row is not None:
        partial.append((first_row, first_row, "min"))
        merge.append((first_row, first_row, "min"))
    return _Plan(group_cols, specs, first_row, partial, merge, means, names, floats)


def _with_floats(arrays: ArrayDict, floats: dict[str, str]) -> ArrayDict:
    """``arrays`` with the float64 values of the columns ``floats`` maps
    (those it holds)."""
    if not floats:
        return arrays
    out = dict(arrays)
    for col, name in floats.items():
        if col in out and name not in out:
            arr = out[col]
            if not isinstance(arr, np.ndarray):
                # an Arrow column: a missing value is NaN, which a sum
                # leaves out as it leaves out the missing value
                arr = pc.cast(arr, pa.float64(), safe=False)
                arr = (
                    arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
                ).to_numpy(zero_copy_only=False)
            out[name] = np.asarray(arr, dtype=np.float64)
    return out


def _arrow_out(node: PhysicalHashAggregate, name: str) -> bool:
    """Whether output ``name`` of ``node`` is held in Arrow."""
    dt = node.schema.fields.get(name)
    return dt is not None and dt.na_semantics != "nan"


def _arrow_number(arr: ArrayLike) -> bool:
    """An Arrow column of integers or float64."""
    t = getattr(arr, "type", None)
    return t is not None and (pa.types.is_integer(t) or t == pa.float64())


def _group_by(
    helper: PhysicalHashAggregate,
    group_cols: list[str],
    arrays: ArrayDict,
    specs: list[AggSpec],
    context: ExecutionContext,
    selection: np.ndarray | None = None,
) -> ArrayDict:
    from pandas.lazy.physical.groupby.aggregate import relevant_storage

    present = list(dict.fromkeys([*group_cols, *(c for _, c, _ in specs)]))
    backend = relevant_storage({get_array_backend(arrays[c]) for c in present})
    out = helper._execute_grouped_aggregation(
        arrays, group_cols, specs, backend, context, selection
    )
    # (a late text column is gathered: the pieces are joined and kept)
    return dict(out.items())


def part_group_by(
    helper: PhysicalHashAggregate,
    group_cols: list[str],
    arrays: ArrayDict,
    specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The aggregates ``specs`` of the groups of one part of the rows, on its
    thread. ``helper``: the group-by, for the arguments of its aggregates."""
    if all(isinstance(a, np.ndarray) for a in arrays.values()):
        out = part_aggregates(
            arrays, group_cols, specs, helper._quantiles(), helper._agg_arguments()
        )
        if out is not None:
            return out
    return _group_by(helper, group_cols, arrays, specs, context)


def shaped(
    node: PhysicalHashAggregate,
    plan: _Plan,
    result: ArrayDict,
    context: ExecutionContext,
) -> ArrayDict:
    """Each mean finished, the outputs in the operator's order."""
    # (texts that are not gathered yet stay so)
    raw = dict(raw_items(result))
    out: ArrayDict = {c: raw[c] for c in plan.group_cols}
    for name, _, _ in plan.specs:
        if name in plan.means:
            s, c = plan.means[name]
            total = np.asarray(result[s], dtype=np.float64)
            count = np.asarray(result[c], dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = total / count
            if _arrow_out(node, name):
                # the mean of an Arrow column: missing where no value
                missing = np.isnan(out[name]) if plan.group_cols else count == 0
                out[name] = pa.array(out[name], mask=missing)
        else:
            out[name] = result[plan.names.get(name, name)]
            if plan.group_cols and isinstance(out[name], (pa.Array, pa.ChunkedArray)):
                # (such as the first value of a group without one)
                out[name] = mask_nan_to_null(out[name])
    for name, arr in list(out.items()):
        if isinstance(arr, pa.ChunkedArray) and arr.num_chunks == 1:
            out[name] = arr.chunk(0)
    if plan.group_cols:
        return node._place_group_keys(with_late(out), plan.group_cols, context)
    return out


def merged(
    arrays: ArrayDict,
    specs: list[AggSpec],
    group: Callable[[ArrayDict, list[AggSpec]], ArrayDict],
    no_number: float | None = None,
) -> ArrayDict:
    """``group`` of partial tables by the ``specs`` that merge them.

    A partial sum is NaN where it met infinities of both signs, and stays so
    whatever is added; a sum of input rows would take it for a missing value and
    leave it out. Such a group is marked, and set to NaN again. (The sum of
    missing values only is 0. The aggregate of a group in an Arrow column is
    missing instead, ``no_number``.)"""
    marks: dict[str, str] = {}
    marked = dict(arrays)
    for out, col, func in specs:
        nan = _no_number(arrays[col]) if func in _ADDS else None
        if nan is not None:
            marks[out] = fresh_name(f"__nan_{out}__", {*marked, *marks.values()})
            marked[marks[out]] = nan.astype(np.int64)
    if not marks:
        return group(arrays, specs)
    result = group(marked, [*specs, *((m, m, "max") for m in marks.values())])
    for out, mark in marks.items():
        nan = np.asarray(result.pop(mark)) > 0
        values = result[out]
        if isinstance(values, np.ndarray):
            result[out] = np.where(nan, values.dtype.type(np.nan), values)
        else:
            other = pa.scalar(no_number, values.type)
            result[out] = pc.if_else(pa.array(nan), other, values)
    return result


def _no_number(arr: ArrayLike) -> np.ndarray | None:
    """Which of the floats ``arr`` are NaN or missing; None when none is."""
    nan: np.ndarray | None = None
    if isinstance(arr, np.ndarray):
        nan = np.isnan(arr) if arr.dtype.kind == "f" else None
    elif pa.types.is_floating(arr.type):
        nan = np.asarray(pc.is_null(arr, nan_is_null=True))
    return nan if nan is not None and nan.any() else None
