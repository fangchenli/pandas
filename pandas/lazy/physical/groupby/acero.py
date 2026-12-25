"""
Group-bys of Arrow columns in Arrow's own hash aggregate, acero
(``Table.group_by``): its rows partitioned by key across threads where that
pays, and its slow distinct counts left to group codes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import dispatch_kernel
from pandas.lazy.backends.convert import (
    mask_nan_to_null,
    selection_to_arrow,
)
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.naming import fresh_name
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.groupby.keys import (
    _combine_key_codes,
    _combine_partition_keys,
    _first_appearance_key_codes,
    _partition_key_arrays,
    _string_hash_grouped_table,
    groupby_pool,
)
from pandas.lazy.physical.groupby.reduce import (
    _CODED_DISTINCT_AGGS,
    _arrow_sum_in_eager_type,
    _arrow_value_codes,
    _grouped_nunique,
    _one_zero_distinct,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        PyArrowArray,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate

# Hidden column of a group-by in Arrow: each group's first input row
FIRST_ROW = "__first_row__"

_AGGREGATES = {
    "sum",
    "mean",
    "min",
    "max",
    "count",
    "first",
    "last",
    "std",
    "var",
    "any",
    "all",
    "prod",
    *_CODED_DISTINCT_AGGS,
}

# Parallel partitioned grouped-aggregate (lazy_dev/docs/PARALLEL_GROUPBY_SCOPE.md).
# Arrow's Table.group_by is single-threaded but has the best serial hash-agg
# kernel measured (2.4x Polars' serial). Polars wins high-cardinality group-bys
# purely by parallelism. So: hash-partition rows by the group key so every group
# lands wholly in one bucket, run Arrow's group_by on each bucket on its own
# thread (pyarrow releases the GIL), then concat — no cross-bucket merge. Beats
# Polars ~1.9x on q20's shape (52 vs 102 ms SF-3) and is bit-exact vs the single
# Arrow group_by. Module toggle for controlled A/B.
_PARALLEL_GROUPBY = True

# Parallel string-key group-by via the lazy_groupby factorize kernel
# (lazy_dev/docs/STRING_HASH_AGGREGATE_KERNEL.md). Arrow's group_by on raw string
# keys is single-threaded and ~2x Polars on high-cardinality string groups; dictionary-
# encoding doesn't pay when keys are near-unique. So factorize the mixed
# (string + numeric/temporal) key into dense int64 codes IN PARALLEL, aggregate
# on the cheap codes via the existing Arrow kernel (covers every agg func, null
# semantics, decode), then attach the real key columns at each group's
# representative row. Reaches Polars parity on q10's group (~30 vs ~57 ms).
# Module toggle for controlled A/B.
_STRING_HASH_GROUPBY = True

# acero's row table ends the process (an uncatchable C++ std::length_error)
# when the text of the group keys nears the limits of an int32 (q10 at SF-300:
# ~20M rows x 7 customer key columns incl. comments)
_MAX_KEY_TEXT_BYTES = 1_500_000_000


def takes(
    input_arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> bool:
    """Whether Arrow has these aggregates, and room for these keys. Every
    group-by in Arrow of a whole table asks first."""
    return all(func in _AGGREGATES for _, _, func in agg_specs) and (
        _key_text_bytes(input_arrays, group_cols) < _MAX_KEY_TEXT_BYTES
    )


def _key_text_bytes(input_arrays: ArrayDict, group_cols: list[str]) -> int:
    texts = (pa.string(), pa.binary(), pa.large_string())
    keys = [input_arrays[c] for c in group_cols]
    return sum(
        k.nbytes for k in keys if not isinstance(k, np.ndarray) and k.type in texts
    )


def group_table(
    node: PhysicalHashAggregate,
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The aggregates of all-Arrow columns, the groups in the order of their
    first rows (which neither Arrow's threads nor the partitions keep)."""
    if any(func in _CODED_DISTINCT_AGGS for _, _, func in agg_specs):
        counted = _with_distinct_counts(input_arrays, group_cols, agg_specs)
        if counted is not None:
            return node._place_group_keys(counted, group_cols, context)

    # Only the relevant columns enter the table.
    columns = {
        c: input_arrays[c] for c in node._relevant_columns(group_cols, agg_specs)
    }
    agg_specs = _one_zero_distinct(columns, group_cols, agg_specs)
    n = len(next(iter(columns.values()))) if columns else 0
    # (``__first_row__`` is a label a user may use too)
    first_row = fresh_name(
        FIRST_ROW, {*columns, *group_cols, *(out for out, _, _ in agg_specs)}
    )
    columns[first_row] = pa.array(np.arange(n, dtype=np.int64))
    table = pa.table(columns)
    result = in_first_row_order(
        _grouped(table, group_cols, [*agg_specs, (first_row, first_row, "min")]),
        first_row,
    )
    for out_name, in_col, func in agg_specs:
        result[out_name] = _as_eager(
            result[out_name], func, table.schema.field(in_col).type
        )
    return node._place_group_keys(result, group_cols, context)


def _as_eager(values: PyArrowArray, func: str, kind: pa.DataType) -> PyArrowArray:
    """An aggregate made by Arrow of a column of the type ``kind``, as eager pandas
    gives it: 0 for the sum of missing values only, and a missing value for NaN
    (such as the sum of infinities of both signs)."""
    if func == "sum":
        values = _arrow_sum_in_eager_type(pc.fill_null(values, 0), kind)
    return mask_nan_to_null(values)


def in_first_row_order(table: pa.Table, first_row: str) -> ArrayDict:
    """The columns of ``table`` in the order of ``first_row``, without it."""
    order = pc.sort_indices(table.column(first_row))
    table = table.take(order).drop_columns([first_row])
    return {n: table.column(n).combine_chunks() for n in table.column_names}


def _grouped(
    table: pa.Table, group_cols: list[str], agg_specs: list[AggSpec]
) -> pa.Table:
    """Run the Arrow group_by, parallel-partitioned when it pays off.

    Returns the result ``pa.Table`` (group keys + aggregate columns), with
    identical schema to the single ``group_by`` kernel either way. Falls
    back to the single kernel on small inputs, non-packable keys or count-
    distinct (Arrow's is slow; handled by the group codes where they can).
    """

    def single() -> pa.Table:
        return dispatch_kernel("group_by", "arrow", table, group_cols, agg_specs)

    if (
        not _PARALLEL_GROUPBY
        or table.num_rows < gates.PARALLEL_GROUPBY_MIN_ROWS
        or any(func in _CODED_DISTINCT_AGGS for _, _, func in agg_specs)
    ):
        return single()

    # String-keyed groups: the int partition path below can't pack string
    # keys, so they would fall to the single-threaded kernel. Route them to
    # the parallel factorize kernel instead (no-op/fall-through for all-
    # numeric keys, which _partition_key_arrays handles).
    if _STRING_HASH_GROUPBY:
        res = _string_hash_grouped_table(table, group_cols, agg_specs)
        if res is not None:
            return res

    key_arrays = _partition_key_arrays(table, group_cols)
    if key_arrays is None or not len(key_arrays[0]):
        return single()

    # Cardinality gate FIRST, on a cheap strided sample — before building the
    # full combined key. Parallel partitioning only pays with many groups;
    # for few groups Arrow's single group_by is already fast and the full
    # comb + partition would be pure overhead (the q1 low-card case).
    step = max(1, len(key_arrays[0]) // 8192)
    samp = _combine_partition_keys([a[::step] for a in key_arrays])
    if distinct_count(samp) / len(samp) < gates.PARALLEL_GROUPBY_MIN_RATIO:
        return single()

    try:
        return _group_buckets(table, group_cols, agg_specs, key_arrays) or single()
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        # a kernel Arrow lacks for a bucket's types: the one-table call
        # reports it (or handles what the bucketed form could not)
        return single()


def _group_buckets(
    table: pa.Table,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    key_arrays: list[np.ndarray],
) -> pa.Table | None:
    """The group-by of each bucket of rows by a hash of the key, side by side.
    None when there is no group."""
    from pandas._libs.lazy_groupby import partition_by_key

    # Narrow to just the columns group_by touches before the per-bucket
    # take — otherwise wide (post-join) inputs pay to copy every payload
    # column into each of the T buckets (the q17/q18 regression).
    needed = list(dict.fromkeys(group_cols + [c for _, c, _ in agg_specs]))
    if len(needed) < table.num_columns:
        table = table.select(needed)

    n_buckets = gates.PARALLEL_GROUPBY_BUCKETS
    comb = _combine_partition_keys(key_arrays)
    perm, off = partition_by_key(np.ascontiguousarray(comb), n_buckets)
    perm_pa = pa.array(perm)

    def bucket(i: int) -> pa.Table | None:
        lo, hi = int(off[i]), int(off[i + 1])
        if hi == lo:
            return None
        sub = table.take(perm_pa[lo:hi])
        return dispatch_kernel("group_by", "arrow", sub, group_cols, agg_specs)

    parts = [
        p
        for p in groupby_pool().map(bucket, range(n_buckets))
        if p is not None and p.num_rows
    ]
    # Groups are disjoint across buckets, so a plain concat is the full
    # result — no re-aggregation/merge needed.
    return pa.concat_tables(parts) if parts else None


def _with_distinct_counts(
    input_arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> ArrayDict | None:
    """Aggregates with count-distinct ones among them.

    acero's ``hash_count_distinct`` is slow, so the keys are factorized in
    Arrow into first-appearance group ids (selection data) and each
    distinct count comes from (group, value-code) pairs. The other
    aggregations run in acero keyed by the group id and are reordered by
    it. Null keys are dropped and groups come in first-appearance order,
    as eager ``groupby(keys, sort=False)``. None for keys or values the codes
    cannot represent (float, dictionary keys): these are acero's.
    """
    n = len(input_arrays[group_cols[0]])
    code_list, n_list = [], []
    for k in group_cols:
        res = _first_appearance_key_codes(input_arrays[k], len(group_cols) == 1)
        if res is None or not n:
            return None
        code_list.append(res[0])
        n_list.append(res[1])
    combined = _combine_key_codes(code_list, n_list, n)
    if combined is None or combined[1] == 0:
        return None
    gid, n_groups = combined
    valid = gid >= 0
    all_valid = bool(valid.all())

    values: ArrayDict = {}
    for out_name, col_name, func in agg_specs:
        if func in _CODED_DISTINCT_AGGS:
            coded = _arrow_value_codes(input_arrays[col_name])
            if coded is None:
                return None
            counted = _grouped_nunique(gid, valid, *coded, n_groups)
            if counted is None:
                return None
            values[out_name] = counted

    other = [s for s in agg_specs if s[2] not in _CODED_DISTINCT_AGGS]
    if other:
        gid_name = fresh_name(
            "__gid__", {name for out, col, _ in other for name in (out, col)}
        )
        cols = {gid_name: selection_to_arrow(gid)}
        for _, col_name, _ in other:
            cols[col_name] = input_arrays[col_name]
        table = pa.table(cols)
        if not all_valid:
            table = table.filter(selection_to_arrow(valid))
        grouped = dispatch_kernel("group_by", "arrow", table, [gid_name], other)
        grouped = grouped.take(pc.sort_indices(grouped.column(gid_name)))
        for out_name, col_name, func in other:
            values[out_name] = _as_eager(
                grouped.column(out_name), func, table.schema.field(col_name).type
            )

    # the first row of each group (the last write of a repeated index wins)
    rows = np.arange(n, dtype=np.int64)
    if not all_valid:
        gid, rows = gid[valid], rows[valid]
    reps = np.full(n_groups, n, dtype=np.int64)
    reps[gid[::-1]] = rows[::-1]
    keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
    # eager's column order
    return {**dict(keys), **{out: values[out] for out, _, _ in agg_specs}}
