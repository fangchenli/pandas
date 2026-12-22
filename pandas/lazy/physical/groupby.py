"""Physical plan — groupby operators (split from physical.py)."""

from __future__ import annotations

import dataclasses
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    dispatch_kernel,
)
from pandas.lazy.backends.arrow.core import grouped_text_extremes
from pandas.lazy.backends.convert import (
    array_to_pandas,
    extract_array,
    get_array_backend,
    in_one_piece,
    record_fallback,
    selection_to_arrow,
    selection_to_numpy,
    to_arrow,
)
from pandas.lazy.backends.grouped import (
    NamedAggregates,
    QuantileInterpolation,
    Quantiles,
    grouped_in_pandas,
    quantile_arguments,
)
from pandas.lazy.backends.numpy.core import sliced_reduce
from pandas.lazy.backends.numpy.grouped_window import (
    register_key_coding as _register_window_key_coding,
)
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    AggSpec,
    ArrayDict,
    PyArrowArray,
    index_col_name,
    is_index_col,
)
from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import (
    fresh_name,
    fresh_names,
)
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.base import (
    SELECTION_COL,
    ExecutionContext,
    PhysicalPlan,
    PrecomputedInput,
    empty_schema_arrays,
)
from pandas.lazy.physical.join import (
    SelectedArrays,
    decode_group_keys,
    parallel_index,
    take_all_columns,
)
from pandas.lazy.physical.late import (
    BlankedText,
    LateColumn,
    late_source,
    with_late,
)
from pandas.lazy.threads import (
    arrow_use_threads,
    on_engine_thread,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    import pandas as pd
    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.physical.late import LateColumns
    from pandas.lazy.threads import LazyPool
    from pandas.lazy.types import Schema


# =============================================================================
# Aggregation Nodes
# =============================================================================

# Merge functions for two-phase streaming aggregation
# Maps: original_agg -> merge_agg (to combine partial results)
_STREAMING_MERGE_FUNCS: dict[str, str] = {
    "sum": "sum",  # sum of partial sums
    "count": "sum",  # sum of partial counts
    "min": "min",  # min of partial mins
    "max": "max",  # max of partial maxes
    "first": "first",  # first of firsts (batch order preserved)
    "last": "last",  # last of lasts (batch order preserved)
    # mean handled specially: track (sum, count), then divide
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
_PARALLEL_GROUPBY_BUCKETS = 16
# rows from which a parallel factorize splits the keys into all
# ``_PARALLEL_GROUPBY_BUCKETS`` buckets (fewer: one a thread)
_BALANCED_BUCKETS_MIN_ROWS = 1_000_000
# Below this row count the partition + thread-spinup overhead outweighs the
# parallel speedup; the single Arrow group_by stays faster.
_PARALLEL_GROUPBY_MIN_ROWS = 300_000
# rows from which the whole-column aggregates of several columns run side by side
_GLOBAL_AGGREGATES_PARALLEL_ROWS = 100_000
# rows from which a whole-column n_unique of text uses the group-by's key codes
_TEXT_DISTINCT_MIN_ROWS = 100_000
# Minimum sampled distinct-key ratio to go parallel: few groups => Arrow's
# single group_by is already fast and partitioning is pure overhead.
_PARALLEL_GROUPBY_MIN_RATIO = 0.15


def groupby_pool() -> LazyPool:
    """Shared thread pool for per-bucket Arrow group_by (created once)."""
    return shared_pool("lazy-groupby", _PARALLEL_GROUPBY_BUCKETS)


def _partition_key_arrays(
    table: pa.Table, group_cols: list[str]
) -> list[np.ndarray] | None:
    """Extract the group-key columns as int64 numpy arrays for partitioning.

    Returns a list of int64 arrays, or None if the keys are not cheaply packable
    (non-integer/temporal dtype, or any nulls — fall back to single group_by).
    """
    arrays = []
    for c in group_cols:
        chunked = table.column(c)
        if chunked.null_count:
            return None
        if isinstance(chunked, pa.ChunkedArray):
            chunked = in_one_piece(chunked)
        t = chunked.type
        if not (pa.types.is_integer(t) or pa.types.is_temporal(t)):
            return None
        # int64 view of a null-free key: hash input for partition ids
        npv = selection_to_numpy(chunked)
        if npv.dtype.kind == "M":
            iv = npv.view(np.int64)
        else:
            iv = npv.astype(np.int64, copy=False)
        arrays.append(iv)
    return arrays


def _combine_partition_keys(key_arrays: list[np.ndarray]) -> np.ndarray:
    """Combine int64 key arrays into one uint64 partition key per row.

    Collisions are harmless: a tuple always maps to one value, so a group never
    splits across buckets; distinct tuples colliding only co-locate groups.
    """
    comb = key_arrays[0].astype(np.uint64)
    for a in key_arrays[1:]:
        comb = comb * np.uint64(1000003) + a.astype(np.uint64)
    return comb


# ---------------------------------------------------------------------------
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
# Direct-address group-by (numpy-native): for a single BOUNDED int key,
# sum/count/mean over high-card groups, accumulate straight into a dense array
# indexed by (key - kmin) via np.bincount — one C pass per column, no hash, no
# sort, no permutation. Wired at the NUMPY level (reads the numpy input arrays
# directly, builds only the small arrow output) so it pays NO arrow<->numpy
# round-trip on the 18M-row input — the tax that sank the earlier arrow-table
# wiring (lazy_dev/docs/Q18_DECOMP.md). Gated to a bounded dense accumulator and high
# cardinality. DEFAULT-ON: in-context A/B is a clean win — q18 0.70x (1.43x,
# -191 ms at SF-3), all 22 exact, no regressions.
#
# Per-accumulator span ceiling (span * 8 bytes ~ 1 GB at 128M); falls back at
# larger scale where the dense array would be too big / too sparse.
_DIRECT_ADDRESS_MAX_SPAN = 128_000_000


def _hash_key_int64(chunked: pa.Array) -> list[np.ndarray] | None:
    """Return a list of int64 arrays representing one numeric/temporal/boolean/
    decimal key column for hashing, or None if the dtype isn't supported.

    Most dtypes yield one array; ``decimal128``/``decimal256`` yield two/four
    (the raw value bytes viewed as int64 halves — equal decimals have equal
    bytes, matching Arrow's group_by). Floats are bit-viewed after adding
    0.0 (so -0.0 and +0.0 are one key, as for NumPy floats); any NaN float
    key returns None (Arrow/pandas NaN-group semantics differ, so fall back).
    """
    t = chunked.type
    # The returned arrays are hash inputs for group codes (selection data);
    # the key column itself stays Arrow and is attached to the output.
    if pa.types.is_integer(t) or pa.types.is_temporal(t):
        npv = selection_to_numpy(chunked)
        if npv.dtype.kind == "M":
            return [np.ascontiguousarray(npv.view(np.int64))]
        return [np.ascontiguousarray(npv.astype(np.int64, copy=False))]
    if pa.types.is_boolean(t):
        return [np.ascontiguousarray(selection_to_numpy(chunked).astype(np.int64))]
    if pa.types.is_floating(t):
        f = selection_to_numpy(chunked).astype(np.float64, copy=False)
        if np.isnan(f).any():
            return None  # Arrow/pandas float-NaN group semantics differ; fall back
        return [np.ascontiguousarray(f + 0.0).view(np.int64)]
    if pa.types.is_decimal(t):
        # A decimal128/256 value is byte_width raw bytes (a two's-complement
        # scaled integer); equal values have equal bytes within a column (same
        # scale), so hash the bytes as int64 halves. Requires zero offset.
        if chunked.offset != 0:
            return None
        bufs = chunked.buffers()
        if len(bufs) < 2 or bufs[1] is None:
            return None
        k = t.byte_width // 8  # 2 for decimal128, 4 for decimal256
        raw = np.frombuffer(bufs[1], dtype=np.int64, count=len(chunked) * k)
        limbs = raw.reshape(len(chunked), k)
        return [np.ascontiguousarray(limbs[:, j]) for j in range(k)]
    return None


def _hash_str_buffers(chunked: pa.Array) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (int64 offsets, uint8 data) for an Arrow string column, or None.

    Only zero-offset, non-null arrays are handled (else fall back).
    """
    if chunked.null_count or chunked.offset != 0:
        return None
    bufs = chunked.buffers()
    if len(bufs) < 3 or bufs[1] is None:
        return None
    off_dt = np.int64 if pa.types.is_large_string(chunked.type) else np.int32
    offsets = np.frombuffer(bufs[1], dtype=off_dt, count=len(chunked) + 1)
    offsets = np.ascontiguousarray(offsets.astype(np.int64, copy=False))
    if bufs[2] is None:
        data = np.zeros(0, dtype=np.uint8)
    else:
        data = np.ascontiguousarray(np.frombuffer(bufs[2], dtype=np.uint8))
    return offsets, data


def _classify_group_keys(table: pa.Table) -> tuple[list[Any], ...] | None:
    """Split a table's columns into (int_like, string) key sources for the
    factorize kernel, or return None if any key dtype is unsupported / null.

    int_like: list of (name, int64 array); string: list of (name, (offsets, data)).
    """
    int_like: list[tuple[str, np.ndarray]] = []
    strings: list[tuple[str, tuple[np.ndarray, ...]]] = []
    for c in table.column_names:
        ch = table.column(c)
        if isinstance(ch, pa.ChunkedArray):
            ch = in_one_piece(ch)
        if ch.null_count:
            return None
        t = ch.type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            sb = _hash_str_buffers(ch)
            if sb is None:
                return None
            strings.append((c, sb))
        else:
            parts = _hash_key_int64(ch)
            if parts is None:
                return None
            int_like.extend((c, p) for p in parts)
    return int_like, strings


def _combined_key_hash(
    int_like: list[tuple[str, np.ndarray]],
    strings: list[tuple[str, tuple[np.ndarray, ...]]],
    n: int,
    parallel: bool,
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 128-bit combined row hash (acc, acc2) over the key sources,
    parallelising the string hashing across row ranges when ``parallel``.

    With ``rows`` (int64), the ``n`` hashes are of the strings at those rows
    (read in place); the ``int_like`` arrays are then already the ``n``
    values at those rows.
    """
    from pandas._libs.lazy_groupby import (
        hash_int_col,
        hash_string_col,
        hash_string_col_rows,
    )

    acc = np.empty(n, dtype=np.uint64)
    acc2 = np.empty(n, dtype=np.uint64)

    def hash_range(lo: Any, hi: Any) -> None:
        first = True
        for _, iv in int_like:
            hash_int_col(iv, acc, acc2, first, lo, hi)
            first = False
        for _, buffers in strings:
            off, data = buffers[0], buffers[1]
            # (a third buffer: this key's own rows, -1 for a blank)
            at = buffers[2] if len(buffers) > 2 else rows
            if at is None:
                hash_string_col(off, data, acc, acc2, first, lo, hi)
            else:
                hash_string_col_rows(off, data, at, acc, acc2, first, lo, hi)
            first = False

    if parallel and n >= _PARALLEL_GROUPBY_MIN_ROWS:
        nt = min(_PARALLEL_GROUPBY_BUCKETS, thread_count())
        step = (n + nt - 1) // nt
        spans = [(i * step, min(n, (i + 1) * step)) for i in range(nt) if i * step < n]
        list(groupby_pool().map(lambda s: hash_range(s[0], s[1]), spans))
    else:
        hash_range(0, n)
    return acc, acc2


def _partition_by_key(
    keys: np.ndarray, n_buckets: int
) -> tuple[np.ndarray, np.ndarray]:
    """``partition_by_key`` (rows grouped by a hash bucket of their key, in
    row order within a bucket), counted and scattered by row chunks side by
    side for large inputs: each chunk's rows go to slots after the earlier
    chunks' rows of the same bucket."""
    from pandas._libs.lazy_groupby import (
        partition_by_key,
        partition_counts,
        partition_scatter,
    )

    n = len(keys)
    nt = thread_count()
    if n < _PARALLEL_GROUPBY_MIN_ROWS or nt <= 1 or n_buckets <= 1:
        return partition_by_key(keys, n_buckets)
    shift = 64 - (n_buckets.bit_length() - 1)
    step = (n + nt - 1) // nt
    spans = [(lo, min(n, lo + step)) for lo in range(0, n, step)]
    counts = np.zeros((len(spans), n_buckets), dtype=np.int64)
    list(
        groupby_pool().map(
            lambda c: partition_counts(keys, *spans[c], shift, counts[c]),
            range(len(spans)),
        )
    )
    off = np.zeros(n_buckets + 1, dtype=np.int64)
    np.cumsum(counts.sum(axis=0), out=off[1:])
    # chunk c's first slot in bucket b: the bucket's start plus the rows
    # of b in the chunks before c
    starts = off[:-1] + np.cumsum(counts, axis=0) - counts
    perm = np.empty(n, dtype=np.int64)
    list(
        groupby_pool().map(
            lambda c: partition_scatter(keys, *spans[c], shift, starts[c], perm),
            range(len(spans)),
        )
    )
    return perm, off


def _factorize_from_classified(
    int_like: list[tuple[str, np.ndarray]],
    strings: list[tuple[str, tuple[np.ndarray, ...]]],
    n: int,
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize a classified mixed key into dense int64 codes in parallel.

    Returns (codes int64[n], reps int64[n_groups]). ``reps[c]`` is a row whose
    key equals group ``c`` (to recover the real key values). Groups are exact
    (128-bit key hash; see lazy_dev/docs/STRING_HASH_AGGREGATE_KERNEL.md).
    With ``rows`` the ``n`` keys are those at ``rows`` (``_combined_key_hash``)
    and ``reps`` are positions in ``rows``.
    """
    from pandas._libs.lazy_groupby import (
        add_code_base,
        bucket_factorize,
    )

    acc, acc2 = _combined_key_hash(int_like, strings, n, parallel=True, rows=rows)
    # one bucket a thread for fewer rows: sixteen small buckets cost more in
    # hand-offs and table set-up than they gain in balance (q31's 200K kept
    # rows: 2.2 -> 1.2 ms)
    nb = (
        _PARALLEL_GROUPBY_BUCKETS
        if n >= _BALANCED_BUCKETS_MIN_ROWS
        # (a power of two: the bucket is the hash's top bits)
        else 1
        << (max(1, min(_PARALLEL_GROUPBY_BUCKETS, thread_count())).bit_length() - 1)
    )
    perm, off = _partition_by_key(np.ascontiguousarray(acc), nb)
    codes = np.empty(n, dtype=np.int64)

    def fac(b: Any) -> tuple[int, np.ndarray]:
        return bucket_factorize(perm, int(off[b]), int(off[b + 1]), acc, acc2, codes)

    parts = list(groupby_pool().map(fac, range(nb)))
    # offset each bucket's local codes by its global base; concat reps in order
    base = 0
    reps_list = []
    shifts = []
    for b in range(nb):
        ng, rep = parts[b]
        if ng:
            if base:
                shifts.append((int(off[b]), int(off[b + 1]), base))
            reps_list.append(rep)
            base += ng
    if shifts:
        list(
            groupby_pool().map(
                lambda s: add_code_base(perm, s[0], s[1], codes, s[2]), shifts
            )
        )
    reps = np.concatenate(reps_list) if reps_list else np.empty(0, dtype=np.int64)
    return codes, reps


def _string_hash_grouped_table(
    table: pa.Table, group_cols: list[str], agg_specs: list[AggSpec]
) -> pa.Table | None:
    """Parallel string-key grouped aggregate: factorize keys -> codes, aggregate
    on the codes via the Arrow kernel, attach real keys at the rep rows.

    Returns the result ``pa.Table`` (same schema as the single group_by) or None
    to fall back. Cardinality-gated on a cheap sample FIRST so low-card string
    groups (e.g. q1) don't pay to touch the full key columns.
    """
    n = table.num_rows
    if n == 0:
        return None

    # Cheap pre-check: any string key at all? (schema only, no data touched.)
    schema = table.schema
    if not any(
        pa.types.is_string(schema.field(c).type)
        or pa.types.is_large_string(schema.field(c).type)
        for c in group_cols
    ):
        return None

    sub = table.select(group_cols)

    # Cardinality gate on a strided sample BEFORE combining the full columns
    # (factorize only pays with many groups; the full combine_chunks on a wide
    # 18M-row string key is exactly the q1 cost we must avoid when rejecting).
    step = max(1, n // 8192)
    idx = pa.array(np.arange(0, n, step, dtype=np.int64))
    s_cls = _classify_group_keys(sub.take(idx))
    if s_cls is None:
        return None
    s_int, s_str = s_cls
    if not s_str:
        return None
    sacc, _ = _combined_key_hash(s_int, s_str, len(idx), parallel=False)
    if len(np.unique(sacc)) / len(sacc) < _PARALLEL_GROUPBY_MIN_RATIO:
        return None

    # Gate passed: classify the full columns once and factorize.
    cls = _classify_group_keys(sub)
    if cls is None:
        return None
    int_like, strings = cls
    if not strings:
        return None
    codes, reps = _factorize_from_classified(int_like, strings, n)

    value_cols = list(dict.fromkeys(in_col for _, in_col, _ in agg_specs))
    code_name = fresh_name(
        "__lazy_grp_code__", {*value_cols, *(out for out, _, _ in agg_specs)}
    )
    cols = {code_name: pa.array(codes)}
    for vc in value_cols:
        cols[vc] = table.column(vc)
    code_table = pa.table(cols)
    agg = dispatch_kernel("group_by", "arrow", code_table, [code_name], agg_specs)

    res_codes = selection_to_numpy(agg.column(code_name))
    key_rows = pa.array(reps[res_codes])
    out: ArrayDict = {}
    for c in group_cols:
        out[c] = table.column(c).take(key_rows)
    for name in agg.column_names:
        if name != code_name:
            out[name] = agg.column(name)
    return pa.table(out)


def _dense_int_keys(arr: ArrayLike) -> np.ndarray | None:
    """Return a contiguous int64 view of a NumPy integer column, else None.

    NumPy only: the direct-address path runs on NumPy-stored columns (storage
    decides), so an Arrow key never qualifies.
    """
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind not in "iu" or arr.dtype == np.dtype("uint64"):
            return None  # uint64 >= 2**63 would wrap through int64
        return np.ascontiguousarray(arr.astype(np.int64, copy=False))
    return None


def _dense_float_vals(arr: ArrayLike) -> np.ndarray | None:
    """Return a float64 view of NumPy ``arr`` if it is a NaN-free floating
    column, else None. Int columns return None: their sum must be exact, and
    a float-weight bincount loses precision above 2**53."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind != "f":
            return None
        v = np.ascontiguousarray(arr.astype(np.float64, copy=False))
    else:
        return None
    if np.isnan(v).any():  # NaN-skip semantics differ from accumulate-every-row
        return None
    return v


def _col_has_missing(arr: ArrayLike) -> bool:
    """True if NumPy ``arr`` has any NaN / NaT / None. count()/sum()
    skip missing, but the dense accumulator counts/sums EVERY row — so any
    missing in a referenced value column means the fast path would disagree
    (e.g. a LEFT JOIN fills unmatched numeric columns with NaN: q13's
    count(o_orderkey))."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind in "fc":
            return bool(np.isnan(arr).any())
        if arr.dtype.kind in "mM":
            return bool(np.isnat(arr).any())
        if arr.dtype.kind == "O":
            import pandas as pd

            return bool(pd.isna(arr).any())
        return False
    return True  # Arrow: the direct-address path is NumPy-only


# Up to this many rows the fused single-thread count kernel beats the
# threaded bincount + first-position scatter (1.5M rows: ~3 ms vs ~9 ms).
_DENSE_COUNT_KERNEL_MAX_ROWS = 2_000_000


def _kernel_selection(selection: ArrayLike | None) -> bool:
    """Whether a deferred selection (or none) can go to the Cython kernel."""
    return selection is None or (
        isinstance(selection, np.ndarray)
        and selection.dtype == np.bool_
        and selection.flags.c_contiguous
    )


# Past that row count the fused count runs per row chunk on the pool, each
# chunk with its own count array, while the arrays together hold at most
# this many slots per row.
_DENSE_COUNT_CHUNKS_MAX_SLOTS_PER_ROW = 4


def _min_max(keys: np.ndarray) -> tuple[int, int]:
    """Smallest and largest of a non-empty NumPy column, per row chunk on
    the pool when long (NumPy's reductions give up the GIL)."""
    n = len(keys)
    nt = thread_count()
    if n < _PARALLEL_GROUPBY_MIN_ROWS or nt < 2:
        return int(keys.min()), int(keys.max())
    step = -(-n // nt)

    def part(a: Any) -> tuple[Any, ...]:
        chunk = keys[a : a + step]
        return chunk.min(), chunk.max()

    parts = list(groupby_pool().map(part, range(0, n, step)))
    return int(min(p[0] for p in parts)), int(max(p[1] for p in parts))


def _dense_count_order_chunks(
    keys: np.ndarray, kmin: int, span: int, sel8: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """``dense_count_order`` across threads: ``(counts, slots in the order
    they first occur)``. Each row chunk counts into its own array and lists
    its slots in order; a slot belongs to the first chunk that saw it, and
    the chunks' lists, cut down to their own slots, follow one another."""
    from pandas._libs import lazy_groupby as lg

    n = len(keys)
    nt = thread_count()
    pool = groupby_pool()
    step = -(-n // nt)
    starts = list(range(0, n, step))

    def count(a: Any) -> tuple[np.ndarray, np.ndarray]:
        counts = np.empty(span, dtype=np.int32)
        order = np.empty(min(span, step), dtype=np.int32)
        m = lg.dense_count_chunk(keys, a, min(n, a + step), kmin, sel8, counts, order)
        return counts, order[:m]

    parts = list(pool.map(count, starts))
    counted = [p[0] for p in parts]
    total = np.empty(span, dtype=np.int64)
    owner = np.empty(span, dtype=np.int16)
    k_step = -(-span // nt)
    list(
        pool.map(
            lambda k: lg.dense_count_merge(
                counted, k, min(span, k + k_step), total, owner
            ),
            range(0, span, k_step),
        )
    )

    def keep(t: int) -> np.ndarray:
        order = parts[t][1]
        out = np.empty(len(order), dtype=np.int64)
        return out[: lg.dense_order_keep(order, owner, t, out)]

    return total, np.concatenate(list(pool.map(keep, range(len(parts)))))


def _direct_address_grouped_arrays(
    input_arrays: LateColumns | ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray | None = None,
) -> ArrayDict | None:
    """Numpy-native dense direct-address grouped aggregate for a single bounded
    int key. Reads the NumPy input columns directly and returns a NumPy result
    ``ArrayDict`` with eager's dtypes, or ``None`` to fall back.

    Gates: one integer key, no nulls; aggs only sum/count/mean; sum/mean value
    columns floating, null- and NaN-free; count column present and null-free;
    key span bounded and dense (``span <= 2*n``); group count high (strided
    sample >= the parallel ratio gate — low-card loses to Arrow's tiny hash).

    ``selection`` (a deferred filter's boolean mask) sends unselected rows to
    a sentinel bin past the key span, so the input is never gathered. The
    missing-value and span gates still look at every row (conservative).
    """
    if len(group_cols) != 1:
        return None
    if not {f for _, _, f in agg_specs} <= {"sum", "count", "mean"}:
        return None

    key_in = input_arrays.get(group_cols[0])
    keys = _dense_int_keys(key_in)
    if keys is None or len(keys) == 0:
        return None
    n = len(keys)
    kmin, kmax = _min_max(keys)
    span = kmax - kmin + 1
    if span <= 0 or span > _DIRECT_ADDRESS_MAX_SPAN or span > 2 * n:
        return None

    # Cardinality gate on a cheap strided sample: skip low-card (the coded
    # path's hash wins) - unless the key range is small enough that the
    # count array stays in cache, where addressing it directly always wins
    # (q13's 150K rows by a count in 0..41: 0.5 ms vs 7.7 ms sort-based).
    if span > _SMALL_SPACE:
        step = max(1, n // 8192)
        samp = keys[::step]
        if len(np.unique(samp)) / len(samp) < _PARALLEL_GROUPBY_MIN_RATIO:
            return None

    fvals: dict[str, np.ndarray] = {}
    for _, in_col, func in agg_specs:
        if func == "count":
            # count = count of non-null/non-NaN values; our dense counts are
            # group sizes, so any missing in the count column disagrees. A LEFT
            # JOIN fills unmatched numeric cols with NaN (q13's count(o_orderkey)),
            # so this must check numpy NaN too, not just Arrow nulls.
            if _col_has_missing(input_arrays.get(in_col)):
                return None
            continue
        if in_col in fvals:
            continue
        v = _dense_float_vals(input_arrays.get(in_col))
        if v is None:
            return None
        fvals[in_col] = v

    cols = list(fvals)
    nbins = span if selection is None else span + 1
    idx: Any = None  # only read when there is a column to sum or no fused pass
    fused = _kernel_selection(selection) and (
        n <= _DENSE_COUNT_KERNEL_MAX_ROWS
        or (
            thread_count() >= 2
            and n < 2**31
            and span * thread_count() <= _DENSE_COUNT_CHUNKS_MAX_SLOTS_PER_ROW * n
        )
    )
    if cols or not fused:
        idx = keys - kmin
        if selection is not None:
            idx = np.where(selection, idx, span)
    ordered = False
    if fused:
        # sizes and the groups in first-appearance order, in one fused pass
        # (long inputs: a pass per row chunk, side by side, then merged)
        sel8 = None if selection is None else selection.view(np.uint8)
        if n <= _DENSE_COUNT_KERNEL_MAX_ROWS:
            from pandas._libs.lazy_groupby import dense_count_order

            counts = np.zeros(span, dtype=np.int64)
            slots = np.empty(span, dtype=np.int64)
            reps = slots[: dense_count_order(keys, kmin, sel8, counts, slots)]
        else:
            counts, reps = _dense_count_order_chunks(keys, kmin, span, sel8)
        ordered = True
        binned = _bincount_many([(idx, fvals[c]) for c in cols], nbins)
    else:
        binned = _bincount_many([(idx, None)] + [(idx, fvals[c]) for c in cols], nbins)
        counts = binned.pop(0)[:span]
        reps = np.nonzero(counts > 0)[0]
    sums = {c: b[:span] for c, b in zip(cols, binned, strict=True)}

    # NumPy in, NumPy out: the grouped result stays in its inputs' storage.
    out: ArrayDict = {}
    assert key_in is not None
    out[group_cols[0]] = (reps + kmin).astype(key_in.dtype, copy=False)
    for out_name, in_col, func in agg_specs:
        if func == "count":
            out[out_name] = counts[reps]
        elif func == "sum":
            out[out_name] = _sum_in_eager_dtype(
                sums[in_col][reps], input_arrays[in_col].dtype
            )
        else:  # mean
            out[out_name] = sums[in_col][reps] / counts[reps]
    if not ordered and not _is_sorted(keys):
        # groups come out in key order; eager's is first appearance. A
        # reversed scatter leaves each slot's first position (the last
        # write of a repeated index wins).
        first = _first_positions(idx, nbins)
        order = _order_by_positions(first[reps], n)
        out = {k: v[order] for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Coded group-by for NumPy / mixed storage. Each key is factorized in its own
# storage into first-appearance codes (selection data: Arrow keys via
# dictionary_encode, NumPy keys via pd.factorize); NumPy value columns are
# aggregated on those codes with np.bincount; key values are gathered at each
# group's first row in their own storage. No column changes format. Mixed
# Arrow-key / NumPy-value aggregations (TPC-H q1's flag/status keys over float
# measures) otherwise run pandas' single-threaded Cython groupby.
_CODED_MOMENT_AGGS = frozenset({"sum", "count", "mean"})
_CODED_DISTINCT_AGGS = frozenset({"nunique", "n_unique", "count_distinct"})
_CODED_MINMAX_AGGS = frozenset({"min", "max"})
_CODED_POSITION_AGGS = frozenset({"first", "last"})
_CODED_AGGS = (
    _CODED_MOMENT_AGGS
    | _CODED_DISTINCT_AGGS
    | _CODED_MINMAX_AGGS
    | _CODED_POSITION_AGGS
)


def _grouped_min_max(
    gid: np.ndarray, v: np.ndarray, n_groups: int, func: str
) -> np.ndarray | None:
    """Grouped min/max of a NumPy int/uint/float/datetime/timedelta column
    on group codes (``-1`` = dropped null key), with pandas' own Cython
    kernel so NaN / NaT skipping and all-missing groups match eager exactly.
    None to fall back."""
    from pandas._libs import groupby as libgroupby

    kernel = libgroupby.group_max if func == "max" else libgroupby.group_min
    temporal = v.dtype.kind in "mM"
    values = v.view(np.int64) if temporal else v
    out = np.empty((n_groups, 1), dtype=values.dtype)
    counts = np.zeros(n_groups, dtype=np.int64)
    try:
        kernel(
            out,
            counts,
            np.ascontiguousarray(values).reshape(-1, 1),
            gid.astype(np.intp, copy=False),
            # NaT is skipped, and a group of only NaT is NaT
            is_datetimelike=temporal,
        )
    except (TypeError, ValueError):  # a dtype the kernel has no fused type for
        return None
    return out[:, 0].view(v.dtype) if temporal else out[:, 0]


_PARALLEL_NUNIQUE_MIN_ROWS = 200_000


def _grouped_nunique(
    gid: np.ndarray, valid: np.ndarray, vcodes: np.ndarray, k: int, n_groups: int
) -> np.ndarray | None:
    """Distinct non-null values per group (pandas ``nunique`` with dropna),
    from (group, value-code) pairs. ``vcodes`` are int64 value codes with -1
    for missing, in ``0..k-1``. None to fall back."""
    if k == 0:
        return np.zeros(n_groups, dtype=np.int64)
    if n_groups * k >= 2**62:
        return None
    keep = valid & (vcodes >= 0)
    nt = thread_count()
    if (
        len(gid) >= _PARALLEL_NUNIQUE_MIN_ROWS
        and nt > 1
        and not on_engine_thread()
        and gid.dtype == np.int64
        and vcodes.dtype == np.int64
        and gid.flags.c_contiguous
        and vcodes.flags.c_contiguous
        and not _is_sorted(gid)
    ):
        # scattered groups: each thread counts the groups that hash to it
        # in a set of its own (q16 at SF-10: sorting 1.2M pairs took 57 ms
        # of the query's 108 on one core)
        from pandas._libs.lazy_groupby import pairs_nunique_part

        mask = None if keep.all() else keep.view(np.uint8)
        out = np.zeros(n_groups, dtype=np.int64)
        list(
            groupby_pool().map(
                lambda part: pairs_nunique_part(gid, vcodes, mask, k, part, nt, out),
                range(nt),
            )
        )
        return out
    if keep.all():
        g = gid
        pairs = gid * k + vcodes
    else:
        g = gid[keep]
        pairs = g * k + vcodes[keep]
    # Stable (radix) sort + diff dedup: O(n) on int64, ~2x over hashing the
    # near-unique pairs of TPC-H q21 (see numpy groupby_n_unique).
    n = len(pairs)
    if n >= _PARALLEL_GROUPBY_MIN_ROWS and nt > 1 and _is_sorted(g):
        # Clustered groups (rows arrive ordered by the key, as lineitem by
        # l_orderkey): pieces cut at group boundaries hold disjoint, increasing
        # pair ranges, so sorting each piece in parallel (np.sort releases
        # the GIL) sorts the whole array.
        cuts = [0]
        for i in range(1, nt):
            cut = int(np.searchsorted(g, g[i * n // nt], side="left"))
            if cut > cuts[-1]:
                cuts.append(cut)
        cuts.append(n)

        out = np.zeros(n_groups, dtype=np.int64)

        def count_piece(j: int) -> None:
            # sort, dedup and count one piece; its groups are its own, so
            # the writes into ``out`` never overlap
            lo, hi = cuts[j], cuts[j + 1]
            p = pairs[lo:hi]
            p.sort(kind="stable")
            distinct = np.empty(hi - lo, dtype=bool)
            distinct[0] = True
            np.not_equal(p[1:], p[:-1], out=distinct[1:])
            # pairs sort within their (clustered) group, so g stays aligned
            gd = g[lo:hi][distinct]
            starts = np.flatnonzero(np.concatenate(([True], gd[1:] != gd[:-1])))
            out[gd[starts]] = np.diff(np.append(starts, len(gd)))

        list(groupby_pool().map(count_piece, range(len(cuts) - 1)))
        return out
    elif _is_sorted(g):
        # nearly sorted pairs: the stable sort merges their runs
        pairs.sort(kind="stable")
    else:
        # scattered groups: equal pairs are interchangeable, so the default
        # (vectorised) sort serves, ~9x the stable one (q16: 118K pairs)
        pairs.sort()
    if len(pairs):
        pairs = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))]
    return _bincount(pairs // k, n_groups).astype(np.int64)


def _one_zero_distinct(
    columns: dict[str, PyArrowArray],
    group_cols: list[str],
    agg_specs: list[AggSpec],
) -> list[AggSpec]:
    """Read -0.0 as 0.0 in an Arrow float column counted distinctly: Arrow's
    distinct count tells the two zeros apart, every other path and storage
    counts them once. The read column is added to ``columns`` under a fresh
    name; returns the specs that count it."""
    out = []
    for spec in agg_specs:
        name, c, func = spec
        arr = columns.get(c)
        if (
            func in _CODED_DISTINCT_AGGS
            and arr is not None
            and pa.types.is_floating(arr.type)
        ):
            read = fresh_name(f"__one_zero_{c}__", {*columns, *group_cols})
            columns[read] = pc.add(arr, pa.scalar(0.0, arr.type))
            spec = (name, read, func)
        out.append(spec)
    return out


def _arrow_value_codes(arr: PyArrowArray) -> tuple[np.ndarray, int] | None:
    """(int64 codes, -1 for null; code space) for an Arrow column, computed in
    Arrow; None for float (NaN is a value in Arrow) or a null in a
    dictionary."""
    t = arr.type
    if pa.types.is_floating(t) or pa.types.is_null(t):
        return None
    chunked = arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
    if pa.types.is_dictionary(t):
        combined = chunked.unify_dictionaries().combine_chunks()
        if combined.dictionary.null_count or pa.types.is_floating(
            combined.dictionary.type
        ):
            return None
        codes = selection_to_numpy(combined.indices.fill_null(-1))
        return codes.astype(np.int64, copy=False), len(combined.dictionary)
    encoded = pc.dictionary_encode(chunked)
    if not encoded.num_chunks:
        return np.empty(0, dtype=np.int64), 0
    # chunk dictionaries extend one memo table: indices are global codes
    codes = np.concatenate(
        [selection_to_numpy(c.indices.fill_null(-1)) for c in encoded.chunks]
    ).astype(np.int64, copy=False)
    return codes, len(encoded.chunk(encoded.num_chunks - 1).dictionary)


def _grouped_nunique_wide(
    gid: np.ndarray, valid: np.ndarray, v: np.ndarray, n_groups: int
) -> np.ndarray | None:
    """``_grouped_nunique`` for a wide-ranged 64-bit int column (user ids)
    over scattered groups: the (group, value) pairs are counted in per-thread
    sets of the raw values, without coding the values first (a factorize of
    two million ids took as long as the counting). The threads split the
    pairs by hash, so a group holding most rows does not load one thread.
    None when not taken."""
    nt = thread_count()
    if (
        v.dtype.kind not in "iu"
        or v.dtype.itemsize != 8
        or len(v) < _PARALLEL_NUNIQUE_MIN_ROWS
        or nt <= 1
        or on_engine_thread()
        or n_groups * nt > len(v)
        or gid.dtype != np.int64
        or not gid.flags.c_contiguous
        or _is_sorted(gid)
    ):
        return None
    vmin, vmax = int(v.min()), int(v.max())
    if vmax - vmin + 1 <= max(4 * len(v), 1 << 16):
        return None  # value codes are an offset: _dense_value_codes
    from pandas._libs.lazy_groupby import pairs_nunique_raw_part

    vals = np.ascontiguousarray(v).view(np.int64)
    mask = None if valid.all() else valid.view(np.uint8)
    # one count array a part: the parts split the pairs, not the groups
    outs = np.zeros((nt, n_groups), dtype=np.int64)
    list(
        groupby_pool().map(
            lambda part: pairs_nunique_raw_part(gid, vals, mask, part, nt, outs[part]),
            range(nt),
        )
    )
    return outs.sum(axis=0)


def _dense_value_codes(v: np.ndarray) -> tuple[np.ndarray, int]:
    """(int64 codes, -1 for missing; code space) for a NumPy column: offset
    codes for a small-range int column, else ``pd.factorize``."""
    if v.dtype.kind in "iu" and len(v) and v.dtype != np.dtype("uint64"):
        vmin, vmax = int(v.min()), int(v.max())
        if vmax - vmin + 1 <= max(4 * len(v), 1 << 16):
            return v.astype(np.int64) - vmin, vmax - vmin + 1
    import pandas as pd

    codes, uniques = pd.factorize(v, sort=False)  # NaN/None/NaT -> -1
    return codes.astype(np.int64, copy=False), len(uniques)


_EARLY_EXIT_SORT_CHECK = frozenset(
    np.dtype(t)
    for t in (np.int64, np.int32, np.int16, np.int8, np.uint32, np.uint16, np.uint8)
)


def _is_sorted(arr: np.ndarray) -> bool:
    """Whether a NumPy array is non-decreasing (one cheap pass). Ints stop
    at the first step down (Cython), without a row-sized temporary."""
    if arr.dtype.kind in "mM" and arr.ndim == 1 and arr.dtype.itemsize == 8:
        # on the ticks (NaT the smallest: sorted only when it leads, which
        # the callers check)
        arr = arr.view(np.int64)
    if arr.dtype in _EARLY_EXIT_SORT_CHECK and arr.ndim == 1:
        from pandas._libs.lazy_groupby import nondecreasing

        return bool(nondecreasing(arr))
    return len(arr) > 1 and bool((arr[1:] >= arr[:-1]).all())


def _stepped_tick_codes(
    arr: np.ndarray, ordered: bool
) -> tuple[np.ndarray, int] | None:
    """Codes of a datetime / timedelta key whose values lie on a common
    step (``dt.floor("min")``: minutes in microsecond ticks), addressed
    directly as ``(ticks - least) // step`` with no hash table. None with a
    NaT, no common step in a sample, or too wide a range."""
    n = len(arr)
    if n < 2 or arr.dtype.itemsize != 8:
        return None
    ticks = arr.view(np.int64)
    least = int(ticks.min())
    if least == np.iinfo(np.int64).min:
        return None  # NaT
    step = int(np.gcd.reduce(ticks[:256] - least))
    if step <= 1:
        return None
    space = (int(ticks.max()) - least) // step + 1
    if space > max(4 * n, 1 << 16):
        return None
    offsets = ticks - least
    slots = offsets // step
    if not np.array_equal(slots * step, offsets):
        return None  # a value off the sample's step
    if not ordered:
        return slots, space
    from pandas._libs.lazy_groupby import first_appearance_offset_codes

    return first_appearance_offset_codes(slots, 0, space)


def _run_codes(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """First-appearance codes of a sorted (clustered) array: first appearance
    is ascending order, so a row's code is its run index. No scatter, argsort
    or gather. Returns (codes, n_runs)."""
    n = len(arr)
    codes = np.empty(n, dtype=np.int64)
    codes[0] = 0
    np.not_equal(arr[1:], arr[:-1], out=codes[1:], casting="unsafe")
    np.cumsum(codes, out=codes)
    return codes, int(codes[-1]) + 1


# A code space this small is remapped through a prefix scan and one gather
# (below) instead of a row-sized scatter; up to this many present groups.
_SMALL_SPACE = 1 << 16
_SMALL_SPACE_MAX_GROUPS = 256


def _small_space_remap(raw: np.ndarray, space: int) -> tuple[np.ndarray, int] | None:
    """First-appearance codes for non-negative codes in a small space whose
    values all appear early (low-cardinality keys such as TPC-H flags). The
    distinct values and their first rows come from a short prefix; one gather
    through a ``space``-sized table maps every row, and a row whose value the
    prefix missed maps to -1, which sends the call back to the general path.
    No ``n``-sized scatter, argsort, ``arange`` or bincount is built. Returns
    (codes, n_present) or None."""
    n = len(raw)
    for m in (4096, 1 << 18):
        prefix = raw[: min(m, n)]
        values, first = np.unique(prefix, return_index=True)
        k = len(values)
        if k > _SMALL_SPACE_MAX_GROUPS:
            return None
        remap = np.full(space, -1, dtype=np.int64)
        remap[values[np.argsort(first, kind="stable")]] = np.arange(k, dtype=np.int64)
        codes = remap[raw]
        if m >= n or not (codes < 0).any():
            return codes, k
    return None  # values keep appearing late: the scatter path is cheaper


_DENSE_CODE_DTYPES = frozenset(
    np.dtype(t) for t in (np.int64, np.uint32, np.uint16, np.uint8)
)


def _first_appearance_remap(raw: np.ndarray, space: int) -> tuple[np.ndarray, int]:
    """Map dense codes ``raw`` (0..space-1, -1 missing) to first-appearance
    order. Returns (codes, n_present). O(n) with a ``space``-sized table."""
    n = len(raw)
    if raw.dtype.kind == "u":
        valid = None  # unsigned codes have no -1 (missing) entries
        all_valid = True
    else:
        valid = raw >= 0
        all_valid = bool(valid.all())
    if all_valid and _is_sorted(raw):
        return _run_codes(raw)
    if all_valid and space <= _SMALL_SPACE:
        res = _small_space_remap(raw, space)
        if res is not None:
            return res
    if raw.dtype in _DENSE_CODE_DTYPES and raw.flags.c_contiguous:
        # one pass, no sort: the kernel numbers codes as it first sees them
        from pandas._libs.lazy_groupby import first_appearance_codes

        return first_appearance_codes(raw, space)
    rows = np.arange(n, dtype=np.int64)
    first = np.full(space, n, dtype=np.int64)
    vc = raw if all_valid else raw[valid]
    vr = rows if all_valid else rows[valid]
    first[vc[::-1]] = vr[::-1]  # last write wins -> smallest row
    present = np.flatnonzero(first < n)
    order = np.argsort(first[present], kind="stable")
    remap = np.full(space, -1, dtype=np.int64)
    remap[present[order]] = np.arange(len(present), dtype=np.int64)
    if all_valid:
        return remap[raw], len(present)
    assert valid is not None
    return np.where(valid, remap[np.where(valid, raw, 0)], -1), len(present)


# Arrow buffers are immutable, so whether a chunk is all one-byte strings is
# cached by its buffers (the entry holds them, so an address cannot be
# reused while cached). Repeated queries on one frame skip the offsets scan.
_BYTE_CODES_CACHE: dict[Any, Any] = {}
_BYTE_CODES_CACHE_SIZE = 32


def single_byte_string_codes(arr: PyArrowArray) -> np.ndarray | None:
    """Codes for a null-free Arrow string key whose values are all one byte
    (TPC-H flags): the data buffer is the code array, so no hashing is
    needed. Returns raw uint8 codes, or None."""
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    parts = []
    for ch in chunks:
        if ch.null_count or len(ch) == 0:
            return None
        bufs = ch.buffers()
        if len(bufs) < 3 or bufs[2] is None:
            return None
        key = (bufs[1].address, bufs[2].address, ch.offset, len(ch), str(ch.type))
        hit = _BYTE_CODES_CACHE.get(key)
        if hit is not None:
            if hit[1] is None:
                return None
            parts.append(hit[1])
            continue
        part = _chunk_byte_codes(ch, bufs)
        if len(_BYTE_CODES_CACHE) >= _BYTE_CODES_CACHE_SIZE:
            _BYTE_CODES_CACHE.pop(next(iter(_BYTE_CODES_CACHE)))
        _BYTE_CODES_CACHE[key] = (bufs, part)
        if part is None:
            return None
        parts.append(part)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


_PRESENT_BYTES: dict[Any, Any] = {}


def present_bytes(codes: np.ndarray) -> np.ndarray:
    """The distinct bytes of a uint8 code array, ascending. Remembered
    for the arrays ``single_byte_string_codes`` caches (one pass over a
    6M-row key is 1.5 ms)."""
    from pandas._libs.lazy_fused_agg import byte_histogram

    hit = _PRESENT_BYTES.get(id(codes))
    if hit is not None and hit[0]() is codes:
        return hit[1]
    present = np.flatnonzero(byte_histogram(np.ascontiguousarray(codes))).astype(
        np.uint8
    )
    if len(_PRESENT_BYTES) >= _BYTE_CODES_CACHE_SIZE:
        _PRESENT_BYTES.pop(next(iter(_PRESENT_BYTES)))
    _PRESENT_BYTES[id(codes)] = (weakref.ref(codes), present)
    return present


def _chunk_byte_codes(ch: pa.Array, bufs: list[Any]) -> np.ndarray | None:
    """One chunk's uint8 codes if every value is exactly one byte, else None."""
    off_dt = np.int64 if pa.types.is_large_string(ch.type) else np.int32
    offsets = np.frombuffer(bufs[1], dtype=off_dt, count=ch.offset + len(ch) + 1)
    offs = offsets[ch.offset : ch.offset + len(ch) + 1]
    if not (np.diff(offs) == 1).all():
        return None  # not every value is exactly one byte
    start, stop = int(offs[0]), int(offs[-1])
    return np.frombuffer(bufs[2], dtype=np.uint8)[start:stop]


_PARALLEL_FACTORIZE_MIN_ROWS = 100_000


def _parallel_factorize_fits(keys: np.ndarray) -> bool:
    """Whether ``_parallel_factorize`` takes ``keys`` and pays for them."""
    return (
        keys.dtype == np.int64
        and keys.flags.c_contiguous
        and len(keys) >= _PARALLEL_FACTORIZE_MIN_ROWS
        and thread_count() > 1
        and not on_engine_thread()
    )


def _parallel_factorize(keys: np.ndarray) -> tuple[np.ndarray, int]:
    """First-appearance codes of contiguous int64 ``keys`` and the number
    of distinct keys, with each thread hashing the keys of its own part
    (``pd.factorize`` on one core: 14 of TPC-H q3's 100 ms at SF-10, for
    305K joined rows).

    Each part ranks its keys in its own order of first appearance and
    reports the rows where they first appear; a key's code is the number
    of first appearances before its own."""
    from pandas._libs.lazy_groupby import (
        factorize_part_i8,
        merge_ranks,
        remap_part_i8,
    )

    n = len(keys)
    nt = thread_count()
    codes = np.empty(n, dtype=np.int64)
    pool = groupby_pool()
    firsts = list(pool.map(lambda p: factorize_part_i8(keys, p, nt, codes), range(nt)))
    # a part's ranks over all parts: merge the parts' first rows (each in
    # increasing order) instead of a cumulative sum over every row
    bounds = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum([len(f) for f in firsts], out=bounds[1:])
    merged = np.concatenate(firsts).astype(np.int64, copy=False)
    ranks = np.empty(len(merged), dtype=np.int64)
    merge_ranks(merged, bounds, ranks)
    list(
        pool.map(
            lambda p: remap_part_i8(
                keys, p, nt, codes, ranks[bounds[p] : bounds[p + 1]]
            ),
            range(nt),
        )
    )
    return codes, len(merged)


# Arrow's dictionary encode is one thread; long text keys (URLs, titles) are
# coded faster by hashing row ranges in parallel. Short keys are not.
_HASHED_STRING_KEY_MIN_BYTES = 24


def _hashed_string_key_codes(
    arr: pa.Array | pa.ChunkedArray, ordered: bool
) -> tuple[np.ndarray, int] | None:
    """Codes of a long, null-free text key from the parallel hash factorize;
    None when the key is small, short, has nulls or threads are not free."""
    n = len(arr)
    if (
        n < _PARALLEL_FACTORIZE_MIN_ROWS
        or arr.null_count
        or thread_count() <= 1
        or on_engine_thread()
        or arr.nbytes < _HASHED_STRING_KEY_MIN_BYTES * n
    ):
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = in_one_piece(arr)
    buffers = _hash_str_buffers(arr)
    if buffers is None:
        return None
    codes, reps = _factorize_from_classified([], [("key", buffers)], n)
    if ordered:
        return _first_appearance_remap(codes, len(reps))
    return codes, len(reps)


# Arrow's dictionary encode is one thread (~16 ns a short string). A text
# key of few distinct values is encoded by row slices in parallel past this
# many rows, the slices' small dictionaries merged after; a sample of the
# first rows tells few from many (for many, the merge costs more than it
# saves)
_SLICED_ENCODE_MIN_ROWS = 300_000
_SLICED_ENCODE_SAMPLE = 4096
_SLICED_ENCODE_MAX_SAMPLED = 512


def _sliced_dictionary_codes(
    arr: pa.Array | pa.ChunkedArray,
) -> tuple[np.ndarray, int] | None:
    """First-appearance codes (-1 for null) of a text key with few distinct
    values, from a dictionary encode of each row slice on the pool; None
    when the key is short, looks to have many values or threads are busy.

    The slices' dictionaries are each in first-appearance order, so
    encoding them one after another numbers the values in first-appearance
    order over all rows."""
    n = len(arr)
    if n < _SLICED_ENCODE_MIN_ROWS or thread_count() <= 1 or on_engine_thread():
        return None
    sample = pc.dictionary_encode(arr.slice(0, _SLICED_ENCODE_SAMPLE))
    sampled = sum(len(c.dictionary) for c in _chunks_of(sample))
    if sampled > _SLICED_ENCODE_MAX_SAMPLED:
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = in_one_piece(arr)
    pool = groupby_pool()
    step = -(-n // pool._max_workers)

    def encode(lo: int) -> pa.DictionaryArray:
        return pc.dictionary_encode(arr.slice(lo, step))

    parts = list(pool.map(encode, range(0, n, step)))
    merged = pc.dictionary_encode(pa.concat_arrays([p.dictionary for p in parts]))
    to_global = selection_to_numpy(merged.indices).astype(np.int64)
    codes = np.empty(n, dtype=np.int64)
    at = start = 0
    for part in parts:
        k = len(part.dictionary)
        lookup = np.empty(k + 1, dtype=np.int64)
        lookup[:k] = to_global[at : at + k]
        lookup[k] = -1  # a null index, filled as -1 below
        indices = part.indices
        if indices.null_count:
            indices = indices.fill_null(-1)
        rows = selection_to_numpy(indices)
        np.take(lookup, rows, out=codes[start : start + len(rows)])
        at += k
        start += len(rows)
    return codes, len(merged.dictionary)


def _chunks_of(arr: pa.Array | pa.ChunkedArray) -> list[pa.Array]:
    return list(arr.chunks) if isinstance(arr, pa.ChunkedArray) else [arr]


def _hashed_key_tuple_codes(
    keys: list[ArrayLike], n: int
) -> tuple[np.ndarray, int] | None:
    """First-appearance group ids of several keys from ONE parallel hash
    factorize of the key tuple, in place of coding each key and combining
    the codes (one hash table a key, then one more for the tuple).

    Taken when a key is wide (an int range too large to address directly, or
    text longer than a byte), where the per-key codes each cost a hash table.
    None when the keys are few, small, hold nulls or are of another kind."""
    if (
        len(keys) < 2
        or n < _PARALLEL_FACTORIZE_MIN_ROWS
        or thread_count() <= 1
        or on_engine_thread()
    ):
        return None
    int_like: list[tuple[str, np.ndarray]] = []
    strings: list[tuple[str, tuple[np.ndarray, ...]]] = []
    wide = False
    for i, key in enumerate(keys):
        name = str(i)
        if isinstance(key, np.ndarray):
            if key.dtype.kind not in "iu" or key.dtype == np.dtype("uint64"):
                return None
            if not wide:
                wide = int(key.max()) - int(key.min()) + 1 > max(4 * n, 1 << 16)
            int_like.append((name, np.ascontiguousarray(key, dtype=np.int64)))
            continue
        if not isinstance(key, (pa.Array, pa.ChunkedArray)):
            return None
        if not (pa.types.is_string(key.type) or pa.types.is_large_string(key.type)):
            return None
        if key.null_count:
            return None
        if isinstance(key, pa.ChunkedArray):
            key = in_one_piece(key)
        buffers = _hash_str_buffers(key)
        if buffers is None:
            return None
        wide = wide or len(buffers[1]) > n
        strings.append((name, buffers))
    if not wide:
        return None
    codes, reps = _factorize_from_classified(int_like, strings, n)
    return _first_appearance_remap(codes, len(reps))


# The kept share of rows below which ``_selected_text_key_codes`` leaves the
# kept rows to be gathered (q39 keeps 2%: 17 ms in place).
_IN_PLACE_MIN_FRACTION = 0.125


def _mostly_selected(selection: np.ndarray) -> bool:
    """Whether a deferred filter kept at least the share of rows the fused
    pipeline hands on as a mask (``DEFER_SELECTION_MIN_FRACTION``)."""
    from pandas.lazy.physical.fused import DEFER_SELECTION_MIN_FRACTION

    return bool(
        np.count_nonzero(selection) >= DEFER_SELECTION_MIN_FRACTION * len(selection)
    )


def _selected_text_key_codes(
    keys: list[ArrayLike], selection: np.ndarray
) -> tuple[np.ndarray, int, np.ndarray] | None:
    """Group ids of the rows a deferred filter kept, for keys holding long
    text: the kept strings are hashed where they lie (with the int keys
    at those rows) and factorized, never gathered into new columns (q37:
    600K URLs, a 54 MB copy). Returns (gid over every row, -1 where
    dropped, in order of first appearance; the number of groups; each
    group's first row), or None when the keys do not fit."""
    n = len(selection)
    if (
        selection.dtype != bool
        or n < _PARALLEL_FACTORIZE_MIN_ROWS
        or thread_count() <= 1
        or on_engine_thread()
    ):
        return None
    texts: list[pa.Array] = []
    blanked: dict[int, BlankedText] = {}  # by position in ``texts``
    ints: list[np.ndarray] = []
    for key in keys:
        if isinstance(key, BlankedText):
            if key.source.null_count or len(key) != n:
                return None
            blanked[len(texts)] = key
            texts.append(key.source)
            continue
        if isinstance(key, np.ndarray):
            if key.dtype.kind not in "iu" or key.dtype == np.dtype("uint64"):
                return None
            ints.append(key)
            continue
        if not isinstance(key, (pa.Array, pa.ChunkedArray)):
            return None
        if not (pa.types.is_string(key.type) or pa.types.is_large_string(key.type)):
            return None
        if key.null_count:
            return None
        texts.append(in_one_piece(key) if isinstance(key, pa.ChunkedArray) else key)
    if not texts or sum(t.nbytes for t in texts) < _HASHED_STRING_KEY_MIN_BYTES * n:
        return None
    m = int(np.count_nonzero(selection))
    if m < n * _IN_PLACE_MIN_FRACTION and not blanked:
        # few rows kept: gathering them costs less than the row-sized
        # arrays this path writes
        return None
    rows = np.flatnonzero(selection).astype(np.int64, copy=False)
    strings: list[tuple[str, tuple[np.ndarray, ...]]] = []
    for i, text in enumerate(texts):
        found = _hash_str_buffers(text)
        if found is None:
            return None
        buffers: tuple[np.ndarray, ...] = found
        if i in blanked:
            # the text's own rows, a blank hashed as the empty string
            own = blanked[i].source_rows(rows).astype(np.int64, copy=False)
            buffers = (*found, own)
        strings.append((f"s{i}", buffers))
    int_like = [
        (f"i{i}", np.take(key, rows).astype(np.int64, copy=False))
        for i, key in enumerate(ints)
    ]
    codes, reps = _factorize_from_classified(int_like, strings, m, rows=rows)
    codes, n_groups = _first_appearance_remap(codes, len(reps))
    first = _first_rows_of_ordered_codes(codes, codes >= 0, True, n_groups)
    gid = np.full(n, -1, dtype=np.int64)
    gid[rows] = codes
    return gid, n_groups, rows[first]


def _dictionary_key_codes(
    arr: PyArrowArray, ordered: bool
) -> tuple[np.ndarray, int] | None:
    """Key codes of a dictionary (categorical) column: its indices into the
    unified dictionary, -1 for a null. Only the categories present become
    groups, as eager's ``observed=True``. None for a dictionary of floats
    (NaN) or one holding a null."""
    chunked = arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
    if chunked.num_chunks == 0:
        return None
    combined = chunked.unify_dictionaries().combine_chunks()
    dictionary = combined.dictionary
    if dictionary.null_count or pa.types.is_floating(dictionary.type):
        return None
    raw = selection_to_numpy(combined.indices.fill_null(-1)).astype(
        np.int64, copy=False
    )
    space = len(dictionary)
    if ordered:
        return _first_appearance_remap(raw, space)
    return raw, space


def _first_appearance_key_codes(
    arr: ArrayLike, ordered: bool = True
) -> tuple[np.ndarray, int] | None:
    """(int64 codes with -1 for a null key, code space), computed in the key's
    storage; None when the key is not supported.

    With ``ordered`` the codes are in first-appearance order and the space is
    the number of distinct keys. Without it they are any dense codes in
    ``0..space-1`` (cheaper: one of several keys only needs that, since
    ``_combine_key_codes`` orders the combined key)."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind not in "iubfOUSMm":
            return None
        if arr.dtype.kind in "iuM" and _is_sorted(arr):
            # sorted keys (NaT sorts first in datetime64, so a NaT-free
            # sorted column is checked by its first value)
            if arr.dtype.kind != "M" or not np.isnat(arr[0]):
                return _run_codes(arr)
        if arr.dtype.kind in "iu" and len(arr) and arr.dtype != np.dtype("uint64"):
            kmin, kmax = int(arr.min()), int(arr.max())
            space = kmax - kmin + 1
            if space <= max(4 * len(arr), 1 << 16):
                # bounded int key: direct-addressed, no hashing
                if (
                    ordered
                    and space > _SMALL_SPACE
                    and arr.dtype in _EARLY_EXIT_SORT_CHECK
                    and arr.flags.c_contiguous
                ):
                    # one pass, no shifted int64 copy of the keys
                    from pandas._libs.lazy_groupby import (
                        first_appearance_offset_codes,
                    )

                    return first_appearance_offset_codes(arr, kmin, space)
                raw = arr.astype(np.int64) - kmin
                return _first_appearance_remap(raw, space) if ordered else (raw, space)
        if arr.dtype.kind in "mM":
            stepped = _stepped_tick_codes(arr, ordered)
            if stepped is not None:
                return stepped
        if arr.dtype.kind in "iu" and arr.dtype != np.dtype("uint64"):
            wide = np.ascontiguousarray(arr, dtype=np.int64)
            if _parallel_factorize_fits(wide):
                return _parallel_factorize(wide)
        import pandas as pd

        codes, uniques = pd.factorize(arr, sort=False)  # NaN/None/NaT -> -1
        return codes.astype(np.int64, copy=False), len(uniques)
    if not isinstance(arr, (pa.Array, pa.ChunkedArray)):
        return None
    t = arr.type
    if pa.types.is_dictionary(t):
        return _dictionary_key_codes(arr, ordered)
    # Arrow float NaN is a value, not missing, unlike pandas' NaN grouping
    if pa.types.is_floating(t) or pa.types.is_null(t):
        return None
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        flags = single_byte_string_codes(arr)
        if flags is not None:
            return _first_appearance_remap(flags, 256) if ordered else (flags, 256)
        hashed = _hashed_string_key_codes(arr, ordered)
        if hashed is not None:
            return hashed
        sliced = _sliced_dictionary_codes(arr)
        if sliced is not None:
            return sliced
    encoded = pc.dictionary_encode(arr)  # nulls -> null indices
    chunks = encoded.chunks if isinstance(encoded, pa.ChunkedArray) else [encoded]
    if not chunks:
        return np.empty(0, dtype=np.int64), 0
    # chunk dictionaries extend one memo table: indices are global codes
    codes = np.concatenate(
        [selection_to_numpy(c.indices.fill_null(-1)) for c in chunks]
    ).astype(np.int64, copy=False)
    return codes, len(chunks[-1].dictionary)


def _combine_key_codes(
    code_list: list[np.ndarray], n_list: list[int], n: int
) -> tuple[np.ndarray, int] | None:
    """Group ids in first-appearance order of the key tuple (-1: any null key),
    and the number of groups; None when the key space cannot be combined."""
    if len(code_list) == 1:
        return code_list[0].astype(np.int64, copy=False), n_list[0]
    import pandas as pd

    space = 1
    for k in n_list:
        space *= max(k, 1)
    if space <= _SMALL_SPACE and all(c.dtype.kind == "u" for c in code_list):
        # null-free small codes (single-byte string keys): build the composite
        # in uint32 rather than int64 and skip the null bookkeeping
        small: np.ndarray = code_list[0].astype(
            np.uint16 if space <= 1 << 16 else np.uint32
        )
        for codes, k in zip(code_list[1:], n_list[1:], strict=True):
            small *= max(k, 1)
            small += codes
        return _first_appearance_remap(small, space)

    comp: Any = None
    null = None
    space = 1
    for codes, k in zip(code_list, n_list, strict=True):
        k = max(k, 1)
        # one reduction to skip the null bookkeeping for null-free keys
        if n and codes.min() < 0:
            neg = codes < 0
            null = neg if null is None else null | neg
            codes = np.where(neg, 0, codes)
        if comp is None:
            comp = codes.astype(np.int64, copy=True)
            space = k
            continue
        if space * k > 2**62:
            # compress the keys combined so far to their observed tuples
            # (as pandas' get_group_index does) so many keys fit int64
            sub, uniques = pd.factorize(comp, sort=False)
            comp, space = sub.astype(np.int64, copy=False), max(len(uniques), 1)
            if space * k > 2**62:
                return None
        comp *= k
        comp += codes
        space *= k
    if null is None:
        null = np.zeros(n, dtype=bool)
    elif null.any():
        comp[null] = -1
    if space <= max(4 * n, 1 << 16):
        # direct-addressed: rank composite values by first row, O(n)
        return _first_appearance_remap(comp, space)
    # large key space: hash the composite of the rows with no null key
    if not null.any():
        if _parallel_factorize_fits(comp):
            return _parallel_factorize(comp)
        gid, uniques = pd.factorize(comp, sort=False)
        return gid.astype(np.int64, copy=False), len(uniques)
    gid = np.full(n, -1, dtype=np.int64)
    sub, uniques = pd.factorize(comp[~null], sort=False)
    gid[~null] = sub
    return gid, len(uniques)


def _bincount_totals(
    values: dict[str, np.ndarray],
    g_all: np.ndarray,
    trash: int,
    n_groups: int,
    summed: set[str],
    exact: set[str],
) -> tuple[dict[str, np.ndarray], ...] | None:
    """The per-group counts and sums of ``_coded_grouped_arrays``: one
    bincount a column (and one of the group sizes shared by NaN-free
    columns), all run in one pool map. None when an integer sum could not
    come out exact in float64."""
    n = len(g_all)
    jobs: list[tuple[np.ndarray, np.ndarray | None]] = []
    count_job: dict[str, int] = {}
    sum_job: dict[str, int] = {}
    sizes_job = None  # group sizes over non-null keys, shared by NaN-free columns
    for col, v in values.items():
        nan = None
        if v.dtype.kind == "f":
            nan = np.isnan(v)
            if not nan.any():
                nan = None
        int_sum = v.dtype.kind == "b"
        if v.dtype.kind in "iu" and col in summed:
            # Python ints: np.abs(int64.min) overflows
            vmax = max(abs(int(v.min())), abs(int(v.max()))) if len(v) else 0
            # int64 totals are exact while they cannot overflow
            int_sum = vmax * n < 2**63
            if col in exact and not int_sum and vmax * n >= 2**53:
                return None  # float accumulation not exact
        if nan is None:
            g = g_all
            w = v
            if sizes_job is None:
                sizes_job = len(jobs)
                jobs.append((g, None))
            count_job[col] = sizes_job
        else:
            g, w = np.where(nan, trash, g_all), v
            count_job[col] = len(jobs)
            jobs.append((g, None))
        if col in summed:
            sum_job[col] = len(jobs)
            jobs.append((g, w if int_sum else w.astype(np.float64, copy=False)))
    results = [r[:n_groups] for r in _bincount_many(jobs, n_groups + 1)]
    as_counts = {j: results[j].astype(np.int64) for j in set(count_job.values())}

    sums: dict[str, np.ndarray] = {}
    wide_sums: dict[str, np.ndarray] = {}
    float_sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    for col, v in values.items():
        counts[col] = as_counts[count_job[col]]
        if col not in summed:
            continue
        total = results[sum_job[col]]
        if v.dtype.kind in "iub" and col not in exact:
            # only averaged: the float total is what the mean divides, and
            # it may be past what an int64 holds
            float_sums[col] = total
            continue
        if total.dtype.kind == "f" and v.dtype.kind in "iub":
            total = np.rint(total).astype(np.int64)
        if v.dtype.kind == "b":
            total = total.astype(np.int64, copy=False)
        elif v.dtype.kind in "iu":
            total = _sum_in_eager_dtype(total.astype(np.int64, copy=False), v.dtype)
        else:
            # the mean divides the float64 total: one rounding to float32
            wide_sums[col] = total
            total = total.astype(v.dtype, copy=False)
        sums[col] = total

    return counts, sums, wide_sums, float_sums


def _one_row_totals(
    values: dict[str, np.ndarray], summed: set[str], exact: set[str]
) -> tuple[dict[str, np.ndarray], ...]:
    """The counts and sums of ``_coded_grouped_arrays`` when every row is its
    own group in row order: each group's count is 1 (0 for a NaN) and its
    sum the row's value (0 for a NaN), with no bincount."""
    sums: dict[str, np.ndarray] = {}
    wide_sums: dict[str, np.ndarray] = {}
    float_sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    ones = None
    for col, v in values.items():
        nan = np.isnan(v) if v.dtype.kind == "f" else None
        if nan is not None and nan.any():
            counts[col] = (~nan).astype(np.int64)
        else:
            nan = None
            if ones is None:
                ones = np.ones(len(v), dtype=np.int64)
            counts[col] = ones
        if col not in summed:
            continue
        if v.dtype.kind in "iub" and col not in exact:
            float_sums[col] = v.astype(np.float64)
            continue
        if v.dtype.kind == "b":
            total = v.astype(np.int64)
        elif v.dtype.kind in "iu":
            total = _sum_in_eager_dtype(v, v.dtype).copy()
        else:
            wide = v.astype(np.float64)
            if nan is not None:
                wide[nan] = 0.0
            wide_sums[col] = wide
            total = wide.astype(v.dtype, copy=False)
        sums[col] = total
    return counts, sums, wide_sums, float_sums


def _groups_dense(n_groups: int, n: int, nt: int) -> bool:
    """Whether a group-sized result per row chunk would cost about as much
    as the chunk's rows (at least a group for every two rows of a chunk),
    so splitting a bincount or scatter by rows does not pay."""
    return n_groups * 2 * nt >= n


def _bincount(g: np.ndarray, n_groups: int, weights: Any = None) -> np.ndarray:
    """np.bincount over row chunks in the groupby pool for large inputs
    (bincount releases the GIL; ~2x at 6M rows)."""
    n = len(g)
    if n < _PARALLEL_GROUPBY_MIN_ROWS:
        return np.bincount(g, weights=weights, minlength=n_groups)
    nt = thread_count()
    if _groups_dense(n_groups, n, nt):
        return np.bincount(g, weights=weights, minlength=n_groups)
    step = (n + nt - 1) // nt

    def part(i: int) -> np.ndarray:
        lo, hi = i * step, min(n, (i + 1) * step)
        w = None if weights is None else weights[lo:hi]
        return np.bincount(g[lo:hi], weights=w, minlength=n_groups)

    return _summed(groupby_pool().map(part, range(nt)))


def _summed(parts: Iterable[np.ndarray]) -> np.ndarray:
    """The element-wise sum of chunk results, added in chunk order."""
    total: Any = sum(parts)
    return total


def _selected_counts(
    arrays: ArrayDict, agg_specs: list[AggSpec], selection: np.ndarray
) -> ArrayDict | None:
    """Whole-input counts of columns that hold no missing value, from a
    deferred filter's mask alone (``COUNT(*) ... WHERE``: no gather of the
    kept rows); None when an output is not such a count."""
    if selection.dtype != np.bool_ or not agg_specs:
        return None
    for _, name, func in agg_specs:
        arr = arrays.get(name)
        if func != "count" or arr is None:
            return None
        # (NumPy only: an Arrow column's count comes back in Arrow)
        if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iub":
            return None
    kept = np.int64(np.count_nonzero(selection))
    return {output: np.array([kept]) for output, _, _ in agg_specs}


def _apply_selection(
    arrays: ArrayDict, selection: np.ndarray
) -> LateColumns | ArrayDict:
    """Gather the rows a deferred filter selected."""

    return take_all_columns(arrays, np.flatnonzero(selection))


def _reorder_selected(
    gid: np.ndarray, n_groups: int
) -> tuple[np.ndarray, int, np.ndarray] | None:
    """Group ids restricted to selected rows (``gid`` is -1 on rows a deferred
    filter dropped or with a null key): absent groups are removed and the rest
    renumbered in first-appearance order over the selected rows, as eager's
    ``groupby(sort=False)`` after the filter would number them. Works from a
    growing prefix, so only for few groups that appear early. Returns
    (gid, n_groups, first_rows) or None."""
    if n_groups > _SMALL_SPACE_MAX_GROUPS:
        return None
    n = len(gid)
    shifted = gid + 1  # 0 = dropped
    # how many groups the selected rows hold: a prefix holding as many
    # holds the first row of each (one pass, instead of renumbering all
    # rows for each prefix tried and checking what is left)
    seen = np.zeros(n_groups + 1, dtype=bool)
    seen[shifted] = True
    present = int(np.count_nonzero(seen[1:]))
    for m in (4096, 1 << 18):
        prefix = gid[: min(m, n)]
        pos = np.flatnonzero(prefix >= 0)
        values, first = np.unique(prefix[pos], return_index=True)
        k = len(values)
        if k < present:
            if m >= n:
                break
            continue
        first_rows = pos[first]
        order = np.argsort(first_rows, kind="stable")
        remap = np.full(n_groups + 1, -1, dtype=np.int64)
        remap[values[order] + 1] = np.arange(k, dtype=np.int64)
        return remap[shifted], k, first_rows[order]
    return None


def _reorder_selected_in_order(
    gid: np.ndarray, masked: np.ndarray, n_groups: int
) -> tuple[np.ndarray, int, np.ndarray]:
    """``_reorder_selected`` for codes ``gid`` that ascend with the rows
    (run codes of a sorted key), ``masked`` being them with the dropped rows
    set to -1: the selected rows' codes still ascend, so their order of
    first appearance is the codes' order, and the groups left are renumbered
    by rank. A group's row for its key values is where its run starts in
    ``gid`` (any row of a group holds its keys)."""
    shifted = masked + 1  # 0 = dropped
    seen = np.zeros(n_groups + 1, dtype=bool)
    seen[shifted] = True
    seen[0] = False
    rank = np.cumsum(seen, dtype=np.int64) - 1
    rank[~seen] = -1
    left = np.flatnonzero(seen[1:])
    first_rows = np.searchsorted(gid, left, side="left").astype(np.int64, copy=False)
    return rank[shifted], len(left), first_rows


def _first_positions(idx: np.ndarray, nbins: int) -> np.ndarray:
    """Each bin's first row in ``idx`` (int64; bins never hit are left
    unset). A reversed scatter leaves each slot's first position, as the last
    write of a repeated index wins. Large inputs scatter per row chunk in the
    groupby pool, each chunk into its own array, then keep the earliest."""
    n = len(idx)
    nt = thread_count()
    if n < _PARALLEL_GROUPBY_MIN_ROWS or _groups_dense(nbins, n, nt):
        first = np.empty(nbins, dtype=np.int64)
        first[idx[::-1]] = np.arange(n - 1, -1, -1, dtype=np.int64)
        return first
    step = (n + nt - 1) // nt

    def part(i: int) -> np.ndarray:
        lo, hi = i * step, min(n, (i + 1) * step)
        out = np.full(nbins, n, dtype=np.int64)
        out[idx[lo:hi][::-1]] = np.arange(hi - 1, lo - 1, -1, dtype=np.int64)
        return out

    parts = list(groupby_pool().map(part, range(nt)))
    first = parts[0]
    for other in parts[1:]:
        np.minimum(first, other, out=first)
    return first


def _order_by_positions(pos: np.ndarray, n: int) -> np.ndarray:
    """``np.argsort(pos)`` for distinct row positions in ``[0, n)``: scatter
    each entry's index to its position and compact, O(n) instead of a
    comparison sort (7 ms for 100K groups over 1.5M rows)."""
    if len(pos) * 16 < n:  # few groups: the comparison sort is cheaper
        return np.argsort(pos, kind="stable")
    dt = np.int32 if len(pos) < 2**31 - 1 else np.int64
    at: np.ndarray = np.full(n, -1, dtype=dt)
    at[pos] = np.arange(len(pos), dtype=dt)
    return at[at >= 0].astype(np.intp, copy=False)


def _counts_in_int64(g: np.ndarray, w: np.ndarray | None) -> bool:
    """Whether a ``_bincount_many`` job can count or add up in int64
    (Cython): int64 codes and no weights or integer / bool weights."""
    if g.dtype != np.int64 or not g.flags.c_contiguous:
        return False
    if w is None:
        return True
    return (
        w.dtype in _EARLY_EXIT_SORT_CHECK or w.dtype == np.bool_
    ) and w.flags.c_contiguous


def _int_counts_many(
    jobs: list[tuple[np.ndarray, np.ndarray | None]], n_groups: int
) -> list[np.ndarray]:
    """``_bincount_many`` in int64 for count and integer-sum jobs: one
    scatter-add pass a job (no float64 copy of the weights), row chunks
    side by side with their own totals unless the groups are dense."""
    from pandas._libs.lazy_groupby import grouped_int_sum, grouped_row_count

    def run(g: np.ndarray, w: np.ndarray | None, lo: int, hi: int) -> np.ndarray:
        out = np.zeros(n_groups, dtype=np.int64)
        if w is None:
            grouped_row_count(g, lo, hi, out)
        else:
            grouped_int_sum(
                g, w.view(np.uint8) if w.dtype == np.bool_ else w, lo, hi, out
            )
        return out

    n = max(len(g) for g, _ in jobs)
    nt = thread_count()
    if n < _PARALLEL_GROUPBY_MIN_ROWS or nt == 1:
        return [run(g, w, 0, len(g)) for g, w in jobs]
    if _groups_dense(n_groups, n, nt):
        return list(
            groupby_pool().map(lambda job: run(job[0], job[1], 0, len(job[0])), jobs)
        )

    def part(task: tuple[int, int]) -> np.ndarray:
        j, i = task
        g, w = jobs[j]
        step = (len(g) + nt - 1) // nt
        return run(g, w, i * step, min(len(g), (i + 1) * step))

    tasks = [(j, i) for j in range(len(jobs)) for i in range(nt)]
    parts = list(groupby_pool().map(part, tasks))
    return [_summed(parts[j * nt : (j + 1) * nt]) for j in range(len(jobs))]


def _bincount_many(
    jobs: list[tuple[np.ndarray, np.ndarray | None]], n_groups: int
) -> list[np.ndarray]:
    """``_bincount`` for several ``(group_ids, weights)`` jobs in one pool map,
    so the columns of one group-by share a single dispatch and wait. Each
    job's chunk results are summed in chunk order, as ``_bincount`` does."""
    if not jobs:
        return []
    if all(_counts_in_int64(g, w) for g, w in jobs):
        return _int_counts_many(jobs, n_groups)
    if max(len(g) for g, _ in jobs) < _PARALLEL_GROUPBY_MIN_ROWS:
        return [np.bincount(g, weights=w, minlength=n_groups) for g, w in jobs]
    nt = thread_count()
    if _groups_dense(n_groups, max(len(g) for g, _ in jobs), nt):
        # as many groups as a chunk has rows: per-chunk counts would each be
        # group-sized, and adding them up costs more than the counting; the
        # jobs run side by side instead, each over all its rows
        return list(
            groupby_pool().map(
                lambda job: np.bincount(job[0], weights=job[1], minlength=n_groups),
                jobs,
            )
        )

    def part(task: tuple[int, int]) -> np.ndarray:
        j, i = task
        g, w = jobs[j]
        step = (len(g) + nt - 1) // nt
        lo, hi = i * step, min(len(g), (i + 1) * step)
        return np.bincount(
            g[lo:hi], weights=None if w is None else w[lo:hi], minlength=n_groups
        )

    tasks = [(j, i) for j in range(len(jobs)) for i in range(nt)]
    parts = list(groupby_pool().map(part, tasks))
    return [_summed(parts[j * nt : (j + 1) * nt]) for j in range(len(jobs))]


_INCREASING_CHUNK_ROWS = 1_000_000


def _strictly_increasing(arr: np.ndarray) -> bool:
    """Whether each value of int column ``arr`` exceeds the one before it:
    row chunks are checked side by side, without a row-sized temporary."""
    from pandas._libs import lazy_groupby as lg

    n = len(arr)
    if arr.dtype != np.int64 or not arr.flags.c_contiguous:
        return bool((arr[1:] > arr[:-1]).all())
    n_chunks = min(thread_count(), n // _INCREASING_CHUNK_ROWS)
    if n_chunks < 2 or on_engine_thread():
        return bool(lg.strictly_increasing(arr, 0, n))
    step = (n + n_chunks - 1) // n_chunks
    checks = groupby_pool().map(
        lambda lo: lg.strictly_increasing(arr, lo, min(n, lo + step + 1)),
        range(0, n - 1, step),
    )
    return all(list(checks))


def _source_key_unique(df: pd.DataFrame, name: str) -> bool:
    """Whether NumPy int column ``name`` of source frame ``df`` is known to
    hold no duplicate (checked at execution, as the frame may have changed
    since planning). An increasing column takes one pass and a dense range
    one bincount; a small column of scattered ids hashes, and a large one
    is not checked (False)."""
    arr = df[name].to_numpy() if name in df.columns else None
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iu" or len(arr) < 1:
        return False
    if len(arr) < 2 or _strictly_increasing(arr):
        return True  # the usual primary-key layout
    lo, hi = int(arr.min()), int(arr.max())
    if hi - lo + 1 <= 4 * len(arr):
        return int(np.bincount(arr - lo).max()) <= 1
    if len(arr) >= _PARALLEL_FACTORIZE_MIN_ROWS:
        # scattered ids: a hash table over the whole source column costs
        # more than grouping by every key does, so the guard does not hold
        return False
    import pandas as pd

    return bool(pd.Index(arr).is_unique)


def _sum_in_eager_dtype(total: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Grouped sums in their planned dtype: 64 bits wide for any integer
    column (int64, or uint64 for an unsigned one), whatever the totals;
    the value column's own float dtype (float32 sums stay float32). Eager
    keeps a narrow integer sum narrow while every total fits, a type that
    depends on the data (lazy_dev/docs/EAGER_DIFFERENCES.md)."""
    if dtype.kind in "iu":
        return total.astype(np.uint64 if dtype.kind == "u" else np.int64, copy=False)
    return total.astype(dtype, copy=False)


def _arrow_sum_in_eager_type(total: pa.Array, value_type: pa.DataType) -> pa.Array:
    """acero's grouped sums in their planned type: 64-bit integers (int64
    for booleans and signed integers, uint64 for unsigned ones), the
    column's own type for floats."""
    if pa.types.is_boolean(value_type):
        return pc.cast(total, pa.int64())
    if pa.types.is_integer(value_type):
        wide = pa.uint64() if pa.types.is_unsigned_integer(value_type) else pa.int64()
        return total if total.type == wide else pc.cast(total, wide)
    if not pa.types.is_float32(value_type) or total.type == value_type:
        return total
    try:
        return pc.cast(total, value_type)  # a checked cast
    except pa.ArrowInvalid:
        return total


def _sorted_key_columns(
    input_arrays: SelectedArrays | ArrayDict,
    agg_specs: list[AggSpec],
    n_source: int,
    n: int,
) -> tuple[dict[str, None], set[tuple[str, str]]] | None:
    """What ``_sorted_key_aggs`` computes per run: the ``n_unique``
    columns (an ordered set) and the ``(column, reduction)`` pairs read by
    sum / min / max / mean / non-NaN count. None when a value column or a
    function is outside the fast path."""
    spans: dict[str, None] = {}
    reduce_cols: set[tuple[str, str]] = set()
    for _, in_col, func in agg_specs:
        v = input_arrays.get(in_col)
        if not isinstance(v, np.ndarray) or len(v) != n_source:
            return None
        if func in _CODED_DISTINCT_AGGS:
            if v.dtype.kind not in "iu" or v.dtype == np.dtype("uint64"):
                return None
            spans[in_col] = None
        elif func == "count" and v.dtype.kind == "f":
            # non-NaN count (q13: count(o_orderkey) after a left join)
            if np.isnan(v).any():
                reduce_cols.add((in_col, "count_valid"))
        elif func in ("sum", "count", "mean", "min", "max"):
            if v.dtype.kind == "f":
                if v.dtype != np.float64:
                    return None
                if not (func in ("sum", "mean") and v.flags.c_contiguous):
                    if np.isnan(v).any():
                        return None
                # else: runs_sum_f8 reports NaN per piece, in parallel
            elif v.dtype.kind not in "iu" or v.dtype == np.dtype("uint64"):
                return None
            elif func in ("sum", "mean"):
                vmax = max(abs(int(v.min())), abs(int(v.max())))
                if vmax and vmax * n >= 2**63:
                    return None
            if func != "count":
                reduce_cols.add((in_col, func))
        else:
            return None
    return spans, reduce_cols


def _sorted_key_cuts(
    key: np.ndarray, rows: np.ndarray | None, n: int, pieces: int
) -> list[int]:
    """Row positions that cut ``n`` rows into at most ``pieces`` ranges at
    key boundaries (positions in ``rows`` when a filter kept only those)."""
    cuts = [0]
    for i in range(1, pieces):
        if rows is None:
            cut = int(np.searchsorted(key, key[i * n // pieces], side="left"))
        else:
            # the first kept row at or after the first source row with this
            # key (a guess when the key is not sorted; pieces check)
            first = np.searchsorted(key, key[rows[i * n // pieces]], side="left")
            cut = int(np.searchsorted(rows, first, side="left"))
        if cuts[-1] < cut < n:
            cuts.append(cut)
    cuts.append(n)
    return cuts


def _run_reduction(
    v: np.ndarray, func: str, starts: np.ndarray
) -> tuple[str, np.ndarray] | None:
    """One ``(name, per-run array)`` reduction of ``v`` over the runs that
    begin at ``starts``; None when a float sum met a NaN (skip-NaN sums are
    the general path's)."""
    if func in ("sum", "mean"):
        if v.dtype == np.float64 and v.flags.c_contiguous:
            from pandas._libs.lazy_groupby import runs_sum_f8

            out_sum = np.empty(len(starts), dtype=np.float64)
            if runs_sum_f8(v, starts.astype(np.int64, copy=False), out_sum):
                return None
            return "sum", out_sum
        if v.dtype.kind != "f":
            v = v.astype(np.int64, copy=False)
        return "sum", np.add.reduceat(v, starts)
    if func == "count_valid":
        return func, np.add.reduceat(~np.isnan(v), starts, dtype=np.int64)
    if func == "min":
        return func, np.minimum.reduceat(v, starts)
    return func, np.maximum.reduceat(v, starts)


def _merge_run_reductions(
    parts: list[dict[tuple[str, str], np.ndarray]], offsets: np.ndarray
) -> dict[tuple[str, str], np.ndarray]:
    """Concatenate the pieces' per-run reductions. Every piece copies its
    share of each output: the copies, and the first touch of the outputs'
    pages, run side by side (q18: two 12 MB concatenations were 7 ms on
    one thread)."""
    total = int(offsets[-1])
    merged = {
        name: np.empty(total, dtype=np.result_type(*[p[name] for p in parts]))
        for name in parts[0]
    }
    if not merged:
        return merged

    def place(j: int) -> None:
        lo, hi = int(offsets[j]), int(offsets[j + 1])
        for name, out_arr in merged.items():
            out_arr[lo:hi] = parts[j][name]

    if total >= _PARALLEL_GROUPBY_MIN_ROWS and len(parts) > 1:
        list(groupby_pool().map(place, range(len(parts))))
    else:
        for j in range(len(parts)):
            place(j)
    return merged


def _sorted_key_outputs(
    input_arrays: SelectedArrays | ArrayDict,
    agg_specs: list[AggSpec],
    merged: dict[Any, Any],
    reduce_cols: set[tuple[str, str]],
) -> ArrayDict:
    """The output column of every aggregate, from the merged per-run
    results."""
    sizes = merged.get("__size__")  # only made for count / mean
    out: ArrayDict = {}
    for out_name, in_col, func in agg_specs:
        if func in _CODED_DISTINCT_AGGS:
            arr = merged[(in_col, "nunique")].astype(np.int64, copy=False)
        elif func == "count":
            arr = (
                merged[(in_col, "count_valid")]
                if (in_col, "count_valid") in reduce_cols
                else sizes
            )
        elif func == "sum":
            arr = _sum_in_eager_dtype(
                merged[(in_col, "sum")], input_arrays[in_col].dtype
            )
        elif func == "mean":
            arr = merged[(in_col, "sum")] / sizes
        else:
            arr = merged[(in_col, func)]
        if any(arr is a for a in out.values()):
            arr = arr.copy()
        out[out_name] = arr
    return out


def _sorted_key_aggs_selected(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray,
) -> tuple[ArrayDict, np.ndarray] | None:
    """``_sorted_key_aggs`` under a deferred filter's dense mask: the
    sorted key's runs are reduced over the kept rows' positions, not by
    renumbering row-sized group codes (q28: ``URL <> ''`` before a group-by
    on ``CounterID``, 36 -> 8 ms). Arrow number columns without missing
    values are read as NumPy. None when the shape does not apply."""
    if len(group_cols) != 1 or selection.dtype != bool:
        return None
    key = input_arrays.get(group_cols[0])
    if not (
        isinstance(key, np.ndarray)
        and key.dtype.kind in "iu"
        and len(key) >= _PARALLEL_GROUPBY_MIN_ROWS
        and key[0] <= key[-1]
        and _is_sorted(key)
    ):
        return None
    arrays: ArrayDict = {group_cols[0]: key}
    for _, in_col, _ in agg_specs:
        v = input_arrays.get(in_col)
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            v = _arrow_number_as_numpy(v)
        if not isinstance(v, np.ndarray):
            return None
        arrays[in_col] = v
    rows = np.flatnonzero(selection)
    if len(rows) == 0:
        return None
    return _sorted_key_aggs(arrays, group_cols, agg_specs, rows=rows)


def _sorted_key_aggs(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    rows: np.ndarray | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """Grouped aggregation over one sorted NumPy int key, fused and
    parallel per key range (TPC-H lineitem by ``l_orderkey``: q18's sum,
    q21's ``n_unique``).

    Pieces cut at key boundaries are independent. ``n_unique``
    counts distinct values per run in Cython (pairwise within short runs,
    no sort of the column); sum / min / max
    use ``ufunc.reduceat`` at the run starts; count and mean divide by run
    lengths. No row-sized group codes or scatter. Value columns must be
    NumPy ints or NaN-free floats (count / mean / sum on NaN would need
    skip-NaN handling). Returns ``(result, reps)`` like
    ``_coded_grouped_arrays``, or None when the shape does not apply.

    ``rows`` are the ascending positions a filter kept (``SelectedArrays``):
    each piece gathers its own share of the key and value columns, so the
    filtered columns never exist as whole arrays, and ``reps`` are positions
    in the unfiltered columns.
    """
    if len(group_cols) != 1 or not agg_specs:
        return None
    key = input_arrays.get(group_cols[0])
    if not (
        isinstance(key, np.ndarray)
        and key.dtype.kind in "iu"
        and key.dtype != np.dtype("uint64")
    ):
        return None
    n_source = len(key)
    n = n_source if rows is None else len(rows)
    nt = thread_count()
    if n == 0 or n < _PARALLEL_GROUPBY_MIN_ROWS or nt == 1:
        return None
    if rows is None:
        if not _is_sorted(key):
            return None  # (stops at the first step down)
        kmin, kmax = int(key[0]), int(key[-1])
    else:
        kmin, kmax = int(key[rows[0]]), int(key[rows[-1]])
    if kmax < kmin:
        return None
    columns = _sorted_key_columns(input_arrays, agg_specs, n_source, n)
    if columns is None:
        return None
    spans, reduce_cols = columns

    from pandas._libs.lazy_groupby import (
        runs_nunique_i8,
        runs_nunique_rows_i8,
        sorted_run_starts_i8,
        sorted_run_starts_rows_i8,
    )

    # (a gathered key is contiguous)
    key64 = key.dtype == np.int64 and (rows is not None or key.flags.c_contiguous)
    through_rows = (
        rows is not None
        and key.dtype == np.int64
        and key.flags.c_contiguous
        and rows.dtype == np.intp
        and rows.flags.c_contiguous
    )
    cuts = _sorted_key_cuts(key, rows, n, nt)

    def column(name: str, lo: int, hi: int) -> np.ndarray:
        col = input_arrays[name]
        if rows is None:
            return col[lo:hi]
        return np.take(col, rows[lo:hi], mode="clip")

    def run_starts(lo: int, hi: int) -> np.ndarray | None:
        """Where each key run of the piece begins; None if not sorted."""
        if through_rows:
            # the piece's keys and distinct-count values are read through
            # ``rows``: gathering them first wrote two arrays of the
            # piece's length (q21 at SF-10: 600 MB a run, page faults)
            assert rows is not None
            starts = np.empty(hi - lo, dtype=np.int64)
            m = sorted_run_starts_rows_i8(key, rows, lo, hi, starts)
            return None if m < 0 else starts[:m]
        k = column(group_cols[0], lo, hi)
        if key64:
            starts = np.empty(hi - lo, dtype=np.int64)
            m = sorted_run_starts_i8(k, starts)
            return None if m < 0 else starts[:m]
        if not (k[1:] >= k[:-1]).all():
            return None
        return np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))

    def piece_starts(j: int) -> np.ndarray | None:
        lo, hi = cuts[j], cuts[j + 1]
        if rows is None:
            if lo and key[lo - 1] >= key[lo]:
                return None
        elif lo and key[rows[lo - 1]] >= key[rows[lo]]:
            return None
        return run_starts(lo, hi)

    pool = groupby_pool()
    pieces = range(len(cuts) - 1)
    all_starts = [st for st in pool.map(piece_starts, pieces) if st is not None]
    if len(all_starts) != len(pieces):
        return None
    # The runs of every piece are known: each piece writes its group rows,
    # sizes and distinct counts straight into its range of the outputs.
    # (Returning them per piece and copying them together wrote each
    # twice, and the sizes even when no aggregate read them: q21 at SF-10
    # has 15M groups, 64 bytes of fresh memory a group, and page faults
    # to match.)
    offsets: np.ndarray = np.concatenate(
        ([0], np.cumsum([len(st) for st in all_starts]))
    )
    total = int(offsets[-1])
    reps = np.empty(total, dtype=np.int64 if rows is None else rows.dtype)
    merged: dict[Any, np.ndarray] = {
        (c, "nunique"): np.empty(total, dtype=np.int64) for c in spans
    }
    if any(func in ("count", "mean") for _, _, func in agg_specs):
        merged["__size__"] = np.empty(total, dtype=np.int64)

    def piece(j: int) -> dict[tuple[str, str], np.ndarray] | None:
        lo, hi = cuts[j], cuts[j + 1]
        at, end = int(offsets[j]), int(offsets[j + 1])
        starts = all_starts[j]
        if rows is None:
            np.add(starts, lo, out=reps[at:end])
        else:
            np.take(rows[lo:hi], starts, out=reps[at:end], mode="clip")
        if "__size__" in merged and end > at:
            sizes = merged["__size__"][at:end]
            np.subtract(starts[1:], starts[:-1], out=sizes[:-1])
            sizes[-1] = hi - lo - starts[-1]
        starts64 = starts.astype(np.int64, copy=False)
        for c in spans:
            # distinct values per run, pairwise within short runs (Cython)
            counts = merged[(c, "nunique")][at:end]
            source = input_arrays[c]
            if through_rows and source.dtype == np.int64 and source.flags.c_contiguous:
                assert rows is not None
                runs_nunique_rows_i8(source, rows, lo, hi, starts64, counts)
            else:
                vals = np.ascontiguousarray(column(c, lo, hi), dtype=np.int64)
                runs_nunique_i8(vals, starts64, counts)
        res: dict[tuple[str, str], np.ndarray] = {}
        for c, func in reduce_cols:
            reduced = _run_reduction(column(c, lo, hi), func, starts)
            if reduced is None:
                return None
            res[(c, reduced[0])] = reduced[1]
        return res

    parts = [p for p in pool.map(piece, pieces) if p is not None]
    if len(parts) != len(pieces):
        return None
    merged.update(_merge_run_reductions(parts, offsets))
    return _sorted_key_outputs(input_arrays, agg_specs, merged, reduce_cols), reps


_HAVING_OPS = {
    "less": 0,
    "less_equal": 1,
    "greater": 2,
    "greater_equal": 3,
    "equal": 4,
    "not_equal": 5,
}


class _GroupsFiltered(dict[Any, Any]):
    """An aggregate's result whose ``having`` filter is already applied."""


def _sorted_key_having(
    key: ArrayLike,
    vals: ArrayLike,
    rows: np.ndarray | None,
    op: int,
    bound: int,
    with_counts: bool,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """``n_unique`` of ``vals`` per run of the sorted int64 ``key``, for the
    groups whose count passes ``op bound`` only: ``(keys, counts)`` of the
    kept groups in key order (``counts`` None unless ``with_counts``).

    One pass per key range that writes nothing for a dropped group, where
    ``_sorted_key_aggs`` followed by a filter wrote every group's row,
    key and count and then copied the kept ones (TPC-H q21 at SF-10: two
    aggregates of 15M groups that only feed a filter on the count; a
    gigabyte of fresh arrays a run).

    ``rows`` are the ascending positions a filter kept, as in
    ``_sorted_key_aggs``. None when the shape does not apply or the key is
    not sorted."""
    if not (
        isinstance(key, np.ndarray)
        and isinstance(vals, np.ndarray)
        and key.dtype == np.int64
        and vals.dtype == np.int64
        and key.ndim == 1
        and key.shape == vals.shape
        and key.flags.c_contiguous
        and vals.flags.c_contiguous
        and (
            rows is None
            or (
                isinstance(rows, np.ndarray)
                and rows.dtype == np.intp
                and rows.flags.c_contiguous
            )
        )
    ):
        return None
    n = len(key) if rows is None else len(rows)
    nt = thread_count()
    if n == 0 or n < _PARALLEL_GROUPBY_MIN_ROWS or nt == 1:
        return None
    from pandas._libs.lazy_groupby import runs_nunique_keep_i8

    cuts = _sorted_key_cuts(key, rows, n, nt)

    def piece(j: int) -> tuple[np.ndarray, np.ndarray | None] | None:
        lo, hi = cuts[j], cuts[j + 1]
        if rows is None:
            if lo and key[lo - 1] >= key[lo]:
                return None
        elif lo and key[rows[lo - 1]] >= key[rows[lo]]:
            return None
        # room for a group per row; only the pages written are touched
        keys_out = np.empty(hi - lo, dtype=np.int64)
        counts_out = np.empty(hi - lo, dtype=np.int64) if with_counts else None
        m = runs_nunique_keep_i8(
            key, vals, rows, lo, hi, op, bound, keys_out, counts_out
        )
        if m < 0:
            return None
        return keys_out[:m], None if counts_out is None else counts_out[:m]

    pool = groupby_pool()
    parts = [p for p in pool.map(piece, range(len(cuts) - 1)) if p is not None]
    if len(parts) != len(cuts) - 1:
        return None
    offsets: np.ndarray = np.concatenate(([0], np.cumsum([len(p[0]) for p in parts])))
    total = int(offsets[-1])
    keys = np.empty(total, dtype=np.int64)
    counts = np.empty(total, dtype=np.int64) if with_counts else None

    def place(j: int) -> None:
        lo, hi = int(offsets[j]), int(offsets[j + 1])
        part_keys, part_counts = parts[j]
        keys[lo:hi] = part_keys
        if counts is not None and part_counts is not None:
            counts[lo:hi] = part_counts

    if total >= _PARALLEL_GROUPBY_MIN_ROWS and len(parts) > 1:
        list(pool.map(place, range(len(parts))))
    else:
        for j in range(len(parts)):
            place(j)
    return keys, counts


# What acero computes per group for an Arrow value column of a group-by
# whose other columns are NumPy (text among numbers)
_ARROW_BY_CODES = {
    "min": "min",
    "max": "max",
    "n_unique": "count_distinct",
    "nunique": "count_distinct",
    "count_distinct": "count_distinct",
    "mean": "mean",
    "sum": "sum",
}


def _aggregates_in_arrow(v: object, func: str) -> bool:
    """Whether aggregate ``func`` of value column ``v`` is acero's to compute
    on the coded group ids: the min, max or distinct count of Arrow text, or
    the mean (a text length) or sum of an Arrow integer column."""
    if func not in _ARROW_BY_CODES or not isinstance(v, (pa.Array, pa.ChunkedArray)):
        return False
    t = v.type
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return func not in ("mean", "sum")
    # (the sum of an integer column with missing values)
    return func in ("mean", "sum") and pa.types.is_integer(t)


def _coded_beats_acero(
    input_arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> bool:
    """Whether an all-Arrow group-by on a text key goes through the coded
    group-by (parallel text-key codes, counts and means by codes, text
    min / max by row shares) rather than acero's single-threaded hash
    group-by: at ``_PARALLEL_GROUPBY_MIN_ROWS`` rows or more (ClickBench
    q29 as the eager capture writes it: 240 -> ~100 ms). A distinct
    count keeps the hybrid path."""
    if not group_cols or any(f in _CODED_DISTINCT_AGGS for _, _, f in agg_specs):
        return False
    first = input_arrays.get(group_cols[0])
    if not isinstance(first, (pa.Array, pa.ChunkedArray)) or len(first) < (
        _PARALLEL_GROUPBY_MIN_ROWS
    ):
        return False
    return any(
        isinstance(input_arrays.get(c), (pa.Array, pa.ChunkedArray))
        and _is_text(input_arrays[c])
        for c in group_cols
    )


def _is_text(v: pa.Array | pa.ChunkedArray) -> bool:
    return pa.types.is_string(v.type) or pa.types.is_large_string(v.type)


def _arrow_number_as_numpy(v: pa.Array | pa.ChunkedArray) -> np.ndarray | None:
    """An Arrow integer or float column with no missing value as NumPy (a
    view of a single chunk), for the bincount paths; None otherwise."""
    t = v.type
    if v.null_count or not (pa.types.is_integer(t) or pa.types.is_floating(t)):
        return None
    if isinstance(v, pa.ChunkedArray):
        if v.num_chunks == 0:
            return None
        if v.num_chunks > 1:
            return np.concatenate([c.to_numpy() for c in v.chunks])
        v = v.chunk(0)
    return v.to_numpy()


def _arrow_number_for_sum(v: pa.Array | pa.ChunkedArray) -> np.ndarray | None:
    """An Arrow integer column with no missing value, or an Arrow float
    column (a missing value as NaN, which a sum skips and a count or mean
    does not count), as NumPy for a grouped sum or a float's mean. None
    otherwise."""
    t = v.type
    if pa.types.is_integer(t):
        # (with missing values acero sums by the codes: a 0 in place of a
        # missing value would be counted by a count of the same column)
        return _arrow_number_as_numpy(v)
    if pa.types.is_floating(t):
        if not v.null_count:
            return _arrow_number_as_numpy(v)
        if isinstance(v, pa.ChunkedArray):
            return np.concatenate(
                [c.to_numpy(zero_copy_only=False) for c in v.chunks]
                or [np.empty(0, dtype=t.to_pandas_dtype())]
            )
        return v.to_numpy(zero_copy_only=False)
    return None


def _validity_as_float(v: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """0.0 for a row with a value, NaN for a missing one: counted like a
    float column."""
    missing = v.is_null().to_numpy(zero_copy_only=False)
    return np.where(missing, np.nan, 0.0)


def _arrow_by_codes(
    codes: np.ndarray,
    n_groups: int,
    columns: dict[str, pa.Array | pa.ChunkedArray],
    agg_specs: list[AggSpec],
    dropped: bool,
) -> ArrayDict | None:
    """The aggregates ``agg_specs`` of Arrow ``columns`` per group code, in
    code order. ``codes`` are ``0..n_groups-1``, with ``n_groups`` itself for
    a row that is dropped (``dropped``: there are such rows). None when acero
    has no kernel for a column."""
    if not agg_specs:
        return {}
    key = fresh_name("__lazy_grp_code__", set(columns))
    table = pa.table({key: pa.array(codes), **columns})
    wanted = list(dict.fromkeys((c, _ARROW_BY_CODES[f]) for _, c, f in agg_specs))
    try:
        grouped = table.group_by(key, use_threads=arrow_use_threads()).aggregate(
            [
                (c, f, pc.CountOptions(mode="only_valid"))
                if f == "count_distinct"
                else (c, f)
                for c, f in wanted
            ]
        )
    except pa.ArrowNotImplementedError:
        return None
    found = selection_to_numpy(grouped.column(key))
    if dropped:
        keep = found < n_groups
        if not keep.all():
            grouped = grouped.filter(pa.array(keep))
            found = found[keep]
    if len(found) != n_groups:
        return None
    # acero returns the groups in any order: put them in code order
    order = pa.array(np.argsort(found, kind="stable"))
    out: ArrayDict = {}
    for out_name, in_col, func in agg_specs:
        name = f"{in_col}_{_ARROW_BY_CODES[func]}"
        arr = grouped.column(name).take(order)
        if isinstance(arr, pa.ChunkedArray):
            arr = in_one_piece(arr)
        if func in _CODED_DISTINCT_AGGS:
            out[out_name] = selection_to_numpy(arr).astype(np.int64, copy=False)
        elif func == "sum":
            # a group with no value sums to 0, as eager's
            out[out_name] = _arrow_sum_in_eager_type(
                pc.fill_null(arr, 0), columns[in_col].type
            )
        else:
            out[out_name] = arr
    return out


def _keys_beside_values(keys: ArrayDict, values: ArrayDict) -> ArrayDict:
    """``{**keys, **values}`` that leaves late key columns (physical/late.py)
    ungathered: a top-k above keeps a few of the groups, and gathering a long
    text key for every group first was most of its cost."""
    out: dict[str, Any] = {}
    late_columns.raw_update(out, keys)
    late_columns.raw_update(out, values)
    return with_late(out)


def _grouped_at_position(
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
    v: np.ndarray,
    n_groups: int,
    reps: np.ndarray,
    func: str,
) -> np.ndarray:
    """Each group's first or last non-missing value of the NumPy column
    ``v`` (eager ``first`` / ``last`` skip NaN and NaT); missing where a
    group has none. ``reps`` are the groups' first rows."""
    n = len(v)
    present = None
    if v.dtype.kind == "f":
        present = ~np.isnan(v)
    elif v.dtype.kind in "mM":
        present = ~np.isnat(v)
    if present is not None and present.all():
        present = None
    if func == "first" and present is None:
        return v[reps]
    keep = valid if present is None else valid & present
    every = all_valid and present is None
    rows = np.arange(n, dtype=np.int64) if every else np.flatnonzero(keep)
    groups = gid if every else gid[keep]
    position = np.full(n_groups, -1, dtype=np.int64)
    if func == "first":
        position[groups[::-1]] = rows[::-1]  # the last write of a slot wins
    else:
        position[groups] = rows
    found = position >= 0
    out = v[np.where(found, position, 0)] if n else v[:0].repeat(n_groups)
    if not found.all():
        out = out.astype(np.float64) if v.dtype.kind in "iub" else out.copy()
        out[~found] = np.nan if out.dtype.kind == "f" else np.array("NaT", out.dtype)
    return out


def _first_rows_of_ordered_codes(
    gid: np.ndarray, valid: np.ndarray, all_valid: bool, n_groups: int
) -> np.ndarray:
    """Each group's first row, for codes in order of first appearance (-1
    for a dropped row): a scan that stops once every group has shown up
    (Cython), else a reversed scatter over every row."""
    from pandas._libs.lazy_groupby import first_rows_in_order

    reps = np.empty(n_groups, dtype=np.int64)
    if (
        gid.dtype == np.int64
        and gid.flags.c_contiguous
        and first_rows_in_order(gid, reps) == n_groups
    ):
        return reps
    n = len(gid)
    rows = np.arange(n, dtype=np.int64)
    reps = np.full(n_groups, n, dtype=np.int64)
    g_valid = gid if all_valid else gid[valid]
    r_valid = rows if all_valid else rows[valid]
    reps[g_valid[::-1]] = r_valid[::-1]  # first row of each group
    return reps


def _coded_grouped_arrays(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """Grouped sum/count/mean/min/max/nunique for NumPy value columns on
    first-appearance group codes (eager ``groupby(keys, sort=False)``
    semantics: null keys dropped, NaN values skipped). Returns
    ``(result, reps)`` - result value columns are NumPy and keys are left to
    the caller to gather at ``reps`` - or None to fall back to the pandas
    path.

    ``selection`` is a boolean row mask from a deferred filter: unselected rows
    are dropped like null keys, without gathering the selected rows."""
    if not agg_specs or not {f for _, _, f in agg_specs} <= _CODED_AGGS:
        return None
    if selection is None:
        fast = _sorted_key_aggs(input_arrays, group_cols, agg_specs)
        if fast is not None:
            return fast
    values = {}  # columns summed / counted / averaged
    distinct = {}  # columns counted distinct
    extremes = {}  # columns whose min / max is taken
    placed = {}  # columns whose first / last value is taken
    in_arrow: dict[str, pa.Array | pa.ChunkedArray] = {}  # see _arrow_by_codes
    arrow_specs: list[AggSpec] = []
    text_extremes: dict[tuple[str, str], pa.Array | pa.ChunkedArray] = {}
    arrow_typed: dict[str, pa.DataType] = {}  # Arrow columns summed in NumPy
    for spec in agg_specs:
        _, in_col, func = spec
        v = input_arrays.get(in_col)
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            if func in _CODED_MINMAX_AGGS and _is_text(v):
                text_extremes[(in_col, func)] = v
                continue
            plain = (
                _arrow_number_for_sum(v)
                if func == "sum" or (func == "mean" and pa.types.is_floating(v.type))
                else _arrow_number_as_numpy(v)
                if func in ("mean", "count")
                else None
            )
            if plain is not None:
                if func in ("sum", "mean"):
                    # summed in NumPy, handed back in Arrow (the plan's
                    # storage: a NumPy column would turn a later
                    # ``otherwise(None)`` into object)
                    arrow_typed[in_col] = v.type
                v = plain
            elif func == "count":
                # only whether a row has a value counts
                if in_col not in values:
                    values[in_col] = _validity_as_float(v)
                continue
        if _aggregates_in_arrow(v, func):
            in_arrow[in_col] = v
            arrow_specs.append(spec)
            continue
        if not isinstance(v, np.ndarray):
            return None
        if func in _CODED_MINMAX_AGGS:
            if v.dtype.kind not in "iufmM":
                return None
            extremes[in_col] = v
        elif func in _CODED_POSITION_AGGS:
            if v.dtype.kind not in "iubfmM":
                return None
            placed[in_col] = v
        elif func in _CODED_DISTINCT_AGGS:
            if v.dtype.kind not in "iubfOUSMm":
                return None
            distinct[in_col] = v
        else:
            if v.dtype.kind not in "iubf":
                return None
            values[in_col] = v
    n = len(
        next(
            iter(
                {
                    **values,
                    **distinct,
                    **extremes,
                    **placed,
                    **in_arrow,
                    **{c: v for (c, _), v in text_extremes.items()},
                }.values()
            )
        )
    )
    if n == 0:
        return None

    in_place = None
    if selection is not None:
        in_place = _selected_text_key_codes(
            [input_arrays[k] for k in group_cols], selection
        )
        if in_place is None and not _mostly_selected(selection):
            # a sparse mask handed on for text keys that turned out short
            # (``defer_sparse_selection``): coding every row costs more
            # than gathering the kept ones (the caller does)
            return None
    combined: tuple[np.ndarray, int] | None
    if in_place is not None:
        # the kept rows are already numbered; dropped rows are -1
        combined = (in_place[0], in_place[1])
    else:
        combined = _hashed_key_tuple_codes([input_arrays[k] for k in group_cols], n)
    if combined is None:
        code_list, n_list = [], []
        for k in group_cols:
            res = _first_appearance_key_codes(input_arrays[k], len(group_cols) == 1)
            if res is None:
                return None
            code_list.append(res[0])
            n_list.append(res[1])
        combined = _combine_key_codes(code_list, n_list, n)
        if combined is None:
            return None
    gid, n_groups = combined
    known_reps = None
    if in_place is not None:
        known_reps = in_place[2]
    elif selection is not None:
        masked = np.where(selection, gid, -1)
        reordered = (
            _reorder_selected_in_order(gid, masked, n_groups)
            if _is_sorted(gid)
            else _reorder_selected(masked, n_groups)
        )
        if reordered is None:
            # many groups: renumber over the selected rows with the general
            # first-appearance remap (reps follow below)
            gid, n_groups = _first_appearance_remap(masked, n_groups)
        else:
            gid, n_groups, known_reps = reordered
    if n_groups == 0:
        return None
    valid = gid >= 0
    all_valid = bool(valid.all())

    # every row its own group, in row order (a unique key such as an id):
    # each group's aggregate is its one row's value, no counting needed
    one_row_groups = False
    if known_reps is not None:
        reps = known_reps
    elif all_valid and n_groups == n and _is_sorted(gid):
        one_row_groups = True
        reps = np.arange(n, dtype=np.int64)
    elif all_valid and (n_groups == 1 or _is_sorted(gid)):
        # codes in row order (run codes of a sorted key): each group's first
        # row is where its run starts
        reps = np.empty(n_groups, dtype=np.int64)
        reps[0] = 0
        reps[1:] = np.flatnonzero(gid[1:] != gid[:-1]) + 1
    else:
        reps = _first_rows_of_ordered_codes(gid, valid, all_valid, n_groups)

    # Dropped rows (null key / deselected) go to an extra trash bucket
    # (index n_groups) rather than being compressed out of every column.
    trash = n_groups
    g_all = gid if all_valid else np.where(valid, gid, trash)
    # a column that is only counted needs no sum, and a mean is a float
    # anyway: only an integer ``sum`` has to come out exact
    summed = {c for _, c, f in agg_specs if f in ("sum", "mean")}
    exact = {c for _, c, f in agg_specs if f == "sum"}
    if one_row_groups:
        totals = _one_row_totals(values, summed, exact)
    else:
        found = _bincount_totals(values, g_all, trash, n_groups, summed, exact)
        if found is None:
            return None
        totals = found
    counts, sums, wide_sums, float_sums = totals

    nuniques: dict[str, np.ndarray] = {}
    for col, v in distinct.items():
        counted = _grouped_nunique_wide(gid, valid, v, n_groups)
        if counted is None:
            vcodes, n_values = _dense_value_codes(v)
            counted = _grouped_nunique(gid, valid, vcodes, n_values, n_groups)
        if counted is None:
            return None
        nuniques[col] = counted

    minmax: dict[tuple[str, str], np.ndarray] = {}
    for spec in agg_specs:
        _, in_col, func = spec
        if spec in arrow_specs or (in_col, func) in text_extremes:
            continue
        if func in _CODED_MINMAX_AGGS and (in_col, func) not in minmax:
            extreme = _grouped_min_max(gid, extremes[in_col], n_groups, func)
            if extreme is None:
                return None
            minmax[(in_col, func)] = extreme

    at_rows: dict[tuple[str, str], np.ndarray] = {}
    for _, in_col, func in agg_specs:
        if func in _CODED_POSITION_AGGS and (in_col, func) not in at_rows:
            at_rows[(in_col, func)] = _grouped_at_position(
                gid, valid, all_valid, placed[in_col], n_groups, reps, func
            )

    from_arrow = _arrow_by_codes(
        g_all, n_groups, in_arrow, arrow_specs, dropped=not all_valid
    )
    if from_arrow is None:
        return None
    texts = {}
    for (in_col, func), v in text_extremes.items():
        found_text = grouped_text_extremes(v, g_all, n_groups, func == "max")
        if found_text is None:
            return None
        texts[(in_col, func)] = found_text

    out: ArrayDict = {}
    used: set[int] = set()
    for spec in agg_specs:
        out_name, in_col, func = spec
        if spec in arrow_specs:
            out[out_name] = from_arrow[out_name]
            continue
        if (in_col, func) in texts:
            out[out_name] = texts[(in_col, func)]
            continue
        if func in _CODED_MINMAX_AGGS:
            arr = minmax[(in_col, func)]
        elif func in _CODED_POSITION_AGGS:
            arr = at_rows[(in_col, func)]
        elif func in _CODED_DISTINCT_AGGS:
            arr = nuniques[in_col]
        elif func == "count":
            arr = counts[in_col]
        elif func == "sum":
            arr = sums[in_col]
        else:  # mean
            with np.errstate(invalid="ignore", divide="ignore"):
                if in_col in float_sums:
                    arr = float_sums[in_col] / counts[in_col]
                elif in_col in wide_sums:
                    arr = (wide_sums[in_col] / counts[in_col]).astype(
                        sums[in_col].dtype, copy=False
                    )
                else:
                    arr = sums[in_col] / counts[in_col]
        if func in ("sum", "mean") and in_col in arrow_typed:
            out[out_name] = _summed_as_arrow(arr, arrow_typed[in_col], func)
            continue
        # shared buffers (NaN-free counts, a column summed twice) must not
        # become aliased output columns
        if id(arr) in used:
            arr = arr.copy()
        used.add(id(arr))
        out[out_name] = arr
    return out, reps


def _summed_as_arrow(arr: np.ndarray, value_type: pa.DataType, func: str) -> pa.Array:
    """A grouped sum or mean of an Arrow column computed in NumPy, in the
    Arrow type the plan gives it: an integer sum as acero's would be, a
    float column's own float type, a mean as float64 (float32 for float32);
    a mean of a group with no value is missing."""
    if func == "sum" and pa.types.is_integer(value_type):
        return _arrow_sum_in_eager_type(pa.array(arr), value_type)
    target = pa.float32() if pa.types.is_float32(value_type) else pa.float64()
    return pa.array(arr.astype(target.to_pandas_dtype(), copy=False), from_pandas=True)


def _quantiles_together(
    input_arrays: ArrayDict,
    agg_specs: list[AggSpec],
    quantiles: Mapping[str, tuple[float, str]],
) -> dict[str, np.generic]:
    """Several whole-column quantiles of one NumPy number column (a
    ``describe``) in one ``np.nanquantile`` call: one copy without the NaN
    and one partition for every quantile, not one each. The same values as
    the kernel gives one at a time. Output name to value."""
    by_column: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for output_name, col_name, agg_func in agg_specs:
        if agg_func != "quantile" or output_name not in quantiles:
            continue
        arr = input_arrays.get(col_name)
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype.kind not in "iuf"
            or not len(arr)
        ):
            continue
        q, interpolation = quantiles[output_name]
        by_column.setdefault((col_name, interpolation), []).append((output_name, q))
    jobs = [(key, wanted) for key, wanted in by_column.items() if len(wanted) > 1]

    def run(job: tuple[tuple[str, str], list[tuple[str, float]]]) -> np.ndarray:
        (col_name, interpolation), wanted = job
        return np.nanquantile(
            input_arrays[col_name],
            [q for _, q in wanted],
            method=interpolation,  # type: ignore[call-overload]
        )

    if (
        len(jobs) > 1
        and len(input_arrays[jobs[0][0][0]]) >= _GLOBAL_AGGREGATES_PARALLEL_ROWS
        and thread_count() > 1
        and not on_engine_thread()
    ):
        # the columns side by side (np.partition holds no lock)
        results = list(groupby_pool().map(run, jobs))
    else:
        results = [run(job) for job in jobs]
    out: dict[str, np.generic] = {}
    for (_, wanted), found in zip(jobs, results, strict=True):
        for (output_name, _), value in zip(wanted, found, strict=True):
            out[output_name] = value
    return out


def relevant_storage(storages: set[str]) -> str:
    """Summarize the storage of a groupby's keys and value columns.

    Returns ``"arrow"`` or ``"numpy"`` when every relevant column shares that
    format, ``"mixed"`` otherwise (``"numpy"`` when there are none). Storage
    decides the path: Arrow inputs aggregate in Arrow (acero), NumPy values
    through the coded group-by, anything else through eager pandas. No column
    is converted.
    """
    if not storages:
        return "numpy"
    if len(storages) > 1:
        return "mixed"
    return next(iter(storages))


def _with_arguments(func: str, arguments: dict[str, int]) -> Callable[..., Any]:
    """A pandas aggregation by name, called with keyword arguments."""

    def aggregate(values: pd.Series) -> float:
        return getattr(values, func)(**arguments)

    aggregate.__name__ = func
    return aggregate


# Aggregations the pandas groupby path runs, as pandas names.
_PANDAS_AGG_NAMES = {
    "sum": "sum",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "count": "count",
    "first": "first",
    "last": "last",
    "std": "std",
    "var": "var",
    "median": "median",
    "prod": "prod",
    "product": "prod",
    "any": "any",
    "all": "all",
    "nunique": "nunique",
    "n_unique": "nunique",
    "count_distinct": "nunique",
}


# Hidden streaming-aggregation column: each group's first input position.
_FIRST_ROW = "__first_row__"


def _first_row_name(
    columns: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> str:
    """A name for the first-input-row helper column that no input column,
    key or aggregate output has (``__first_row__`` is a label a user may
    use too)."""
    return fresh_name(
        _FIRST_ROW, {*columns, *group_cols, *(out for out, _, _ in agg_specs)}
    )


def _rebatch_fixed(batches: Any, block_rows: int = 2_000_000) -> Iterator[Any]:
    """Re-slice a batch stream into EXACT fixed-size blocks.

    Parquet scanner batch boundaries vary run to run (readahead-dependent),
    so per-batch partial float sums were nondeterministic — measured at
    SF-300: 1.8M of 3M group sums differed between two identical runs,
    which broke TPC-H q15's ``total_revenue == max`` equality when its
    shared subquery was computed twice. Fixed block boundaries make the
    summation order a pure function of the row stream.
    """
    buf: list[Any] = []
    rows = 0

    def emit(n: int) -> ArrayDict:
        nonlocal buf, rows
        names = buf[0].keys()
        merged = {}
        for name in names:
            parts = [b[name] for b in buf]
            if isinstance(parts[0], (pa.Array, pa.ChunkedArray)):
                chunks: list[pa.Array] = []
                for p in parts:
                    chunks.extend(p.chunks if isinstance(p, pa.ChunkedArray) else [p])
                merged[name] = pa.chunked_array(chunks)
            else:
                merged[name] = np.concatenate(parts) if len(parts) > 1 else parts[0]
        out = {
            k: v.slice(0, n) if hasattr(v, "slice") else v[:n]
            for k, v in merged.items()
        }
        rest = {
            k: v.slice(n) if hasattr(v, "slice") else v[n:] for k, v in merged.items()
        }
        buf = [rest] if rows - n > 0 else []
        rows = rows - n
        return out

    for b in batches:
        if not b:
            continue
        n = len(next(iter(b.values())))
        if n == 0:
            continue
        buf.append(b)
        rows += n
        while rows >= block_rows:
            yield emit(block_rows)
    if rows:
        yield emit(rows)


@dataclass
class PhysicalHashAggregate(PhysicalPlan):
    """
    Hash-based aggregation.

    Uses hash table for grouping - good for high cardinality.
    Uses kernel dispatch for efficient aggregation on Arrow or NumPy arrays.

    Arrow GroupBy Optimization
    --------------------------
    When input data is Arrow-backed (e.g., from Parquet scan), this operator
    uses PyArrow's native group_by() function which provides:

    - Zero-copy aggregation on Arrow tables
    - Multi-threaded execution for most aggregations
    - Efficient memory usage through Arrow's columnar format
    - Hardware-optimized SIMD operations in Arrow's C++ backend

    The Arrow path is automatically selected when:
    1. Input arrays are PyArrow arrays (from Parquet scan or Arrow-backed DataFrame)
    2. All aggregation functions are supported by PyArrow

    Supported Arrow aggregations: sum, mean, min, max, count, first, last,
    std, var, any, all, count_distinct/nunique, prod
    """

    input: PhysicalPlan
    group_by: tuple[Expr, ...]
    agg_exprs: tuple[Expr, ...]
    schema: Schema
    # Group keys determined by another key (a source primary key and what
    # joins carry along with it, found by the planner): grouping uses the
    # other keys and these are gathered at each group's first row, once the
    # ``fd_guards`` (source frame, column) pairs check out as unique.
    dependent_keys: tuple[str, ...] = ()
    # Keep the group keys as columns even when the index is preserved:
    # something above reads them (pandas/lazy/index_keys.py)
    keys_as_columns: bool = False
    fd_guards: tuple[Any, ...] = ()
    # The join chain below leaves the dependent keys ungathered (see
    # PhysicalJoinChain.deferred); they arrive via the context.
    deferred_keys: bool = False
    # (group key, chain column) pairs the join chain below may hand over as
    # int codes (PhysicalJoinChain.coded); a key whose dictionary is in the
    # context after the input ran is decoded in the result.
    coded_keys: tuple[tuple[str, str], ...] = ()
    # A filter on the aggregates' outputs that sat right above (moved here
    # by the planner): the result holds the groups that pass it. A path
    # that can skip the other groups as it goes does so
    # (``_sorted_key_having``); every other path filters its result.
    having: Expr | None = None
    # With ``having``: nothing above reads the aggregates' outputs (set by
    # the planner, which then lists only the keys in ``schema``), so the
    # result has the group keys only.
    keys_only: bool = False

    def _relevant_columns(
        self, group_cols: list[str], agg_specs: list[AggSpec]
    ) -> list[str]:
        return list(dict.fromkeys(list(group_cols) + [c for _, c, _ in agg_specs]))

    def _schema_storage(self, group_cols: list[str], agg_specs: list[AggSpec]) -> str:
        """Storage of the relevant columns, from the input schema."""
        schema = self.input.output_schema
        if schema is None:
            return "mixed"
        names = [
            c for c in self._relevant_columns(group_cols, agg_specs) if c in schema
        ]
        return relevant_storage({schema[c].storage_backend for c in names})

    def execute(self, context: ExecutionContext) -> ArrayDict:
        result = self._execute(context)
        if self.having is not None:
            result = self._apply_having(result, context)
        if self.coded_keys:
            dictionaries = {
                key: context.key_dictionaries.pop(src)
                for key, src in self.coded_keys
                if src in context.key_dictionaries
            }
            if dictionaries:
                result = decode_group_keys(result, dictionaries)
        return result

    def _apply_having(self, result: ArrayDict, context: ExecutionContext) -> ArrayDict:
        """Keep the groups that pass ``having`` (unless the path that made
        ``result`` already did) and drop the aggregates' outputs when only
        the keys are read."""
        if not isinstance(result, _GroupsFiltered):
            # the filter that sat above, run as it would have been
            from pandas.lazy.physical.fused import (
                FusedOperation,
                PhysicalFusedPipeline,
            )

            assert self.having is not None
            result = PhysicalFusedPipeline(
                input=PrecomputedInput(result, schema=self.schema),
                operations=(FusedOperation("filter", predicate=self.having),),
                schema=self.schema,
            ).execute(context)
        if self.keys_only:
            outputs = {extract_output_name(e) for e in self.agg_exprs}
            result = {k: v for k, v in result.items() if k not in outputs}
        return result

    def _having_test(self, agg_specs: list[AggSpec]) -> tuple[int, int] | None:
        """``(op, bound)`` when ``having`` compares the one ``n_unique``
        aggregate with an integer (the shape ``_sorted_key_having`` runs)."""
        if self.having is None or len(agg_specs) != 1 or len(self.agg_exprs) != 1:
            return None
        out_name, _, func = agg_specs[0]
        ir = self.having._ir
        if not (
            func in _CODED_DISTINCT_AGGS
            and isinstance(ir, Call)
            and ir.function in _HAVING_OPS
            and not ir.kwargs
            and len(ir.args) == 2
            and isinstance(ir.args[0], FieldRef)
            and ir.args[0].name == out_name
            and isinstance(ir.args[1], Literal)
            and type(ir.args[1].value) is int
            and abs(ir.args[1].value) < 2**62
        ):
            return None
        return _HAVING_OPS[ir.function], ir.args[1].value

    def _try_sorted_having(
        self,
        arrays: LateColumns | SelectedArrays | ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        rows: np.ndarray | None,
        context: ExecutionContext,
    ) -> ArrayDict | None:
        """The result through ``_sorted_key_having``, or None."""
        test = self._having_test(agg_specs)
        if test is None or len(group_cols) != 1:
            return None
        out_name, in_col, _ = agg_specs[0]
        got = _sorted_key_having(
            arrays.get(group_cols[0]),
            arrays.get(in_col),
            rows,
            test[0],
            test[1],
            with_counts=not self.keys_only,
        )
        if got is None:
            return None
        keys, counts = got
        result: ArrayDict = {group_cols[0]: keys}
        if counts is not None:
            result[out_name] = counts
        return _GroupsFiltered(self._place_group_keys(result, group_cols, context))

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        # Extract group-by column names and aggregation specs early
        # (needed to decide if streaming is beneficial)
        group_cols = [extract_output_name(e) for e in self.group_by]

        # Build aggregation list: (output_name, input_col, agg_func)
        agg_specs: list[AggSpec] = []
        for expr in self.agg_exprs:
            output_name = extract_output_name(expr)
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, Call) and ir.is_aggregate:
                if ir.args and isinstance(ir.args[0], FieldRef):
                    col_name = ir.args[0].name
                    agg_func = ir.function
                    agg_specs.append((output_name, col_name, agg_func))

        # Try streaming aggregation for memory-efficient processing of large inputs
        # (e.g., Concat nodes that scan multiple files).
        #
        # Streaming is only possible for "mergeable" aggregations where partial
        # results can be combined algebraically:
        # - sum: sum of partial sums
        # - count: sum of partial counts
        # - min/max: min/max of partial min/max
        # - mean: sum of sums / sum of counts
        # - first/last: first of firsts / last of lasts (requires ordering)
        #
        # Non-mergeable aggregations (nunique, std, var) require full materialization
        # because there's no algebraic way to merge partial results without
        # maintaining per-group state that can grow unbounded.
        #
        # Trade-off: Streaming uses less peak memory but has ~2x merge overhead.
        # For data that fits in RAM, non-streaming is faster.
        # For data exceeding RAM, streaming prevents OOM errors.
        # Streaming partials aggregate in Arrow, so they are only an option
        # when every relevant column is Arrow-stored.
        if (
            not self.deferred_keys
            and not self.coded_keys
            and self.input.supports_streaming
            and group_cols
            and self._can_stream_aggregation(agg_specs)
            and self._schema_storage(group_cols, agg_specs) == "arrow"
        ):
            return self._execute_streaming_aggregation(group_cols, agg_specs, context)

        input_arrays = self.input.execute(context)

        if isinstance(input_arrays, SelectedArrays):
            # a shared filter's columns in place plus its kept rows
            grouped = self._execute_selected(
                input_arrays, group_cols, agg_specs, context
            )
            if grouped is not None:
                return grouped
            input_arrays = input_arrays.materialize()
        deferred = {}
        if self.deferred_keys:
            deferred = {
                d: context.deferred_columns.pop(d)
                for d in self.dependent_keys
                if d in context.deferred_columns and d not in input_arrays
            }
        selection = None
        if SELECTION_COL in input_arrays:
            # a deferred filter (PhysicalFusedPipeline.defer_selection)
            selection = input_arrays[SELECTION_COL]
            # the filter kept every column in place; only these are read
            keep = set(self._relevant_columns(group_cols, agg_specs))
            input_arrays = {
                k: v
                for k, v in input_arrays.items()
                if k in keep or (is_index_col(k) and k != SELECTION_COL)
            }
            if not group_cols:
                counted = _selected_counts(input_arrays, agg_specs, selection)
                if counted is not None:
                    return counted
            if not group_cols or selection.all():
                input_arrays = _apply_selection(input_arrays, selection)
                selection = None

        if any(isinstance(dict.get(input_arrays, k), BlankedText) for k in group_cols):
            grouped = self._group_blanked(
                input_arrays, group_cols, agg_specs, selection, context
            )
            if grouped is not None:
                return grouped
            # built after all, for every row
            input_arrays = {
                k: v.gather() if isinstance(v, BlankedText) else v
                for k, v in dict.items(input_arrays)
            }

        # Storage decides: the relevant columns' own format picks the path.
        present = [
            c
            for c in self._relevant_columns(group_cols, agg_specs)
            if c in input_arrays
        ]
        backend = relevant_storage(
            {get_array_backend(input_arrays[c]) for c in present}
        )

        if not group_cols:
            # Global aggregation - no grouping keys
            return self._execute_global_aggregation(input_arrays, agg_specs)

        if self.dependent_keys and not context.preserve_index:
            reduced = self._execute_dependent_keys(
                input_arrays, group_cols, agg_specs, selection, deferred
            )
            if reduced is not None:
                return reduced
        if deferred:
            # regular path: gather the deferred keys for every row after all

            for d, (arr, idx) in deferred.items():
                input_arrays[d] = (
                    arr if idx is None else take_all_columns({d: arr}, idx)[d]
                )

        # Grouped aggregation - prefer Arrow table-based groupby for efficiency
        return self._execute_grouped_aggregation(
            input_arrays, group_cols, agg_specs, backend, context, selection
        )

    def _group_blanked(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        selection: np.ndarray | None,
        context: ExecutionContext,
    ) -> ArrayDict | None:
        """Group by keys some of which are ``BlankedText`` without building
        them: the coded group-by hashes the kept rows where they lie, and
        the keys are taken at each group's first row unbuilt (a top-k above
        builds the few groups it keeps). None when that does not apply."""
        if (
            selection is None
            or self.dependent_keys
            or self.deferred_keys
            or self.coded_keys
            or self._agg_arguments()
            or self._quantiles()
        ):
            return None
        coded = _coded_grouped_arrays(
            input_arrays, group_cols, agg_specs, selection=selection
        )
        if coded is None:
            return None
        values, reps = coded
        keys = take_all_columns(
            {k: dict.get(input_arrays, k) for k in group_cols}, reps
        )
        return self._place_group_keys(
            _keys_beside_values(keys, values), group_cols, context
        )

    def takes_selection(self) -> bool:
        """Whether a shared filter may hand this aggregate its kept rows
        (``SelectedArrays``) in place of gathered columns. Anything
        ``_execute_selected`` then declines is gathered here."""
        return bool(
            len(self.group_by) == 1 and not self.deferred_keys and not self.coded_keys
        )

    def _execute_selected(
        self,
        selected: SelectedArrays,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> Any:
        """Group the rows a shared filter kept without gathering the
        columns first: one sorted int key (``_sorted_key_aggs``). None when
        that shape does not apply."""
        if (
            len(group_cols) != 1
            or self.deferred_keys
            or (self.dependent_keys and not context.preserve_index)
        ):
            return None
        relevant = self._relevant_columns(group_cols, agg_specs)
        if not all(isinstance(selected.get(c), np.ndarray) for c in relevant):
            return None
        rows = selected.rows
        kept = self._try_sorted_having(selected, group_cols, agg_specs, rows, context)
        if kept is not None:
            return kept
        fast = _sorted_key_aggs(selected, group_cols, agg_specs, rows=rows)
        if fast is None:
            return None
        values, reps = fast

        keys = {group_cols[0]: parallel_index(selected[group_cols[0]], reps)}
        return self._place_group_keys({**keys, **values}, group_cols, context)

    def _execute_dependent_keys(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        selection: Any,
        deferred: dict[str, tuple[ArrayLike, np.ndarray]],
    ) -> LateColumns | ArrayDict | None:
        """Group by the determining keys only; gather the dependent keys at
        each group's first row. None (regular path) when a guard fails or
        the coded path does not apply. ``deferred`` keys come as (base
        array, row indices) from the join chain and are gathered at the
        first rows only."""
        if not all(_source_key_unique(df, c) for df, c in self.fd_guards):
            return None
        deps = set(self.dependent_keys)
        reduced = [c for c in group_cols if c not in deps]
        if not reduced or any(
            c not in input_arrays and c not in deferred for c in group_cols
        ):
            return None
        coded = _coded_grouped_arrays(input_arrays, reduced, agg_specs, selection)
        if coded is None:
            return None
        values, reps = coded

        keys = take_all_columns(
            {k: input_arrays[k] for k in group_cols if k not in deferred}, reps
        )
        # one parallel gather per chain base (columns sharing an index)
        by_base: dict[int, tuple[Any, ...]] = {}
        for d, (arr, idx) in deferred.items():
            entry = by_base.setdefault(id(idx), (idx, {}))
            entry[1][d] = arr

        put_off = set()
        for idx, cols in by_base.values():
            rows = reps if idx is None else idx[reps]
            if len(rows) >= late_columns._LATE_MIN_ROWS:
                # a string key with no missing value needs no check below:
                # its gather waits for a reader (q10 keeps 20 of 38K groups)
                for d in [d for d, a in cols.items() if late_source(a)]:
                    if cols[d].null_count == 0:
                        keys[d] = LateColumn(cols.pop(d), rows)
                        put_off.add(d)
            if cols:
                keys.update(take_all_columns(cols, rows))
        # eager drops a group whose key tuple has a missing value; a
        # dependent key is constant per group, so its first row decides
        import pandas as pd

        keep = None
        for c in self.dependent_keys:
            if c in put_off:
                continue
            arr = keys[c]
            miss = None
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                if pa.types.is_floating(arr.type):
                    return None  # Arrow NaN is a value, unlike pandas'
                if arr.null_count:
                    miss = selection_to_numpy(pc.is_null(arr))
            else:
                m = np.asarray(pd.isna(arr))
                if m.any():
                    miss = m
            if miss is not None:
                keep = ~miss if keep is None else keep & ~miss
        out = with_late({**keys, **values})
        if keep is not None:
            idx = np.flatnonzero(keep)
            out = take_all_columns(out, idx)
        raw = dict.__getitem__  # late keys stay late
        return with_late(
            {
                **{k: raw(out, k) for k in group_cols},
                **{k: raw(out, k) for k in values},
            }
        )

    def _execute_global_aggregation(
        self,
        input_arrays: ArrayDict,
        agg_specs: list[AggSpec],
    ) -> ArrayDict:
        """Execute aggregation without grouping (global aggregates)."""

        result: ArrayDict = {}
        arguments = self._agg_arguments()
        quantiles = self._quantiles()
        together = _quantiles_together(input_arrays, agg_specs, quantiles)

        def one(spec: AggSpec) -> ArrayLike:
            output_name, col_name, agg_func = spec
            if output_name in together:
                return np.array([together[output_name]])
            arr = input_arrays[col_name]
            given: dict[str, Any] = dict(arguments.get(output_name, {}))
            if output_name in quantiles:
                q, interpolation = quantiles[output_name]
                given = {**given, "q": q, "interpolation": interpolation}
            # Backend must follow the column's actual array, not a single
            # frame-wide choice: a mixed frame (NumPy numerics + Arrow strings)
            # would otherwise route a NumPy column to an Arrow kernel (whose
            # NaN-skip helper expects ``arr.type``).
            arr_backend = get_array_backend(arr)

            if (
                agg_func in _CODED_DISTINCT_AGGS
                and isinstance(arr, (pa.Array, pa.ChunkedArray))
                and _is_text(arr)
                and len(arr) >= _TEXT_DISTINCT_MIN_ROWS
            ):
                # the group-by's text key codes (parallel hashing) count the
                # distinct values; Arrow's count_distinct of a nearly unique
                # column is slow (300K dates as text: 73 ms, these 12)
                coded = _first_appearance_key_codes(arr, False)
                if coded is not None:
                    return self._one_arrow_row(output_name, coded[1])
            kernel_name = agg_func  # e.g., "sum", "mean", "min", "max"
            if arr_backend == "numpy" and not given:
                sliced = sliced_reduce(kernel_name, arr)
                if sliced is not None:
                    return np.array([sliced])
            try:
                value = dispatch_kernel(kernel_name, arr_backend, arr, **given)
                # Scalar results - wrap in single-element array
                if isinstance(value, (pa.Scalar,)):
                    value = value.as_py()
                if arr_backend == "arrow":
                    return self._one_arrow_row(output_name, value)
                return np.array([value])
            except NotImplementedError:
                # No kernel for this storage: eager pandas reduces the column.
                import pandas as pd

                record_fallback(agg_func, f"no {arr_backend} kernel")
                ser = pd.Series(array_to_pandas(arr), copy=False)
                value = ser.agg(_PANDAS_AGG_NAMES.get(agg_func, agg_func), **given)
                return extract_array(pd.Series([value]))

        n_rows = len(next(iter(input_arrays.values()), ()))
        if (
            len(agg_specs) > 1
            and n_rows >= _GLOBAL_AGGREGATES_PARALLEL_ROWS
            and thread_count() > 1
            and not on_engine_thread()
        ):
            # the columns side by side (a frame's n_unique of 8 columns:
            # Arrow's count_distinct and pandas' unique each on one core)
            values = list(groupby_pool().map(one, agg_specs))
        else:
            values = [one(spec) for spec in agg_specs]
        for spec, value in zip(agg_specs, values, strict=True):
            result[spec[0]] = value
        return result

    def _one_arrow_row(self, output_name: str, value: object) -> pa.Array:
        """A whole-column aggregate of an Arrow column as one row, in the
        planned Arrow type where the plan has one (a missing result alone
        would be Arrow's untyped null)."""
        planned = self.schema.fields.get(output_name)
        if planned is not None and planned.arrow_type is not None:
            try:
                return pa.array([value], type=planned.arrow_type)
            except (TypeError, ValueError, OverflowError, pa.ArrowInvalid):
                pass
        return pa.array([value])

    def _execute_grouped_aggregation(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        backend: str,
        context: ExecutionContext,
        selection: np.ndarray | None = None,
    ) -> ArrayDict:
        """
        Execute grouped aggregation using kernel dispatch.

        ``selection`` is a deferred filter's row mask. The coded group-by
        drops unselected rows itself; every other path gathers the selected
        rows first.

        When data is Arrow-backed, uses PyArrow's native Table.group_by()
        for both single-key and multi-key groupby. This provides:
        - Zero-copy aggregation (no conversion overhead)
        - Multi-threaded execution
        - Efficient SIMD operations from Arrow's C++ backend

        When preserve_index is enabled in context, group keys are stored
        as index columns (using __index__ naming convention) rather than
        as regular data columns, mimicking pandas groupby behavior.
        """

        if self._agg_arguments() or self._quantiles():
            # an argument the kernels do not take (``std(ddof=0)``): pandas
            # groups, with the argument
            if selection is not None:
                input_arrays = _apply_selection(input_arrays, selection)
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )
        if selection is not None:
            if backend != "arrow":
                fast = _sorted_key_aggs_selected(
                    input_arrays, group_cols, agg_specs, selection
                )
                if fast is not None:
                    values, reps = fast
                    keys = {
                        group_cols[0]: parallel_index(input_arrays[group_cols[0]], reps)
                    }
                    return self._place_group_keys(
                        {**keys, **values}, group_cols, context
                    )
            if backend == "numpy":
                da = _direct_address_grouped_arrays(
                    input_arrays, group_cols, agg_specs, selection=selection
                )
                if da is not None:
                    return self._place_group_keys(da, group_cols, context)
            coded = None
            if backend != "arrow" or _coded_beats_acero(
                input_arrays, group_cols, agg_specs
            ):
                coded = _coded_grouped_arrays(
                    input_arrays, group_cols, agg_specs, selection=selection
                )
            if coded is not None:
                values, reps = coded

                keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
                return self._place_group_keys(
                    _keys_beside_values(keys, values), group_cols, context
                )
            input_arrays = _apply_selection(input_arrays, selection)

        if backend == "arrow" and _coded_beats_acero(
            input_arrays, group_cols, agg_specs
        ):
            coded = _coded_grouped_arrays(input_arrays, group_cols, agg_specs)
            if coded is not None:
                values, reps = coded
                keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
                return self._place_group_keys(
                    _keys_beside_values(keys, values), group_cols, context
                )
        if backend == "arrow":
            if self._can_use_arrow_groupby(agg_specs):
                # count-distinct: acero's hash_count_distinct is slow; the
                # hybrid path factorizes in Arrow and counts by codes.
                try:
                    if any(spec[2] in _CODED_DISTINCT_AGGS for spec in agg_specs):
                        return self._execute_hybrid_groupby(
                            input_arrays, group_cols, agg_specs, context
                        )
                    return self._execute_arrow_table_groupby(
                        input_arrays, group_cols, agg_specs, context
                    )
                except pa.ArrowNotImplementedError:
                    # no acero kernel for this column type (the sum of a
                    # duration, any() of an integer): pandas groups it
                    pass
            # An aggregation acero lacks (e.g. median): pandas groups the
            # Arrow columns itself.
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )

        if backend == "numpy":
            # one sorted int key: fused, parallel per key range
            kept = self._try_sorted_having(
                input_arrays, group_cols, agg_specs, None, context
            )
            if kept is not None:
                return kept
            fast = _sorted_key_aggs(input_arrays, group_cols, agg_specs)
            if fast is not None:
                values, reps = fast

                keys = {
                    group_cols[0]: parallel_index(input_arrays[group_cols[0]], reps)
                }
                return self._place_group_keys({**keys, **values}, group_cols, context)

        if backend == "numpy":
            # Dense single-int-key sum/count/mean over high-card groups:
            # np.bincount on the NumPy columns, NumPy out (lazy_dev/docs/Q18_DECOMP.md).
            da = _direct_address_grouped_arrays(input_arrays, group_cols, agg_specs)
            if da is not None:
                return self._place_group_keys(da, group_cols, context)

        coded = _coded_grouped_arrays(input_arrays, group_cols, agg_specs)
        if coded is not None:
            values, reps = coded

            keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
            return self._place_group_keys(
                _keys_beside_values(keys, values), group_cols, context
            )

        # NumPy or mixed storage: pandas' Cython groupby over a zero-copy
        # frame of the relevant columns (each stays in its own format).
        return self._execute_pandas_groupby(
            input_arrays, group_cols, agg_specs, context
        )

    def _keys_to_index(self, context: ExecutionContext) -> bool:
        """Whether the group keys become the index: when the index is
        preserved, unless something above reads them as columns
        (``keys_as_columns``, see pandas/lazy/index_keys.py)."""
        return context.preserve_index and not self.keys_as_columns

    def _place_group_keys(
        self, result: ArrayDict, group_cols: list[str], context: ExecutionContext
    ) -> ArrayDict:
        """Move group-key columns to index slots when preserve_index is on."""
        if not self._keys_to_index(context):
            return result
        is_multi = len(group_cols) > 1
        out: ArrayDict = {}
        for i, col in enumerate(group_cols):
            out[index_col_name(i) if is_multi else INDEX_COL_NAME] = result[col]
        context.index_names = list(group_cols)
        context.index_is_multi = is_multi
        for name, arr in result.items():
            if name not in group_cols:
                out[name] = arr
        return out

    def _agg_arguments(self) -> dict[str, dict[str, int]]:
        """Per output, the arguments of its aggregate that differ from the
        defaults the kernels compute with (``ddof`` other than 1)."""
        found: dict[str, dict[str, int]] = {}
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if not (isinstance(ir, Call) and ir.is_aggregate):
                continue
            ddof = ir.kwargs.get("ddof", 1) if ir.kwargs else 1
            if ir.function in ("std", "var") and ddof != 1:
                found[extract_output_name(expr)] = {"ddof": ddof}
        return found

    def _quantiles(self) -> dict[str, tuple[float, QuantileInterpolation]]:
        """Per quantile output, its ``(q, interpolation)``."""
        found = {}
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, Call) and ir.function == "quantile":
                found[extract_output_name(expr)] = quantile_arguments(ir)
        return found

    def _execute_pandas_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Grouped aggregation through pandas' groupby (eager semantics).

        The relevant columns are wrapped zero-copy: NumPy columns aggregate in
        pandas' Cython kernels, Arrow keys factorize in Arrow, Arrow values
        aggregate through ``ArrowExtensionArray``'s own groupby. Group order is
        first appearance and null keys are dropped, as ``df.groupby(keys,
        sort=False)`` does.
        """
        import pandas as pd

        needed = self._relevant_columns(group_cols, agg_specs)
        storage = relevant_storage(
            {
                "arrow"
                if isinstance(input_arrays[c], (pa.Array, pa.ChunkedArray))
                else "numpy"
                for c in needed
            }
        )
        aggs = ",".join(sorted({f for _, _, f in agg_specs}))
        if needed and len(input_arrays[needed[0]]):
            # (no rows: pandas only shapes the empty result in the planned
            # types, so a partition or filter that leaves nothing does not
            # count as a fallback, and strict mode does not depend on it)
            record_fallback(
                "groupby",
                f"no {storage} group-by kernel for {aggs}",
                "coercion" if storage == "mixed" else "coverage",
            )
        fields = self.input.output_schema.fields
        df = pd.DataFrame(
            {c: array_to_pandas(input_arrays[c], fields.get(c)) for c in needed},
            copy=False,
        )
        named: NamedAggregates = {}
        quantiles: Quantiles = {}
        for output_name, col_name, agg_func in agg_specs:
            if agg_func == "quantile":
                quantiles[output_name] = (
                    col_name,
                    *self._quantiles()[output_name],
                )
                continue
            func = _PANDAS_AGG_NAMES.get(agg_func)
            if func is None:
                raise NotImplementedError(
                    f"groupby aggregation not supported: {agg_func}"
                )
            arguments = self._agg_arguments().get(output_name)
            if arguments:
                named[output_name] = (col_name, _with_arguments(func, arguments))
            else:
                named[output_name] = (col_name, func)
        planned = {
            name: field.to_pandas_dtype() for name, field in self.schema.fields.items()
        }
        grouped = grouped_in_pandas(df, group_cols, named, quantiles, planned)

        result: ArrayDict = {}
        index = grouped.index
        for i, col in enumerate(group_cols):
            level = index.get_level_values(i) if len(group_cols) > 1 else index
            result[col] = extract_array(level)
        for output_name, _, _ in agg_specs:
            values = extract_array(grouped[output_name])
            wanted = self.schema[output_name].arrow_type
            if (
                wanted is not None
                and isinstance(values, (pa.Array, pa.ChunkedArray))
                and pa.types.is_null(values.type)
            ):
                values = values.cast(wanted)  # every group is missing
            result[output_name] = values
        return self._place_group_keys(result, group_cols, context)

    def _can_use_arrow_groupby(self, agg_specs: list[AggSpec]) -> bool:
        """Check if all aggregations are supported by Arrow's group_by."""
        # PyArrow's hash aggregation supports these functions
        arrow_supported_aggs = {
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
            "count_distinct",
            "nunique",
            "n_unique",
            "prod",
        }
        return all(agg_func in arrow_supported_aggs for _, _, agg_func in agg_specs)

    @staticmethod
    def _string_key_bytes(input_arrays: ArrayDict, group_cols: list[str]) -> int:
        """Total bytes of string-typed group-key columns, any container."""
        total = 0
        for c in group_cols:
            arr = input_arrays.get(c)
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                if (
                    pa.types.is_string(arr.type)
                    or pa.types.is_binary(arr.type)
                    or pa.types.is_large_string(arr.type)
                ):
                    total += arr.nbytes
            else:
                dt = str(getattr(arr, "dtype", "")).lower()
                if "string" in dt or "object" in dt or "binary" in dt:
                    total += int(getattr(arr, "nbytes", 0))
        return total

    def _grouped_arrow_table(
        self, table: pa.Table, group_cols: list[str], agg_specs: list[AggSpec]
    ) -> pa.Table:
        """Run the Arrow group_by, parallel-partitioned when it pays off.

        Returns the result ``pa.Table`` (group keys + aggregate columns), with
        identical schema to the single ``group_by`` kernel either way. Falls
        back to the single kernel on small inputs, non-packable keys, count-
        distinct (Arrow's is slow; handled by the hybrid path), or any error.
        """

        def single() -> pa.Table:
            return dispatch_kernel("group_by", "arrow", table, group_cols, agg_specs)

        n_rows = table.num_rows
        _nuniq = {"nunique", "n_unique", "count_distinct"}
        if (
            not _PARALLEL_GROUPBY
            or n_rows < _PARALLEL_GROUPBY_MIN_ROWS
            or any(f in _nuniq for _, _, f in agg_specs)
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
        if key_arrays is None:
            return single()

        # Cardinality gate FIRST, on a cheap strided sample — before building the
        # full combined key. Parallel partitioning only pays with many groups;
        # for few groups Arrow's single group_by is already fast and the full
        # comb + partition would be pure overhead (the q1 low-card case).
        n = len(key_arrays[0])
        if n == 0:
            return single()
        step = max(1, n // 8192)
        samp = _combine_partition_keys([a[::step] for a in key_arrays])
        if len(np.unique(samp)) / len(samp) < _PARALLEL_GROUPBY_MIN_RATIO:
            return single()

        try:
            from pandas._libs.lazy_groupby import partition_by_key

            comb = _combine_partition_keys(key_arrays)

            # Narrow to just the columns group_by touches before the per-bucket
            # take — otherwise wide (post-join) inputs pay to copy every payload
            # column into each of the T buckets (the q17/q18 regression).
            needed = list(dict.fromkeys(group_cols + [c for _, c, _ in agg_specs]))
            if len(needed) < table.num_columns:
                table = table.select(needed)

            t_buckets = _PARALLEL_GROUPBY_BUCKETS
            perm, off = partition_by_key(np.ascontiguousarray(comb), t_buckets)
            perm_pa = pa.array(perm)

            def _bucket(i: int) -> pa.Table | None:
                lo = int(off[i])
                hi = int(off[i + 1])
                if hi == lo:
                    return None
                sub = table.take(perm_pa[lo:hi])
                return dispatch_kernel("group_by", "arrow", sub, group_cols, agg_specs)

            parts = [
                p
                for p in groupby_pool().map(_bucket, range(t_buckets))
                if p is not None and p.num_rows
            ]
            if not parts:
                return single()
            # Groups are disjoint across buckets, so a plain concat is the full
            # result — no re-aggregation/merge needed.
            return pa.concat_tables(parts)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            # a kernel Arrow lacks for a bucket's types: the one-table call
            # reports it (or handles what the bucketed form could not)
            return single()

    def _execute_arrow_table_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Execute groupby using Arrow's native table group_by.

        Every arrow-groupby route MUST pass through here: acero's
        hash_aggregate row table ABORTS the process (uncatchable C++
        std::length_error) when group-key string payload nears int32
        limits (q10 at SF-300: ~20M rows x 7 customer key columns incl.
        comments). Such inputs fall back to the pandas groupby path.

        This is the preferred path for Arrow data because:
        1. Zero-copy table construction from existing Arrow arrays
        2. Multi-threaded aggregation (except first/last)
        3. Vectorized SIMD operations in Arrow's C++ backend
        4. Memory-efficient columnar processing
        """

        # Build Arrow table from arrays (excluding index columns)
        if self._string_key_bytes(input_arrays, group_cols) >= 1_500_000_000:
            return self._execute_pandas_groupby(
                input_arrays, group_cols, agg_specs, context
            )

        # Only the relevant (all Arrow-stored) columns enter the table.
        columns = {
            c: input_arrays[c] for c in self._relevant_columns(group_cols, agg_specs)
        }
        agg_specs = _one_zero_distinct(columns, group_cols, agg_specs)
        # Each group's first input position: Arrow's threaded hash aggregate
        # and the partitioned parallel paths do not keep eager's
        # first-appearance group order, so it is restored from this.
        n = len(next(iter(columns.values()))) if columns else 0
        first_row = _first_row_name(columns, group_cols, agg_specs)
        columns[first_row] = pa.array(np.arange(n, dtype=np.int64))
        table = pa.table(columns)

        # Execute groupby using Arrow's native group_by (single-threaded), or the
        # parallel partitioned path on large high-cardinality inputs.
        result_table = self._grouped_arrow_table(
            table, group_cols, [*agg_specs, (first_row, first_row, "min")]
        )
        order = pc.sort_indices(result_table.column(first_row))
        result_table = result_table.take(order).drop_columns([first_row])

        # Convert result table back to ArrayDict
        # Combine chunks for consistency (Table.column returns ChunkedArray)
        result: ArrayDict = {}

        if self._keys_to_index(context):
            # Store group keys as index columns for index reconstruction
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                chunked = result_table.column(col)
                # Use INDEX_COL_NAME for single key, index_col_name(i) for multi-key
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                if isinstance(chunked, pa.ChunkedArray):
                    result[idx_col] = chunked.combine_chunks()
                else:
                    result[idx_col] = chunked
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi

            # Add aggregation result columns (skip group cols)
            for col_name in result_table.column_names:
                if col_name not in group_cols:
                    chunked = result_table.column(col_name)
                    if isinstance(chunked, pa.ChunkedArray):
                        result[col_name] = chunked.combine_chunks()
                    else:
                        result[col_name] = chunked
        else:
            # Default: store group keys as regular data columns
            for col_name in result_table.column_names:
                chunked = result_table.column(col_name)
                if isinstance(chunked, pa.ChunkedArray):
                    result[col_name] = chunked.combine_chunks()
                else:
                    result[col_name] = chunked

        # acero's hash_sum returns null for a group whose values are all null;
        # pandas sum (min_count=0) returns 0 there. Fill so the two agree.
        for out_name, in_col, func in agg_specs:
            if func == "sum" and out_name in result:
                result[out_name] = _arrow_sum_in_eager_type(
                    pc.fill_null(result[out_name], 0), table.schema.field(in_col).type
                )

        return result

    def _execute_hybrid_groupby(
        self,
        input_arrays: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """All-Arrow group-by with count-distinct aggregations.

        acero's ``hash_count_distinct`` is slow, so the keys are factorized in
        Arrow into first-appearance group ids (selection data) and each
        distinct count comes from (group, value-code) pairs. The other
        aggregations run in acero keyed by the group id and are reordered by
        it. Null keys are dropped and groups come in first-appearance order,
        as eager ``groupby(keys, sort=False)``. Falls back to acero for keys
        or values the codes cannot represent (float, dictionary keys).
        """
        n = len(input_arrays[group_cols[0]])
        code_list, n_list = [], []
        for k in group_cols:
            res = _first_appearance_key_codes(input_arrays[k], len(group_cols) == 1)
            if res is None:
                break
            code_list.append(res[0])
            n_list.append(res[1])
        combined = (
            _combine_key_codes(code_list, n_list, n)
            if len(code_list) == len(group_cols) and n
            else None
        )
        distinct = [s for s in agg_specs if s[2] in _CODED_DISTINCT_AGGS]
        value_codes = {}
        if combined is not None:
            for _, col_name, _ in distinct:
                if col_name in value_codes:
                    continue
                arr = input_arrays[col_name]
                vc = (
                    _arrow_value_codes(arr)
                    if isinstance(arr, (pa.Array, pa.ChunkedArray))
                    else _dense_value_codes(arr)
                )
                if vc is None:
                    combined = None
                    break
                value_codes[col_name] = vc
        if combined is None or combined[1] == 0:
            return self._execute_arrow_table_groupby(
                input_arrays, group_cols, agg_specs, context
            )
        gid, n_groups = combined
        valid = gid >= 0
        all_valid = bool(valid.all())

        rows = np.arange(n, dtype=np.int64)
        reps = np.full(n_groups, n, dtype=np.int64)
        g_valid = gid if all_valid else gid[valid]
        r_valid = rows if all_valid else rows[valid]
        reps[g_valid[::-1]] = r_valid[::-1]  # first row of each group

        values: ArrayDict = {}
        for out_name, col_name, _ in distinct:
            vcodes, n_values = value_codes[col_name]
            counted = _grouped_nunique(gid, valid, vcodes, n_values, n_groups)
            if counted is None:
                return self._execute_arrow_table_groupby(
                    input_arrays, group_cols, agg_specs, context
                )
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
            for out_name, _, _ in other:
                values[out_name] = grouped.column(out_name)

        keys = take_all_columns({k: input_arrays[k] for k in group_cols}, reps)
        result: ArrayDict = dict(keys)
        for out_name, _, _ in agg_specs:  # eager's column order
            result[out_name] = values[out_name]
        return self._place_group_keys(result, group_cols, context)

    # =========================================================================
    # Streaming Aggregation (v2) - Array-based, uses optimized kernels
    # =========================================================================

    def can_preaggregate(self) -> bool:
        """True when this aggregation can consume unconcatenated morsel
        batches (G4) through its streaming map/reduce path: grouped, every
        agg expr a simple mergeable Call(FieldRef). The map phase runs on
        the calling thread after the morsel workers finish."""
        group_cols = [extract_output_name(e) for e in self.group_by]
        if not group_cols:
            return False
        specs: list[AggSpec] = []
        for expr in self.agg_exprs:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if (
                isinstance(ir, Call)
                and ir.is_aggregate
                and ir.args
                and isinstance(ir.args[0], FieldRef)
            ):
                specs.append((extract_output_name(expr), ir.args[0].name, ir.function))
            else:
                return False  # non-simple agg: streaming would drop it
        return (
            self._can_stream_aggregation(specs)
            and self._schema_storage(group_cols, specs) == "arrow"
        )

    def _can_stream_aggregation(self, agg_specs: list[AggSpec]) -> bool:
        """
        Check if all aggregations can be computed in streaming mode.

        Streaming requires that partial results can be merged algebraically.
        Non-mergeable aggregations (nunique, std, var) require full data.

        Parameters
        ----------
        agg_specs : list[AggSpec]
            Aggregation specs: (output_name, input_col, agg_func)

        Returns
        -------
        bool
            True if all aggregations are streaming-compatible.
        """
        mergeable_aggs = set(_STREAMING_MERGE_FUNCS.keys()) | {"mean"}
        return all(agg_func in mergeable_aggs for _, _, agg_func in agg_specs)

    def _arrow_batch_table(
        self,
        batch: ArrayDict,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        row_offset: int | None = None,
        first_row: str = "",
    ) -> pa.Table:
        """The relevant columns of a streamed batch as an Arrow table.

        Streaming is planned only for all-Arrow inputs (from the schema); a
        NumPy column here means the schema and the data disagree, so it is
        converted through the ledger, where tests flag it as a defect.

        A deferred filter (``SELECTION_COL``) is applied here, so every
        streamed batch (file scans, G4 morsel batches) contributes only
        its selected rows to the map phase.
        """
        columns = {
            c: to_arrow(batch[c]) for c in self._relevant_columns(group_cols, agg_specs)
        }
        if row_offset is not None:
            # input positions, so the merged result can restore eager's
            # first-appearance group order (Arrow's threaded hash
            # aggregate does not keep it across chunks or partials)
            n = len(next(iter(batch.values())))
            columns[first_row] = pa.array(
                np.arange(row_offset, row_offset + n, dtype=np.int64)
            )
        table = pa.table(columns)
        selection = batch.get(SELECTION_COL)
        if selection is not None:
            table = table.filter(pa.array(np.asarray(selection, dtype=bool)))
        return table

    def _execute_streaming_aggregation(
        self,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Execute aggregation in streaming mode using two-phase map-reduce.

        This method keeps data as Arrow arrays throughout and uses the same
        optimized Arrow group_by kernel for both phases:

        Phase 1 (Map): For each batch, compute partial aggregates per group
        Phase 2 (Reduce): Concatenate partials and re-aggregate with merge funcs

        This enables memory-efficient aggregation for streaming sources like
        ConcatNode (multi-file scans) without materializing all data at once.

        Parameters
        ----------
        group_cols : list[str]
            Column names to group by.
        agg_specs : list[AggSpec]
            Aggregation specs: (output_name, input_col, agg_func)
        context : ExecutionContext
            Execution context.

        Returns
        -------
        ArrayDict
            Aggregated result with group keys and aggregated values.
        """

        # Separate mean aggregations (need special handling)
        mean_aggs: list[tuple[str, str]] = []  # (output_name, input_col)
        direct_aggs: list[AggSpec] = []  # (output_name, input_col, agg)

        for output_name, col_name, agg_func in agg_specs:
            if agg_func == "mean":
                mean_aggs.append((output_name, col_name))
            else:
                direct_aggs.append((output_name, col_name, agg_func))

        # Build per-batch aggregation specs
        # For mean, we need to compute sum and count, then divide at the end
        batch_agg_specs: list[AggSpec] = list(direct_aggs)
        # helper columns of this operator, under names no input column,
        # key or output has: each mean's partial sum and count, and each
        # group's first input row
        taken = {
            *self._relevant_columns(group_cols, agg_specs),
            *group_cols,
            *(out for out, _, _ in agg_specs),
        }
        mean_parts: dict[str, tuple[str, str]] = {}
        for output_name, col_name in mean_aggs:
            sum_name, count_name = fresh_names(
                [f"__sum_{output_name}__", f"__count_{output_name}__"], taken
            )
            taken.update((sum_name, count_name))
            mean_parts[output_name] = (sum_name, count_name)
            batch_agg_specs.append((sum_name, col_name, "sum"))
            batch_agg_specs.append((count_name, col_name, "count"))
        first_row = fresh_name(_FIRST_ROW, taken)

        batch_agg_specs.append((first_row, first_row, "min"))

        # Phase 1: Per-batch aggregation
        partial_tables: list[pa.Table] = []
        rows_seen = 0

        for batch in _rebatch_fixed(self.input.execute_batches(context)):
            # Skip empty batches
            first_arr = next(iter(batch.values()))
            if len(first_arr) == 0:
                continue

            batch_table = self._arrow_batch_table(
                batch,
                group_cols,
                agg_specs,
                row_offset=rows_seen,
                first_row=first_row,
            )
            rows_seen += len(first_arr)

            # Aggregate this batch using Arrow's optimized group_by
            partial = dispatch_kernel(
                "group_by", "arrow", batch_table, group_cols, batch_agg_specs
            )

            # Reduction-quality bail (G4): with a high-cardinality group key
            # the partials barely shrink, so map/reduce re-aggregates nearly
            # the full input twice (measured: q3's ~3M-group key regressed
            # 1.07x). When the input is pre-batched in memory (the G4
            # adapter — materializing is an option there, unlike file
            # streams), a poor first reduction falls back to one-shot
            # aggregation over the concatenated input.
            if (
                not partial_tables
                and getattr(self.input, "batches", None) is not None
                and partial.num_rows * 2 > batch_table.num_rows
            ):
                arrays = self.input.execute(context)
                # the one-shot path takes a deferred filter's mask as an
                # explicit selection, never as a data column
                selection = arrays.pop(SELECTION_COL, None)
                present = [
                    c
                    for c in self._relevant_columns(group_cols, agg_specs)
                    if c in arrays
                ]
                return self._execute_grouped_aggregation(
                    arrays,
                    group_cols,
                    agg_specs,
                    relevant_storage({get_array_backend(arrays[c]) for c in present}),
                    context,
                    selection,
                )
            partial_tables.append(partial)

        return self._merge_streaming_partials(
            partial_tables,
            group_cols,
            agg_specs,
            mean_aggs,
            direct_aggs,
            context,
            mean_parts,
            first_row,
        )

    def _merge_streaming_partials(
        self,
        partial_tables: list[pa.Table],
        group_cols: list[str],
        agg_specs: list[AggSpec],
        mean_aggs: list[tuple[str, str]],
        direct_aggs: list[AggSpec],
        context: ExecutionContext,
        mean_parts: dict[str, tuple[str, str]],
        first_row: str,
    ) -> ArrayDict:
        """Phase 2 of streaming aggregation: merge partials and finish.
        ``mean_parts`` names each mean's partial sum and count columns and
        ``first_row`` the first-input-row column of the partials."""
        helpers = {first_row, *(n for pair in mean_parts.values() for n in pair)}
        # Handle empty result
        if not partial_tables:
            return self._make_empty_aggregate_result(group_cols, agg_specs, context)

        # Single batch - no merge needed
        if len(partial_tables) == 1:
            result_table = partial_tables[0]
        else:
            # Phase 2: Merge partial results
            # Concatenate all partial tables
            merged_table = pa.concat_tables(partial_tables)

            # Build merge aggregation specs
            merge_specs: list[AggSpec] = []
            for output_name, _, agg_func in direct_aggs:
                merge_func = _STREAMING_MERGE_FUNCS[agg_func]
                merge_specs.append((output_name, output_name, merge_func))
            for output_name, _ in mean_aggs:
                # Sum the partial sums, sum the partial counts
                sum_name, count_name = mean_parts[output_name]
                merge_specs.append((sum_name, sum_name, "sum"))
                merge_specs.append((count_name, count_name, "sum"))
            merge_specs.append((first_row, first_row, "min"))

            # Re-aggregate with merge functions
            result_table = dispatch_kernel(
                "group_by", "arrow", merged_table, group_cols, merge_specs
            )

        # first-appearance group order, as every other group-by path
        order = pc.sort_indices(result_table.column(first_row))
        result_table = result_table.take(order).drop_columns([first_row])

        # Post-process: compute mean from sum/count
        if mean_aggs:
            # We need to compute mean = sum / count and remove intermediate columns
            result_columns = {
                name: result_table.column(name)
                for name in result_table.column_names
                if name not in helpers
            }

            for output_name, _ in mean_aggs:
                sum_name, count_name = mean_parts[output_name]
                sum_col = result_table.column(sum_name)
                count_col = result_table.column(count_name)
                # Compute mean (handle chunked arrays)

                mean_arr = pc.divide(
                    pc.cast(sum_col, pa.float64()), pc.cast(count_col, pa.float64())
                )
                if isinstance(mean_arr, pa.ChunkedArray):
                    mean_arr = mean_arr.combine_chunks()
                result_columns[output_name] = mean_arr

            # Rebuild table with correct column order
            final_columns = []
            final_names = []
            for col in group_cols:
                final_columns.append(result_columns[col])
                final_names.append(col)
            for output_name, _, _ in agg_specs:
                final_columns.append(result_columns[output_name])
                final_names.append(output_name)
            result_table = pa.table(dict(zip(final_names, final_columns, strict=True)))

        # Convert result table to ArrayDict
        result: ArrayDict = {}

        if self._keys_to_index(context):
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                chunked = result_table.column(col)
                if isinstance(chunked, pa.ChunkedArray):
                    result[idx_col] = chunked.combine_chunks()
                else:
                    result[idx_col] = chunked
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi
        else:
            for col in group_cols:
                chunked = result_table.column(col)
                if isinstance(chunked, pa.ChunkedArray):
                    result[col] = chunked.combine_chunks()
                else:
                    result[col] = chunked

        for output_name, _, _ in agg_specs:
            chunked = result_table.column(output_name)
            if isinstance(chunked, pa.ChunkedArray):
                result[output_name] = chunked.combine_chunks()
            else:
                result[output_name] = chunked

        return result

    def _make_empty_aggregate_result(
        self,
        group_cols: list[str],
        agg_specs: list[AggSpec],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Create empty result for aggregation with no input rows."""

        # zero-row arrays in the output schema's storage
        empty = empty_schema_arrays(self.schema)
        missing = np.array([], dtype=object)
        result: ArrayDict = {}

        if self._keys_to_index(context):
            is_multi = len(group_cols) > 1
            for i, col in enumerate(group_cols):
                idx_col = index_col_name(i) if is_multi else INDEX_COL_NAME
                result[idx_col] = empty.get(col, missing)
            context.index_names = list(group_cols)
            context.index_is_multi = is_multi
        else:
            for col in group_cols:
                result[col] = empty.get(col, missing)

        for output_name, _, _ in agg_specs:
            result[output_name] = empty.get(output_name, missing)

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        if self.keys_only:
            outputs = {extract_output_name(e) for e in self.agg_exprs}
            return dataclasses.replace(
                self.schema,
                fields={
                    n: t for n, t in self.schema.fields.items() if n not in outputs
                },
            )
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Aggregate requires all rows per group before emitting results."""
        return True


# windows over partitions (backends/numpy/grouped_window.py) code their keys
# as the group-by does
_register_window_key_coding(_first_appearance_key_codes, _combine_key_codes)
