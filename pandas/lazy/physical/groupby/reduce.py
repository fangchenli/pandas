"""Group-by reductions over group ids: direct-address and bincount totals,
min / max, distinct counts, and the selection (deferred filter) helpers."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from time import perf_counter
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import add_at_keys

from pandas.lazy import threads
from pandas.lazy.backends.arrow.codes import index_codes
from pandas.lazy.backends.arrow.views import whole_numbers
from pandas.lazy.backends.convert import missing_values
from pandas.lazy.backends.ledger import counted_in_numpy
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.backends.numpy.join import strictly_increasing
from pandas.lazy.backends.numpy.slices import (
    as_int64,
    by_slices,
    min_max,
    nonzero_rows,
    where,
)
from pandas.lazy.naming import (
    fresh_name,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.groupby.exact_sums import exact_total
from pandas.lazy.physical.groupby.keys import (
    _EARLY_EXIT_SORT_CHECK,
    _SMALL_SPACE,
    _SMALL_SPACE_MAX_GROUPS,
    _is_sorted,
    groupby_pool,
    known_group_sizes,
    min_max_within,
)
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    import pandas as pd
    from pandas.lazy.backends.grouped import QuantileInterpolation
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.physical.late import LateColumns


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


def _dense_count_order_chunks(
    keys: np.ndarray, kmin: int, span: int, sel8: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """``dense_count_order`` across threads: ``(counts, slots in the order
    they first occur)``. Each row chunk counts into its own array and lists
    its slots in order; a slot belongs to the first chunk that saw it, and
    the chunks' lists, cut down to their own slots, follow one another."""
    from pandas._libs import lazy_groupby as lg

    n = len(keys)
    nt = threads_for(n, _DENSE_COUNT_KERNEL_MAX_ROWS)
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


# With so many rows for each value of the key sums are left to ``aggregates_by_place``,
# where each thread has all places: up to twice as fast. With fewer rows for each it
# takes two to three times as long (both timed on 100K to 6M rows).
_BY_PLACE_MIN_ROWS = 1 << 20
_BY_PLACE_ROWS_PER_KEY = 64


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
    ends = min_max_within(keys, min(gates.DIRECT_ADDRESS_MAX_SPAN, 2 * n))
    if ends is None:
        return None
    kmin = ends[0]
    span = ends[1] - kmin + 1

    if (
        any(func != "count" for _, _, func in agg_specs)
        and n >= _BY_PLACE_MIN_ROWS
        and n >= _BY_PLACE_ROWS_PER_KEY * span
        and not on_engine_thread()
    ):
        return None

    # Cardinality gate on a cheap strided sample: skip low-card (the coded
    # path's hash wins) - unless the key range is small enough that the
    # count array stays in cache, where addressing it directly always wins
    # (q13's 150K rows by a count in 0..41: 0.5 ms vs 7.7 ms sort-based).
    if span > _SMALL_SPACE:
        step = max(1, n // 8192)
        samp = keys[::step]
        if distinct_count(samp) / len(samp) < gates.PARALLEL_GROUPBY_MIN_RATIO:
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
# group's first row in their own storage. No result changes format. Mixed
# Arrow-key / NumPy-value aggregations (TPC-H q1's flag/status keys over float
# measures) otherwise run pandas' single-threaded Cython groupby.
_CODED_MOMENT_AGGS = frozenset({"sum", "count", "mean"})
_CODED_DISTINCT_AGGS = frozenset({"nunique", "n_unique", "count_distinct"})
_CODED_MINMAX_AGGS = frozenset({"min", "max"})
_CODED_POSITION_AGGS = frozenset({"first", "last"})
_CODED_SPREAD_AGGS = frozenset({"std", "var"})
# order statistics: median, and quantile when its q is known
_CODED_ORDER_AGGS = frozenset({"median", "quantile"})
_CODED_TRUTH_AGGS = frozenset({"any", "all"})
_CODED_AGGS = (
    _CODED_MOMENT_AGGS
    | _CODED_DISTINCT_AGGS
    | _CODED_MINMAX_AGGS
    | _CODED_POSITION_AGGS
    | _CODED_SPREAD_AGGS
    | _CODED_ORDER_AGGS
    | _CODED_TRUTH_AGGS
)
# rows from which the groups of an order statistic are split over threads
_ORDER_STATS_PARALLEL_ROWS = 1_000_000


def _grouped_min_max(
    gid: np.ndarray, v: np.ndarray, n_groups: int, func: str
) -> np.ndarray | None:
    """Grouped min/max of a NumPy int/uint/float/datetime/timedelta column
    on group codes (``-1`` = dropped null key), with pandas' own Cython
    kernel so NaN / NaT skipping and all-missing groups match eager exactly.
    None to fall back."""
    from pandas._libs import groupby as libgroupby

    if len(gid) >= gates.PARALLEL_GROUPBY_MIN_ROWS and not on_engine_thread():
        found = _min_max_on_threads(gid, v, n_groups, func)
        if found is not None:
            return found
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


# ``add_at_keys`` (lazy_rows.pyx)
_MIN_MAX_STEPS = {
    ("min", True): 4,
    ("max", True): 5,
    ("min", False): 6,
    ("max", False): 7,
}
_INT64 = np.iinfo(np.int64)


def _min_max_on_threads(
    gid: np.ndarray, v: np.ndarray, n_groups: int, func: str
) -> np.ndarray | None:
    """``_grouped_min_max`` with some of the groups for each thread if there are many,
    else some of the rows. None for one thread, or numbers that neither int64 nor
    float64 holds."""
    n, kind = len(gid), v.dtype.kind
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if nt < 2 or kind not in "iufmM" or v.dtype == np.uint64 or v.dtype.itemsize > 8:
        return None
    floats, largest = kind == "f", func == "max"
    read = v.view(np.int64) if kind in "mM" else v
    nat_last = kind in "mM" and not largest  # (NaT is the smallest int64)

    def numbers(lo: int, hi: int) -> np.ndarray:
        some = read[lo:hi]
        return np.where(some == _INT64.min, _INT64.max, some) if nat_last else some

    wide = np.dtype(np.float64 if floats else np.int64)
    values = np.ascontiguousarray(read)
    if nat_last or read.dtype != wide:
        values = by_slices(n, wide, numbers)
    start = np.nan if floats else (_INT64.min if largest else _INT64.max)
    step = _MIN_MAX_STEPS[func, floats]
    gid = np.ascontiguousarray(gid, dtype=np.int64)

    if n_groups >= _GROUP_RANGES_MIN_GROUPS:
        out = by_slices(n_groups, wide, lambda lo, hi: start)
        cuts = [n_groups * i // nt for i in range(nt + 1)]
        list(
            groupby_pool().map(
                lambda lo, hi: add_at_keys(gid, 0, lo, hi, None, [(step, out, values)]),
                cuts[:-1],
                cuts[1:],
            )
        )
    else:

        def of_rows(lo: int, hi: int) -> np.ndarray:
            into: np.ndarray = np.full(n_groups, start, dtype=wide)
            add_at_keys(gid[lo:hi], 0, 0, n_groups, None, [(step, into, values[lo:hi])])
            return into

        cuts = [n * i // nt for i in range(nt + 1)]
        parts = groupby_pool().map(of_rows, cuts[:-1], cuts[1:])
        out = (np.fmax if largest else np.fmin).reduce(list(parts))
    if nat_last:
        out[out == _INT64.max] = _INT64.min
    return out.view(v.dtype) if kind in "mM" else out.astype(v.dtype, copy=False)


def grouped_codes(
    gid: np.ndarray, codes: np.ndarray, n_groups: int, func: str
) -> np.ndarray:
    """Grouped min / max / first / last of a categorical's int64 codes (-1
    missing, skipped), with pandas' own kernels as eager runs them on the
    codes; float64, NaN where a group has no value."""
    from pandas._libs import groupby as libgroupby

    out = np.empty((n_groups, 1), dtype=np.int64)
    counts = np.zeros(n_groups, dtype=np.int64)
    mask = (codes < 0).reshape(-1, 1)
    result_mask = np.zeros((n_groups, 1), dtype=bool)
    values = np.ascontiguousarray(codes).reshape(-1, 1)
    labels = gid.astype(np.intp, copy=False)
    if func in ("min", "max"):
        kernel = libgroupby.group_max if func == "max" else libgroupby.group_min
        kernel(out, counts, values, labels, mask=mask, result_mask=result_mask)
    elif func == "first":
        libgroupby.group_nth(out, counts, values, labels, mask, result_mask, rank=1)
    else:
        libgroupby.group_last(out, counts, values, labels, mask, result_mask)
    found = out[:, 0].astype(np.float64)
    found[result_mask[:, 0]] = np.nan
    return found


def grouped_any_all(
    gid: np.ndarray, v: np.ndarray, n_groups: int, func: str
) -> np.ndarray:
    """Grouped any / all of a NumPy bool / int / float column (NaN
    skipped), with pandas' own kernel as eager runs it."""
    from pandas._libs import groupby as libgroupby

    out = np.empty((n_groups, 1), dtype=np.int8)
    truth = (v.view(np.uint8) if v.dtype.kind == "b" else v != 0).astype(np.int8)
    missing = np.isnan(v) if v.dtype.kind == "f" else np.zeros(len(v), dtype=bool)
    libgroupby.group_any_all(
        out,
        truth.reshape(-1, 1),
        gid.astype(np.intp, copy=False),
        missing.view(np.uint8).reshape(-1, 1),
        cast("Literal['any', 'all']", func),
        True,
        None,
    )
    return out[:, 0].astype(bool)


@dataclass
class GroupRuns:
    """The rows of each group together: group ``i`` is
    ``order[starts[i]:ends[i]]`` (pandas' layout for ``group_quantile``)."""

    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray

    @classmethod
    def of(cls, gid: np.ndarray, n_groups: int) -> GroupRuns:
        """From group codes (``-1`` dropped rows, which go first), with
        pandas' counting sort (``groupsort_indexer``: 18 ms on 4M rows
        against 51 for NumPy's stable sort of 16-bit codes)."""
        from pandas._libs import algos as libalgos

        order, counts = libalgos.groupsort_indexer(
            gid.astype(np.intp, copy=False), n_groups
        )
        # counts[0] counts the dropped rows
        ends = np.cumsum(counts, dtype=np.int64)[1:]
        return cls(order.astype(np.intp, copy=False), ends - counts[1:], ends)


def grouped_quantiles(
    v: np.ndarray, runs: GroupRuns, qs: list[float], interpolation: str
) -> np.ndarray:
    """Each group's quantiles ``qs`` of the NumPy column ``v`` (NaN skipped,
    NaN for a group without values), shape ``(groups, len(qs))``: pandas'
    own ``group_quantile`` (a quickselect a group), which eager runs. With
    a million rows or more the groups are cut into shares of about equal
    rows for the threads (the kernel holds no lock)."""
    from pandas._libs import groupby as libgroupby

    n_groups = len(runs.starts)
    out = np.empty((n_groups, len(qs)), dtype=np.float64)
    wanted = np.asarray(qs, dtype=np.float64)
    values = np.ascontiguousarray(v)

    def run(bounds: tuple[int, int]) -> None:
        a, b = bounds
        libgroupby.group_quantile(
            out[a:b],
            values,
            runs.order,
            None,
            wanted,
            runs.starts[a:b],
            runs.ends[a:b],
            cast("QuantileInterpolation", interpolation),
            None,
            False,
        )

    nt = threads_for(len(values), _ORDER_STATS_PARALLEL_ROWS)
    if (
        len(values) < _ORDER_STATS_PARALLEL_ROWS
        or nt == 1
        or n_groups < 2
        or on_engine_thread()
    ):
        run((0, n_groups))
        return out
    # cut where the running row count passes each thread's share
    cuts = np.searchsorted(runs.ends, np.linspace(0, runs.ends[-1], nt + 1)[1:-1])
    edges = np.unique(np.concatenate([[0], cuts, [n_groups]]))
    shares = [(int(a), int(b)) for a, b in itertools.pairwise(edges) if b > a]
    list(groupby_pool().map(run, shares))
    return out


def _grouped_spread(
    gid: np.ndarray, v: np.ndarray, n_groups: int, func: str, ddof: int = 1
) -> np.ndarray:
    """Grouped std / var of a NumPy int / uint / bool / float64 column on
    group codes (``-1`` = dropped row), with pandas' own Welford kernel on
    float64, as eager computes it (NaN skipped; a group of ``ddof`` values
    or fewer is NaN)."""
    from pandas._libs import groupby as libgroupby

    n = len(gid)
    out = np.empty((n_groups, 1), dtype=np.float64)
    values = np.ascontiguousarray(v, dtype=np.float64).reshape(-1, 1)
    gid = gid.astype(np.intp, copy=False)

    def run(first: int, last: int) -> None:
        """Groups ``first:last``, from all rows (in their order)."""
        labels = gid
        if last - first < n_groups:
            labels = np.empty(n, dtype=np.intp)
            step = threads.slice_rows()
            for lo in range(0, n, step):
                part = labels[lo : lo + step]
                np.subtract(gid[lo : lo + step], first, out=part)
                part[(part < 0) | (part >= last - first)] = -1
        libgroupby.group_var(
            out[first:last],
            np.zeros(last - first, dtype=np.int64),
            values,
            labels,
            ddof=ddof,
            name=func,
        )

    nt = min(threads_for(n, _SPREAD_ON_THREADS_MIN_ROWS), n_groups)
    if nt < 2 or on_engine_thread():
        run(0, n_groups)
    else:
        cuts = [n_groups * i // nt for i in range(nt + 1)]
        list(groupby_pool().map(run, cuts[:-1], cuts[1:]))
    return out[:, 0]


# Spreads of so many rows are found by several threads
_SPREAD_ON_THREADS_MIN_ROWS = 200_000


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
    nt = threads_for(len(gid), _PARALLEL_NUNIQUE_MIN_ROWS)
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
    if n >= gates.PARALLEL_GROUPBY_MIN_ROWS and nt > 1 and _is_sorted(g):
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
        return index_codes(combined.indices), len(combined.dictionary)
    encoded = pc.dictionary_encode(chunked)
    if not encoded.num_chunks:
        return np.empty(0, dtype=np.int64), 0
    # chunk dictionaries extend one memo table: indices are global codes
    codes = np.concatenate([index_codes(c.indices) for c in encoded.chunks])
    return codes, len(encoded.chunk(encoded.num_chunks - 1).dictionary)


# Hash buckets of (group, value) pairs in ``_grouped_nunique_wide``
_PAIR_BUCKET_BITS = 6


def _grouped_nunique_wide(
    gid: np.ndarray, valid: np.ndarray, v: np.ndarray, n_groups: int
) -> np.ndarray | None:
    """``_grouped_nunique`` for a wide-ranged 64-bit int column (user ids)
    or a float64 column over scattered groups: the (group, value) pairs
    are counted in per-thread sets of the raw values, without coding the
    values first (a factorize of two million ids took as long as the
    counting; of two million floats, 330 -> 40 ms). The threads split the
    pairs by hash, so a group holding most rows does not load one thread.
    None when not taken."""
    nt = threads_for(len(v), _PARALLEL_NUNIQUE_MIN_ROWS)
    if (
        v.dtype.kind not in "iuf"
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
    if v.dtype.kind == "f":
        # a float by its bits (-0.0 as 0.0: one value); NaN is no value
        nan = np.isnan(v)
        keep = valid & ~nan if nan.any() else valid
        vals = (v + 0.0).view(np.int64)
    else:
        vmin, vmax = min_max(v)
        if vmax - vmin + 1 <= max(4 * len(v), 1 << 16):
            return None  # value codes are an offset: _dense_value_codes
        keep = valid
        vals = np.ascontiguousarray(v).view(np.int64)
    mask = None if keep.all() else keep.view(np.uint8)
    return _bucketed_pairs_nunique(gid, vals, mask, n_groups, nt)


def _bucketed_pairs_nunique(
    gid: np.ndarray,
    vals: np.ndarray,
    mask: np.ndarray | None,
    n_groups: int,
    nt: int,
) -> np.ndarray | None:
    """Distinct ``vals`` (raw int64) per group ``gid`` over the rows
    ``mask`` keeps (None: all), on ``nt`` threads of the group-by pool.

    The pairs go to buckets by hash, a row range a thread, and each bucket
    is counted by one thread in a set that fits the cache: every pair is
    read once (when each thread read every row and kept its share, that
    read was 3.7 of q9's 9 ms), and a bucket's set is a 64th of the
    distinct pairs. None when a range wrote past its stretch."""
    from pandas._libs.lazy_groupby import (
        pair_bucket_counts,
        pair_bucket_scatter,
        pairs_nunique_run,
    )

    n = len(gid)
    shift = 64 - _PAIR_BUCKET_BITS
    n_buckets = 1 << _PAIR_BUCKET_BITS
    cuts = [i * n // nt for i in range(nt + 1)]
    counts = np.zeros((nt, n_buckets), dtype=np.int64)
    pool = groupby_pool()
    list(
        pool.map(
            lambda j: pair_bucket_counts(
                gid, vals, mask, cuts[j], cuts[j + 1], shift, counts[j]
            ),
            range(nt),
        )
    )
    off = np.zeros(n_buckets + 1, dtype=np.int64)
    np.cumsum(counts.sum(axis=0), out=off[1:])
    # range j's first slot in bucket b: the bucket's start plus the pairs
    # of b in the ranges before j
    starts = off[:-1] + np.cumsum(counts, axis=0) - counts
    pairs = np.empty(2 * int(off[-1]), dtype=np.int64)  # group, value, ...
    written = pool.map(
        lambda j: pair_bucket_scatter(
            gid, vals, mask, cuts[j], cuts[j + 1], shift, starts[j], pairs
        ),
        range(nt),
    )
    if not all(written):
        return None
    # one count array a thread: the buckets split the pairs, not the groups
    outs = np.zeros((nt, n_groups), dtype=np.int64)

    def count(j: int) -> None:
        for b in range(j, n_buckets, nt):
            pairs_nunique_run(pairs, int(off[b]), int(off[b + 1]), outs[j])

    list(pool.map(count, range(nt)))
    return outs.sum(axis=0)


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
            nan = missing_values(v)
        int_sum = v.dtype.kind == "b"
        if v.dtype.kind in "iu" and col in summed:
            # Python ints: np.abs(int64.min) overflows
            vmax = max(map(abs, min_max(v))) if len(v) else 0
            # int64 totals are exact while they cannot overflow
            int_sum = vmax * n < 2**63 and _counts_in_int64(g_all, v)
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
            g, w = where(nan, trash, g_all), v
            count_job[col] = len(jobs)
            jobs.append((g, None))
        if col in summed:
            sum_job[col] = len(jobs)
            jobs.append((g, w if int_sum else w.astype(np.float64, copy=False)))
    known = None if sizes_job is None else known_group_sizes(g_all)
    if sizes_job is not None and known is not None and len(known) == n_groups:
        # the key's coding counted the groups' rows already
        rest = jobs[:sizes_job] + jobs[sizes_job + 1 :]
        results = [r[:n_groups] for r in _bincount_many(rest, n_groups + 1)]
        results.insert(sizes_job, known)
    else:
        results = [r[:n_groups] for r in _bincount_many(jobs, n_groups + 1)]
    as_counts = {j: as_int64(results[j]) for j in set(count_job.values())}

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


def _in_floats(g: np.ndarray, w: np.ndarray) -> bool:
    return (
        w.dtype == np.float64
        and g.dtype == np.int64
        and w.flags.c_contiguous
        and g.flags.c_contiguous
    )


def _count_or_sum(g: np.ndarray, w: np.ndarray | None, n_groups: int) -> np.ndarray:
    """``np.bincount`` on one thread, with exact totals of integers and with kernels
    that do not hold the GIL, so that threads run side by side."""
    if _counts_in_int64(g, w):
        return _int_totals(g, w, 0, len(g), n_groups)
    if w is not None and _in_floats(g, w):
        return _float_sums(g, w, 0, len(g), n_groups)[0]
    return np.bincount(g, weights=w, minlength=n_groups)


def _float_sums(
    g: np.ndarray, w: np.ndarray, lo: int, hi: int, n_groups: int
) -> np.ndarray:
    """The totals of the rows ``lo:hi`` and what they lost (``exact_total``)."""
    from pandas._libs.lazy_groupby import grouped_float_sum

    out = np.zeros((2, n_groups), dtype=np.float64)
    grouped_float_sum(g, w, lo, hi, out[0], out[1])
    return out


def _bincount(g: np.ndarray, n_groups: int, weights: Any = None) -> np.ndarray:
    """np.bincount over row chunks in the groupby pool for large inputs
    (~2x at 6M rows)."""
    n = len(g)
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if (
        n < gates.PARALLEL_GROUPBY_MIN_ROWS
        or on_engine_thread()
        or _groups_dense(n_groups, n, nt)
    ):
        return _count_or_sum(g, weights, n_groups)
    step = (n + nt - 1) // nt

    def part(i: int) -> np.ndarray:
        lo, hi = i * step, min(n, (i + 1) * step)
        w = None if weights is None else weights[lo:hi]
        return _count_or_sum(g[lo:hi], w, n_groups)

    return _summed(groupby_pool().map(part, range(nt)))


def _summed(parts: Iterable[np.ndarray]) -> np.ndarray:
    """The element-wise sum of chunk results, added in chunk order."""
    # Infinities of both signs add up to NaN, which is no error.
    with np.errstate(invalid="ignore"):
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

    return take_all_columns(arrays, nonzero_rows(selection))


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
    by rank."""
    shifted = masked + 1  # 0 = dropped
    seen = np.zeros(n_groups + 1, dtype=bool)
    seen[shifted] = True
    seen[0] = False
    rank = np.cumsum(seen, dtype=np.int64) - 1
    rank[~seen] = -1
    left = np.flatnonzero(seen[1:])
    first_rows = np.searchsorted(gid, left, side="left").astype(np.int64, copy=False)
    dropped = masked[first_rows] < 0
    if dropped.any():
        # the first row of the run is not the group's: the next one kept is
        kept = np.flatnonzero(masked >= 0)
        first_rows[dropped] = kept[np.searchsorted(kept, first_rows[dropped])]
    return rank[shifted], len(left), first_rows


def _first_positions(idx: np.ndarray, nbins: int) -> np.ndarray:
    """Each bin's first row in ``idx`` (int64; bins never hit are left
    unset). A reversed scatter leaves each slot's first position, as the last
    write of a repeated index wins. Large inputs scatter per row chunk in the
    groupby pool, each chunk into its own array, then keep the earliest."""
    n = len(idx)
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if (
        n < gates.PARALLEL_GROUPBY_MIN_ROWS
        or on_engine_thread()
        or _groups_dense(nbins, n, nt)
    ):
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


def _int_totals(
    g: np.ndarray, w: np.ndarray | None, lo: int, hi: int, n_groups: int
) -> np.ndarray:
    """The rows ``lo:hi`` of each group, or their integers ``w`` added up, in int64."""
    from pandas._libs.lazy_groupby import (
        grouped_int_sum,
        grouped_row_count,
    )

    out = np.zeros(n_groups, dtype=np.int64)
    if w is None:
        grouped_row_count(g, lo, hi, out)
    else:
        grouped_int_sum(g, w.view(np.uint8) if w.dtype == np.bool_ else w, lo, hi, out)
    return out


def _int_counts_many(
    jobs: list[tuple[np.ndarray, np.ndarray | None]], n_groups: int
) -> list[np.ndarray]:
    """``_bincount_many`` in int64 for count and integer-sum jobs: one
    scatter-add pass a job (no float64 copy of the weights), row chunks
    side by side with their own totals unless the groups are dense."""
    n = max(len(g) for g, _ in jobs)
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if n < gates.PARALLEL_GROUPBY_MIN_ROWS or nt == 1 or on_engine_thread():
        return [_int_totals(g, w, 0, len(g), n_groups) for g, w in jobs]
    if _groups_dense(n_groups, n, nt):
        if n_groups >= _GROUP_RANGES_MIN_GROUPS:
            return _added_by_group_ranges(jobs, n_groups, nt)
        return list(
            groupby_pool().map(
                lambda job: _int_totals(job[0], job[1], 0, len(job[0]), n_groups),
                jobs,
            )
        )

    def part(task: tuple[int, int]) -> np.ndarray:
        j, i = task
        g, w = jobs[j]
        step = (len(g) + nt - 1) // nt
        return _int_totals(g, w, i * step, min(len(g), (i + 1) * step), n_groups)

    tasks = [(j, i) for j in range(len(jobs)) for i in range(nt)]
    parts = list(groupby_pool().map(part, tasks))
    return [_summed(parts[j * nt : (j + 1) * nt]) for j in range(len(jobs))]


# Totals of this many groups leave the processor's cache: each thread reads all rows and
# adds up those of its own groups
_GROUP_RANGES_MIN_GROUPS = 1 << 17


def _added_by_group_ranges(
    jobs: list[tuple[np.ndarray, np.ndarray | None]], n_groups: int, nt: int
) -> list[np.ndarray]:
    """``_bincount_many`` with the groups cut into ``nt`` ranges, each of which one
    thread fills from all rows, in their order."""
    from pandas._libs.lazy_groupby import (
        grouped_float_sum,
        grouped_int_sum,
        grouped_row_count,
    )

    outs = [
        np.zeros(n_groups, np.int64 if w is None or w.dtype.kind != "f" else np.float64)
        for _, w in jobs
    ]
    cuts = np.linspace(0, n_groups, nt + 1).astype(np.int64).tolist()

    def add(task: tuple[int, int]) -> None:
        j, i = task
        (g, w), first, n = jobs[j], cuts[i], len(jobs[j][0])
        out = outs[j][first : cuts[i + 1]]
        if w is None:
            grouped_row_count(g, 0, n, out, first, True)
        elif w.dtype.kind == "f":
            grouped_float_sum(g, w, 0, n, out, np.zeros(len(out)), first, True)
        else:
            whole = w.view(np.uint8) if w.dtype == np.bool_ else w
            grouped_int_sum(g, whole, 0, n, out, first, True)

    tasks = [(j, i) for j in range(len(jobs)) for i in range(nt)]
    list(groupby_pool().map(add, tasks))
    return outs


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
    n = max(len(g) for g, _ in jobs)
    if n < gates.PARALLEL_GROUPBY_MIN_ROWS or on_engine_thread():
        return [_count_or_sum(g, w, n_groups) for g, w in jobs]
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if _groups_dense(n_groups, n, nt):
        # as many groups as a chunk has rows: per-chunk counts would each be
        # group-sized, and adding them up costs more than the counting; the
        # jobs run side by side instead, each over all its rows
        if n_groups >= _GROUP_RANGES_MIN_GROUPS and all(
            _counts_in_int64(g, w) or (w is not None and _in_floats(g, w))
            for g, w in jobs
        ):
            return _added_by_group_ranges(jobs, n_groups, nt)
        return list(
            groupby_pool().map(
                lambda job: _count_or_sum(job[0], job[1], n_groups),
                jobs,
            )
        )

    def part(task: tuple[int, int]) -> np.ndarray:
        j, i = task
        g, w = jobs[j]
        step = (len(g) + nt - 1) // nt
        lo, hi = i * step, min(len(g), (i + 1) * step)
        if w is not None and _in_floats(g, w):
            return _float_sums(g, w, lo, hi, n_groups)
        return _count_or_sum(g[lo:hi], None if w is None else w[lo:hi], n_groups)

    tasks = [(j, i) for j in range(len(jobs)) for i in range(nt)]
    parts = list(groupby_pool().map(part, tasks))
    totals = []
    for j in range(len(jobs)):
        some = parts[j * nt : (j + 1) * nt]
        totals.append(exact_total(some) if some[0].ndim == 2 else _summed(some))
    return totals


def _source_key_unique(df: pd.DataFrame, name: str) -> bool:
    """Whether integer column ``name`` of source frame ``df`` is known to
    hold no duplicate (checked at execution, as the frame may have changed
    since planning). An increasing column takes one pass and a dense range
    one bincount; a small column of scattered ids hashes, and a large one
    is not checked (False)."""
    arr = whole_numbers(df[name].array) if name in df.columns else None
    if arr is None or len(arr) < 1:
        return False
    if len(arr) < 2 or strictly_increasing(arr):
        return True  # the usual primary-key layout
    lo, hi = min_max(arr)
    if hi - lo + 1 <= 4 * len(arr):
        # (int8 keys can be further apart than an int8 holds)
        wide = arr if arr.dtype.itemsize == 8 else arr.astype(np.int64)
        return int(np.bincount((wide - wide.dtype.type(lo)).astype(np.intp)).max()) <= 1
    if len(arr) >= gates.PARALLEL_FACTORIZE_MIN_ROWS:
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
            start = perf_counter()
            joined = np.concatenate([c.to_numpy() for c in v.chunks])
            return counted_in_numpy(joined, "values", copied=True, since=start)
        v = v.chunk(0)
    return counted_in_numpy(v.to_numpy(), "values", copied=False)
