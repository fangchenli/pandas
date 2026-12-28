"""Group-by key coding: hash, partition and factorize the keys into dense
group ids (first-appearance order), for every key storage the engine takes."""

from __future__ import annotations

import itertools
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import smallest_and_largest

from pandas.lazy import threads
from pandas.lazy.backends import (
    dispatch_kernel,
)
from pandas.lazy.backends.arrow.chunks import (
    one_chunk,
    unsliced,
)
from pandas.lazy.backends.arrow.codes import index_codes
from pandas.lazy.backends.convert import (
    missing_values,
    selection_to_numpy,
)
from pandas.lazy.backends.numpy.distinct import distinct_count
from pandas.lazy.backends.numpy.grouped_window import (
    register_key_coding as _register_window_key_coding,
)
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.numpy.slices import (
    any_missing,
    any_row,
    as_int64,
    by_slices,
    joined,
    mixed_radix,
    nonzero_rows,
    put,
    row_numbers,
    taken,
    where,
)
from pandas.lazy.backends.numpy.words import in_one_word
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
)
from pandas.lazy.naming import (
    fresh_name,
)
from pandas.lazy.physical.gather import parallel_index
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.late import (
    BlankedText,
    LateColumn,
)
from pandas.lazy.threads import (
    in_parts,
    on_engine_thread,
    shared_pool,
    thread_count,
    threads_for,
    usable_cores,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.threads import LazyPool


def groupby_pool() -> LazyPool:
    """Shared thread pool for per-bucket Arrow group_by (created once)."""
    return shared_pool("lazy-groupby", gates.PARALLEL_GROUPBY_BUCKETS)


def _partition_key_arrays(
    table: pa.Table, group_cols: list[str]
) -> list[np.ndarray] | None:
    """The group keys as int64 arrays, of which only the same rows need the same
    number: a missing key has that of 0. None for keys other than integers, times
    and bools."""
    arrays = []
    for c in group_cols:
        key = unsliced(table.column(c))
        t = key.type
        if pa.types.is_boolean(t):
            key = key.cast(pa.int8())
        elif not (pa.types.is_integer(t) or pa.types.is_temporal(t)):
            return None
        if key.null_count:
            key = key.fill_null(0)
        arrays.append(_whole_numbers(key))
    return arrays


def _whole_numbers(key: pa.Array) -> np.ndarray:
    """An integer or temporal key without nulls as int64: hash input for partition
    ids and group codes."""
    if pa.types.is_time(key.type):
        # (NumPy has no type for a time of day)
        key = key.view(pa.int32() if pa.types.is_time32(key.type) else pa.int64())
    values = selection_to_numpy(key)
    if values.dtype.kind == "M":
        return values.view(np.int64)
    return values.astype(np.int64, copy=False)


def _combine_partition_keys(key_arrays: list[np.ndarray]) -> np.ndarray:
    """Combine int64 key arrays into one uint64 partition key per row.

    Collisions are harmless: a tuple always maps to one value, so a group never
    splits across buckets; distinct tuples colliding only co-locate groups.
    """
    comb = key_arrays[0].astype(np.uint64)
    for a in key_arrays[1:]:
        comb = comb * np.uint64(1000003) + a.astype(np.uint64)
    return comb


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
        return [np.ascontiguousarray(_whole_numbers(chunked))]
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
            ch = unsliced(ch)
        if ch.null_count:
            return None
        t = ch.type
        if is_text_type(t):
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

    # text costs by its bytes: 200K search phrases hash in 6 ms on one core
    min_rows = (
        gates.PARALLEL_FACTORIZE_MIN_ROWS
        if strings
        else gates.PARALLEL_GROUPBY_MIN_ROWS
    )
    if parallel and n >= min_rows:
        nt, pool = threads_for(n, min_rows), groupby_pool()
        if strings and nt == usable_cores():
            # hashing text keeps a core busy, so its second thread is of use
            nt = thread_count()
            pool = shared_pool("lazy-groupby-text", workers=nt)
        cuts = np.linspace(0, n, nt + 1).astype(np.int64).tolist()
        list(pool.map(lambda span: hash_range(*span), itertools.pairwise(cuts)))
    else:
        hash_range(0, n)
    return acc, acc2


def _hashes_by_bucket(
    acc: np.ndarray, acc2: np.ndarray, n_buckets: int
) -> tuple[np.ndarray, np.ndarray]:
    """The hashes of the rows and the rows, ``(acc, acc2, row)``, by a bucket of
    ``acc``, in row order within a bucket, and where the buckets begin and end.
    Row chunks are counted and scattered side by side: each chunk's rows go to slots
    after the earlier chunks' rows of the same bucket."""
    from pandas._libs.lazy_groupby import (
        partition_counts,
        scatter_hashes,
    )

    records = np.empty((len(acc), 3), dtype=np.uint64)

    def count(lo: int, hi: int, shift: int, counts: np.ndarray) -> None:
        partition_counts(acc, lo, hi, shift, counts)

    def scatter(lo: int, hi: int, shift: int, starts: np.ndarray) -> None:
        scatter_hashes(acc, acc2, lo, hi, shift, starts, records)

    return records, _scattered(len(acc), n_buckets, count, scatter)


def _scattered(
    n: int,
    n_buckets: int,
    count: Callable[[int, int, int, np.ndarray], None],
    scatter: Callable[[int, int, int, np.ndarray], None],
) -> np.ndarray:
    """Scatter ``n`` rows to buckets and return where the buckets begin and end.
    ``count(lo, hi, shift, counts)`` counts the rows ``lo..hi-1`` of each bucket;
    ``scatter(lo, hi, shift, starts)`` puts them at the slots from ``starts`` on."""
    shift = 64 - (n_buckets.bit_length() - 1)
    n_chunks = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    step = max(-(-n // n_chunks), 1)
    spans = [(lo, min(n, lo + step)) for lo in range(0, n, step)]
    counts = np.zeros((len(spans), n_buckets), dtype=np.int64)
    run = groupby_pool().map if len(spans) > 1 else map
    list(run(lambda c: count(*spans[c], shift, counts[c]), range(len(spans))))
    off = np.zeros(n_buckets + 1, dtype=np.int64)
    np.cumsum(counts.sum(axis=0), out=off[1:])
    # chunk c's first slot in bucket b: the bucket's start plus the rows
    # of b in the chunks before c
    starts = off[:-1] + np.cumsum(counts, axis=0) - counts
    list(run(lambda c: scatter(*spans[c], shift, starts[c]), range(len(spans))))
    return off


def _factorize_from_classified(
    int_like: list[tuple[str, np.ndarray]],
    strings: list[tuple[str, tuple[np.ndarray, ...]]],
    n: int,
    rows: np.ndarray | None = None,
    ordered: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factorize a classified mixed key into dense int64 codes in parallel.

    Returns (codes int64[n], reps int64[n_groups], sizes int64[n_groups]).
    ``reps[c]`` is the first row whose key equals group ``c`` (to recover the real
    key values), ``sizes[c]`` its number of rows. Groups are exact
    (128-bit key hash; see lazy_dev/docs/STRING_HASH_AGGREGATE_KERNEL.md),
    numbered by first appearance if ``ordered``.
    With ``rows`` the ``n`` keys are those at ``rows`` (``_combined_key_hash``)
    and ``reps`` are positions in ``rows``.
    """
    from pandas._libs.lazy_groupby import (
        bucket_factorize,
        codes_at_rows,
        numbers_of_groups,
    )

    acc, acc2 = _combined_key_hash(int_like, strings, n, parallel=True, rows=rows)
    nb = _n_buckets(n)
    records, off = _hashes_by_bucket(acc, acc2, nb)
    del acc, acc2
    spans = list(itertools.pairwise(off.tolist()))
    of_records = np.empty(n, dtype=np.int64)

    def fac(span: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray]:
        return bucket_factorize(records, *span, of_records)

    pool = groupby_pool()
    parts = list(pool.map(fac, spans))
    n_groups = sum(ng for ng, _, _ in parts)
    codes = np.empty(n, dtype=np.int64)
    if ordered:
        reps, begins = _in_order([firsts for _, firsts, _ in parts], n)
        sizes = np.empty(n_groups, dtype=np.int64)
    else:
        # (a group's number in its bucket, after the buckets before)
        reps = np.concatenate([firsts for _, firsts, _ in parts])
        sizes = np.concatenate([counts for _, _, counts in parts])
        bases = np.cumsum([0, *(ng for ng, _, _ in parts)]).tolist()

    def place(b: int) -> None:
        ng, firsts, counts = parts[b]
        if ordered:
            of_groups = np.empty(ng, dtype=np.int64)
            numbers_of_groups(firsts, counts, begins, of_groups, sizes)
        else:
            of_groups = np.arange(bases[b], bases[b + 1], dtype=np.int64)
        codes_at_rows(records, *spans[b], of_records, of_groups, codes)

    list(pool.map(place, range(nb)))
    return codes, reps, sizes


def _in_order(parts: list[np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows in ``parts``, each one of ``n``, ascending, and for every row how many
    of them come before it."""
    from pandas._libs.lazy_groupby import (
        mark_rows,
        number_marked,
    )

    pool = groupby_pool()
    marks = np.zeros(n, dtype=np.uint8)
    list(pool.map(lambda rows: mark_rows(rows, marks), parts))
    cuts = _cuts(n, n)
    spans = list(itertools.pairwise(cuts))
    counts = pool.map(lambda span: np.count_nonzero(marks[slice(*span)]), spans)
    before = np.cumsum([0, *counts]).tolist()
    rows = np.empty(before[-1], dtype=np.int64)
    numbers = np.empty(n, dtype=np.int64)

    def number(i: int) -> None:
        number_marked(marks, *spans[i], before[i], numbers, rows)

    list(pool.map(number, range(len(spans))))
    return rows, numbers


def _n_buckets(n: int) -> int:
    """The buckets, a power of two, that ``n`` rows are factorized in."""
    if n >= gates.BALANCED_BUCKETS_MIN_ROWS:
        # (small enough for their tables to stay in the cache)
        fitting = 1 << (n // gates.BUCKET_ROWS).bit_length()
        most = gates.MOST_FACTORIZE_BUCKETS
        return min(max(fitting, gates.PARALLEL_GROUPBY_BUCKETS), most)
    # one bucket a thread for fewer rows: sixteen small buckets cost more in
    # hand-offs and table set-up than they gain in balance (q31's 200K kept
    # rows: 2.2 -> 1.2 ms)
    threads = max(threads_for(n, gates.PARALLEL_FACTORIZE_MIN_ROWS), 1)
    n_threads = min(gates.PARALLEL_GROUPBY_BUCKETS, threads)
    return 1 << (n_threads.bit_length() - 1)


def _cuts(n: int, n_rows: int) -> list[int]:
    """Where ``n`` items are cut into one part for each thread, for a group-by over
    ``n_rows`` rows."""
    threads = max(threads_for(n_rows, gates.PARALLEL_FACTORIZE_MIN_ROWS), 1)
    return np.linspace(0, n, threads + 1).astype(np.int64).tolist()


# Rows with the key of the row before are not hashed again, where a sample has at
# most this share of others
_RUNS_PAY = 0.6
_RUN_SAMPLES = 16
_RUN_SAMPLE_ROWS = 1024


def _key_runs(ints: list[np.ndarray], strings: list[Any], n: int) -> np.ndarray | None:
    """Where the runs of equal keys among ``n`` rows start; None when they are
    short. ``ints`` and ``strings`` (offsets, bytes) are the key columns."""
    from pandas._libs.lazy_groupby import key_run_starts

    def starts(rows: tuple[int, int]) -> np.ndarray:
        found = np.empty(rows[1] - rows[0], dtype=np.int64)
        return found[: key_run_starts(ints, strings, *rows, found)]

    step = max(n // _RUN_SAMPLES, _RUN_SAMPLE_ROWS)
    seen = new = 0
    for lo in range(0, n, step):
        hi = min(lo + _RUN_SAMPLE_ROWS, n)
        seen += hi - lo
        new += len(starts((lo, hi)))
    if not n or new > _RUNS_PAY * seen:
        return None
    cuts = _cuts(n, n)
    return np.concatenate(list(groupby_pool().map(starts, itertools.pairwise(cuts))))


def coded_by_runs(sample: list[ArrayLike], n: int) -> bool:
    """Whether the keys of a group-by over ``n`` rows, such as the rows ``sample``,
    would be hashed together, a run of equal ones at once."""
    wide = False
    new = np.zeros(max(len(sample[0]) - 1, 0), dtype=bool)
    for key in sample:
        if isinstance(key, np.ndarray):
            if key.dtype.kind not in "iu" or key.dtype == np.dtype("uint64"):
                return False
            least, most = min_max(key)
            wide = wide or most - least + 1 > max(4 * n, 1 << 16)
            new |= key[1:] != key[:-1]
            continue
        if key.null_count or not is_text_type(key.type):
            return False
        arr = one_chunk(key)
        wide = wide or pc.sum(pc.binary_length(arr)).as_py() > len(arr)
        differs = pc.not_equal(arr.slice(1), arr.slice(0, len(new)))
        new |= differs.to_numpy(zero_copy_only=False)
    return wide and bool(np.count_nonzero(new) <= _RUNS_PAY * len(new))


def _codes_at_runs(codes: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """The ``codes`` of runs of rows, for each of the ``n`` rows."""
    from pandas._libs.lazy_groupby import codes_of_runs

    out = np.empty(n, dtype=np.int64)
    cuts = _cuts(len(starts), n)

    def fill(runs: tuple[int, int]) -> None:
        codes_of_runs(codes, starts, *runs, out)

    list(groupby_pool().map(fill, itertools.pairwise(cuts)))
    return out


def _key_codes(
    int_like: list[tuple[str, np.ndarray]],
    strings: list[tuple[str, tuple[np.ndarray, ...]]],
    n: int,
    ordered: bool,
) -> tuple[np.ndarray, int]:
    """Group ids of the key tuples of ``n`` rows, by first appearance if ``ordered``,
    and how many there are. The groups' first rows are remembered
    (``known_first_rows``)."""
    starts = _key_runs([a for _, a in int_like], [b for _, b in strings], n)
    if starts is None:
        codes, reps, sizes = _factorize_from_classified(
            int_like, strings, n, ordered=ordered
        )
        _remember_groups(codes, reps, sizes)
        return codes, len(reps)
    m = len(starts)
    at_runs = [(name, parallel_index(arr, starts)) for name, arr in int_like]
    codes, reps, _ = _factorize_from_classified(at_runs, strings, m, starts, ordered)
    out = _codes_at_runs(codes, starts, n)
    _remember_groups(out, starts[reps], None)
    return out, len(reps)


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
    if not any(is_text_type(schema.field(c).type) for c in group_cols):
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
    if distinct_count(sacc) / len(sacc) < gates.PARALLEL_GROUPBY_MIN_RATIO:
        return None

    # Gate passed: classify the full columns once and factorize.
    cls = _classify_group_keys(sub)
    if cls is None:
        return None
    int_like, strings = cls
    if not strings:
        return None
    codes, reps, _ = _factorize_from_classified(int_like, strings, n)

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


def _dense_value_codes(v: np.ndarray) -> tuple[np.ndarray, int]:
    """(int64 codes, -1 for missing; code space) for a NumPy column: offset
    codes for a small-range int column, the parallel factorize for a wide
    one, else ``pd.factorize``."""
    if v.dtype.kind in "iu" and len(v) and v.dtype != np.dtype("uint64"):
        ends = min_max_within(v, max(4 * len(v), 1 << 16))
        if ends is not None:
            return as_int64(v, less=ends[0]), ends[1] - ends[0] + 1
        wide = as_int64(v)
        if _parallel_factorize_fits(wide):
            return _parallel_factorize(wide, ordered=False)
    import pandas as pd

    codes, uniques = pd.factorize(v, sort=False)  # NaN/None/NaT -> -1
    return codes.astype(np.int64, copy=False), len(uniques)


_EARLY_EXIT_SORT_CHECK = frozenset(
    np.dtype(t)
    for t in (np.int64, np.int32, np.int16, np.int8, np.uint32, np.uint16, np.uint8)
)


def min_max(keys: np.ndarray) -> tuple[int, int]:
    """Smallest and largest of a non-empty NumPy int column, per row chunk
    on the pool when long (NumPy's reductions give up the GIL; both of 2M
    int64 rows take 1.1 ms on one thread)."""

    def part(lo: int, hi: int) -> tuple[int, int]:
        return int(keys[lo:hi].min()), int(keys[lo:hi].max())

    parts = in_parts(len(keys), part, gates.PARALLEL_GROUPBY_MIN_ROWS, groupby_pool)
    return min(p[0] for p in parts), max(p[1] for p in parts)


_RANGE_SAMPLE = 1024


def min_max_within(keys: np.ndarray, most: int) -> tuple[int, int] | None:
    """``min_max`` if there are at most ``most`` numbers from the one to the other;
    a sample often shows that there are more."""
    if len(keys) > 4 * _RANGE_SAMPLE:
        sample = keys[:: len(keys) // _RANGE_SAMPLE]
        if int(sample.max()) - int(sample.min()) >= most:
            return None
    least, largest = min_max(keys)
    return (least, largest) if largest - least < most else None


_SORTED_SAMPLE = 1024


def _is_sorted(arr: np.ndarray) -> bool:
    """Whether a NumPy array is non-decreasing (one cheap pass). Ints stop
    at the first step down (Cython), without a row-sized temporary."""
    if arr.dtype.kind in "mM" and arr.ndim == 1 and arr.dtype.itemsize == 8:
        # on the ticks (NaT the smallest: sorted only when it leads, which
        # the callers check)
        arr = arr.view(np.int64)
    if arr.dtype in _EARLY_EXIT_SORT_CHECK and arr.ndim == 1:
        from pandas._libs.lazy_groupby import nondecreasing

        if len(arr) > _SORTED_SAMPLE and not nondecreasing(arr[:_SORTED_SAMPLE]):
            return False  # (no other thread is woken for it)
        # (each part reads the last row of the one before too)
        parts = in_parts(
            len(arr),
            lambda lo, hi: bool(nondecreasing(arr[max(lo - 1, 0) : hi])),
            gates.PARALLEL_GROUPBY_MIN_ROWS,
            groupby_pool,
        )
        return all(parts)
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
    least, most = min_max(ticks)
    if least == np.iinfo(np.int64).min:
        return None  # NaT
    step = int(np.gcd.reduce(ticks[:256] - least))
    if step <= 1:
        return None
    space = (most - least) // step + 1
    if space > max(4 * n, 1 << 16):
        return None
    ticks = np.ascontiguousarray(ticks)
    if not ordered:
        from pandas._libs.lazy_fused_agg import stepped_slots

        slots = np.empty(n, dtype=np.int64)
        if not stepped_slots(ticks, least, step, slots):
            return None  # a value off the sample's step
        return slots, space
    from pandas._libs.lazy_groupby import first_appearance_stepped_codes

    found = first_appearance_stepped_codes(ticks, least, step, space)
    if found is None:
        return None  # a value off the sample's step
    codes, n_groups, reps = found
    # (the group-by then skips its first-row scan)
    _remember_groups(codes, reps, None)
    return codes, n_groups


def _run_codes(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """First-appearance codes of a sorted (clustered) array: first appearance
    is ascending order, so a row's code is its run index. No scatter, argsort
    or gather. Returns (codes, n_runs)."""
    n = len(arr)
    codes = np.empty(n, dtype=np.int64)
    codes[0] = 0
    ends: dict[int, int] = {}

    def count(lo: int, hi: int) -> None:
        first = max(lo, 1)
        part = codes[lo:hi]
        np.not_equal(
            arr[first:hi],
            arr[first - 1 : hi - 1],
            out=codes[first:hi],
            casting="unsafe",
        )
        np.cumsum(part, out=part)
        ends[lo] = int(part[-1])

    # each part from 0 on, then those before it are added
    in_parts(n, count, threads.SLICED_MIN_ROWS)
    begins = sorted(ends)
    totals = np.cumsum([0, *(ends[lo] for lo in begins)]).tolist()
    before = dict(zip(begins, totals[:-1], strict=True))

    def add(lo: int, hi: int) -> None:
        codes[lo:hi] += before[lo]

    if len(ends) > 1:
        in_parts(n, add, threads.SLICED_MIN_ROWS)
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
    # (several threads need no longer prefix: ``_ordered_on_threads``)
    long = () if threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS) > 2 else (1 << 18,)
    for m in (4096, *long):
        prefix = raw[: min(m, n)]
        values, first = np.unique(prefix, return_index=True)
        k = len(values)
        if k > _SMALL_SPACE_MAX_GROUPS:
            return None
        remap = np.full(space, -1, dtype=np.int64)
        remap[values[np.argsort(first, kind="stable")]] = np.arange(k, dtype=np.int64)
        codes = taken(remap, raw)
        if m >= n or not any_missing(codes):
            return codes, k
    return None  # values keep appearing late: the scatter path is cheaper


_DENSE_CODE_DTYPES = frozenset(
    np.dtype(t) for t in (np.int64, np.uint32, np.uint16, np.uint8)
)


def _ordered_on_threads(
    keys: np.ndarray, kmin: int, space: int
) -> tuple[np.ndarray, int] | None:
    """Codes in order of first appearance for whole numbers from ``kmin`` on (smaller
    ones are missing keys), and how many: the first row of each number, then each row's
    code. None if one pass over the rows by one thread is as good."""
    from pandas._libs.lazy_groupby import (
        codes_in_table,
        first_row_of_codes,
    )

    n = len(keys)
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if (
        nt < 3
        or on_engine_thread()
        or n < gates.PARALLEL_GROUPBY_MIN_ROWS
        or space * nt * _ROWS_PER_PLACE > n
        or keys.dtype.kind not in "iu"
        or keys.dtype == np.uint64
        or not keys.flags.c_contiguous
    ):
        return None
    none = np.iinfo(np.uint32).max

    def first_rows(lo: int, hi: int) -> tuple[np.ndarray, bool]:
        table = np.full(space, none, dtype=np.uint32)
        return table, first_row_of_codes(keys, lo, hi, kmin, table)

    tables, missing = zip(
        *in_parts(n, first_rows, gates.PARALLEL_GROUPBY_MIN_ROWS), strict=True
    )
    first = np.minimum.reduce(tables)
    present = np.flatnonzero(first != none)
    order = np.argsort(first[present], kind="stable")
    codes_of = np.full(space, -1, dtype=np.int64)
    codes_of[present[order]] = np.arange(len(present))
    codes = np.empty(n, dtype=np.int64)
    in_parts(
        n,
        lambda lo, hi: codes_in_table(keys, lo, hi, kmin, codes_of, codes),
        gates.PARALLEL_GROUPBY_MIN_ROWS,
    )
    if not any(missing):
        # (the group-by then skips its first-row scan)
        _remember_groups(codes, first[present[order]].astype(np.int64), None)
    return codes, len(present)


# The fewest rows for each place in the threads' tables of ``_ordered_on_threads``
_ROWS_PER_PLACE = 2


def _first_appearance_remap(raw: np.ndarray, space: int) -> tuple[np.ndarray, int]:
    """Map dense codes ``raw`` (0..space-1, -1 missing) to first-appearance
    order. Returns (codes, n_present). O(n) with a ``space``-sized table."""
    n = len(raw)
    if raw.dtype.kind == "u":
        valid = None  # unsigned codes have no -1 (missing) entries
        all_valid = True
    else:
        all_valid = not any_missing(raw)
        valid = None if all_valid else raw >= 0
    if all_valid and _is_sorted(raw):
        return _run_codes(raw)
    if all_valid and space <= _SMALL_SPACE:
        res = _small_space_remap(raw, space)
        if res is not None:
            return res
    found = _ordered_on_threads(raw, 0, space)
    if found is not None:
        return found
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
        return taken(remap, raw), len(present)
    assert valid is not None
    return np.where(valid, remap[np.where(valid, raw, 0)], -1), len(present)


# Arrow buffers are immutable, so whether a chunk is all one-byte strings is
# cached by its buffers (the entry holds them, so an address cannot be
# reused while cached). Repeated queries on one frame skip the offsets scan.
# (queries collected on several threads at once share these small caches:
# an eviction must not pop what another thread popped first)
_CACHES_LOCK = threading.Lock()


def _keep(cache: dict[Any, Any], key: Hashable, value: object, size: int) -> None:
    """Put ``key`` in ``cache``, first dropping its oldest entry when it
    holds ``size``."""
    with _CACHES_LOCK:
        if len(cache) >= size:
            cache.pop(next(iter(cache)), None)
        cache[key] = value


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
        _keep(_BYTE_CODES_CACHE, key, (bufs, part), _BYTE_CODES_CACHE_SIZE)
        if part is None:
            return None
        parts.append(part)
    if not parts:
        return None  # a column of no chunks
    return joined(parts)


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
    _keep(
        _PRESENT_BYTES, id(codes), (weakref.ref(codes), present), _BYTE_CODES_CACHE_SIZE
    )
    return present


def _chunk_byte_codes(ch: pa.Array, bufs: list[Any]) -> np.ndarray | None:
    """One chunk's uint8 codes if every value is exactly one byte, else None."""
    off_dt = np.int64 if pa.types.is_large_string(ch.type) else np.int32
    offsets = np.frombuffer(bufs[1], dtype=off_dt, count=ch.offset + len(ch) + 1)
    offs = offsets[ch.offset : ch.offset + len(ch) + 1]
    if any_row(len(ch), lambda lo, hi: np.diff(offs[lo : hi + 1]) != 1):
        return None  # not every value is exactly one byte
    start, stop = int(offs[0]), int(offs[-1])
    return np.frombuffer(bufs[2], dtype=np.uint8)[start:stop]


def _parallel_factorize_fits(keys: np.ndarray) -> bool:
    """Whether ``_parallel_factorize`` takes ``keys`` and pays for them."""
    return (
        keys.dtype == np.int64
        and keys.flags.c_contiguous
        and len(keys) >= gates.PARALLEL_FACTORIZE_MIN_ROWS
        and thread_count() > 1
        and not on_engine_thread()
    )


def _parallel_factorize(
    keys: np.ndarray,
    ordered: bool = True,
    counted: bool = False,
    runs: tuple[np.ndarray, int] | None = None,
) -> tuple[np.ndarray, int]:
    """First-appearance codes of contiguous int64 ``keys`` and the number
    of distinct keys, with each thread hashing the keys of its own part
    (``pd.factorize`` on one core: 14 of TPC-H q3's 100 ms at SF-10, for
    305K joined rows).

    Each part ranks its keys in its own order of first appearance and
    reports the rows where they first appear; a key's code is the number
    of first appearances before its own. Without ``ordered`` the codes are
    dense but in no particular order (the parts one after another), which
    skips ranking the parts' first rows. With ``counted`` the caller reads only
    the groups' first rows and sizes, and there may be no codes (an empty array).
    ``runs``: each key stands for a run of rows (where the runs start, and the number
    of rows), which the groups' sizes count."""
    from pandas._libs.lazy_groupby import (
        factorize_part_i8,
        merge_ranks_of_run,
        remap_rows_i8,
    )

    n = len(keys)
    starts = _key_runs([keys], [], n) if runs is None else None
    if starts is not None:
        of_runs, n_groups = _parallel_factorize(
            parallel_index(keys, starts), ordered, counted, runs=(starts, n)
        )
        known = _known_groups(of_runs)
        assert known is not None
        no_codes = np.empty(0, dtype=np.int64)
        codes = no_codes if counted else _codes_at_runs(of_runs, starts, n)
        _remember_groups(codes, taken(starts, known[0]), known[1])
        return codes, n_groups
    least = _least_of_many_small(keys) if runs is None else None
    if least is not None:
        codes, reps, sizes = _factorize_small(keys, least, ordered, not counted)
        _remember_groups(codes, reps, sizes)
        return codes, len(reps)
    nt = max(threads_for(n, gates.PARALLEL_FACTORIZE_MIN_ROWS), 1)
    codes = np.empty(n, dtype=np.int64)
    pool = groupby_pool()
    found = list(
        pool.map(
            lambda p: factorize_part_i8(keys, p, nt, codes, *(runs or ())), range(nt)
        )
    )
    firsts = [f for f, _ in found]
    # a part's ranks over all parts: from the parts' first rows (each in
    # increasing order) instead of a cumulative sum over every row
    bounds = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum([len(f) for f in firsts], out=bounds[1:])
    merged = as_int64(joined(firsts))
    if ordered:
        ranks = np.empty(len(merged), dtype=np.int64)
        # each thread ranks its own part's first rows against the other parts'
        list(
            pool.map(lambda p: merge_ranks_of_run(merged, bounds, ranks, p), range(nt))
        )
    else:
        ranks = row_numbers(len(merged))
    if counted:
        codes = np.empty(0, dtype=np.int64)
    else:
        # each thread turns its share of the rows' ranks into codes
        cuts = np.linspace(0, n, nt + 1).astype(np.int64)
        list(
            pool.map(
                lambda p: remap_rows_i8(
                    keys, int(cuts[p]), int(cuts[p + 1]), codes, ranks, bounds
                ),
                range(nt),
            )
        )
    # each group's first row and size are known here: kept for the group-by
    reps, sizes = merged, joined([s for _, s in found])
    if ordered:
        reps, sizes = np.empty_like(reps), np.empty_like(sizes)
        put(reps, ranks, merged)
        put(sizes, ranks, joined([s for _, s in found]))
    _remember_groups(codes, reps, sizes)
    return codes, len(merged)


# Keys go through ``_factorize_small`` if this share of a sample of rows have a key
# of their own: about 200,000 groups and more, whose table a cache does not hold
_MOST_ALONE = 0.98
_ALONE_SAMPLE = 8192
# Rows whose groups fit a table in the cache, and buckets for each task
_SMALL_KEY_ROWS = 1 << 14
_MOST_SMALL_KEY_BUCKETS = 512
_SMALL_KEY_TASKS = 16


def _small_key_bucket_bits(n: int) -> int:
    fitting = 1 << (n // _SMALL_KEY_ROWS).bit_length()
    n_buckets = min(max(fitting, _SMALL_KEY_TASKS), _MOST_SMALL_KEY_BUCKETS)
    return n_buckets.bit_length() - 1


def _least_of_many_small(keys: np.ndarray) -> int | None:
    """The smallest of ``keys`` if ``_factorize_small`` takes them and is faster:
    many rows, very many groups, and a range that fits 32 bits and those that tell the
    buckets apart."""
    n = len(keys)
    if not max(gates.SMALL_KEYS_MIN_ROWS, 1) <= n < 1 << 32:
        return None
    sample = keys[:: max(n // _ALONE_SAMPLE, 1)]
    if len(np.unique(sample)) < _MOST_ALONE * len(sample):
        return None
    ends = min_max_within(keys, 1 << 32 + _small_key_bucket_bits(n))
    return None if ends is None else ends[0]


def _factorize_small(
    keys: np.ndarray, least: int, ordered: bool, coded: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``_factorize_from_classified`` for int64 ``keys`` in the range of
    ``_least_of_many_small``: what the bucket leaves open of a key is one number with
    its row, so a row is moved to its bucket and compared there without reading
    ``keys`` again. The codes are empty if not ``coded``."""
    from pandas._libs.lazy_groupby import (
        codes_of_small_keys,
        count_small_keys,
        factorize_small_keys,
        numbers_of_groups,
        scatter_small_keys,
    )

    n = len(keys)
    n_buckets = 1 << _small_key_bucket_bits(n)
    records = np.empty(n, dtype=np.uint64)

    def count(lo: int, hi: int, shift: int, counts: np.ndarray) -> None:
        count_small_keys(keys, least, lo, hi, shift, counts)

    def scatter(lo: int, hi: int, shift: int, starts: np.ndarray) -> None:
        scatter_small_keys(keys, least, lo, hi, shift, starts, records)

    off = _scattered(n, n_buckets, count, scatter)
    step = n_buckets // _SMALL_KEY_TASKS
    tasks = [(b, b + step) for b in range(0, n_buckets, step)]
    of_records = np.empty(n if coded else 0, dtype=np.int32)
    pool = groupby_pool()

    def fac(task: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        return factorize_small_keys(records, off, task[0], task[1], of_records)

    parts = list(pool.map(fac, tasks))
    if ordered:
        reps, begins = _in_order([firsts for firsts, _ in parts], n)
        sizes = np.empty(len(reps), dtype=np.int64)
    else:
        reps = np.concatenate([firsts for firsts, _ in parts])
        sizes = np.concatenate([counts for _, counts in parts])
        bases = np.cumsum([0, *(len(firsts) for firsts, _ in parts)]).tolist()
    codes = np.empty(n if coded else 0, dtype=np.int64)

    def place(i: int) -> None:
        firsts, counts = parts[i]
        if ordered:
            of_groups = np.empty(len(firsts), dtype=np.int64)
            numbers_of_groups(firsts, counts, begins, of_groups, sizes)
        else:
            of_groups = np.arange(bases[i], bases[i + 1], dtype=np.int64)
        if coded:
            lo, hi = (int(off[b]) for b in tasks[i])
            codes_of_small_keys(records, lo, hi, of_records, of_groups, codes)

    if coded or ordered:
        list(pool.map(place, range(len(tasks))))
    return codes, reps, sizes


# Each group's first row (and row count, when known) for code arrays whose
# coding found them on the way (``_parallel_factorize``,
# ``_stepped_tick_codes``), by the array's id: a scan for the first rows and
# a bincount of 280K groups cost 3 ms each on 2M rows.
# Weakly held, so an entry dies with its code array, which is made read-only
# so that what is kept cannot go stale.
_KNOWN_GROUPS: dict[
    int, tuple[weakref.ref[np.ndarray], np.ndarray, np.ndarray | None]
] = {}
_KNOWN_GROUPS_SIZE = 8


def _remember_groups(
    codes: np.ndarray, reps: np.ndarray, sizes: np.ndarray | None
) -> None:
    """Keep the groups' first rows (and sizes) found while coding a key.
    Only codes of every row, none -1, are remembered (``known_complete``
    relies on it); they are made read-only, so a later -1 makes a new
    array."""
    codes.flags.writeable = False
    _keep(
        _KNOWN_GROUPS, id(codes), (weakref.ref(codes), reps, sizes), _KNOWN_GROUPS_SIZE
    )


def _known_groups(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    hit = _KNOWN_GROUPS.get(id(codes))
    if hit is not None and hit[0]() is codes:
        return hit[1], hit[2]
    return None


def known_first_rows(codes: np.ndarray) -> np.ndarray | None:
    """Each group's first row for ``codes`` when their coding found them."""
    hit = _known_groups(codes)
    return None if hit is None else hit[0]


def known_complete(codes: np.ndarray) -> bool:
    """Are ``codes`` known to give every row a group (no -1), from their
    coding? (Comparing 2M codes with 0 reads 16 MB.)"""
    return _known_groups(codes) is not None


def known_group_sizes(codes: np.ndarray) -> np.ndarray | None:
    """Each group's row count for ``codes`` when their coding found them."""
    hit = _known_groups(codes)
    return None if hit is None else hit[1]


# Arrow's dictionary encode is one thread; long text keys (URLs, titles) are
# coded faster by hashing row ranges in parallel. Short keys are not.
_HASHED_STRING_KEY_MIN_BYTES = 24


def _hashed_string_key_codes(
    arr: pa.Array | pa.ChunkedArray,
    ordered: bool,
    min_bytes: int = _HASHED_STRING_KEY_MIN_BYTES,
) -> tuple[np.ndarray, int] | None:
    """Codes of a text key of at least ``min_bytes`` a row from the parallel hash
    factorize; None when the key is small or short, or threads are not free."""
    n = len(arr)
    if (
        n < gates.PARALLEL_FACTORIZE_MIN_ROWS
        or thread_count() <= 1
        or on_engine_thread()
        or arr.nbytes < min_bytes * n
    ):
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    missing = missing_values(arr)
    if missing is not None:
        # (each is coded as the text that its row has, then as missing)
        _, *parts = arr.buffers()
        arr = pa.Array.from_buffers(arr.type, n, [None, *parts], 0, arr.offset)
    buffers = _hash_str_buffers(arr)
    if buffers is None:
        return None
    codes, k = _key_codes([], [("key", buffers)], n, ordered and missing is None)
    if missing is None:
        return codes, k
    codes = where(missing, -1, codes)
    return _first_appearance_remap(codes, k) if ordered else (codes, k)


def hashed_text_distinct_count(arr: pa.Array | pa.ChunkedArray) -> int | None:
    """Distinct values of a null-free text column from its 128-bit row
    hashes (exact, as for the group-by's codes), counted on threads by
    hash: no codes, no partition of the rows (SearchPhrase, 2M rows: the
    codes cost three passes and a scatter). None when not taken."""
    n = len(arr)
    nt = threads_for(n, gates.PARALLEL_FACTORIZE_MIN_ROWS)
    if (
        n < gates.PARALLEL_FACTORIZE_MIN_ROWS
        or arr.null_count
        or nt <= 1
        or on_engine_thread()
    ):
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    buffers = _hash_str_buffers(arr)
    if buffers is None:
        return None
    from pandas._libs.lazy_groupby import hash_pairs_distinct_part

    acc, acc2 = _combined_key_hash([], [("key", buffers)], n, parallel=True)
    return sum(
        groupby_pool().map(
            lambda part: hash_pairs_distinct_part(acc, acc2, part, nt), range(nt)
        )
    )


# Rows of a late text key sampled to judge its length
_LATE_KEY_SAMPLE = 1024


def late_text_key_codes(
    column: object, ordered: bool = True
) -> tuple[np.ndarray, int, np.ndarray] | None:
    """``_hashed_string_key_codes`` of a text key not gathered yet (a
    ``LateColumn``: the rows a filter kept), hashed where its strings lie
    (q14: 200K search phrases, 11.7 MB, never copied). Returns (codes,
    number of groups, each group's first position); None when the key is
    not plain long text without nulls, or threads are not free."""
    if type(column) is not LateColumn:
        return None
    source, rows = column.source, column.rows
    n = len(rows)
    if (
        n < gates.PARALLEL_FACTORIZE_MIN_ROWS
        or isinstance(source, np.ndarray)
        or source.null_count
        or thread_count() <= 1
        or on_engine_thread()
    ):
        return None
    if isinstance(source, pa.ChunkedArray):
        source = unsliced(source)
    buffers = _hash_str_buffers(source)
    if buffers is None:
        return None
    offsets = buffers[0]
    sample = rows[:: max(n // _LATE_KEY_SAMPLE, 1)]
    sampled_bytes = int((offsets[sample + 1] - offsets[sample]).sum())
    if sampled_bytes < _HASHED_STRING_KEY_MIN_BYTES * len(sample):
        return None  # short keys: Arrow's dictionary encode of the gathered rows
    at = rows.astype(np.int64, copy=False)
    codes, reps, _ = _factorize_from_classified([], [("key", buffers)], n, rows=at)
    n_groups = len(reps)
    if not ordered:
        return codes, n_groups, reps
    codes, n_groups = _first_appearance_remap(codes, n_groups)
    first = _first_rows_of_ordered_codes(codes, codes >= 0, True, n_groups)
    return codes, n_groups, first


# Arrow's dictionary encode is one thread (~16 ns a short string). A text
# key of few distinct values is encoded by row slices in parallel past this
# many rows, the slices' small dictionaries merged after; a sample spread
# over the rows tells few from many (for many, the merge costs more than it
# saves)
_SLICED_ENCODE_MIN_ROWS = 300_000
_SLICED_ENCODE_SAMPLE = 4096
_SLICED_ENCODE_MAX_SAMPLED = 512
# Values seen once in the sample, as a share of it: about the chance that
# the next row holds a value the sample has not seen (Good-Turing). Above
# this, the key has many values however few the sample shows (a search
# phrase column empty on 90% of rows: 400 phrases in the sample, 100K in
# all).
_SLICED_ENCODE_MAX_UNSEEN = 0.01
_SAMPLE_PIECES = 8


def _spread_sample(arr: pa.Array | pa.ChunkedArray, size: int) -> pa.Array:
    """About ``size`` rows of ``arr`` from pieces spread evenly over it (the
    first rows alone can all be alike: blank before the filled ones)."""
    n = len(arr)
    piece = max(size // _SAMPLE_PIECES, 1)
    starts = np.unique(np.linspace(0, max(n - piece, 0), _SAMPLE_PIECES).astype(int))
    chunks = [c for lo in starts for c in _chunks_of(arr.slice(int(lo), piece))]
    return pa.concat_arrays(chunks) if chunks else arr.slice(0, 0)


def few_text_values(arr: pa.Array | pa.ChunkedArray) -> bool:
    """Whether a long text column looks to hold few distinct values, from a
    sample spread over its rows."""
    sample = _spread_sample(arr, _SLICED_ENCODE_SAMPLE)
    counts = pc.value_counts(sample).field("counts")
    if len(counts) > _SLICED_ENCODE_MAX_SAMPLED:
        return False
    seen_once = pc.sum(pc.equal(counts, 1)).as_py() or 0
    return seen_once <= _SLICED_ENCODE_MAX_UNSEEN * len(sample)


def few_text_distinct_count(arr: pa.Array | pa.ChunkedArray) -> int | None:
    """The number of distinct non-null values of a long text column that
    looks to hold few: the distinct values of each row slice on the pool,
    then of those (MobilePhoneModel, 2M rows: 3.7 ms, against 13 for codes
    and 9.5 for one Arrow ``unique``). None for a short column, one of many
    values, or busy threads."""
    n = len(arr)
    if (
        n < _SLICED_ENCODE_MIN_ROWS
        or thread_count() <= 1
        or on_engine_thread()
        or not few_text_values(arr)
    ):
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    pool = groupby_pool()
    step = -(-n // threads_for(n, _SLICED_ENCODE_MIN_ROWS))
    parts = list(pool.map(lambda lo: pc.unique(arr.slice(lo, step)), range(0, n, step)))
    return len(pc.unique(pa.concat_arrays(parts))) - (1 if arr.null_count else 0)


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
    if not few_text_values(arr):
        return None
    if isinstance(arr, pa.ChunkedArray):
        arr = unsliced(arr)
    pool = groupby_pool()
    step = -(-n // threads_for(n, _SLICED_ENCODE_MIN_ROWS))

    def encode(lo: int) -> pa.DictionaryArray:
        return pc.dictionary_encode(arr.slice(lo, step))

    parts = list(pool.map(encode, range(0, n, step)))
    merged = pc.dictionary_encode(pa.concat_arrays([p.dictionary for p in parts]))
    to_global = selection_to_numpy(merged.indices).astype(np.int64)
    codes = np.empty(n, dtype=np.int64)
    begins = np.cumsum([0, *(len(p.dictionary) for p in parts)]).tolist()

    def place(i: int) -> None:
        # (one more for a null index, filled as -1)
        lookup = np.append(to_global[begins[i] : begins[i + 1]], -1)
        indices = parts[i].indices
        if indices.null_count:
            indices = indices.fill_null(-1)
        rows = selection_to_numpy(indices)
        np.take(lookup, rows, out=codes[i * step : i * step + len(rows)], mode="wrap")

    list(pool.map(place, range(len(parts))))
    return codes, len(merged.dictionary)


def _chunks_of(arr: pa.Array | pa.ChunkedArray) -> list[pa.Array]:
    return list(arr.chunks) if isinstance(arr, pa.ChunkedArray) else [arr]


def _has_nan(key: np.ndarray) -> bool:
    return any_row(len(key), lambda lo, hi: np.isnan(key[lo:hi]))


def _as_whole_numbers(key: np.ndarray) -> np.ndarray | None:
    """A key as whole numbers that are equal where its values are; None if some are
    missing, or the type has none."""
    if key.dtype.kind in "iu":
        return None if key.dtype == np.dtype("uint64") else key
    if key.dtype.kind == "b":
        return key.view(np.uint8)
    if key.dtype.kind == "f" and key.dtype.itemsize == 8:
        if _has_nan(key):
            return None
        # (with -0.0 as 0.0)
        numbers = by_slices(len(key), key.dtype, lambda lo, hi: key[lo:hi] + 0.0)
        return numbers.view(np.int64)
    if key.dtype.kind in "mM":
        numbers = np.ascontiguousarray(key).view(np.int64)
        return None if min_max(numbers)[0] == np.iinfo(np.int64).min else numbers
    return None


# Keys from which on one word is made of them: two hashes of a few cost no more
_WORD_MIN_COLUMNS = 6


def _one_word(keys: list[ArrayLike]) -> np.ndarray | None:
    """Many keys of whole numbers as one, with one table for it: SQL has two for each
    column that may have missing values. None for few keys, for other kinds or missing
    values, and if there are very many groups, which are parted by a hash first."""
    numbers = [key for key in keys if isinstance(key, np.ndarray)]
    if len(numbers) < max(len(keys), _WORD_MIN_COLUMNS):
        return None
    n = len(numbers[0])
    sample = in_one_word([key[:: max(n // _ALONE_SAMPLE, 1)] for key in numbers])
    if sample is None or len(np.unique(sample)) >= _MOST_ALONE * len(sample):
        return None
    if any(key.dtype.kind == "f" and _has_nan(key) for key in numbers):
        return None
    word = in_one_word(numbers)
    return None if word is None else word.view(np.int64)


def _hashed_key_tuple_codes(
    keys: list[ArrayLike], n: int, ordered: bool = True, counted: bool = False
) -> tuple[np.ndarray, int] | None:
    """First-appearance group ids of several keys from ONE parallel hash
    factorize of the key tuple, in place of coding each key and combining
    the codes (one hash table a key, then one more for the tuple). Not
    ``ordered``: the ids as the hash buckets number them, their groups'
    first rows remembered (``known_first_rows``).

    Taken when a key is wide (an int range too large to address directly, or
    text longer than a byte), where the per-key codes each cost a hash table.
    None when the keys are few, small, hold nulls or are of another kind.
    Whole numbers may go as one word (``counted``: see ``_parallel_factorize``)."""
    if (
        len(keys) < 2
        or n < gates.PARALLEL_FACTORIZE_MIN_ROWS
        or thread_count() <= 1
        or on_engine_thread()
    ):
        return None
    word = _one_word(keys)
    if word is not None:
        return _parallel_factorize(word, ordered, counted)
    int_like: list[tuple[str, np.ndarray]] = []
    strings: list[tuple[str, tuple[np.ndarray, ...]]] = []
    wide = False
    for i, key in enumerate(keys):
        name = str(i)
        if isinstance(key, np.ndarray):
            whole = _as_whole_numbers(key)
            if whole is None:
                return None
            if not wide:
                least, most = min_max(whole)
                wide = most - least + 1 > max(4 * n, 1 << 16)
            int_like.append((name, np.ascontiguousarray(as_int64(whole))))
            continue
        if not is_arrow(key):
            return None
        if not is_text_type(key.type):
            return None
        if key.null_count:
            return None
        if isinstance(key, pa.ChunkedArray):
            key = unsliced(key)
        buffers = _hash_str_buffers(key)
        if buffers is None:
            return None
        wide = wide or len(buffers[1]) > n
        strings.append((name, buffers))
    if not wide:
        return None
    return _key_codes(int_like, strings, n, ordered)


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
    keys: list[ArrayLike], selection: np.ndarray, ordered: bool = True
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray] | None:
    """Group ids of the rows a deferred filter kept, for keys holding long
    text: the kept strings are hashed where they lie (with the int keys
    at those rows) and factorized, never gathered into new columns (q37:
    600K URLs, a 54 MB copy). Returns (the kept rows' group ids, in order
    of first appearance if ``ordered``; the number of groups; each group's first
    kept row, a position among them; the kept rows), or None when the keys do
    not fit."""
    n = len(selection)
    if (
        selection.dtype != bool
        or n < gates.PARALLEL_FACTORIZE_MIN_ROWS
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
        if not is_arrow(key):
            return None
        if not is_text_type(key.type):
            return None
        if key.null_count:
            return None
        texts.append(unsliced(key))
    if not texts or sum(t.nbytes for t in texts) < _HASHED_STRING_KEY_MIN_BYTES * n:
        return None
    m = int(np.count_nonzero(selection))
    if m < n * _IN_PLACE_MIN_FRACTION and not blanked:
        # few rows kept: gathering them costs less than the row-sized
        # arrays this path writes
        return None
    rows = nonzero_rows(selection).astype(np.int64, copy=False)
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
        (f"i{i}", as_int64(parallel_index(key, rows))) for i, key in enumerate(ints)
    ]
    codes, reps, sizes = _factorize_from_classified(int_like, strings, m, rows, ordered)
    _remember_groups(codes, reps, sizes)
    return codes, len(reps), reps, rows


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
    raw = index_codes(combined.indices)
    space = len(dictionary)
    if ordered:
        return _first_appearance_remap(raw, space)
    return raw, space


def numbers_of_key(arr: ArrayLike) -> np.ndarray | None:
    """An Arrow key of times or whole numbers as a NumPy column (in its memory if it is
    one piece without missing values; else NaT for a missing time); None for others."""
    if isinstance(arr, np.ndarray):
        return None
    t = arr.type
    if pa.types.is_timestamp(t) or pa.types.is_duration(t):
        return one_chunk(arr).to_numpy(zero_copy_only=False)
    if not arr.null_count and (pa.types.is_integer(t) or pa.types.is_date32(t)):
        if pa.types.is_date32(t):
            arr = arr.cast(pa.int32())
        return one_chunk(arr).to_numpy(zero_copy_only=False)
    return None


def _whole_float_codes(arr: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Floats less the smallest one as codes (-1 for NaN), and how many there may be;
    None if they are not all whole numbers, or in a wide range. (Whole numbers with
    missing ones are floats in NumPy.)"""
    n = len(arr)
    sample = arr[:: max(n // _RANGE_SAMPLE, 1)]
    if (sample != np.floor(sample)).sum() > np.isnan(sample).sum():
        return None
    try:
        ends = in_parts(
            n,
            lambda lo, hi: smallest_and_largest(arr, None, lo, hi),
            gates.PARALLEL_GROUPBY_MIN_ROWS,
            groupby_pool,
        )
    except ValueError:
        return None
    known = [found for found in ends if found is not None]
    if not known:
        return None
    least = min(low for low, _ in known)
    space = max(high for _, high in known) - least + 1
    if space > max(4 * n, 1 << 16):
        return None
    codes = np.empty(n, dtype=np.int64)

    def fill(lo: int, hi: int) -> np.ndarray:
        less = arr[lo:hi] - least
        less[np.isnan(less)] = -1
        codes[lo:hi] = less
        return codes[lo:hi] != less

    return None if any_row(n, fill) else (codes, space)


def _first_appearance_key_codes(
    arr: ArrayLike, ordered: bool = True, alone: bool = False, counted: bool = False
) -> tuple[np.ndarray, int] | None:
    """(int64 codes with -1 for a null key, code space), computed in the key's
    storage; None when the key is not supported.

    With ``ordered`` the codes are in first-appearance order and the space is
    the number of distinct keys. Without it they are any dense codes in
    ``0..space-1`` (cheaper: one of several keys only needs that, since
    ``_combine_key_codes`` orders the combined key). For a key that is ``alone`` they
    leave no gaps where that takes another pass anyway, and with ``counted`` they may
    be left out (``_parallel_factorize``)."""
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind not in "iubfOUSMm":
            return None
        if arr.dtype == np.bool_:
            return _bool_codes(arr, ordered or alone)
        if arr.dtype.kind in "iuM" and _is_sorted(arr):
            # sorted keys (NaT sorts first in datetime64, so a NaT-free
            # sorted column is checked by its first value)
            if arr.dtype.kind != "M" or not np.isnat(arr[0]):
                return _run_codes(arr)
        if arr.dtype.kind in "iu" and len(arr) and arr.dtype != np.dtype("uint64"):
            ends = min_max_within(arr, max(4 * len(arr), 1 << 16))
            if ends is not None:
                kmin = ends[0]
                space = ends[1] - kmin + 1
                ordered = ordered or alone
                # bounded int key: direct-addressed, no hashing
                found = _ordered_on_threads(arr, kmin, space) if ordered else None
                if found is not None:
                    return found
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

                    codes, n_groups, firsts = first_appearance_offset_codes(
                        arr, kmin, space
                    )
                    # (the group-by then skips its first-row scan)
                    _remember_groups(codes, firsts, None)
                    return codes, n_groups
                raw = as_int64(arr, less=kmin)
                return _first_appearance_remap(raw, space) if ordered else (raw, space)
        if arr.dtype.kind in "mM":
            stepped = _stepped_tick_codes(arr, ordered)
            if stepped is not None:
                return stepped
        if arr.dtype.kind in "iu" and arr.dtype != np.dtype("uint64"):
            wide = as_int64(arr)
            if _parallel_factorize_fits(wide):
                return _parallel_factorize(wide, ordered, counted)
        if arr.dtype == np.float64:
            whole = _whole_float_codes(arr)
            if whole is not None:
                return _first_appearance_remap(*whole) if ordered or alone else whole
        codes, uniques = factorized(arr)  # NaN/None/NaT -> -1
        return codes, len(uniques)
    if not is_arrow(arr):
        return None
    t = arr.type
    if pa.types.is_dictionary(t):
        return _dictionary_key_codes(arr, ordered)
    numbers = numbers_of_key(arr)
    if numbers is not None:
        return _first_appearance_key_codes(numbers, ordered, alone)
    if pa.types.is_float32(t) or pa.types.is_float64(t):
        # Arrow float NaN is a value, not missing, unlike pandas' NaN grouping
        if pc.any(pc.is_nan(arr)).as_py():
            return None
        numbers = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
        return _first_appearance_key_codes(numbers.to_numpy(), ordered, alone)
    if pa.types.is_floating(t) or pa.types.is_null(t):
        return None
    if pa.types.is_boolean(t) and not arr.null_count:
        return _bool_codes(arr.to_numpy(zero_copy_only=False), ordered or alone)
    if is_text_type(t):
        found = text_codes(arr, ordered)
        if found is not None:
            return found
    encoded = pc.dictionary_encode(arr)  # nulls -> null indices
    chunks = encoded.chunks if isinstance(encoded, pa.ChunkedArray) else [encoded]
    if not chunks:
        return np.empty(0, dtype=np.int64), 0
    # chunk dictionaries extend one memo table: indices are global codes
    codes = joined([index_codes(c.indices) for c in chunks])
    return codes, len(chunks[-1].dictionary)


def _bool_codes(arr: np.ndarray, ordered: bool) -> tuple[np.ndarray, int]:
    codes = arr.view(np.uint8)
    if ordered:
        return _first_appearance_remap(codes, 2)
    return codes, 2 if any_row(len(arr), lambda lo, hi: arr[lo:hi]) else 1


def text_codes(
    arr: PyArrowArray, ordered: bool = False
) -> tuple[np.ndarray, int] | None:
    """``_first_appearance_key_codes`` of text; None if Arrow's encoding on one thread
    is as good."""
    flags = single_byte_string_codes(arr)
    if flags is not None:
        return _first_appearance_remap(flags, 256) if ordered else (flags, 256)
    hashed = _hashed_string_key_codes(arr, ordered)
    if hashed is not None:
        return hashed
    sliced = _sliced_dictionary_codes(arr)
    if sliced is not None:
        return sliced
    # short text of many values: still the parallel hash (Arrow's
    # dictionary encode of 2M numbers as text, one thread: 267 ms,
    # against 38)
    return _hashed_string_key_codes(arr, ordered, min_bytes=0)


def _numbered(keys: np.ndarray) -> tuple[np.ndarray, int]:
    """Codes of the int64 ``keys``, in any order, and how many there are."""
    import pandas as pd

    if _parallel_factorize_fits(keys):
        return _parallel_factorize(keys, ordered=False)
    codes, uniques = pd.factorize(keys, sort=False)
    return codes, len(uniques)


def _combine_key_codes(
    code_list: list[np.ndarray], n_list: list[int], n: int, counted: bool = False
) -> tuple[np.ndarray, int] | None:
    """Group ids in first-appearance order of the key tuple (-1: any null key),
    and the number of groups; None when the key space cannot be combined. With
    ``counted`` the ids may be left out (``_parallel_factorize``)."""
    if len(code_list) == 1:
        return code_list[0].astype(np.int64, copy=False), n_list[0]
    import pandas as pd

    if any(
        k == 1 and c.dtype.kind == "u" for c, k in zip(code_list, n_list, strict=True)
    ):
        # (a key with one value, never missing, tells no rows apart)
        terms = [
            (c, k)
            for c, k in zip(code_list, n_list, strict=True)
            if k > 1 or c.dtype.kind != "u"
        ] or [(code_list[0], 1)]
        if len(terms) == 1:
            return _first_appearance_remap(*terms[0])
        code_list, n_list = [c for c, _ in terms], [k for _, k in terms]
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

    terms = []
    space = 1
    for codes, k in zip(code_list, n_list, strict=True):
        k = max(k, 1)
        if space * k > 2**62:
            # compress the keys combined so far to their observed tuples
            # (as pandas' get_group_index does) so many keys fit int64
            so_far, any_null = mixed_radix(terms, n)
            sub, n_unique = _numbered(so_far)
            if any_null:
                sub = where(so_far < 0, -1, sub)
            space = max(n_unique, 1)
            terms = [(sub, space)]
            if space * k > 2**62:
                return None
        terms.append((codes, k))
        space *= k
    comp, any_null = mixed_radix(terms, n)
    if space <= max(4 * n, 1 << 16):
        # direct-addressed: rank composite values by first row, O(n)
        return _first_appearance_remap(comp, space)
    # large key space: hash the composite of the rows with no null key
    if not any_null:
        if _parallel_factorize_fits(comp):
            return _parallel_factorize(comp, counted=counted)
        gid, uniques = pd.factorize(comp, sort=False)
        return gid.astype(np.int64, copy=False), len(uniques)
    gid = np.full(n, -1, dtype=np.int64)
    valid = comp >= 0
    sub, uniques = pd.factorize(comp[valid], sort=False)
    gid[valid] = sub
    return gid, len(uniques)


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


# the window kernels code their partition keys as the group-by does
_register_window_key_coding(
    _first_appearance_key_codes, _combine_key_codes, _hashed_key_tuple_codes
)
