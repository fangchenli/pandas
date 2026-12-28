"""Group-by of keys stored sorted (clustered): runs reduced in place, and
the HAVING filter on their results."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.backends.numpy.slices import (
    min_max,
    nonzero_rows,
)
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.groupby.keys import (
    _is_sorted,
    groupby_pool,
)
from pandas.lazy.physical.groupby.reduce import (
    _CODED_DISTINCT_AGGS,
    _arrow_number_as_numpy,
    _sum_in_eager_dtype,
)
from pandas.lazy.physical.late import LateColumns
from pandas.lazy.threads import threads_for

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.join.composite import SelectedArrays


# the key of the run lengths among the per-run results ("size" is no
# reduction's name)
_RUN_SIZES = ("", "size")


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
                lo, hi = min_max(v)
                vmax = max(abs(lo), abs(hi))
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

    if total >= gates.PARALLEL_GROUPBY_MIN_ROWS and len(parts) > 1:
        list(groupby_pool().map(place, range(len(parts))))
    else:
        for j in range(len(parts)):
            place(j)
    return merged


def _sorted_key_outputs(
    input_arrays: SelectedArrays | ArrayDict,
    agg_specs: list[AggSpec],
    merged: dict[tuple[str, str], np.ndarray],
    reduce_cols: set[tuple[str, str]],
) -> ArrayDict:
    """The output column of every aggregate, from the merged per-run
    results."""
    sizes = merged.get(_RUN_SIZES)  # only made for count / mean
    out: ArrayDict = {}
    for out_name, in_col, func in agg_specs:
        arr: np.ndarray
        if func in _CODED_DISTINCT_AGGS:
            arr = merged[(in_col, "nunique")].astype(np.int64, copy=False)
        elif func == "count":
            if (in_col, "count_valid") in reduce_cols:
                arr = merged[(in_col, "count_valid")]
            else:
                assert sizes is not None
                arr = sizes
        elif func == "sum":
            arr = _sum_in_eager_dtype(
                merged[(in_col, "sum")], input_arrays[in_col].dtype
            )
        elif func == "mean":
            assert sizes is not None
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
        and len(key) >= gates.PARALLEL_GROUPBY_MIN_ROWS
        and key[0] <= key[-1]
        and _is_sorted(key)
    ):
        return None
    arrays: ArrayDict = {group_cols[0]: key}
    for _, in_col, _ in agg_specs:
        v = input_arrays.get(in_col)
        if is_arrow(v):
            v = _arrow_number_as_numpy(v)
        if not isinstance(v, np.ndarray):
            return None
        arrays[in_col] = v
    masked = _masked_run_sums(arrays, group_cols[0], agg_specs, selection)
    if masked is not None:
        return masked

    rows = nonzero_rows(selection)
    if len(rows) == 0:
        return None
    return _sorted_key_aggs(arrays, group_cols, agg_specs, rows=rows)


def _masked_run_sums(
    arrays: ArrayDict,
    key_name: str,
    agg_specs: list[AggSpec],
    selection: np.ndarray,
) -> tuple[ArrayDict, np.ndarray] | None:
    """Counts, and sums or means of at most one int64 column, by a sorted
    key under a filter's mask, read in place: one pass a piece over the
    source rows (``lazy_groupby.masked_run_sums``) in place of the kept
    rows' positions, their gathered keys and values, the run starts and
    the reductions at them (q28). None when the shape does not apply."""
    from pandas._libs.lazy_groupby import masked_run_sums

    key = arrays[key_name]
    summed = {c for _, c, f in agg_specs if f in ("sum", "mean")}
    if not (
        key.flags.c_contiguous
        and key.dtype != np.dtype("uint64")
        and all(f in ("count", "sum", "mean") for _, _, f in agg_specs)
        and len(summed) <= 1
    ):
        return None
    for _, in_col, func in agg_specs:
        v = arrays[in_col]
        if func == "count" and v.dtype.kind not in "iub":
            return None  # (a NaN is not counted)
    n = len(key)
    # (no column summed: empty values, only the runs' sizes)
    values = np.empty(0, dtype=np.int64)
    if summed:
        values = arrays[next(iter(summed))]
        if not (
            values.dtype == np.int64 and values.flags.c_contiguous and len(values) == n
        ):
            return None
        lo_v, hi_v = min_max(values)
        if max(abs(lo_v), abs(hi_v)) * n >= 2**63:
            return None
    try:
        key = key.astype(_RUN_KEY_DTYPES[key.dtype.str[1:]], copy=False)
    except KeyError:
        return None
    mask = selection.view(np.uint8)
    cuts = _sorted_key_cuts(
        key, None, n, threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    )
    n_pieces = len(cuts) - 1

    def piece(j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        lo, hi = cuts[j], cuts[j + 1]
        # a run a key value at most
        room = min(hi - lo, int(key[hi - 1]) - int(key[lo]) + 1)
        if room <= 0:
            return None
        reps = np.empty(room, dtype=np.int64)
        sizes = np.empty(room, dtype=np.int64)
        sums = np.empty(room, dtype=np.int64)
        m = masked_run_sums(key, mask, values, lo, hi, reps, sizes, sums)
        if m < 0:
            return None
        return reps[:m], sizes[:m], sums[:m]

    parts = list(groupby_pool().map(piece, range(n_pieces)))
    if any(p is None for p in parts):
        return None
    found = [p for p in parts if p is not None and len(p[0])]
    if not found:
        return None
    reps = np.concatenate([p[0] for p in found])
    merged: dict[tuple[str, str], np.ndarray] = {
        _RUN_SIZES: np.concatenate([p[1] for p in found])
    }
    reduce_cols: set[tuple[str, str]] = set()
    for c in summed:
        merged[(c, "sum")] = np.concatenate([p[2] for p in found])
        reduce_cols.add((c, "sum"))
    return _sorted_key_outputs(arrays, agg_specs, merged, reduce_cols), reps


# key dtypes ``masked_run_sums`` reads, by NumPy dtype string
_RUN_KEY_DTYPES = {s: np.dtype(s) for s in ("i8", "i4", "i2", "i1", "u4", "u2", "u1")}


@dataclass
class _SortedPieces:
    """The pieces of a sorted key cut at ``cuts`` (positions in ``rows``
    when a filter kept only some rows, else in the columns): each piece's
    run starts, then its share of every per-run result."""

    input_arrays: ArrayDict
    key_name: str
    rows: np.ndarray | None
    cuts: list[int]
    spans: dict[str, None]
    reduce_cols: set[tuple[str, str]]
    key: np.ndarray = field(init=False)
    key64: bool = field(init=False)
    through_rows: bool = field(init=False)

    def __post_init__(self) -> None:
        key = self.input_arrays[self.key_name]
        rows = self.rows
        self.key = key
        # (a gathered key is contiguous)
        self.key64 = bool(
            key.dtype == np.int64 and (rows is not None or key.flags.c_contiguous)
        )
        self.through_rows = bool(
            rows is not None
            and key.dtype == np.int64
            and key.flags.c_contiguous
            and rows.dtype == np.intp
            and rows.flags.c_contiguous
        )

    def column(self, name: str, lo: int, hi: int) -> np.ndarray:
        col = self.input_arrays[name]
        if self.rows is None:
            return col[lo:hi]
        return np.take(col, self.rows[lo:hi], mode="clip")

    def run_starts(self, j: int) -> np.ndarray | None:
        """Where each key run of piece ``j`` begins; None if the key steps
        down inside the piece or at its first row."""
        from pandas._libs.lazy_groupby import (
            sorted_run_starts_i8,
            sorted_run_starts_rows_i8,
        )

        lo, hi = self.cuts[j], self.cuts[j + 1]
        key, rows = self.key, self.rows
        if lo:
            before, first = (lo - 1, lo) if rows is None else (rows[lo - 1], rows[lo])
            if key[before] >= key[first]:
                return None
        if self.through_rows:
            # the piece's keys and distinct-count values are read through
            # ``rows``: gathering them first wrote two arrays of the
            # piece's length (q21 at SF-10: 600 MB a run, page faults)
            assert rows is not None
            starts = np.empty(hi - lo, dtype=np.int64)
            m = sorted_run_starts_rows_i8(key, rows, lo, hi, starts)
            return None if m < 0 else starts[:m]
        k = self.column(self.key_name, lo, hi)
        if self.key64:
            starts = np.empty(hi - lo, dtype=np.int64)
            m = sorted_run_starts_i8(k, starts)
            return None if m < 0 else starts[:m]
        if not (k[1:] >= k[:-1]).all():
            return None
        return np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))

    def fill(
        self,
        j: int,
        starts: np.ndarray,
        at: int,
        end: int,
        reps: np.ndarray,
        merged: dict[tuple[str, str], np.ndarray],
    ) -> dict[tuple[str, str], np.ndarray] | None:
        """Write piece ``j``'s group rows, sizes and distinct counts into
        ``[at, end)`` of the outputs; return its other reductions (None
        when one does not apply)."""
        from pandas._libs.lazy_groupby import (
            runs_nunique_i8,
            runs_nunique_rows_i8,
        )

        lo, hi = self.cuts[j], self.cuts[j + 1]
        rows = self.rows
        if rows is None:
            np.add(starts, lo, out=reps[at:end])
        else:
            np.take(rows[lo:hi], starts, out=reps[at:end], mode="clip")
        if _RUN_SIZES in merged and end > at:
            sizes = merged[_RUN_SIZES][at:end]
            np.subtract(starts[1:], starts[:-1], out=sizes[:-1])
            sizes[-1] = hi - lo - starts[-1]
        starts64 = starts.astype(np.int64, copy=False)
        for c in self.spans:
            # distinct values per run, pairwise within short runs (Cython)
            counts = merged[(c, "nunique")][at:end]
            source = self.input_arrays[c]
            if (
                self.through_rows
                and source.dtype == np.int64
                and source.flags.c_contiguous
            ):
                assert rows is not None
                runs_nunique_rows_i8(source, rows, lo, hi, starts64, counts)
            else:
                vals = np.ascontiguousarray(self.column(c, lo, hi), dtype=np.int64)
                runs_nunique_i8(vals, starts64, counts)
        res: dict[tuple[str, str], np.ndarray] = {}
        for c, func in self.reduce_cols:
            reduced = _run_reduction(self.column(c, lo, hi), func, starts)
            if reduced is None:
                return None
            res[(c, reduced[0])] = reduced[1]
        return res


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
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if n == 0 or n < gates.PARALLEL_GROUPBY_MIN_ROWS or nt == 1:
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
    pieces = _SortedPieces(
        input_arrays,
        group_cols[0],
        rows,
        _sorted_key_cuts(key, rows, n, nt),
        spans,
        reduce_cols,
    )
    pool = groupby_pool()
    n_pieces = len(pieces.cuts) - 1
    all_starts = [
        st for st in pool.map(pieces.run_starts, range(n_pieces)) if st is not None
    ]
    if len(all_starts) != n_pieces:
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
    merged: dict[tuple[str, str], np.ndarray] = {
        (c, "nunique"): np.empty(total, dtype=np.int64) for c in spans
    }
    if any(func in ("count", "mean") for _, _, func in agg_specs):
        merged[_RUN_SIZES] = np.empty(total, dtype=np.int64)

    def piece(j: int) -> dict[tuple[str, str], np.ndarray] | None:
        at, end = int(offsets[j]), int(offsets[j + 1])
        return pieces.fill(j, all_starts[j], at, end, reps, merged)

    parts = [p for p in pool.map(piece, range(n_pieces)) if p is not None]
    if len(parts) != n_pieces:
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


class _LateGroupsFiltered(LateColumns, _GroupsFiltered):
    """One with columns that are gathered when read."""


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
    nt = threads_for(n, gates.PARALLEL_GROUPBY_MIN_ROWS)
    if n == 0 or n < gates.PARALLEL_GROUPBY_MIN_ROWS or nt == 1:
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

    if total >= gates.PARALLEL_GROUPBY_MIN_ROWS and len(parts) > 1:
        list(pool.map(place, range(len(parts))))
    else:
        for j in range(len(parts)):
            place(j)
    return keys, counts
