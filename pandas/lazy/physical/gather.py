"""
Rows of columns, on several threads: the ``take`` of every operator.

``take_all_columns`` gathers a table at row numbers, ``parallel_index`` one NumPy
array, ``take_or_missing`` with -1 for a row that is missing. How columns are cut
for the threads is decided here alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy import threads
from pandas.lazy.backends import dispatch_kernel
from pandas.lazy.backends.arrow.chunks import (
    one_chunk,
    take_numbers,
    takes_texts,
    worth_threads,
)
from pandas.lazy.backends.convert import (
    get_array_backend,
    selection_to_arrow,
    selection_to_numpy,
)
from pandas.lazy.backends.numpy.slices import (
    any_row,
    are_rows_of,
    by_slices,
    row_numbers,
)
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.cost import PARALLEL_TAKE_MIN_ROWS
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.late import (
    LateColumn,
    LateColumns,
    few_values,
    late_source,
    raw_items,
    with_late,
)
from pandas.lazy.threads import (
    LazyPool,
    elementwise_pool,
    on_elementwise_thread,
    thread_count,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )
    from typing import Any

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )


def stable_row_order(rows: np.ndarray, n: int) -> np.ndarray:
    """Stable argsort of row numbers in ``[0, n)``: an O(len) counting sort
    (NumPy's stable sort is a timsort for int64, ~7x slower here)."""
    from pandas._libs.algos import groupsort_indexer

    return groupsort_indexer(rows.astype(np.intp, copy=False), n)[0]


_PARALLEL_INDEX_MIN_ROWS = 1_000_000
_PARALLEL_INDEX_BIG_SOURCE = 16 << 20  # bytes
_PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE = 20_000


def parallel_index(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``arr[idx]`` for NumPy arrays, split across threads for large ``idx``
    (NumPy's take releases the GIL)."""
    n = len(idx)
    # A gather out of a source far larger than the cache is bound by cache
    # misses, so it pays to split much earlier (320K rows out of 6M: 3.4 ms
    # on one core).
    floor = _PARALLEL_INDEX_MIN_ROWS
    if arr.nbytes >= _PARALLEL_INDEX_BIG_SOURCE:
        floor = _PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE
    if n < floor:
        return arr[idx]

    pool = elementwise_pool()
    out = np.empty(n, dtype=arr.dtype)
    step = -(-n // threads_for(n, floor))

    def run(lo: Any) -> None:
        np.take(arr, idx[lo : lo + step], out=out[lo : lo + step], mode="clip")

    list(pool.map(run, range(0, n, step)))
    return out


def parallel_take_many(jobs: list[tuple[ArrayLike, ArrayLike]]) -> list[ArrayLike]:
    """``[arr[idx] for arr, idx in jobs]`` as ONE batch of pool tasks.

    Chain steps re-index every base and the final gather takes every
    payload column; done one array at a time, each mid-sized take ran on
    one core and the larger ones paid a pool round-trip each. Here NumPy
    takes are split into ~256K-row pieces and Arrow takes run whole, all
    on the shared elementwise pool (leaf tasks: nothing waits on the pool
    from inside it).
    """

    total = sum(len(idx) for _, idx in jobs)
    if total < 500_000 or len(jobs) == 0:
        # sparse gathers out of columns far larger than the cache are bound
        # by cache misses: one task per column (q10: 115K rows out of three
        # 48 MB lineitem columns)
        n_big = sum(
            isinstance(arr, np.ndarray)
            and arr.nbytes >= _PARALLEL_INDEX_BIG_SOURCE
            and len(idx) >= _PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE // 2
            for arr, idx in jobs
        )
        if n_big >= 2:
            pool = elementwise_pool()
            return list(pool.map(lambda job: take_column(*job), jobs))
        return [take_column(arr, idx) for arr, idx in jobs]

    pool = elementwise_pool()
    piece = 262_144
    outs: list[Any] = []
    tasks: list[tuple[Any, ...]] = []
    for j, (arr, idx) in enumerate(jobs):
        if isinstance(arr, np.ndarray) and isinstance(idx, np.ndarray):
            out = np.empty(len(idx), dtype=arr.dtype)
            outs.append(out)
            tasks.extend((arr, idx, out, lo) for lo in range(0, len(idx), piece))
        elif is_arrow(arr) and takes_texts(arr):
            # (shared among the threads there)
            outs.append(take_column(arr, idx))
        else:
            outs.append(None)
            tasks.append((arr, idx, None, j))

    def run(task: tuple[np.ndarray, np.ndarray, np.ndarray, int]) -> None:
        arr, idx, out, lo = task
        if out is None:
            outs[lo] = take_column(arr, idx)
        else:
            np.take(arr, idx[lo : lo + piece], out=out[lo : lo + piece], mode="clip")

    list(pool.map(run, tasks))
    return outs


def take_column(arr: ArrayLike, idx: ArrayLike) -> ArrayLike:
    if isinstance(arr, np.ndarray):
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return arr.take(idx)
    return dispatch_kernel("take", get_array_backend(arr), arr, idx)


_PARALLEL_STRING_TAKE_MIN_ROWS = 10_000
_SPLIT_STRING_TAKE_MIN_ROWS = 20_000


def take_all_columns(
    input_arrays: ArrayDict, indices: ArrayLike | None, late: bool = True
) -> ArrayDict:
    """
    Apply gather indices to every column, in parallel for large data.

    indices may be a NumPy array or an Arrow array; it is converted once
    for the backends that need it rather than per column. None: all rows, as they are.

    String columns come back as ``LateColumn``s in a ``LateColumns`` dict
    (physical/late.py) unless ``late`` is False: their values are gathered
    when somebody reads them.
    """
    if indices is None:
        return input_arrays
    if (
        late
        and isinstance(indices, np.ndarray)
        and _is_every_row(indices, input_arrays)
    ):
        return input_arrays
    moved = _taken_late(input_arrays, indices) if late else {}
    if not moved:
        return _taken_now(input_arrays, indices)
    plain = {name: arr for name, arr in dict.items(input_arrays) if name not in moved}
    taken = _taken_now(plain, indices) if plain else {}
    return LateColumns(
        (name, moved[name] if name in moved else taken[name])
        for name in dict.keys(input_arrays)
    )


def _taken_late(input_arrays: ArrayDict, indices: ArrayLike) -> dict[str, LateColumn]:
    """The columns of which only the row numbers are taken for now."""
    moved = {}
    rows = None
    make = len(indices) >= late_columns._LATE_MIN_ROWS
    for name, arr in dict.items(input_arrays):
        if isinstance(arr, LateColumn):
            # still not needed: only its row numbers are selected
            moved[name] = arr.take(indices)
        elif make and (late_source(arr) or few_values(arr, len(indices))):
            if rows is None:
                rows = indices
                if not isinstance(rows, np.ndarray):
                    rows = selection_to_numpy(rows)
                if rows.dtype.kind != "i":
                    rows = rows.astype(np.intp)
            moved[name] = LateColumn(arr, rows)
    return moved


def _taken_now(input_arrays: ArrayDict, indices: ArrayLike) -> ArrayDict:
    """``take_all_columns`` with the values of every column."""
    backends = {name: get_array_backend(arr) for name, arr in input_arrays.items()}
    np_indices = pa_indices = indices
    if not isinstance(indices, np.ndarray) and "numpy" in backends.values():
        np_indices = selection_to_numpy(indices)
        if np_indices.dtype == np.uint64:
            # Arrow sort_indices yields uint64; np.take requires a
            # safe-castable (signed) index dtype
            np_indices = np_indices.astype(np.int64)
    if isinstance(indices, np.ndarray) and "arrow" in backends.values():
        pa_indices = selection_to_arrow(indices)
    if _is_every_row(np_indices, input_arrays):
        return dict(input_arrays)

    def take_one(item: tuple[str, ArrayLike]) -> tuple[str, ArrayLike]:
        name, arr = item
        backend = backends[name]
        idx = np_indices if backend == "numpy" else pa_indices
        return name, dispatch_kernel("take", backend, arr, idx)

    items = list(input_arrays.items())
    n_idx = len(indices)
    n_strings = sum(backend == "arrow" for backend in backends.values())
    on_pool = on_elementwise_thread()
    # a lone string column is gathered in row pieces (q4: 57K order
    # priorities, q14: 76K part types, 3 ms each on one core)
    split = n_idx >= _SPLIT_STRING_TAKE_MIN_ROWS and n_strings >= 1
    if split and not on_pool and isinstance(pa_indices, pa.Array):
        return _taken_in_pieces(items, backends, pa_indices, take_one)
    if n_idx >= _PARALLEL_INDEX_MIN_ROWS and not on_pool:
        if _all_plain_numbers(items, np_indices):
            # (each column in pieces)
            taken = parallel_take_many([(arr, np_indices) for _, arr in items])
            return dict(zip(input_arrays, taken, strict=True))
    # A sparse gather out of columns far larger than the cache is bound by
    # cache misses, so it fans out much earlier (q19: 128K of 6M rows, five
    # columns, 8.4 ms on one core).
    big_source = n_idx >= _PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE and any(
        isinstance(a, np.ndarray) and a.nbytes >= _PARALLEL_INDEX_BIG_SOURCE
        for a in input_arrays.values()
    )
    # Arrow gathers variable-width values row by row, ~30x a fixed-width
    # row (q10: five string keys at 38K groups, 7 ms on one core).
    strings = n_idx >= _PARALLEL_STRING_TAKE_MIN_ROWS and n_strings >= 2
    if len(items) >= 2 and (n_idx >= PARALLEL_TAKE_MIN_ROWS or big_source or strings):
        if not on_pool:
            # leaf tasks on the shared pool (no pool per call)
            return dict(elementwise_pool().map(take_one, items))
        n_workers = min(thread_count(), len(items))
        with LazyPool(n_workers) as ex:
            return dict(ex.map(take_one, items))
    return dict(map(take_one, items))


def _is_every_row(indices: ArrayLike, input_arrays: ArrayDict) -> bool:
    """Whether ``indices`` are all rows in order, as after a join that matched each
    row once: then there is nothing to gather (q15: three supplier string columns)."""
    n = len(indices)
    return (
        n > 0
        and isinstance(indices, np.ndarray)
        and all(len(a) == n for a in dict.values(input_arrays))
        and indices[0] == 0
        and indices[n - 1] == n - 1
        and not any_row(
            n - 1, lambda lo, hi: indices[lo:hi] >= indices[lo + 1 : hi + 1]
        )
    )


def _all_plain_numbers(items: list[tuple[str, ArrayLike]], indices: ArrayLike) -> bool:
    """Whether all columns are NumPy without objects, and ``indices`` NumPy row
    numbers within them."""
    return (
        bool(items)
        and isinstance(indices, np.ndarray)
        and indices.dtype.kind in "iu"
        and all(isinstance(a, np.ndarray) and not a.dtype.hasobject for _, a in items)
        and are_rows_of(indices, min(len(a) for _, a in items))
    )


def _taken_in_pieces(
    items: list[tuple[str, ArrayLike]],
    backends: Mapping[str, str],
    indices: pa.Array,
    take_one: Callable[[tuple[str, ArrayLike]], tuple[str, ArrayLike]],
) -> ArrayDict:
    """The columns taken side by side, those of Arrow in pieces of ``indices``."""
    n_idx = len(indices)
    pool = elementwise_pool()
    n_pieces = min(pool._max_workers, n_idx // (_SPLIT_STRING_TAKE_MIN_ROWS // 2))
    step = -(-n_idx // n_pieces)
    tasks: list[tuple[str, ArrayLike, int | None]] = []
    chunked = set()
    out: dict[str, ArrayLike] = {}
    for name, arr in items:
        if is_arrow(arr) and takes_texts(arr):
            pieces_of_it = arr.num_chunks if isinstance(arr, pa.ChunkedArray) else 1
            if worth_threads(n_idx) or pieces_of_it > 1:
                # (shared among the threads there)
                out[name] = dispatch_kernel("take", "arrow", arr, indices)
                continue
        if isinstance(arr, pa.ChunkedArray) and arr.num_chunks == 1:
            chunked.add(name)
            arr = arr.chunk(0)
        if backends[name] == "arrow" and isinstance(arr, pa.Array):
            tasks.extend((name, arr, lo) for lo in range(0, n_idx, step))
        else:
            tasks.append((name, arr, None))

    def run(task: tuple[str, ArrayLike, int | None]) -> tuple[str, ArrayLike]:
        name, arr, lo = task
        if lo is None:
            return take_one((name, arr))
        return name, dispatch_kernel("take", "arrow", arr, indices.slice(lo, step))

    pieces: dict[str, list[ArrayLike]] = {}
    for name, part in pool.map(run, tasks):
        pieces.setdefault(name, []).append(part)
    for name, parts in pieces.items():
        col = parts[0] if len(parts) == 1 else one_chunk(pa.chunked_array(parts))
        if name in chunked and isinstance(col, pa.Array):
            col = pa.chunked_array([col])
        out[name] = col
    return {name: out[name] for name, _ in items}


def take_or_missing(columns: ArrayDict, rows: np.ndarray) -> ArrayDict:
    """``columns`` at ``rows``, missing where the row is -1: NumPy numbers
    as float64 with NaN, times with NaT, Arrow columns with nulls."""
    missing = by_slices(len(rows), bool, lambda lo, hi: rows[lo:hi] < 0)
    if not missing.any():
        return take_all_columns(columns, rows)
    out: dict[str, Any] = {}
    for name, column in raw_items(columns):
        if isinstance(column, LateColumn) and len(column):
            found = column.take_or_missing(rows, missing)
            if found is not None:
                out[name] = found
                continue
        arr = columns[name]
        if len(arr) and few_values(arr, len(rows)):
            out[name] = LateColumn(arr, row_numbers(len(arr))).take_or_missing(
                rows, missing
            )
            continue
        if not len(arr):
            # (a table without rows: every row is missing)
            out[name] = _all_missing(arr, len(rows))
            continue
        if is_arrow(arr):
            pieces = (
                arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
            )
            taken = take_numbers(pieces, rows)
            if taken is None:
                taken = arr.take(pa.array(rows, mask=missing))
            out[name] = taken
            continue
        out[name] = _numbers_or_missing(arr, rows, missing)
    return with_late(out)


def _numbers_or_missing(
    arr: np.ndarray, rows: np.ndarray, missing: np.ndarray
) -> np.ndarray:
    none = np.array("NaT", arr.dtype) if arr.dtype.kind in "mM" else np.nan
    dtype = np.dtype(np.float64) if arr.dtype.kind in "iu" else arr.dtype

    # (some row for the missing ones, for now)
    if len(rows) < threads.SLICED_MIN_ROWS:
        out = parallel_index(arr, rows).astype(dtype, copy=False)
        np.putmask(out, missing, none)
        return out

    def values(lo: int, hi: int) -> np.ndarray:
        part = np.take(arr, rows[lo:hi], mode="clip").astype(dtype, copy=False)
        np.putmask(part, missing[lo:hi], none)
        return part

    return by_slices(len(rows), dtype, values)


def chunks_of(arr: pa.Array | pa.ChunkedArray) -> list[pa.Array]:
    return arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]


def _all_missing(arr: ArrayLike, n: int) -> ArrayLike:
    if not isinstance(arr, np.ndarray):
        return pa.nulls(n, arr.type)
    if arr.dtype.kind in "mM":
        return np.full(n, np.array("NaT", arr.dtype))
    return np.full(n, np.nan, arr.dtype if arr.dtype.kind in "fO" else np.float64)


def takes_missing(arr: LateColumn | ArrayLike) -> bool:
    """Whether ``take_or_missing`` can gather the column."""
    if isinstance(arr, LateColumn):
        # (text or objects)
        return True
    return is_arrow(arr) or (isinstance(arr, np.ndarray) and arr.dtype.kind in "iufMmO")
