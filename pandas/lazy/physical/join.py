"""Physical plan — join operators (split from physical.py)."""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy import engine_entry
from pandas.lazy.backends import (
    dispatch_kernel,
    has_kernel,
)
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.codes import column_codes
from pandas.lazy.backends.convert import (
    array_to_pandas,
    dataframe_to_arrays,
    extract_array,
    get_array_backend,
    record_fallback,
    selection_to_arrow,
    selection_to_numpy,
    with_room_for_missing,
)
from pandas.lazy.backends.join_keys import (
    is_arrow_i64_key,
    is_i64_key,
    Packing,
    as_i8,
    int_values,
    joinable,
    key_packing,
    packed_keys,
    paired_keys,
    ranked_keys,
)
from pandas.lazy.backends.numpy.core import _argsort
from pandas.lazy.backends.numpy.join import (
    _BAIL,
    dense_unique_join,
    inner_join_indexers_i8,
    key_member_mask,
    members_in_pandas,
)
from pandas.lazy.backends.spill import (
    GraceHashJoiner,
    get_arrays_bytes,
)
from pandas.lazy.backends.types import (
    ArrayDict,
    is_index_col,
)
from pandas.lazy.cost import PARALLEL_TAKE_MIN_ROWS
from pandas.lazy.naming import fresh_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.base import (
    ExecutionContext,
    OrderDropped,
    PhysicalPlan,
    Projected,
    StreamedBatches,
)
from pandas.lazy.physical.late import (
    LateColumn,
    LateColumns,
    late_source,
    raw_items,
    raw_update,
    with_late,
)
from pandas.lazy.threads import (
    LazyPool,
    arrow_use_threads,
    elementwise_pool,
    on_elementwise_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas import DataFrame
    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.types import Schema


def _stable_row_order(rows: np.ndarray, n: int) -> np.ndarray:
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
    step = -(-n // pool._max_workers)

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
            return list(pool.map(lambda job: _take_one(*job), jobs))
        return [_take_one(arr, idx) for arr, idx in jobs]

    pool = elementwise_pool()
    piece = 262_144
    outs: list[Any] = []
    tasks: list[tuple[Any, ...]] = []
    for j, (arr, idx) in enumerate(jobs):
        if isinstance(arr, np.ndarray) and isinstance(idx, np.ndarray):
            out = np.empty(len(idx), dtype=arr.dtype)
            outs.append(out)
            tasks.extend((arr, idx, out, lo) for lo in range(0, len(idx), piece))
        else:
            outs.append(None)
            tasks.append((arr, idx, None, j))

    def run(task: tuple[np.ndarray, np.ndarray, np.ndarray, int]) -> None:
        arr, idx, out, lo = task
        if out is None:
            outs[lo] = _take_one(arr, idx)
        else:
            np.take(arr, idx[lo : lo + piece], out=out[lo : lo + piece], mode="clip")

    list(pool.map(run, tasks))
    return outs


def _selected(rows: np.ndarray | None, idx: np.ndarray) -> np.ndarray:
    """Positions ``idx`` into a selection's kept rows as source positions."""
    return idx if rows is None else parallel_index(rows, idx)


def _take_one(arr: ArrayLike, idx: ArrayLike) -> ArrayLike:
    if isinstance(arr, np.ndarray):
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return arr.take(idx)
    return dispatch_kernel("take", get_array_backend(arr), arr, idx)


def _without_missing_keys(
    left: list[PyArrowArray], right: list[PyArrowArray]
) -> tuple[pa.Table, pa.Table]:
    """The key columns of two tables such that missing keys match each other,
    which Arrow's joins never let them do: with a key of both sides that has
    any goes a column that tells which, and they get some one value."""
    columns: tuple[ArrayDict, ArrayDict] = ({}, {})
    for i, keys in enumerate(zip(left, right, strict=True)):
        filled = keys
        if all(key.null_count for key in keys):
            present = [key for key in keys if key.null_count < len(key)]
            value = pc.drop_null(present[0])[0] if present else None
            for out, key in zip(columns, keys, strict=True):
                out[f"missing{i}"] = pc.is_null(key)
            if value is None:
                continue
            filled = tuple(pc.fill_null(key, value) for key in keys)
        for out, key in zip(columns, filled, strict=True):
            out[f"key{i}"] = key
    return pa.table(columns[0]), pa.table(columns[1])


def _dense_membership_keep(
    left: ArrayLike, right: ArrayLike, semi: bool
) -> np.ndarray | None:
    """Positions of ``left`` whose value is (semi) / is not (anti) in
    ``right``, through a byte table over ``right``'s value range; None
    unless both are NumPy integer arrays and that range is small next to
    the inputs."""
    if not (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and left.dtype.kind in "iu"
        and right.dtype.kind in "iu"
    ):
        return None
    n = len(left)
    if len(right) == 0:
        return np.empty(0, dtype=np.intp) if semi else np.arange(n, dtype=np.intp)
    if n == 0:
        return np.empty(0, dtype=np.intp)
    # A byte table over the build side's value range, probed by row slices
    # on the join pool, then the kept positions by row slices as well (q4:
    # 6M lineitem keys against 57K orders, 17 ms when min/max, the bitmap
    # gather and flatnonzero each ran on one core).
    from pandas.lazy.physical.fused import nonzero_rows

    max_span = max(4 * (n + len(right)), 1 << 16)
    member = key_member_mask(left, right, max_span)
    if member is None:
        # a stray build value far from the rest: only the build values
        # inside the probe's own range can match
        lmin, lmax = left.min(), left.max()
        inside = right[(right >= lmin) & (right <= lmax)]
        if len(inside) == 0:
            member = np.zeros(n, dtype=bool)
        else:
            member = key_member_mask(left, inside, max_span)
            if member is None:
                return None
    if not semi:
        np.logical_not(member, out=member)
    return nonzero_rows(member)


class SelectedArrays(dict[Any, Any]):
    """A filter's output left in place for a join chain: the unfiltered
    columns plus ``rows``, the ascending positions of the rows kept.

    The chain gathers only the join key at ``rows`` and composes ``rows``
    into its row indices, so a payload column is gathered once, for the
    rows that survive the joins, instead of once by the filter and again
    by the chain. Produced only by a ``PhysicalFusedPipeline`` the planner
    marked ``chain_selection``; a consumer that cannot use the selection
    calls ``materialize()`` for the filtered columns.

    A large input comes with its filter still ``pending``: ``select`` runs
    it on first use of ``rows``. Until then the chain may pass
    ``reduce(member)``, a mask of the rows whose join key the other side
    has, and the filter tests only those rows (an inner join drops the
    others whatever the filter says).
    """

    def __init__(
        self,
        arrays: ArrayDict,
        rows: np.ndarray | None = None,
        select: Callable[..., Any] | None = None,
        filters: list[IRNode] | None = None,
        source: ArrayDict | None = None,
        filter_schema: Schema | None = None,
    ) -> None:
        super().__init__(arrays)
        self._rows = rows
        self._select = select
        # the pending filter itself (its predicates, the unprojected input
        # they read and its schema), for a consumer that runs it morsel by
        # morsel instead of calling ``select``
        self.filters = filters
        self.source = source
        self.filter_schema = filter_schema

    @property
    def pending(self) -> bool:
        return self._rows is None

    @property
    def rows(self) -> np.ndarray:
        if self._rows is None:
            assert self._select is not None
            self._rows = self._select(None)
        return self._rows

    def reduce(self, member: np.ndarray) -> None:
        """Run the pending filter on the rows ``member`` marks only."""
        assert self._rows is None and self._select is not None
        self._rows = self._select(member)

    def materialize(self) -> ArrayDict:
        return take_all_columns(dict(self), self.rows)


def selected_rows(arrays: ArrayDict) -> np.ndarray | None:
    """The rows a ``SelectedArrays`` keeps; None for plain columns or a
    selection that keeps every row."""
    if not isinstance(arrays, SelectedArrays):
        return None
    rows = arrays.rows
    if arrays and len(rows) == len(next(iter(arrays.values()))):
        return None
    return rows


# A pending filter is narrowed to the other side's join keys when that side
# has at most 1/_MEMBER_RATIO of its rows and the keys span a range a byte
# table covers cheaply.
_MEMBER_RATIO = 8
_MEMBER_MAX_SPAN = 1 << 27


def _reduce_pending(pending: SelectedArrays, key: str, present: ArrayLike) -> None:
    """Narrow ``pending``'s filter to the rows whose ``key`` occurs in
    ``present`` (the other side's join keys), when that side is small
    enough for it to pay."""
    keys = pending.get(key)
    if not (
        isinstance(keys, np.ndarray)
        and isinstance(present, np.ndarray)
        and keys.dtype.kind in "iu"
        and present.dtype.kind in "iu"
        and keys.dtype != np.dtype("uint64")
        and present.dtype != np.dtype("uint64")
        and len(present) * _MEMBER_RATIO <= len(keys)
    ):
        return

    member = key_member_mask(keys, present, min(_MEMBER_MAX_SPAN, 8 * len(keys)))
    if member is not None:
        pending.reduce(member)


def streamed_slot(base_arrays: list[ArrayDict | StreamedBatches]) -> int | None:
    """The place of the base that streams (``StreamedBatches`` not split by
    key), if any."""
    for i, arrays in enumerate(base_arrays):
        if isinstance(arrays, StreamedBatches) and arrays.split is None:
            return i
    return None


# A string column's int64 codes and dictionary (``string_codes``), or None
Encoder: TypeAlias = "Callable[[ArrayLike], tuple[np.ndarray, pa.Array] | None]"


@dataclass
class ChainBatch:
    """How a join chain runs for one batch of its streamed base (see
    physical/join_stream.py): the base's place, the other tables' kept
    lookups and the string coding shared by all batches."""

    root: int
    kept: Any
    encode: Encoder


def _morsel_pipelines() -> bool:
    from pandas import get_option

    return bool(get_option("compute.lazy.morsel_pipelines"))


def materialized(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` with a pending row selection (if any) applied."""
    if isinstance(arrays, SelectedArrays):
        return arrays.materialize()
    return arrays


class CompositeJoin:
    """Late-materialized join-chain result: bases + row indices, no payloads.

    Represents the output of a chain of inner joins as the original base
    ArrayDicts plus one row-index array per base (``None`` = identity) and a
    column→base map. Payload columns are gathered exactly once, in
    ``gather()``, by the topmost join of the chain.
    """

    def __init__(
        self,
        bases: list[LateColumns | ArrayDict],
        indices: list[np.ndarray | None],
        col_map: dict[str, int],
    ) -> None:
        self.bases = bases  # list[ArrayDict]
        self.indices = indices  # list[np.ndarray | None]
        self.col_map = col_map  # dict[str, int] — column name -> base pos
        # NumPy columns already gathered for a join key, at this composite's
        # rows; ``_parent`` is the composite this one extends plus the rows
        # kept of it, so a key gathered earlier in the chain is re-used by
        # a small in-cache take instead of a second gather out of the base.
        self._gathered: dict[str, np.ndarray] = {}
        self._parent: tuple[CompositeJoin, np.ndarray | None] | None = None

    @classmethod
    def from_arrays(cls, arrays: ArrayDict) -> CompositeJoin:
        data = with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
        return cls([data], [selected_rows(arrays)], dict.fromkeys(data, 0))

    def column(self, name: str) -> ArrayLike | None:
        """The (gathered) values of one column — used for join keys only."""
        b = self.col_map.get(name)
        if b is None:
            return None
        arr = self.bases[b].get(name)
        idx = self.indices[b]
        if idx is None:
            return arr
        if not isinstance(arr, np.ndarray) and joinable(arr, arr):
            return _take_one(arr, idx)
        if not isinstance(arr, np.ndarray):
            return None
        got = self._cached(name)
        if got is None:
            got = self._gathered[name] = parallel_index(arr, idx)
        return got

    def _cached(self, name: str) -> np.ndarray | None:
        """``name`` at this composite's rows if it (or an ancestor in the
        chain) already gathered it, else None."""
        got = self._gathered.get(name)
        if got is None and self._parent is not None:
            parent, rows = self._parent
            if parent.col_map.get(name) == self.col_map.get(name):
                up = parent._cached(name)
                if up is not None:
                    got = up if rows is None else parallel_index(up, rows)
                    self._gathered[name] = got
        return got

    def extend(
        self,
        chain_rows: np.ndarray | None,
        right_arrays: LateColumns | ArrayDict,
        right_idx: np.ndarray,
        drop_right_keys: set[str],
    ) -> CompositeJoin:
        """One more chain step: re-map every base through ``chain_rows`` and
        append the right side with its own row indices. ``drop_right_keys``
        are shared-name join keys already provided by the left side.
        ``chain_rows=None`` keeps every chain row in place (identity)."""
        if chain_rows is None:
            new_indices = list(self.indices)
        else:
            remap = [i for i, idx in enumerate(self.indices) if idx is not None]
            taken = parallel_take_many([(self.indices[i], chain_rows) for i in remap])
            new_indices = [chain_rows] * len(self.indices)
            for i, arr in zip(remap, taken, strict=True):
                new_indices[i] = arr
        new_indices.append(right_idx)
        bases = [*self.bases, right_arrays]
        col_map = dict(self.col_map)
        b_right = len(bases) - 1
        for n in right_arrays:
            if n not in drop_right_keys:
                col_map[n] = b_right
        out = CompositeJoin(bases, new_indices, col_map)
        out._parent = (self, chain_rows)
        return out

    def gather(
        self, names: set[str] | frozenset[str] | None = None, late: bool = False
    ) -> ArrayDict:
        """Materialize: one parallel gather per base, columns in merge order
        (only ``names``, when given). With ``late``, string columns come
        back as ``LateColumn``s (see physical/late.py)."""
        col_map = (
            self.col_map
            if names is None
            else {n: b for n, b in self.col_map.items() if n in names}
        )

        out: ArrayDict = {}
        jobs = []
        taken: list[str] = []
        for b, (base, idx) in enumerate(zip(self.bases, self.indices, strict=True)):
            pa_idx = None
            for n, a in raw_items(base):
                if col_map.get(n) != b:
                    continue
                if idx is None:
                    out[n] = a
                    continue
                if isinstance(a, LateColumn):
                    # still not needed: only its row numbers move
                    out[n] = a.take(idx)
                    continue
                if (
                    late
                    and len(idx) >= late_columns._LATE_MIN_ROWS
                    and isinstance(idx, np.ndarray)
                    and late_source(a)
                ):
                    # a string gather is put off until somebody reads it
                    out[n] = LateColumn(a, idx)
                    continue
                if isinstance(a, np.ndarray):
                    # only a column gathered at exactly these rows: walking
                    # the chain costs a take per step, more than one gather
                    got = self._gathered.get(n)
                    if got is not None:
                        out[n] = got
                        continue
                if not isinstance(a, np.ndarray) and isinstance(idx, np.ndarray):
                    if pa_idx is None:
                        pa_idx = selection_to_arrow(idx)
                    jobs.append((a, pa_idx))
                else:
                    jobs.append((a, idx))
                taken.append(n)
        out.update(zip(taken, parallel_take_many(jobs), strict=True))
        return with_late({n: out[n] for n in col_map})

    def n_rows(self) -> int:
        for base, idx in zip(self.bases, self.indices, strict=True):
            if idx is not None:
                return len(idx)
        return len(next(iter(self.bases[0].values()))) if self.bases[0] else 0

    def select_rows(self, keep: np.ndarray) -> None:
        """Keep only the chain rows ``keep`` (ascending positions)."""
        self._gathered = {n: parallel_index(a, keep) for n, a in self._gathered.items()}
        self._parent = None
        self.indices = [
            keep.astype(np.intp, copy=False)
            if idx is None
            else parallel_index(idx, keep)
            for idx in self.indices
        ]


def _is_arrow(arr: ArrayLike) -> bool:
    return isinstance(arr, (pa.Array, pa.ChunkedArray))


def _index_columns(arrays: ArrayDict) -> ArrayDict:
    """The row-index columns among ``arrays`` (``preserve_index``)."""
    return {n: a for n, a in arrays.items() if is_index_col(n)}


def _data_storage(*sides: ArrayDict) -> str:
    """'arrow' / 'numpy' / 'mixed' over the data (non-index) columns."""
    kinds = {
        "arrow" if _is_arrow(arr) else "numpy"
        for side in sides
        for name, arr in side.items()
        if not is_index_col(name)
    }
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if kinds else "numpy"


def _key_sort_indices(key: np.ndarray) -> np.ndarray:
    """Stable ascending order of one join key, computed in its storage."""
    if _is_arrow(key):
        return pc.sort_indices(key)
    return np.argsort(key, kind="stable")


def zero_copy_frame(arrays: ArrayDict) -> DataFrame:
    """Data columns as a DataFrame, each wrapped zero-copy in its storage."""
    from pandas import DataFrame

    return DataFrame(
        {n: array_to_pandas(a) for n, a in arrays.items() if not is_index_col(n)},
        copy=False,
    )


_PARALLEL_STRING_TAKE_MIN_ROWS = 10_000
_SPLIT_STRING_TAKE_MIN_ROWS = 20_000


def take_all_columns(
    input_arrays: ArrayDict, indices: ArrayLike, late: bool = True
) -> ArrayDict:
    """
    Apply gather indices to every column, in parallel for large data.

    indices may be a NumPy array or an Arrow array; it is converted once
    for the backends that need it rather than per column.

    String columns come back as ``LateColumn``s in a ``LateColumns`` dict
    (physical/late.py) unless ``late`` is False: their values are gathered
    when somebody reads them.
    """

    moved = {}
    if late:
        rows = None
        make = len(indices) >= late_columns._LATE_MIN_ROWS
        for name, arr in dict.items(input_arrays):
            if isinstance(arr, LateColumn):
                # still not needed: only its row numbers are selected
                moved[name] = arr.take(indices)
            elif make and late_source(arr):
                if rows is None:
                    rows = indices
                    if not isinstance(rows, np.ndarray):
                        rows = selection_to_numpy(rows)
                    if rows.dtype.kind != "i":
                        rows = rows.astype(np.intp)
                moved[name] = LateColumn(arr, rows)
    if moved:
        plain = {
            name: arr for name, arr in dict.items(input_arrays) if name not in moved
        }
        taken = take_all_columns(plain, indices, late=False) if plain else {}
        return LateColumns(
            (name, moved[name] if name in moved else taken[name])
            for name in dict.keys(input_arrays)
        )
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

    def take_one(item: tuple[str, ArrayLike]) -> tuple[str, ArrayLike]:
        name, arr = item
        backend = backends[name]
        idx = np_indices if backend == "numpy" else pa_indices
        return name, dispatch_kernel("take", backend, arr, idx)

    items = list(input_arrays.items())
    n_idx = len(indices)
    if (
        n_idx
        and isinstance(np_indices, np.ndarray)
        and all(len(a) == n_idx for a in input_arrays.values())
        and np_indices[0] == 0
        and np_indices[n_idx - 1] == n_idx - 1
        and bool((np_indices[1:] > np_indices[:-1]).all())
    ):
        # every row, in order (a join that matched each row once): nothing
        # to gather (q15: three supplier string columns)
        return dict(input_arrays)
    # A sparse gather out of columns far larger than the cache is bound by
    # cache misses, so it fans out much earlier (q19: 128K of 6M rows, five
    # columns, 8.4 ms on one core).
    big_source = n_idx >= _PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE and any(
        isinstance(a, np.ndarray) and a.nbytes >= _PARALLEL_INDEX_BIG_SOURCE
        for a in input_arrays.values()
    )
    # Arrow gathers variable-width values row by row, ~30x a fixed-width
    # row (q10: five string keys at 38K groups, 7 ms on one core).
    n_strings = sum(backend == "arrow" for backend in backends.values())
    strings = n_idx >= _PARALLEL_STRING_TAKE_MIN_ROWS and n_strings >= 2
    # ... and a lone string column is gathered in row pieces (q4: 57K order
    # priorities, q14: 76K part types, 3 ms each on one core)
    split = n_idx >= _SPLIT_STRING_TAKE_MIN_ROWS and n_strings >= 1

    on_pool = on_elementwise_thread()
    if split and not on_pool and isinstance(pa_indices, pa.Array):
        pool = elementwise_pool()
        n_pieces = min(pool._max_workers, n_idx // (_SPLIT_STRING_TAKE_MIN_ROWS // 2))
        step = -(-n_idx // n_pieces)
        tasks: list[tuple[str, ArrayLike, int | None]] = []
        chunked = set()
        for name, arr in items:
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
            return name, dispatch_kernel(
                "take", "arrow", arr, pa_indices.slice(lo, step)
            )

        pieces: dict[str, list[ArrayLike]] = {}
        for name, part in pool.map(run, tasks):
            pieces.setdefault(name, []).append(part)
        out = {}
        for name, _ in items:
            parts = pieces[name]
            col = parts[0] if len(parts) == 1 else pa.concat_arrays(parts)
            if name in chunked and isinstance(col, pa.Array):
                col = pa.chunked_array([col])
            out[name] = col
        return out
    if len(items) >= 2 and (n_idx >= PARALLEL_TAKE_MIN_ROWS or big_source or strings):
        if not on_pool:
            # leaf tasks on the shared pool (no pool per call)
            return dict(elementwise_pool().map(take_one, items))
        n_workers = min(thread_count(), len(items))
        with LazyPool(n_workers) as ex:
            return dict(ex.map(take_one, items))
    return dict(map(take_one, items))


# Coding pays once a key is gathered for at least this many joined rows.
_CODE_KEYS_MIN_ROWS = 10_000


def string_codes(arr: ArrayLike) -> tuple[np.ndarray, pa.Array] | None:
    """(int64 codes, dictionary) of a single-chunk Arrow string array, a
    null coded -1; None for anything else."""
    cached = _cached_string_codes(arr)
    if cached is not None:
        return cached
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks != 1:
            return None
        arr = arr.chunk(0)
    if not isinstance(arr, pa.Array) or not (
        pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)
    ):
        return None
    encoded = pa.compute.dictionary_encode(arr)
    codes = selection_to_numpy(encoded.indices.fill_null(-1))
    return codes.astype(np.int64, copy=False), encoded.dictionary


def gathered_string_codes(
    arr: ArrayLike, idx: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], Callable[..., Any], pa.Array] | None:
    """``string_codes(arr)`` at the rows ``idx``, as ``(gather job, finish,
    dictionary)``: the job is an ``(array, idx)`` pair for
    ``parallel_take_many`` and ``finish`` turns what it gathered into the
    int64 codes. A column with kept one-byte codes is gathered as bytes
    and widened after, where widening the whole column first wrote eight
    bytes for every row of the base (q16 at SF-10: 2M part rows, 7 ms on
    one core in each run). None when the column cannot be coded."""

    coded = column_codes(arr)
    if coded is not None:
        has_null = coded.has_null

        def widen(taken: np.ndarray) -> np.ndarray:
            codes = taken.astype(np.int64)
            if has_null:
                codes[taken == 255] = -1
            return codes

        return (coded.codes, idx), widen, coded.dictionary
    res = string_codes(arr)
    if res is None:
        return None
    return (res[0], idx), (lambda taken: taken), res[1]


def _cached_string_codes(arr: ArrayLike) -> tuple[np.ndarray, pa.Array] | None:
    """``string_codes`` from the column's kept one-byte codes, when it has
    them (``backends.arrow.codes``); None otherwise."""

    coded = column_codes(arr)
    if coded is None:
        return None
    codes = coded.codes.astype(np.int64)
    if coded.has_null:
        codes[coded.codes == 255] = -1
    return codes, coded.dictionary


def decode_group_keys(result: ArrayDict, dictionaries: ArrayDict) -> ArrayDict:
    """Replace coded group keys by their strings. A group whose code is -1
    had a null key, which a group-by drops."""
    keep = None
    for name in dictionaries:
        valid = np.asarray(result[name]) >= 0
        if not valid.all():
            keep = valid if keep is None else keep & valid
    if keep is not None:
        result = take_all_columns(result, np.flatnonzero(keep))
    out = dict(result)
    for name, dictionary in dictionaries.items():
        codes = np.asarray(out[name]).astype(np.int64, copy=False)
        out[name] = dictionary.take(pa.array(codes))
    return out


# =============================================================================
# Join Nodes
# =============================================================================


def same_type(a: ArrayLike, b: ArrayLike) -> bool:
    """Whether two columns have one dtype, in the same storage."""
    return getattr(a, "dtype", None) == getattr(b, "dtype", None) and (
        getattr(a, "type", None) == getattr(b, "type", None)
    )


def _one_key(
    left: list[ArrayLike], right: list[ArrayLike]
) -> tuple[np.ndarray, np.ndarray] | None:
    """The key columns of two tables with rows as one int64 column each.

    One pair of NumPy keys passes through. Two are packed over the range of
    both sides, so a side's distinct keys stay distinct. What does not fit,
    and the other kinds, are numbered by one side's keys, -1 for any that it
    does not have."""
    if len(left) == 1 and is_i64_key(left[0]) and is_i64_key(right[0]):
        return as_i8(left[0]), as_i8(right[0])
    if len(left) == 2 and all(map(is_i64_key, [*left, *right])):
        cols = cast("list[np.ndarray]", left), cast("list[np.ndarray]", right)
        packing = _shared_packing(*cols)
        if packing is not None:
            return packed_keys(cols[0], packing), packed_keys(cols[1], packing)
    return paired_keys(left, right)


def _shared_packing(left: list[np.ndarray], right: list[np.ndarray]) -> Packing | None:
    """``key_packing`` of two key columns over the rows of both tables."""
    first, second = (
        np.array(
            [
                min(int(a.min()), int(b.min())),
                max(int(a.max()), int(b.max())),
            ]
        )
        for a, b in zip(left, right, strict=True)
    )
    return key_packing(first, second)


def with_unmatched(
    left_rows: np.ndarray,
    right_rows: np.ndarray,
    n_left: int,
    matches: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The row pairs of a left join from those of the inner join, left rows
    in order: each of the ``n_left`` left rows without a match at its place,
    with right row -1. ``matches`` counts each left row's; None when none
    has more than one."""
    if matches is None:
        if len(left_rows) == n_left:
            return left_rows, right_rows
        out = np.full(n_left, -1, dtype=np.int64)
        out[left_rows] = right_rows
        return np.arange(n_left, dtype=np.int64), out
    has = matches > 0
    if bool(has.all()):
        return left_rows, right_rows
    per_row = np.maximum(matches, 1)
    out = np.full(int(per_row.sum()), -1, dtype=np.int64)
    out[np.repeat(has, per_row)] = right_rows
    return np.repeat(np.arange(n_left, dtype=np.int64), per_row), out


def take_or_missing(columns: ArrayDict, rows: np.ndarray) -> ArrayDict:
    """``columns`` at ``rows``, missing where the row is -1: NumPy numbers
    as float64 with NaN, times with NaT, Arrow columns with nulls."""
    missing = rows < 0
    if not missing.any():
        return take_all_columns(columns, rows)
    safe = np.where(missing, 0, rows)
    arrow_rows = None
    out: ArrayDict = {}
    for name, arr in columns.items():
        if not len(arr):
            # (a table without rows: every row is missing)
            out[name] = _all_missing(arr, len(rows))
            continue
        if _is_arrow(arr):
            if arrow_rows is None:
                arrow_rows = pa.array(rows, mask=missing)
            out[name] = arr.take(arrow_rows)
            continue
        if arr.dtype.kind in "iu":
            arr = arr.astype(np.float64)
        vals = parallel_index(arr, safe)
        vals[missing] = np.nan if arr.dtype.kind == "f" else np.array("NaT", arr.dtype)
        out[name] = vals
    return out


def _order_by(keys: list[np.ndarray]) -> np.ndarray:
    """The stable order of rows by ``keys``, the first the most telling."""
    order = None
    while keys:
        key = keys.pop()
        packing = key_packing(keys[-1], key) if keys else None
        if packing is not None:
            keys[-1] = packed_keys([keys[-1], key], packing)
            continue
        if order is None:
            order = _argsort(key)
        else:
            order = parallel_index(order, _argsort(parallel_index(key, order)))
    assert order is not None
    return order


def _from_either(
    left: ArrayLike, left_rows: np.ndarray, right: ArrayLike, right_rows: np.ndarray
) -> ArrayLike:
    """A key column of an outer join: ``left`` at ``left_rows``, ``right`` at
    ``right_rows`` where that is -1."""
    there = left_rows >= 0
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        out = np.empty(len(left_rows), dtype=left.dtype)
        out[there] = parallel_index(left, left_rows[there])
        out[~there] = parallel_index(right, right_rows[~there])
        return out
    assert not isinstance(left, np.ndarray) and not isinstance(right, np.ndarray)
    both = pa.chunked_array([*_chunks(left), *_chunks(right)], type=left.type)
    rows = np.where(there, left_rows, right_rows + len(left))
    return _take_one(both, rows)


def _masked_integers(arr: pa.Array | pa.ChunkedArray) -> ExtensionArray:
    """An Arrow integer column as a pandas nullable one (``pandas.array`` goes
    through floats when some are missing)."""
    from pandas.arrays import IntegerArray

    values = int_values(arr, 1).astype(arr.type.to_pandas_dtype(), copy=False)
    return IntegerArray(values, np.asarray(arr.is_null()))


def _chunks(arr: pa.Array | pa.ChunkedArray) -> list[pa.Array]:
    return arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]


def _all_missing(arr: ArrayLike, n: int) -> ArrayLike:
    if not isinstance(arr, np.ndarray):
        return pa.nulls(n, arr.type)
    if arr.dtype.kind in "mM":
        return np.full(n, np.array("NaT", arr.dtype))
    return np.full(n, np.nan, arr.dtype if arr.dtype.kind == "f" else np.float64)


def takes_missing(arr: ArrayLike) -> bool:
    """Whether ``take_or_missing`` can gather the column."""
    return _is_arrow(arr) or (isinstance(arr, np.ndarray) and arr.dtype.kind in "iufMm")


@dataclass
class PhysicalHashJoin(PhysicalPlan):
    """
    Hash-based join with build/probe optimization.

    Good for equi-joins with reasonable key cardinality.
    Uses kernel dispatch for efficient join on Arrow or NumPy arrays.

    Build/Probe Optimization
    ------------------------
    For inner joins and semi/anti joins, the hash table is built on the
    smaller side for optimal performance. This reduces memory usage and
    improves cache locality.

    - Inner join: Build on smaller side, probe with larger
    - Left join: Must build on right (probe side is left)
    - Right join: Must build on left (probe side is right)
    - Outer join: No optimization (need both sides)

    Grace Hash Join (Spill-Enabled)
    -------------------------------
    When spilling is enabled and data exceeds memory budget, this operator
    uses Grace hash join:

    1. Partition both sides by hash of join key(s) into N partitions
    2. Spill partitions to disk
    3. For each partition pair (i, i): load into memory and perform regular hash join
    4. Concatenate results from all partition joins

    This allows joining datasets larger than available memory.
    """

    left: PhysicalPlan
    right: PhysicalPlan
    on: tuple[str, ...] | None
    left_on: tuple[str, ...] | None
    right_on: tuple[str, ...] | None
    how: Literal["inner", "left", "right", "outer", "cross", "semi", "anti"]
    suffix: tuple[str, str]
    schema: Schema

    # Estimated row counts for build/probe optimization (set by planner)
    left_rows_estimate: int | None = None
    right_rows_estimate: int | None = None
    # Set by the decision layer when this join feeds an order-insensitive
    # sink (groupby/sort/distinct) and key types are acero-safe: routes
    # to Arrow's internally-parallel hash join (~4x at 10M x 1M). Joins
    # whose row order is observable keep pd.merge's order.
    planned_acero: bool = False
    # Nothing downstream sees the order of the rows of a left, outer, semi or
    # anti join (set by the decision layer): one with a right table too large
    # to hold may give them part by part (physical/join_side.py), and says so
    # in ``order_dropped``.
    order_free: bool = False
    order_dropped: OrderDropped = field(default_factory=OrderDropped, compare=False)
    # ... or only sorts that check for ties if it did (the query then runs
    # again, so an order that costs little is kept)
    ties_checked: bool = False
    # Whether the result is taken in batches (set by the pipeline executor):
    # an outer join whose order is seen may then run by ranges of its key
    # (physical/join_ranges.py)
    gives_batches: bool = False

    def key_pairs(self) -> list[tuple[str, str]] | None:
        """The key columns joined to each other, ``(left, right)``; None
        for a join without equal lists of them."""
        if self.on is not None:
            return [(k, k) for k in self.on]
        if self.left_on is None or self.right_on is None:
            return None
        if len(self.left_on) != len(self.right_on):
            return None
        return list(zip(self.left_on, self.right_on, strict=True))

    def as_left_join(self) -> PhysicalHashJoin:
        """This right join as a left one with its tables swapped: the same
        rows, in the same order, with the columns in ``schema``'s."""
        assert self.how == "right"
        return dataclasses.replace(
            self,
            left=self.right,
            right=self.left,
            left_on=self.right_on,
            right_on=self.left_on,
            how="left",
            suffix=(self.suffix[1], self.suffix[0]),
            left_rows_estimate=self.right_rows_estimate,
            right_rows_estimate=self.left_rows_estimate,
        )

    def streams(self) -> bool:
        """Whether a side comes batch by batch (physical/join_side.py)."""
        return any(isinstance(side, StreamedBatches) for side in self.children())

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The result batch by batch, one per batch of a left side that
        streams, else one."""
        if not self.streams():
            yield self.execute(context)
            return
        from pandas.lazy.physical import join_side

        yield from join_side.side_batches(self, context)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if self.streams():
            from pandas.lazy.physical import join_stream

            return join_stream.joined(self.execute_batches(context))
        # Every other path needs both sides materialized (a hash join needs
        # the full build side): done once up front, side by side, and the
        # join strategy chosen from their actual sizes.
        left_arrays, right_arrays = self._execute_sides_parallel(context)
        return self.widened(self._join_arrays(context, left_arrays, right_arrays))

    def widened(self, result: ArrayDict) -> ArrayDict:
        """``result`` with its columns in their planned types where rows of
        the other side may be missing (ints come as float64 even if none
        is)."""
        if self.how in ("left", "right", "outer"):
            fields = self.schema.fields
            for name, arr in list(dict.items(result)):
                if isinstance(arr, np.ndarray):
                    widened = with_room_for_missing(arr, fields.get(name))
                    if widened is not arr:
                        dict.__setitem__(result, name, widened)
        return result

    def _join_arrays(
        self,
        context: ExecutionContext,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict:
        """Join two materialized sides — the whole strategy ladder.

        Split from ``execute`` so PhysicalJoinChain can run any chain step on
        already-materialized arrays with exactly this node's semantics
        (spill-aware Grace, pd.merge/Cython fast paths, acero).
        """
        equi = self.on is not None or (
            self.left_on is not None and self.right_on is not None
        )

        # Out-of-core: spill to a Grace hash join, but only when the
        # materialized inputs actually exceed the operator memory budget.
        # Size-triggered (not merely spill-enabled), so turning spilling on no
        # longer pessimizes small joins - those fall through to the fast
        # in-memory pd.merge below; only genuinely large joins partition/spill.
        # Only inner joins spill: the Grace path's single-sided partitions need
        # null-padding of the missing side, which is not implemented (it would
        # crash / drop columns), so left/right/outer fall through to the
        # in-memory pd.merge below rather than partitioning.
        if (
            context.spill_enabled
            and context.spill_manager is not None
            and self.how == "inner"
            and equi
        ):
            assert context._spill_config is not None
            budget = context._spill_config.operator_budget_mb * 1024 * 1024
            in_memory_bytes = get_arrays_bytes(left_arrays) + get_arrays_bytes(
                right_arrays
            )
            if in_memory_bytes > budget:
                return self._execute_grace_hash_join(context, left_arrays, right_arrays)

        # pd.merge fast path. pd.merge IS the eager-pandas semantics this join
        # promises to match - so it is row-order- and null-correct by
        # construction (no acero-safe key gate needed) - and it is the fastest
        # path measured on the H2O db-benchmark: it beats both the custom
        # indexer hash join and Arrow/acero by 2-7x, because acero's parallel
        # join is undone by the Arrow<->pandas round-trip on payload columns.
        # Used for in-memory equi-joins whose index is not observed downstream
        # (the default RangeIndex regenerates at output); for the others the
        # left's index comes along (below).
        if (
            self.how in ("inner", "left", "right", "outer")
            and equi
            and not context.preserve_index
            and not context.user_set_index
        ):
            return self._execute_pandas_merge(left_arrays, right_arrays)

        # Acero fast path (planned): only when the index is not observed
        # downstream - index columns cannot survive an order-destroying
        # join meaningfully, and the default RangeIndex is regenerated
        # at output anyway.
        if (
            self.planned_acero
            and not context.preserve_index
            and not context.user_set_index
            and _data_storage(left_arrays, right_arrays) == "arrow"
        ):
            return self._execute_acero_join(left_arrays, right_arrays)

        # Separate index columns - we'll include left index in join to preserve it
        left_index_cols = {k: v for k, v in left_arrays.items() if is_index_col(k)}
        left_data = {k: v for k, v in left_arrays.items() if not is_index_col(k)}
        right_data = {k: v for k, v in right_arrays.items() if not is_index_col(k)}

        # Include left index columns in left_data so they get the same row selection
        # This allows index preservation when preserve_index=True is used
        left_data_with_index = {**left_data, **left_index_cols}

        # Cross join requires special handling (no kernel, use DataFrame)
        if self.how == "cross":
            return self._execute_cross_join(left_data_with_index, right_data)

        # Semi and anti joins
        if self.how in ("semi", "anti"):
            return self._execute_semi_anti_join(left_data_with_index, right_data)

        # The left's index rides along as one of its columns
        if self.how in ("inner", "left", "right", "outer") and equi:
            return self._execute_pandas_merge(
                left_arrays, right_arrays, keep_left_index=True
            )

        # (not Arrow's join: its threads hand back the chunks of a chunked
        # input in any order)
        return self._execute_dataframe_join(left_arrays, right_arrays, context)

    def _reorder_columns(self, result: ArrayDict) -> ArrayDict:
        """Reorder result columns to match schema order."""
        schema_cols = self.schema.names
        raw = dict.__getitem__  # late columns stay late
        # Filter to only columns that exist in result
        ordered = {}
        for col in schema_cols:
            if col in result:
                ordered[col] = raw(result, col)
        # Add any extra columns not in schema (shouldn't happen, but be safe)
        for col in result:
            if col not in ordered:
                ordered[col] = raw(result, col)
        return with_late(ordered)

    def _execute_semi_anti_join(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
    ) -> ArrayDict:
        """Execute semi or anti join."""

        kernel_name = "semi_join" if self.how == "semi" else "anti_join"
        if self.on is not None:
            lkeys = rkeys = list(self.on)
        else:
            lkeys = list(self.left_on or ())
            rkeys = list(self.right_on or ())

        lk = {k: left_data[k] for k in lkeys}
        rk = {k: right_data[k] for k in rkeys}
        paired = paired_keys([*lk.values()], [*rk.values()])
        if paired is not None:
            ask, among = paired
            keep = _dense_membership_keep(ask, among, self.how == "semi")
            if keep is not None:
                return {
                    n: parallel_index(a, keep)
                    if isinstance(a, np.ndarray)
                    else take_all_columns({n: a}, keep)[n]
                    for n, a in left_data.items()
                }
            # (one number for all the keys)
            lkeys, rkeys = lkeys[:1], rkeys[:1]
            lk, rk = {lkeys[0]: ask}, {rkeys[0]: among}

        # Keep-positions are computed from the key columns only, in their
        # storage; every left column is then gathered in its own storage.
        pos = fresh_name("__semi_pos__", {*lkeys, *rkeys})
        n_left = len(next(iter(left_data.values()))) if left_data else 0
        positions = np.arange(n_left, dtype=np.int64)
        key_storage = _data_storage(lk, rk)
        on = {"keys": lkeys} if lkeys == rkeys else {}
        if not on:
            on = {"left_keys": lkeys, "right_keys": rkeys}
        if key_storage == "arrow":
            # (the kernel joins on shared names)
            left_table, right_table = _without_missing_keys(
                [*lk.values()], [*rk.values()]
            )
            names = left_table.column_names
            out = dispatch_kernel(
                kernel_name,
                "arrow",
                left_table.append_column(pos, selection_to_arrow(positions)),
                right_table,
                keys=names,
            )
            keep = np.sort(selection_to_numpy(out.column(pos)))
        elif key_storage == "numpy" and has_kernel(kernel_name, "numpy"):
            out = dispatch_kernel(
                kernel_name,
                "numpy",
                {**lk, pos: positions},
                rk,
                keys=on.get("keys"),
                left_keys=on.get("left_keys"),
                right_keys=on.get("right_keys"),
            )
            keep = out[pos]
        else:
            # mixed key storage: eager pandas membership (``isin``)
            record_fallback(
                self.how + "_join",
                f"{key_storage} key storage",
                "coercion" if key_storage == "mixed" else "coverage",
            )
            member = members_in_pandas(
                [array_to_pandas(lk[k]) for k in lkeys],
                [array_to_pandas(rk[k]) for k in rkeys],
            )
            keep = np.flatnonzero(member if self.how == "semi" else ~member)
        return take_all_columns(left_data, keep)

    def _execute_acero_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict:
        """Order-free join through Arrow's internally-parallel hash join.

        Used only when the decision layer planned it (consumer sink is
        order-insensitive, key types acero-safe) and the runtime index
        guards passed. Index columns are dropped: row order does not
        survive, and the caller's sink does not observe it.
        """

        def to_table(arrays: ArrayDict) -> pa.Table:
            cols = {}
            for name, arr in arrays.items():
                if is_index_col(name):
                    continue
                cols[name] = arr  # all-Arrow (gated by the caller)
            return pa.table(cols)

        left_table = to_table(left_arrays)
        right_table = to_table(right_arrays)

        if self.on is not None:
            keys = list(self.on)
            right_keys = keys
        else:
            keys = list(self.left_on or ())
            right_keys = list(self.right_on or ())

        join_type = "inner" if self.how == "inner" else "left outer"
        result = left_table.join(
            right_table,
            keys=keys,
            right_keys=right_keys,
            join_type=join_type,
            left_suffix=self.suffix[0],
            right_suffix=self.suffix[1],
            use_threads=arrow_use_threads(),
        )
        out: ArrayDict = {name: result.column(name) for name in result.column_names}
        return self._reorder_columns(out)

    def _single_key_pair(self) -> tuple[str, str] | None:
        """(left name, right name) of an inner join on one key pair."""
        if self.how != "inner":
            return None
        if self.on is not None:
            return (self.on[0], self.on[0]) if len(self.on) == 1 else None
        if (
            self.left_on is not None
            and self.right_on is not None
            and len(self.left_on) == len(self.right_on) == 1
        ):
            return self.left_on[0], self.right_on[0]
        return None

    def _join_key_arrays_i64(
        self, left_get: Callable[..., Any], right_get: Callable[..., Any]
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]] | None:
        """This join's key pairs as one int64 array per side, equal where the
        keys are, with the pairs; None for keys that are neither integers nor
        text (backends/join_keys.py), an empty side, or a shared name whose
        columns differ in type (``pd.merge`` widens them).
        """
        pairs = self.key_pairs()
        if not pairs:
            return None
        larrs, rarrs = [], []
        for ln, rn in pairs:
            la, ra = left_get(ln), right_get(rn)
            if la is None or ra is None or not (len(la) and len(ra)):
                return None
            if ln == rn and not same_type(la, ra):
                return None
            larrs.append(la)
            rarrs.append(ra)
        one = _one_key(larrs, rarrs)
        return None if one is None else (*one, pairs)

    def _compose_step(
        self,
        left_comp: CompositeJoin,
        right_arrays: ArrayDict,
        preserve_order: bool = True,
        right_rows: np.ndarray | None = None,
    ) -> CompositeJoin | None:
        """Late-materialization chain step: join without gathering payloads.

        Given the running chain as a ``CompositeJoin`` and this step's
        materialized right side, return the extended composite — or ``None``
        when this step is ineligible at runtime (the chain driver then
        materializes and joins through ``_join_arrays``, degrading
        gracefully).

        Eligibility per step mirrors ``_try_cython_join``: inner, integer
        or text keys, no overlapping payload names.

        ``right_rows`` is the right side's pending selection (see
        ``SelectedArrays``): its key is gathered at those rows and the
        step's right row indices are mapped through them, so
        ``right_arrays`` stays unfiltered.
        """
        if self.how != "inner":
            return None
        right_get: Any = right_arrays.get
        if right_rows is not None:

            def right_get(name: str) -> ArrayLike | None:
                arr = right_arrays.get(name)
                if arr is None or right_rows is None:
                    return arr
                if isinstance(arr, np.ndarray):
                    return parallel_index(arr, right_rows)
                # (else the driver materializes this side)
                return _take_one(arr, right_rows) if joinable(arr, arr) else None

        resolved = self._join_key_arrays_i64(left_comp.column, right_get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        if (set(left_comp.col_map) & set(right_arrays)) - shared:
            return None  # driver materializes and joins via _join_arrays

        dense = None
        if 4 * len(lk64) < len(rk64) <= 8 * len(lk64):
            # A large right side with unique, dense keys (a primary key such
            # as o_orderkey) still builds cheaply as a position array, and the
            # natural direction needs no order-restoring sort. Only up to 8x:
            # past that the hash build on the small left wins (q3, q5).
            dense = dense_unique_join(lk64, rk64, None)
        if dense is None and not preserve_order and len(lk64) <= 8 * len(rk64):
            # order-free: a unique, dense chain key (q5's customer keys)
            # builds a position array and the right side probes it, skipping
            # the hash build over the duplicated right keys. Also when the
            # chain is the larger side (q10: 150K customers against 57K
            # filtered orders, 6 ms hashed and 0.2 ms this way).
            swapped = dense_unique_join(rk64, lk64, None)
            if swapped is not None:
                right_idx, chain_rows = swapped
                right_idx = _selected(right_rows, right_idx)
                return left_comp.extend(chain_rows, right_arrays, right_idx, shared)
        info: dict[str, bool] = {}
        if dense is not None:
            chain_rows, right_idx = dense
            info["right_unique"] = True
        elif len(rk64) <= 4 * len(lk64):
            # Natural: build right, probe the chain in row order — preserves
            # pd.merge's cascade order by construction.
            chain_rows, right_idx = inner_join_indexers_i8(lk64, rk64, info=info)
        if info.get("right_unique") and len(chain_rows) == len(lk64):
            # Unique right keys and every chain row matched: the output is
            # the chain's rows in order (a fact table against a dimension's
            # primary key), so nothing is re-mapped and base columns stay
            # zero-copy.
            right_idx = _selected(right_rows, right_idx)
            return left_comp.extend(None, right_arrays, right_idx, shared)
        if dense is not None or len(rk64) <= 4 * len(lk64):
            pass
        elif preserve_order:
            right_probe, chain_build = inner_join_indexers_i8(rk64, lk64)
            order = _stable_row_order(chain_build, len(lk64))
            chain_rows = chain_build[order]
            right_idx = right_probe[order]
        else:
            # Order-free chain: keep the kernel's probe-major order.
            right_idx, chain_rows = inner_join_indexers_i8(rk64, lk64)

        right_idx = _selected(right_rows, right_idx)
        return left_comp.extend(chain_rows, right_arrays, right_idx, shared)

    def _suffixed_columns(
        self,
        left_cols: ArrayDict,
        right_cols: ArrayDict,
        shared: set[str],
    ) -> tuple[ArrayDict, ArrayDict] | None:
        """Both sides with ``pd.merge``'s suffixes on names they have in common.

        A name in both frames that is not a same-named join key gets the
        left suffix on the left and the right suffix on the right, as
        ``pd.merge`` names them (TPC-H q2 joins ``p_partkey`` to
        ``ps_partkey`` while the left side carries its own ``ps_partkey``).
        Returns None, which leaves the join to ``pd.merge`` and its own
        rules and errors, when a suffix is empty or a suffixed name meets
        another column.
        """
        overlap = (set(left_cols) & set(right_cols)) - shared
        if not overlap:
            return left_cols, right_cols
        lsuffix, rsuffix = self.suffix
        if not (isinstance(lsuffix, str) and isinstance(rsuffix, str)):
            return None
        if not lsuffix or not rsuffix or lsuffix == rsuffix:
            return None
        if not all(isinstance(name, str) for name in overlap):
            return None
        taken = (set(left_cols) | set(right_cols)) - overlap
        added = {name + sfx for name in overlap for sfx in (lsuffix, rsuffix)}
        if added & taken or len(added) != 2 * len(overlap):
            return None
        raw = dict.__getitem__  # late columns stay late
        left = {
            (n + lsuffix if n in overlap else n): raw(left_cols, n) for n in left_cols
        }
        right = {
            (n + rsuffix if n in overlap else n): raw(right_cols, n) for n in right_cols
        }
        return with_late(left), with_late(right)

    def _try_cython_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict | None:
        """Single-pass Cython hash join for inner equi-joins on integer or
        text keys (``_join_key_arrays_i64``).

        ``pd.merge``'s factorize-then-join machinery is the dominant cost of
        analytical join pipelines (measured: ~52% of TPC-H q5 in
        ``_factorize_keys`` alone). ``pandas._libs.lazy_join`` replaces it
        with a CSR-grouped hash table and a probe whose count/fill passes
        are ``nogil`` and thread-parallel — measured 7-11x over ``pd.merge``
        on the dominant TPC-H join shapes at the indexer level.

        Row order is exactly ``pd.merge``'s inner order. The kernel builds on
        the RIGHT and probes the LEFT in row order, which IS that order; when
        the right side is much larger we build on the LEFT instead (hash
        builds should be on the small side) and restore left-row-major order
        with one stable integer argsort of the output indices.

        Falls through to ``pd.merge`` (returns None) unless: inner join,
        integer or text keys (uint64 excluded — its upper range cannot
        round-trip through int64), and no overlapping payload names (keeps
        output naming trivially identical to pd.merge).
        """
        if self.how != "inner":
            return None
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        resolved = self._join_key_arrays_i64(left_cols.get, right_cols.get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        renamed = self._suffixed_columns(left_cols, right_cols, shared)
        if renamed is None:
            return None
        left_cols, right_cols = renamed

        # No size or hit-rate gate: the kernel's indexers plus the parallel
        # per-column gathers beat pd.merge at every shape measured (2-3x on
        # wide payloads, fan-out or not). An earlier gate sent wide joins
        # with a smaller side over 500K rows, or more than half the probes
        # hitting, to pd.merge, whose key factorization then took 85 of
        # TPC-H q14's 143 ms at SF-10.
        cap = None
        if 4 * len(lk64) < len(rk64) <= 8 * len(lk64):
            # see _compose_step: a unique, dense large right side builds
            # cheaply and keeps the natural (order-preserving) direction

            dense = dense_unique_join(lk64, rk64, cap)
            if dense is _BAIL:
                return None
        else:
            dense = None
        if dense is not None:
            left_idx, right_idx = dense
        elif len(rk64) <= 4 * len(lk64):
            # Natural direction: build right, probe left → pd.merge order.
            result = inner_join_indexers_i8(lk64, rk64, max_hit_fraction=cap)
            if result is None:
                return None
            left_idx, right_idx = result
        else:
            # Right side much larger: build on the (small) left, probe with
            # the right, then restore left-row-major order. NumPy's stable
            # sort on integers is a radix sort.
            result = inner_join_indexers_i8(rk64, lk64, max_hit_fraction=cap)
            if result is None:
                return None
            right_probe, left_build = result
            order = _stable_row_order(left_build, len(lk64))
            left_idx = left_build[order]
            right_idx = right_probe[order]

        out: ArrayDict = {}
        raw_update(out, take_all_columns(left_cols, left_idx))
        right_gather = {n: a for n, a in right_cols.items() if n not in shared}
        raw_update(out, take_all_columns(right_gather, right_idx))
        raw_update(out, take_all_columns(_index_columns(left_arrays), left_idx))
        return with_late(out)

    def _try_cython_left_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict | None:
        """Left equi-join on integer or text keys through the CSR kernel (q13).

        The inner indexers are left-row-major with right matches in right
        order; each unmatched left row is slotted in at its place with right
        index -1, which reproduces ``pd.merge(how="left")`` row order. Right
        payloads are gathered with missing values where ``pd.merge`` puts
        them: NumPy ints and floats become float64 with NaN (ints only when
        something is missing), datetimes get NaT, Arrow columns get nulls.
        Any other right column (bool, object, ...) returns None.
        """
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        resolved = self._join_key_arrays_i64(left_cols.get, right_cols.get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        renamed = self._suffixed_columns(left_cols, right_cols, shared)
        if renamed is None:
            return None
        left_cols, right_cols = renamed
        right_gather = {n: a for n, a in right_cols.items() if n not in shared}
        if not all(map(takes_missing, right_gather.values())):
            return None

        n_left = len(lk64)
        swapped = dense_unique_join(rk64, lk64, None) if len(rk64) > len(lk64) else None
        if swapped is not None:
            # unique, dense left keys (customer.c_custkey): build on the left,
            # probe the large right, then order left-major with a counting
            # sort, which keeps each left row's matches in right order
            from pandas._libs.algos import groupsort_indexer

            ri, li = swapped
            order, counts = groupsort_indexer(li.astype(np.intp, copy=False), n_left)
            ri = parallel_index(ri, order)
            matches = counts[1:]
            li = np.repeat(np.arange(n_left, dtype=np.int64), matches)
        else:
            info: dict[str, bool] = {}
            li, ri = inner_join_indexers_i8(lk64, rk64, info=info)
            matches = None
            if not info.get("right_unique"):
                matches = np.bincount(li, minlength=n_left)
        left_rows, right_rows = with_unmatched(li, ri, n_left, matches)
        out: ArrayDict = {}
        raw_update(out, take_all_columns(left_cols, left_rows))
        raw_update(out, take_or_missing(right_gather, right_rows))
        raw_update(out, take_all_columns(_index_columns(left_arrays), left_rows))
        return with_late(out)

    def _outer_join(
        self, left_arrays: ArrayDict, right_arrays: ArrayDict
    ) -> ArrayDict | None:
        """Outer equi-join on integer or text keys: the row pairs of the left
        join, then the right rows without a match, put in the order of their
        keys as ``pd.merge`` has them (missing ones last). None when the keys
        or columns need ``pd.merge`` itself."""
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        if not self.pairs_rows(left_cols, right_cols):
            return None
        pairs = self.key_pairs() or []
        left_keys = [left_cols[a] for a, _ in pairs]
        right_keys = [right_cols[b] for _, b in pairs]
        if not (
            len(left_keys[0])
            and len(right_keys[0])
            and all(map(joinable, left_keys, right_keys))
        ):
            return None
        ordered = not self.order_free or self.ties_checked
        if ordered:
            ranks = list(map(ranked_keys, left_keys, right_keys))
            if None in ranks:
                return None
            left_keys, right_keys = map(list, zip(*ranks, strict=True))
        one = _one_key(left_keys, right_keys)
        if one is None:
            return None
        lk64, rk64 = one
        info: dict[str, bool] = {}
        li, ri = inner_join_indexers_i8(lk64, rk64, info=info)
        alone = np.ones(len(rk64), dtype=bool)
        alone[ri] = False
        matches = None
        if not info.get("right_unique"):
            matches = np.bincount(li, minlength=len(lk64))
        left_rows, right_rows = with_unmatched(li, ri, len(lk64), matches)
        del li, ri, matches  # (as long as the result each)
        n_left = len(left_rows)
        rest = np.flatnonzero(alone)
        if len(rest):
            none = np.full(len(rest), -1, dtype=np.int64)
            left_rows = np.concatenate([left_rows, none])
            right_rows = np.concatenate([right_rows, rest])
        if ordered:
            order = _order_by(
                [
                    np.concatenate([parallel_index(lk, left_rows[:n_left]), rk[rest]])
                    for lk, rk in zip(left_keys, right_keys, strict=True)
                ]
            )
            left_rows = parallel_index(left_rows, order)
            right_rows = parallel_index(right_rows, order)
        else:
            self.order_dropped.seen = True
        return self.row_pairs(left_cols, left_rows, right_cols, right_rows)

    def pairs_rows(self, left: ArrayDict, right: ArrayDict) -> bool:
        """Whether ``row_pairs`` can make the join's rows of these tables."""
        shared = [a for a, b in self.key_pairs() or [] if a == b]
        return (
            all(same_type(left[k], right[k]) for k in shared)
            and self._suffixed_columns(left, right, set(shared)) is not None
            and all(map(takes_missing, right.values()))
            and (self.how != "outer" or all(map(takes_missing, left.values())))
        )

    def row_pairs(
        self,
        left: ArrayDict,
        left_rows: np.ndarray,
        right: ArrayDict,
        right_rows: np.ndarray,
    ) -> ArrayDict:
        """The rows of a left or outer join from its row pairs, -1 for a row
        without a match. A key named alike on both sides comes from the row
        there is."""
        shared = {a for a, b in self.key_pairs() or [] if a == b}
        renamed = self._suffixed_columns(left, right, shared)
        assert renamed is not None
        left, right = renamed
        out: ArrayDict = {}
        if self.how == "outer" and len(left_rows) and left_rows.min() < 0:
            keys = with_late({n: a for n, a in raw_items(left) if n in shared})
            others = with_late({n: a for n, a in raw_items(left) if n not in shared})
            for name in keys:
                out[name] = _from_either(left[name], left_rows, right[name], right_rows)
            raw_update(out, take_or_missing(others, left_rows))
        else:
            raw_update(out, take_all_columns(left, left_rows))
        wanted = with_late({n: a for n, a in raw_items(right) if n not in shared})
        raw_update(out, take_or_missing(wanted, right_rows))
        return self.widened(self._reorder_columns(with_late(out)))

    def _execute_pandas_merge(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
        keep_left_index: bool = False,
    ) -> ArrayDict:
        """Equi-join through ``pd.merge`` - the eager semantics, fastest path.

        Index columns are dropped (the merged row order is itself the eager
        order; the default RangeIndex regenerates at output), but the left's
        with ``keep_left_index`` (missing for a right row alone). Arrow-backed
        columns ride through as ArrowExtensionArray so string keys/payload
        stay columnar.
        """
        import pandas as pd
        from pandas import DataFrame
        from pandas.arrays import ArrowExtensionArray

        fast = self._try_cython_join(left_arrays, right_arrays)
        if fast is None and self.how == "left":
            fast = self._try_cython_left_join(left_arrays, right_arrays)
        if fast is None and self.how == "outer" and not keep_left_index:
            fast = self._outer_join(left_arrays, right_arrays)
        if fast is not None:
            return self._reorder_columns(fast)

        def to_frame(arrays: ArrayDict, keep_index: bool = False) -> DataFrame:
            cols: dict[str, np.ndarray | ExtensionArray] = {}
            for name, arr in arrays.items():
                if is_index_col(name) and not keep_index:
                    continue
                if _is_arrow(arr):
                    ca = (
                        arr
                        if isinstance(arr, pa.ChunkedArray)
                        else pa.chunked_array([arr])
                    )
                    # int32-offset string/binary columns overflow past 2 GB
                    # inside merge's pyarrow take (SEGFAULT, not a clean
                    # raise — TPC-H q2/q18 at SF-100). Upcast to 64-bit
                    # offsets before merge; only the offsets buffer is
                    # rebuilt, not the string bytes.
                    if ca.type == pa.string():
                        ca = ca.cast(pa.large_string())
                    elif ca.type == pa.binary():
                        ca = ca.cast(pa.large_binary())
                    elif pa.types.is_dictionary(ca.type):
                        # a categorical: merge cannot build its join index
                        # from an Arrow dictionary of numbers
                        cols[name] = ca.to_pandas().array
                        continue
                    cols[name] = ArrowExtensionArray(ca)
                else:
                    cols[name] = arr
            return DataFrame(cols, copy=False)

        left_df = to_frame(left_arrays, keep_left_index)
        right_df = to_frame(right_arrays)
        for a, b in self.key_pairs() or []:
            # integers in Arrow and floats: pd.merge would cast the one to
            # the other's type, which not every value fits
            la, ra = left_arrays[a], right_arrays[b]
            if is_arrow_i64_key(la) and right_df[b].dtype.kind == "f":
                left_df[a] = _masked_integers(la)
            elif is_arrow_i64_key(ra) and left_df[a].dtype.kind == "f":
                right_df[b] = _masked_integers(ra)
        if self.on is not None:
            merged = pd.merge(
                left_df,
                right_df,
                on=list(self.on),
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        else:
            merged = pd.merge(
                left_df,
                right_df,
                left_on=list(self.left_on) if self.left_on else None,
                right_on=list(self.right_on) if self.right_on else None,
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        out, _, _ = dataframe_to_arrays(merged)
        if keep_left_index:
            # (the merged frame's own index was put under the same names)
            for name in left_arrays:
                if is_index_col(name):
                    out[name] = extract_array(merged[name])
        return self._reorder_columns(out)

    def _execute_grace_hash_join(
        self,
        context: ExecutionContext,
        left_arrays: ArrayDict | None = None,
        right_arrays: ArrayDict | None = None,
    ) -> ArrayDict:
        """
        Execute join using Grace hash join for larger-than-memory data.

        Grace hash join partitions both sides by hash of join keys, spills
        partitions to disk, then joins matching partition pairs in memory.

        Runtime Adaptation
        ------------------
        After partitioning, if the join detects pathological behavior
        (skewed partitions, max partition exceeds budget), it falls back
        to sort-merge join which has more predictable I/O patterns.
        """

        # Sides are normally materialized by the caller (execute) and passed
        # in so the size-based spill decision can be made; materialize here
        # only when called directly without them.
        if left_arrays is None or right_arrays is None:
            left_arrays, right_arrays = self._execute_sides_parallel(context)

        spill_manager = context.spill_manager
        if spill_manager is None:
            # Fallback to regular in-memory join
            return self._execute_dataframe_join(left_arrays, right_arrays, context)

        # Separate index columns
        left_index_cols = {k: v for k, v in left_arrays.items() if is_index_col(k)}
        left_data = {k: v for k, v in left_arrays.items() if not is_index_col(k)}
        right_data = {k: v for k, v in right_arrays.items() if not is_index_col(k)}

        # Determine join keys
        if self.on is not None:
            left_keys = list(self.on)
            right_keys = list(self.on)
        else:
            left_keys = list(self.left_on) if self.left_on else []
            right_keys = list(self.right_on) if self.right_on else []

        # Determine number of partitions based on data size and memory budget
        spill_config = context._spill_config
        assert spill_config is not None
        operator_budget = spill_config.operator_budget_mb * 1024 * 1024

        # Estimate size of left + right data

        left_size = get_arrays_bytes(left_data)
        right_size = get_arrays_bytes(right_data)
        total_size = left_size + right_size

        # Calculate number of partitions needed
        # Each partition pair should fit in operator budget
        num_partitions = max(4, int(total_size / operator_budget) + 1)
        # Cap at reasonable number to avoid too many small files
        num_partitions = min(num_partitions, 256)

        # Create Grace hash joiner
        joiner = GraceHashJoiner(
            spill_manager=spill_manager,
            num_partitions=num_partitions,
            name="join",
            suffix=self.suffix,
        )

        # Partition both sides
        joiner.partition_left(left_data, left_keys)
        joiner.partition_right(right_data, right_keys)

        # Check for pathological behavior after partitioning
        # If detected, fall back to sort-merge join
        if joiner.is_pathological(operator_budget):
            stats = joiner.get_stats()
            warnings.warn(
                f"Hash join detected pathological spill behavior "
                f"(skew_ratio={stats['skew_ratio']:.1f}, "
                f"empty_partitions={stats['empty_partitions']}/{num_partitions * 2}). "
                f"Falling back to sort-merge join.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._execute_sort_merge_fallback(
                left_data, right_data, left_keys, right_keys, context
            )

        # Perform join across all partition pairs
        # the caller sends only inner joins here
        result = joiner.join(how=self.how)  # type: ignore[arg-type]

        # Add back left index columns if present
        # Note: index ordering may not be preserved in partitioned join
        if left_index_cols:
            # For now, we don't preserve index in Grace hash join
            # This could be added by including index cols in partition data
            pass

        return self._reorder_columns(result)

    def _execute_sort_merge_fallback(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
        left_keys: list[str],
        right_keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Fall back to sort-merge join when hash join becomes pathological.

        Sort-merge join has more predictable I/O patterns and handles
        skewed data better than hash join with many partitions.
        """

        # Sort both sides by join keys
        def sort_by_keys(arrays: ArrayDict, keys: list[str]) -> ArrayDict:
            if not keys:
                return arrays
            return take_all_columns(arrays, _key_sort_indices(arrays[keys[0]]))

        left_sorted = sort_by_keys(left_data, left_keys)
        right_sorted = sort_by_keys(right_data, right_keys)

        # Use PhysicalSortMergeJoin's merge logic
        # Create a temporary instance to reuse the merge code
        temp_join = PhysicalSortMergeJoin(
            left=self.left,  # Not used, just for schema
            right=self.right,
            on=self.on,
            left_on=self.left_on,
            right_on=self.right_on,
            how=self.how,  # type: ignore[arg-type]
            suffix=self.suffix,
            schema=self.schema,
        )

        return temp_join._merge_sorted(
            left_sorted, right_sorted, left_keys, right_keys, context
        )

    def _execute_dataframe_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
        context: ExecutionContext,
    ) -> ArrayDict:
        """Fallback: eager ``DataFrame.merge`` over zero-copy frames."""

        left_df = zero_copy_frame(left_arrays)
        right_df = zero_copy_frame(right_arrays)

        if self.on is not None:
            result_df = left_df.merge(
                right_df,
                on=list(self.on),
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        else:
            result_df = left_df.merge(
                right_df,
                left_on=list(self.left_on) if self.left_on else None,
                right_on=list(self.right_on) if self.right_on else None,
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )

        arrays, _, _ = dataframe_to_arrays(result_df)
        return {k: v for k, v in arrays.items() if not is_index_col(k)}

    def _execute_cross_join(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
    ) -> ArrayDict:
        """Execute cross join (Cartesian product)."""

        left_df = zero_copy_frame(left_data)
        right_df = zero_copy_frame(right_data)

        result_df = left_df.merge(right_df, how="cross", suffixes=self.suffix)
        arrays, _, _ = dataframe_to_arrays(result_df)
        return {k: v for k, v in arrays.items() if not is_index_col(k)}

    def _execute_sides_parallel(
        self, context: ExecutionContext
    ) -> tuple[ArrayDict, ArrayDict]:
        """
        Execute left and right sides of join in parallel.

        For large plans, this can provide significant speedup by overlapping
        the execution of independent subplans.

        Note: Each side gets its own ExecutionContext to avoid race conditions
        when modifying index metadata. The left side's index metadata is
        preserved in the main context for index preservation during joins.
        """

        # Create separate contexts for each side to avoid race conditions,
        # carrying over the parent's configuration (backend, thresholds,
        # preserve_index, spill settings)
        left_context = context.clone_for_subplan()
        right_context = context.clone_for_subplan()

        def execute_left() -> LateColumns | ArrayDict:
            return self.left.execute(left_context)

        def execute_right() -> LateColumns | ArrayDict:
            return self.right.execute(right_context)

        if self.left.result_is_ready and self.right.result_is_ready:
            # the pipeline engine ran both sides already: starting two
            # threads to hand over their arrays cost 0.26 ms per join
            left_arrays = execute_left()
            right_arrays = execute_right()
        else:
            with LazyPool(max_workers=2) as executor:
                left_future = executor.submit(execute_left)
                right_future = executor.submit(execute_right)

                left_arrays = left_future.result()
                right_arrays = right_future.result()

        # Preserve left side's index metadata in main context for index preservation
        # This allows joins to preserve the left table's index when preserve_index=True
        context.index_names = left_context.index_names
        context.index_is_multi = left_context.index_is_multi

        return left_arrays, right_arrays

    def children(self) -> list[PhysicalPlan]:
        return [self.left, self.right]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """HashJoin requires build side fully materialized before probe."""
        return True


@dataclass
class PhysicalJoinChain(PhysicalPlan):
    """Late-materialization chain of inner joins (one breaker, N base inputs).

    The planner collapses ``Join(Join(Join(A,B),C),D)`` trees of statically
    eligible joins (inner, single-key equi) into one of these so the pipeline
    executor feeds it the BASE relations instead of pre-materializing each
    intermediate join: the cascade of intermediate payload gathers is what
    dominates multi-join pipelines (measured 2.2x on TPC-H q7's chain).

    Execution composes the Cython kernel's indexers step by step
    (``PhysicalHashJoin._compose_step``), gathering only each step's probe
    key column, and gathers every payload column exactly once at the end —
    in pd.merge's cascade order by construction. Any step that is ineligible
    at runtime materializes the running chain and joins through the original
    node's ``_join_arrays`` (full strategy ladder), so semantics are always
    exactly those of the original nested joins. Spill / index-preserving
    contexts skip composition entirely and run the cascade.
    """

    bases: tuple[PhysicalPlan, ...]  # base inputs, left-most first
    steps: tuple[PhysicalHashJoin, ...]  # original nodes, bottom-up
    schema: Schema
    # Set by the decision layer when this chain feeds an order-insensitive
    # sink (groupby/sort/topk/distinct): composition then keeps the kernel's
    # natural probe-major order, skipping the stable-argsort restoration of
    # pd.merge's cascade order AND making the final gather sequential-ish on
    # the big base - the difference between losing and winning on full-hit
    # chains (measured: q18 1.83x loss order-preserving -> win order-free).
    order_free: bool = False
    # The row order is seen downstream: the morsel join engine may still
    # run the chain in its own order and put the rows back in the order
    # of the joins as written (set by engine/decisions.py).
    restore_order: bool = False
    # Columns left ungathered for an aggregate that only needs them at each
    # group's first row (its dependent keys): published to the context as
    # (base array, row indices) instead of gathered for every output row.
    deferred: tuple[str, ...] = ()
    # A row-wise filter applied right above the chain: evaluated on just
    # its columns before the final gather, so payload columns are gathered
    # only for the kept rows (q5's c_nationkey == s_nationkey keeps 1/25).
    # The filter above still runs; on the kept rows it is a no-op.
    prefilter: Any = None
    # The columns the consumer right above reads, when it is a projection
    # (set by the planner): the final gather skips the rest - mostly join
    # keys, which a chain carries for every table (q9: 10 of 16 columns).
    outputs: frozenset[str] | None = None
    # String columns the aggregate above only groups by (set by the
    # planner): one gathered for many more rows than its base has comes
    # out as int64 codes, with its dictionary published to the context
    # (``key_dictionaries``); the aggregate decodes its group keys. Coding
    # the base once and gathering ints replaces gathering, then hashing, a
    # string per joined row (q9: 25 nation names for 319K rows).
    coded: tuple[str, ...] = ()
    # The projections of the consumer right above (set by the planner; see
    # engine/morsel/project.py): a chain run as morsel pipelines evaluates
    # their computed outputs inside its morsels and returns the consumer's
    # finished output (``Projected``).
    projection: ProjectionLevels = ()
    # ``project.PartialSums`` when the only reader of that projection is a
    # grouped aggregate made of sums (set by the planner): the morsels
    # then hand over one row per group, not every joined row.
    partial: Any = None

    def children(self) -> list[PhysicalPlan]:
        return list(self.bases)

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        return True

    def execute(self, context: ExecutionContext) -> ArrayDict:
        base_arrays = self._execute_bases(context)
        slot = streamed_slot(base_arrays)
        if slot is not None:
            from pandas.lazy.physical import join_stream

            joined = join_stream.joined(
                join_stream.chain_batches(self, context, base_arrays, slot)
            )
            return self._with_deferred_out(context, joined)
        return self.execute_arrays(context, cast("list[ArrayDict]", base_arrays))

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The chain's result batch by batch: one per batch of a base that
        streams (``StreamedBatches``, see physical/join_stream.py), else
        one."""
        base_arrays = self._execute_bases(context)
        slot = streamed_slot(base_arrays)
        if slot is None:
            yield self.execute_arrays(context, cast("list[ArrayDict]", base_arrays))
            return
        from pandas.lazy.physical import join_stream

        yield from join_stream.chain_batches(self, context, base_arrays, slot)

    def execute_arrays(
        self,
        context: ExecutionContext,
        base_arrays: list[ArrayDict],
        batch: ChainBatch | None = None,
    ) -> ArrayDict:
        """The chain over its bases' arrays. With ``batch``, the arrays of
        one base are a batch of its rows, streamed through the others'
        lookups kept from batch to batch (physical/join_stream.py)."""
        compose_ok = (
            not context.spill_enabled
            and not context.preserve_index
            and not context.user_set_index
        )
        # one join whose row order is seen keeps it at least cost by itself
        # (not batch by batch: it would build its lookup for each)
        compose_ok = compose_ok and (
            self.order_free or len(self.steps) > 1 or batch is not None
        )
        restore = self.restore_order and not self.order_free
        if (
            compose_ok
            and (self.order_free or restore)
            and self.steps
            and _morsel_pipelines()
        ):
            ran = self._run_morsels(base_arrays, restore, batch)
            encode = None if batch is None else batch.encode
            if ran is not None:
                ran_comp, prefiltered, projected = ran
                if projected is None:
                    return self._finish(
                        context, ran_comp, prefiltered=prefiltered, encode=encode
                    )
                return self._finish_projected(
                    context, ran_comp, prefiltered, projected, encode
                )
        if not compose_ok:
            joined = materialized(base_arrays[0])
            for step, right in zip(self.steps, base_arrays[1:], strict=True):
                joined = step._join_arrays(context, joined, materialized(right))
            return self._with_deferred_out(context, joined)
        self._reduce_first_base(base_arrays)
        comp: CompositeJoin | None = CompositeJoin.from_arrays(base_arrays[0])
        acc: ArrayDict | None = None
        for step, right in zip(self.steps, base_arrays[1:], strict=True):
            if comp is not None:
                extended = self._compose_step(step, comp, right)
                if extended is not None:
                    comp = extended
                    continue
                # Runtime-ineligible step: materialize and continue eagerly.
                acc = comp.gather()
                comp = None
            assert acc is not None
            acc = step._join_arrays(context, acc, materialized(right))
        if comp is not None:
            return self._finish(
                context, comp, encode=None if batch is None else batch.encode
            )
        assert acc is not None
        return self._with_deferred_out(context, acc)

    def _execute_bases(
        self, context: ExecutionContext
    ) -> list[ArrayDict | StreamedBatches]:
        """Every base relation's arrays, run side by side (they are
        independent; the left-most context's index metadata wins, as nested
        joins had it)."""
        contexts = [context.clone_for_subplan() for _ in self.bases]
        if any(isinstance(base, StreamedBatches) for base in self.bases):
            # a streamed base is read batch by batch, by the caller
            context.index_names = [None]
            context.index_is_multi = False
            return [
                base if isinstance(base, StreamedBatches) else base.execute(ctx)
                for base, ctx in zip(self.bases, contexts, strict=True)
            ]
        base_arrays: list[ArrayDict | StreamedBatches]
        if all(base.result_is_ready for base in self.bases):
            # already run by the pipeline engine (0.45 ms of thread starts)
            base_arrays = [
                base.execute(ctx)
                for base, ctx in zip(self.bases, contexts, strict=True)
            ]
        else:
            with LazyPool(max_workers=min(4, len(self.bases))) as ex:
                base_arrays = list(
                    ex.map(
                        lambda bc: bc[0].execute(bc[1]),
                        zip(self.bases, contexts, strict=True),
                    )
                )
        context.index_names = contexts[0].index_names
        context.index_is_multi = contexts[0].index_is_multi
        return base_arrays

    def _run_morsels(
        self,
        base_arrays: list[ArrayDict],
        restore: bool,
        batch: ChainBatch | None = None,
    ) -> tuple[CompositeJoin, bool, tuple[object, ...] | None] | None:
        """The chain run as morsel pipelines (``jointree.run_chain``)."""
        names = None
        if self.outputs is not None:
            names = set(self.outputs) | set(self.deferred) | set(self.coded)
        return engine_entry.run_chain(
            self.steps,
            base_arrays,
            names=names,
            prefilter=None if self.prefilter is None else self.prefilter._ir,
            schema=self.schema,
            projection=self.projection,
            late=set(self.deferred) | set(self.coded),
            partial=self.partial,
            coded=self.coded,
            encode=string_codes if batch is None else batch.encode,
            restore=restore,
            root=None if batch is None else batch.root,
            kept=None if batch is None else batch.kept,
        )

    def _reduce_first_base(self, base_arrays: list[ArrayDict]) -> None:
        """When the left-most base's filter is still pending, test only the
        rows whose key the first step's (small) right side has."""
        first = base_arrays[0]
        if not (isinstance(first, SelectedArrays) and first.pending and self.steps):
            return
        pair = self.steps[0]._single_key_pair()
        right = base_arrays[1]
        if pair is not None and (
            len(right.get(pair[1], ())) * _MEMBER_RATIO <= len(first.get(pair[0], ()))
        ):
            present = right.get(pair[1])
            rows = selected_rows(right)  # runs a small side's own filter
            if rows is not None and isinstance(present, np.ndarray):
                present = parallel_index(present, rows)
            _reduce_pending(first, pair[0], present)

    def _compose_step(
        self, step: PhysicalHashJoin, comp: CompositeJoin, right: ArrayDict
    ) -> CompositeJoin | None:
        """``comp`` joined to ``right`` without gathering; None when the
        step cannot."""
        if isinstance(right, SelectedArrays) and right.pending:
            pair = step._single_key_pair()
            if pair is not None and (
                comp.n_rows() * _MEMBER_RATIO <= len(right.get(pair[1], ()))
            ):
                _reduce_pending(right, pair[1], comp.column(pair[0]))
        right_data = with_late(
            {n: a for n, a in raw_items(right) if not is_index_col(n)}
        )
        return step._compose_step(
            comp,
            right_data,
            preserve_order=not self.order_free,
            right_rows=selected_rows(right),
        )

    def _with_deferred_out(
        self, context: ExecutionContext, acc: ArrayDict
    ) -> ArrayDict:
        for d in self.deferred:
            if d in acc:
                context.deferred_columns[d] = (acc.pop(d), None)
        return acc

    def _finish_projected(
        self,
        context: ExecutionContext,
        comp: CompositeJoin,
        prefiltered: bool,
        projected: tuple[Any, ...],
        encode: Encoder | None = None,
    ) -> ArrayDict:
        """The finished output of the projection above (``self.projection``):
        its computed columns came out of the morsels; the columns it passes
        through are gathered here."""

        if len(projected) == 3:
            # reduced for the sums-only aggregate above: its keys and
            # summed columns, nothing left to gather
            _, columns, dictionaries = projected
            context.key_dictionaries.update(dictionaries)
            out = Projected(columns)
            out.levels = self.projection
            return out
        plan, computed = projected
        late = frozenset(plan.passthrough.values())
        gathered: ArrayDict = {}
        if comp.bases:
            gathered = self._finish(
                context, comp, prefiltered, names=late, encode=encode
            )
        out = Projected(
            (
                name,
                gathered[plan.passthrough[name]]
                if name in plan.passthrough
                else computed[name],
            )
            for name in plan.final_names
        )
        out.levels = self.projection
        return out

    def _finish(
        self,
        context: ExecutionContext,
        comp: CompositeJoin,
        prefiltered: bool = False,
        names: frozenset[str] | None = None,
        encode: Encoder | None = None,
    ) -> ArrayDict:
        """Gather the chain's output columns (``names``, by default
        ``outputs``) out of its composite. ``encode``: codes every column
        of ``coded`` (the same codes for the same base column), where by
        default one is coded when it pays."""
        if self.prefilter is not None and not prefiltered:
            self._apply_prefilter(comp)
        deferred = [d for d in self.deferred if d in comp.col_map]
        for d in deferred:
            b = comp.col_map.pop(d)
            context.deferred_columns[d] = (comp.bases[b][d], comp.indices[b])
        coded: ArrayDict = {}
        for d in self.coded:
            at = comp.col_map.get(d)
            if at is None:
                continue
            idx = comp.indices[at]
            if idx is None:
                continue
            arr = comp.bases[at][d]
            if encode is None and len(idx) < max(_CODE_KEYS_MIN_ROWS, 2 * len(arr)):
                continue
            res = (encode or string_codes)(arr)
            if res is None:
                continue
            codes, context.key_dictionaries[d] = res
            coded[d] = parallel_index(codes, idx)
            del comp.col_map[d]
        explicit = names is not None
        if names is None:
            names = self.outputs
        if names is not None:
            names = names - set(coded)
        if explicit and not names:
            out: ArrayDict = {}
        else:
            if names is not None and not (names and names <= set(comp.col_map)):
                names = None
            out = self.steps[-1]._reorder_columns(comp.gather(names, late=True))
        out.update(coded)
        return out

    def _apply_prefilter(self, comp: CompositeJoin) -> None:

        names = get_referenced_columns(self.prefilter)
        if not names or not names <= set(comp.col_map):
            return
        n = comp.n_rows()
        sub = comp.gather(names)
        evaluator = ArrayEvaluator(sub, schema=self.schema)
        mask = selection_to_numpy(evaluator.evaluate(self.prefilter._ir))
        if len(mask) != n:
            return
        keep = np.flatnonzero(mask)
        if len(keep) < n:
            comp.select_rows(keep)

    def __repr__(self) -> str:
        return f"PhysicalJoinChain({len(self.bases)} bases)"


@dataclass
class PhysicalSortMergeJoin(PhysicalPlan):
    """
    Sort-merge join implementation.

    This join algorithm:
    1. Sorts both sides by join keys
    2. Merges the sorted streams using a merge cursor

    Use Cases
    ---------
    Sort-merge join is preferred when:
    - Data is already sorted on join keys (free sort)
    - Hash join spilling becomes pathological (many recursive spills)
    - Join keys have high cardinality with few duplicates
    - Memory is constrained and predictable I/O is preferred

    The PhysicalHashJoin can fall back to this implementation at runtime
    when it detects pathological spill behavior.

    Parameters
    ----------
    left : PhysicalPlan
        Left input (will be sorted if not already).
    right : PhysicalPlan
        Right input (will be sorted if not already).
    on : tuple[str, ...] or None
        Column names to join on (same name in both sides).
    left_on : tuple[str, ...] or None
        Column names from left side for join.
    right_on : tuple[str, ...] or None
        Column names from right side for join.
    how : str
        Join type: "inner", "left", "right", "outer".
    suffix : tuple[str, str]
        Suffixes for overlapping column names.
    schema : Schema
        Output schema.
    """

    left: PhysicalPlan
    right: PhysicalPlan
    on: tuple[str, ...] | None
    left_on: tuple[str, ...] | None
    right_on: tuple[str, ...] | None
    how: Literal["inner", "left", "right", "outer"]
    suffix: tuple[str, str]
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """Execute sort-merge join."""
        # Execute both sides
        left_arrays = self.left.execute(context)
        right_arrays = self.right.execute(context)

        # Determine join keys
        if self.on is not None:
            left_keys = list(self.on)
            right_keys = list(self.on)
        else:
            left_keys = list(self.left_on) if self.left_on else []
            right_keys = list(self.right_on) if self.right_on else []

        if not left_keys or not right_keys:
            raise ValueError("Sort-merge join requires join keys")

        # Sort both sides by join keys
        left_sorted = self._sort_by_keys(left_arrays, left_keys, context)
        right_sorted = self._sort_by_keys(right_arrays, right_keys, context)

        # Perform merge join
        result = self._merge_sorted(
            left_sorted, right_sorted, left_keys, right_keys, context
        )

        return result

    def _sort_by_keys(
        self,
        arrays: ArrayDict,
        keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Sort arrays by the specified keys."""

        if not keys:
            return arrays

        return take_all_columns(arrays, _key_sort_indices(arrays[keys[0]]))

    def _merge_sorted(
        self,
        left: ArrayDict,
        right: ArrayDict,
        left_keys: list[str],
        right_keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Join two key-sorted inputs: eager ``pd.merge(sort=True)``.

        Only the pathological-grace fallback (a partition that will not fit
        even after repartitioning) lands here. pandas' merge matches every key
        column and NaN keys as eager does, keeping each column's storage.
        """
        import pandas as pd

        record_fallback("sort_merge_join", "no sort-merge kernel")
        merged = pd.merge(
            zero_copy_frame(left),
            zero_copy_frame(right),
            left_on=left_keys,
            right_on=right_keys,
            how=self.how,
            suffixes=self.suffix,
            sort=True,
        )
        out, _, _ = dataframe_to_arrays(merged)
        return {k: v for k, v in out.items() if not is_index_col(k)}

    def children(self) -> list[PhysicalPlan]:
        return [self.left, self.right]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Sort-merge join requires both sides sorted (pipeline breaker)."""
        return True
