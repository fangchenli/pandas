"""Physical plan — sort_limit operators (split from physical.py)."""

from __future__ import annotations

from collections import deque
import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    dispatch_kernel,
)
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.text_sort import text_ranks
from pandas.lazy.backends.convert import (
    array_to_pandas,
    concat_parts,
    frame_of_arrays,
    get_array_backend,
    in_one_piece,
    selection_to_numpy,
)
from pandas.lazy.backends.numpy.core import (
    numpy_sort_indices,
    radix_lexsort,
)
from pandas.lazy.backends.numpy.distinct import (
    equality_values,
    first_rows,
)
from pandas.lazy.backends.numpy.join import join_pool
from pandas.lazy.backends.numpy.objects import factorized
from pandas.lazy.backends.spill import ExternalSorter
from pandas.lazy.backends.types import (
    ArrayDict,
    is_index_col,
    n_rows,
)
from pandas.lazy.cost import (
    ARROW_MULTIKEY_SORT_MIN_ROWS,
    RADIX_MIN_ROWS,
)
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.utils import (
    collect_columns,
    get_referenced_columns,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    OrderDropped,
    PhysicalPlan,
    StreamedBatches,
    TiesSeen,
    concat_batches,
    empty_schema_arrays,
    get_ordered_columns,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import (
    LateColumn,
    LateColumns,
    with_late,
)
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import (
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.types import Schema


def _keys_for_radix_lexsort(
    sort_key_arrays: list[ArrayLike],
) -> list[np.ndarray] | None:
    """Code each sort key into a radix-sortable NumPy array, or None.

    Only NumPy-stored keys are coded (Arrow keys are ordered by Arrow, see
    ``multikey_sort_indices``). Numeric keys pass through. String/object
    keys are factorized with ``sort=True`` into order-preserving integer
    codes, then cast to float64 with nulls as NaN — so the radix lexsort's
    float path handles null-placement (nulls last) and per-key descending
    exactly, with no special casing. Returns None if any key is not NumPy or
    is a kind the coder does not cover (datetime, etc.).
    """

    keys: list[np.ndarray] = []
    for np_arr in sort_key_arrays:
        if not isinstance(np_arr, np.ndarray):
            return None
        kind = np_arr.dtype.kind
        if kind in ("i", "u", "f"):
            keys.append(np_arr)
        elif kind in ("O", "U", "S"):
            try:
                codes, _ = factorized(np_arr, sort=True)
            except (TypeError, ValueError):
                return None  # unsortable/mixed object column
            fcodes = codes.astype(np.float64)
            if (codes == -1).any():
                fcodes[codes == -1] = np.nan  # nulls -> sort last via NaN
            keys.append(fcodes)
        else:
            return None  # datetime/bool/etc.: let Arrow handle it
    return keys


def _reversed_order(key: np.ndarray) -> np.ndarray:
    """``key`` mapped so that ascending order of the result is descending
    order of ``key``. An integer is bit-inverted (``~x == -x - 1``): its
    negation overflows at the minimum, and an unsigned one wraps. A float
    is negated, which keeps NaN as NaN."""
    if key.dtype.kind in "iu":
        return ~key
    return -key


def _temporal_ticks(np_arr: np.ndarray, desc: bool) -> np.ndarray | None:
    """A datetime or timedelta key as its int64 ticks, NaT last in either
    direction, without factorizing it (60 of 94 ms of a two-key sort of
    285K rows). NaT is the smallest int64: descending, the bit-inverted
    ticks put it last; ascending, it becomes the largest int64, unless
    that value occurs (None: factorize)."""
    ticks = np_arr.view(np.int64)
    if desc:
        return ~ticks
    nat = ticks == np.iinfo(np.int64).min
    if not nat.any():
        return ticks
    largest = np.iinfo(np.int64).max
    if (ticks == largest).any():
        return None
    return np.where(nat, largest, ticks)


def _lexsort_key(np_arr: np.ndarray, desc: bool) -> np.ndarray:
    """Transform one sort key so an ascending ``np.lexsort`` yields the wanted
    order for ``desc``.

    Numeric keys are negated for descending, datetimes and timedeltas taken
    as their ticks (``_temporal_ticks``). Other keys (strings, objects) are
    factorized into order-preserving int codes — this
    both applies descending order (which plain negation cannot) and lets
    ``np.lexsort`` handle keys with nulls, which it otherwise cannot. Nulls are
    mapped to sort last in either direction, matching pandas' ``na_position``.
    """
    if np.issubdtype(np_arr.dtype, np.number):
        return _reversed_order(np_arr) if desc else np_arr
    if np_arr.dtype.kind in "mM":
        ticks = _temporal_ticks(np_arr, desc)
        if ticks is not None:
            return ticks

    codes, _ = factorized(np_arr, sort=True)  # int64 codes, -1 for missing
    if desc:
        # non-null codes 0..k-1 -> 0..-(k-1); null (-1) -> 1, which is greater
        # than every non-null value, so nulls sort last.
        return -codes
    n_uniques = int(codes.max()) + 1 if codes.size else 0
    out = codes.copy()
    out[codes < 0] = n_uniques  # nulls sort last
    return out


def _is_dictionary(arr: ArrayLike) -> bool:
    """A dictionary (categorical) column: its single-key kernels sort by
    value, so it takes the order-code path (category order)."""
    return isinstance(arr, (pa.Array, pa.ChunkedArray)) and pa.types.is_dictionary(
        arr.type
    )


def _dictionary_codes(arr: PyArrowArray) -> tuple[np.ndarray, int]:
    """Global dictionary indices of a (chunked) dictionary column, -1 for
    null, and the dictionary size. Selection data: the indices, not the
    values."""
    chunked = arr if isinstance(arr, pa.ChunkedArray) else pa.chunked_array([arr])
    if chunked.num_chunks == 0:
        return np.empty(0, dtype=np.int64), 0
    combined = chunked.unify_dictionaries().combine_chunks()
    codes = selection_to_numpy(combined.indices.fill_null(-1))
    return codes.astype(np.int64, copy=False), len(combined.dictionary)


def _whole_number_key(arr: ArrayLike, desc: bool) -> np.ndarray | None:
    """An Arrow key of whole numbers, dates or times as integers that sort upwards in
    the wanted order, nulls last; None for another key. (Selection data, as ranks
    are, which take Arrow ten times longer.)"""
    if isinstance(arr, np.ndarray):
        return None
    kind = arr.type
    if pa.types.is_temporal(kind) and not pa.types.is_interval(kind):
        kind = pa.int32() if kind.bit_width == 32 else pa.int64()
    elif not pa.types.is_integer(kind):
        return None
    numbers = one_chunk(arr).view(kind)
    missing = numbers.is_null() if numbers.null_count else None
    values = selection_to_numpy(numbers if missing is None else numbers.fill_null(0))
    if values.dtype != np.uint64:
        values = values.astype(np.int64, copy=False)
    if desc:
        values = ~values
    if missing is None:
        return values
    last = np.iinfo(values.dtype).max
    at = selection_to_numpy(missing)
    if (values[~at] == last).any():
        return None
    return np.where(at, last, values)


def _arrow_rank_key(arr: PyArrowArray, desc: bool) -> np.ndarray:
    """Order codes of an Arrow-stored key, computed by Arrow.

    Dense ranks in the wanted direction (NaN, then nulls, last), so an
    ascending lexsort over them gives the key's order. The ranks are
    selection data (integers), not the key's values. A dictionary
    (categorical) key orders by its dictionary, i.e. category order, as
    eager pandas sorts a Categorical.
    """
    if pa.types.is_dictionary(arr.type):
        codes, k = _dictionary_codes(arr)
        if desc:
            return np.where(codes < 0, 1, -codes)  # nulls last
        return np.where(codes < 0, k, codes)
    order = "descending" if desc else "ascending"
    by_value = _string_rank_by_distinct_value(arr, order)
    if by_value is not None:
        return by_value
    by_words = text_ranks(arr, desc)
    if by_words is not None:
        return by_words
    ranks = pc.rank(arr, sort_keys=order, tiebreaker="dense")
    return selection_to_numpy(ranks).astype(np.int64, copy=False)


# A string key with few distinct values is ranked by hashing the rows and
# sorting the distinct values only (q16: 18K rows, 25 brands and 150 types).
_RANK_BY_VALUE_MIN_ROWS = 1024
_RANK_BY_VALUE_MAX_DISTINCT = 0.25


def _string_rank_by_distinct_value(arr: PyArrowArray, order: str) -> np.ndarray | None:
    """Dense order codes of a string key through its distinct values (nulls
    last, as ``pc.rank`` places them); None when it has many distinct
    values, several chunks, or is not a string."""
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks != 1:
            return None
        arr = arr.chunk(0)
    if (
        not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type))
        or len(arr) < _RANK_BY_VALUE_MIN_ROWS
    ):
        return None
    encoded = pc.dictionary_encode(arr)
    k = len(encoded.dictionary)
    if k > _RANK_BY_VALUE_MAX_DISTINCT * len(arr):
        return None
    value_rank = selection_to_numpy(
        pc.rank(encoded.dictionary, sort_keys=order, tiebreaker="dense")
    ).astype(np.int64, copy=False)
    codes = selection_to_numpy(encoded.indices.fill_null(k))
    # a null row ranks after every value
    return np.append(value_rank, k + 1)[codes]


def _sort_key_codes(arr: ArrayLike, desc: bool) -> np.ndarray:
    """A key for an ascending ``np.lexsort``, computed in the key's storage."""
    if isinstance(arr, np.ndarray):
        return _lexsort_key(arr, desc)
    numbers = _whole_number_key(arr, desc)
    return _arrow_rank_key(arr, desc) if numbers is None else numbers


def multikey_sort_indices(
    sort_key_arrays: list[ArrayLike], descending: tuple[bool, ...]
) -> np.ndarray | pa.Array:
    """Stable sort permutation over several keys, each read in its storage.

    - all keys Arrow: whole numbers, dates and times, if there are enough, by the
      radix lexsort of their integers, others by Arrow's table ``sort_indices``;
    - all keys NumPy and large: the radix lexsort (~6x over Arrow at 10M);
    - otherwise each key is turned into order codes in its own storage
      (NumPy: ``_lexsort_key``; Arrow: dense ``pc.rank``) and the codes are
      lexsorted. No key is converted to the other format.
    """
    descending = tuple(descending)
    n_rows = len(sort_key_arrays[0]) if sort_key_arrays else 0
    if n_rows >= RADIX_MIN_ROWS:
        numbers = []
        for arr, desc in zip(sort_key_arrays, descending, strict=True):
            key = _whole_number_key(arr, desc)
            if key is None:
                break
            numbers.append(key)
        else:
            return radix_lexsort(numbers, (False,) * len(numbers))
    if all(
        isinstance(a, (pa.Array, pa.ChunkedArray))
        and not pa.types.is_dictionary(a.type)
        for a in sort_key_arrays
    ):
        try:
            key_table = pa.table(
                {f"__sort_key_{i}__": arr for i, arr in enumerate(sort_key_arrays)}
            )
            sort_keys = [
                (f"__sort_key_{i}__", "descending" if desc else "ascending")
                for i, desc in enumerate(descending)
            ]
            return pc.sort_indices(key_table, sort_keys=sort_keys)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            pass  # unsortable type combination: order codes below

    if n_rows >= ARROW_MULTIKEY_SORT_MIN_ROWS:
        radix_keys = _keys_for_radix_lexsort(sort_key_arrays)
        if radix_keys is not None:
            return radix_lexsort(radix_keys, descending)

    codes = [
        _sort_key_codes(arr, desc)
        for arr, desc in zip(sort_key_arrays, descending, strict=True)
    ]
    # order codes already encode direction and null placement
    upwards = (False,) * len(codes)
    if n_rows >= ARROW_MULTIKEY_SORT_MIN_ROWS:
        return radix_lexsort(codes, upwards)
    composite = _composite_key(codes)
    if composite is not None:
        return numpy_sort_indices(composite)
    if n_rows >= RADIX_MIN_ROWS and all(code.dtype.kind in "iuf" for code in codes):
        return radix_lexsort(codes, upwards)
    return np.lexsort(codes[::-1])


# Rows per first-key candidate search below which the full multi-key sort
# is as fast; and how many of the rows may tie with the k-th first key
# before the search is not worth its pass.
_TOPK_PREFILTER_MIN_ROWS = 65_536
_TOPK_PREFILTER_MIN_RATIO = 16
_TOPK_PREFILTER_CHUNK_ROWS = 262_144


def _kth_smallest(key: np.ndarray, k: int) -> Any:
    """The ``k``-th smallest value of ``key`` (1-based): the k smallest of
    each row chunk are found side by side, and the answer is among them."""

    n = len(key)
    n_chunks = min(thread_count(), n // max(_TOPK_PREFILTER_CHUNK_ROWS, k * 4))
    if n_chunks < 2 or on_engine_thread():
        return np.partition(key, k - 1)[k - 1]

    step = (n + n_chunks - 1) // n_chunks

    def smallest(lo: Any) -> np.ndarray:
        return np.partition(key[lo : lo + step], k - 1)[:k]

    parts = np.concatenate(list(join_pool().map(smallest, range(0, n, step))))
    return np.partition(parts, k - 1)[k - 1]


def _coarse_first_key(first: ArrayLike, descending: bool) -> np.ndarray | None:
    """A number for each row that is no larger for a row that sorts no later
    by ``first`` (rows that tie on it may still differ), or None when the
    key has no such number here.

    A NumPy number is its own key (negated for a descending sort); a
    datetime or timedelta without a missing value is its integer; text
    without a missing value is its first eight bytes as an integer, which
    orders as the text does up to ties.
    """
    if isinstance(first, np.ndarray):
        if first.ndim != 1:
            return None
        if first.dtype.kind in "if":
            return _reversed_order(first) if descending else first
        if first.dtype.kind in "mM" and len(first):
            ticks = first.view(np.int64)
            if ticks.min() == np.iinfo(np.int64).min:
                return None  # NaT sorts last whatever the direction
            return -ticks if descending else ticks
        return None
    if not isinstance(first, (pa.Array, pa.ChunkedArray)) or first.null_count:
        return None
    if not (pa.types.is_string(first.type) or pa.types.is_large_string(first.type)):
        return None
    from pandas._libs import lazy_groupby as lg

    if isinstance(first, pa.ChunkedArray):
        first = in_one_piece(first)
    bufs = first.buffers()
    if first.offset != 0 or len(bufs) < 3 or bufs[1] is None:
        return None
    n = len(first)
    width = np.int64 if pa.types.is_large_string(first.type) else np.int32
    offsets = np.ascontiguousarray(
        np.frombuffer(bufs[1], dtype=width, count=n + 1).astype(np.int64, copy=False)
    )
    data = (
        np.zeros(0, dtype=np.uint8)
        if bufs[2] is None
        else np.frombuffer(bufs[2], dtype=np.uint8)
    )
    keys = np.empty(n, dtype=np.uint64)
    n_chunks = min(thread_count(), n // _TOPK_PREFILTER_CHUNK_ROWS)
    if n_chunks < 2 or on_engine_thread():
        lg.string_prefix_keys(offsets, data, keys, 0, n)
    else:
        step = (n + n_chunks - 1) // n_chunks
        list(
            join_pool().map(
                lambda lo: lg.string_prefix_keys(
                    offsets, data, keys, lo, min(n, lo + step)
                ),
                range(0, n, step),
            )
        )
    if descending:
        np.invert(keys, out=keys)
    return keys


def _coarse_first_key_applies(arr: ArrayLike, k: int) -> bool:
    """Whether a single Arrow text key takes the candidate search of
    ``topk_multikey_indices`` (large, no missing value)."""
    return (
        isinstance(arr, (pa.Array, pa.ChunkedArray))
        and (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type))
        and arr.null_count == 0
        and len(arr) >= _TOPK_PREFILTER_MIN_ROWS
        and len(arr) >= k * _TOPK_PREFILTER_MIN_RATIO
    )


def topk_multikey_indices(
    sort_key_arrays: list[ArrayLike], descending: tuple[bool, ...], k: int
) -> ArrayLike:
    """The first ``k`` entries of ``multikey_sort_indices``.

    With a NumPy number as first key and far more rows than ``k``, only
    rows whose first key is no later than the k-th one can be in the
    answer: they are found in one pass and only they are sorted over all
    keys (q3 at SF-10: 10 of 1.1M groups by revenue, then date). The
    candidates stay in row order, so ties resolve as in the full stable
    sort.
    """
    descending = tuple(descending)
    first = sort_key_arrays[0] if sort_key_arrays else None
    n = len(first) if first is not None else 0
    if (
        first is not None
        and 0 < k
        and n >= _TOPK_PREFILTER_MIN_ROWS
        and n >= k * _TOPK_PREFILTER_MIN_RATIO
    ):
        key = _coarse_first_key(first, descending[0])
        if key is not None:
            kth = _kth_smallest(key, k)
            if kth == kth:  # a NaN k-th value means every row is a candidate
                candidates = np.flatnonzero(key <= kth)
                if len(candidates) * 2 <= n:
                    subset = [
                        arr[candidates]
                        if isinstance(arr, np.ndarray)
                        else arr.take(pa.array(candidates))
                        for arr in sort_key_arrays
                    ]
                    order = multikey_sort_indices(subset, descending)
                    return candidates[np.asarray(order[:k])]
    return multikey_sort_indices(sort_key_arrays, descending)[:k]


def _composite_key(codes: list[np.ndarray]) -> np.ndarray | None:
    """Integer order codes of several keys packed into one int64 key, most
    significant first, so one stable sort replaces a pass per key (q16: a
    count and three group keys over 18K rows). None when a key is not an
    signed integer array or the packed range does not fit."""
    if len(codes) < 2 or not len(codes[0]):
        return None
    key = None
    total = 1
    for c in codes:
        if not (isinstance(c, np.ndarray) and c.dtype.kind == "i"):
            return None  # (uint64 codes need not fit an int64)
        lo, hi = int(c.min()), int(c.max())
        span = hi - lo + 1
        total *= span
        if total >= 1 << 62:
            return None
        part = c.astype(np.int64, copy=False) - lo if lo else c.astype(np.int64)
        key = part if key is None else key * span + part
    return key


def _distinct_codes(arr: ArrayLike) -> np.ndarray:
    """Equality codes of one column, computed in its storage (nulls coded)."""
    if isinstance(arr, np.ndarray):
        import pandas as pd

        codes, _ = pd.factorize(arr, use_na_sentinel=False)
        return codes
    if pa.types.is_dictionary(arr.type):
        # dictionary_encode leaves a dictionary column as is (per-chunk
        # indices): unify the chunks, and code null as its own value
        codes, k = _dictionary_codes(arr)
        return np.where(codes < 0, k, codes)
    if pa.types.is_floating(arr.type):
        # Arrow hashes floats by bits: -0.0 + 0.0 is 0.0, one value
        arr = pc.add(arr, 0.0)
    encoded = pc.dictionary_encode(arr, null_encoding="encode")
    if isinstance(encoded, pa.ChunkedArray):
        # chunk dictionaries extend one memo table, so indices are global
        return np.concatenate(
            [selection_to_numpy(c.indices) for c in encoded.chunks]
            or [np.array([], dtype=np.int32)]
        )
    return selection_to_numpy(encoded.indices)


def _take_rows(arrays: ArrayDict, indices: ArrayLike) -> ArrayDict:
    """Every column of ``arrays`` at ``indices``, each with its own storage's
    take kernel."""
    return {
        name: dispatch_kernel("take", get_array_backend(arr), arr, indices)
        for name, arr in arrays.items()
    }


def sorts_in_parts(node: PhysicalSort | PhysicalTopK) -> bool:
    """Whether parts of the input of ``node`` can be sorted alone. A key that
    is not row-wise (``x - x.mean()``, a running sum) has another value in a
    part, and the order of a categorical is that of its categories, which are
    known once every batch is read."""
    schema = node.input.output_schema
    kinds = [
        schema[name]
        for expr in node.by
        for name in get_referenced_columns(expr)
        if name in schema
    ]
    return all(is_row_wise(expr._ir) for expr in node.by) and not any(
        kind.categorical is not None
        or (kind.arrow_type is not None and pa.types.is_dictionary(kind.arrow_type))
        for kind in kinds
    )


@dataclass
class PhysicalSort(PhysicalPlan):
    """
    Physical sort operation.

    Sorts by specified columns with configurable algorithm.

    External Merge Sort
    -------------------
    When spilling is enabled and input data exceeds the operator memory budget,
    this operator uses external merge sort:

    1. Read input in batches (streaming if available)
    2. Sort each batch in memory
    3. Spill sorted batches (runs) to disk
    4. K-way merge the sorted runs to produce final output

    This allows sorting datasets larger than available memory.
    """

    input: PhysicalPlan
    by: tuple[Expr, ...]
    descending: tuple[bool, ...]
    schema: Schema
    algorithm: Literal["quicksort", "mergesort", "heapsort", "stable"] = "quicksort"
    # Set by the decision layer when the order of the input was not kept
    # (engine/decisions.py): raise ``TiesSeen`` if two rows tie
    check_ties: bool = False
    # Group-bys and joins below that may drop their order (set by the
    # decision layer): ties are checked as with ``check_ties`` if one did
    # (``order_dropped``).
    tie_sources: tuple[
        PhysicalHashAggregate | PhysicalHashJoin | PhysicalDistinct, ...
    ] = dataclasses.field(default=(), compare=False)
    # Whether its batches may hold Arrow dictionaries for the text columns
    # that it was given as codes (set by the pipeline engine)
    codes_out: bool = dataclasses.field(default=False, compare=False)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if isinstance(self.input, StreamedBatches):
            out = concat_batches(list(self.execute_batches(context)), self.schema)
        else:
            out = self._execute(context)
        if _checks_ties(self):
            _check_tied(out, _tied_rows(out, self.by, self.schema))
        return out

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The sorted rows in batches: a file scan's batches (a
        ``StreamedBatches`` input) are sorted in runs that spill past the
        budget and merged as a stream (physical/sort_stream.py)."""
        budget = context.memory_budget
        if not isinstance(self.input, StreamedBatches) or budget is None:
            yield self.execute(context)
            return
        from pandas.lazy.physical.sort_stream import sorted_stream
        from pandas.lazy.physical.text_codes import TextCodes

        batches = self.input.execute_batches(context)
        schema = self.input.output_schema
        read: set[str] = set().union(*map(get_referenced_columns, self.by))
        # (a constant key reads none, but takes its length from one)
        keys = sorted(read) or schema.names[:1]
        lead = (lambda arrays: self._keys(arrays, 1)[0], self.descending[0])
        coded = dict(self.input.coded or {})
        for name, dtype in schema.fields.items():
            if dtype.arrow_type is not None and pa.types.is_dictionary(
                dtype.arrow_type
            ):
                coded[name] = dtype.arrow_type
        codes = TextCodes(coded) if coded else None
        parts = sorted_stream(
            batches if codes is None else map(codes.encode, batches),
            self._order,
            budget,
            schema,
            keys,
            lead,
        )
        for part in parts:
            yield part if codes is None else codes.decode(part, self.codes_out)

    def _order(self, arrays: ArrayDict) -> np.ndarray:
        """The stable permutation that sorts ``arrays``."""
        keys = self._keys(arrays, len(self.by))
        return np.asarray(multikey_sort_indices(keys, self.descending))

    def _keys(self, arrays: ArrayDict, n: int) -> list[ArrayLike]:
        """The first ``n`` keys of the rows of ``arrays``."""
        evaluator = ArrayEvaluator(arrays, schema=self.input.output_schema)
        keys = []
        for expr in self.by[:n]:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            keys.append(
                arrays[ir.name] if isinstance(ir, FieldRef) else evaluator.evaluate(ir)
            )
        return keys

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        # Check if we should use external sort (spill-enabled out-of-core sorting)
        if context.spill_enabled:
            # Try streaming external sort if input supports it
            if hasattr(self.input, "execute_batches"):
                return self._execute_external_sort(context)

        input_arrays = self.input.execute(context)

        # Handle simple single-column sort using kernels directly
        if len(self.by) == 1:
            expr = self.by[0]
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg

            if isinstance(ir, FieldRef) and not _is_dictionary(input_arrays[ir.name]):
                # Simple column sort - use kernel directly
                col_name = ir.name
                arr = input_arrays[col_name]
                backend = get_array_backend(arr)
                descending = self.descending[0]

                # Get sort indices using kernel
                numbers = None
                if len(arr) >= RADIX_MIN_ROWS:
                    numbers = _whole_number_key(arr, descending)
                if numbers is not None:
                    sort_indices = numpy_sort_indices(numbers)
                elif backend == "arrow":
                    order = "descending" if descending else "ascending"
                    sort_indices = dispatch_kernel(
                        "array_sort_indices", backend, arr, order=order
                    )
                else:
                    sort_indices = dispatch_kernel(
                        "sort_indices", backend, arr, descending=descending
                    )

                # Apply indices to all arrays (parallel for large data)
                return take_all_columns(input_arrays, sort_indices)

        # Multi-column or computed expression sort - use evaluator
        evaluator = ArrayEvaluator(input_arrays, schema=self.input.output_schema)

        # Evaluate sort keys
        sort_key_arrays = []
        for i, expr in enumerate(self.by):
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_key_arrays.append(input_arrays[ir.name])
            else:
                sort_key_arrays.append(evaluator.evaluate(ir))

        sort_indices = multikey_sort_indices(sort_key_arrays, self.descending)
        # Apply indices to all arrays (parallel for large data)
        return take_all_columns(input_arrays, sort_indices)

    def _execute_external_sort(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute sort using external merge sort for larger-than-memory data.

        Uses the spill manager's ExternalSorter to:
        1. Process input in batches
        2. Sort and spill each batch as a sorted run
        3. K-way merge all runs to produce final sorted output
        """

        spill_manager = context.spill_manager
        if spill_manager is None:
            # Fallback to in-memory sort if spill manager not available
            input_arrays = self.input.execute(context)
            return self._sort_in_memory(input_arrays, context)

        # Extract sort key column names
        sort_keys: list[str] = []
        for expr in self.by:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_keys.append(ir.name)
            else:
                # Complex expression - need to evaluate
                # Fall back to in-memory sort for now
                input_arrays = self.input.execute(context)
                return self._sort_in_memory(input_arrays, context)

        # Get operator budget from spill config
        spill_config = context._spill_config
        assert spill_config is not None

        # Create external sorter (ExternalSorter takes megabytes, converting
        # to bytes internally).
        sorter = ExternalSorter(
            spill_manager=spill_manager,
            name="sort",
            run_size_mb=spill_config.operator_budget_mb,
            descending=tuple(self.descending),
            order=multikey_sort_indices,
        )

        # Process input in batches
        for batch in self.input.execute_batches(context):
            sorter.add_batch(batch, sort_keys=sort_keys)

        # Finish sorting and get merged result (in each key's direction)
        return sorter.finish(sort_keys=sort_keys)

    def _sort_in_memory(
        self, input_arrays: ArrayDict, context: ExecutionContext
    ) -> ArrayDict:
        """In-memory sort fallback."""

        # Handle simple single-column sort using kernels directly
        if len(self.by) == 1:
            expr = self.by[0]
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg

            if isinstance(ir, FieldRef) and not _is_dictionary(input_arrays[ir.name]):
                col_name = ir.name
                arr = input_arrays[col_name]
                backend = get_array_backend(arr)
                descending = self.descending[0]

                if backend == "arrow":
                    order = "descending" if descending else "ascending"
                    sort_indices = dispatch_kernel(
                        "array_sort_indices", backend, arr, order=order
                    )
                else:
                    sort_indices = dispatch_kernel(
                        "sort_indices", backend, arr, descending=descending
                    )

                return _take_rows(input_arrays, sort_indices)

        # Multi-column sort
        evaluator = ArrayEvaluator(input_arrays, schema=self.input.output_schema)

        sort_key_arrays = []
        for expr in self.by:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_key_arrays.append(input_arrays[ir.name])
            else:
                sort_key_arrays.append(evaluator.evaluate(ir))

        sort_indices = multikey_sort_indices(sort_key_arrays, self.descending)

        return _take_rows(input_arrays, sort_indices)

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Sort requires all input to determine global order."""
        return True


# =============================================================================
# TopK Node
# =============================================================================


_LATE_ROWS = "__late_rows__"

# Rows that tie at the cut of a top-k: so many times more rows are looked at until all
# are seen, and at most so many
_MORE_TIES = 8
_MOST_TIES = 1 << 16
# Rows that tie are compared for these first
_FEW_TIES = 16


def _topk_with_late(
    node: PhysicalTopK, input_arrays: LateColumns, context: ExecutionContext
) -> ArrayDict:
    """Top-k over an input with late columns (physical/late.py): the ones
    the sort keys do not read ride along as a row-number column and are
    selected at the kept rows only."""

    used: set[str] = set()
    for expr in node.by:
        collect_columns(expr._ir, used)
    late = {
        name: column
        for name, column in input_arrays.raw_items()
        if isinstance(column, LateColumn) and name not in used
    }
    if not late or _LATE_ROWS in input_arrays:
        input_arrays.gather_all()
        return node._topk_rows(dict(input_arrays), context)
    # (reading a late sort key gathers it)
    plain = {name: input_arrays[name] for name in input_arrays if name not in late}
    n = len(next(iter(late.values())))
    plain[_LATE_ROWS] = np.arange(n, dtype=np.int64)
    kept = node._topk_rows(plain, context)
    rows = kept.pop(_LATE_ROWS)
    if not isinstance(rows, np.ndarray):
        rows = selection_to_numpy(rows)
    out = {
        name: late[name].take(rows) if name in late else kept[name]
        for name in input_arrays
    }
    return with_late(out)


@dataclass
class PhysicalTopK(PhysicalPlan):
    """
    Physical TopK operation.

    Efficiently returns top K rows without full sort using:
    - Single-key: np.argpartition for O(n) selection
    - Multi-key: heap-based streaming for O(n log k) selection
    - Streaming input: Processes batches incrementally using heap

    Streaming Execution
    -------------------
    For streaming inputs with small k, uses heap-based selection:
    - Maintains a heap of size k as batches arrive
    - O(n log k) time complexity instead of O(n log n) for full sort
    - Memory efficient: only stores k rows at a time
    """

    input: PhysicalPlan
    k: int
    by: tuple[Expr, ...]
    descending: tuple[bool, ...]
    schema: Schema
    # Set by the decision layer when the order of the input was not kept
    # (engine/decisions.py): raise ``TiesSeen`` if two rows tie that decide
    # which rows are kept or their order
    check_ties: bool = False
    # as ``PhysicalSort.tie_sources``
    tie_sources: tuple[
        PhysicalHashAggregate | PhysicalHashJoin | PhysicalDistinct, ...
    ] = dataclasses.field(default=(), compare=False)

    @property
    def supports_streaming(self) -> bool:
        # TopK with streaming uses heap-based selection
        # Result isn't streaming, but input can be processed in streaming
        return False

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if not (self.check_ties or self.tie_sources) or self.k < 1:
            return self._execute(context)
        # one row more: a tie at the cut decides which rows are kept
        k = self.k + 1
        while True:
            wider = dataclasses.replace(self, k=k, check_ties=False, tie_sources=())
            out = wider._execute(context)
            if not _checks_ties(self):
                break
            tied = _tied_rows(out, self.by, self.schema)
            # the rows from the last one kept on that do not tie with the next
            ends = np.flatnonzero(~tied[self.k - 1 :])
            if len(tied) + 1 < k or len(ends):
                _check_tied(out, tied[: self.k - 1 + ends[0]] if len(ends) else tied)
                break
            # all that tie with it have to be seen, whether they are the same row
            k *= _MORE_TIES
            if k > _MOST_TIES or isinstance(self.input, StreamedBatches):
                raise TiesSeen
        out = dict(out.items())
        if out and len(next(iter(out.values()))) > self.k:
            out = {name: arr[: self.k] for name, arr in out.items()}
        return out

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        # For small k with streaming input, use vectorized streaming approach
        if (
            0 < self.k <= 10000
            and self.input.supports_streaming
            and sorts_in_parts(self)
        ):
            return self._execute_streaming_topk(context)
        return self._execute_materialized_topk(context)

    def _execute_streaming_topk(self, context: ExecutionContext) -> ArrayDict:
        """
        Vectorized streaming top-k selection.

        Processes input batches incrementally using vectorized operations:
        1. For each batch, select top-k using select_k kernel
        2. Concatenate partial results (O(k * num_batches) rows)
        3. Final top-k selection on merged partials

        This is O(n) per batch for selection, much faster than row-by-row heap.
        """

        partial_results: list[ArrayDict] = []

        for batch in self.input.execute_batches(context):
            # Skip empty batches
            first_arr = next(iter(batch.values()))
            if len(first_arr) == 0:
                continue

            # Select top-k from this batch
            batch_topk = self._select_k_from_arrays(batch, self.k)
            if batch_topk:
                partial_results.append(batch_topk)

        if not partial_results:
            return self._make_empty_result(context)

        # If only one batch, return directly
        if len(partial_results) == 1:
            return partial_results[0]

        # Concatenate all partial results
        merged = self._concat_array_dicts(partial_results)

        # Final top-k selection on merged partials
        return self._select_k_from_arrays(merged, self.k)

    def _concat_array_dicts(self, arrays_list: list[ArrayDict]) -> ArrayDict:
        """Concatenate multiple ArrayDicts into one."""

        if not arrays_list:
            return {}

        result: ArrayDict = {}
        col_names = list(arrays_list[0].keys())

        for col_name in col_names:
            arrays = [d[col_name] for d in arrays_list if col_name in d]
            if not arrays:
                continue

            result[col_name] = concat_parts(arrays, "topk")

        return result

    def _select_k_from_arrays(self, arrays: ArrayDict, k: int) -> ArrayDict:
        """
        Select top-k rows from arrays using vectorized operations.

        For single-key: uses select_k_unstable kernel (O(n) partitioning)
        For multi-key: uses lexsort + take (O(n log n) but vectorized)
        """

        first_arr = next(iter(arrays.values()))
        arr_len = len(first_arr)

        if arr_len == 0:
            return {}

        # If k >= array length, return all rows (sorted)
        if k >= arr_len:
            return self._sort_arrays(arrays)

        # Single-key case: use select_k_unstable kernel
        if len(self.by) == 1:
            expr = self.by[0]
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg

            if isinstance(ir, FieldRef) and not _is_dictionary(arrays[ir.name]):
                col_name = ir.name
                arr = arrays[col_name]
                backend = get_array_backend(arr)
                descending = self.descending[0]
                order = "descending" if descending else "ascending"

                if backend == "numpy":
                    topk_indices = dispatch_kernel(
                        "select_k_unstable", backend, arr, k, order=order
                    )
                else:
                    topk_indices = dispatch_kernel(
                        "select_k_unstable", backend, arr, k, sort_keys=[("", order)]
                    )

                return _take_rows(arrays, topk_indices)

        # Multi-key case: lexsort + take top k
        evaluator = ArrayEvaluator(arrays, schema=self.input.output_schema)
        sort_key_arrays = []

        for expr in self.by:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_key_arrays.append(arrays[ir.name])
            else:
                sort_key_arrays.append(evaluator.evaluate(ir))

        # Build keys for lexsort (reversed order, with negation for descending)
        sort_indices = multikey_sort_indices(sort_key_arrays, self.descending)
        sort_indices = sort_indices[:k]

        return _take_rows(arrays, sort_indices)

    def _sort_arrays(self, arrays: ArrayDict) -> ArrayDict:
        """Sort arrays by the sort keys (used when k >= array length)."""

        evaluator = ArrayEvaluator(arrays, schema=self.input.output_schema)
        sort_key_arrays = []

        for expr in self.by:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_key_arrays.append(arrays[ir.name])
            else:
                sort_key_arrays.append(evaluator.evaluate(ir))

        sort_indices = multikey_sort_indices(sort_key_arrays, self.descending)

        return _take_rows(arrays, sort_indices)

    def _make_empty_result(self, context: ExecutionContext) -> ArrayDict:
        """Create empty result arrays matching schema."""

        return empty_schema_arrays(self.schema)

    def _execute_materialized_topk(self, context: ExecutionContext) -> ArrayDict:
        input_arrays = self.input.execute(context)

        if isinstance(input_arrays, LateColumns):
            return _topk_with_late(self, input_arrays, context)
        return self._topk_rows(input_arrays, context)

    def _topk_rows(
        self, input_arrays: ArrayDict, context: ExecutionContext
    ) -> ArrayDict:
        if self.k == 0:
            # Return empty arrays
            result: ArrayDict = {}
            for name, arr in input_arrays.items():
                if hasattr(arr, "slice"):
                    result[name] = arr.slice(0, 0)
                else:
                    result[name] = arr[:0]
            return result

        # Get array length
        arr_len = n_rows(input_arrays)

        if self.k >= arr_len:
            # Need full sort - delegate to sort behavior

            if len(self.by) == 1:
                expr = self.by[0]
                ir = expr._ir
                if isinstance(ir, Alias):
                    ir = ir.arg
                if isinstance(ir, FieldRef) and not _is_dictionary(
                    input_arrays[ir.name]
                ):
                    col_name = ir.name
                    arr = input_arrays[col_name]
                    backend = get_array_backend(arr)
                    descending = self.descending[0]

                    if backend == "arrow":
                        order = "descending" if descending else "ascending"
                        sort_indices = dispatch_kernel(
                            "array_sort_indices", backend, arr, order=order
                        )
                    else:
                        sort_indices = dispatch_kernel(
                            "sort_indices", backend, arr, descending=descending
                        )

                    return _take_rows(input_arrays, sort_indices)

            # Fall back to multi-key sort for full result
            evaluator = ArrayEvaluator(input_arrays, schema=self.input.output_schema)
            sort_key_arrays = []
            for expr in self.by:
                ir = expr._ir
                if isinstance(ir, Alias):
                    ir = ir.arg
                if isinstance(ir, FieldRef):
                    sort_key_arrays.append(input_arrays[ir.name])
                else:
                    sort_key_arrays.append(evaluator.evaluate(ir))

            sort_indices = multikey_sort_indices(sort_key_arrays, self.descending)

            return _take_rows(input_arrays, sort_indices)

        # Use select_k for efficient TopK when k < arr_len
        if len(self.by) == 1:
            expr = self.by[0]
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg

            if isinstance(ir, FieldRef) and not _is_dictionary(input_arrays[ir.name]):
                # Simple single-column TopK - use select_k kernel
                col_name = ir.name
                arr = input_arrays[col_name]
                backend = get_array_backend(arr)
                descending = self.descending[0]

                if backend == "numpy":
                    order = "descending" if descending else "ascending"
                    topk_indices = dispatch_kernel(
                        "select_k_unstable", backend, arr, self.k, order=order
                    )
                elif _coarse_first_key_applies(arr, self.k):
                    # long text: only rows whose first bytes are among the
                    # k smallest are compared in full
                    topk_indices = topk_multikey_indices([arr], (descending,), self.k)
                else:
                    # Arrow: use sort_indices + slice
                    order = "descending" if descending else "ascending"
                    topk_indices = dispatch_kernel(
                        "select_k_unstable",
                        backend,
                        arr,
                        self.k,
                        sort_keys=[("", order)],
                    )

                return _take_rows(input_arrays, topk_indices)

        # Multi-column TopK - evaluate all keys and use argpartition + sort
        evaluator = ArrayEvaluator(input_arrays, schema=self.input.output_schema)

        sort_key_arrays = []
        for expr in self.by:
            ir = expr._ir
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                sort_key_arrays.append(input_arrays[ir.name])
            else:
                sort_key_arrays.append(evaluator.evaluate(ir))

        sort_indices = topk_multikey_indices(sort_key_arrays, self.descending, self.k)

        return _take_rows(input_arrays, sort_indices)

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


# =============================================================================
# Limit Node
# =============================================================================


@dataclass
class PhysicalLimit(PhysicalPlan):
    """
    Physical limit (row count restriction).

    Streaming Execution
    -------------------
    This operator supports streaming execution with early termination.
    For head() operations, it stops reading from the input once enough
    rows have been collected, providing significant speedups for large
    datasets.

    Note: Tail operations (offset=-1) require all data and cannot
    benefit from early termination in streaming mode.
    """

    input: PhysicalPlan
    n: int
    offset: int
    schema: Schema

    @property
    def supports_streaming(self) -> bool:
        # Tail operations need all data, so don't support streaming
        # for offset=-1 (special marker for tail)
        if self.offset == -1:
            return False
        return self.input.supports_streaming

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream limited batches with early termination.

        For head() operations, stops reading from input once the
        limit is reached. For skip+limit operations, skips the
        required rows before yielding results.

        Yields
        ------
        ArrayDict
            Batches limited to the requested number of rows.
        """
        if self.offset == -1:
            yield from self._tail_batches(context)
            return

        rows_seen = 0
        rows_yielded = 0

        # a file scan below reads batch by batch while the limit draws
        before, context.stop_early = context.stop_early, True
        try:
            for batch in self.input.execute_batches(context):
                if not batch:
                    continue

                first_arr = next(iter(batch.values()))
                batch_len = len(first_arr)

                if batch_len == 0:
                    continue

                # Handle offset (skip rows)
                if self.offset > 0 and rows_seen + batch_len <= self.offset:
                    # Skip entire batch
                    rows_seen += batch_len
                    continue

                # Calculate what to keep from this batch
                skip_start = max(0, self.offset - rows_seen) if self.offset > 0 else 0
                keep_count = min(batch_len - skip_start, self.n - rows_yielded)

                if keep_count > 0:
                    # Slice the batch
                    sliced = self._slice_batch(
                        batch, skip_start, skip_start + keep_count
                    )
                    yield sliced
                    rows_yielded += keep_count

                rows_seen += batch_len

                # Early termination - we have enough rows!
                if rows_yielded >= self.n:
                    return
        finally:
            context.stop_early = before

    def _tail_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """Yield the last ``n`` rows of the input, keeping only the batches
        that can still hold them while the input streams past."""
        kept: deque[tuple[ArrayDict, int]] = deque()
        kept_rows = 0
        for batch in self.input.execute_batches(context):
            if not batch:
                continue
            batch_len = len(next(iter(batch.values())))
            if batch_len == 0:
                continue
            kept.append((batch, batch_len))
            kept_rows += batch_len
            while kept and kept_rows - kept[0][1] >= self.n:
                kept_rows -= kept.popleft()[1]
        drop = kept_rows - self.n
        for i, (batch, batch_len) in enumerate(kept):
            if i == 0 and drop > 0:
                batch = self._slice_batch(batch, drop, batch_len)
            yield batch

    def _slice_batch(self, batch: ArrayDict, start: int, end: int) -> ArrayDict:
        """Slice all arrays in a batch."""
        result: ArrayDict = {}
        for name, arr in batch.items():
            if hasattr(arr, "slice"):
                # Arrow array
                result[name] = arr.slice(start, end - start)
            else:
                # NumPy array
                result[name] = arr[start:end]
        return result

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute limit and return all results at once.

        For streaming-capable inputs, uses execute_batches() with early
        termination for efficiency. For tail operations or non-streaming
        inputs, falls back to materializing all data first.
        """
        # Tail operation needs all data
        if self.offset == -1:
            return self._execute_tail(context)

        # For streaming sources, use batched execution with early termination
        if self.input.supports_streaming:
            return self._materialize_batches(context)

        # Non-streaming fallback: get all data, then slice
        return self._execute_slice(context)

    def _execute_tail(self, context: ExecutionContext) -> ArrayDict:
        """Execute tail operation (needs all data)."""
        input_arrays = self.input.execute(context)
        arr_len = n_rows(input_arrays)

        start = max(0, arr_len - self.n)
        end = arr_len

        return self._slice_batch(input_arrays, start, end)

    def _execute_slice(self, context: ExecutionContext) -> ArrayDict:
        """Execute as a simple slice on materialized data."""
        input_arrays = self.input.execute(context)
        arr_len = n_rows(input_arrays)

        if self.offset > 0:
            start = self.offset
            end = min(self.offset + self.n, arr_len)
        else:
            start = 0
            end = min(self.n, arr_len)

        return self._slice_batch(input_arrays, start, end)

    def _materialize_batches(self, context: ExecutionContext) -> ArrayDict:
        """Materialize batches from execute_batches into single result."""

        batches = list(self.execute_batches(context))

        if not batches:
            # Return empty result
            return empty_schema_arrays(self.schema)

        if len(batches) == 1:
            return batches[0]

        # Concatenate all batches preserving column order
        result: ArrayDict = {}
        for col_name in get_ordered_columns(batches):
            chunks = [batch[col_name] for batch in batches if col_name in batch]
            if chunks:
                result[col_name] = concat_parts(chunks, "limit")

        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


# =============================================================================
# Distinct Node
# =============================================================================


def _int_first_occurrence(arr: np.ndarray) -> np.ndarray | None:
    """Ascending first-occurrence row indices of a NumPy int column, or None.

    A sorted column (lineitem's ``l_orderkey`` after a filter, TPC-H q4's
    EXISTS as ``distinct``) takes its run starts; a dense range takes one
    reversed scatter into a key-sized table. Both skip hashing and the
    index sort.
    """
    if arr.dtype.kind not in "iu" or arr.dtype == np.dtype("uint64") or len(arr) < 2:
        return None
    n = len(arr)
    # an unsorted column usually shows it within the first rows
    head = arr[:1025]
    if (head[1:] >= head[:-1]).all() and (arr[1:] >= arr[:-1]).all():
        idx = np.empty(n, dtype=bool)
        idx[0] = True
        np.not_equal(arr[1:], arr[:-1], out=idx[1:])
        return np.flatnonzero(idx)
    lo, hi = int(arr.min()), int(arr.max())
    span = hi - lo + 1
    if span > max(4 * n, 1 << 20):
        return None
    from pandas._libs.lazy_groupby import dense_first_rows

    keys = np.ascontiguousarray(arr, dtype=np.int64)
    return dense_first_rows(keys, lo, span)


def equality_columns(arr: ArrayLike) -> list[np.ndarray]:
    """Int64 columns on which two rows agree where they hold one value of
    ``arr`` (every missing value is one): the values themselves where they
    fit, else equality codes."""
    if isinstance(arr, np.ndarray):
        values = equality_values(arr)
        if values is not None:
            return [values]
    elif (
        pa.types.is_integer(arr.type)
        or pa.types.is_floating(arr.type)
        or pa.types.is_boolean(arr.type)
        or (pa.types.is_temporal(arr.type) and arr.type.bit_width == 64)
    ):
        arr = one_chunk(arr) if isinstance(arr, pa.ChunkedArray) else arr
        missing = []
        if arr.null_count:
            missing = [arr.is_null().to_numpy(zero_copy_only=False).astype(np.int64)]
        if pa.types.is_temporal(arr.type):
            arr = arr.view(pa.int64())
        if missing:
            zero = pa.scalar(False if pa.types.is_boolean(arr.type) else 0, arr.type)
            arr = arr.fill_null(zero)
        values = equality_values(arr.to_numpy(zero_copy_only=False))
        if values is not None:
            return [values, *missing]
    codes = _distinct_codes(arr)
    return [np.ascontiguousarray(codes.astype(np.int64, copy=False))]


@dataclass
class PhysicalDistinct(PhysicalPlan):
    """
    Physical distinct (duplicate removal).
    """

    input: PhysicalPlan
    subset: tuple[str, ...] | None
    schema: Schema
    # Set by the decision layer: nothing sees the order of its rows, or
    # only sorts that check for ties when ``order_dropped`` says that it
    # gave them in another
    order_free: bool = False
    order_dropped: OrderDropped = dataclasses.field(
        default_factory=OrderDropped, compare=False, repr=False
    )
    # That is so only as long as the sorts above find no ties
    ties_checked: bool = False
    # The rows count as in the order of these columns (name, descending): the
    # sort that sat right below, of a table too large to hold (set by the
    # pipeline engine: physical/groupby/over_sort.py). The input has them
    # besides the columns of ``schema``.
    sorted_by: tuple[tuple[str, bool], ...] = ()

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if isinstance(self.input, StreamedBatches):
            return concat_batches(list(self.execute_batches(context)), self.schema)
        arrays = self.input.execute(context)
        if self.sorted_by and arrays:
            order = multikey_sort_indices(
                [arrays[name] for name, _ in self.sorted_by],
                tuple(descending for _, descending in self.sorted_by),
            )
            arrays = _take_rows(arrays, order)
        return self._without_keys(self._distinct(arrays))

    def _without_keys(self, arrays: ArrayDict) -> ArrayDict:
        """``arrays`` without the columns only ``sorted_by`` needs."""
        if not self.sorted_by:
            return arrays
        names = set(self.schema.names)
        return {n: arr for n, arr in arrays.items() if n in names or is_index_col(n)}

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The distinct rows of a file scan's or join's batches, in batches
        when they are many (physical/distinct_stream.py)."""
        if not isinstance(self.input, StreamedBatches):
            yield self.execute(context)
            return
        from pandas.lazy.physical.distinct_stream import distinct_batches

        order_seen = not self.order_free
        rows, dropped = distinct_batches(
            self.input.execute_batches(context),
            self._distinct,
            self.subset,
            context.memory_budget,
            order_seen,
            self.sorted_by,
            self.input.again,
            self.input.coded,
        )
        if dropped:
            self.order_dropped.seen = True
        empty = True
        for part in rows:
            empty = False
            yield self._without_keys(part)
        if empty:
            none = concat_batches([], self.input.schema)
            yield self._without_keys(self._distinct(none))

    def _distinct(self, input_arrays: ArrayDict) -> ArrayDict:
        # Get columns to check for distinctness
        if self.subset:
            check_cols = list(self.subset)
        else:
            # All data columns (exclude index columns)
            check_cols = [
                name for name in input_arrays.keys() if not is_index_col(name)
            ]

        # Defensive: an empty input (no rows materialized upstream, e.g. a
        # fully-filtered scan) must return empty
        if not input_arrays or not check_cols:
            return dict(input_arrays)
        if len(check_cols) == 1:
            arr = input_arrays[check_cols[0]]
            if isinstance(arr, np.ndarray):
                rows = _int_first_occurrence(arr)
                if rows is not None:
                    return _take_rows(input_arrays, rows)
        columns = [
            column for c in check_cols for column in equality_columns(input_arrays[c])
        ]
        return _take_rows(input_arrays, first_rows(columns))

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Distinct requires all input to deduplicate globally."""
        return True


@dataclass
class PhysicalGroupByHead(PhysicalPlan):
    """Keep the first ``n`` rows of each group (group-wise head).

    With a preceding sort this yields top-k rows per group as plain rows. The
    kept row positions come from pandas' ``groupby(...).head(n)`` over just the
    key columns (preserving input order); all columns are then gathered by
    those positions, so payload backends are preserved.
    """

    input: PhysicalPlan
    group_keys: tuple[str, ...]
    n: int
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:

        input_arrays = self.input.execute(context)
        keys = list(self.group_keys)
        # keys wrapped zero-copy in their storage (pandas groups Arrow keys
        # with Arrow's hashing)
        key_data = {name: array_to_pandas(input_arrays[name]) for name in keys}
        # head(n) over just the key columns gives the original positions of the
        # first n rows of each group, in input order.
        key_df = frame_of_arrays(key_data)
        keep = key_df.groupby(keys, sort=False).head(self.n).index.to_numpy()

        return {
            name: dispatch_kernel("take", get_array_backend(arr), arr, keep)
            for name, arr in input_arrays.items()
        }

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Group-wise head needs all rows of each group present."""
        return True


def _checks_ties(node: PhysicalSort | PhysicalTopK) -> bool:
    """Whether a sort has to check its rows for ties: the order of its
    input was not kept (a join chain decided so), or a group-by or join
    below dropped its order as it ran."""
    return node.check_ties or any(a.order_dropped.seen for a in node.tie_sources)


def _check_tied(arrays: ArrayDict, tied: np.ndarray) -> None:
    """Raise ``TiesSeen`` if two rows that tie differ in any column: then someone sees
    which comes first. ``tied`` is for each row whether it ties with the next."""
    rows = np.flatnonzero(tied)
    # (a few first: most often the first two differ)
    for some in (rows[:_FEW_TIES], rows[_FEW_TIES:]):
        if len(some) and not _same_rows(arrays, some, some + 1):
            raise TiesSeen


def _same_rows(arrays: ArrayDict, rows: np.ndarray, others: np.ndarray) -> bool:
    """Whether each of ``rows`` is the same as that of ``others``, to the sign of a
    zero (missing values are the same; Python objects are not compared)."""
    a, b = _take_rows(arrays, rows), _take_rows(arrays, others)
    return all(_same_values(a[name], b[name]) for name in a)


def _same_values(a: ArrayLike, b: ArrayLike) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype.kind == "f":
            missing = np.isnan(a)
            same = (a == b) & (np.signbit(a) == np.signbit(b))
            return bool((same | (missing & np.isnan(b))).all())
        if a.dtype.kind in "mM":
            a, b = a.view(np.int64), b.view(np.int64)
        return a.dtype.kind in "iubUS" and bool((a == b).all())
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    a, b = one_chunk(a), one_chunk(b)
    if pa.types.is_floating(a.type):
        # (NaN is not missing here)
        return a.is_null().equals(b.is_null()) and _same_values(
            a.to_numpy(zero_copy_only=False), b.to_numpy(zero_copy_only=False)
        )
    return a.equals(b)


def _tied_rows(arrays: ArrayDict, by: tuple[Expr, ...], schema: Schema) -> np.ndarray:
    """For each row of sorted ``arrays`` but the last whether the next has equal sort
    keys (missing values equal to each other)."""
    import pandas as pd

    n = len(next(iter(dict.values(arrays)))) if arrays else 0
    if n < 2:
        return np.zeros(0, dtype=bool)
    evaluator = None
    same = np.ones(n - 1, dtype=bool)
    for expr in by:
        ir = expr._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if isinstance(ir, FieldRef) and ir.name in arrays:
            key = arrays[ir.name]
        else:
            if evaluator is None:
                evaluator = ArrayEvaluator(dict(arrays.items()), schema=schema)
            key = evaluator.evaluate(ir)
        values = key if isinstance(key, np.ndarray) else array_to_pandas(key)
        missing = np.asarray(pd.isna(values), dtype=bool)
        equal = values[1:] == values[:-1]
        if not (isinstance(equal, np.ndarray) and equal.dtype == bool):
            # missing values compare as missing
            equal = np.asarray(
                pd.array(np.asarray(equal, dtype=object), dtype="boolean").fillna(
                    False
                ),
                dtype=bool,
            )
        same &= equal | (missing[1:] & missing[:-1])
        if not same.any():
            break
    return same
