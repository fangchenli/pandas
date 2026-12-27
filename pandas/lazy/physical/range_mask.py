"""
One-pass range predicates for filters.

``lo <= col <= hi`` written as two comparisons costs two passes over the
column plus an AND of two row-sized masks. The helpers here recognize a
range on one NumPy column (int64, datetime64 or float64 against literals) or
Arrow column (int64 or double) and compute its mask in one pass with
``pandas._libs.lazy_fused_agg``'s ``range_mask_*`` kernels, split across
threads for large inputs.

``merge_range_union`` also collapses an OR of overlapping or touching
ranges on one column into the single range they cover (TPC-H q19 tests
``1 <= q <= 11 or 10 <= q <= 20 or 20 <= q <= 30``: eleven passes over
lineitem that are one range, ``1 <= q <= 30``).

Everything here returns ``None`` (or the node unchanged) when the shape is
not exactly a range, so callers fall back to the ordinary evaluator.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import numpy as np

from pandas.lazy.backends.convert import (
    arrow_values,
    is_arrow_number,
    unpacked_bits,
    valid_bits,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.ir import IRNode


_LOWER = {"greater_equal": False, "greater": True}  # function -> strict
_UPPER = {"less_equal": False, "less": True}
_PARALLEL_RANGE_MIN_ROWS = 1_000_000
# column-against-column comparisons the ``compare_rows`` kernel takes
_COMPARE_OPS = {
    "less": 0,
    "less_equal": 1,
    "greater": 2,
    "greater_equal": 3,
    "equal": 4,
    "not_equal": 5,
}
_COMPARE_ROWS_MIN_ROWS = 100_000
_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1


def literal_bound(node: IRNode) -> tuple[str, bool, bool, Any] | None:
    """``(column, is_lower, strict, value)`` of ``FieldRef <cmp> Literal``."""
    if not (isinstance(node, Call) and not node.kwargs and len(node.args) == 2):
        return None
    col, lit = node.args
    if not (isinstance(col, FieldRef) and isinstance(lit, Literal)):
        return None
    if node.function in _LOWER:
        return col.name, True, _LOWER[node.function], lit.value
    if node.function in _UPPER:
        return col.name, False, _UPPER[node.function], lit.value
    return None


def as_range(node: IRNode) -> tuple[str, IRNode, IRNode] | None:
    """``(column, lower_node, upper_node)`` when ``node`` is the AND of one
    lower and one upper bound on the same column."""
    if not (
        isinstance(node, Call)
        and node.function == "and_"
        and not node.kwargs
        and len(node.args) == 2
    ):
        return None
    a, b = literal_bound(node.args[0]), literal_bound(node.args[1])
    if a is None or b is None or a[0] != b[0] or a[1] == b[1]:
        return None
    lo, hi = (node.args[0], node.args[1]) if a[1] else (node.args[1], node.args[0])
    return a[0], lo, hi


def _range_bound(node: IRNode) -> tuple[str, bool, bool, Any]:
    """``literal_bound`` of a node known to be one side of a range."""
    bound = literal_bound(node)
    assert bound is not None
    return bound


def pair_ranges(parts: list[IRNode]) -> list[IRNode]:
    """Conjuncts with a column's lone lower bound and lone upper bound
    joined into one ``and_`` node (at the position of the first), so the
    pair is evaluated as a range."""
    by_col: dict[str, list[int]] = {}
    for i, part in enumerate(parts):
        b = literal_bound(part)
        if b is not None:
            by_col.setdefault(b[0], []).append(i)
    out = list(parts)
    drop = set()
    for idxs in by_col.values():
        if len(idxs) != 2:
            continue
        i, j = idxs
        if _range_bound(parts[i])[1] == _range_bound(parts[j])[1]:
            continue  # two bounds on the same side
        out[i] = Call("and_", (parts[i], parts[j]))
        drop.add(j)
    return [p for k, p in enumerate(out) if k not in drop]


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _or_leaves(node: IRNode) -> list[IRNode]:
    if isinstance(node, Call) and node.function == "or_" and not node.kwargs:
        return [leaf for a in node.args for leaf in _or_leaves(a)]
    return [node]


def merge_range_union(node: IRNode) -> IRNode:
    """An OR of ranges on one column with numeric literal bounds, replaced
    by the single range they cover when they overlap or touch into one
    interval; otherwise ``node`` unchanged. A row is in the union exactly
    when it is in the covering interval, and a missing value is missing
    (or False) in both forms."""
    leaves = _or_leaves(node)
    if len(leaves) < 2:
        return node
    spans = []
    column = None
    for leaf in leaves:
        rng = as_range(leaf)
        if rng is None or (column is not None and rng[0] != column):
            return node
        column = rng[0]
        lo, hi = _range_bound(rng[1]), _range_bound(rng[2])
        if not (is_number(lo[3]) and is_number(hi[3])):
            return node
        if lo[3] != lo[3] or hi[3] != hi[3]:  # NaN bound
            return node
        if lo[3] > hi[3] or (lo[3] == hi[3] and (lo[2] or hi[2])):
            return node  # an empty interval: leave it to the evaluator
        spans.append((lo[3], lo[2], hi[3], hi[2], rng[1], rng[2]))
    # by lower bound; at equal values the inclusive bound reaches further
    spans.sort(key=lambda s: (s[0], s[1]))
    first = spans[0]
    hi_val, hi_strict, hi_node = first[2], first[3], first[5]
    for lo_val, lo_strict, nxt_hi, nxt_strict, _lo_node, nxt_node in spans[1:]:
        # a gap: the next interval starts past the covered end, or exactly
        # at it with neither side including that point
        if lo_val > hi_val or (lo_val == hi_val and lo_strict and hi_strict):
            return node
        if nxt_hi > hi_val or (nxt_hi == hi_val and hi_strict and not nxt_strict):
            hi_val, hi_strict, hi_node = nxt_hi, nxt_strict, nxt_node
    return Call("and_", (first[4], hi_node))


def int_bounds(lo: tuple[float, bool], hi: tuple[int, bool]) -> tuple[int, int] | None:
    """Closed int64 bounds of an integer range, or None if not integral."""
    (lo_val, lo_strict), (hi_val, hi_strict) = lo, hi
    if not (
        isinstance(lo_val, (int, np.integer))
        and isinstance(hi_val, (int, np.integer))
        and not isinstance(lo_val, (bool, np.bool_))
        and not isinstance(hi_val, (bool, np.bool_))
    ):
        return None
    lo_i = int(lo_val) + (1 if lo_strict else 0)
    hi_i = int(hi_val) - (1 if hi_strict else 0)
    return max(lo_i, _I64_MIN), min(hi_i, _I64_MAX)


def datetime_value(value: Any, unit: str) -> int | None:
    """A tz-naive datetime literal as an integer in ``unit``, when it
    converts exactly."""
    from pandas import Timestamp

    if isinstance(value, Timestamp):
        if value.tz is not None:
            return None
        value = value.to_datetime64()
    if not isinstance(value, np.datetime64) or np.isnat(value):
        return None
    lit = value.astype(f"datetime64[{unit}]")
    if lit.astype(value.dtype) != value:
        return None
    return int(lit.astype(np.int64))


def range_spec(arrays: ArrayDict, node: IRNode) -> tuple[Any, ...] | None:
    """A range predicate (see ``as_range``) over a NumPy int64 /
    datetime64 / float64 column as ``("i8", vals, lo, hi)``,
    ``("f8", vals, lo, hi, lo_strict, hi_strict)`` or ``("empty", vals)``;
    None when ``node`` is not such a range."""
    rng = as_range(node)
    if rng is None:
        return None
    arr = arrays.get(rng[0])
    if not (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.flags.c_contiguous):
        return None
    lo, hi = _range_bound(rng[1]), _range_bound(rng[2])
    if arr.dtype == np.int64 or arr.dtype.kind == "M":
        if arr.dtype.kind == "M":
            unit = np.datetime_data(arr.dtype)[0]
            lo_i = datetime_value(lo[3], unit)
            hi_i = datetime_value(hi[3], unit)
            if lo_i is None or hi_i is None:
                return None
            bounds = int_bounds((lo_i, lo[2]), (hi_i, hi[2]))
            if bounds is None:
                return None
            # NaT is the smallest int64 and must stay False
            bounds = (max(bounds[0], _I64_MIN + 1), bounds[1])
            vals = arr.view(np.int64)
        else:
            bounds = int_bounds((lo[3], lo[2]), (hi[3], hi[2]))
            if bounds is None:
                return None
            vals = arr
        if bounds[0] > bounds[1]:
            return ("empty", vals)
        return ("i8", vals, bounds[0], bounds[1])
    if arr.dtype == np.float64:
        if not (is_number(lo[3]) and is_number(hi[3])):
            return None
        lo_f, hi_f = float(lo[3]), float(hi[3])
        if lo_f != lo[3] or hi_f != hi[3]:  # inexact int -> float, or NaN
            return None
        return ("f8", arr, lo_f, hi_f, lo[2], hi[2])
    return None


class _Piece(NamedTuple):
    """Rows of a column that lie together, from ``start`` on."""

    start: int
    spec: tuple[Any, ...]  # ``range_spec`` of its values
    valid: np.ndarray | None  # Arrow's bits of the rows that are not missing
    offset: int  # the first row's bit


def _pieces(arrays: ArrayDict, node: IRNode) -> list[_Piece] | None:
    """The column of a range predicate; None when ``node`` is not such a range."""
    spec = range_spec(arrays, node)
    if spec is not None:
        return [_Piece(0, spec, None, 0)]
    rng = as_range(node)
    arr = None if rng is None else arrays.get(rng[0])
    if rng is None or not is_arrow_number(arr):
        return None
    pieces: list[_Piece] = []
    start = 0
    for chunk in arr.chunks if hasattr(arr, "chunks") else [arr]:
        spec = range_spec({rng[0]: arrow_values(chunk)}, node)
        if spec is None:
            return None
        pieces.append(_Piece(start, spec, *valid_bits(chunk)))
        start += len(chunk)
    return pieces


def _by_rows[T](run: Callable[[_Piece, int, int], T], pieces: list[_Piece]) -> list[T]:
    """``run(piece, start, stop)`` for the rows of the pieces, in parts on several
    threads when they are many."""
    sizes = [len(piece.spec[1]) for piece in pieces]
    n = sum(sizes)
    parallel = n >= _PARALLEL_RANGE_MIN_ROWS and not on_elementwise_thread()
    threads = threads_for(n, _PARALLEL_RANGE_MIN_ROWS) if parallel else 1
    step = max(-(-n // threads), 1)
    parts = [
        (piece, lo, min(lo + step, size))
        for piece, size in zip(pieces, sizes, strict=True)
        for lo in range(0, size, step)
    ]
    each = elementwise_pool().map if parallel else map
    return list(each(lambda part: run(*part), parts))


def range_mask(arrays: ArrayDict, node: IRNode) -> np.ndarray | None:
    """Boolean mask of a range predicate (see ``as_range``) over a NumPy int64 /
    datetime64 / float64 column or an Arrow int64 / double one, in one pass; None when
    ``node`` is not such a range."""
    pieces = _pieces(arrays, node)
    if pieces is None:
        return None
    from pandas._libs.lazy_fused_agg import (
        range_mask_f8,
        range_mask_i8,
    )

    out = np.empty(sum(len(piece.spec[1]) for piece in pieces), dtype=np.uint8)

    def fill(piece: _Piece, start: int, stop: int) -> None:
        kind, vals, *params = piece.spec
        part = out[piece.start + start : piece.start + stop]
        if kind == "empty":
            part[:] = 0
            return
        fn: Any = range_mask_i8 if kind == "i8" else range_mask_f8
        fn(vals[start:stop], 0, stop - start, *params, part)
        if piece.valid is not None:
            part &= unpacked_bits(piece.valid, piece.offset + start, stop - start)

    _by_rows(fill, pieces)
    return out.view(bool)


def range_rows(
    arrays: ArrayDict,
    node: IRNode,
    max_fraction: float | None = None,
    codes: np.ndarray | None = None,
    table: np.ndarray | None = None,
) -> np.ndarray | None:
    """Ascending positions of the rows a range predicate keeps: what
    ``np.flatnonzero(range_mask(...))`` returns, without the mask. None
    when ``node`` is not such a range, or when a sample of the column
    keeps more than ``max_fraction`` of its rows.

    With ``codes`` (one uint8 per row) and ``table`` (256 bools), only rows
    whose code the table keeps are returned: a test on a dictionary-coded
    string column, read alongside the range.

    A filter that is one range (a date window) otherwise wrote a row-sized
    mask and scanned it again for the kept rows; here each row slice
    writes its positions directly (q14, q15: 6M rows, about 1% kept).
    """
    pieces = _pieces(arrays, node)
    if pieces is None:
        return None
    pieces = [piece for piece in pieces if piece.spec[0] != "empty"]
    n = sum(len(piece.spec[1]) for piece in pieces)
    if n == 0:
        return np.empty(0, dtype=np.intp)
    if max_fraction is not None and n > 65_536:
        read = kept = 0
        for piece in pieces:
            hit = _sample_hits(piece, n // 4096)
            if codes is not None:
                assert table is not None
                own = codes[piece.start : piece.start + len(piece.spec[1])]
                hit &= table[own[:: n // 4096]]
            read += len(hit)
            kept += int(np.count_nonzero(hit))
        if kept > max_fraction * read:
            return None

    from pandas._libs.lazy_fused_agg import (
        range_code_rows_f8,
        range_code_rows_i8,
        range_rows_f8,
        range_rows_i8,
        valid_rows,
    )

    keeps = None if table is None else np.ascontiguousarray(table).view(np.uint8)

    def kernel(piece: _Piece, start: int, stop: int) -> np.ndarray:
        kind, vals, *params = piece.spec
        fn: Any
        if codes is not None:
            fn = range_code_rows_i8 if kind == "i8" else range_code_rows_f8
            own = codes[piece.start : piece.start + len(vals)]
            params = [*params, own, keeps]
        else:
            fn = range_rows_i8 if kind == "i8" else range_rows_f8
        # room for every row; only the pages actually written are touched
        out = np.empty(stop - start, dtype=np.intp)
        out = out[: fn(vals, start, stop, *params, out)]
        if piece.valid is None and not piece.start:
            return out
        return out[: valid_rows(out, piece.valid, piece.offset, piece.start)]

    parts = _by_rows(kernel, pieces)
    # a copy also of one part, so the row-sized buffer is released
    return np.concatenate(parts)


def _sample_hits(piece: _Piece, step: int) -> np.ndarray:
    """Which of every ``step``-th row a range keeps."""
    spec = piece.spec
    sample = spec[1][::step]
    if spec[0] == "i8":
        return (sample >= spec[2]) & (sample <= spec[3])
    return (sample > spec[2] if spec[4] else sample >= spec[2]) & (
        sample < spec[3] if spec[5] else sample <= spec[3]
    )


def _compared_columns(
    arrays: ArrayDict, node: IRNode
) -> tuple[np.ndarray, np.ndarray, int, bool] | None:
    """``(a, b, op, nat)`` when ``node`` compares two NumPy columns of one
    dtype, int64 or datetime64 / timedelta64, as int64 views; else None."""
    if not (
        isinstance(node, Call)
        and node.function in _COMPARE_OPS
        and not node.kwargs
        and len(node.args) == 2
        and isinstance(node.args[0], FieldRef)
        and isinstance(node.args[1], FieldRef)
    ):
        return None
    a, b = arrays.get(node.args[0].name), arrays.get(node.args[1].name)
    if not (
        isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
        and a.dtype == b.dtype
        and (a.dtype == np.int64 or a.dtype.kind in "mM")
        and a.ndim == 1
        and a.shape == b.shape
        and a.flags.c_contiguous
        and b.flags.c_contiguous
    ):
        return None
    nat = a.dtype.kind in "mM"
    return a.view(np.int64), b.view(np.int64), _COMPARE_OPS[node.function], nat


_COMPARE_KEEP_PARALLEL_MIN_ROWS = 100_000


def compare_keep_rows(
    arrays: ArrayDict, node: IRNode, idx: np.ndarray
) -> np.ndarray | None:
    """The rows of ``idx`` (positions in the columns) where one column
    compares true to another, in order: the two values of each row are
    read in place, slice by slice across the threads, where gathering both
    columns, comparing and indexing ``idx`` by the result ran three
    row-sized passes on one core (q12 at SF-10: 12 ms). None unless
    ``node`` is such a comparison (see ``_compared_columns``)."""
    got = _compared_columns(arrays, node)
    if got is None or idx.dtype != np.intp or not idx.flags.c_contiguous:
        return None
    av, bv, op, nat = got
    from pandas._libs.lazy_fused_agg import compare_keep_rows_i8

    n = len(idx)

    def kernel(start: int) -> np.ndarray:
        end = min(start + step, n)
        out = np.empty(end - start, dtype=np.intp)
        return out[: compare_keep_rows_i8(av, bv, idx, start, end, op, nat, out)]

    if n >= _COMPARE_KEEP_PARALLEL_MIN_ROWS and not on_elementwise_thread():
        pool = elementwise_pool()
        step = -(-n // threads_for(n, _COMPARE_KEEP_PARALLEL_MIN_ROWS))
        return np.concatenate(list(pool.map(kernel, range(0, n, step))))
    step = max(n, 1)
    return kernel(0).copy()


def compare_rows(arrays: ArrayDict, node: IRNode) -> np.ndarray | None:
    """Ascending positions of the rows where one column compares true to
    another (``l_receiptdate > l_commitdate``), without the row-sized mask:
    a count per row slice, then every slice writes its rows into its range
    of one output. None unless ``node`` compares two NumPy columns of one
    dtype, int64 or datetime64 / timedelta64 (NaT compares as NumPy's)."""
    got = _compared_columns(arrays, node)
    if got is None:
        return None
    av, bv, op, nat = got
    n = len(av)
    if n < _COMPARE_ROWS_MIN_ROWS:
        return None
    if n == 0:
        return np.empty(0, dtype=np.intp)

    from pandas._libs.lazy_fused_agg import (
        compare_count_i8,
        compare_rows_i8,
    )

    run: Callable[..., Iterable[int]]
    if n >= _PARALLEL_RANGE_MIN_ROWS and not on_elementwise_thread():
        pool = elementwise_pool()
        step = -(-n // threads_for(n, _PARALLEL_RANGE_MIN_ROWS))
        run = pool.map
    else:
        step = n
        run = map
    starts = list(range(0, n, step))
    counts = list(
        run(lambda lo: compare_count_i8(av, bv, lo, min(lo + step, n), op, nat), starts)
    )
    offsets = np.concatenate(([0], np.cumsum(counts)))
    out = np.empty(int(offsets[-1]), dtype=np.intp)
    list(
        run(
            lambda j: compare_rows_i8(
                av,
                bv,
                starts[j],
                min(starts[j] + step, n),
                op,
                nat,
                out,
                int(offsets[j]),
            ),
            range(len(starts)),
        )
    )
    return out
