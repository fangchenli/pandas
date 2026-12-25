"""The groups that a top-k or limit right above a group-by keeps.

Found from the first rows of the groups, before any key is gathered: a top-k of
millions of groups then builds the keys of a few.
"""

from __future__ import annotations

from itertools import pairwise
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_groupby import top_k_positions
from pandas._libs.lazy_string import (
    compare_texts,
    first_texts,
)

from pandas.lazy.backends.convert import in_one_piece
from pandas.lazy.physical.groupby.keys import (
    _hash_str_buffers,
    _whole_numbers,
    groupby_pool,
)
from pandas.lazy.physical.late import (
    BlankedText,
    LateColumn,
)
from pandas.lazy.threads import (
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.base import ArrayDict

# keys compared by each thread
_KEYS_A_THREAD = 32_768


class TopGroups(NamedTuple):
    """The groups a top-k or limit right above a group-by keeps
    (``PhysicalHashAggregate.top_groups``): the ``k`` first by the aggregate
    output ``by`` (``descending`` or not), ties by the group keys ``ties``
    (smallest first) and then by first appearance; or with ``by`` None the
    ``k`` groups that appear first."""

    by: str | None
    descending: bool
    k: int
    ties: tuple[str, ...] = ()


class GroupKeys(NamedTuple):
    """The keys of a group-by as columns of its input."""

    columns: ArrayDict
    names: Sequence[str]


def top_group_rows(
    values: ArrayDict,
    reps: np.ndarray,
    top: TopGroups,
    keys: GroupKeys | None = None,
) -> np.ndarray:
    """Positions of the groups ``top`` keeps: by the aggregate's values, ties
    by first row (the order a stable sort gives groups numbered by first
    appearance), in O(groups). ``reps`` are the groups' first rows, in ``keys``.

    With ``top.ties``, groups that these keep out may come too, all in order
    of first appearance: the top-k above sorts them. So do all groups when
    the values are not plain NumPy numbers without NaN."""
    n_groups = len(reps)
    k = min(top.k, n_groups)
    if top.by is None:
        if k == n_groups:
            return np.argsort(reps, kind="stable")
        first = np.argpartition(reps, k - 1)[:k] if k else np.empty(0, np.intp)
        return first[np.argsort(reps[first], kind="stable")]
    given = values.get(top.by)
    v = _in_order_of_integers(given) if isinstance(given, np.ndarray) else None
    if v is None:
        return np.argsort(reps, kind="stable")
    if k == 0:
        return np.empty(0, dtype=np.intp)

    # one pass with a heap of k (a partition of mostly tied counts is slow:
    # 53 ms for 2M)
    firsts = np.ascontiguousarray(reps, dtype=np.int64)
    chosen = top_k_positions(v, firsts, k, top.descending)
    if not top.ties or k == n_groups:
        # (ranks of the values: a negated int64 may overflow)
        ranks = np.unique(v[chosen], return_inverse=True)[1]
        order = np.lexsort((reps[chosen], -ranks if top.descending else ranks))
        return chosen[order]
    last = v[chosen].min() if top.descending else v[chosen].max()
    tied = np.flatnonzero(v == last)
    before = chosen[v[chosen] != last]
    if len(before) + len(tied) > k:
        tied = _first_by_keys(tied, k - len(before), reps, top.ties, keys)
    rows = np.concatenate([before, tied])
    return rows[np.argsort(reps[rows], kind="stable")]


def _in_order_of_integers(values: np.ndarray) -> np.ndarray | None:
    """``values`` as int64 numbers in the same order, equal where they are;
    None if that cannot be."""
    kind, size = values.dtype.kind, values.dtype.itemsize
    if kind in "mM":
        values = values.view("i8")
    elif kind == "f":
        if size > 8 or np.isnan(values).any():
            return None
        bits = (values.astype(np.float64) + 0.0).view(np.int64)  # (one zero)
        # (the larger the bits of a negative number, the smaller it is)
        return bits ^ ((bits >> 63) & np.int64(0x7FFF_FFFF_FFFF_FFFF))
    elif not (kind in "ib" or (kind == "u" and size < 8)):
        return None
    return np.ascontiguousarray(values, dtype=np.int64)


def _first_by_keys(
    tied: np.ndarray,
    need: int,
    reps: np.ndarray,
    ties: tuple[str, ...],
    keys: GroupKeys | None,
) -> np.ndarray:
    """The ``need`` of the groups ``tied`` that come first by the keys ``ties``,
    one key after the other. Too many of them where a key is not of a type
    that can be told apart here, or where the ties leave some groups equal."""
    kept: list[np.ndarray] = []
    if keys is None:
        return tied
    rest = set(keys.names)
    for name in ties:
        rest.discard(name)
        if need == 0 or len(tied) <= need or name not in keys.columns:
            break
        split = _split_by_key(
            _as_stored(keys.columns, name), reps[tied], need, distinct=not rest
        )
        if split is None:
            break
        smaller, equal = split
        kept.append(tied[smaller])
        need -= len(smaller)
        tied = tied[equal]
    if need > 0:
        kept.append(tied)
    return np.concatenate(kept) if kept else tied[:0]


def _as_stored(columns: ArrayDict, name: str) -> object:
    """A column as it is: a ``LateColumn`` stays ungathered."""
    return dict.get(columns, name) if isinstance(columns, dict) else columns[name]


def _split_by_key(
    column: object, at: np.ndarray, need: int, *, distinct: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """Of the rows ``at`` of a key, which come before its ``need``-th smallest
    value, and which equal it. If the values are ``distinct`` the first may be
    the ``need`` rows themselves, and the second none.

    None for a type whose order is not known here."""
    numbers = _numbers_of(column)
    if numbers is not None:
        return _split_numbers(numbers, at, need)
    texts = _texts(column, at)
    if texts is None:
        return None
    offsets, data, rows = texts
    chosen = _first_texts(offsets, data, rows, need)
    if distinct:
        return chosen, chosen[:0]
    last = _last_text(offsets, data, rows, chosen)
    side = np.empty(len(rows), dtype=np.int8)

    def compare(part: slice) -> None:
        compare_texts(offsets, data, rows[part], last, side[part])

    _on_threads(compare, _parts(len(rows)))
    return np.flatnonzero(side < 0), np.flatnonzero(side == 0)


def _numbers_of(column: object) -> np.ndarray | None:
    """A column of numbers or times that ``_in_order_of_integers`` may take."""
    if isinstance(column, np.ndarray):
        return column
    if not isinstance(column, (pa.Array, pa.ChunkedArray)) or column.null_count:
        return None
    if not (pa.types.is_integer(column.type) or pa.types.is_temporal(column.type)):
        return None
    if pa.types.is_uint64(column.type):
        return None
    if isinstance(column, pa.ChunkedArray):
        column = in_one_piece(column)
    return _whole_numbers(column)


def _split_numbers(
    column: np.ndarray, at: np.ndarray, need: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """``_split_by_key`` for numbers."""

    def smallest(part: slice) -> tuple[np.ndarray, np.ndarray] | None:
        numbers = _in_order_of_integers(column.take(at[part]))
        if numbers is None:
            return None
        k = min(need, len(numbers))
        first = np.arange(len(numbers), dtype=np.int64)
        return numbers, numbers[top_k_positions(numbers, first, k, False)]

    parts = _parts(len(at))
    found = [f for f in _on_threads(smallest, parts) if f is not None]
    if len(found) < len(parts):
        return None
    last = np.sort(np.concatenate([values for _, values in found]))[need - 1]

    def compare(i: int) -> tuple[np.ndarray, np.ndarray]:
        numbers, start = found[i][0], parts[i].start
        return (
            np.flatnonzero(numbers < last) + start,
            np.flatnonzero(numbers == last) + start,
        )

    before, equal = zip(*_on_threads(compare, range(len(parts))), strict=True)
    return np.concatenate(before), np.concatenate(equal)


def _texts(
    column: object, at: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Where the texts of some rows of a column lie: the offsets and the bytes
    of a column, and the rows of it (-1: an empty text)."""
    if isinstance(column, BlankedText):
        rows = column.source_rows(at)
        column = column.source
    elif isinstance(column, LateColumn):
        rows = column.rows.take(at)
        column = column.source
    else:
        rows = at
    if not isinstance(column, (pa.Array, pa.ChunkedArray)):
        return None
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    if isinstance(column, pa.ChunkedArray):
        column = in_one_piece(column)
    buffers = _hash_str_buffers(column)
    if buffers is None:
        return None
    return (*buffers, np.ascontiguousarray(rows, dtype=np.int64))


def _parts(n: int) -> list[slice]:
    """``n`` rows cut into a part for each thread, if there are many."""
    threads = 1 if on_engine_thread() else thread_count()
    count = max(1, min(threads, n // _KEYS_A_THREAD))
    edges = [n * i // count for i in range(count + 1)]
    return [slice(a, b) for a, b in pairwise(edges)]


def _on_threads[T, R](work: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """What ``work`` gives for each item, on a thread for each if there are more
    than one."""
    return list(groupby_pool().map(work, items) if len(items) > 1 else map(work, items))


def _first_texts(
    offsets: np.ndarray, data: np.ndarray, rows: np.ndarray, k: int
) -> np.ndarray:
    """``first_texts`` on all threads."""
    parts = _parts(len(rows))
    if len(parts) == 1:
        return first_texts(offsets, data, rows, k)

    def of_part(part: slice) -> np.ndarray:
        return first_texts(offsets, data, rows[part], k) + part.start

    found = np.concatenate(_on_threads(of_part, parts))
    return found[first_texts(offsets, data, rows[found], k)]


def _last_text(
    offsets: np.ndarray, data: np.ndarray, rows: np.ndarray, chosen: np.ndarray
) -> int:
    """The row, of those ``chosen``, whose text comes last."""
    last = int(rows[chosen[0]])
    side = np.empty(len(chosen), dtype=np.int8)
    while True:
        compare_texts(offsets, data, rows[chosen], last, side)
        after = np.flatnonzero(side > 0)
        if len(after) == 0:
            return last
        last = int(rows[chosen[after[0]]])
