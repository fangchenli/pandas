"""
Group-bys whose keys have few possible values: every combination of them has a
place of its own, and each thread adds its rows to places that only it has.

Nothing is hashed, no row gets a number first, and the columns are read as they
are stored, NumPy's and Arrow's (``lazy_rows.aggregate_at_places``).
"""

from __future__ import annotations

import bisect
from itertools import pairwise
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_rows import (
    aggregate_at_places,
    merge_places,
    smallest_and_largest,
)

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.core import parallel_elementwise
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.backends.numpy.slices import (
    any_row,
    by_slices,
    nonzero_rows,
    put,
    taken,
)
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.physical.groupby.exact_sums import (
    spread_of_all,
)
from pandas.lazy.physical.groupby.reduce import _arrow_sum_in_eager_type
from pandas.lazy.threads import (
    in_parts,
    on_engine_thread,
    shared_pool,
    thread_count,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.threads import LazyPool

    # The smallest and the largest number of a key
    Ends = dict[str, tuple[int, int]]

# At most so many numbers for each thread to add to, and rows for each place: on the one
# thread there is, on several together (which other ways to group use as well) and on
# each of these
_MOST_NUMBERS = 1 << 23
_ROWS_PER_PLACE = 4
_SHARED_ROWS_PER_PLACE = 8
_ROWS_PER_SHARED_PLACE = 2
# Rows from which several threads add them
_SHARED_ROWS = 1 << 18
# Rows a thread adds at a time, or more, and at most so many times
_TURN_ROWS = 1 << 16
_TURNS = 16
# The places that a thread merges at a time, and the numbers that one merges alone
_MERGED_PLACES = 1 << 14
_MERGED_ALONE = 1 << 18
# Fewer groups for the rows than this are sorted by their first row
_ROWS_PER_SORTED_GROUP = 50
# Values that tell the step between those of a key that are far apart
_STEP_SAMPLE = 64
# Rows of a piece of a column, or more: smaller ones are joined first
_ROWS_PER_PIECE = 1 << 14
# Floats below it hold each whole number
_MOST_WHOLE = 2.0**53

_INT64 = np.iinfo(np.int64)


class _Piece(NamedTuple):
    """Numbers, and the bits of Arrow that say where there is one with the place of
    the first row's (None: everywhere)."""

    values: np.ndarray
    valid: tuple[np.ndarray, int] | None = None

    def rows(self, lo: int, hi: int) -> _Piece:
        valid = self.valid
        if valid is not None:
            valid = valid[0], valid[1] + lo
        return _Piece(self.values[lo:hi], valid)

    def some(self, step: int) -> np.ndarray:
        """Each ``step``-th number that is not missing."""
        values = self.values[::step]
        if self.valid is not None:
            bits, offset = self.valid
            at = offset + np.arange(0, len(self.values), step)
            values = values[(bits[at >> 3] >> (at & 7)) & 1 == 1]
        return values[values == values] if values.dtype.kind == "f" else values


class _Column(NamedTuple):
    """A column's numbers in the pieces that hold them, and the rows where these end."""

    pieces: list[_Piece]
    ends: list[int]

    @property
    def dtype(self) -> np.dtype:
        return self.pieces[0].values.dtype

    @property
    def has_gaps(self) -> bool:
        return any(piece.valid is not None for piece in self.pieces)

    def rows(self, lo: int, hi: int) -> _Piece:
        """The rows ``lo:hi``, which are in one piece."""
        i = bisect.bisect_right(self.ends, lo)
        start = self.ends[i - 1] if i else 0
        return self.pieces[i].rows(lo - start, hi - start)


class _Key(NamedTuple):
    """The key's values are ``low + i * unit``, ``i`` below ``width``."""

    column: _Column
    low: int
    width: int
    unit: int


class PlacedKeys(NamedTuple):
    """Keys, each combination of whose values has a place."""

    keys: list[_Key]
    size: int

    def rows(
        self, lo: int, hi: int
    ) -> list[tuple[np.ndarray, tuple[np.ndarray, int] | None, int, int, int, int]]:
        """The rows ``lo:hi``, which are in one piece, for the kernels."""
        out, stride = [], 1
        for key in self.keys:
            out.append((*key.column.rows(lo, hi), key.low, key.width, key.unit, stride))
            stride *= key.width
        return out


class _Step(NamedTuple):
    """How values are added to their place."""

    kind: int
    dtype: type
    start: float
    # For each place: a float sum has a second one for what rounding has added, a spread
    # has the squares of the distances from the mean, the mean and the count
    numbers: int = 1

    def places(self, size: int) -> np.ndarray:
        """As many places without a value."""
        return np.full(size * self.numbers, self.start, self.dtype)


# (as in lazy_rows.pyx)
_SUM_FLOAT = _Step(0, np.float64, 0.0, 2)
_SUM_INT = _Step(1, np.int64, 0)
COUNT = _Step(3, np.int64, 0)
_MIN_FLOAT = _Step(4, np.float64, np.nan)
_MAX_FLOAT = _Step(5, np.float64, np.nan)
_MIN_INT = _Step(6, np.int64, _INT64.max)
_MAX_INT = _Step(7, np.int64, _INT64.min)
_SPREAD = _Step(9, np.float64, 0.0, 3)


def aggregates_by_place(
    arrays: ArrayDict,
    group_cols: list[str],
    specs: list[AggSpec],
    selection: np.ndarray | None = None,
    key_ends: Ends | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """The aggregates ``specs`` of each group and its first row, in the order of
    these; on all threads, or on this one if it is the engine's own. None where the
    keys may have many values, or a key or an aggregate has no kernel here. (One key
    with many values: ``reduce._direct_address_grouped_arrays``.)"""
    if not all(may_have_places(dict.get(arrays, name)) for name in group_cols):
        return None
    planned = planned_steps(arrays, specs)
    if planned is None:
        return None
    steps, outputs = planned
    n = len(arrays[group_cols[0]])
    shared = n >= _SHARED_ROWS and not on_engine_thread()
    per_place = _SHARED_ROWS_PER_PLACE if shared else _ROWS_PER_PLACE
    # (its rows, the first one, and what the steps find)
    each = 2 + sum(step.numbers for step, _ in steps.values())
    most = min(int(n / per_place), _MOST_NUMBERS // each)
    keys = placed_keys(arrays, group_cols, most, key_ends)
    if keys is None:
        return None
    size = keys.size
    n_threads = 1
    if shared:
        n_threads = int(n / (_ROWS_PER_SHARED_PLACE * size))
        n_threads = max(1, min(n_threads, thread_count()))
    chosen = None if selection is None else selection.view(np.uint8)
    read = [key.column for key in keys.keys]
    read += [column for _, column in steps.values()]
    piece_ends = sorted({end for column in read for end in column.ends})

    kinds = [step for step, _ in steps.values()]
    # The threads take turns, as some cores are slower. (Not for a spread: its last
    # digits depend on which rows are added together.)
    n_turns = n_threads
    if n_threads > 1 and _SPREAD not in kinds:
        n_turns = max(n_threads, min(n // _TURN_ROWS, n_threads * _TURNS))
    cuts = [n * i // n_turns for i in range(n_turns + 1)]
    turns = iter(list(pairwise(cuts)))

    def add(
        own: Iterable[tuple[int, int]],
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray] | None:
        into = [step.places(size + 1) for step in kinds]
        rows, first = np.zeros((2, size + 1), dtype=np.int64)
        for a, b in (ab for turn in own for ab in within_pieces(piece_ends, *turn)):
            todo = [
                (step.kind, out, *column.rows(a, b))
                for out, (step, column) in zip(into, steps.values(), strict=True)
            ]
            some = None if chosen is None else chosen[a:b]
            if not aggregate_at_places(
                keys.rows(a, b), todo, 0, b - a, some, rows, first, a
            ):
                return None
        return into, rows, first

    if n_threads == 1:
        parts = [add(turns)]
    elif n_turns == n_threads:
        parts = list(pool().map(add, [[turn] for turn in turns]))
    else:
        parts = list(pool().map(add, [turns] * n_threads))
    done = [part for part in parts if part is not None]
    if len(done) < len(parts):
        return None
    places, rows, first = done[0]
    if len(done) > 1:
        least = _MERGED_ALONE // (each * len(done))
        in_parts(
            size + 1,
            lambda lo, hi: _merge(done, kinds, lo, hi),
            max(least, 1),
            part_rows=_MERGED_PLACES,
        )
    places = [values[: size + 1] for values in places]
    at = nonzero_rows(rows[:size] > 0)
    reps = taken(first, at)
    if any_row(len(reps) - 1, lambda lo, hi: reps[lo:hi] >= reps[lo + 1 : hi + 1]):
        at, reps = in_row_order(at, reps, n)
    found = {
        name: taken(values, at) for name, values in zip(steps, places, strict=True)
    }
    found[ROWS_OF_GROUP] = taken(rows, at)
    return {out: make(found) for out, make in outputs.items()}, reps


def _merge(
    parts: list[tuple[list[np.ndarray], np.ndarray, np.ndarray]],
    steps: list[_Step],
    lo: int,
    hi: int,
) -> None:
    """Put what all threads found for the places ``lo:hi`` into the first of
    ``parts``."""
    found, rows, first = zip(*parts, strict=True)
    todo = []
    for step, arrays in zip(steps, zip(*found, strict=True), strict=True):
        if step is _SPREAD:
            some = [part.reshape(step.numbers, -1)[:, lo:hi] for part in arrays]
            some[0][0] = spread_of_all(some)
        else:
            todo.append((step.kind, list(arrays)))
    merge_places(todo, list(rows), list(first), lo, hi)


def within_pieces(ends: list[int], lo: int, hi: int) -> Iterator[tuple[int, int]]:
    """The rows ``lo:hi`` cut where a piece of a column ends."""
    for end in ends[bisect.bisect_right(ends, lo) :]:
        if lo >= hi:
            return
        yield lo, min(end, hi)
        lo = end


def in_row_order(
    at: np.ndarray, reps: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """The places ``at`` and their first rows ``reps``, in the order of these."""
    if n > _ROWS_PER_SORTED_GROUP * len(reps):
        order = np.argsort(reps)
        return at[order], reps[order]
    is_first = np.zeros(n, dtype=bool)
    put(is_first, reps, np.ones(len(reps), dtype=bool))
    place = np.empty(n, dtype=np.int64)
    put(place, reps, at)
    reps = nonzero_rows(is_first)
    return taken(place, reps), reps


def may_have_places(key: object) -> bool:
    """Whether the type of a key is one with places. (Not that of a text that is not
    gathered yet: it stays so.)"""
    if isinstance(key, np.ndarray):
        return key.dtype.kind in "iubmM" or key.dtype == np.float64
    return is_arrow(key) and any(
        test(key.type)
        for test in (
            pa.types.is_integer,
            pa.types.is_boolean,
            pa.types.is_date32,
            pa.types.is_timestamp,
            pa.types.is_duration,
        )
    )


# Not the name of a step: the rows of each group
ROWS_OF_GROUP = ("", "rows")

_Steps = dict[tuple[str, str], tuple[_Step, _Column]]
_Outputs = dict[str, "Callable[[dict[tuple[str, str], np.ndarray]], ArrayLike]"]


def planned_steps(
    arrays: ArrayDict, specs: list[AggSpec]
) -> tuple[_Steps, _Outputs] | None:
    """The steps for ``specs`` by column and what they find, and how each output is
    made of what was found; None for one without a step."""
    steps: _Steps = {}
    outputs: _Outputs = {}
    columns: dict[str, _Column] = {}
    for out, col, func in specs:
        if col not in columns:
            read = _column(arrays[col])
            if read is None:
                return None
            columns[col] = read
        column, values = columns[col], arrays[col]
        dtype = column.dtype
        floats = dtype.kind == "f"

        def counted(
            col: str = col, column: _Column = column, floats: bool = floats
        ) -> tuple[str, str]:
            if not floats and not column.has_gaps:
                return ROWS_OF_GROUP
            steps[col, "count"] = COUNT, column
            return col, "count"

        if func == "count":
            outputs[out] = _taken(counted(), None)
        elif func in ("min", "max"):
            step = {
                ("min", True): _MIN_FLOAT,
                ("max", True): _MAX_FLOAT,
                ("min", False): _MIN_INT,
                ("max", False): _MAX_INT,
            }[func, floats]
            steps[col, func] = step, column
            outputs[out] = _taken((col, func), dtype)
        elif func == "sum":
            steps[col, "sum"] = (_SUM_FLOAT if floats else _SUM_INT), column
            outputs[out] = _taken(
                (col, "sum"), np.dtype(np.uint64) if dtype.kind == "u" else None
            )
        elif func == "mean" and (
            dtype != np.int64 or not isinstance(values, np.ndarray)
        ):
            # (Arrow's mean of int64 is that of the exact sum, eager NumPy's is not)
            if dtype == np.int64:
                low, high = _ends_of_values(column)
                if max(-low, high) * column.ends[-1] >= 2**63:
                    return None  # (the sum may not fit)
            steps[col, "sum"] = (_SUM_FLOAT if floats else _SUM_INT), column
            outputs[out] = _mean_of((col, "sum"), counted())
        elif func in ("std", "var"):
            steps[col, "spread"] = _SPREAD, column
            outputs[out] = _spread_of((col, "spread"), counted(), func)
        else:
            return None
        if not isinstance(values, np.ndarray):
            empty = None if floats or func not in ("min", "max") else counted()
            outputs[out] = _in_arrow(outputs[out], values.type, func, empty)
    return steps, outputs


def _column(values: ArrayLike) -> _Column | None:
    """The numbers of a column that has a step; None for others."""
    if isinstance(values, np.ndarray):
        if values.dtype == np.float64 or (
            values.dtype.kind in "iub" and values.dtype != np.uint64
        ):
            return _Column([_Piece(np.ascontiguousarray(values))], [len(values)])
        return None
    kind = values.type
    if not (pa.types.is_integer(kind) or pa.types.is_float64(kind)) or (
        pa.types.is_uint64(kind)
    ):
        return None
    return _in_place(values)


def _in_place(values: pa.Array | pa.ChunkedArray) -> _Column:
    """The buffers of an Arrow column of numbers."""
    if isinstance(values, pa.ChunkedArray):
        if values.num_chunks > max(len(values) // _ROWS_PER_PIECE, 1):
            values = one_chunk(values)
    chunks = [values] if isinstance(values, pa.Array) else values.chunks
    pieces = [_piece(chunk) for chunk in chunks if len(chunk)]
    if not pieces:
        pieces = [_Piece(np.empty(0, dtype=values.type.to_pandas_dtype()))]
    ends = np.cumsum([len(piece.values) for piece in pieces])
    return _Column(pieces, ends.tolist())


def _piece(values: pa.Array) -> _Piece:
    dtype = np.dtype(values.type.to_pandas_dtype())
    valid, data = values.buffers()
    numbers = np.frombuffer(data, dtype, len(values), values.offset * dtype.itemsize)
    if not values.null_count:
        return _Piece(numbers)
    return _Piece(numbers, (np.frombuffer(valid, np.uint8), values.offset))


def _in_arrow(
    make: Callable[[dict[tuple[str, str], np.ndarray]], ArrayLike],
    kind: pa.DataType,
    func: str,
    count: tuple[str, str] | None,
) -> Callable[[dict[tuple[str, str], np.ndarray]], ArrayLike]:
    """An output of a column of the Arrow type ``kind``, in Arrow; missing where the
    values ``count`` of the group are none, or it is NaN."""

    def made(found: dict[tuple[str, str], np.ndarray]) -> ArrayLike:
        mask = None if count is None else found[count] == 0
        values = copied_to_arrow(make(found), "result", mask=mask, from_pandas=True)
        return _arrow_sum_in_eager_type(values, kind) if func == "sum" else values

    return made


def _taken(
    name: tuple[str, str], dtype: np.dtype | None
) -> Callable[[dict[tuple[str, str], np.ndarray]], np.ndarray]:
    # (a copy, for no two outputs may be one array)
    return lambda found: found[name].astype(dtype or found[name].dtype)


def _mean_of(
    total: tuple[str, str], count: tuple[str, str]
) -> Callable[[dict[tuple[str, str], np.ndarray]], np.ndarray]:
    def mean(found: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
        totals, n = found[total], found[count]

        def some(lo: int, hi: int) -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.asarray(totals[lo:hi] / n[lo:hi])

        return by_slices(len(n), np.float64, some)

    return mean


def _spread_of(
    squares: tuple[str, str], count: tuple[str, str], func: str
) -> Callable[[dict[tuple[str, str], np.ndarray]], np.ndarray]:
    def spread(found: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
        of_group, n = found[squares], found[count]

        def some(lo: int, hi: int) -> np.ndarray:
            # (NaN for a group with one value or none)
            others = np.where(n[lo:hi] > 1, n[lo:hi] - 1.0, np.nan)
            variance = of_group[lo:hi] / others
            return np.sqrt(variance) if func == "std" else variance

        return by_slices(len(n), np.float64, some)

    return spread


def placed_keys(
    arrays: ArrayDict,
    group_cols: list[str],
    most: int,
    key_ends: Ends | None = None,
) -> PlacedKeys | None:
    """The keys with the places of their values; None for a key that is no whole
    number or date, or more than ``most`` places. ``key_ends`` keeps what is found for
    the next call."""
    key_ends = {} if key_ends is None else key_ends
    keys = []
    size = 1
    for name in group_cols:
        column = _key_column(arrays[name])
        if column is None:
            return None
        key = _placed_key(column, most // size, name, key_ends)
        if key is None:
            return None
        size *= key.width
        keys.append(key)
    return PlacedKeys(keys, size)


def _key_column(values: ArrayLike) -> _Column | None:
    """The numbers of a key, dates and times as such; None for others."""
    if isinstance(values, np.ndarray):
        kind = values.dtype.kind
        if kind == "b":
            values = values.view(np.uint8)
        elif kind in "mM":
            values = values.view(np.int64)
        return _column(values)
    if pa.types.is_boolean(values.type):
        values = parallel_elementwise(_as_bytes, values)
    elif pa.types.is_date32(values.type):
        values = _seen_as(values, pa.int32())
    elif pa.types.is_timestamp(values.type) or pa.types.is_duration(values.type):
        values = _seen_as(values, pa.int64())
    return _column(values) if pa.types.is_integer(values.type) else None


def _as_bytes(flags: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    return flags.cast(pa.uint8())


def _seen_as(
    values: pa.Array | pa.ChunkedArray, kind: pa.DataType
) -> pa.Array | pa.ChunkedArray:
    """An Arrow column in its own memory as one of the type ``kind``."""
    if isinstance(values, pa.Array):
        return values.view(kind)
    return pa.chunked_array([chunk.view(kind) for chunk in values.chunks], kind)


def _placed_key(column: _Column, most: int, name: str, key_ends: Ends) -> _Key | None:
    """The key ``name``; None for more than ``most`` places."""
    n = column.ends[-1]
    if not n:
        return None
    # (a sample is mostly enough to tell that there are too many values)
    step = max(n // _STEP_SAMPLE, 1)
    some = np.concatenate([piece.some(step) for piece in column.pieces])
    if some.dtype.kind == "f" and not _are_whole(some):
        return None
    some = some.astype(np.int64)
    some_low, some_high = (int(some.min()), int(some.max())) if len(some) else (0, 0)
    if some_low == _INT64.min:
        return None  # (NaT, for a row without a key)
    unit = int(np.gcd.reduce(some - some_low)) or 1
    if (some_high - some_low) // unit >= most:
        return None
    try:
        if name not in key_ends:
            key_ends[name] = _ends_of_values(column)
    except ValueError:
        return None
    low, high = key_ends[name]
    if low == _INT64.min or high - low > _INT64.max:
        return None
    if high - low < most:
        unit = 1
    elif (some_low - low) % unit or (high - low) % unit:
        return None
    width = (high - low) // unit + 1
    return _Key(column, low, width, unit) if width <= most else None


def _are_whole(values: np.ndarray) -> bool:
    return bool(((np.abs(values) < _MOST_WHOLE) & (values == np.floor(values))).all())


def _ends_of_values(column: _Column) -> tuple[int, int]:
    """The smallest and the largest number, 0 if there is none. ValueError if one of
    them is not whole."""
    n = column.ends[-1]
    n_threads = 1 if on_engine_thread() else threads_for(n, _SHARED_ROWS)

    def part(i: int) -> list[tuple[int, int]]:
        lo, hi = n * i // n_threads, n * (i + 1) // n_threads
        pieces = (column.rows(a, b) for a, b in within_pieces(column.ends, lo, hi))
        ends = (smallest_and_largest(*p, 0, len(p.values)) for p in pieces)
        return [found for found in ends if found is not None]

    parts = range(n_threads)
    done = map(part, parts) if n_threads == 1 else pool().map(part, parts)
    found = [ends for some in done for ends in some]
    if not found:
        return 0, 0
    return min(low for low, _ in found), max(high for _, high in found)


def pool() -> LazyPool:
    return shared_pool("lazy-group-places", takes_turns=True)
