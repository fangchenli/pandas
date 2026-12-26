"""
Group-bys whose keys have few possible values: every combination of them has a
place of its own, and each thread adds its rows to places that only it has.

Nothing is hashed, no row gets a number first, and the columns are read as they
are stored, NumPy's and Arrow's (``lazy_rows.aggregate_at_places``).
"""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import aggregate_at_places

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.physical.groupby.keys import (
    min_max,
    numbers_of_key,
)
from pandas.lazy.physical.groupby.reduce import _arrow_sum_in_eager_type
from pandas.lazy.threads import (
    on_engine_thread,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        ArrayLike,
    )

# At most so many places, and rows for each of them: on the one thread there is, on
# several together (which other ways to group use as well) and on each of these
_MOST_PLACES = 1 << 18
_ROWS_PER_PLACE = 4
_SHARED_ROWS_PER_PLACE = 8
_ROWS_PER_SHARED_PLACE = 2
# Rows from which several threads add them
_SHARED_ROWS = 1 << 18
# Fewer groups for the rows than this are sorted by their first row
_ROWS_PER_SORTED_GROUP = 50
# Values that tell the step between those of a key that are far apart
_STEP_SAMPLE = 64

_INT64 = np.iinfo(np.int64)


class _Column(NamedTuple):
    """A column's numbers, and the bits of Arrow that say where there is one with the
    place of the first row's (None: everywhere)."""

    values: np.ndarray
    valid: tuple[np.ndarray, int] | None = None


class _Key(NamedTuple):
    """The key's values are ``low + i * unit``, ``i`` below ``width``."""

    values: np.ndarray
    valid: tuple[np.ndarray, int] | None
    low: int
    width: int
    unit: int


class _Step(NamedTuple):
    """How values are added to their place, and places of two threads."""

    kind: int
    dtype: type
    start: float
    merge: Callable[..., np.ndarray]


# (as in lazy_rows.pyx)
_SUM_FLOAT = _Step(0, np.float64, 0.0, np.add)
_SUM_INT = _Step(1, np.int64, 0, np.add)
_COUNT_FLOAT = _Step(3, np.int64, 0, np.add)
_MIN_FLOAT = _Step(4, np.float64, np.nan, np.fmin)
_MAX_FLOAT = _Step(5, np.float64, np.nan, np.fmax)
_MIN_INT = _Step(6, np.int64, _INT64.max, np.minimum)
_MAX_INT = _Step(7, np.int64, _INT64.min, np.maximum)


def aggregates_by_place(
    arrays: ArrayDict,
    group_cols: list[str],
    specs: list[AggSpec],
    selection: np.ndarray | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """The aggregates ``specs`` of each group and its first row, in the order of
    these; on all threads, or on this one if it is the engine's own. None where the
    keys may have many values, or a key or an aggregate has no kernel here."""
    if not all(_may_have_places(dict.get(arrays, name)) for name in group_cols):
        return None
    planned = _steps(arrays, specs)
    if planned is None:
        return None
    steps, outputs = planned
    n = len(arrays[group_cols[0]])
    shared = n >= _SHARED_ROWS and not on_engine_thread()
    per_place = _SHARED_ROWS_PER_PLACE if shared else _ROWS_PER_PLACE
    keys = _placed_keys(arrays, group_cols, int(n / per_place))
    if keys is None:
        return None
    size = math.prod(key.width for key in keys)
    n_threads = 1
    if shared:
        n_threads = int(n / (_ROWS_PER_SHARED_PLACE * size))
        n_threads = max(1, min(n_threads, thread_count()))
    strided = []
    stride = 1
    for key in keys:
        strided.append((*key, stride))
        stride *= key.width
    chosen = None if selection is None else selection.view(np.uint8)

    def add(lo: int, hi: int) -> tuple[list[np.ndarray], np.ndarray, np.ndarray] | None:
        into: list[np.ndarray] = [
            np.full(size + 1, step.start, step.dtype) for step, _ in steps.values()
        ]
        rows, first = np.zeros((2, size + 1), dtype=np.int64)
        todo = [
            (step.kind, out, *column)
            for out, (step, column) in zip(into, steps.values(), strict=True)
        ]
        fits = aggregate_at_places(strided, todo, lo, hi, chosen, rows, first)
        return (into, rows, first) if fits else None

    cuts = [n * i // n_threads for i in range(n_threads + 1)]
    if n_threads == 1:
        parts = [add(0, n)]
    else:
        parts = list(shared_pool("lazy-group-places").map(add, cuts[:-1], cuts[1:]))
    done = [part for part in parts if part is not None]
    if len(done) < len(parts):
        return None
    places, rows, first = done[0]
    for more, more_rows, more_first in done[1:]:
        for i, (step, _) in enumerate(steps.values()):
            with np.errstate(invalid="ignore"):
                step.merge(places[i], more[i], out=places[i])
        first = np.where(rows == 0, more_first, first)
        rows += more_rows
    at = np.flatnonzero(rows[:size])
    reps = first[at]
    if not (reps[1:] > reps[:-1]).all():
        at, reps = _in_row_order(at, reps, n)
    found = {name: values[at] for name, values in zip(steps, places, strict=True)}
    found[_ROWS] = rows[at]
    return {out: make(found) for out, make in outputs.items()}, reps


def _in_row_order(
    at: np.ndarray, reps: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """The places ``at`` and their first rows ``reps``, in the order of these."""
    if n > _ROWS_PER_SORTED_GROUP * len(reps):
        order = np.argsort(reps)
        return at[order], reps[order]
    is_first = np.zeros(n, dtype=bool)
    is_first[reps] = True
    place = np.empty(n, dtype=np.int64)
    place[reps] = at
    reps = np.flatnonzero(is_first)
    return place[reps], reps


def _may_have_places(key: object) -> bool:
    """Whether the type of a key is one with places. (Not that of a text that is not
    gathered yet: it stays so.)"""
    if isinstance(key, np.ndarray):
        return key.dtype.kind in "iubmM"
    return isinstance(key, (pa.Array, pa.ChunkedArray)) and any(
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
_ROWS = ("", "rows")

_Steps = dict[tuple[str, str], tuple[_Step, _Column]]
_Outputs = dict[str, "Callable[[dict[tuple[str, str], np.ndarray]], ArrayLike]"]


def _steps(arrays: ArrayDict, specs: list[AggSpec]) -> tuple[_Steps, _Outputs] | None:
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
        dtype = column.values.dtype
        floats = dtype.kind == "f"

        def counted(
            col: str = col, column: _Column = column, floats: bool = floats
        ) -> tuple[str, str]:
            if not floats and column.valid is None:
                return _ROWS
            steps[col, "count"] = _COUNT_FLOAT, column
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
            steps[col, "sum"] = (_SUM_FLOAT if floats else _SUM_INT), column
            outputs[out] = _mean_of((col, "sum"), counted())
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
            return _Column(np.ascontiguousarray(values))
        return None
    kind = values.type
    if not (pa.types.is_integer(kind) or pa.types.is_float64(kind)) or (
        pa.types.is_uint64(kind)
    ):
        return None
    return _in_place(one_chunk(values))


def _in_place(values: pa.Array) -> _Column:
    """The buffers of an Arrow column of numbers."""
    dtype = np.dtype(values.type.to_pandas_dtype())
    valid, data = values.buffers()
    numbers = np.empty(0, dtype=dtype)
    if data is not None and len(values):
        numbers = np.frombuffer(
            data, dtype, len(values), values.offset * dtype.itemsize
        )
    if not values.null_count:
        return _Column(numbers)
    return _Column(numbers, (np.frombuffer(valid, np.uint8), values.offset))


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
        values = pa.array(make(found), mask=mask, from_pandas=True)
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
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(found[total] / found[count])

    return mean


def _placed_keys(
    arrays: ArrayDict, group_cols: list[str], most: int
) -> list[_Key] | None:
    """The keys with the places of their values; None for a key that is no whole
    number or date, or more than ``most`` places."""
    most = min(most, _MOST_PLACES)
    keys = []
    for name in group_cols:
        values, valid = arrays[name], None
        if not isinstance(values, np.ndarray):
            days = pa.types.is_date32(values.type)
            if values.null_count and (days or pa.types.is_integer(values.type)):
                numbers = one_chunk(values)
                if days:
                    numbers = numbers.view(pa.int32())
                key = _nullable_key(numbers, most)
                if key is None:
                    return None
                most //= key.width
                keys.append(key)
                continue
            if pa.types.is_boolean(values.type):
                values, valid = _in_place(one_chunk(values.cast(pa.uint8())))
            else:
                values = numbers_of_key(values)
        if values is None or not len(values):
            return None
        if values.dtype.kind == "b":
            values = values.view(np.uint8)
        elif values.dtype.kind in "mM":
            values = values.view(np.int64)
        elif values.dtype.kind not in "iu" or values.dtype == np.uint64:
            return None
        # (a sample is mostly enough to tell that there are too many values)
        some = values[:: max(len(values) // _STEP_SAMPLE, 1)].astype(np.int64)
        some_low, some_high = int(some.min()), int(some.max())
        if some_low == _INT64.min:
            return None  # (NaT, for a row without a key)
        unit = int(np.gcd.reduce(some - some_low)) or 1
        if (some_high - some_low) // unit >= most:
            return None
        values = np.ascontiguousarray(values)
        low, high = min_max(values)
        if low == _INT64.min or high - low > _INT64.max:
            return None
        if high - low < most:
            unit = 1
        elif (some_low - low) % unit or (high - low) % unit:
            return None
        width = (high - low) // unit + 1
        if width > most:
            return None
        most //= width
        keys.append(_Key(values, valid, low, width, unit))
    return keys


def _nullable_key(values: pa.Array, most: int) -> _Key | None:
    """A key of whole numbers of which some are missing; None for more than ``most``
    places."""
    if pa.types.is_uint64(values.type):
        return None
    some = pc.min_max(values[:: max(len(values) // _STEP_SAMPLE, 1)])
    ends = [some["min"].as_py(), some["max"].as_py()]
    if ends[0] is not None and ends[1] - ends[0] >= most:
        return None
    ends = [x.as_py() for x in pc.min_max(values).values()]
    low, high = (0, 0) if ends[0] is None else ends
    if high - low >= most:
        return None
    return _Key(*_in_place(values), low, high - low + 1, 1)
