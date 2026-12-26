"""
Group-bys whose keys have few possible values: every combination of them has a
place of its own, and each thread adds its rows to places that only it has.

Nothing is hashed, no row gets a number first, and the columns are read as they
are stored (``lazy_rows.aggregate_at_places``).
"""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np

from pandas._libs.lazy_rows import aggregate_at_places

from pandas.lazy.physical.groupby.keys import (
    min_max,
    numbers_of_key,
)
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

# At most so many places, and rows for each of them on a thread
_MOST_PLACES = 1 << 18
_ROWS_PER_PLACE = 4
# Rows from which several threads add them
_SHARED_ROWS = 1 << 18
# Values that tell the step between those of a key that are far apart
_STEP_SAMPLE = 64

_INT64 = np.iinfo(np.int64)


class _Key(NamedTuple):
    """The key's values are ``low + i * unit``, ``i`` below ``width``."""

    values: np.ndarray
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
    planned = _steps(arrays, specs)
    if planned is None:
        return None
    steps, outputs = planned
    n = len(arrays[group_cols[0]])
    n_threads = 1 if n < _SHARED_ROWS or on_engine_thread() else thread_count()
    keys = _placed_keys(arrays, group_cols, n // (_ROWS_PER_PLACE * n_threads))
    if keys is None:
        return None
    size = math.prod(key.width for key in keys)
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
            (step.kind, out, values)
            for out, (step, values) in zip(into, steps.values(), strict=True)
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
        order = np.argsort(reps)
        at, reps = at[order], reps[order]
    found = {name: values[at] for name, values in zip(steps, places, strict=True)}
    found[_ROWS] = rows[at]
    return {out: make(found) for out, make in outputs.items()}, reps


# Not the name of a step: the rows of each group
_ROWS = ("", "rows")

_Steps = dict[tuple[str, str], tuple[_Step, np.ndarray]]
_Outputs = dict[str, "Callable[[dict[tuple[str, str], np.ndarray]], np.ndarray]"]


def _steps(arrays: ArrayDict, specs: list[AggSpec]) -> tuple[_Steps, _Outputs] | None:
    """The steps for ``specs`` by column and what they find, and how each output is
    made of what was found; None for one without a step."""
    steps: _Steps = {}
    outputs: _Outputs = {}
    for out, col, func in specs:
        values = arrays[col]
        if not _is_plain(values):
            return None
        values = np.ascontiguousarray(values)
        floats = values.dtype.kind == "f"

        def counted(col: str = col, floats: bool = floats) -> tuple[str, str]:
            if not floats:
                return _ROWS
            steps[col, "count"] = _COUNT_FLOAT, np.ascontiguousarray(arrays[col])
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
            steps[col, func] = step, values
            outputs[out] = _taken((col, func), values.dtype)
        elif func == "sum":
            steps[col, "sum"] = (_SUM_FLOAT if floats else _SUM_INT), values
            unsigned = values.dtype.kind == "u"
            outputs[out] = _taken(
                (col, "sum"), np.dtype(np.uint64) if unsigned else None
            )
        elif func == "mean" and values.dtype != np.int64:
            steps[col, "sum"] = (_SUM_FLOAT if floats else _SUM_INT), values
            outputs[out] = _mean_of((col, "sum"), counted())
        else:
            return None
    return steps, outputs


def _is_plain(values: ArrayLike) -> bool:
    return isinstance(values, np.ndarray) and (
        values.dtype == np.float64
        or (values.dtype.kind in "iub" and values.dtype != np.uint64)
    )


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
        values = arrays[name]
        if not isinstance(values, np.ndarray):
            values = numbers_of_key(values)
        if values is None or not len(values):
            return None
        if values.dtype.kind in "mM":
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
        keys.append(_Key(values, low, width, unit))
    return keys
