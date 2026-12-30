"""Window functions over partitions (``expr.over(keys)``) on NumPy columns.

Eager pandas groups the frame for each window (``groupby(keys).transform``,
``cumcount``, ``shift``): most of its time is coding the keys
(``get_group_index``, ``compress_group_index``) and, for a row number, a
sort. Here the keys are coded once as the group-by codes them
(``physical.groupby._first_appearance_key_codes``; a float key of whole
numbers as ints) and one-pass kernels in row order run on the codes
(``lazy_groupby.window_*``): float sums add up with Kahan's compensation
as pandas' grouped kernels do, so values match eager's bit for bit.

Result types are eager's, value dependent as eager's are: a row whose key is
missing belongs to no group and gets a missing value, so an integer or
boolean result becomes float64 when such a row exists. Anything outside the
covered shapes returns None and runs in eager pandas.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy import threads
from pandas.lazy.backends.arrow.chunks import take_numbers
from pandas.lazy.backends.arrow.gaps import (
    filled,
    floats_with_nan,
    present,
)
from pandas.lazy.backends.ledger import (
    copied_to_numpy,
)
from pandas.lazy.backends.numpy.slices import (
    any_missing,
    by_slices,
    mixed_radix,
)
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.threads import (
    in_parts,
    on_engine_thread,
    on_threads,
    threads_for,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from pandas._typing import ArrayLike

    from pandas.lazy.backends.convert import PyArrowArray

# window function -> the value dtypes it takes here (numpy kinds)
_AGGREGATES = frozenset({"sum", "mean", "min", "max", "count"})
_CUMULATIVE = frozenset({"cum_sum", "cum_min", "cum_max"})
_SHIFTS = frozenset({"lag", "lead"})
# rolling statistics within a group (eager: groupby(keys).rolling(...))
_ROLLING = frozenset(
    {
        *("rolling_sum", "rolling_mean", "rolling_min", "rolling_max"),
        *("rolling_std", "rolling_var", "rolling_count", "rolling_median"),
    }
)
_FILLS = frozenset({"ffill", "bfill"})
# summaries of a partition broadcast to its rows: the group-by's own
# aggregate (``register_partition_aggregate``), as are the aggregates above
# of a column the kernels here do not take (Arrow, masked)
_SUMMARIES = frozenset(
    {"std", "var", "median", "quantile", "n_unique", "first", "last"}
)
WINDOW_FUNCTIONS = frozenset(
    {
        "row_number",
        *_AGGREGATES,
        *_SUMMARIES,
        *_CUMULATIVE,
        *_SHIFTS,
        *_ROLLING,
        *_FILLS,
    }
)

# value dtypes the sum / mean / min / max / cumulative kernels take as they
# are (booleans are added up as int64, as eager does)
_VALUE_DTYPES = frozenset(np.dtype(t) for t in (np.int64, np.float64, np.bool_))


# The group-by's key coding (``_first_appearance_key_codes``,
# ``_combine_key_codes``) lives in physical/groupby/keys.py, a layer above this
# one; that module hands it over when it loads. Without it every window
# runs in eager pandas.
if TYPE_CHECKING:
    KeyCoder = Callable[
        [np.ndarray | PyArrowArray, bool], tuple[np.ndarray, int] | None
    ]
    CodeCombiner = Callable[
        [list[np.ndarray], list[int], int], tuple[np.ndarray, int] | None
    ]
    TupleCoder = Callable[
        [list[np.ndarray | PyArrowArray], int], tuple[np.ndarray, int] | None
    ]
    PartitionAggregate = Callable[
        [
            str,
            ArrayLike | PyArrowArray,
            list[np.ndarray | PyArrowArray],
            Mapping[str, object],
        ],
        ArrayLike | PyArrowArray | None,
    ]


class _KeyCoding:
    first_appearance: KeyCoder | None = None
    combine: CodeCombiner | None = None
    whole_tuple: TupleCoder | None = None
    aggregate: PartitionAggregate | None = None


def register_key_coding(
    first_appearance: KeyCoder, combine: CodeCombiner, whole_tuple: TupleCoder
) -> None:
    """Called by physical/groupby/keys.py at import."""
    _KeyCoding.first_appearance = first_appearance
    _KeyCoding.combine = combine
    _KeyCoding.whole_tuple = whole_tuple


def register_partition_aggregate(aggregate: PartitionAggregate) -> None:
    """Called by physical/groupby/coded.py at import: ``aggregate(function,
    values, keys, options)`` is each partition's aggregate at each of its
    rows (missing where a key is missing), None where the group-by has no
    kernel for it."""
    _KeyCoding.aggregate = aggregate


def partition_codes(
    keys: list[np.ndarray | PyArrowArray],
) -> tuple[np.ndarray, int] | None:
    """Group ids of the key tuple (any numbering; -1 for a row with a
    missing key) and the size of the id space; None for a key type the
    group-by's coding does not take. -0.0 and 0.0 are one key."""
    combine = _KeyCoding.combine
    if not keys or combine is None:
        return None
    n = len(keys[0])
    if _KeyCoding.whole_tuple is not None:
        hashed = _KeyCoding.whole_tuple(keys, n)
        if hashed is not None:
            return hashed
    code_list, n_list = [], []
    for key in keys:
        found = _key_codes(key)
        if found is None:
            return None
        code_list.append(found[0])
        n_list.append(found[1])
    if len(code_list) > 1:
        composite = _composite_codes(code_list, n_list, n)
        if composite is not None:
            return composite
    if len(code_list) == 1:
        return _dense_if_sparse(code_list[0], max(int(n_list[0]), 1))
    combined = combine(code_list, n_list, n)
    if combined is None:
        return None
    codes, space = combined
    return _dense_if_sparse(codes, max(int(space), 1))


# A code space above this is renumbered densely first: the window kernels
# keep a slot a code, and a table past the caches costs a miss a row
# (row_number over two keys with 5M possible pairs: 39 -> 5 ms after a
# 15 ms renumbering).
_DENSE_SPACE = 1 << 18


def _dense_if_sparse(codes: np.ndarray, space: int) -> tuple[np.ndarray, int]:
    """``codes`` (-1 missing) as intp, renumbered to the groups present
    when their space is large."""
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    if space > _DENSE_SPACE and space < 2**31 - 2:
        from pandas._libs.lazy_groupby import first_appearance_offset_codes

        missing = codes < 0
        has_missing = bool(missing.any())
        dense, n_groups, _ = first_appearance_offset_codes(
            codes, -1 if has_missing else 0, space + 1
        )
        if has_missing:
            dense[missing] = -1
        return dense.view(np.intp), max(int(n_groups), 1)
    return codes.view(np.intp), space


def _key_codes(key: np.ndarray | PyArrowArray) -> tuple[np.ndarray, int] | None:
    """One key's codes (any numbering, -1 for a missing key) and their
    space. A float key is coded by its bits (after -0.0 becomes 0.0), so it
    takes the int key paths, not a float hash table."""
    code_key = _KeyCoding.first_appearance
    if code_key is None:
        return None
    if isinstance(key, np.ndarray):
        if key.dtype.kind not in "iubfM":
            return None
        if key.dtype == np.float64:
            from pandas._libs.lazy_groupby import whole_float_key_codes

            n = len(key)
            whole = whole_float_key_codes(
                np.ascontiguousarray(key), max(4 * n, 1 << 16)
            )
            if whole is not None:
                # whole numbers (an int column that had a missing value)
                return whole
            nan = by_slices(n, bool, lambda lo, hi: np.isnan(key[lo:hi]))
            has_nan = bool(nan.any())

            # (one key for -0.0 and 0.0)
            def filled(lo: int, hi: int) -> np.ndarray:
                return np.where(nan[lo:hi], 0.0, key[lo:hi]) + 0.0

            bits = by_slices(n, np.float64, filled).view(np.int64)
            found = code_key(bits, False)
            if found is None:
                return None
            codes, space = found
            if has_nan:
                codes = np.where(nan, -1, codes)
            return codes, space
        if key.dtype.kind == "f":
            key = key + 0.0
    return code_key(key, False)


def _composite_codes(
    code_list: list[np.ndarray], n_list: list[int], n: int
) -> tuple[np.ndarray, int] | None:
    """Several keys' codes as one mixed-radix code when the product of
    their spaces stays small (at most a few times the rows): no hashing
    and no renumbering, as windows need no particular numbering."""
    space = 1
    for k in n_list:
        space *= max(k, 1)
    if space > max(4 * n, 1 << 16):
        return None
    sizes = [max(k, 1) for k in n_list]
    comp, _ = mixed_radix(list(zip(code_list, sizes, strict=True)), n)
    return _dense_if_sparse(comp, max(space, 1))


def _kernels_take(function: str, values: object) -> bool:
    """Whether the aggregate kernels here take ``values`` (a sum / mean /
    min / max / count)."""
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        return False
    if function == "count":
        return values.dtype.kind in "iubfM"
    return values.dtype in _VALUE_DTYPES


def grouped_window(
    function: str,
    values: ArrayLike | PyArrowArray | None,
    keys: list[np.ndarray | PyArrowArray],
    n: int = 1,
    options: Mapping[str, object] | None = None,
) -> ArrayLike | None:
    """``function`` of ``values`` within the partitions of ``keys``, as
    eager's ``groupby(keys, sort=False)`` window; None when not covered
    (the caller runs eager pandas). ``n`` is a lag / lead distance;
    ``options`` a rolling statistic's ``window`` / ``min_periods`` /
    ``ddof`` and a fill's ``limit``."""
    if function not in WINDOW_FUNCTIONS or not keys or len(keys[0]) == 0:
        return None
    if function in _SUMMARIES or (
        function in _AGGREGATES and not _kernels_take(function, values)
    ):
        aggregate = _KeyCoding.aggregate
        if aggregate is None or values is None:
            return None
        return aggregate(function, values, keys, options or {})
    if is_arrow(values):
        if function in _FILLS:
            return _arrow_fill(function, values, keys, options or {})
        if function not in _CUMULATIVE and function not in _SHIFTS:
            return None
        return _arrow_window(function, values, keys, n)
    if function != "row_number":
        if not isinstance(values, np.ndarray) or values.ndim != 1:
            return None
        if function in _ROLLING:
            if values.dtype.kind not in "iubf":
                return None  # (eager raises for datetimes)
        elif function in _FILLS:
            if values.dtype.kind not in "iubfmM":
                return None
        elif function == "count":
            if values.dtype.kind not in "iubfM":
                return None
        elif function in _SHIFTS:
            if values.dtype.kind not in "iubfmM":
                return None
        elif values.dtype not in _VALUE_DTYPES:
            return None
    coded = partition_codes(keys)
    if coded is None:
        return None
    labels, n_groups = coded
    missing = by_slices(len(labels), bool, lambda lo, hi: labels[lo:hi] < 0)
    has_missing = any_missing(labels)

    if function == "row_number":
        return _with_missing(_running_count(labels), missing, has_missing)
    assert isinstance(values, np.ndarray)
    if function == "count":
        return _count(values, labels, n_groups, missing, has_missing)
    if function in _SHIFTS:
        return _shift(values, labels, n_groups, n if function == "lag" else -n)
    if function in _ROLLING:
        return _rolling(function, values, labels, n_groups, options or {})
    if function in _FILLS:
        filled = _fill(function, values, labels, n_groups, options or {})
        return None if filled is None else _with_missing(filled, missing, has_missing)
    if values.dtype == np.bool_ and has_missing and function in ("min", "max"):
        return None  # eager: object
    if function in _AGGREGATES:
        return _aggregate(function, values, labels, n_groups, missing, has_missing)
    return _cumulative(function, values, labels, n_groups, missing, has_missing)


def _with_missing(
    result: np.ndarray, missing: np.ndarray, has_missing: bool
) -> np.ndarray:
    """``result`` with NaN at the rows whose key is missing (float64 for an
    integer or boolean result, as eager reindexes its groups)."""
    if not has_missing:
        return result
    if result.dtype.kind in "mM":
        result = result.copy()
        result[missing] = np.array("NaT", dtype=result.dtype)
        return result
    if result.dtype.kind != "f":
        result = result.astype(np.float64)
    result[missing] = np.nan
    return result


def _running_count(labels: np.ndarray) -> np.ndarray:
    """1, 2, 3, ... within each group in row order (eager's
    ``cumcount() + 1``), without a sort."""
    from pandas._libs.lazy_groupby import running_group_count

    out = np.empty(len(labels), dtype=np.int64)
    running_group_count(labels.view(np.int64), out)
    return out


def _count(
    values: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    missing: np.ndarray,
    has_missing: bool,
) -> np.ndarray:
    """Each row's group's count of values that are not missing."""
    if values.dtype.kind == "f":
        present = ~np.isnan(values)
    elif values.dtype.kind == "M":
        present = ~np.isnat(values)
    else:
        present = None
    if present is None and not has_missing:
        counts = np.bincount(labels, minlength=n_groups)
    else:
        use = ~missing if present is None else present & ~missing
        counts = np.bincount(labels[use], minlength=n_groups)
    out = counts[np.where(missing, 0, labels)].astype(np.int64, copy=False)
    return _with_missing(out, missing, has_missing)


def _as_kernel_values(values: np.ndarray) -> np.ndarray:
    """int64 or float64 values for the kernels (booleans as int64: eager
    adds them up as numbers)."""
    if values.dtype.kind == "f":
        return np.ascontiguousarray(values, dtype=np.float64)
    return np.ascontiguousarray(values, dtype=np.int64)


def _broadcast(
    totals: np.ndarray, labels: np.ndarray, missing: np.ndarray, has_missing: bool
) -> np.ndarray:
    """Each row's group's total (NaN where the key is missing)."""
    if not has_missing:
        return totals[labels]
    return _with_missing(totals[np.where(missing, 0, labels)], missing, True)


def _aggregate(
    function: str,
    values: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    missing: np.ndarray,
    has_missing: bool,
) -> np.ndarray | None:
    """A per-group sum / mean / min / max broadcast to every row."""
    from pandas._libs.lazy_groupby import (
        window_extremes,
        window_sums,
    )

    n = len(values)
    codes = labels.view(np.int64)
    counts = np.zeros(n_groups, dtype=np.int64)
    if function in ("sum", "mean"):
        kernel_values = (
            np.ascontiguousarray(values, dtype=np.float64)
            if function == "mean"
            else _as_kernel_values(values)
        )
        if kernel_values.dtype == np.int64 and n:
            vmax = max(abs(int(kernel_values.min())), abs(int(kernel_values.max())))
            if vmax and vmax * n >= 2**63:
                return None  # eager's overflow handling (objects)
        sums = np.zeros(n_groups, dtype=kernel_values.dtype)
        window_sums(codes, kernel_values, sums, counts, function == "mean")
        if function == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                totals = sums / counts
        else:
            totals = sums
    else:
        kernel_values = _as_kernel_values(values)
        want_max = function == "max"
        if kernel_values.dtype == np.float64:
            totals = np.full(n_groups, -np.inf if want_max else np.inf)
        else:
            info = np.iinfo(np.int64)
            totals = np.full(n_groups, info.min if want_max else info.max)
        window_extremes(codes, kernel_values, totals, counts, want_max)
        if kernel_values.dtype == np.float64:
            totals[counts == 0] = np.nan
        totals = totals.astype(values.dtype, copy=False)
    return _broadcast(totals, labels, missing, has_missing)


def _cumulative(
    function: str,
    values: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    missing: np.ndarray,
    has_missing: bool,
) -> np.ndarray:
    """A running sum / min / max within each group in row order."""
    from pandas._libs.lazy_groupby import window_running

    kernel_values = _as_kernel_values(values)
    result = np.empty(len(values), dtype=kernel_values.dtype)
    kind = {"cum_sum": 0, "cum_min": 1, "cum_max": 2}[function]
    codes = labels.view(np.int64)

    def run(lo: int, hi: int) -> None:
        window_running(
            codes[lo:hi], kernel_values[lo:hi], result[lo:hi], n_groups, kind
        )

    _by_whole_groups(labels, n_groups, run)
    if values.dtype == np.bool_ and function != "cum_sum":
        result = result.astype(np.bool_)
    return _with_missing(result, missing, has_missing)


def _by_whole_groups[T](
    labels: np.ndarray, n_groups: int, run: Callable[[int, int], T]
) -> list[T]:
    """``run(lo, hi)`` for parts of the rows that share no group, on several threads:
    one part unless each group's rows follow one another, as after a sort."""
    n = len(labels)
    n_parts = 1 if on_engine_thread() else threads_for(n, threads.SLICED_MIN_ROWS)
    head = labels[:_RUNS_SAMPLE]
    if (
        n_parts < 2
        or n_groups * n_parts > n
        or np.count_nonzero(head[1:] != head[:-1]) * _LEAST_ROWS_OF_RUN > len(head)
    ):
        return [run(0, n)]

    def changes(lo: int, hi: int) -> np.ndarray:
        lo = max(lo, 1)
        return np.flatnonzero(labels[lo:hi] != labels[lo - 1 : hi - 1]) + lo

    starts = np.concatenate([[0], *in_parts(n, changes, threads.SLICED_MIN_ROWS)])
    of_runs = labels[starts]
    if np.bincount(of_runs + 1, minlength=2)[1:].max() > 1:
        return [run(0, n)]
    wanted = np.linspace(0, n, n_parts + 1)[1:-1]
    cuts = starts[np.searchsorted(starts, wanted, side="right") - 1]
    ends = np.unique([0, *cuts.tolist(), n]).tolist()
    return on_threads(lambda span: run(*span), itertools.pairwise(ends))


# Rows looked at to tell whether those of a group follow one another, and how many a
# group must have there on average
_RUNS_SAMPLE = 4096
_LEAST_ROWS_OF_RUN = 4


def _shift(
    values: np.ndarray, labels: np.ndarray, n_groups: int, periods: int
) -> ArrayLike:
    """``values`` moved ``periods`` rows within each group (lag > 0, lead
    < 0), gaps missing, in the nullable type eager gives a lag / lead
    (``eval._convert_series_to_nullable``): the masked type of the column's
    own dtype when anything is missing (a NaN included), else the plain
    values."""
    from pandas._libs.lazy_groupby import window_shift_values

    import pandas as pd

    if values.dtype.kind in "mM":
        # the ticks moved, a gap (or a NaT moved) NaT, as eager's shift
        ticks = np.ascontiguousarray(values).view(np.int64)
        moved = np.empty(len(ticks), dtype=np.int64)
        gap = np.empty(len(ticks), dtype=np.uint8)
        window_shift_values(labels.view(np.int64), ticks, n_groups, periods, moved, gap)
        moved[gap.view(np.bool_)] = np.iinfo(np.int64).min
        return moved.view(values.dtype)
    kernel_values = np.ascontiguousarray(
        values.view(np.uint8) if values.dtype == np.bool_ else values
    )
    data = np.empty(len(values), dtype=kernel_values.dtype)
    gap = np.empty(len(values), dtype=np.uint8)
    window_shift_values(
        labels.view(np.int64), kernel_values, n_groups, periods, data, gap
    )
    if values.dtype == np.bool_:
        data = data.view(np.bool_)
    mask = gap.view(np.bool_)
    if not mask.any():
        return data
    if values.dtype == np.bool_:
        return pd.arrays.BooleanArray(data, mask)
    if values.dtype.kind == "f":
        return pd.arrays.FloatingArray(data, mask)
    return pd.arrays.IntegerArray(data, mask)


def _arrow_window(
    function: str,
    values: pa.Array | pa.ChunkedArray,
    keys: list[np.ndarray | PyArrowArray],
    n: int,
) -> PyArrowArray | None:
    """A running sum / min / max or a lag / lead of an Arrow (or masked)
    64-bit integer, float64, timestamp or duration column within each
    partition, on its values in NumPy, back in its own Arrow type: a
    missing value is skipped by a running statistic and stays missing,
    as eager's; a row whose key is missing is missing. None for any other
    type (a float column holding NaN included: eager keeps NaN apart from
    a missing value)."""
    t = values.type
    timed = pa.types.is_timestamp(t) or pa.types.is_duration(t)
    if function in _CUMULATIVE and timed:
        return None
    if not (
        timed
        or (pa.types.is_signed_integer(t) and t.bit_width == 64)
        or pa.types.is_float64(t)
    ):
        return None
    coded = partition_codes(keys)
    if coded is None:
        return None
    labels, n_groups = coded
    codes = labels.view(np.int64)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    absent = (
        copied_to_numpy(values.is_null(), "mask")
        if values.null_count
        else np.zeros(len(values), dtype=bool)
    )
    storage = values.cast(pa.int64()) if timed else values
    if pa.types.is_float64(t):
        data = floats_with_nan(storage)
        if int(np.isnan(data).sum()) != values.null_count:
            return None
    else:
        filler: int = 0
        if function == "cum_min":
            filler = np.iinfo(t.to_pandas_dtype()).max
        elif function == "cum_max":
            filler = np.iinfo(t.to_pandas_dtype()).min
        data = floats_with_nan(
            storage if not storage.null_count else filled(storage, filler)
        )
    data = np.ascontiguousarray(data)
    out = np.empty(len(data), dtype=data.dtype)
    if function in _SHIFTS:
        from pandas._libs.lazy_groupby import window_shift_values

        gap = np.empty(len(data), dtype=np.uint8)
        periods = n if function == "lag" else -n
        window_shift_values(codes, data, n_groups, periods, out, gap)
        moved = np.empty(len(data), dtype=np.uint8)
        window_shift_values(
            codes, absent.view(np.uint8), n_groups, periods, moved, np.empty_like(gap)
        )
        absent = gap.view(np.bool_) | moved.view(np.bool_)
    else:
        from pandas._libs.lazy_groupby import window_running

        kind = {"cum_sum": 0, "cum_min": 1, "cum_max": 2}[function]
        window_running(codes, data, out, n_groups, kind)
        absent = absent | (labels < 0)
    if pa.types.is_float64(t):
        out[absent] = 0.0
        if np.isnan(out).any():
            # a running sum of inf and -inf: eager makes it missing for an
            # Arrow column and keeps NaN for a masked one
            return None
    result = present(out, ~absent)
    return result.cast(t) if timed else result


def _group_order(
    labels: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows that have a group, group after group and in row order
    within each (``order``), whether each of them starts its group
    (``first``), and its position from the start of its group's run
    (``since``: the run's first row has 0)."""
    from pandas._libs.algos import groupsort_indexer

    # a counting sort (eager's own): rows with no group come first
    order, counts = groupsort_indexer(labels.astype(np.intp, copy=False), n_groups)
    order = order[int(counts[0]) :]
    ordered = labels[order]
    first = np.empty(len(order), dtype=bool)
    if len(order):
        first[0] = True
        np.not_equal(ordered[1:], ordered[:-1], out=first[1:])
    positions = np.arange(len(order), dtype=np.int64)
    starts = np.maximum.accumulate(np.where(first, positions, 0))
    return order, first, positions - starts


def _rolling(
    function: str,
    values: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    options: Mapping[str, object],
) -> np.ndarray | None:
    """A rolling statistic within each group: pandas' own window kernels
    (``pandas._libs.window.aggregations``) over the rows group after group,
    with each window cut at its group's start, so their state restarts at
    every group, as eager's ``groupby(keys).rolling(window)`` (one call,
    ``GroupbyIndexer``): the same floats. float64; missing for a row whose
    key is missing. None for a window or ``min_periods`` eager refuses."""
    from pandas._libs.window import aggregations as wa

    window = options.get("window")
    min_periods = options.get("min_periods")
    ddof = options.get("ddof", 1)
    if not isinstance(window, int) or isinstance(window, bool) or window < 0:
        return None
    if min_periods is None:
        min_periods = window
    if (
        not isinstance(min_periods, int)
        or isinstance(min_periods, bool)
        or not 0 <= min_periods <= window
        or not isinstance(ddof, int)
    ):
        return None
    order, _, since = _group_order(labels, n_groups)
    picked = values[order]
    if function == "rolling_count":
        x = ~np.isnan(picked) if picked.dtype.kind == "f" else np.ones(len(picked))
        x = x.astype(np.float64)
    else:
        x = picked.astype(np.float64)  # (a new array: written below)
        x[np.isinf(x)] = np.nan  # as eager's _prep_values
    positions = np.arange(len(order), dtype=np.int64)
    end = positions + 1
    start = np.maximum(positions - since, end - window)
    if function == "rolling_std":
        variance = wa.roll_var(x, start, end, min_periods, ddof=ddof)
        with np.errstate(invalid="ignore"):
            rolled = np.sqrt(variance)
        rolled[variance < 0] = 0.0  # as eager's zsqrt
    elif function == "rolling_var":
        rolled = wa.roll_var(x, start, end, min_periods, ddof=ddof)
    else:
        kernel = {
            "rolling_sum": wa.roll_sum,
            "rolling_count": wa.roll_sum,
            "rolling_mean": wa.roll_mean,
            "rolling_min": wa.roll_min,
            "rolling_max": wa.roll_max,
            "rolling_median": wa.roll_median_c,
        }[function]
        rolled = kernel(x, start, end, min_periods)
    out = np.full(len(labels), np.nan)
    out[order] = rolled
    return out


def _fill(
    function: str,
    values: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    options: Mapping[str, object],
) -> np.ndarray | None:
    """ffill / bfill within each group. The column's own dtype; a row
    whose key is missing is left as it is (the caller makes it missing)."""
    kind = values.dtype.kind
    if kind not in "fmM":
        return values  # nothing is missing
    out = np.empty_like(values)

    def fill(lo: int, hi: int) -> bool:
        own = values[lo:hi]
        missing = np.isnat(own) if kind in "mM" else np.isnan(own)
        source = _rows_to_fill_from(function, missing, labels[lo:hi], n_groups, options)
        if source is None:
            return False
        rows = np.flatnonzero(missing)
        rows = rows[source[rows] >= 0]
        out[lo:hi] = own
        out[lo:hi][rows] = own[source[rows]]
        return True

    return out if all(_by_whole_groups(labels, n_groups, fill)) else None


def _arrow_fill(
    function: str,
    values: PyArrowArray,
    keys: list[np.ndarray | PyArrowArray],
    options: Mapping[str, object],
) -> PyArrowArray | None:
    """``_fill`` of an Arrow (or masked) column, missing where a key is."""
    if pa.types.is_dictionary(values.type) or (
        pa.types.is_floating(values.type) and pc.any(pc.is_nan(values)).as_py()
    ):
        return None  # (eager keeps NaN apart from a missing value)
    coded = partition_codes(keys)
    if coded is None:
        return None
    labels, n_groups = coded
    if not values.null_count and not (labels < 0).any():
        return values
    missing = copied_to_numpy(values.is_null(), "mask")
    source = _rows_to_fill_from(function, missing, labels, n_groups, options)
    if source is None:
        return None
    rows = np.where(missing, source, np.arange(len(values)))
    rows[labels < 0] = -1
    pieces = pa.chunked_array([values]) if isinstance(values, pa.Array) else values
    taken = take_numbers(pieces, rows.astype(np.int64, copy=False))
    return values.take(pa.array(rows, mask=rows < 0)) if taken is None else taken


def _rows_to_fill_from(
    function: str,
    missing: np.ndarray,
    labels: np.ndarray,
    n_groups: int,
    options: Mapping[str, object],
) -> np.ndarray | None:
    """For a missing row that of the value that fills it, at most ``limit`` rows away,
    -1 if there is none: eager's own kernel (``group_fillna_indexer``, one pass in row
    order, no sort). None for a ``limit`` that it does not take."""
    from pandas._libs.groupby import group_fillna_indexer

    limit = options.get("limit")
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit < 0
    ):
        return None
    source = np.empty(len(missing), dtype=np.intp)
    group_fillna_indexer(
        source,
        labels.astype(np.intp, copy=False),
        missing.view(np.uint8),
        -1 if limit is None else limit,
        function == "ffill",
        n_groups,
    )
    return source
