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

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas._typing import ArrayLike
    from pandas.lazy.backends.convert import PyArrowArray

# window function -> the value dtypes it takes here (numpy kinds)
_AGGREGATES = frozenset({"sum", "mean", "min", "max", "count"})
_CUMULATIVE = frozenset({"cum_sum", "cum_min", "cum_max"})
_SHIFTS = frozenset({"lag", "lead"})
WINDOW_FUNCTIONS = frozenset({"row_number", *_AGGREGATES, *_CUMULATIVE, *_SHIFTS})

# value dtypes the sum / mean / min / max / cumulative kernels take as they
# are (booleans are added up as int64, as eager does)
_VALUE_DTYPES = frozenset(np.dtype(t) for t in (np.int64, np.float64, np.bool_))


# The group-by's key coding (``_first_appearance_key_codes``,
# ``_combine_key_codes``) lives in physical/groupby.py, a layer above this
# one; that module hands it over when it loads. Without it every window
# runs in eager pandas.
if TYPE_CHECKING:
    KeyCoder = Callable[
        [np.ndarray | PyArrowArray, bool], tuple[np.ndarray, int] | None
    ]
    CodeCombiner = Callable[
        [list[np.ndarray], list[int], int], tuple[np.ndarray, int] | None
    ]


class _KeyCoding:
    first_appearance: KeyCoder | None = None
    combine: CodeCombiner | None = None


def register_key_coding(first_appearance: KeyCoder, combine: CodeCombiner) -> None:
    """Called by physical/groupby.py at import."""
    _KeyCoding.first_appearance = first_appearance
    _KeyCoding.combine = combine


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
        dense, n_groups = first_appearance_offset_codes(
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
            nan = np.isnan(key)
            has_nan = bool(nan.any())
            filled = np.where(nan, 0.0, key) if has_nan else key
            bits = (filled + 0.0).view(np.int64)  # one key for -0.0 and 0.0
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
    comp = np.zeros(n, dtype=np.int64)
    missing = None
    for codes, k in zip(code_list, n_list, strict=True):
        comp *= max(k, 1)
        comp += codes
        neg = codes < 0
        if neg.any():
            missing = neg if missing is None else missing | neg
    if missing is not None:
        comp[missing] = -1
    return _dense_if_sparse(comp, max(space, 1))


def grouped_window(
    function: str,
    values: np.ndarray | None,
    keys: list[np.ndarray | PyArrowArray],
    n: int = 1,
) -> ArrayLike | None:
    """``function`` of ``values`` within the partitions of ``keys``, as
    eager's ``groupby(keys, sort=False)`` window; None when not covered
    (the caller runs eager pandas). ``n`` is a lag / lead distance."""
    if function not in WINDOW_FUNCTIONS or not keys or len(keys[0]) == 0:
        return None
    if function != "row_number":
        if not isinstance(values, np.ndarray) or values.ndim != 1:
            return None
        if function == "count":
            if values.dtype.kind not in "iubfM":
                return None
        elif function in _SHIFTS:
            if values.dtype.kind not in "iubf":
                return None
        elif values.dtype not in _VALUE_DTYPES:
            return None
    coded = partition_codes(keys)
    if coded is None:
        return None
    labels, n_groups = coded
    missing = labels < 0
    has_missing = bool(missing.any())

    if function == "row_number":
        return _with_missing(_running_count(labels), missing, has_missing)
    assert values is not None
    if function == "count":
        return _count(values, labels, n_groups, missing, has_missing)
    if function in _SHIFTS:
        return _shift(values, labels, n_groups, n if function == "lag" else -n)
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
    from pandas._libs.lazy_groupby import window_extremes, window_sums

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
    window_running(labels.view(np.int64), kernel_values, result, n_groups, kind)
    if values.dtype == np.bool_ and function != "cum_sum":
        result = result.astype(np.bool_)
    return _with_missing(result, missing, has_missing)


def _shift(
    values: np.ndarray, labels: np.ndarray, n_groups: int, periods: int
) -> ArrayLike:
    """``values`` moved ``periods`` rows within each group (lag > 0, lead
    < 0), gaps missing, in the nullable type eager gives a lag / lead
    (``eval._convert_series_to_nullable``): the masked type of the column's
    own dtype when anything is missing (a NaN included), else the plain
    values."""
    import pandas as pd
    from pandas._libs.lazy_groupby import window_shift_values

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
