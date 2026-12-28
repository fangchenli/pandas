"""
Numbers for the values of a column of Python objects.

The rows of a join, or of a file of dates, share few objects. They are told apart by
their addresses, and only one row of each object is hashed and compared.
"""

from __future__ import annotations

import numpy as np

from pandas._libs.lazy_rows import object_addresses

from pandas.lazy.backends.numpy.slices import taken
from pandas.lazy.threads import (
    in_parts,
    on_threads,
)

# Rows from which objects are told apart by their addresses, and those looked at first
REPEATED_MIN_ROWS = 200_000
_SAMPLE = 8192
# The same for the keys of a join, which eager pandas compares as Python objects
_SHARED_MIN_ROWS = 10_000


def codes_of_objects(
    arr: np.ndarray, min_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """The number of each row's object, by first appearance, and the objects. None
    unless many rows share few objects."""
    import pandas as pd

    n = len(arr)
    least = REPEATED_MIN_ROWS if min_rows is None else min_rows
    if arr.dtype != object or n < least:
        return None
    addresses = object_addresses(arr)
    some = addresses[:: max(n // _SAMPLE, 1)]
    if len(np.unique(some)) * 2 > len(some):
        return None

    codes = np.empty(n, dtype=np.int64)

    def number(lo: int, hi: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        codes[lo:hi], distinct = pd.factorize(addresses[lo:hi])
        rows = np.empty(len(distinct), dtype=np.int64)
        # (written from the last row to the first, so that this one stays)
        rows[codes[lo:hi][::-1]] = np.arange(hi - 1, lo - 1, -1)
        return lo, hi, np.asarray(distinct), rows

    parts = in_parts(n, number, REPEATED_MIN_ROWS)
    firsts = np.concatenate([rows for *_, rows in parts])
    if len(parts) > 1:
        # the objects of the parts one after another, numbered once more
        of_parts, distinct = pd.factorize(np.concatenate([d for _, _, d, _ in parts]))
        ends = np.cumsum([len(d) for _, _, d, _ in parts])

        def renumber(part: tuple[tuple[int, int, np.ndarray, np.ndarray], int]) -> None:
            (lo, hi, own, _), end = part
            codes[lo:hi] = of_parts[end - len(own) : end][codes[lo:hi]]

        on_threads(renumber, zip(parts, ends.tolist(), strict=True))
        rows = np.empty(len(distinct), dtype=np.int64)
        rows[of_parts[::-1]] = firsts[::-1]
        firsts = rows
    return codes, arr[firsts]


def factorized(arr: np.ndarray, sort: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``pd.factorize``: int64 codes, -1 for a missing value, and the values."""
    import pandas as pd

    repeated = codes_of_objects(arr)
    codes, values = pd.factorize(arr if repeated is None else repeated[1], sort=sort)
    codes = codes.astype(np.int64, copy=False)
    if repeated is not None:
        codes = taken(codes, repeated[0])
    return codes, np.asarray(values)


def shared_codes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Two columns as numbers in the order of the values, equal where these are, missing
    ones last. None where they have no order, or many objects."""
    import pandas as pd

    left, right = (codes_of_objects(arr, _SHARED_MIN_ROWS) for arr in (a, b))
    if left is None and right is None:
        return None
    parts = [
        factorized(arr) if found is None else found
        for arr, found in ((a, left), (b, right))
    ]
    try:
        codes, values = pd.factorize(
            np.concatenate([np.asarray(objects) for _, objects in parts]), sort=True
        )
    except TypeError:
        return None
    # (one more for the rows that ``factorized`` found missing)
    codes = np.append(np.where(codes < 0, len(values), codes), len(values))
    cut = len(parts[0][1])
    of_left, of_right = np.append(codes[:cut], len(values)), codes[cut:]
    return taken(of_left, parts[0][0]), taken(of_right, parts[1][0])
