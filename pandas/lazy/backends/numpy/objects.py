"""
Numbers for the values of a column of Python objects.

The rows of a join, or of a file of dates, share few objects. They are told apart by
their addresses, and only one row of each object is hashed and compared.
"""

from __future__ import annotations

import numpy as np

from pandas._libs.lazy_rows import object_addresses

# Rows from which objects are told apart by their addresses, and those looked at first
REPEATED_MIN_ROWS = 200_000
_SAMPLE = 8192


def codes_of_objects(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The number of each row's object, by first appearance, and the objects. None
    unless many rows share few objects."""
    import pandas as pd

    n = len(arr)
    if arr.dtype != object or n < REPEATED_MIN_ROWS:
        return None
    addresses = object_addresses(arr)
    some = addresses[:: max(n // _SAMPLE, 1)]
    if len(np.unique(some)) * 2 > len(some):
        return None
    codes, distinct = pd.factorize(addresses)
    firsts = np.empty(len(distinct), dtype=np.int64)
    # (written from the last row to the first, so that this one stays)
    firsts[codes[::-1]] = np.arange(n - 1, -1, -1)
    return codes, arr[firsts]


def factorized(arr: np.ndarray, sort: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``pd.factorize``: int64 codes, -1 for a missing value, and the values."""
    import pandas as pd

    repeated = codes_of_objects(arr)
    codes, values = pd.factorize(arr if repeated is None else repeated[1], sort=sort)
    codes = codes.astype(np.int64, copy=False)
    if repeated is not None:
        codes = codes[repeated[0]]
    return codes, np.asarray(values)


def shared_codes(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Two columns as numbers in the order of the values, equal where these are, missing
    ones last. None where they have no order, or many objects."""
    import pandas as pd

    left, right = codes_of_objects(a), codes_of_objects(b)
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
    return of_left[parts[0][0]], of_right[parts[1][0]]
