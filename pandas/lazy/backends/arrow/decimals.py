"""
Arrow decimals as the numbers that eager pandas makes of ``Decimal`` objects.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from decimal import Decimal

# Whole numbers up to here are floats, and so are the powers of ten up to 10**22: one
# division of two such numbers is rounded once, as ``float(Decimal)`` is
_EXACT = 2**53
_EXACT_POWER = 22


def held_by(value: Decimal, kind: pa.DataType) -> bool:
    """Whether a decimal type holds a value with all its digits."""
    if not value.is_finite():
        return False
    # (not ``normalize``, which rounds to the 28 digits of the context)
    _, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    number = int("".join(map(str, digits)) or "0")
    while number and number % 10 == 0:
        number //= 10
        exponent += 1
    whole = len(str(number)) + exponent if number else 0
    return -exponent <= kind.scale and whole <= kind.precision - kind.scale


def decimals_as_floats(decimals: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """``float(value)`` of each decimal, NaN where one is missing.

    Arrow's own cast multiplies by a power of ten that is not a float, so its last
    bit can differ (838.31 becomes 838.3100000000001).
    """
    chunks = decimals.chunks if isinstance(decimals, pa.ChunkedArray) else [decimals]
    out = np.empty(len(decimals), dtype=np.float64)
    start = 0
    for chunk in chunks:
        part = out[start : start + len(chunk)]
        if not _divided(chunk, part):
            # digit by digit, as Python does (several times slower)
            read = pc.cast(pc.cast(chunk, pa.string()), pa.float64())
            part[:] = read.to_numpy(zero_copy_only=False)
        start += len(chunk)
    return out


def _divided(chunk: pa.Array, out: np.ndarray) -> bool:
    """Fill ``out`` with the floats of ``chunk`` if each is one division of floats."""
    kind = chunk.type
    if not pa.types.is_decimal128(kind) or sys.byteorder != "little":
        return False
    if abs(kind.scale) > _EXACT_POWER or len(chunk) == 0:
        return len(chunk) == 0
    words = np.frombuffer(chunk.buffers()[1], dtype=np.int64)
    words = words[2 * chunk.offset : 2 * (chunk.offset + len(chunk))]
    low, high = words[0::2], words[1::2]
    if chunk.null_count:
        # (what lies under a missing value is anything)
        known = chunk.is_valid().to_numpy(zero_copy_only=False)
        low, high = np.where(known, low, 0), np.where(known, high, 0)
    if kind.precision > 15 and not (
        np.array_equal(high, low >> 63) and int(np.abs(low).max()) <= _EXACT
    ):
        return False
    if kind.scale >= 0:
        np.divide(low, 10.0**kind.scale, out=out)
    else:
        np.multiply(low, 10.0**-kind.scale, out=out)
    if chunk.null_count:
        out[~known] = np.nan
    return True
