"""``DataFrame.corr`` and ``cov``, by products of matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )

_ROWS_AT_A_TIME = 1 << 15


def correlations(
    columns: Sequence[np.ndarray], covariances: bool = False
) -> np.ndarray:
    """What eager gives for columns of numbers; a pair of them has the rows that miss
    neither.

    Products of matrices, a stretch of rows at a time, where eager goes over the rows
    of each two columns.
    """
    n = len(columns[0])
    if n == 0:
        raise Unsupported("no rows")
    with np.errstate(all="ignore"):
        # taken from the values first, so that the sums lose few digits
        some = [np.nanmean(values[:: n // 10_000 + 1]) for values in columns]
        near = np.nan_to_num(np.array(some))

        def of_rows(at: int) -> tuple[np.ndarray, ...]:
            rows = slice(at, at + _ROWS_AT_A_TIME)
            values = np.empty((len(columns), min(_ROWS_AT_A_TIME, n - at)))
            for out, column, about in zip(values, columns, near, strict=True):
                out[:] = column[rows]
                out -= about
            return (
                np.fmin.reduce(values, axis=1),
                np.fmax.reduce(values, axis=1),
                *_products(values),
            )

        parts = zip(*on_threads(of_rows, range(0, n, _ROWS_AT_A_TIME)), strict=True)
        low, high = np.fmin.reduce(next(parts)), np.fmax.reduce(next(parts))
        rows, sums, squares, products = (np.sum(part, axis=0) for part in parts)
        one_value = low == high
        around = products - sums * sums.T / rows
        around[one_value] = around[:, one_value] = 0.0
        size = squares - sums * sums / rows
        size[one_value] = 0.0
        # infinite values, squares too small or large for a float, or values so close
        # that the rounding of a sum matters
        largest = (np.maximum(np.abs(low), np.abs(high)) + np.abs(near))[:, None]
        exact = (size > 1e-200) & (size > 1e-6 * squares)
        exact &= size > rows * (1e-6 * largest) ** 2
        exact |= (rows <= 1) | one_value[:, None]
        if not (np.isfinite(products).all() and exact.all()):
            raise Unsupported("values that are infinite, or very small, large or close")
        if covariances:
            return np.where(rows > 1, around / (rows - 1), np.nan)
        return np.clip(around / np.sqrt(size) / np.sqrt(size.T), -1.0, 1.0)


def _products(values: np.ndarray) -> tuple[np.ndarray, ...]:
    """For each two columns (rows of ``values``), of the places that miss neither: how
    many there are, the sums of the first and of its squares, and of the products."""
    sums = values.sum(axis=1)
    if not np.isnan(sums).any():
        shape = (len(values),) * 2
        return (
            np.full(shape, float(values.shape[1])),
            np.broadcast_to(sums[:, None], shape),
            np.broadcast_to(np.einsum("ij,ij->i", values, values)[:, None], shape),
            values @ values.T,
        )
    has_value = ~np.isnan(values)
    filled = np.where(has_value, values, 0.0)
    one = has_value.astype(np.float64)
    return one @ one.T, filled @ one.T, (filled * filled) @ one.T, filled @ filled.T


def on_threads[T](func: Callable[[int], T], items: Iterable[int]) -> list[T]:
    """``func`` of each item, several at a time."""
    if on_engine_thread() or thread_count() < 2:
        return list(map(func, items))
    return list(elementwise_pool().map(func, items))
