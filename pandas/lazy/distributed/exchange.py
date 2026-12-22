"""Which worker each row goes to, and putting the received rows together."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

from pandas.core.dtypes.dtypes import CategoricalDtype

from pandas.core.util.hashing import hash_array

import pandas as pd
from pandas.lazy.backends.convert import extract_array
from pandas.lazy.backends.spill import canonical_hash_input
from pandas.lazy.distributed.frames import together

if TYPE_CHECKING:
    from pandas import (
        DataFrame,
        Series,
    )

# how many rows of a partition decide where the ranges end
_SAMPLE = 1024
_WEIGHT = "__sample_weight__"


def in_order(frames: list[DataFrame], positions: tuple[str, ...]) -> DataFrame:
    """The rows of ``frames`` by their positions, or one frame after the
    other when they have none."""
    whole = together(frames)
    if not positions:
        return whole
    # stable, for the rows that share a position: they are on one worker
    order = np.lexsort([whole[name].to_numpy() for name in reversed(positions)])
    return whole.take(order).reset_index(drop=True)


def by_hash(
    frame: DataFrame, keys: tuple[str, ...], n: int
) -> tuple[list[DataFrame], np.ndarray]:
    """The rows for each of ``n`` workers, in their order, and the worker that
    each row of ``frame`` goes to. Keys that a join or a group-by takes as
    equal go to the same one, whatever their types."""
    combined = np.zeros(len(frame), dtype=np.uint64)
    for key in keys:
        values = canonical_hash_input(extract_array(frame[key]))
        if values is None:
            values = frame[key].astype(object).to_numpy()
        combined = combined * np.uint64(1_000_003) + hash_array(values)
    worker = (combined % np.uint64(n)).astype(np.min_scalar_type(n - 1))
    # stable, and linear in the number of rows for so small a type
    order = np.argsort(worker, kind="stable")
    ends = np.bincount(worker, minlength=n).cumsum()
    shares = np.split(order, ends[:-1])
    return [frame.take(share).reset_index(drop=True) for share in shares], worker


def before_hash(shares: list[DataFrame], worker: np.ndarray) -> DataFrame:
    """The frame that ``by_hash`` made ``shares`` and ``worker`` from."""
    order = np.argsort(worker, kind="stable")
    place = np.empty_like(order)
    place[order] = np.arange(len(order))
    return together(shares).take(place).reset_index(drop=True)


# -- ranges ------------------------------------------------------------------


def sample(frame: DataFrame, names: list[str]) -> DataFrame:
    """Some rows of ``names``, and how many rows each of them stands for."""
    n = min(len(frame), _SAMPLE)
    chosen = np.arange(n) * len(frame) // max(n, 1)
    rows = frame[names].take(chosen).reset_index(drop=True)
    return rows.assign(**{_WEIGHT: len(frame) / max(n, 1)})


def range_ends(samples: list[DataFrame], n: int) -> DataFrame:
    """The first row, in ascending order, of each range but the first, for
    ``n`` ranges of about equal length. Fewer when there are no rows."""
    names = [name for name in samples[0].columns if name != _WEIGHT]
    for name in names:
        _check_categories([rows[name] for rows in samples])
    rows = together(samples).dropna(subset=names).sort_values(names)
    if not len(rows):
        return rows[names]
    below = np.cumsum(rows[_WEIGHT].to_numpy())
    wanted = below[-1] * np.arange(1, n) / n
    at = np.minimum(np.searchsorted(below, wanted), len(rows) - 1)
    return rows[names].take(at).reset_index(drop=True)


def _check_categories(columns: list[Series]) -> None:
    categories = [
        column.dtype.categories
        for column in columns
        if len(column) and isinstance(column.dtype, CategoricalDtype)
    ]
    if not all(each.equals(categories[0]) for each in categories):
        raise NotImplementedError("partitions with different categories to sort by")


def by_range(
    frame: DataFrame, values: Series, descending: bool, ends: Series, n: int
) -> list[DataFrame]:
    """The rows for each of ``n`` workers, by the ``values`` that the first
    key of the sort has in them: the first rows of the sort go to the first
    one. Rows with equal keys share a worker, where the other keys of the sort
    order them, and missing keys go last."""
    if isinstance(values.dtype, CategoricalDtype):
        # in the order of the categories
        missing = (values.cat.codes == -1).to_numpy()
        values, ends = values.cat.codes, ends.cat.codes
    else:
        missing = values.isna().to_numpy()
    if isinstance(values.dtype, np.dtype) and values.dtype.kind in "biufmM":
        worker = np.searchsorted(ends.to_numpy(), values.to_numpy(), side="right")
    else:
        codes, uniques = pd.factorize(values)
        known = np.asarray(uniques, dtype=object)
        of_unique = np.searchsorted(ends.to_numpy(dtype=object), known, side="right")
        worker = np.append(of_unique, 0)[codes]
    if descending:
        worker = n - 1 - worker
    worker = np.where(missing, n - 1, worker)
    return [frame[worker == i] for i in range(n)]


def by_position(
    frame: DataFrame, positions: tuple[str, ...], ends: DataFrame, n: int
) -> list[DataFrame]:
    """The same for rows that are in the order of their ``positions``."""
    columns = [frame[name].to_numpy() for name in positions]
    cuts = [0]
    for end in ends[list(positions)].itertuples(index=False):
        low, high = 0, len(frame)
        for column, value in zip(columns, end, strict=True):
            within = column[low:high]
            high = low + int(np.searchsorted(within, value, side="right"))
            low += int(np.searchsorted(within, value, side="left"))
        cuts.append(low)
    cuts += [len(frame)] * (n + 1 - len(cuts))
    return [frame[a:b] for a, b in itertools.pairwise(cuts)]
