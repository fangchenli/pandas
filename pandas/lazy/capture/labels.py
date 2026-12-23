"""Column labels and choices of columns, made often enough to matter.

A small query takes about a millisecond, and a capture makes many small frames
around it: an ``Index`` of a few names takes 25 us, a choice of columns by way of
Series 180 us.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from pandas import (
    DataFrame,
    Index,
)
from pandas.core.internals.managers import BlockManager

if TYPE_CHECKING:
    from collections.abc import (
        Hashable,
        Iterable,
        Sequence,
    )

    from pandas._typing import DtypeObj

    from pandas import Series


@functools.lru_cache(maxsize=1024)
def _index_of_text(labels: tuple[str, ...]) -> Index:
    return Index(list(labels))


def index_of(labels: Iterable[Hashable], name: Hashable = None) -> Index:
    """``Index(list(labels), name=name)``."""
    given = tuple(labels)
    # (as keys of the cache, 1 and True would be the same)
    if not given or not all(type(label) is str for label in given):
        return Index(list(given), name=name)
    index = _index_of_text(given).view()  # an object of its own, to name
    if name is not None:
        index.name = name
    return index


def select(
    df: DataFrame, names: Iterable[str], labels: Iterable[Hashable] | None = None
) -> DataFrame:
    """The columns ``names`` of ``df``, called ``labels`` if given.

    Not ``df[names]``, which copies the values.
    """
    names = list(names)
    where = df.columns.get_loc
    at = np.fromiter((where(name) for name in names), dtype=np.intp, count=len(names))
    manager = df._mgr.reindex_indexer(
        index_of(names if labels is None else labels),
        at,
        axis=0,
        allow_dups=True,
        only_slice=True,
    )
    return df._constructor_from_mgr(manager, axes=manager.axes)


def types_of(df: DataFrame) -> list[DtypeObj]:
    """``list(df.dtypes)``, which makes a Series of them."""
    return [values.dtype for values in df._iter_column_arrays()]


def table(
    columns: Sequence[Series], labels: Iterable[Hashable], index: Index
) -> DataFrame:
    """A DataFrame of ``columns``, which all have as many values as ``index``."""
    names = index_of(labels)
    blocks = []
    for at, column in enumerate(columns):
        assert len(column) == len(index)
        (block,) = column._mgr.to_2d_mgr(names).blocks
        block.mgr_locs = block.mgr_locs.add(at)
        blocks.append(block)
    manager = BlockManager(tuple(blocks), [names, index], verify_integrity=False)
    return DataFrame._from_mgr(manager, axes=manager.axes)


def side_by_side(frames: Sequence[DataFrame]) -> DataFrame:
    """``concat(frames, axis=1)`` of frames with the same rows in the same order,
    with the index of the first."""
    blocks = []
    labels: list[Hashable] = []
    for df in frames:
        assert len(df) == len(frames[0])
        for block in df._mgr.blocks:
            view = block.copy(deep=False)  # tells writes that both have the values
            view.mgr_locs = view.mgr_locs.add(len(labels))
            blocks.append(view)
        labels += df.columns.tolist()
    axes = [index_of(labels), frames[0].index]
    manager = BlockManager(tuple(blocks), axes, verify_integrity=False)
    return frames[0]._constructor_from_mgr(manager, axes=axes)
