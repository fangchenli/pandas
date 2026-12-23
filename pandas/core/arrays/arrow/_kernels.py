"""
Operations on pyarrow arrays that pyarrow.compute does not offer directly.

The functions take and return pyarrow data, so that the array classes can share them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.compat import HAS_PYARROW

if HAS_PYARROW:
    import pyarrow as pa
    import pyarrow.compute as pc

if TYPE_CHECKING:
    import pyarrow


def has_repeats(values: pyarrow.Array) -> bool:
    """
    Whether about 1,000 evenly spaced values hold any non-null value twice.

    A cheap guess at whether working on the distinct values pays off. A random order of
    50,000 distinct values gives about 10 repeats and a column of unique ones none, but
    one common value among unique ones is taken for repeats too.
    """
    step = len(values) // 1000 + 1
    positions = pa.array(range(0, len(values), step), type=pa.int64())
    sample = values.take(positions).drop_null()
    return pc.count_distinct(sample).as_py() < len(sample)


def average_rank(
    values: pyarrow.Array, order: str, null_placement: str
) -> pyarrow.DoubleArray:
    """
    Rank the values from 1, equal values getting the mean of their positions.

    Sorts the distinct values only, which pays off if values repeat and are slow to
    compare.
    """
    encoded = values.dictionary_encode(null_encoding="encode")
    # value_counts and dictionary_encode both go by first appearance
    counts = pc.value_counts(encoded.indices).field("counts")
    sorter = pc.array_sort_indices(
        encoded.dictionary, order=order, null_placement=null_placement
    )
    counts = counts.take(sorter)
    last = pc.cumulative_sum(counts)
    first = pc.add(pc.subtract(last, counts), 1)
    ranks = pc.divide(pc.add(first, last).cast(pa.float64()), 2)
    # the inverse of sorter puts the ranks back in the order of the dictionary
    return ranks.take(pc.array_sort_indices(sorter)).take(encoded.indices)
