"""
The join of tables larger than an operator's share under a ``SpillConfig``: both
split by a hash of the keys on disk. (Within a memory budget: split.py.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import warnings

from pandas.lazy.backends.convert import (
    array_to_pandas,
    dataframe_to_arrays,
    record_fallback,
)
from pandas.lazy.backends.spill import (
    GraceHashJoiner,
    get_arrays_bytes,
)
from pandas.lazy.backends.types import is_index_col

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin


def exceeds_operator_budget(
    context: ExecutionContext, left: ArrayDict, right: ArrayDict
) -> bool:
    """Whether the two tables are to be joined on disk: spilling is enabled
    and they are larger than an operator may hold. (By size, so that enabling
    it costs small joins nothing.)"""
    if not context.spill_enabled or context.spill_manager is None:
        return False
    return get_arrays_bytes(left) + get_arrays_bytes(right) > _operator_budget(context)


def grace_hash_join(
    join: PhysicalHashJoin,
    context: ExecutionContext,
    left: ArrayDict,
    right: ArrayDict,
) -> ArrayDict:
    """The inner join of ``left`` and ``right`` through parts on disk: rows
    go to parts by a hash of their keys, and each pair of parts is joined in
    memory.

    When the parts come out badly (skewed, or one of them over the budget),
    the tables are merged in the order of their keys instead. The index is
    not kept."""
    pairs = join.key_pairs()
    assert pairs
    left_keys, right_keys = [a for a, _ in pairs], [b for _, b in pairs]
    left = {n: a for n, a in left.items() if not is_index_col(n)}
    right = {n: a for n, a in right.items() if not is_index_col(n)}
    budget = _operator_budget(context)
    # each pair of parts fits the budget, in a reasonable number of files
    size = get_arrays_bytes(left) + get_arrays_bytes(right)
    num_partitions = min(max(4, int(size / budget) + 1), 256)

    assert context.spill_manager is not None
    joiner = GraceHashJoiner(
        spill_manager=context.spill_manager,
        num_partitions=num_partitions,
        name="join",
        suffix=join.suffix,
    )
    joiner.partition_left(left, left_keys)
    joiner.partition_right(right, right_keys)
    if not joiner.is_pathological(budget):
        return joiner.join(how="inner")

    stats = joiner.get_stats()
    warnings.warn(
        f"Hash join detected pathological spill behavior "
        f"(skew_ratio={stats['skew_ratio']:.1f}, "
        f"empty_partitions={stats['empty_partitions']}/{num_partitions * 2}). "
        f"Falling back to sort-merge join.",
        RuntimeWarning,
        stacklevel=2,
    )
    import pandas as pd

    record_fallback("sort_merge_join", "no sort-merge kernel")
    merged = pd.merge(
        zero_copy_frame(left),
        zero_copy_frame(right),
        left_on=left_keys,
        right_on=right_keys,
        suffixes=join.suffix,
        sort=True,
    )
    return data_columns(merged)


def _operator_budget(context: ExecutionContext) -> int:
    assert context._spill_config is not None
    return context._spill_config.operator_budget_mb * 1024 * 1024


def zero_copy_frame(arrays: ArrayDict) -> DataFrame:
    """Data columns as a DataFrame, each wrapped zero-copy in its storage."""
    from pandas import DataFrame

    return DataFrame(
        {n: array_to_pandas(a) for n, a in arrays.items() if not is_index_col(n)},
        copy=False,
    )


def data_columns(df: DataFrame) -> ArrayDict:
    """The columns of ``df`` without its index."""
    arrays, _, _ = dataframe_to_arrays(df)
    return {n: a for n, a in arrays.items() if not is_index_col(n)}
