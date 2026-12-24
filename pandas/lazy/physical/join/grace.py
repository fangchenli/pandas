"""
The join of tables larger than an operator's share under a ``SpillConfig``: both
split by a hash of the keys on disk, or merged in the order of the keys where
that splits them badly. (Within a memory budget: split.py.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc

from pandas.lazy.backends.convert import (
    array_to_pandas,
    dataframe_to_arrays,
    record_fallback,
)
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import PhysicalPlan
from pandas.lazy.physical.gather import (
    _is_arrow,
    take_all_columns,
)

if TYPE_CHECKING:
    from typing import Literal

    from pandas import DataFrame
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.types import Schema


def _key_sort_indices(key: np.ndarray) -> np.ndarray:
    """Stable ascending order of one join key, computed in its storage."""
    if _is_arrow(key):
        return pc.sort_indices(key)
    return np.argsort(key, kind="stable")


def zero_copy_frame(arrays: ArrayDict) -> DataFrame:
    """Data columns as a DataFrame, each wrapped zero-copy in its storage."""
    from pandas import DataFrame

    return DataFrame(
        {n: array_to_pandas(a) for n, a in arrays.items() if not is_index_col(n)},
        copy=False,
    )


@dataclass
class PhysicalSortMergeJoin(PhysicalPlan):
    """
    Sort-merge join implementation.

    This join algorithm:
    1. Sorts both sides by join keys
    2. Merges the sorted streams using a merge cursor

    Use Cases
    ---------
    Sort-merge join is preferred when:
    - Data is already sorted on join keys (free sort)
    - Hash join spilling becomes pathological (many recursive spills)
    - Join keys have high cardinality with few duplicates
    - Memory is constrained and predictable I/O is preferred

    The PhysicalHashJoin can fall back to this implementation at runtime
    when it detects pathological spill behavior.

    Parameters
    ----------
    left : PhysicalPlan
        Left input (will be sorted if not already).
    right : PhysicalPlan
        Right input (will be sorted if not already).
    on : tuple[str, ...] or None
        Column names to join on (same name in both sides).
    left_on : tuple[str, ...] or None
        Column names from left side for join.
    right_on : tuple[str, ...] or None
        Column names from right side for join.
    how : str
        Join type: "inner", "left", "right", "outer".
    suffix : tuple[str, str]
        Suffixes for overlapping column names.
    schema : Schema
        Output schema.
    """

    left: PhysicalPlan
    right: PhysicalPlan
    on: tuple[str, ...] | None
    left_on: tuple[str, ...] | None
    right_on: tuple[str, ...] | None
    how: Literal["inner", "left", "right", "outer"]
    suffix: tuple[str, str]
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """Execute sort-merge join."""
        # Execute both sides
        left_arrays = self.left.execute(context)
        right_arrays = self.right.execute(context)

        # Determine join keys
        if self.on is not None:
            left_keys = list(self.on)
            right_keys = list(self.on)
        else:
            left_keys = list(self.left_on) if self.left_on else []
            right_keys = list(self.right_on) if self.right_on else []

        if not left_keys or not right_keys:
            raise ValueError("Sort-merge join requires join keys")

        # Sort both sides by join keys
        left_sorted = self._sort_by_keys(left_arrays, left_keys, context)
        right_sorted = self._sort_by_keys(right_arrays, right_keys, context)

        # Perform merge join
        result = self._merge_sorted(
            left_sorted, right_sorted, left_keys, right_keys, context
        )

        return result

    def _sort_by_keys(
        self,
        arrays: ArrayDict,
        keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Sort arrays by the specified keys."""

        if not keys:
            return arrays

        return take_all_columns(arrays, _key_sort_indices(arrays[keys[0]]))

    def _merge_sorted(
        self,
        left: ArrayDict,
        right: ArrayDict,
        left_keys: list[str],
        right_keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """Join two key-sorted inputs: eager ``pd.merge(sort=True)``.

        Only the pathological-grace fallback (a partition that will not fit
        even after repartitioning) lands here. pandas' merge matches every key
        column and NaN keys as eager does, keeping each column's storage.
        """
        import pandas as pd

        record_fallback("sort_merge_join", "no sort-merge kernel")
        merged = pd.merge(
            zero_copy_frame(left),
            zero_copy_frame(right),
            left_on=left_keys,
            right_on=right_keys,
            how=self.how,
            suffixes=self.suffix,
            sort=True,
        )
        out, _, _ = dataframe_to_arrays(merged)
        return {k: v for k, v in out.items() if not is_index_col(k)}

    def children(self) -> list[PhysicalPlan]:
        return [self.left, self.right]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """Sort-merge join requires both sides sorted (pipeline breaker)."""
        return True
