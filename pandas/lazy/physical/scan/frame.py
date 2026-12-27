"""The rows of a DataFrame in memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.lazy.backends.convert import (
    column_array,
    extract_array,
)
from pandas.lazy.backends.types import (
    ArrayDict,
    index_col_name,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
)

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.types import Schema


@dataclass
class PhysicalScan(PhysicalPlan):
    """
    Physical scan of a DataFrame source.

    This is a leaf node that reads from an in-memory DataFrame.
    Extracts arrays from DataFrame and stores index as special columns.
    """

    df: DataFrame
    schema: Schema
    # the columns to read (None: all), set by column pruning
    columns: tuple[str, ...] | None = None

    def execute(self, context: ExecutionContext) -> ArrayDict:
        import pandas as pd

        arrays: ArrayDict = {}

        # Extract data columns, from their blocks (no Series a column)
        df = self.df
        if self.columns is None:
            for i, col in enumerate(df.columns):
                arrays[col] = column_array(df._get_column_array(i))
        else:
            get_loc = df.columns.get_loc
            for col in self.columns:
                # (one position: the source's labels are unique)
                at = cast("int", get_loc(col))
                arrays[col] = column_array(df._get_column_array(at))

        # Always extract source index as special column(s)
        # This is needed for:
        # 1. reset_index() to work (adds index as column)
        # 2. Filters/joins to track row correspondence
        # Whether the index is reconstructed at the end depends on preserve_index
        # OR whether there's an explicit set_index() in the plan (which marks
        # the context as having a user-specified index).
        if isinstance(self.df.index, pd.MultiIndex):
            context.index_is_multi = True
            context.index_names = list(self.df.index.names)
            if arrays and not context.source_index_read:
                return arrays
            for i in range(self.df.index.nlevels):
                col_name = index_col_name(i)
                arrays[col_name] = extract_array(self.df.index._get_level_values(i))
        else:
            context.index_is_multi = False
            context.index_names = [self.df.index.name]  # type: ignore[list-item]
            if arrays and not context.source_index_read:
                # nothing reads the index (and a data column carries the
                # row count): it is not built
                return arrays
            arrays[index_col_name()] = extract_array(self.df.index)

        return arrays
