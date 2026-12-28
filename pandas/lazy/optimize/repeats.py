"""
How often rows near each other have the same values.

The rows of a table of sales come order by order: those of one order have the same
customer and day. The numbers of customers and of days alone do not tell that there are
twelve rows for each pair of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pandas as pd
from pandas.lazy.backends.parquet_files import (
    LocalFile,
    footer,
    kept,
)
from pandas.lazy.files import (
    files_at,
    is_url,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
)
from pandas.lazy.plan import (
    DataFrameSource,
    Filter,
    Join,
    ParquetSource,
    Project,
    kept_of_frame,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.plan import LogicalPlan

# Rows looked at together, and how many times
_BLOCK_ROWS = 512
_BLOCKS = 8


def share_of_different(plan: LogicalPlan, names: Iterable[str]) -> float:
    """About the share of the rows of ``plan`` that have other values in the columns
    ``names`` than all rows just before them: 1.0 if that is not known. (The rows of
    one combination may come again further on, so there are fewer combinations.)"""
    names = set(names)
    while True:
        if isinstance(plan, Project):
            exprs = {extract_output_name(e): e for e in plan.exprs}
            names = set().union(*(get_referenced_columns(exprs[n]) for n in names))
            plan = plan.input
        elif isinstance(plan, Filter):
            plan = plan.input
        elif isinstance(plan, Join) and plan.how in ("inner", "left", "semi", "anti"):
            # the rows are in the order of the left side; what the right side adds goes
            # with the keys
            origin = build_join_column_mapping(plan)
            left = {origin.left_columns[n] for n in names & origin.left_columns.keys()}
            if len(left) < len(names):
                left |= {key for key, _ in plan.key_pairs()}
            plan, names = plan.left, left
        else:
            break
    columns = tuple(sorted(names))
    if not columns:
        return 1.0
    if isinstance(plan, DataFrameSource):
        df = plan.df
        return kept_of_frame(
            df, ("different", columns), columns, lambda: _of_frame(df, columns)
        )
    if isinstance(plan, ParquetSource) and plan.pieces is None:
        if is_url(plan.path):
            return 1.0
        paths = files_at(plan.path)
        return kept(f"different {columns}", paths, lambda: _of_files(paths, columns))
    return 1.0


def _of_frame(df: pd.DataFrame, columns: tuple[str, ...]) -> float:
    starts = np.linspace(0, max(len(df) - _BLOCK_ROWS, 0), _BLOCKS, dtype=np.intp)
    rows = (starts[:, None] + np.arange(min(_BLOCK_ROWS, len(df)))).ravel()
    return _different([df[name].array.take(rows) for name in columns])


def _of_files(paths: list[str], columns: tuple[str, ...]) -> float:
    try:
        file = LocalFile(paths[0], metadata=footer(paths[0]))
        # (the first batch only: a page or two of each column)
        batches = file.iter_batches(_BLOCK_ROWS * _BLOCKS, columns=list(columns))
        rows = next(batches, None)
    except (OSError, ValueError):
        return 1.0
    if rows is None:
        return 1.0
    return _different([rows.column(name).to_pandas().array for name in columns])


def _different(columns: list[ExtensionArray]) -> float:
    """The share of the rows that differ from all before them in their block."""
    n = len(columns[0])
    if not n:
        return 1.0
    blocks = np.arange(n) // _BLOCK_ROWS
    rows = pd.DataFrame(dict(enumerate([*columns, blocks])), copy=False)
    return 1.0 - float(rows.duplicated().mean())
