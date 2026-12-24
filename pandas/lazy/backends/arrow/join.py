"""
Arrow kernels for joins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.convert import (
    selection_to_arrow,
    selection_to_numpy,
)
from pandas.lazy.naming import fresh_name

if TYPE_CHECKING:
    import pyarrow as pa


@register_kernel("semi_join", "arrow")
def arrow_semi_join(left: pa.Table, right: pa.Table) -> np.ndarray:
    """Which rows of the key columns ``left`` are among those of ``right``
    (columns of the same names, with no missing value)."""
    names = left.column_names
    row = fresh_name("__row__", set(names))
    numbered = left.append_column(row, selection_to_arrow(np.arange(left.num_rows)))
    # (Arrow's threads give the rows back in any order)
    found = numbered.join(right, keys=names, join_type="left semi").column(row)
    member = np.zeros(left.num_rows, dtype=np.bool_)
    member[selection_to_numpy(found)] = True
    return member
