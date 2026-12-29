"""
Columns as an Arrow table on disk, and back in the storage that they had.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.convert import record_conversion

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict

# In the metadata of the table: the dtypes of its NumPy columns
STORAGE_KEY = b"pandas.lazy.storage"


def to_table(arrays: ArrayDict) -> pa.Table:
    """``arrays`` as an Arrow table, to be written to a file. ``from_table`` makes the
    NumPy columns NumPy again; both crossings are recorded as ``spill``."""

    columns = {}
    storage = {}
    for name, arr in arrays.items():
        if isinstance(arr, np.ndarray):
            storage[name] = arr.dtype.str if arr.dtype != object else "object"
            record_conversion("spill", "numpy->arrow", len(arr))
            # Values as stored (NaN stays NaN): reload gives back the array.
            columns[name] = pa.array(arr, from_pandas=arr.dtype == object)
        else:
            columns[name] = arr
    table = pa.table(columns)
    meta = dict(table.schema.metadata or {})
    meta[STORAGE_KEY] = json.dumps(storage).encode()
    return table.replace_schema_metadata(meta)


def from_table(table: pa.Table) -> ArrayDict:
    """The arrays of a table that ``to_table`` made, each in the storage it had."""

    meta = table.schema.metadata or {}
    storage = json.loads(meta.get(STORAGE_KEY, b"{}"))
    out: ArrayDict = {}
    for name in table.column_names:
        col = table.column(name).combine_chunks()
        dtype = storage.get(name)
        if dtype is None:
            out[name] = col
            continue
        record_conversion("spill", "arrow->numpy", len(col))
        values = col.to_numpy(zero_copy_only=False)
        out[name] = values.astype(np.dtype(dtype), copy=False)
    return out
