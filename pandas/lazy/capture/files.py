"""
Files that captured code reads: planned as scans instead of loaded.

A scan reads only what a query needs of the file, and it can be divided among
the workers of ``pandas.lazy.distributed``.
"""

from __future__ import annotations

import os
from typing import (
    TYPE_CHECKING,
    Any,
)

import pyarrow as pa
import pyarrow.dataset as ds

from pandas.lazy.capture.reads import (
    files_of,
    mark,
)
from pandas.lazy.capture.rows import (
    INDEX_PREFIX,
    Unsupported,
)
from pandas.lazy.scan import scan

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.frame import LazyDataFrame


def read_parquet(
    path: Any,
    columns: Sequence[str] | None,
    workers: Workers | None,
    refused: Callable[[str], None],
) -> LazyDataFrame:
    """The rows that eager's ``read_parquet`` returns, as a scan. Its queries
    run on ``workers``; ``refused`` is told why when they cannot."""
    if not isinstance(path, (str, os.PathLike)):
        raise Unsupported("a source that is not a path")
    path = os.fspath(path)
    if not isinstance(path, str) or not os.path.exists(path):
        raise Unsupported("a source that is not a local file or directory")
    if any("=" in os.path.relpath(name, path) for name, _, _ in files_of(path)):
        raise Unsupported("a directory with keys in its names")
    schema = ds.dataset(path, format="parquet").schema
    _check_index(schema)
    if any(name.startswith(INDEX_PREFIX) for name in schema.names):
        raise Unsupported("a column name that capture uses")
    if any(pa.types.is_dictionary(field.type) for field in schema):
        raise Unsupported("a categorical column")
    query = scan(path, format="parquet")
    if columns is not None:
        if type(columns) is not list or not set(columns) <= set(query.columns):
            raise Unsupported("columns that are not a list of the file's")
        if not columns or len(set(columns)) < len(columns):
            raise Unsupported("no columns, or one twice")
    mark(query._plan, path, workers, refused)
    return query if columns is None else query.select(*columns)


def _check_index(schema: pa.Schema) -> None:
    """Refuse a file that eager gives other labels than the default ones."""
    stored = schema.pandas_metadata
    if stored is None:
        return
    if stored.get("attributes"):
        raise Unsupported("attrs in the file")
    if any(level.get("name") is not None for level in stored["column_indexes"]):
        raise Unsupported("columns.name in the file")
    text = ("unicode", "string", "empty")
    if any(level.get("pandas_type") not in text for level in stored["column_indexes"]):
        raise Unsupported("column labels that are not text")
    for level in stored["index_columns"]:
        if not isinstance(level, dict) or level["name"] is not None:
            raise Unsupported("an index in the file")
        if level["kind"] != "range" or (level["start"], level["step"]) != (0, 1):
            raise Unsupported("an index in the file")
