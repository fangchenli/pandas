"""
Lazy file scanning for pandas.

This module provides the `scan` function for lazily reading files
without immediately loading data into memory.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Literal
from urllib.parse import urlsplit

import pyarrow as pa

from pandas.lazy.backends.csv_reader import ColumnType
from pandas.lazy.files import (
    files_in,
    is_url,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.plan import (
    CSVSource,
    ParquetSource,
)


def scan(
    path: str,
    *,
    format: Literal["parquet", "csv", "json"] | None = None,
    # CSV-specific options
    sep: str = ",",
    header: bool = True,
    skip_rows: int = 0,
    n_rows: int | None = None,
    dtype: Mapping[str, str | type] | None = None,
    dtype_backend: Literal["pyarrow"] | None = None,
) -> LazyDataFrame:
    """
    Create a lazy query from a file or files.

    This function creates a lazy query plan that will read from the
    specified file(s) only when `collect()` is called. It supports
    predicate and projection pushdown to minimize I/O.

    Parameters
    ----------
    path : str
        Path to file(s). Supports:
        - Local paths: "/path/to/data.parquet"
        - Glob patterns: "/path/to/*.parquet"
        - URLs: "s3://bucket/data.parquet", "gs://bucket/data.parquet"

        For directories or glob patterns, all matching files must have
        the same schema.

    format : {{"parquet", "csv", "json"}}, optional
        File format. If not specified, inferred from file extension.
        Required for directories without extension or ambiguous paths.

    sep : str, default ","
        Delimiter/separator character. Only used for CSV files.

    header : bool, default True
        Whether the CSV file has a header row. Only used for CSV files.

    skip_rows : int, default 0
        Number of rows to skip at the start of the file. Only used for CSV files.

    n_rows : int, optional
        Maximum number of rows to read. Only used for CSV files.

    dtype : mapping of column name to ``str``, optional
        CSV columns to read as text whatever their values look like, such as codes
        with leading zeros: ``dtype={{"zip": str}}``. For another type, cast the
        column after the scan.

    dtype_backend : {{"pyarrow"}}, optional
        Storage of the scanned columns, as in ``read_parquet``. By default
        the scan yields eager pandas' dtypes (NumPy numerics, Arrow-backed
        ``str``); ``"numpy_nullable"`` gives masked dtypes (``Int64``,
        ``Float64``, ``boolean``, ``string``) and ``"pyarrow"`` ``ArrowDtype``
        throughout. A column keeps its storage through the query, so this
        choice sets the dtypes of the result and what a missing value is (a
        masked column is stored in Arrow inside the engine, with ``pd.NA``
        semantics).

    Returns
    -------
    LazyDataFrame
        A lazy query that will read from the file(s) when executed.

    Raises
    ------
    ValueError
        If format cannot be inferred and is not specified.
    FileNotFoundError
        If no files match the path pattern.

    Examples
    --------
    >>> from pandas.lazy import scan, col
    >>> # Single Parquet file
    >>> ldf = scan("data.parquet")
    >>> result = ldf.filter(col("a") > 10).collect()

    >>> # CSV file with custom separator
    >>> ldf = scan("data.csv", sep=";")
    >>> result = ldf.select("a", "b").collect()

    >>> # Glob pattern
    >>> ldf = scan("data/*.parquet")
    >>> result = ldf.select("a", "b").collect()

    >>> # URL (requires appropriate filesystem support)
    >>> ldf = scan("s3://bucket/data.parquet")
    >>> result = ldf.collect()

    Notes
    -----
    **Predicate Pushdown**: When using the physical planner
    (`collect(use_physical_planner=True)`), filter predicates are
    pushed down to the file reader. For Parquet files, this means
    entire row groups can be skipped based on column statistics.
    For CSV files, predicates are applied after reading.

    **Projection Pushdown**: Only columns that are actually used in
    the query will be read from the file, reducing I/O.

    See Also
    --------
    LazyDataFrame.collect : Execute the query and return a DataFrame.
    LazyDataFrame.filter : Filter rows by predicate.
    LazyDataFrame.select : Select columns.
    """
    if dtype_backend not in (None, "numpy_nullable", "pyarrow"):
        raise ValueError(
            f"dtype_backend {dtype_backend!r} is invalid, only 'numpy_nullable', "
            "'pyarrow' and None are allowed"
        )

    if isinstance(path, (list, tuple)):
        raise TypeError(
            "scan takes one file, folder or pattern; read several with "
            "concat([scan(path) for path in paths])"
        )
    # Infer format from path only when the caller did not specify one.
    path = os.fspath(path)
    if format is None:
        format = _infer_format(path)

    if format is None:
        raise ValueError(
            f"Cannot infer file format from path: {path!r}. "
            "Please specify format='parquet', 'csv', or 'json'."
        )

    if dtype is not None and format != "csv":
        raise ValueError(
            f"dtype is for CSV files: a {format} file says what its columns hold. "
            "Cast a column after the scan instead."
        )
    # Create appropriate source node
    if format == "parquet":
        return _scan_parquet(path, dtype_backend=dtype_backend)
    elif format == "csv":
        return _scan_csv(
            path,
            sep=sep,
            header=header,
            skip_rows=skip_rows,
            n_rows=n_rows,
            dtype=dtype,
            dtype_backend=dtype_backend,
        )
    elif format == "json":
        raise NotImplementedError("JSON scanning not yet implemented")
    else:
        raise ValueError(f"Unsupported format: {format!r}")


def _infer_format(path: str) -> Literal["parquet", "csv", "json"] | None:
    """Infer file format from path."""
    # (options after the "?" of a URL say nothing about the format)
    path_lower = (urlsplit(path).path if is_url(path) else path).lower()
    if not is_url(path) and os.path.isdir(path):
        # a folder: what its files are, when they are of one format
        formats = {_infer_format(name) for name in files_in(path)}
        return formats.pop() if len(formats) == 1 else None

    # Handle glob patterns - use the pattern itself
    # e.g., "*.parquet" -> ".parquet"

    # Check extensions
    if path_lower.endswith((".parquet", ".pq")):
        return "parquet"
    elif path_lower.endswith((".csv", ".csv.gz")):
        return "csv"
    elif path_lower.endswith((".json", ".jsonl")):
        return "json"

    return None


def _scan_parquet(path: str, dtype_backend: str | None = None) -> LazyDataFrame:
    """Create a lazy query from Parquet file(s)."""
    source = ParquetSource(path=path, dtype_backend=dtype_backend)
    schema = source.resolve_schema()
    return LazyDataFrame(source, schema)


def _scan_csv(
    path: str,
    sep: str = ",",
    header: bool = True,
    skip_rows: int = 0,
    n_rows: int | None = None,
    dtype: Mapping[str, str | type] | None = None,
    dtype_backend: str | None = None,
) -> LazyDataFrame:
    """Create a lazy query from CSV file(s)."""
    source = CSVSource(
        path=path,
        sep=sep,
        header=header,
        skip_rows=skip_rows,
        n_rows=n_rows,
        dtype_backend=dtype_backend,
    )
    schema = source.resolve_schema()
    if dtype:
        source = _with_text_columns(source, dtype)
        schema = source.resolve_schema()
    return LazyDataFrame(source, schema)


def _with_text_columns(source: CSVSource, dtype: Mapping[str, str | type]) -> CSVSource:
    """``source`` with the columns of ``dtype`` read as text."""
    if not isinstance(dtype, Mapping):
        raise TypeError(
            'dtype takes a mapping of column names to str, such as {"zip": str}; got '
            f"{type(dtype).__name__}"
        )
    other = {name: kind for name, kind in dtype.items() if kind not in (str, "str")}
    if other:
        raise ValueError(
            f"scan reads a CSV column as text with dtype=str; got {other}. For "
            "another type, cast the column after the scan: "
            f"scan(path).cast({{{next(iter(other))!r}: ...}})"
        )
    unknown = sorted(set(dtype) - set(source.resolve_schema().names))
    if unknown:
        raise ValueError(
            f"dtype names columns that the file does not have: {unknown}. It has "
            f"{source.resolve_schema().names}"
        )
    read = source.with_types(dict.fromkeys(dtype, ColumnType(pa.string())))
    if read is source:
        raise NotImplementedError(
            "dtype is not supported for this CSV file: its separator or layout is "
            "one that only Arrow's reader takes"
        )
    return read
