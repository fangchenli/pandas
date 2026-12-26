"""
Arrow GroupBy kernel implementations.

This module contains groupby aggregation operations using PyArrow.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.convert import mask_nan_to_null
from pandas.lazy.backends.keycache import maybe_dictionary_encode
from pandas.lazy.naming import fresh_name
from pandas.lazy.threads import arrow_use_threads

if TYPE_CHECKING:
    from pandas.lazy.backends.types import AggSpec

# =============================================================================
# Factorization
# =============================================================================


@register_kernel("factorize", "arrow")
def factorize(
    arr: pa.Array | pa.ChunkedArray,
) -> tuple[pa.Array, pa.Array, int]:
    """
    Factorize an Arrow array using dictionary encoding.

    Uses PyArrow's dictionary_encode which is implemented as a C++ hash table.
    This is faster than converting to pandas and using pandas' factorize.

    Parameters
    ----------
    arr : pa.Array or pa.ChunkedArray
        Input array to factorize.

    Returns
    -------
    tuple[pa.Array, pa.Array, int]
        - codes: Integer codes as Arrow array
        - uniques: Unique values as PyArrow array
        - n_uniques: Number of unique values
    """
    # Use PyArrow's dictionary_encode (C++ hash table)
    # Works directly on both Array and ChunkedArray
    dict_arr = pc.dictionary_encode(arr)

    # For ChunkedArray result, combine to get contiguous indices
    if isinstance(dict_arr, pa.ChunkedArray):
        dict_arr = dict_arr.combine_chunks()

    codes = dict_arr.indices
    uniques = dict_arr.dictionary
    return codes, uniques, len(uniques)


# GroupBy / Aggregation Operations
# =============================================================================


def _apply_pandas_nan_semantics(
    table: pa.Table,
    group_keys: list[str],
    value_cols: list[str],
) -> pa.Table:
    """
    Adjust an Arrow table so group_by matches pandas groupby semantics.

    pandas treats float NaN as missing and (with the default dropna=True)
    drops rows whose group key is missing. Arrow's group_by treats NaN as
    a regular value and keeps null keys as their own group. This helper:

    1. Replaces NaN with null in floating-point value columns, so Arrow's
       skip-nulls aggregation matches pandas skipna.
    2. Replaces NaN with null in floating-point key columns, then drops
       rows where any group key is null (pandas dropna=True).
    """

    for col in set(value_cols):
        if col in group_keys:
            continue
        idx = table.column_names.index(col)
        masked = mask_nan_to_null(table.column(idx))
        if masked is not table.column(idx):
            table = table.set_column(idx, col, masked)

    null_key_mask = None
    for col in group_keys:
        idx = table.column_names.index(col)
        masked = mask_nan_to_null(table.column(idx))
        if masked is not table.column(idx):
            table = table.set_column(idx, col, masked)
        col_nulls = pc.is_null(table.column(idx))
        null_key_mask = (
            col_nulls if null_key_mask is None else pc.or_(null_key_mask, col_nulls)
        )

    if null_key_mask is not None and pc.any(null_key_mask).as_py():
        table = table.filter(pc.invert(null_key_mask))

    return table


# Integers as wide as each float type, for ``_swapped``
_AS_WIDE = {pa.float64(): pa.int64(), pa.float32(): pa.int32()}


def _swapped(arr: pa.Array, to: pa.DataType) -> pa.Array:
    """``arr``, floats or the integers of such, with the bytes of each value in reverse
    order, as the type ``to`` of the same width."""
    if not len(arr):
        return pa.array([], to)
    valid, data = arr.buffers()
    width = to.bit_width // 8
    values = np.frombuffer(data, np.dtype(f"i{width}"), arr.offset + len(arr))
    return pa.Array.from_buffers(
        to, len(arr), [valid, pa.py_buffer(values.byteswap())], offset=arr.offset
    )


def floats_as_integers(table: pa.Table, names: list[str]) -> pa.Table:
    """``table`` with integers for the floats of the columns ``names``, equal where
    those are.

    Arrow's group-by finds a group by a hash that hardly differs for floats of few
    digits, whose lower bytes are zero: 100,000 rows with two keys such as 0.5 and 1.0
    took 4 s, and 6 ms with the bytes of each value reversed. ``-0.0`` becomes ``0.0``:
    Arrow tells them apart, eager pandas does not."""
    for i, name in enumerate(table.column_names):
        wide = _AS_WIDE.get(table.schema.field(i).type)
        if name in names and wide is not None:
            zeroed = pc.add(table.column(i), pa.scalar(0.0, table.schema.field(i).type))
            chunks = [_swapped(chunk, wide) for chunk in zeroed.chunks]
            table = table.set_column(i, name, pa.chunked_array(chunks, wide))
    return table


def integers_as_floats(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """The columns of ``table`` that have a float type in ``schema`` as such, after
    ``floats_as_integers``."""
    for i, name in enumerate(table.column_names):
        kind = schema.field(name).type if name in schema.names else None
        if kind in _AS_WIDE and table.schema.field(i).type == _AS_WIDE[kind]:
            chunks = [_swapped(chunk, kind) for chunk in table.column(i).chunks]
            table = table.set_column(i, name, pa.chunked_array(chunks, kind))
    return table


def distinct_rows(table: pa.Table) -> pa.Table:
    """The distinct rows of ``table``."""
    names = table.column_names
    found = floats_as_integers(table, names).group_by(names).aggregate([])
    return integers_as_floats(found, table.schema)


@register_kernel("group_by", "arrow")
def arrow_group_by(
    table: pa.Table,
    group_keys: list[str],
    aggregations: list[AggSpec],
) -> pa.Table:
    """
    Perform grouped aggregation on an Arrow table.

    Parameters
    ----------
    table : pa.Table
        Input table to aggregate.
    group_keys : list[str]
        Column names to group by.
    aggregations : list[AggSpec]
        List of (output_name, input_column, agg_function) tuples.
        Supported agg_function values: "sum", "mean", "min", "max", "count",
        "first", "last", "std", "var", "any", "all", "count_distinct".

    Returns
    -------
    pa.Table
        Aggregated table with group keys and aggregated values.
    """
    # Map pandas aggregation names to PyArrow hash aggregation functions
    # Note: PyArrow strips "hash_" prefix in output column names
    agg_map = {
        "sum": ("hash_sum", "sum"),
        "mean": ("hash_mean", "mean"),
        "min": ("hash_min", "min"),
        "max": ("hash_max", "max"),
        "count": ("hash_count", "count"),
        "first": ("hash_first", "first"),
        "last": ("hash_last", "last"),
        "std": ("hash_stddev", "stddev"),
        "var": ("hash_variance", "variance"),
        "any": ("hash_any", "any"),
        "all": ("hash_all", "all"),
        "count_distinct": ("hash_count_distinct", "count_distinct"),
        "nunique": ("hash_count_distinct", "count_distinct"),
        "n_unique": ("hash_count_distinct", "count_distinct"),
        "prod": ("hash_product", "product"),
        "list": ("hash_list", "list"),
    }

    # Check if we need single-threaded execution (for first/last)
    needs_single_thread = any(
        agg_func in ("first", "last") for _, _, agg_func in aggregations
    )

    table = _apply_pandas_nan_semantics(
        table, group_keys, [input_col for _, input_col, _ in aggregations]
    )

    # Float keys that are aggregated too stay as they are beside the integers
    given = table.schema
    copies = {
        name: fresh_name(name, set(table.column_names))
        for name in {col for _, col, _ in aggregations} & set(group_keys)
        if table.schema.field(name).type in _AS_WIDE
    }
    for name, copy in copies.items():
        table = table.append_column(copy, table.column(name))
    aggregations = [(out, copies.get(col, col), f) for out, col, f in aggregations]
    table = floats_as_integers(table, group_keys)

    # Large string keys: substitute the cached dictionary encoding when
    # the keycache policy says it pays (acero hash-aggregates dictionary
    # keys ~5x faster than raw strings; the encode is amortized across
    # repeated queries on the same immutable source array). Encoded keys
    # are decoded back after aggregation so output dtypes are unchanged.

    encoded_keys: list[str] = []
    for key_name in group_keys:
        col = table.column(key_name)
        encoded = maybe_dictionary_encode(col)
        if encoded is not col:
            table = table.set_column(
                table.schema.get_field_index(key_name), key_name, encoded
            )
            encoded_keys.append(key_name)

    # Build aggregation specs for pyarrow
    agg_specs: list[tuple[Any, ...]] = []
    for output_name, input_col, agg_func in aggregations:
        pa_func, _ = agg_map.get(agg_func, (f"hash_{agg_func}", agg_func))
        # Use appropriate options for each aggregation type
        # Note: hash_count_distinct should not receive ScalarAggregateOptions
        if agg_func == "count":
            # Count non-null values (matches pandas behavior)
            agg_specs.append((input_col, pa_func, pc.CountOptions(mode="only_valid")))
        elif agg_func in ("count_distinct", "nunique", "n_unique"):
            # count_distinct doesn't use ScalarAggregateOptions
            if pa.types.is_null(table.schema.field(input_col).type):
                # (of a column without a type it counts the missing value)
                valid = pc.CountOptions(mode="only_valid")
                agg_specs.append((input_col, "hash_count", valid))
            else:
                agg_specs.append((input_col, pa_func))
        elif agg_func in ("std", "var"):
            # the sample statistic, as pandas (ddof=1); acero defaults to
            # ddof=0 and ignores an options object of another class
            agg_specs.append((input_col, pa_func, pc.VarianceOptions(ddof=1)))
        elif agg_func in ("any", "all"):
            # a group of only nulls is False / True, as in eager (acero's
            # default min_count of 1 makes it null)
            agg_specs.append(
                (input_col, pa_func, pc.ScalarAggregateOptions(min_count=0))
            )
        else:
            agg_specs.append((input_col, pa_func, pc.ScalarAggregateOptions()))

    # Use PyArrow's group_by functionality
    threaded = not needs_single_thread and arrow_use_threads()
    grouped = table.group_by(group_keys, use_threads=threaded)

    # Apply aggregations
    result = grouped.aggregate(agg_specs)

    # Rename columns to match expected output names
    new_names = list(group_keys)
    for output_name, input_col, agg_func in aggregations:
        new_names.append(output_name)

    # Rename columns if needed
    if list(result.column_names) != new_names:
        result = result.rename_columns(new_names)

    keys = integers_as_floats(result.select(range(len(group_keys))), given)
    for idx, name in enumerate(group_keys):
        if keys.column(idx) is not result.column(idx):
            result = result.set_column(idx, name, keys.column(idx))

    # Decode keys we dictionary-encoded: string in, string out. The
    # result has at most one row per group, so this cast is trivial.
    for key_name in encoded_keys:
        idx = result.schema.get_field_index(key_name)
        col = result.column(key_name)
        if pa.types.is_dictionary(col.type):
            result = result.set_column(idx, key_name, col.cast(col.type.value_type))

    return result


# Single-column groupby aggregations (simpler API)
# Note: PyArrow strips "hash_" prefix from column names, e.g. "hash_sum" -> "value_sum"


# =============================================================================
