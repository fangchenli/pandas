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
        return pa.nulls(0, to)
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


# Arrow finds the groups of texts whose offsets take 32 bits only
_MAX_SHORT_TEXT_BYTES = 1_500_000_000


def with_short_offsets(table: pa.Table, names: list[str]) -> pa.Table:
    """``table`` with ``string`` for the ``large_string`` of the columns ``names``.

    Arrow's group-by has two ways to find a group. The fast one takes no
    ``large_string``; the other copies the key of every row, and takes three times as
    long for 2M texts. The cast writes new offsets and shares the text. Texts too long
    for 32 bits stay as they are."""
    large = [n for n in names if pa.types.is_large_string(table.schema.field(n).type)]
    if sum(table.column(n).nbytes for n in large) >= _MAX_SHORT_TEXT_BYTES:
        return table
    for name in large:
        try:
            column = table.column(name).cast(pa.string())
        except pa.ArrowInvalid:
            # (a slice of a longer text: its offsets do not start at 0)
            continue
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table


def with_given_offsets(
    table: pa.Table, schema: pa.Schema, sources: list[str]
) -> pa.Table:
    """The texts of ``table`` as ``large_string`` where the column of ``schema`` that
    they come from (``sources``, one for each column) is, after
    ``with_short_offsets``."""
    for i, source in enumerate(sources):
        if pa.types.is_string(table.schema.field(i).type) and pa.types.is_large_string(
            schema.field(source).type
        ):
            texts = table.column(i).cast(pa.large_string())
            table = table.set_column(i, table.column_names[i], texts)
    return table


def distinct_rows(table: pa.Table) -> pa.Table:
    """The distinct rows of ``table``."""
    names = table.column_names
    keys = with_short_offsets(floats_as_integers(table, names), names)
    found = keys.group_by(names).aggregate([])
    found = integers_as_floats(found, table.schema)
    return with_given_offsets(found, table.schema, found.column_names)


@register_kernel("group_by", "arrow")
def arrow_group_by(
    table: pa.Table,
    group_keys: list[str],
    aggregations: list[AggSpec],
) -> pa.Table:
    """Perform grouped aggregation on an Arrow table."""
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

    # Large string keys as their cached dictionary codes where that pays
    # (acero groups these ~5x faster than raw strings)
    encoded_keys: list[str] = []
    for key_name in group_keys:
        col = table.column(key_name)
        encoded = maybe_dictionary_encode(col)
        if encoded is not col:
            table = table.set_column(
                table.schema.get_field_index(key_name), key_name, encoded
            )
            encoded_keys.append(key_name)
    grouped = with_short_offsets(table, group_keys)

    specs = [
        _acero_aggregate(table.schema.field(col).type, col, function)
        for _, col, function in aggregations
    ]
    in_order = any(function in ("first", "last") for _, _, function in aggregations)
    threaded = not in_order and arrow_use_threads()
    result = grouped.group_by(group_keys, use_threads=threaded).aggregate(specs)
    result = result.rename_columns([*group_keys, *(out for out, _, _ in aggregations)])

    sources = [*group_keys, *(col for _, col, _ in aggregations)]
    result = with_given_offsets(result, table.schema, sources)

    keys = integers_as_floats(result.select(range(len(group_keys))), given)
    for idx, name in enumerate(group_keys):
        col = keys.column(idx)
        if name in encoded_keys and pa.types.is_dictionary(col.type):
            # string in, string out (at most one row per group)
            col = col.cast(col.type.value_type)
        if col is not result.column(idx):
            result = result.set_column(idx, name, col)
    return result


def _acero_aggregate(typ: pa.DataType, column: str, function: str) -> tuple[Any, ...]:
    """Acero's aggregate for the lazy ``function`` of ``column``, with the options
    that give pandas' results."""
    if function == "count":
        return column, "hash_count", pc.CountOptions(mode="only_valid")
    if function in ("count_distinct", "nunique", "n_unique"):
        if pa.types.is_null(typ):
            # (of a column without a type it counts the missing value)
            return column, "hash_count", pc.CountOptions(mode="only_valid")
        return column, "hash_count_distinct"
    if function in ("std", "var"):
        # the sample statistic, as pandas (ddof=1); acero defaults to
        # ddof=0 and ignores an options object of another class
        name = "hash_stddev" if function == "std" else "hash_variance"
        return column, name, pc.VarianceOptions(ddof=1)
    if function in ("any", "all"):
        # a group of only nulls is False / True, as in eager (acero's
        # default min_count of 1 makes it null)
        return column, f"hash_{function}", pc.ScalarAggregateOptions(min_count=0)
    name = "product" if function == "prod" else function
    return column, f"hash_{name}", pc.ScalarAggregateOptions()


# Single-column groupby aggregations (simpler API)
# Note: PyArrow strips "hash_" prefix from column names, e.g. "hash_sum" -> "value_sum"


# =============================================================================
