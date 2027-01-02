"""
Text columns that an operator only carries along, held as small integers.

A sort that spills writes every column to disk and reads it back, and gathers
it twice. A text column with few values, which its Parquet file stores as a
dictionary, is read as codes into that (``PhysicalParquetScan.coded``), and the
sort carries those: a byte or two a row in place of the text and its offset.
The rows it gives have the text again, or, for a Parquet file written from
them, Arrow dictionaries, which the writer need not make (``parquet_sink.py``).

A categorical is carried so as well. Its batches may each have categories of
their own; the result has those of all batches, in the order they were read, as
when the file is read whole.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.types import n_rows
from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import PhysicalMaterialize
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.project_filter import (
    PhysicalFilter,
    PhysicalProject,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Mapping,
    )

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.base import PhysicalPlan


def carried_columns(
    names: Iterable[str], operators: Iterable[PhysicalPlan], keys: Iterable[Expr]
) -> set[str]:
    """Those of ``names`` that ``operators`` pass on under their name and
    that neither they nor ``keys`` read."""
    carried = set(names)
    for op in operators:
        if isinstance(op, PhysicalMaterialize):
            continue
        if isinstance(op, PhysicalFilter):
            carried -= get_referenced_columns(op.predicate)
        elif isinstance(op, PhysicalProject):
            passed = set()
            for expr in op.exprs:
                ir = unaliased(expr._ir)
                if isinstance(ir, FieldRef) and ir.name == extract_output_name(expr):
                    passed.add(ir.name)
                else:
                    carried -= get_referenced_columns(expr)
            carried &= passed
        else:
            return set()
    for expr in keys:
        carried -= get_referenced_columns(expr)
    return carried


class TextCodes:
    """The values of coded columns, in the order they first came. ``types``
    has the type of each: text, or a dictionary for a categorical."""

    def __init__(self, types: Mapping[str, pa.DataType]) -> None:
        self.categoricals = {
            name: kind for name, kind in types.items() if pa.types.is_dictionary(kind)
        }
        self.values = {
            name: pa.nulls(0, kind.value_type if name in self.categoricals else kind)
            for name, kind in types.items()
        }

    def encode(self, arrays: ArrayDict) -> ArrayDict:
        """``arrays`` with the coded columns as NumPy integers, -1 for a
        missing value, as narrow as the values seen so far allow."""
        out = dict(arrays)
        for name in list(self.values):
            column = arrays[name]
            assert not isinstance(column, np.ndarray)
            if not pa.types.is_dictionary(column.type):
                column = pc.dictionary_encode(column)
            chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
            codes = [self._codes(name, chunk) for chunk in chunks if len(chunk)]
            n = len(self.values[name])
            width = np.int8 if n < 1 << 7 else np.int16 if n < 1 << 15 else np.int32
            out[name] = (
                np.concatenate(codes).astype(width) if codes else np.empty(0, width)
            )
        return out

    def _codes(self, name: str, chunk: pa.DictionaryArray) -> np.ndarray:
        known = self.values[name]
        values = chunk.dictionary.cast(known.type)
        found = pc.index_in(values, value_set=known)
        if found.null_count:
            fresh = pc.drop_null(pc.unique(values.filter(found.is_null())))
            known = self.values[name] = pa.concat_arrays([known, fresh])
            found = pc.index_in(values, value_set=known)
        # (a missing value of the dictionary itself stays missing)
        places = copied_to_numpy(found.fill_null(-1), "codes")
        place = np.concatenate((places, [-1]), dtype=np.int32)
        indices = chunk.indices
        if indices.null_count:
            indices = indices.cast(pa.int64()).fill_null(-1)
        return place[copied_to_numpy(indices, "codes")]

    def decode(self, arrays: ArrayDict, dictionaries: bool = False) -> ArrayDict:
        """``arrays`` with the values of the coded columns: a categorical as
        an Arrow dictionary, and text as one when ``dictionaries``."""
        out = dict(arrays)
        for name, values in self.values.items():
            codes = arrays[name]
            missing = codes < 0
            indices = copied_to_arrow(
                codes, "codes", mask=missing if missing.any() else None
            )
            if name in self.categoricals:
                out[name] = pa.DictionaryArray.from_arrays(
                    indices, values, ordered=self.categoricals[name].ordered
                )
            elif dictionaries:
                out[name] = pa.DictionaryArray.from_arrays(indices, values)
            else:
                out[name] = as_text(pa.DictionaryArray.from_arrays(indices, values))
        return out


def _repeat(chunks: list[pa.DictionaryArray]) -> bool:
    """Whether there are more codes than texts in the dictionaries. (Arrow is sooner
    done with a few rows of many texts.)"""
    return sum(map(len, chunks)) > sum(len(chunk.dictionary) for chunk in chunks)


def as_text(arr: pa.DictionaryArray) -> pa.Array:
    """The values that a dictionary made by ``TextCodes.decode`` stands for."""
    if pa.types.is_large_string(arr.type.value_type) and _repeat([arr]):
        return texts_of([arr])
    return pc.take(arr.dictionary, arr.indices)


def texts_at(
    arr: pa.DictionaryArray | pa.ChunkedArray,
    rows: np.ndarray | None,
    kind: pa.DataType,
) -> pa.Array | pa.ChunkedArray:
    """The texts, of type ``kind``, that the codes ``arr`` stand for at ``rows``
    (ascending; None: all)."""
    codes = arr if rows is None else codes_at(arr, rows)
    chunks = codes.chunks if isinstance(codes, pa.ChunkedArray) else [codes]
    if pa.types.is_large_string(kind) and _repeat(chunks):
        return texts_of(chunks)
    out = [
        chunk.dictionary.take(chunk.indices).cast(kind)
        for chunk in chunks
        if len(chunk)
    ]
    return out[0] if len(out) == 1 else pa.chunked_array(out, kind)


def codes_at(
    arr: pa.DictionaryArray | pa.ChunkedArray, rows: np.ndarray
) -> pa.ChunkedArray:
    """The codes ``arr`` at ``rows`` (ascending). (Arrow takes none of chunks whose
    dictionaries differ.)"""
    out, start = [], 0
    for chunk in arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]:
        lo, hi = np.searchsorted(rows, [start, start + len(chunk)])
        out.append(chunk.take(pa.array(rows[lo:hi] - start)))
        start += len(chunk)
    return pa.chunked_array(out, arr.type)


def text_codes(arr: pa.DictionaryArray | pa.ChunkedArray) -> np.ndarray:
    """A number for each value of ``arr``, -1 for a missing one: rows with the same
    have the same text, but not the other way round."""
    out, n_values = [], 0
    for chunk in arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]:
        indices = chunk.indices.cast(pa.int64())
        codes = copied_to_numpy(indices.fill_null(-1 - n_values), "codes")
        out.append(codes + n_values)
        n_values += len(chunk.dictionary)
    return np.concatenate(out)


def rows_at(
    arrays: ArrayDict, rows: np.ndarray | None, coded: Mapping[str, pa.DataType]
) -> ArrayDict:
    """The ``rows`` of ``arrays`` (None: all), the ``coded`` columns as text."""
    if rows is not None and len(rows) == n_rows(arrays):
        rows = None
    plain = {name: arr for name, arr in arrays.items() if name not in coded}
    if rows is not None and plain:
        plain = dict(take_all_columns(plain, rows, late=False))
    return {
        name: plain[name] if name in plain else texts_at(arr, rows, coded[name])
        for name, arr in arrays.items()
    }
