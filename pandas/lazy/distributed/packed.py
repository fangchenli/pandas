"""
Rows in fewer bytes, for the way to other workers.

A text column with few distinct values goes as the numbers of its values, and
whole numbers and dates in the smallest type that holds their distance to the
smallest one. Both are cheap to make, splitting the rows is faster for them,
and the receiver, which copies the rows of all senders together anyway, writes
them as they were while it does. No operator sees packed rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.arrays.arrow import ArrowExtensionArray
from pandas.core.arrays.string_arrow import ArrowStringArray

from pandas import (
    ArrowDtype,
    DataFrame,
    StringDtype,
)
from pandas.lazy.distributed.exchange import (
    SLICE,
    in_order,
    in_slices,
    on_threads,
    order_of,
    taken,
    values_at,
)
from pandas.lazy.distributed.frames import (
    check_types,
    together,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas._typing import DtypeObj
    from pandas.core.arrays import ExtensionArray
    from pandas.lazy.distributed.stored import Stored

# fewer rows are sent as they are
MIN_ROWS = 10_000
# how many rows say whether a text column is worth a look at all of it
_SAMPLE = 4_096
# the distinct texts go to every receiver: this many rows or more for each
_ROWS_PER_TEXT = 4
# dates are at whole days
_DAY_NS = 86_400 * 10**9
_PER_UNIT = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


@dataclass(frozen=True)
class Numbers:
    """A column of whole numbers or times: what is stored, times ``scale``
    and plus ``base``."""

    dtype: np.dtype
    base: int
    scale: int


@dataclass(frozen=True)
class Texts:
    """A column of texts: the stored numbers say which of ``values``, and -1
    is a missing one."""

    dtype: DtypeObj
    values: pa.Array


Packing = dict[str, Numbers | Texts]


def packed(frame: DataFrame, n: int) -> tuple[DataFrame, Packing]:
    """``frame`` with its columns packed where that pays for ``n`` receivers,
    and how."""
    how: Packing = {}
    if len(frame) < max(MIN_ROWS, 1):
        return frame, how
    columns = {}
    for name in frame.columns:
        column = frame[name]
        dtype = column.dtype
        found: tuple[np.ndarray, Numbers | Texts] | None = None
        if isinstance(dtype, np.dtype):
            if dtype.kind in "iMm" and dtype.itemsize > 1:
                found = _numbers(column.to_numpy())
        elif isinstance(dtype, (StringDtype, ArrowDtype)):
            values = getattr(column.array, "_pa_array", None)
            if values is not None and (
                pa.types.is_large_string(values.type) or pa.types.is_string(values.type)
            ):
                found = _texts(values, dtype, n)
        if found is not None:
            columns[name], how[name] = found
        else:
            columns[name] = column
    if not how:
        return frame, how
    result = DataFrame(columns, index=frame.index, copy=False)
    result.columns = frame.columns
    return result, how


def _numbers(values: np.ndarray) -> tuple[np.ndarray, Numbers] | None:
    dtype = values.dtype
    numbers = values.view(f"i{dtype.itemsize}")
    scale = 1
    if dtype.kind == "M":
        unit, count = np.datetime_data(dtype)
        if unit in _PER_UNIT and count == 1:
            day = _DAY_NS // _PER_UNIT[unit]
            if not (numbers[:_SAMPLE] % day).any():
                days = np.empty_like(numbers)

                def whole_days(lo: int, hi: int) -> bool:
                    np.floor_divide(numbers[lo:hi], day, out=days[lo:hi])
                    # (a missing time is not at a whole day)
                    return np.array_equal(days[lo:hi] * day, numbers[lo:hi])

                if all(in_slices(whole_days, len(numbers))):
                    numbers, scale = days, day

    def ends(lo: int, hi: int) -> tuple[int, int]:
        return int(numbers[lo:hi].min()), int(numbers[lo:hi].max())

    found = in_slices(ends, len(numbers))
    low, high = min(low for low, _ in found), max(high for _, high in found)
    for bits in (8, 16, 32):
        if bits < dtype.itemsize * 8 and high - low < 1 << bits:
            small = np.empty(len(numbers), dtype=f"u{bits // 8}")

            def write(lo: int, hi: int) -> None:
                np.subtract(numbers[lo:hi], low, out=small[lo:hi], casting="unsafe")

            in_slices(write, len(numbers))
            return small, Numbers(dtype, low * scale, scale)
    return None


def _texts(
    values: pa.ChunkedArray, dtype: DtypeObj, n: int
) -> tuple[np.ndarray, Texts] | None:
    some = values[:_SAMPLE]
    if pc.count_distinct(some).as_py() * _ROWS_PER_TEXT > len(some):
        return None
    coded = values.dictionary_encode().unify_dictionaries()
    distinct = coded.chunk(0).dictionary
    if len(distinct) * n * _ROWS_PER_TEXT > len(values):
        return None
    small = np.min_scalar_type(-max(len(distinct), 1))
    codes = [
        chunk.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(small)
        for chunk in coded.chunks
    ]
    return np.concatenate(codes), Texts(dtype, distinct)


def unpacked(parts: Sequence[Stored], positions: tuple[str, ...]) -> DataFrame:
    """The rows of ``parts`` as they were before they were packed, by their
    positions or one part after the other."""
    parts = [part for part in parts if len(part.frame)] or parts[:1]
    if not any(part.packing for part in parts):
        return in_order([part.frame for part in parts], positions)
    names = parts[0].frame.columns
    types = []
    for part in parts:
        before = part.frame.dtypes.copy()
        for name, how in part.packing.items():
            before[name] = how.dtype
        types.append(before)
    check_types(types)

    coded: dict[str, tuple[np.ndarray, pa.Array]] = {}
    columns = {}
    rest = []
    for name in names:
        hows = [part.packing.get(name) for part in parts]
        dtype = types[0][name]
        if (
            isinstance(dtype, np.dtype)
            and dtype.kind in "biufmM"
            and dtype.itemsize < 9
        ):
            columns[name] = _as_numbers(parts, name, dtype)
        elif all(isinstance(how, Texts) for how in hows):
            coded[name] = _one_coding(parts, name)
        else:
            rest.append(name)
    others = (
        together([_with_texts(part, rest) for part in parts]) if rest else DataFrame()
    )

    order = None
    if positions:
        keys = [
            columns[name] if name in columns else others[name].to_numpy()
            for name in positions
        ]
        order = order_of([np.asarray(key) for key in keys])
        if rest and order is not None:
            others = taken(others, order)
    result: dict[str, object] = {}
    for name in names:
        if name in columns:
            values = columns[name]
            result[name] = values if order is None else values_at(values, order)
        elif name in coded:
            codes, texts = coded[name]
            if order is not None:
                codes = values_at(codes, order)
            result[name] = _of_codes(codes, texts, types[0][name])
        else:
            result[name] = others[name]
    whole = DataFrame(result, copy=False)
    whole.columns = names
    return whole


def _as_numbers(parts: Sequence[Stored], name: str, dtype: np.dtype) -> np.ndarray:
    """The values of a column that some parts may have packed."""
    whole = np.empty(sum(len(part.frame) for part in parts), dtype)
    numbers = whole.view(f"i{dtype.itemsize}")
    ends = np.cumsum([len(part.frame) for part in parts])

    def write(i: int) -> None:
        values = parts[i].frame[name].to_numpy()
        into = numbers[ends[i] - len(values) : ends[i]]
        how = parts[i].packing.get(name)
        if how is None:
            into[:] = values.view(into.dtype)
            return
        assert isinstance(how, Numbers)
        for lo in range(0, len(into), SLICE):
            some = into[lo : lo + SLICE]
            some[:] = values[lo : lo + SLICE]
            if how.scale != 1:
                some *= how.scale
            if how.base:
                some += how.base

    list(on_threads(write, range(len(parts))))
    return whole


def _one_coding(parts: Sequence[Stored], name: str) -> tuple[np.ndarray, pa.Array]:
    """The codes of all parts, for the texts of one after those of the other."""
    codes = np.empty(sum(len(part.frame) for part in parts), np.int32)
    texts = []
    at = before = 0
    for part in parts:
        values = part.frame[name].to_numpy()
        into = codes[at : at + len(values)]
        at += len(values)
        how = part.packing[name]
        assert isinstance(how, Texts)
        into[:] = values
        if before:
            np.add(into, before, out=into, where=into >= 0)
        before += len(how.values)
        texts.append(how.values)
    return codes, pa.concat_arrays(texts)


def _with_texts(part: Stored, names: list[str]) -> DataFrame:
    """Some columns of a part, with the texts where it has their numbers."""
    frame = part.frame[names]
    texts = {
        name: _of_codes(frame[name].to_numpy(), how.values, how.dtype)
        for name in names
        if isinstance(how := part.packing.get(name), Texts)
    }
    return frame.assign(**texts) if texts else frame


def _of_codes(codes: np.ndarray, texts: pa.Array, dtype: DtypeObj) -> ExtensionArray:
    missing = codes < 0
    which = pa.array(codes, mask=missing if missing.any() else None)
    rows = max(len(codes), 1)
    if pa.types.is_string(texts.type) and len(texts):
        # its offsets end at 2 GB
        longest = pc.max(pc.binary_length(texts)).as_py() or 1
        rows = max((2**31 - 1) // max(longest, 1), 1)
    chunks = [texts.take(which[i : i + rows]) for i in range(0, len(codes), rows)]
    values = pa.chunked_array(chunks, type=texts.type)
    if isinstance(dtype, StringDtype):
        return ArrowStringArray(values, dtype=dtype)
    return ArrowExtensionArray(values)
