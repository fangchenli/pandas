"""
Parquet files written on all threads (``LazyFrame.sink_parquet``).

pyarrow encodes a table's columns one after the other on the calling thread.
Here each column of a row group is encoded alone, as a Parquet file in memory
with that one column. The bytes of its column chunk go to the output as they
are, and its entry in the footer is moved there: only the offsets in it
change. The footer (``thrift_struct``, ``thrift_bytes``) is read and written
here for that; everything else, and all encoding, is pyarrow's.
"""

from __future__ import annotations

from collections import deque
import json
import os
import queue
import threading
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pandas.lazy.backends.types import is_text_type
from pandas.lazy.files import create
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import Mapping
    from concurrent.futures import Future
    from types import TracebackType

# --------------------------------------------------------------------------
# Thrift's compact protocol, as far as a Parquet footer uses it

_TRUE, _FALSE, _BYTE, _I16, _I64, _DOUBLE, _BINARY = 1, 2, 3, 4, 6, 7, 8
_LIST, _SET, _MAP, _STRUCT = 9, 10, 11, 12

# A field's type and value. A struct is a dict of them by field number, a
# list is the type of its items and those.
type Struct = dict[int, tuple[int, Any]]
type Value = int | bool | bytes | tuple[int, list[Any]] | Struct

# Where a file goes, and pyarrow's name of a codec
type Target = str | os.PathLike[str] | IO[bytes] | pa.NativeFile
type Codec = str | None


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0

    def byte(self) -> int:
        value = self.data[self.at]
        self.at += 1
        return value

    def varint(self) -> int:
        value = shift = 0
        while True:
            byte = self.byte()
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    def signed(self) -> int:
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def bytes(self, n: int) -> bytes:
        self.at += n
        return self.data[self.at - n : self.at]

    def value(self, kind: int) -> Value:
        if kind in (_TRUE, _FALSE):
            return kind == _TRUE
        if kind == _BYTE:
            return self.byte()
        if kind < _DOUBLE:
            return self.signed()
        if kind == _DOUBLE:
            return self.bytes(8)
        if kind == _BINARY:
            return self.bytes(self.varint())
        if kind in (_LIST, _SET):
            head = self.byte()
            n = head >> 4 if head >> 4 != 15 else self.varint()
            of = head & 15
            if of in (_TRUE, _FALSE):  # (a byte each in a list)
                return of, [self.byte() for _ in range(n)]
            return of, [self.value(of) for _ in range(n)]
        if kind == _STRUCT:
            return self.struct()
        raise ValueError(f"Parquet footer with a field of type {kind}")

    def struct(self) -> Struct:
        fields: Struct = {}
        number = 0
        while head := self.byte():
            number = number + (head >> 4) if head >> 4 else self.signed()
            fields[number] = (head & 15, self.value(head & 15))
        return fields


def thrift_struct(data: bytes) -> Struct:
    """The fields of the struct that ``data`` holds."""
    return _Reader(data).struct()


def _put_varint(out: bytearray, value: int) -> None:
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)


def _put_signed(out: bytearray, value: int) -> None:
    _put_varint(out, value << 1 if value >= 0 else (-value << 1) - 1)


def _put_value(out: bytearray, kind: int, value: Any) -> None:
    if kind == _BYTE:
        out.append(value)
    elif kind < _DOUBLE:
        _put_signed(out, value)
    elif kind == _DOUBLE:
        out += value
    elif kind == _BINARY:
        _put_varint(out, len(value))
        out += value
    elif kind in (_LIST, _SET):
        of, items = value
        if len(items) < 15:
            out.append(len(items) << 4 | of)
        else:
            out.append(0xF0 | of)
            _put_varint(out, len(items))
        if of in (_TRUE, _FALSE):
            out += bytes(items)
        else:
            for item in items:
                _put_value(out, of, item)
    else:
        _put_struct(out, value)


def _put_struct(out: bytearray, fields: Struct) -> None:
    last = 0
    for number, (kind, value) in sorted(fields.items()):
        if kind in (_TRUE, _FALSE):
            kind = _TRUE if value else _FALSE
        if 0 < number - last < 16:
            out.append((number - last) << 4 | kind)
        else:
            out.append(kind)
            _put_signed(out, number)
        if kind not in (_TRUE, _FALSE):
            _put_value(out, kind, value)
        last = number
    out.append(0)


def thrift_bytes(fields: Struct) -> bytes:
    """``thrift_struct`` undone."""
    out = bytearray()
    _put_struct(out, fields)
    return bytes(out)


# --------------------------------------------------------------------------
# One column of a row group

_MAGIC = b"PAR1"
# FileMetaData, RowGroup, ColumnChunk, ColumnMetaData (parquet.thrift)
_NUM_ROWS, _ROW_GROUPS = 3, 4
_COLUMNS, _BYTES, _GROUP_ROWS, _GROUP_OFFSET, _COMPRESSED, _ORDINAL = 1, 2, 3, 5, 6, 7
_CHUNK_OFFSET, _CHUNK_META = 2, 3
# data, index and dictionary page, bloom filter
_PAGE_OFFSETS = (9, 10, 11, 14)

# pyarrow gives up a dictionary at this size, and writes the rest of the
# column without one
_DICTIONARY_BYTES = 1 << 20
_SAMPLE = 1 << 14


def _footer(file: pa.Buffer) -> tuple[int, Struct]:
    """Where the footer of a Parquet file in memory starts, and its fields."""
    end = file.size - 8
    length = int.from_bytes(file[end : end + 4].to_pybytes(), "little")
    return end - length, thrift_struct(file[end - length : end].to_pybytes())


def _repeats(column: pa.ChunkedArray) -> bool:
    """Whether a dictionary of ``column`` is worth making: not when a sample
    of its rows has so few repeats that the dictionary would outgrow
    ``_DICTIONARY_BYTES``, or take about as much as the values. Building it
    only to give it up took half of the encoding time of such columns."""
    kind = column.type
    if pa.types.is_primitive(kind) or pa.types.is_decimal(kind):
        width = kind.bit_width / 8
    elif (
        is_text_type(kind) or pa.types.is_binary(kind) or pa.types.is_large_binary(kind)
    ):
        width = 0
    else:
        return True
    n = len(column)
    if n <= _SAMPLE:
        return True
    sample = column.take(np.arange(0, n, n // _SAMPLE)).drop_null()
    if not len(sample):
        return True
    width = width or 4 + pc.sum(pc.binary_length(sample)).as_py() / len(sample)
    values = min(_DICTIONARY_BYTES / width, 0.6 * (n - column.null_count))
    # the distinct rows expected in a sample of a column of that many values
    expected = values * -np.expm1(-len(sample) / values)
    return bool(pc.count_distinct(sample).as_py() < 1.005 * expected)


def _encoded(
    table: pa.Table, compression: Codec, dictionary: bool
) -> tuple[pa.Buffer, list[Struct], int]:
    """The column of ``table`` as the bytes of its chunk (one for each leaf
    of a nested column, one after the other), their footer entries as
    if they followed ``_MAGIC``, and the size before compression."""
    out = pa.BufferOutputStream()
    with pq.ParquetWriter(
        out,
        table.schema,
        compression=compression,
        use_dictionary=dictionary,
        store_schema=False,
    ) as writer:
        writer.write_table(table, row_group_size=len(table))
    file = out.getvalue()
    end, footer = _footer(file)
    (group,) = footer[_ROW_GROUPS][1][1]
    chunks = group[_COLUMNS][1][1]
    size = end - len(_MAGIC)
    return file.slice(len(_MAGIC), size), chunks, group[_BYTES][1]


def _moved(chunks: list[Struct], by: int) -> None:
    """Add ``by`` to the offsets in the footer entries of column chunks."""

    def move(fields: Struct, number: int) -> None:
        kind, offset = fields.get(number, (0, 0))
        if offset > 0:
            fields[number] = (kind, offset + by)

    for chunk in chunks:
        # (writers that follow the format leave it 0)
        move(chunk, _CHUNK_OFFSET)
        for number in _PAGE_OFFSETS:
            move(chunk[_CHUNK_META][1], number)


# --------------------------------------------------------------------------
# The file

# pyarrow's own limit
_MAX_GROUP_ROWS = 1 << 26
# Batches of fewer rows wait for more
_MIN_GROUP_ROWS = 1 << 18
# A column's repeats are looked at again every so many row groups (the look
# takes about a third of the time to encode a small group)
_LOOK_AGAIN = 8


def _open(path: Target) -> pa.NativeFile:
    """An output stream for a path, a URI that Arrow knows or a file object."""
    if hasattr(path, "write"):
        return path if isinstance(path, pa.NativeFile) else pa.PythonFile(path, "w")
    return create(os.fspath(path))


class WiderTypes(Exception):
    """Raised by ``ParquetSink.write`` for floats in a column that the file has
    as whole numbers: a division is floats from the first batch on that has a
    divisor of zero. Also for the first values of a column of objects, which
    has no type before, and for ``Decimal`` objects with more digits than the
    first had. ``schema``: that of the file with room for both, to write it
    again from the start."""

    def __init__(self, schema: pa.Schema) -> None:
        super().__init__(
            "a column of whole numbers has floats in a later batch, one without a "
            "value has the first, or one of decimals has more digits"
        )
        self.schema = schema


# the most digits of a ``decimal128``
_MOST_DIGITS = 38


def with_room(schema: pa.Schema, later: pa.Schema) -> pa.Schema:
    """``schema`` with the columns of whole numbers that ``later`` has as
    floats in a type for both, those without a value in the type of ``later``,
    and those of decimals with all the digits that a decimal may have (so only
    more places after the point write the file once more)."""
    fields = list(schema)
    changed: dict[str, dict[str, Any]] = {}
    known = {}
    if b"pandas" in (later.metadata or {}):
        about = json.loads(later.metadata[b"pandas"])
        known = {column["field_name"]: column for column in about["columns"]}
    for i, (field, other) in enumerate(zip(schema, later, strict=True)):
        if pa.types.is_integer(field.type) and pa.types.is_floating(other.type):
            both = np.result_type(
                field.type.to_pandas_dtype(), other.type.to_pandas_dtype()
            )
            fields[i] = field.with_type(pa.from_numpy_dtype(both))
            changed[field.name] = {"pandas_type": both.name, "numpy_type": both.name}
        elif pa.types.is_null(field.type) and not pa.types.is_null(other.type):
            fields[i] = other
            changed[field.name] = known.get(field.name, {})
        elif pa.types.is_decimal128(field.type) and pa.types.is_decimal128(other.type):
            scale = max(field.type.scale, other.type.scale)
            fields[i] = field.with_type(pa.decimal128(_MOST_DIGITS, scale))
            changed[field.name] = {
                "metadata": {"precision": _MOST_DIGITS, "scale": scale}
            }
    metadata = dict(schema.metadata or {})
    if changed and b"pandas" in metadata:
        about = json.loads(metadata[b"pandas"])
        for column in about["columns"]:
            column.update(changed.get(column["field_name"], {}))
        metadata[b"pandas"] = json.dumps(about).encode()
    return pa.schema(fields, metadata)


def with_types_of(
    rows: pa.Schema, schema: pa.Schema, held: Mapping[str, pa.DataType]
) -> pa.Schema:
    """``schema``, made from a frame without rows, with the types of the columns that
    ``rows`` has. (Objects have a type by their values.) The others among ``held`` are
    dates or decimals of those types."""
    metadata = dict(schema.metadata or {})
    pandas_types = json.loads(metadata[b"pandas"])
    found = json.loads((rows.metadata or {})[b"pandas"])["columns"]
    of_rows = {column["name"]: column for column in found}
    columns = pandas_types["columns"]
    for i, column in enumerate(columns):
        if column["name"] in of_rows:
            columns[i] = of_rows[column["name"]]
        elif column["name"] in held:
            column.update(_of_objects(held[column["name"]]))
    metadata[b"pandas"] = json.dumps(pandas_types).encode()
    fields = []
    for field in schema:
        if field.name in of_rows:
            field = rows.field(field.name)
        elif field.name in held:
            field = field.with_type(held[field.name])
        fields.append(field)
    return pa.schema(fields, metadata)


def _of_objects(kind: pa.DataType) -> dict[str, object]:
    """What Arrow notes for pandas about a column of dates or of decimals."""
    if pa.types.is_decimal(kind):
        digits = {"precision": kind.precision, "scale": kind.scale}
        return {"pandas_type": "decimal", "numpy_type": "object", "metadata": digits}
    return {"pandas_type": "date", "numpy_type": "object"}


def _in_types(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """``table`` with the columns in the types of ``schema``."""
    return pa.table(
        [
            # (a whole number too large for a float is rounded, as NumPy does)
            column.cast(
                field.type,
                safe=not (
                    pa.types.is_integer(column.type)
                    and pa.types.is_floating(field.type)
                ),
            )
            for column, field in zip(table.columns, schema, strict=True)
        ],
        schema=schema,
    )


class ParquetSink:
    """A Parquet file written from tables in turn, in the types of ``schema`` or
    else of the first.

    Tables wait for encoding, and encoded columns for those before them,
    while together they take at most ``limit`` bytes (one row group always
    may); ``write`` blocks until they do. A thread writes the encoded
    columns in order. Used as a context manager: when its block raises,
    the file is left without a footer, so nothing reads it as complete.
    """

    def __init__(
        self,
        path: Target,
        *,
        compression: Codec = "snappy",
        row_group_size: int = 1 << 20,
        limit: int | None = None,
        schema: pa.Schema | None = None,
    ) -> None:
        self.path = path
        self._wanted = schema
        self.compression = compression
        self.group_rows = min(row_group_size, _MAX_GROUP_ROWS)
        self.limit = limit
        self.schema: pa.Schema | None = None
        # those written, once the file is complete
        self.rows = 0
        self._pool = shared_pool("lazy-sink")
        self._held: list[pa.Table] = []
        self._groups: queue.Queue[tuple[int, int, deque[Future[Any]]] | None] = (
            queue.Queue()
        )
        # the row groups started, and whether a dictionary of each column paid
        self._started = 0
        self._dictionary: dict[int, bool] = {}
        self._waiting = 0
        self._room = threading.Condition()
        self._failed: BaseException | None = None

    def _start(self, schema: pa.Schema) -> None:
        # a file without rows, for its schema and as a check of the options
        empty = pa.BufferOutputStream()
        pq.ParquetWriter(empty, schema, compression=self.compression).close()
        self._footer = _footer(empty.getvalue())[1]
        self._file = _open(self.path)
        self.schema = schema
        self._thread = threading.Thread(target=self._write_out, name="lazy-sink-file")
        self._thread.start()

    def write(self, table: pa.Table, schema: pa.Schema | None = None) -> None:
        """Add the rows of ``table`` to the file. A column that ``schema``
        has as text may be a dictionary of it, which saves encoding it."""
        if schema is None:
            schema = table.schema
        if self.schema is None:
            self._start(self._wanted or schema)
        assert self.schema is not None
        if schema != self.schema:
            try:
                table = _in_types(table, self.schema)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                wider = with_room(self.schema, schema)
                if wider.equals(self.schema):
                    raise
                raise WiderTypes(wider) from None
        if self._held and self._held[0].schema != table.schema:
            self._encode_held()
        for start in range(0, len(table), self.group_rows):
            self._held.append(table.slice(start, self.group_rows))
            rows = sum(map(len, self._held))
            if rows > self.group_rows:
                *before, last = self._held
                self._held = before
                self._encode_held()
                self._held = [last]
                rows = len(last)
            if rows >= min(_MIN_GROUP_ROWS, self.group_rows) or (
                self.limit is not None
                and sum(t.nbytes for t in self._held) > self.limit // 2
            ):
                self._encode_held()

    def _encode_held(self) -> None:
        """Start on the row group of the tables held."""
        if not self._held:
            return
        # (metadata of the batches may differ)
        table = pa.concat_tables([t.replace_schema_metadata(None) for t in self._held])
        # (the writer takes one dictionary a column chunk)
        table = table.unify_dictionaries()
        self._held = []
        size = table.nbytes
        with self._room:
            self._room.wait_for(
                lambda: (
                    self._failed is not None
                    or not self._waiting
                    or self.limit is None
                    or self._waiting + size <= self.limit
                )
            )
            if self._failed is not None:
                raise self._failed
            self._waiting += size
        columns = deque(
            self._pool.submit(
                self._encode, i, table.select([i]), self._started % _LOOK_AGAIN == 0
            )
            for i in range(table.num_columns)
        )
        self._started += 1
        self._groups.put((len(table), size, columns))

    def _encode(
        self, i: int, table: pa.Table, look: bool
    ) -> tuple[pa.Buffer, list[Struct], int]:
        """Column ``i`` of a row group as ``_encoded`` gives it."""
        dictionary = None if look else self._dictionary.get(i)
        if dictionary is None:
            dictionary = self._dictionary[i] = _repeats(table.column(0))
        return _encoded(table, self.compression, dictionary)

    def _write_out(self) -> None:
        """Write the row groups in turn as their columns are encoded."""
        at = 0
        rows = 0
        groups: list[Struct] = []

        def put(data: pa.Buffer | bytes) -> None:
            nonlocal at
            self._file.write(data)
            at += len(data)

        try:
            put(_MAGIC)
            while (group := self._groups.get()) is not None:
                n, size, columns = group
                start, whole = at, 0
                entries: list[Struct] = []
                while columns:
                    data, chunks, nbytes = columns.popleft().result()
                    _moved(chunks, at - len(_MAGIC))
                    put(data)
                    del data
                    entries += chunks
                    whole += nbytes
                fields: Struct = {
                    _COLUMNS: (_LIST, (_STRUCT, entries)),
                    _BYTES: (_I64, whole),
                    _GROUP_ROWS: (_I64, n),
                    _GROUP_OFFSET: (_I64, start),
                    _COMPRESSED: (_I64, at - start),
                }
                if len(groups) < 1 << 15:
                    fields[_ORDINAL] = (_I16, len(groups))
                groups.append(fields)
                rows += n
                with self._room:
                    self._waiting -= size
                    self._room.notify_all()
            if self._complete:
                self._footer[_NUM_ROWS] = (_I64, rows)
                self._footer[_ROW_GROUPS] = (_LIST, (_STRUCT, groups))
                footer = thrift_bytes(self._footer)
                put(footer)
                self.rows = rows
                put(len(footer).to_bytes(4, "little"))
                put(_MAGIC)
        except BaseException as error:  # raised by write or __exit__
            with self._room:
                self._failed = error
                self._room.notify_all()

    _complete = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self.schema is None:
            return
        try:
            if error is None:
                self._encode_held()
                self._complete = True
        finally:
            self._groups.put(None)
            self._thread.join()
            while not self._groups.empty():  # (left by a failure)
                for future in (self._groups.get() or (0, 0, ()))[2]:
                    future.cancel()
            if not hasattr(self.path, "write"):
                self._file.close()
        if error is None and self._failed is not None:
            raise self._failed
