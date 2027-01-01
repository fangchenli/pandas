"""
Some parts of a CSV source, cut at the ends of lines.

A CSV file has no row groups and no schema. A reader that starts in the
middle has to know the column names, the types that the start of the file
gives them, and that it does not start inside a quoted value:

- ``CSVPieces.split`` cuts files after a line break, by size.
- A part of a file is read with the types that the engine infers from the
  first block of that file. A later value that is not of its type, for which
  the engine would find another one, raises ``NotImplementedError``.
- A NumPy integer or bool column with a missing value anywhere is another
  type everywhere. The first block shows most of them; for the others the
  reader raises ``ColumnHasNulls``, and the source has to be planned again.
- Whoever reads a part checks that no quoted value is open at its end. If
  that holds for every part, no cut was inside one. Files where that cannot
  be told raise ``NotImplementedError``.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
import itertools
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    TypeAlias,
)

import numpy as np
import pyarrow as pa
from pyarrow import csv

from pandas.lazy.backends.convert import csv_convert_options
from pandas.lazy.backends.csv_reader import COMPRESSED
from pandas.lazy.backends.parquet_files import kept
from pandas.lazy.files import (
    arrow_input,
    file_size,
    csv_files_at,
    filesystem_of,
    is_file,
    is_url,
    on_each,
    open_lines,
    read_range,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    # those of a query, or all
    Columns: TypeAlias = tuple[str, ...] | None
    Rows: TypeAlias = pa.RecordBatch | pa.Table

# smaller files are read in one go
MIN_BYTES_TO_CUT = 1 << 20
# larger parts are read block by block, which uses less memory and one core
MAX_BYTES_AT_ONCE = 1 << 30
_CHUNK = 1 << 24


class ColumnHasNulls(NotImplementedError):
    """Integer or bool columns that were planned without missing values."""

    def __init__(self, message: str, path: str, columns: frozenset[str]) -> None:
        # all of them, for pickle
        super().__init__(message, path, columns)
        self.path = path
        self.columns = columns

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True)
class CSVFormat:
    """How to read the files of a source."""

    sep: str
    header: bool
    skip_rows: int
    # the engine infers types from the first block
    block_size: int

    def read(self, file: str, columns: Columns) -> Iterator[Rows]:
        """The rows of a whole file."""
        if file_size(file) > MAX_BYTES_AT_ONCE:
            yield from csv.open_csv(
                arrow_input(file), *self.options(columns, self.block_size)
            )
        else:
            yield csv.read_csv(arrow_input(file), *self.options(columns))

    def first_block(self, file: str) -> pa.Table:
        """The rows of the first block, with the types they give the file."""
        return self.first_rows(file, uneven=False)[1]

    def first_rows(
        self, file: str, columns: Columns = None, uneven: bool = True
    ) -> tuple[int, pa.Table]:
        """The bytes of the first block, and its rows. Rows with too few or too many
        values are left out if ``uneven``, else they raise."""
        if is_url(file) and not file.lower().endswith(COMPRESSED):
            block = read_range(file, 0, min(self.block_size, file_size(file)))
            block = block.to_pybytes()
        else:
            with _stream(file) as stream:
                block = stream.read(self.block_size)
        if len(block) == self.block_size:
            block = block[: block.rfind(b"\n") + 1] or block
        read, parse, convert = self.options(columns)
        if uneven:
            parse.invalid_row_handler = lambda row: "skip"
        rows = csv.read_csv(pa.BufferReader(block), read, parse, convert)
        return len(block), rows

    def read_part(
        self, part: FilePart, columns: Columns, schema: pa.Schema
    ) -> Iterator[Rows]:
        """The lines between two offsets. The first line of the file with
        values is not before them."""
        assert part.start is not None and part.stop is not None
        at_once = part.size <= MAX_BYTES_AT_ONCE
        if at_once and is_url(part.file):
            # (read once, although it is looked at twice)
            data = read_range(part.file, part.start, part.stop)
            line_breaks = _check_quotes(
                part.file, pa.BufferReader(data), part.size, self.sep
            )
            stream = pa.BufferReader(data)
        else:
            with open_lines(part.file) as lines:
                lines.seek(part.start)
                line_breaks = _check_quotes(part.file, lines, part.size, self.sep)
            stream = _bytes_of(part)
        read, parse, convert = self.options(
            columns, None if at_once else self.block_size
        )
        read.column_names = schema.names
        read.skip_rows = 0
        read.autogenerate_column_names = False
        parse.newlines_in_values = line_breaks
        convert.column_types = schema
        if at_once:
            yield csv.read_csv(stream, read, parse, convert)
        else:
            yield from csv.open_csv(stream, read, parse, convert)

    def options(
        self, columns: Columns = None, block_size: int | None = None
    ) -> tuple[csv.ReadOptions, csv.ParseOptions, csv.ConvertOptions]:
        read = csv.ReadOptions(
            skip_rows=self.skip_rows,
            autogenerate_column_names=not self.header,
            block_size=block_size,
        )
        convert = csv_convert_options()
        if columns:
            convert.include_columns = list(columns)
        return read, csv.ParseOptions(delimiter=self.sep), convert

    def first_values(self, file: str) -> int:
        """The offset of the first line after the header."""
        with open_lines(file) as lines:
            for _ in range(self.skip_rows):
                lines.readline()
            if not self.header:
                return lines.tell()
            # pyarrow ignores empty lines
            while (line := lines.readline()) and not line.strip(b"\r\n"):
                pass
            return lines.tell()


@dataclass(frozen=True)
class FilePart:
    """The lines of ``file`` between two offsets, or all of it."""

    file: str
    size: int
    start: int | None = None
    stop: int | None = None


@dataclass(frozen=True)
class CSVPieces:
    """Parts of files to read, in reading order.

    Parameters
    ----------
    parts : tuple of FilePart
    format : CSVFormat
    first : pyarrow.Schema
        What the engine infers for ``first_file``.
    first_file : str
    null_columns : frozenset of str
        The columns that are known to have a missing value.
    """

    parts: tuple[FilePart, ...]
    format: CSVFormat
    first: pa.Schema
    first_file: str
    null_columns: frozenset[str]

    def ranges(self) -> list[tuple[str, int, int]]:
        """The files with the offsets of the lines to read."""
        return [
            (part.file, self.format.first_values(part.file), part.size)
            if part.start is None or part.stop is None
            else (part.file, part.start, part.stop)
            for part in self.parts
        ]

    def split(self, n: int) -> list[CSVPieces]:
        """``n`` parts of about equal size, each a run of consecutive lines.
        A part is empty when there is too little to divide."""
        total = max(sum(part.size for part in self.parts), 1)
        shares: list[list[FilePart]] = [[] for _ in range(n)]
        starts = itertools.accumulate((part.size for part in self.parts), initial=0)

        def divided(at: tuple[FilePart, int]) -> list[tuple[int, FilePart]]:
            part, before = at
            size = part.size
            if size < MIN_BYTES_TO_CUT or part.file.lower().endswith(COMPRESSED):
                return [(min((2 * before + size) * n // (2 * total), n - 1), part)]
            wanted = [total * i // n - before for i in range(n + 1)]
            return [
                (i, FilePart(part.file, stop - start, start, stop))
                for i, start, stop in self._cut(part.file, size, wanted)
            ]

        parts = list(zip(self.parts, starts, strict=False))
        at_url = bool(parts) and is_url(self.parts[0].file)
        for pieces in on_each(divided, parts, at_url):
            for i, piece in pieces:
                shares[i].append(piece)
        return [replace(self, parts=tuple(share)) for share in shares]

    def _cut(
        self, file: str, size: int, wanted: list[int]
    ) -> Iterator[tuple[int, int, int]]:
        """The number, start and stop of the parts of ``file``, where part
        ``i`` begins at the first line from ``wanted[i]`` on."""
        first = self.format.first_values(file)
        with open_lines(file) as lines:

            def line_from(at: int) -> int:
                if at <= first:
                    return first
                if at >= size:
                    return size
                lines.seek(at - 1)
                lines.readline()
                return lines.tell()

            starts = [line_from(at) for at in wanted]
        for i, (start, stop) in enumerate(itertools.pairwise(starts)):
            if start < stop:
                yield i, start, stop

    def batches(self, columns: Columns = None) -> Iterator[tuple[str, Rows]]:
        """The rows, and the file they are from."""
        for part in self.parts:
            try:
                for rows in self._read(part, columns):
                    yield part.file, rows
            except pa.ArrowInvalid as error:
                # an error in the file, or a value that is not of the type
                # that the first block has, or a cut inside a quoted value
                # that the reader of another part will find
                raise NotImplementedError(
                    f"a part of {part.file} that cannot be read: {error}"
                ) from error

    def _read(self, part: FilePart, columns: Columns) -> Iterator[Rows]:
        if part.start is None:
            return self.format.read(part.file, columns)
        schema = self.first
        if part.file != self.first_file:
            schema = self.format.first_block(part.file).schema
        return self.format.read_part(part, columns, schema)


def find_csv_pieces(
    path: str, format: CSVFormat, null_columns: frozenset[str] = frozenset()
) -> CSVPieces | None:
    """All of the CSV file or glob ``path``, in the order a scan reads it.
    None when it cannot be divided."""
    try:
        files = csv_files_at(path)
    except FileNotFoundError:
        return None
    if not all(map(is_file, files)):
        return None

    def first() -> tuple[pa.Schema, frozenset[str]]:
        block = format.first_block(files[0])
        return block.schema, columns_with_nulls(block)

    try:
        schema, nulls = kept(f"first block {format}", files[:1], first)
    except pa.ArrowInvalid:
        # the engine says what is wrong with it
        return None
    names = schema.names
    if len(set(names)) < len(names) or any("\n" in name for name in names):
        return None
    null_columns |= nulls
    parts = tuple(FilePart(file, file_size(file)) for file in files)
    return CSVPieces(parts, format, schema, files[0], null_columns)


def columns_with_nulls(rows: Rows) -> frozenset[str]:
    return frozenset(
        name
        for name, column in zip(rows.schema.names, rows.columns, strict=True)
        if column.null_count
    )


def _stream(file: str) -> pa.NativeFile:
    """The file from its start on, decompressed."""
    if is_url(file):
        filesystem, inside = filesystem_of(file)
        return filesystem.open_input_stream(inside)
    return pa.input_stream(file)


def _bytes_of(part: FilePart) -> pa.NativeFile:
    """The bytes of a part, as a stream."""
    if is_url(part.file):
        filesystem, inside = filesystem_of(part.file)
        file = filesystem.open_input_file(inside)
    else:
        file = pa.OSFile(part.file)
    return file.get_stream(part.start, part.size)


def _check_quotes(
    file: str, lines: BinaryIO | pa.NativeFile, size: int, sep: str
) -> bool:
    """Raise unless a quoted value that begins in the next ``size`` bytes ends there.
    Returns whether one has a line break in it.

    In lines that start outside of one, quotes alternate between opening and
    closing a value (an escaped quote closes and opens it) as long as those
    that open one are at the start of a value or right after another quote.
    Any other quote is refused, although pyarrow takes it as text.
    """
    starts_value = np.zeros(256, dtype=bool)
    starts_value[[ord(sep), ord("\n"), ord("\r"), ord('"')]] = True
    n_quotes = 0
    line_breaks = False
    last = b"\n"
    while size and (chunk := lines.read(min(_CHUNK, size))):
        size -= len(chunk)
        if b'"' in chunk:
            data = np.frombuffer(last + chunk, dtype=np.uint8)
            quotes = np.flatnonzero(data[1:] == ord('"'))
            opening = quotes[n_quotes % 2 :: 2]
            if not starts_value[data[opening]].all():
                raise NotImplementedError(
                    f"a quote inside of a value in {file}, which is read in parts"
                )
            breaks = np.flatnonzero(data[1:] == ord("\n"))
            before = np.searchsorted(quotes, breaks) + n_quotes
            line_breaks |= bool((before % 2).any())
            n_quotes += len(quotes)
        else:
            # a value may go on for more than a chunk
            line_breaks |= bool(n_quotes % 2) and b"\n" in chunk
        last = chunk[-1:]
    if n_quotes % 2:
        raise NotImplementedError(
            f"a line break inside of a value in {file} where it would be cut"
        )
    return line_breaks
