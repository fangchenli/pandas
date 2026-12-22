"""
Some parts of a CSV source, cut at the ends of lines.

A CSV file has no row groups and no schema. A reader that starts in the
middle has to know the column names, the types that the start of the file
gives them, and that it does not start inside a quoted value:

- ``CSVPieces.split`` cuts files after a line break, by size.
- A part of a file is read with the types that the engine infers from the
  first block of that file, as when it reads the whole file.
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
import glob
import itertools
import os
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
from pyarrow import csv

from pandas.lazy.backends.convert import csv_convert_options

if TYPE_CHECKING:
    from collections.abc import Iterator

# smaller files are read in one go
MIN_BYTES_TO_CUT = 1 << 20
# what pyarrow decompresses, by the end of the name
_COMPRESSED = (".gz", ".bz2", ".lz4", ".zst")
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

    def open(self, file: str) -> csv.CSVStreamingReader:
        """A reader of a whole file."""
        return csv.open_csv(
            file,
            read_options=self._read_options(),
            parse_options=self._parse_options(),
            convert_options=csv_convert_options(),
        )

    def first_block(self, file: str) -> pa.Table:
        """The rows that ``open`` infers the types from, with those types.
        ``open`` itself would read ahead."""
        with pa.input_stream(file) as stream:
            block = stream.read(self.block_size)
        if len(block) == self.block_size:
            block = block[: block.rfind(b"\n") + 1] or block
        return csv.read_csv(
            pa.BufferReader(block),
            read_options=self._read_options(),
            parse_options=self._parse_options(),
            convert_options=csv_convert_options(),
        )

    def open_part(
        self, file: str, start: int, stop: int, schema: pa.Schema
    ) -> csv.CSVStreamingReader:
        """A reader of the lines between two offsets. The first line of the
        file with values is not before ``start``."""
        options = csv.ReadOptions(column_names=schema.names, block_size=self.block_size)
        convert = csv_convert_options()
        convert.column_types = schema
        return csv.open_csv(
            pa.OSFile(file).get_stream(start, stop - start),
            read_options=options,
            parse_options=self._parse_options(),
            convert_options=convert,
        )

    def _read_options(self) -> csv.ReadOptions:
        return csv.ReadOptions(
            skip_rows=self.skip_rows,
            autogenerate_column_names=not self.header,
            block_size=self.block_size,
        )

    def _parse_options(self) -> csv.ParseOptions:
        return csv.ParseOptions(delimiter=self.sep)

    def first_values(self, file: str) -> int:
        """The offset of the first line after the header."""
        with open(file, "rb") as lines:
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

    def split(self, n: int) -> list[CSVPieces]:
        """``n`` parts of about equal size, each a run of consecutive lines.
        A part is empty when there is too little to divide."""
        total = max(sum(part.size for part in self.parts), 1)
        shares: list[list[FilePart]] = [[] for _ in range(n)]
        before = 0
        for part in self.parts:
            size = part.size
            if size < MIN_BYTES_TO_CUT or part.file.lower().endswith(_COMPRESSED):
                shares[min((2 * before + size) * n // (2 * total), n - 1)].append(part)
            else:
                wanted = [total * i // n - before for i in range(n + 1)]
                for i, start, stop in self._cut(part.file, size, wanted):
                    shares[i].append(FilePart(part.file, stop - start, start, stop))
            before += size
        return [replace(self, parts=tuple(share)) for share in shares]

    def _cut(
        self, file: str, size: int, wanted: list[int]
    ) -> Iterator[tuple[int, int, int]]:
        """The number, start and stop of the parts of ``file``, where part
        ``i`` begins at the first line from ``wanted[i]`` on."""
        first = self.format.first_values(file)
        with open(file, "rb") as lines:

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

    def batches(self) -> Iterator[tuple[str, pa.RecordBatch]]:
        """The rows, and the file they are from."""
        for part in self.parts:
            if part.start is None or part.stop is None:
                for batch in self.format.open(part.file):
                    yield part.file, batch
                continue
            schema = self.first
            if part.file != self.first_file:
                schema = self.format.first_block(part.file).schema
            _check_quotes(part.file, part.start, part.stop, self.format.sep)
            try:
                reader = self.format.open_part(part.file, part.start, part.stop, schema)
                for batch in reader:
                    yield part.file, batch
            except pa.ArrowInvalid as error:
                # an error in the file, or a cut inside a quoted value that
                # the reader of another part will find
                raise NotImplementedError(
                    f"a part of {part.file} that cannot be read: {error}"
                ) from error


def find_csv_pieces(
    path: str, format: CSVFormat, null_columns: frozenset[str] = frozenset()
) -> CSVPieces | None:
    """All of the CSV file or glob ``path``, in the order a scan reads it.
    None when it cannot be divided."""
    files = sorted(glob.glob(path)) if "*" in path else [path]
    if not files or not all(map(os.path.isfile, files)):
        return None
    block = format.first_block(files[0])
    names = block.schema.names
    if len(set(names)) < len(names) or any("\n" in name for name in names):
        return None
    null_columns |= columns_with_nulls(block)
    parts = tuple(FilePart(file, os.path.getsize(file)) for file in files)
    return CSVPieces(parts, format, block.schema, files[0], null_columns)


def columns_with_nulls(rows: pa.RecordBatch | pa.Table) -> frozenset[str]:
    return frozenset(
        name
        for name, column in zip(rows.schema.names, rows.columns, strict=True)
        if column.null_count
    )


def _check_quotes(file: str, start: int, stop: int, sep: str) -> None:
    """Raise unless a quoted value that begins between two offsets ends there.

    In lines that start outside of one, quotes alternate between opening and
    closing a value (an escaped quote closes and opens it) as long as those
    that open one are at the start of a value or right after another quote.
    Any other quote is refused, although pyarrow takes it as text.
    """
    starts_value = np.zeros(256, dtype=bool)
    starts_value[[ord(sep), ord("\n"), ord("\r"), ord('"')]] = True
    n_quotes = 0
    last = b"\n"
    with open(file, "rb") as lines:
        lines.seek(start)
        while start < stop and (chunk := lines.read(min(_CHUNK, stop - start))):
            start += len(chunk)
            if b'"' in chunk:
                data = np.frombuffer(last + chunk, dtype=np.uint8)
                quotes = np.flatnonzero(data[1:] == ord('"'))
                opening = quotes[n_quotes % 2 :: 2]
                if not starts_value[data[opening]].all():
                    raise NotImplementedError(
                        f"a quote inside of a value in {file}, which is read in parts"
                    )
                n_quotes += len(quotes)
            last = chunk[-1:]
    if n_quotes % 2:
        raise NotImplementedError(
            f"a line break inside of a value in {file} where it would be cut"
        )
