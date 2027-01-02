"""
CSV files read by eager pandas' parser, a part of a file per thread.

``read_csv`` splits a large file at line ends and parses the parts on several threads.
Here the parts come out one by one, in the order of the file, so that a query can filter
or group each on the thread that read it, and holds no whole file.

A query is planned with the types that the first block of the first file shows. A part
that does not fit them raises ``OtherTypes``, and the query starts again with types that
fit (``LazyDataFrame._with_types_of``). They are remembered while the file stays as it
is.
"""

from __future__ import annotations

from collections import deque
from functools import partial
import io
import itertools
import mmap
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import numpy as np
import pyarrow as pa
from pyarrow import csv
import pyarrow.compute as pc

from pandas._libs import lib
from pandas.errors import ParserError

from pandas.lazy import file_cache
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.backends.parquet_files import kept
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.fetch import (
    Ahead,
    Fetched,
    Range,
    StoredFile,
)
from pandas.lazy.files import (
    changed_at,
    csv_files_at,
    file_size,
    filesystem_of,
    is_file,
    is_url,
    on_each,
    open_lines,
    read_range,
)
from pandas.lazy.threads import (
    READ_PREFIX,
    LazyPool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
    )
    from concurrent.futures import Future

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.csv_pieces import CSVFormat

# The bytes a thread parses at once. A first part is smaller where the first rows may
# do (a limit), and the next ones grow.
PART_BYTES = 1 << 23
# (at a URL: a few requests side by side)
_URL_PART_BYTES = 1 << 24
# So many parts of files at URLs are cut at a time, each with a small request
_CUT_AT_ONCE = 64
_FIRST_PART_BYTES = 1 << 16
_LAST_PART_BYTES = 1 << 20
# What is read at a place of a sample
_PLACE_BYTES = 1 << 16
# Parts read beyond one per thread, so that no thread waits for the oldest
_READ_AHEAD = 2

# What Arrow decompresses, by the end of the name
COMPRESSED = (".gz", ".bz2", ".lz4", ".zst")

# The types that the parser itself finds
_PLAIN = (pa.int64(), pa.float64(), pa.bool_(), pa.null())
# What a text may be besides text, in the order in which Arrow tries it
_TIME = pa.time32("s")
_IN_TEXT = (
    pa.date32(),
    _TIME,
    pa.timestamp("s"),
    pa.timestamp("ns"),
    # (with an offset from UTC)
    pa.timestamp("s", "UTC"),
    pa.timestamp("ns", "UTC"),
)


class ColumnType(NamedTuple):
    """The type of a column's values, and whether one is missing."""

    type: pa.DataType
    missing: bool = False


class SourceKey(NamedTuple):
    """What a source reads, and how."""

    path: str
    format: CSVFormat
    dtype_backend: str | None


class OtherTypes(Exception):
    """Columns with a value that is not of the type they were planned with."""

    def __init__(self, key: SourceKey, types: dict[str, ColumnType]) -> None:
        super().__init__(key, types)
        self.key = key
        self.types = types


class OtherTypesInPart(NotImplementedError):
    """``OtherTypes`` in some parts of the files. Those who read the others need the
    same types, so the query starts again as a whole."""

    def __init__(self, key: SourceKey, types: dict[str, ColumnType]) -> None:
        super().__init__(key, types)
        self.key = key
        self.types = types

    def __str__(self) -> str:
        return f"columns of {self.key.path} with values of other types: {self.types}"


def source_files(key: SourceKey) -> list[str]:
    """The files that Arrow need not open: those not compressed. Empty when it has
    to."""
    try:
        files = csv_files_at(key.path)
    except FileNotFoundError:
        return []
    if all(map(is_file, files)) and not any(
        file.lower().endswith(COMPRESSED) for file in files
    ):
        return files
    return []


# A start again costs more than a look at the starts of several files, where the source
# has this many bytes
_LOOK_AT_MORE_BYTES = 1 << 28
_FILES_LOOKED_AT = 8


def first_types(key: SourceKey) -> dict[str, ColumnType] | None:
    """The columns of a source, with the types that the first block of its first file
    shows, and those of more files if there is much to read. None when only Arrow can
    read it, or say what is wrong with it."""
    files = source_files(key)
    if not files or not (
        len(key.format.sep) == 1
        and key.format.sep.isascii()
        and key.format.sep not in '"\r\n '
    ):
        return None

    def read() -> dict[str, ColumnType] | None:
        try:
            _, block = key.format.first_rows(files[0])
        except (pa.ArrowInvalid, OSError):
            return None
        names = block.schema.names
        types = {
            name: ColumnType(column.type, bool(column.null_count))
            for name, column in zip(names, block.columns, strict=True)
        }
        if (
            not names
            or len(types) < len(names)
            or column_names(key.format, files[0]) != names
            or not all(t.type in _PLAIN or _is_text(t.type) for t in types.values())
        ):
            return None
        return types

    types = kept(f"first types {key.format}", files[:1], read)
    if (
        types is None
        or len(files) < 2
        or sum(map(file_size, files)) < _LOOK_AT_MORE_BYTES
    ):
        return types
    step = max(len(files) // _FILES_LOOKED_AT, 1)
    more = files[step::step][: _FILES_LOOKED_AT - 1]
    return kept(
        f"types of more files {key.format}",
        [files[0], *more],
        lambda: _with_missing_in(types, key.format, more),
    )


def _with_missing_in(
    types: dict[str, ColumnType], format: CSVFormat, files: list[str]
) -> dict[str, ColumnType]:
    """``types``, with numbers and bools that are missing at the start of ``files``."""

    def first_rows(file: str) -> pa.Table | None:
        try:
            return format.first_rows(file)[1]
        except (pa.ArrowInvalid, OSError):
            return None

    out = types.copy()
    for rows in on_each(first_rows, files, is_url(files[0])):
        if rows is None:
            continue
        for name in types.keys() & set(rows.column_names):
            planned, found = out[name], rows[name]
            # (the rest of a file may be of another type all the same)
            if found.type == planned.type and planned.type in _PLAIN[:3]:
                out[name] = ColumnType(
                    planned.type, planned.missing or bool(found.null_count)
                )
    return out


def column_names(format: CSVFormat, file: str) -> list[str] | None:
    """The names of the columns of a file. None if its header is of several lines, or
    shorter than the first row (which eager pandas takes for an index)."""
    return kept(f"names {format}", [file], lambda: _column_names(format, file))


def names_of_files(format: CSVFormat, files: list[str]) -> dict[str, list[str] | None]:
    """``column_names`` of each file."""
    at_url = bool(files) and is_url(files[0])
    if at_url:
        # (asks for all at once)
        changed_at(files)
    names = on_each(lambda file: column_names(format, file), files, at_url)
    return dict(zip(files, names, strict=True))


def first_values(format: CSVFormat, file: str) -> int:
    """``format.first_values``, looked up once."""
    return kept(f"first values {format}", [file], lambda: format.first_values(file))


def _column_names(format: CSVFormat, file: str) -> list[str] | None:
    with open_lines(file) as lines:
        start = lines.read(first_values(format, file))
        if start.count(b'"') % 2:
            return None
        # (a value of the first row may have line breaks)
        row = lines.readline()
        while row and not row.strip(b"\r\n"):
            row = lines.readline()
        while row.count(b'"') % 2 and (more := lines.readline()):
            row += more

    def uneven(row: csv.InvalidRow) -> str:
        return "error" if row.actual_columns > row.expected_columns else "skip"

    read, parse, convert = format.options()
    parse.invalid_row_handler = uneven
    try:
        rows = csv.open_csv(pa.BufferReader(start + row), read, parse, convert)
    except pa.ArrowInvalid:
        return None
    return rows.schema.names


def known_types(key: SourceKey) -> dict[str, ColumnType]:
    """The types that later rows of a source have shown to be needed."""
    return _known_types(key).copy()


def remember_types(key: SourceKey, types: dict[str, ColumnType]) -> None:
    _known_types(key).update(types)


def _known_types(key: SourceKey) -> dict[str, ColumnType]:
    return kept(f"types {key}", source_files(key), dict)


class _Part(NamedTuple):
    """The lines of ``file`` between two offsets."""

    file: str
    start: int
    stop: int


class CSVReader:
    """Reads ``columns`` of CSV files with the same column ``names``.

    Parameters
    ----------
    key : SourceKey
    files : list of str
    names : dict of str to list of str
        The names of all columns of each file, in its order.
    types : dict of str to ColumnType
        What the columns to read are planned as.
    all_types : bool
        Whether ``OtherTypes`` comes after a look at all rows, with what fits them all.
    ranges : list of (str, int, int), optional
        The lines to read: files with two offsets each. All by default. With them
        ``batches`` raises ``OtherTypesInPart``, and ``NotImplementedError`` for lines
        that cannot be read alone.
    """

    def __init__(
        self,
        key: SourceKey,
        files: list[str],
        names: dict[str, list[str]],
        types: dict[str, ColumnType],
        all_types: bool = False,
        ranges: list[tuple[str, int, int]] | None = None,
    ) -> None:
        self.key = key
        self.files = files
        self.format = key.format
        self.names = names
        self.types = types
        self.nullable = key.dtype_backend is not None
        self.all_types = all_types
        self.ranges = ranges
        # parsers no thread uses at the moment, with their buffers
        self._idle: dict[tuple[str, ...], list[_Parser]] = {}
        self._files_at_url: dict[str, StoredFile] = {}
        self._versions: dict[str, file_cache.Version] | None = None

    def _all_ranges(self) -> Iterator[tuple[str, int, int]]:
        if self.ranges is not None:
            yield from self.ranges
            return
        for file in self.files:
            yield file, first_values(self.format, file), file_size(file)

    def batches[T](
        self, then: Callable[[ArrayDict], T], few: bool = False
    ) -> Generator[T]:
        """``then`` of the rows of each part, computed on the thread that read it, in
        order. ``few``: the first rows may be enough."""
        if self.ranges is None:
            yield from self._batches(then, few)
            return
        try:
            yield from self._batches(then, few)
        except OtherTypes as error:
            # lines that start inside of a quoted value show any types
            for file, start, _ in self.ranges:
                if _in_quotes(file, self.format.first_values(file), start):
                    raise NotImplementedError(
                        f"a line break inside of a value in {file} at a cut"
                    ) from None
            types = {
                name: _for_both(self.types[name], found)
                for name, found in error.types.items()
            }
            raise OtherTypesInPart(self.key, types) from None
        except ParserError as error:
            # the file is wrong, or was cut inside of a quoted value
            raise NotImplementedError(f"a part that cannot be read: {error}") from None

    def _batches[T](
        self, then: Callable[[ArrayDict], T], few: bool = False
    ) -> Generator[T]:
        width = max(thread_count(), 1)
        ahead = Ahead(self._parts(few), self._fetched)
        pending: deque[tuple[_Part, Future[T]]] = deque()

        def read(part: _Part, fetched: Fetched | None = None) -> T:
            return then(self.rows(part, fetched))

        def upcoming() -> tuple[_Part, Future[T]] | None:
            for part, fetched in itertools.islice(
                ahead, width + _READ_AHEAD - len(pending)
            ):
                pending.append((part, pool.submit(read, part, fetched)))
            return pending[0] if pending else None

        def read_on(part: _Part, error: _InsideQuotes) -> T:
            # Joined with the following parts, up to one that ends outside of quotes.
            # What was read of those is thrown away
            n = 1
            while True:
                stop = part.stop
                for _ in range(n):
                    after = upcoming()
                    if after is None or after[0].file != part.file:
                        break
                    pending.popleft()[1].cancel()
                    part = part._replace(stop=after[0].stop)
                if part.stop == stop:
                    raise self._in_file(part, error)
                try:
                    return read(part)
                except _InsideQuotes:
                    n *= 2

        with LazyPool(max_workers=width, thread_name_prefix=READ_PREFIX) as pool:
            other: dict[str, ColumnType] = {}
            try:
                while (first := upcoming()) is not None:
                    pending.popleft()
                    try:
                        try:
                            out = first[1].result()
                        except _InsideQuotes as error:
                            out = read_on(first[0], error)
                    except OtherTypes as error:
                        if not self.all_types:
                            raise
                        for name, type_ in error.types.items():
                            other[name] = _for_both(other.get(name, type_), type_)
                    if not other:
                        yield out
                    if not few:
                        ahead.go_on()
                if other:
                    raise OtherTypes(self.key, other)
            finally:
                ahead.stop()
                for _, future in pending:
                    future.cancel()

    def places(self, n: int) -> Iterator[_Part]:
        """Short parts at ``n`` places, evenly spread over the files."""
        ranges = list(self._all_ranges())
        size = sum(stop - start for _, start, stop in ranges)
        every = max(size // n, _PLACE_BYTES)
        for file, start, end in ranges:
            with open_lines(file) as lines:
                for at in range(start, end, every):
                    if at > start:
                        lines.seek(at - 1)
                        lines.readline()
                        at = lines.tell()
                    lines.seek(min(at + _PLACE_BYTES, end) - 1)
                    lines.readline()
                    if lines.tell() > at:
                        yield _Part(file, at, lines.tell())

    def _parts(self, few: bool) -> Iterator[_Part]:
        size = _FIRST_PART_BYTES if few else PART_BYTES
        if not few and any(map(is_url, self.names)):
            yield from self._parts_at_url(self._all_ranges())
            return
        for file, start, end in self._all_ranges():
            most, least = PART_BYTES, _LAST_PART_BYTES
            with open_lines(file) as lines:
                while start < end:
                    stop = end
                    # (short ones at the end, for the threads to finish together)
                    share = max((end - start) // (2 * thread_count()), least)
                    if end - start > min(size, share):
                        lines.seek(start + min(size, share) - 1)
                        lines.readline()
                        stop = lines.tell()
                    yield _Part(file, start, stop)
                    start = stop
                    size = min(2 * size, most)

    def _parts_at_url(self, ranges: Iterable[tuple[str, int, int]]) -> Iterator[_Part]:
        def wanted() -> Iterator[_Part]:
            for file, start, end in ranges:
                if start >= end:
                    continue
                n = max(round((end - start) / _URL_PART_BYTES), 1)
                cuts = [start + (end - start) * i // n for i in range(n + 1)]
                for a, b in itertools.pairwise(cuts):
                    yield _Part(file, a, b)

        def stop(part: _Part) -> int:
            """The end of the line that the last byte is in."""
            file = self._stored(part.file)
            at, end = part.stop - 1, file.size()
            while at < end - 1:
                few = Range(at, min(at + _PLACE_BYTES, end))
                bytes_ = file.read_and_keep(few).to_pybytes()
                if (found := bytes_.find(b"\n")) >= 0:
                    return at + found + 1
                at += len(bytes_)
            return end

        before = _Part("", 0, 0)
        for some in itertools.batched(wanted(), _CUT_AT_ONCE):
            for part, end in zip(some, on_each(stop, some, at_url=True), strict=True):
                start = before.stop if part.file == before.file else part.start
                before = _Part(part.file, max(start, part.start), end)
                if before.start < end:
                    yield before

    def _stored(self, file: str) -> StoredFile:
        if file not in self._files_at_url:
            if self._versions is None:
                urls = [f for f in self.files if is_url(f)]
                self._versions = file_cache.versions(urls)
            version = self._versions.get(file)
            self._files_at_url[file] = StoredFile(*filesystem_of(file), version)
        return self._files_at_url[file]

    def _fetched(self, part: _Part) -> Fetched | None:
        """The bytes of a part of a file at a URL, on their way."""
        if not is_url(part.file):
            return None
        return Fetched(self._stored(part.file), [Range(part.start, part.stop)])

    def rows(self, part: _Part, fetched: Fetched | None = None) -> ArrayDict:
        """The rows of ``part``, in the types the columns are planned with. ``fetched``:
        its bytes, if they are on their way."""
        names = tuple(self.names[part.file])
        idle = self._idle.setdefault(names, [])
        try:
            parser = idle.pop()
        except IndexError:
            parser = _Parser(names, self.types, self.format.sep, self.nullable)
        try:
            columns = parser.read(part, fetched)
        except _InsideQuotes:
            raise
        except ParserError as error:
            raise self._in_file(part, error) from None
        idle.append(parser)
        other: dict[str, ColumnType] = {}
        for name, planned in self.types.items():
            fitting = _as_planned(columns[name], planned, self.nullable)
            if isinstance(fitting, ColumnType):
                other[name] = fitting
            else:
                columns[name] = fitting
        if other:
            raise OtherTypes(self.key, other)
        return {name: columns[name] for name in self.types}

    @staticmethod
    def _in_file(part: _Part, error: ParserError) -> ParserError:
        """``error``, which counts lines from the start of ``part``, with where that
        is."""
        n_lines = 0
        with open_lines(part.file) as lines:
            left = part.start
            while left and (chunk := lines.read(min(left, 1 << 24))):
                n_lines += chunk.count(b"\n")
                left -= len(chunk)
        return ParserError(f"{part.file}, from line {n_lines + 1} on: {error}")


def _in_quotes(file: str, start: int, stop: int) -> bool:
    """Whether a quoted value that began after ``start`` is open at ``stop``. (True
    may be wrong for quotes inside of values.)"""
    n_quotes = 0
    with open_lines(file) as lines:
        lines.seek(start)
        while start < stop and (chunk := lines.read(min(stop - start, 1 << 24))):
            n_quotes += chunk.count(b'"')
            start += len(chunk)
    return n_quotes % 2 == 1


def _mapped(part: _Part) -> memoryview:
    before = part.start % mmap.ALLOCATIONGRANULARITY
    with open(part.file, "rb") as file:
        pages = mmap.mmap(
            file.fileno(),
            before + part.stop - part.start,
            access=mmap.ACCESS_READ,
            offset=part.start - before,
        )
    return memoryview(pages)[before:]


class _InsideQuotes(ParserError):
    """A part that ends inside of a quoted value."""


class _Parser:
    """Eager pandas' parser of one thread, which keeps its buffers.

    It gives texts (also dates and times) as Arrow strings, the others in the type that
    it finds for them.
    """

    def __init__(
        self,
        names: tuple[str, ...],
        types: dict[str, ColumnType],
        sep: str,
        nullable: bool,
    ) -> None:
        texts = [name for name, type_ in types.items() if _is_text(type_.type)]
        self._make = partial(
            _text_reader, names=list(names), sep=sep, nullable=nullable
        )
        self._new_reader = partial(self._make, columns=list(types), texts=texts)
        self._reader = self._new_reader()
        self._columns = list(types)
        self._names = list(names)

    def read(self, part: _Part, fetched: Fetched | None = None) -> dict[str, ArrayLike]:
        # (mapped, not read: copying it takes a fifth of the time of parsing. The parser
        # lets go of it with the next part)
        if fetched is not None:
            data = memoryview(fetched.buffers()[0]).cast("B")
        elif is_url(part.file):
            data = memoryview(read_range(part.file, part.start, part.stop)).cast("B")
        else:
            data = _mapped(part)
        as_text = self._columns
        try:
            columns = self._parsed(self._reader, data, part)
        except (OverflowError, ParserError) as error:
            if isinstance(error, ParserError):
                if "Too many columns specified" not in str(error):
                    raise
                # no row reaches some column: an error for a choice of columns only
                as_text = self._names
            columns = None
            # (this one keeps the rows it failed on, and would give them again)
            self._reader = self._new_reader()
        if columns is None:
            # (or whole numbers that no integer type holds)
            reader = self._make(columns=as_text, texts=as_text)
            columns = self._parsed(reader, data, part)
            assert columns is not None
        return columns

    @staticmethod
    def _parsed(
        reader: Any, data: memoryview, part: _Part
    ) -> dict[str, ArrayLike] | None:
        engine = reader._engine
        engine._reader.load_buffer(data, strip_bom=part.start == 0)
        engine._first_chunk = True
        try:
            _, _, columns = engine._read_arrays()
        except ParserError as error:
            if "EOF inside string" in str(error):
                raise _InsideQuotes(str(error)) from None
            raise
        if engine._reader.na_left_literal:
            engine._reader.na_left_literal = False
            return None
        out: dict[str, ArrayLike] = {}
        for name, values in columns.items():
            if not isinstance(values, np.ndarray):
                out[name] = one_chunk(values._pa_array)
            elif values.dtype != object:
                out[name] = values
            elif lib.infer_dtype(values, skipna=True) in ("boolean", "empty"):
                out[name] = copied_to_arrow(
                    values, "values", type=pa.bool_(), from_pandas=True
                )
            else:
                return None
        return out


def _text_reader(
    names: list[str],
    sep: str,
    nullable: bool,
    columns: list[str],
    texts: list[str],
) -> Any:
    from pandas.core.dtypes.dtypes import ArrowDtype

    from pandas.io.parsers.readers import TextFileReader

    text = ArrowDtype(pa.large_string())
    reader: Any = TextFileReader(
        io.BytesIO(b""),
        engine="c",
        delimiter=sep,
        header=None,
        names=names,
        usecols=columns if len(columns) < len(names) else None,
        index_col=False,
        dtype=dict.fromkeys(texts, text),
        dtype_backend="pyarrow" if nullable else lib.no_default,
        low_memory=False,
    )
    # (the buffers serve the next part)
    reader._engine._reader.trim_after_read = False
    reader._engine._reader.block_workers = thread_count()
    return reader


def _is_text(type_: pa.DataType) -> bool:
    return type_ == pa.string() or type_ in _IN_TEXT


def _as_planned(
    values: ArrayLike, planned: ColumnType, nullable: bool
) -> ArrayLike | ColumnType:
    """``values`` in the type they are planned as, or one that would fit them."""
    wanted = planned.type
    if isinstance(values, np.ndarray):
        return _numbers_as_planned(values, planned)
    n, read, missing = len(values), values.type, values.null_count
    if missing == n and (
        nullable or planned.missing or wanted in (pa.float64(), pa.null())
    ):
        return pa.nulls(n, wanted)
    if is_text_type(read):
        if wanted == pa.string():
            return values.cast(wanted) if nullable else values
        return _from_text(values, wanted)
    if read == wanted:
        if read == pa.bool_() and missing and not nullable and not planned.missing:
            return _BOOL_OR_MISSING
        return values
    if wanted == pa.null():
        return ColumnType(read, planned.missing or bool(missing))
    if read == pa.bool_() or wanted == pa.bool_():
        return _TEXT
    if wanted == pa.float64():
        return values.cast(wanted, safe=False)
    return ColumnType(pa.float64())


def _numbers_as_planned(
    values: np.ndarray, planned: ColumnType
) -> ArrayLike | ColumnType:
    """``_as_planned`` for NumPy numbers and bools, where NaN is a missing value."""
    wanted, kind = planned.type, values.dtype.kind
    if kind == "b":
        if wanted == pa.bool_():
            return values
        return ColumnType(pa.bool_(), planned.missing) if wanted == pa.null() else _TEXT
    if wanted == pa.bool_():
        if kind != "f" or not np.isnan(values).all():
            return _TEXT
        # (nothing but missing values)
        return pa.nulls(len(values), wanted) if planned.missing else _BOOL_OR_MISSING
    if wanted == pa.null() and not planned.missing and kind in "iu" and len(values):
        # (the first rows are of another file, which has none)
        return ColumnType(pa.int64())
    if wanted in (pa.float64(), pa.null()) or planned.missing:
        # (whole numbers with a missing one are floats too)
        return values.astype(np.float64, copy=False)
    return values if values.dtype == np.int64 else ColumnType(pa.float64())


_TEXT = ColumnType(pa.string())
_BOOL_OR_MISSING = ColumnType(pa.bool_(), True)


def _from_text(values: pa.Array, wanted: pa.DataType) -> pa.Array | ColumnType:
    """Texts as ``wanted``, or the first type after it that fits them all."""
    if wanted == pa.null():
        types: tuple[pa.DataType, ...] = (*_IN_TEXT, pa.float64())
    elif wanted in _IN_TEXT:
        types = _IN_TEXT[_IN_TEXT.index(wanted) :]
    else:
        types = (wanted, pa.float64())
    for type_ in types:
        try:
            out = _time_of_day(values) if type_ == _TIME else values.cast(type_)
        except pa.ArrowInvalid:
            continue
        return out if type_ == wanted else ColumnType(type_)
    return _TEXT


def _time_of_day(values: pa.Array) -> pa.Array:
    """Texts as ``HH:MM`` or ``HH:MM:SS`` (Arrow casts them only with a date)."""
    shortest = pc.min(pc.binary_length(values)).as_py()
    if shortest is not None and shortest < 5:
        raise pa.ArrowInvalid("no time of day")
    day = pa.scalar("1970-01-01", values.type)
    texts = pc.binary_join_element_wise(day, values, pa.scalar(" ", values.type))
    return texts.cast(pa.timestamp("s")).cast(_TIME)


def _for_both(one: ColumnType, other: ColumnType) -> ColumnType:
    """What holds the values of two types."""
    types = {one.type, other.type}
    missing = one.missing or other.missing
    if len(types) == 1:
        return ColumnType(one.type, missing)
    if types <= {pa.int64(), pa.float64()}:
        return ColumnType(pa.float64(), missing)
    dates = {pa.date32(), pa.timestamp("s"), pa.timestamp("ns")}
    in_utc = {pa.timestamp("s", "UTC"), pa.timestamp("ns", "UTC")}
    if types <= dates or types <= in_utc:
        return ColumnType(max(types, key=_IN_TEXT.index), missing)
    return ColumnType(pa.string(), missing)
