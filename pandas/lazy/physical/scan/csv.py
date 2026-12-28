"""The rows of CSV files."""

from __future__ import annotations

from contextlib import closing
from dataclasses import (
    dataclass,
    field,
)
import os
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
from pyarrow import csv
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.chunks import in_one_piece
from pandas.lazy.backends.convert import (
    csv_convert_options,
    eager_csv_nulls,
)
from pandas.lazy.backends.csv_reader import (
    ColumnType,
    CSVReader,
    OtherTypes,
    SourceKey,
    column_names,
    source_files,
)
from pandas.lazy.backends.parquet_files import kept
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
)
from pandas.lazy.csv_pieces import (
    ColumnHasNulls,
    columns_with_nulls,
)
from pandas.lazy.files import (
    arrow_input,
    file_size,
    csv_files_at,
    is_url,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
)
from pandas.lazy.physical.scan.arrays import (
    SAMPLED_GROUPS,
    concat_scanned,
    empty_scanned,
    index_if_read,
    scanned_arrays,
    through_operators,
    whole_read_budget,
)
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.csv_pieces import CSVPieces
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import Schema


# A text of a CSV file is given as codes with at most so many values for each row
_CODED_VALUES = 0.25


@dataclass
class PhysicalCSVScan(PhysicalPlan):
    """
    Physical scan of CSV file(s).

    Supports projection pushdown to minimize I/O. Predicates are applied
    after reading since CSV doesn't support native predicate pushdown.

    Read by eager pandas' parser, a part of the file per thread
    (backends/csv_reader.py), or by Arrow's where only that can: compressed and
    remote files.

    Parameters
    ----------
    path : str
        Path to CSV file(s). Supports local paths and globs.
    schema : Schema
        Output schema (after column pruning if applicable).
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
    predicate : Expr | None
        Filter predicate to apply after reading.
    limit : int | None
        Maximum number of rows to return. Enables early termination.
    sep : str
        Delimiter/separator character.
    header : bool
        Whether the file has a header row.
    skip_rows : int
        Number of rows to skip at the start.
    n_rows : int | None
        Maximum number of rows to read from source.
    pieces : CSVPieces | None
        The parts of the files to read instead of all of ``path``.
    key : SourceKey | None
        What is read, and how.
    types : dict of str to ColumnType, or None
        The types of all columns that the query is planned with; None if only Arrow
        can read the files.
    again : bool
        Whether the query runs again, after rows that these types did not fit.
    batch_ops : tuple of PhysicalPlan
        Operators that work row by row, run on each batch on the thread that read it.
    coded : dict of str to pyarrow.DataType
        Text columns to give as dictionary codes, by the type of their values.
    """

    path: str
    schema: Schema
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    limit: int | None = None
    sep: str = ","
    header: bool = True
    skip_rows: int = 0
    n_rows: int | None = None
    dtype_backend: str | None = None
    pieces: CSVPieces | None = None
    key: SourceKey | None = None
    types: dict[str, ColumnType] | None = None
    again: bool = False
    batch_ops: tuple[PhysicalPlan, ...] = ()
    coded: dict[str, pa.DataType] = field(default_factory=dict)

    @property
    def supports_streaming(self) -> bool:
        return True

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream batches from CSV file(s).

        Supports early termination when a limit is set.

        Yields
        ------
        ArrayDict
            Batches of data from the CSV file(s).
        """
        reader = self._reader()
        if reader is not None:
            yield from self._parsed_batches(reader, context)
            return
        for arrays in self._arrow_batches(context):
            yield through_operators(self.batch_ops, arrays, context)

    def _arrow_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The rows as Arrow reads them."""
        if self.pieces is not None:
            yield from self._piece_batches(self.pieces, context)
            return
        if (
            not context.stop_early
            and not context.streaming_enabled
            and self.reads_whole()
        ):
            yield index_if_read(self._read_whole(context), context)
            return

        paths = csv_files_at(self.path)

        # Configure CSV read options
        read_options = csv.ReadOptions(
            skip_rows=self.skip_rows,
            autogenerate_column_names=not self.header,
            block_size=context.batch_size * 1024,  # Approximate bytes per batch
        )
        parse_options = csv.ParseOptions(delimiter=self.sep)

        rows_yielded = 0
        row_offset = 0

        for file_path in paths:
            # Create streaming reader
            reader = csv.open_csv(
                arrow_input(file_path),
                read_options=read_options,
                parse_options=parse_options,
                convert_options=self._convert_options(),
            )

            for batch in reader:
                batch_len = batch.num_rows
                if batch_len == 0:
                    continue

                # Apply n_rows limit from source
                if self.n_rows is not None:
                    remaining = self.n_rows - rows_yielded
                    if remaining <= 0:
                        return
                    if batch_len > remaining:
                        batch = batch.slice(0, remaining)
                        batch_len = remaining

                # Check limit for early termination
                if self.limit is not None:
                    remaining = self.limit - rows_yielded
                    if remaining <= 0:
                        return
                    if batch_len > remaining:
                        batch = batch.slice(0, remaining)
                        batch_len = remaining

                arrays = scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    row_offset,
                    columns=list(self.columns) if self.columns else None,
                    schema=self.schema,
                )
                context.number_rows()

                yield arrays

                rows_yielded += batch_len
                row_offset += batch_len

                # Early termination check
                if self.limit is not None and rows_yielded >= self.limit:
                    return
                if self.n_rows is not None and rows_yielded >= self.n_rows:
                    return

    def _reader(self) -> CSVReader | None:
        """The reader of the files; None where Arrow has to read them."""
        if self.types is None or self.key is None:
            return None
        files = self._files()
        ranges = None if self.pieces is None else self.pieces.ranges()
        names = {file: column_names(self.key.format, file) for file in files}
        columns = list(self.columns) if self.columns else list(self.types)
        if (not files and ranges is None) or any(
            found is None
            or len(set(found)) < len(found)
            or not set(columns) <= set(found)
            for found in names.values()
        ):
            return None
        types = {name: self.types[name] for name in columns}
        return CSVReader(self.key, files, names, types, self.again, ranges)  # type: ignore[arg-type]

    def _files(self) -> list[str]:
        """The files to read, or to read parts of."""
        if self.pieces is not None:
            return list(dict.fromkeys(part.file for part in self.pieces.parts))
        assert self.key is not None
        return source_files(self.key)

    def _parsed_batches(
        self, reader: CSVReader, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The rows of ``reader``, a batch for each part of a file."""

        def finished(columns: ArrayDict) -> tuple[int, ArrayDict]:
            n = len(next(iter(columns.values())))
            arrays = self._engine_arrays(columns)
            if n and self.batch_ops:
                arrays = through_operators(self.batch_ops, arrays, context)
            return n, arrays

        left = min(
            (n for n in (self.limit, self.n_rows) if n is not None), default=None
        )
        if left is not None and left <= 0:
            return
        row_offset = 0
        few = left is not None or context.stop_early
        with closing(reader.batches(finished, few)) as batches:
            for n, arrays in batches:
                if left is not None and n > left:
                    n = left
                    arrays = {name: arr[:n] for name, arr in arrays.items()}
                if not n:
                    continue
                if context.source_index_read or not arrays:
                    arrays[INDEX_COL_NAME] = np.arange(
                        row_offset, row_offset + n, dtype=np.int64
                    )
                row_offset += n
                context.number_rows()
                yield arrays
                if left is not None:
                    left -= n
                    if not left:
                        return

    def _engine_arrays(self, columns: ArrayDict) -> ArrayDict:
        """What the reader gave, in the types of the schema."""
        fields = self.schema.fields
        arrays: ArrayDict = {}
        others: dict[str, pa.Array] = {}
        for name, values in columns.items():
            arrays[name] = values
            if isinstance(values, np.ndarray):
                if fields[name].numpy_dtype != values.dtype:
                    # (bools of a column that has missing values)
                    arrays[name] = values.astype(fields[name].numpy_dtype)
            elif name in self.coded:
                arrays[name] = pc.dictionary_encode(values)
            elif fields[name].arrow_type != values.type or self.dtype_backend:
                others[name] = values
        if others:
            batch = pa.RecordBatch.from_pydict(others)
            arrays.update(
                scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    0,
                    schema=self.schema,
                    index=False,
                )
            )
        return arrays

    def in_batches(self) -> bool:
        """Whether all rows of the files come from the parser, part by part."""
        return self.limit is None and self.n_rows is None and self._reader() is not None

    def widths(self) -> tuple[float, dict[str, float]]:
        """The bytes of a line, and those of each column's value in memory, on average
        over the first block."""
        assert self.key is not None
        format, files = self.key.format, source_files(self.key)[:1]

        def measure() -> tuple[float, dict[str, float]]:
            n_read, block = format.first_rows(files[0])
            n = max(block.num_rows, 1)
            names = block.schema.names
            sizes = {
                name: column.nbytes / n
                for name, column in zip(names, block.columns, strict=True)
            }
            return max(n_read / n, 1), sizes

        return kept(f"widths {format}", files, measure)

    def file_rows(self) -> int:
        """About the rows of the files, judged by the first block."""
        assert self.key is not None
        if self.pieces is not None:
            size = sum(part.size for part in self.pieces.parts)
        else:
            size = sum(map(file_size, source_files(self.key)))
        return int(size / self.widths()[0])

    def decoded_size(self) -> int:
        """About the bytes the scanned columns take in memory, judged by the first
        block; 0 where Arrow reads the files."""
        if self._reader() is None:
            return 0
        widths = self.widths()[1]
        row = sum(widths[name] for name in self.columns or widths)
        return int(row * self.file_rows())

    def sampled(self, then: Callable[[ArrayDict], ArrayLike]) -> list[ArrayLike]:
        """``then`` of the rows of a few places spread over the files. (A place inside
        of quotes gives other rows, or is left out.)"""
        reader = self._reader()
        assert reader is not None

        def read(part: Any) -> ArrayLike | None:
            try:
                return then(self._engine_arrays(reader.rows(part)))
            except (OtherTypes, ValueError):
                return None

        pool = shared_pool("lazy-sample")
        found = pool.map(read, reader.places(SAMPLED_GROUPS))
        return [values for values in found if values is not None and len(values)]

    def codable(self, names: set[str], limit: int | None) -> dict[str, pa.DataType]:
        """The text columns of ``names`` to give as codes, by their type in the engine:
        those whose values repeat in the first block. With a ``limit`` for the size of
        their dictionaries none, as the file does not tell it."""
        if limit is not None or self.types is None or self.key is None:
            return {}
        texts = [name for name in self.schema.names if name in names]
        texts = [name for name in texts if self.types[name].type == pa.string()]
        if not texts or self._reader() is None:
            return {}
        file = source_files(self.key)[0]
        _, block = self.key.format.first_rows(file, tuple(texts))
        coded = [
            name
            for name in texts
            if pa.types.is_string(block.column(name).type)
            and pc.count_distinct(block.column(name)).as_py()
            <= _CODED_VALUES * block.num_rows
        ]
        empty = scanned_arrays(
            block.select(coded).slice(0, 0),
            self.dtype_backend,
            0,
            schema=self.schema,
            index=False,
        )
        return {name: empty[name].type for name in coded}  # type: ignore[union-attr]

    def _convert_options(self) -> csv.ConvertOptions:
        """read_csv's conversion, parsing only the columns the plan reads."""
        options = csv_convert_options()
        if self.columns:
            options.include_columns = list(self.columns)
        return options

    def reads_whole(self) -> bool:
        """Whether Arrow reads the files in one piece: it parses blocks of
        a file on all cores (``csv.read_csv``), where the streaming reader
        parses one block at a time on one, and the result is converted
        once (a 230 MB file, a group-by of two columns: 1,170 ms -> 250).

        Not with a limit or a row cap, where reading block by block stops
        early, nor for parts of files (a distributed read), nor when the
        files are larger than a share of the machine's memory."""
        if self.limit is not None or self.n_rows is not None or self.pieces:
            return False
        paths = csv_files_at(self.path)
        if is_url(self.path):
            return False
        budget = whole_read_budget()
        if budget is None:
            return True
        try:
            size = sum(os.path.getsize(p) for p in paths)
        except OSError:
            return False
        return size <= budget

    def _read_whole(self, context: ExecutionContext) -> ArrayDict:
        paths = csv_files_at(self.path)
        read_options = csv.ReadOptions(
            skip_rows=self.skip_rows, autogenerate_column_names=not self.header
        )
        parse_options = csv.ParseOptions(delimiter=self.sep)
        tables = [
            csv.read_csv(
                path,
                read_options=read_options,
                parse_options=parse_options,
                convert_options=self._convert_options(),
            )
            for path in paths
        ]
        context.number_rows()
        table = (
            tables[0]
            if len(tables) == 1
            else pa.concat_tables(tables, promote_options="permissive")
        )
        if table.num_rows == 0:
            return empty_scanned(self.schema)
        arrays = scanned_arrays(
            eager_csv_nulls(table, self.dtype_backend),
            self.dtype_backend,
            0,
            columns=list(self.columns) if self.columns else None,
            schema=self.schema,
        )
        return in_one_piece(arrays)

    def _piece_batches(
        self, pieces: CSVPieces, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The rows of ``pieces``. The query was planned with a type for each
        column, which a missing value in one of integers would change."""
        without = frozenset(
            name
            for name in self.schema.names
            if self.dtype_backend is None
            and (dtype := self.schema[name].numpy_dtype) is not None
            and np.dtype(dtype).kind in "iub"
        )
        row_offset = 0
        for file, batch in pieces.batches(self.columns):
            if missing := columns_with_nulls(batch) & without:
                raise ColumnHasNulls(
                    f"missing values in {sorted(missing)} of {file}, "
                    "which the start of the source does not have",
                    self.path,
                    missing,
                )
            if batch.num_rows:
                arrays = scanned_arrays(
                    eager_csv_nulls(batch, self.dtype_backend),
                    self.dtype_backend,
                    row_offset,
                    columns=list(self.columns) if self.columns else None,
                    schema=self.schema,
                )
                yield in_one_piece(arrays)
                context.number_rows()
                row_offset += batch.num_rows

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute and return all data at once.

        For non-streaming execution or when downstream operators need
        all data. Materializes batches from execute_batches() into
        a single ArrayDict.
        """

        if (
            self.pieces is None
            and self.types is None
            and not context.stop_early
            and self.reads_whole()
        ):
            return self._read_whole(context)

        # Collect all batches
        batches = list(self.execute_batches(context))

        if not batches:
            return empty_scanned(self.schema)

        if len(batches) == 1:
            return batches[0]

        return concat_scanned(batches)
