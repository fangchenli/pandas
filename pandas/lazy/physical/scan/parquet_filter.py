"""
Row groups of a Parquet scan read with the filter's columns first.

A filtered scan decodes the columns its predicate tests, tests them, and
only then reads the other columns, cut to the rows that are kept before
they are converted. A row group that keeps no row never has them read.

A narrow text column (TPC-H's ship modes: seven values) is read as Arrow
dictionary codes. A condition on such columns alone is tested once for each
different value (or combination of them) and looked up by code for the rows,
and the kept rows are the only ones made into text.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
import itertools
import math
import threading
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.numpy.slices import nonzero_rows
from pandas.lazy.backends.parquet_files import reads_as_codes
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import Call
from pandas.lazy.optimize.utils import get_referenced_columns

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.scan.key_filter import KeyFilter

    # The rows of a table that a predicate keeps among those of a mask (all:
    # None), as a mask or as their positions
    Tester = Callable[[pa.Table, Expr, np.ndarray | None], np.ndarray]

# A text column is read as codes when its first row group takes at most this
# many bytes a row before compression: longer means Parquet's writer gave up
# on its dictionary, or that there are many values, and Arrow would hash
# every value to make the codes.
_CODED_MAX_WIDTH = 3.0


def coded_columns(
    metadata: pq.FileMetaData,
    schema: pa.Schema,
    columns: list[str],
    many_values: bool = False,
) -> dict[str, int]:
    """The text columns among ``columns`` that are read as codes, with the
    bytes of their dictionaries in the file (compressed, all row groups).
    ``many_values``: also those whose dictionaries are large."""
    if metadata.num_row_groups == 0:
        return {}
    group = metadata.row_group(0)
    if group.num_rows == 0:
        return {}
    wanted = set(columns)
    out = {}
    for i in range(group.num_columns):
        chunk = group.column(i)
        name = chunk.path_in_schema
        if name not in wanted or name not in schema.names:
            continue
        kind = schema.field(name).type
        if (
            is_text_type(kind)
            and any("DICTIONARY" in e for e in chunk.encodings)
            and _coded_size(chunk, many_values) <= _CODED_MAX_WIDTH * group.num_rows
        ):
            chunks = [
                metadata.row_group(g).column(i) for g in range(metadata.num_row_groups)
            ]
            if all(map(reads_as_codes, chunks)):
                out[name] = sum(map(dictionary_page, chunks))
    return out


def dictionary_page(chunk: pq.ColumnChunkMetaData) -> int:
    """The bytes of a column chunk's dictionary in the file."""
    if not chunk.has_dictionary_page:
        return 0
    return max(chunk.data_page_offset - chunk.dictionary_page_offset, 0)


def _coded_size(chunk: pq.ColumnChunkMetaData, many_values: bool) -> int:
    """The bytes of a column chunk, without its dictionary if ``many_values``."""
    if many_values and dictionary_page(chunk):
        return chunk.total_compressed_size - dictionary_page(chunk)
    return chunk.total_uncompressed_size


# With so few gaps between the rows kept, and so many rows for each, the rows between
# them are not copied. (Of 40 MB of text that takes 20 ms.)
_FEW_GAPS = 256
_ROWS_PER_GAP = 1000


def _taken(table: pa.Table, rows: pa.Array) -> pa.Table:
    """``table`` at the positions ``rows``, in increasing order."""
    n = len(rows)
    if n == 0:
        return table.slice(0, 0)
    first, last = rows[0].as_py(), rows[-1].as_py()
    if last - first + 1 - n > min(_FEW_GAPS, n // _ROWS_PER_GAP):
        return _gathered(table, rows)
    positions = rows.to_numpy()
    ends = np.append(np.flatnonzero(np.diff(positions) != 1) + 1, n)
    starts = np.append(0, ends[:-1])
    return pa.concat_tables(
        table.slice(positions[start].item(), end - start)
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True)
    )


def _gathered(table: pa.Table, rows: pa.Array) -> pa.Table:
    """``table.take(rows)``. Texts of which only empty ones are dropped, as by
    ``URL != ""``, are not copied."""
    columns = [_without_empty(column, rows.to_numpy()) for column in table.columns]
    names = [n for n, c in zip(table.column_names, columns, strict=True) if c is None]
    others = table.select(names).take(rows) if names else None
    return pa.table(
        [
            others.column(name) if c is None and others is not None else c
            for name, c in zip(table.column_names, columns, strict=True)
        ],
        schema=table.schema,
    )


# So many rows tell first whether other texts than empty ones are dropped
_SHARED_TEXT_MIN_ROWS = 1000


def _without_empty(column: pa.ChunkedArray, rows: np.ndarray) -> pa.Array | None:
    """The texts at ``rows``, which increase, in the memory of ``column``; None if these
    are no texts or texts between them are not empty."""
    kind = column.type
    is_large = pa.types.is_large_string(kind)
    if (
        not (is_large or pa.types.is_string(kind))
        or column.num_chunks != 1
        or column.null_count
        or len(rows) < _SHARED_TEXT_MIN_ROWS
    ):
        return None
    texts = column.chunk(0)
    _, offsets, data = texts.buffers()
    width = np.int64 if is_large else np.int32
    ends = np.frombuffer(offsets, width)[texts.offset : texts.offset + len(texts) + 1]
    for n in (_SHARED_TEXT_MIN_ROWS, len(rows)):
        # (each starts where the one before it ends)
        found = np.empty(n + 1, dtype=width)
        ends.take(rows[:n], out=found[:-1], mode="clip")
        found[-1] = ends[rows[n - 1] + 1]
        if not np.array_equal(ends[1:].take(rows[:n]), found[1:]):
            return None
    return pa.Array.from_buffers(kind, len(rows), [None, pa.py_buffer(found), data])


# Conditions on several text columns are tested on each combination of their values
# up to so many
_MOST_COMBINATIONS = 1 << 12


def _as_mask(kept: np.ndarray, n: int) -> np.ndarray:
    """What a ``Tester`` gives for ``n`` rows, as a mask."""
    if kept.dtype == bool:
        return kept
    mask = np.zeros(n, dtype=bool)
    mask[kept] = True
    return mask


def joined(parts: list[IRNode]) -> Expr:
    """``parts`` (at least one) as one condition."""
    node = parts[0]
    for part in parts[1:]:
        node = Call("and_", (node, part))
    return Expr(node)


@dataclass(frozen=True)
class FilterFirst:
    """How the row groups of one file are read and cut.

    ``by_value`` holds the conditions on coded columns, with these; ``by_row``
    the others joined. ``answers`` keeps, for each condition of
    ``by_value``, what it gave for the values seen: the row groups' own
    dictionaries hold the same few in any order."""

    schema: pa.Schema
    columns: list[str]
    coded: list[str]
    by_value: list[tuple[tuple[str, ...], Expr]]
    by_row: Expr | None
    tested: list[str]
    answers: list[dict[tuple[str | None, ...], bool]]
    # Whether a categorical is read: the values of every row group are its
    # categories, so a row group is read whole even when no row is kept
    categorical: bool
    # The coded columns whose codes the caller takes
    keep: frozenset[str] = frozenset()
    # Join keys tested before the conditions
    keys: tuple[KeyFilter, ...] = ()
    # Held while ``answers`` are added, as all threads miss the same ones at first
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def of(
        cls,
        metadata: pq.FileMetaData,
        schema: pa.Schema,
        columns: list[str],
        predicate: Expr | None,
        keep: frozenset[str] = frozenset(),
        keys: tuple[KeyFilter, ...] = (),
    ) -> FilterFirst:
        """``columns`` of a file's rows that ``predicate`` and ``keys`` keep."""
        read = set() if predicate is None else get_referenced_columns(predicate)
        tested = sorted(read)
        coded = list(
            coded_columns(
                metadata, schema, [*columns, *(c for c in tested if c not in columns)]
            )
        )
        by_value, others = [], []
        for part in [] if predicate is None else split_conjuncts(predicate._ir):
            read = get_referenced_columns(Expr(part))
            if read and read <= set(coded) and is_row_wise(part):
                by_value.append((tuple(sorted(read)), Expr(part)))
            else:
                others.append(part)
        answers: list[dict[tuple[str | None, ...], bool]] = [{} for _ in by_value]
        categorical = any(pa.types.is_dictionary(schema.field(c).type) for c in columns)
        return cls(
            schema,
            columns,
            coded,
            by_value,
            joined(others) if others else None,
            tested,
            answers,
            categorical,
            keep,
            keys,
        )

    def read(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        test: Tester,
        use_threads: bool,
        as_mask_from: float | None = None,
    ) -> tuple[pa.Table, np.ndarray] | None:
        """The columns at the kept rows, as the file stores them, and those
        rows' positions; None when no row is kept (see ``categorical``). If at least
        the share ``as_mask_from`` is kept: the columns of all rows, and a mask."""

        read = file.read_row_groups(
            groups,
            columns=list(dict.fromkeys(key.column for key in self.keys)) or self.tested,
            use_threads=use_threads,
        )
        n = read.num_rows
        if n == 0:
            return None
        rows = None
        for key in self.keys:
            mask = key.mask(read.column(key.column))
            rows = mask if rows is None else np.logical_and(rows, mask, out=rows)
        if rows is None or (self.tested and (rows.any() or self.categorical)):
            left = [c for c in self.tested if c not in read.column_names]
            if left:
                more = file.read_row_groups(groups, left, use_threads=use_threads)
                for name, column in zip(left, more.select(left).columns, strict=True):
                    read = read.append_column(name, column)
            rows = self._kept(read, test, rows)
        n_kept = np.count_nonzero(rows) if rows.dtype == bool else len(rows)
        if n_kept == 0 and not self.categorical:
            return None
        found: dict[str, pa.ChunkedArray] = {}
        # (dropped before the others are read: it may be the larger part)
        take = None
        if as_mask_from is not None and n_kept >= as_mask_from * n:
            rows = _as_mask(rows, n)
        else:
            if rows.dtype == bool:
                # (gathering by position is faster than by a mask, dense or not)
                rows = nonzero_rows(rows)
            if n_kept < n:
                take = pa.array(rows)
        read = read.select([c for c in self.columns if c in read.column_names])
        found.update(self._cut(read, take))
        del read
        rest = [c for c in self.columns if c not in found]
        if rest:
            others = file.read_row_groups(groups, columns=rest, use_threads=use_threads)
            found.update(self._cut(others, take))
        table = pa.table({name: found[name] for name in self.columns})
        # (pandas' own note of the types it wrote)
        return table.replace_schema_metadata(self.schema.metadata), rows

    def _kept(
        self, table: pa.Table, test: Tester, mask: np.ndarray | None
    ) -> np.ndarray:
        """The rows kept among those of ``mask`` (all: None), as a mask or as their
        positions."""
        for i, (names, _) in enumerate(self.by_value):
            mask = self._test_by_value(table.select(names), i, test, mask)
        if self.by_row is not None:
            read = sorted(get_referenced_columns(self.by_row))
            return test(self.as_text(table.select(read)), self.by_row, mask)
        assert mask is not None
        return mask

    def _test_by_value(
        self, table: pa.Table, number: int, test: Tester, mask: np.ndarray | None
    ) -> np.ndarray:
        """``mask`` (all rows: None) narrowed to the rows of the coded columns
        ``table`` that a condition keeps, tested on each combination of their values
        (or of missing ones) and looked up by the rows' codes."""
        from pandas._libs.lazy_fused_agg import codes_mask

        names, condition = self.by_value[number]
        batches = table.to_batches()
        values = [
            [[*column.dictionary.to_pylist(), None] for column in batch.columns]
            for batch in batches
        ]
        if len(names) > 1 and any(
            math.prod(map(len, columns)) > _MOST_COMBINATIONS for columns in values
        ):
            return _as_mask(test(self.as_text(table), condition, mask), table.num_rows)
        answers = self.answers[number]
        narrow = mask is not None
        if mask is None:
            mask = np.empty(table.num_rows, dtype=bool)
        at = 0
        for batch, columns in zip(batches, values, strict=True):
            tuples = list(itertools.product(*columns))
            if not all(found in answers for found in tuples):
                with self.lock:
                    self._answer(number, tuples, test)
            kept = np.fromiter((answers[v] for v in tuples), np.uint8, len(tuples))
            codes = None
            for column, found in zip(batch.columns, columns, strict=True):
                # (as in ``product``: the last column's values go round fastest)
                own = column.indices
                if own.null_count:
                    own = own.fill_null(len(found) - 1)
                own = copied_to_numpy(own, "values")
                codes = own if codes is None else codes * np.int32(len(found)) + own
            assert codes is not None
            out = mask[at : at + batch.num_rows].view(np.uint8)
            codes_mask(codes, kept, out, narrow)
            at += batch.num_rows
        return mask

    def _answer(
        self, number: int, tuples: list[tuple[str | None, ...]], test: Tester
    ) -> None:
        """Add to ``answers`` what a condition gives for ``tuples`` of values."""
        names, condition = self.by_value[number]
        answers = self.answers[number]
        new = [found for found in tuples if found not in answers]
        if not new:
            return
        arrays = {
            name: copied_to_arrow(column, "values", type=self.schema.field(name).type)
            for name, column in zip(names, zip(*new, strict=True), strict=True)
        }
        seen = pa.table(arrays, metadata=self.schema.metadata)
        keeps = _as_mask(test(seen, condition, None), len(new))
        answers.update(zip(new, keeps.tolist(), strict=True))

    def _cut(
        self, table: pa.Table, rows: pa.Array | None
    ) -> dict[str, pa.ChunkedArray]:
        """``table`` at the positions ``rows`` (all: None)."""
        if rows is not None and table.num_columns:
            table = _taken(table, rows)
        table = self.as_text(table, self.keep)
        return {name: table.column(name) for name in table.column_names}

    def as_text(self, table: pa.Table, keep: frozenset[str] = frozenset()) -> pa.Table:
        """``table`` with its coded columns, but for ``keep``, in the type the
        file gives."""
        for i, name in enumerate(table.column_names):
            if name in self.coded and name not in keep:
                kind = self.schema.field(name)
                table = table.set_column(i, kind, table.column(i).cast(kind.type))
        return table
