"""
Row groups of a Parquet scan read with the filter's columns first.

A filtered scan decodes the columns its predicate tests, tests them, and
only then reads the other columns, cut to the rows that are kept before
they are converted. A row group that keeps no row never has them read.

A narrow text column (TPC-H's ship modes: seven values) is read as Arrow
dictionary codes. A condition on that column alone is tested once for each
different value and looked up by code for the rows, and the kept rows are
the only ones made into text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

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
            out[name] = _dictionary_bytes(metadata, i)
    return out


def _dictionary_bytes(metadata: pq.FileMetaData, column: int) -> int:
    """The bytes of a column's dictionary pages in the file."""
    return sum(
        _dictionary_page(metadata.row_group(i).column(column))
        for i in range(metadata.num_row_groups)
    )


def _dictionary_page(chunk: pq.ColumnChunkMetaData) -> int:
    if not chunk.has_dictionary_page:
        return 0
    return max(chunk.data_page_offset - chunk.dictionary_page_offset, 0)


def _coded_size(chunk: pq.ColumnChunkMetaData, many_values: bool) -> int:
    """The bytes of a column chunk, without its dictionary if ``many_values``."""
    if many_values and _dictionary_page(chunk):
        return chunk.total_compressed_size - _dictionary_page(chunk)
    return chunk.total_uncompressed_size


def joined(parts: list[IRNode]) -> Expr:
    """``parts`` (at least one) as one condition."""
    node = parts[0]
    for part in parts[1:]:
        node = Call("and_", (node, part))
    return Expr(node)


@dataclass(frozen=True)
class FilterFirst:
    """How the row groups of one file are read and cut.

    ``by_value`` holds the conditions on one coded column each; ``by_row``
    the others joined. ``answers`` keeps, for each condition of
    ``by_value``, what it gave for the values seen: the row groups' own
    dictionaries hold the same few in any order."""

    schema: pa.Schema
    columns: list[str]
    coded: list[str]
    by_value: list[tuple[str, Expr]]
    by_row: Expr | None
    tested: list[str]
    answers: list[dict[str | None, bool]]
    # Whether a categorical is read: the values of every row group are its
    # categories, so a row group is read whole even when no row is kept
    categorical: bool
    # The coded columns whose codes the caller takes
    keep: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        metadata: pq.FileMetaData,
        schema: pa.Schema,
        columns: list[str],
        predicate: Expr,
        keep: frozenset[str] = frozenset(),
    ) -> FilterFirst:
        """``columns`` of a file's rows that ``predicate`` keeps."""
        tested = sorted(get_referenced_columns(predicate))
        coded = list(
            coded_columns(
                metadata, schema, [*columns, *(c for c in tested if c not in columns)]
            )
        )
        by_value, others = [], []
        for part in split_conjuncts(predicate._ir):
            read = get_referenced_columns(Expr(part))
            name = next(iter(read)) if len(read) == 1 else None
            if name in coded and is_row_wise(part):
                by_value.append((name, Expr(part)))
            else:
                others.append(part)
        answers: list[dict[str | None, bool]] = [{} for _ in by_value]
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
        )

    def read(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        test: Tester,
        use_threads: bool,
    ) -> tuple[pa.Table, np.ndarray] | None:
        """The columns at the kept rows, as the file stores them, and those
        rows' positions; None when no row is kept (see ``categorical``)."""
        from pandas.lazy.physical.fused import nonzero_rows

        first = file.read_row_groups(
            groups, columns=self.tested, use_threads=use_threads
        )
        if first.num_rows == 0:
            return None
        rows = self._kept(first, test)
        if rows.dtype == bool:
            # (gathering by position is faster than by a mask, dense or not)
            rows = nonzero_rows(rows)
        if len(rows) == 0 and not self.categorical:
            return None
        rest = [c for c in self.columns if c not in self.tested]
        found: dict[str, pa.ChunkedArray] = {}
        # (dropped before the others are read: it may be the larger part)
        take = None if len(rows) == first.num_rows else pa.array(rows)
        first = first.select([c for c in self.columns if c in self.tested])
        found.update(self._cut(first, take))
        del first
        if rest:
            others = file.read_row_groups(groups, columns=rest, use_threads=use_threads)
            found.update(self._cut(others, take))
        table = pa.table({name: found[name] for name in self.columns})
        # (pandas' own note of the types it wrote)
        return table.replace_schema_metadata(self.schema.metadata), rows

    def _kept(self, table: pa.Table, test: Tester) -> np.ndarray:
        """The rows kept, as a mask or as their positions."""
        mask = None
        for i, (name, condition) in enumerate(self.by_value):
            mask = self._test_by_value(table.column(name), i, condition, test, mask)
        if self.by_row is not None:
            read = sorted(get_referenced_columns(self.by_row))
            return test(self.as_text(table.select(read)), self.by_row, mask)
        assert mask is not None
        return mask

    def _test_by_value(
        self,
        column: pa.ChunkedArray,
        number: int,
        condition: Expr,
        test: Tester,
        mask: np.ndarray | None,
    ) -> np.ndarray:
        """``mask`` (all rows: None) narrowed to the rows of a coded column
        that ``condition`` keeps, tested on each value (and on a missing
        one) and looked up by the rows' codes."""
        from pandas._libs.lazy_fused_agg import codes_mask

        name = self.by_value[number][0]
        kind = self.schema.field(name).type
        answers = self.answers[number]
        narrow = mask is not None
        if mask is None:
            mask = np.empty(len(column), dtype=bool)
        at = 0
        for chunk in column.chunks:
            values = [*chunk.dictionary.to_pylist(), None]
            new = [v for v in values if v not in answers]
            if new:
                keeps = test(
                    pa.table(
                        {name: pa.array(new, kind)}, metadata=self.schema.metadata
                    ),
                    condition,
                    None,
                )
                if keeps.dtype != bool:
                    rows, keeps = keeps, np.zeros(len(new), dtype=bool)
                    keeps[rows] = True
                answers.update(zip(new, keeps.tolist(), strict=True))
            table = np.fromiter((answers[v] for v in values), np.uint8, len(values))
            codes = chunk.indices
            if codes.null_count:
                codes = codes.fill_null(len(values) - 1)
            out = mask[at : at + len(chunk)].view(np.uint8)
            codes_mask(codes.to_numpy(zero_copy_only=False), table, out, narrow)
            at += len(chunk)
        return mask

    def _cut(
        self, table: pa.Table, rows: pa.Array | None
    ) -> dict[str, pa.ChunkedArray]:
        """``table`` at the positions ``rows`` (all: None)."""
        if rows is not None and table.num_columns:
            table = table.take(rows)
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
