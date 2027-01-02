"""
Parquet columns read late: the filter's columns first, the rest only for
the rows (and row groups) something downstream keeps.

A scan with a predicate used to decode every column of every row and then
filter. When the other columns are wide and few rows match (ClickBench q24:
``SELECT *`` of 105 columns where the URL holds "google", 232 of 2M rows,
then a top-10 by time), almost all of that decoding was thrown away.

Under a top-k, ``PhysicalParquetScan._read_filtered_first`` reads the
predicate's columns, finds the matching row positions, and hands every
other column on as a ``ParquetLateColumn``
(physical/late.py): selecting rows only composes row numbers, and a gather
reads the column for the row groups holding the wanted rows. Columns
selected at the same rows are read together (``gather_together``), so the
final output of a top-k reads its row group once for all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.numpy.distinct import sorted_distinct
from pandas.lazy.backends.parquet_files import group_rows
from pandas.lazy.backends.types import INDEX_COL_NAME
from pandas.lazy.files import is_url
from pandas.lazy.physical.late import (
    LateColumn,
    stats,
)
from pandas.lazy.physical.scan.tasks import (
    few_rows_file,
    fetched_dataset,
)
from pandas.lazy.threads import (
    arrow_use_threads,
    on_threads,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )

# Late reads pay when the columns put off decode to at least this many
# times the predicate's columns.
LATE_MIN_WIDTH = 2

# So few rows are looked for batch by batch, and a row group is read no further than the
# last of them, from this many rows on
_FEW_ROWS = 1000
_FEW_OF_MIN_ROWS = 1 << 17
_BATCH_ROWS = 1 << 14
_COLUMNS_A_TASK = 13


@dataclass(frozen=True)
class _RowGroup:
    fragment: ds.ParquetFileFragment
    row_group: int
    start: int


class ParquetRows:
    """The row groups of a Parquet dataset and how to read some of their
    rows: ``convert`` turns a read Arrow table into engine arrays as the
    scan does."""

    def __init__(
        self,
        groups: list[_RowGroup],
        starts: np.ndarray,
        convert: Callable[[pa.Table, list[str]], ArrayDict],
        scanned: str = "",
    ) -> None:
        # the path of the scan
        self.scanned = scanned
        self.groups = groups
        self.starts = starts
        self.convert = convert
        # the last row selection composed, so that the columns selected at
        # the same rows share one rows array (and are read together)
        self._last: tuple[np.ndarray, ArrayLike, np.ndarray] | None = None

    @classmethod
    def of(
        cls,
        dataset: ds.Dataset,
        convert: Callable[[pa.Table, list[str]], ArrayDict],
        scanned: str = "",
    ) -> ParquetRows:
        groups = []
        starts = []
        at = 0
        for fragment in dataset.get_fragments():
            for group, rows in group_rows(fragment):
                groups.append(_RowGroup(fragment, group, at))
                starts.append(at)
                at += rows
        starts.append(at)
        return cls(groups, np.asarray(starts, dtype=np.int64), convert, scanned)

    @property
    def num_rows(self) -> int:
        return int(self.starts[-1])

    def compose(self, rows: np.ndarray, idx: ArrayLike) -> np.ndarray:
        last = self._last
        if last is not None and last[0] is rows and last[1] is idx:
            return last[2]
        sel = idx if isinstance(idx, np.ndarray) else selection_to_numpy(idx)
        out = rows.take(sel)
        self._last = (rows, idx, out)
        return out

    def read(self, names: list[str], rows: np.ndarray) -> ArrayDict:
        """``names`` at file positions ``rows`` (any order, repeats
        allowed), converted as the scan converts."""
        wanted, inverse = np.unique(rows, return_inverse=True)
        group_of = np.searchsorted(self.starts, wanted, side="right") - 1
        used = sorted_distinct(group_of)
        table = None
        if len(wanted) <= _FEW_ROWS:
            table = self._read_few(names, wanted, group_of, used)
        if table is None:
            table = self._read_groups(names, wanted, group_of, used)
        table = table.take(pa.array(inverse))
        stats["gathered"] += len(names)
        stats["rows"] += len(rows) * len(names)
        arrays = self.convert(table, names)
        arrays.pop(INDEX_COL_NAME, None)
        return arrays

    def _read_groups(
        self, names: list[str], wanted: np.ndarray, group_of: np.ndarray, used: Any
    ) -> pa.Table:
        """The ascending rows ``wanted`` out of the whole row groups ``used``."""
        # the read groups' rows in order, and where each wanted row lands
        sizes = self.starts[used + 1] - self.starts[used]
        offset = np.zeros(len(used), dtype=np.int64)
        np.cumsum(sizes[:-1], out=offset[1:])
        local = wanted - self.starts[group_of] + offset[np.searchsorted(used, group_of)]
        parts = []
        by_fragment: dict[int, tuple[Any, list[int]]] = {}
        for g in used:
            group = self.groups[g]
            key = id(group.fragment)
            if key not in by_fragment:
                by_fragment[key] = (group.fragment, [])
            by_fragment[key][1].append(group.row_group)
        for fragment, row_groups in by_fragment.values():
            parts.append(
                self._fetched(fragment, row_groups, names).to_table(
                    columns=names, use_threads=arrow_use_threads()
                )
            )
        if not parts:  # (no rows are left: the types are still asked for)
            parts.append(self.groups[0].fragment.head(0, columns=names))
        table = parts[0] if len(parts) == 1 else pa.concat_tables(parts)
        return take_sorted(table, local)

    def _fetched(
        self, fragment: ds.ParquetFileFragment, groups: list[int], names: list[str]
    ) -> ds.Dataset | ds.Fragment:
        """Row groups of a file, at a URL with the bytes of the columns ``names``."""
        part = fragment.subset(row_group_ids=groups)
        if not is_url(self.scanned):
            return part
        whole = ds.FileSystemDataset(
            [part],
            fragment.physical_schema,
            fragment.format,
            filesystem=fragment.filesystem,
        )
        return fetched_dataset(whole, names, self.scanned)

    def _read_few(
        self, names: list[str], wanted: np.ndarray, group_of: np.ndarray, used: Any
    ) -> pa.Table | None:
        """As ``_read_groups``, some columns of a row group at a time and no further
        than its last wanted row. None where that is not faster, or the files hold
        other types than the scan has."""
        groups = [self.groups[g] for g in used]
        sizes = self.starts[used + 1] - self.starts[used]
        if not groups or sizes.min() < _FEW_OF_MIN_ROWS:
            return None
        schema = pa.schema([groups[0].fragment.physical_schema.field(n) for n in names])
        for group in groups:
            fragment = group.fragment
            stored = fragment.metadata.schema.to_arrow_schema()
            if fragment.buffer is not None or not all(
                n in kinds.names and kinds.field(n).type.equals(schema.field(n).type)
                for kinds in (stored, fragment.physical_schema)
                for n in names
            ):
                return None

        n_tasks = -(-len(names) // _COLUMNS_A_TASK)

        def rows_of(task: tuple[int, int]) -> pa.Table:
            at, first = task
            group = groups[at]
            local = wanted[group_of == used[at]] - group.start
            columns = names[first::n_tasks]
            file = few_rows_file(group.fragment, group.row_group, columns, self.scanned)
            found = []
            start = 0
            for batch in file.iter_batches(
                _BATCH_ROWS,
                [group.row_group],
                columns,
                use_threads=False,
            ):
                lo, hi = np.searchsorted(local, (start, start + batch.num_rows))
                if hi > lo:
                    found.append(batch.take(pa.array(local[lo:hi] - start)))
                start += batch.num_rows
                if hi == len(local):
                    break
            return pa.Table.from_batches(found)

        tasks = [(at, first) for at in range(len(groups)) for first in range(n_tasks)]
        read = on_threads(rows_of, tasks)
        columns = {
            name: pa.chunked_array(
                [
                    chunk
                    for (_, first), table in zip(tasks, read, strict=True)
                    if first == place % n_tasks
                    for chunk in table.column(name).chunks
                ],
                schema.field(name).type,
            )
            for place, name in enumerate(names)
        }
        return pa.table(columns, schema=schema).combine_chunks()


def take_sorted(table: pa.Table, rows: np.ndarray) -> pa.Table:
    """``table.take(rows)`` for ascending ``rows``, batch by batch: a take
    of a chunked table costs about half a millisecond a column however few
    rows it takes."""
    batches = table.to_batches()
    if len(batches) <= 1:
        return table.combine_chunks().take(pa.array(rows))
    bounds = np.cumsum([0] + [b.num_rows for b in batches])
    cuts = np.searchsorted(rows, bounds)
    taken = [
        batch.take(pa.array(rows[lo:hi] - start))
        for batch, start, lo, hi in zip(
            batches, bounds[:-1], cuts[:-1], cuts[1:], strict=True
        )
        if hi > lo
    ]
    return pa.Table.from_batches(taken, schema=table.schema).combine_chunks()


class ParquetLateColumn(LateColumn):
    """Column ``name`` of a Parquet dataset at file positions ``rows``, not
    read yet."""

    __slots__ = ("name", "parquet")

    def __init__(self, parquet: ParquetRows, rows: np.ndarray, name: str) -> None:
        super().__init__(parquet, rows)
        self.parquet = parquet
        self.name = name

    def take(self, idx: ArrayLike) -> ParquetLateColumn:
        rows = self.parquet.compose(self.rows, idx)
        return ParquetLateColumn(self.parquet, rows, self.name)

    def gather(self) -> ArrayLike:
        return self.parquet.read([self.name], self.rows)[self.name]

    def batch_key(self) -> tuple[int, int] | None:
        return (id(self.parquet), id(self.rows))

    @staticmethod
    def gather_together(columns: list[LateColumn]) -> list[ArrayLike]:
        names = []
        for column in columns:
            assert isinstance(column, ParquetLateColumn)
            names.append(column.name)
        first = columns[0]
        assert isinstance(first, ParquetLateColumn)
        read = first.parquet.read(list(dict.fromkeys(names)), first.rows)
        return [read[n] for n in names]
