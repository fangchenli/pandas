"""What the footers of Parquet files, and a few of their pages, tell of a scan."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
    replace,
)
import os
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pandas.lazy.backends.arrow.groupby import distinct_rows
from pandas.lazy.backends.parquet_files import (
    group_rows,
    kept,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    split_conjuncts,
)
from pandas.lazy.files import (
    files_at,
    is_url,
)
from pandas.lazy.parquet_pieces import (
    check_kinds_agree,
    has_view_types,
    open_dataset,
    without_view_types,
)
from pandas.lazy.physical.base import (
    PhysicalPlan,
)
from pandas.lazy.physical.scan.arrays import (
    SAMPLED_GROUPS,
    scanned_arrays,
    whole_read_budget,
)
from pandas.lazy.physical.scan.arrow_filter import ArrowFilter
from pandas.lazy.physical.scan.parquet_filter import (
    coded_columns,
    dictionary_page,
)
from pandas.lazy.physical.scan.row_groups import (
    comparisons,
    groups_left,
)
from pandas.lazy.threads import (
    shared_pool,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from pandas.lazy.parquet_pieces import ParquetPieces
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.physical.scan.row_groups import RowGroupTest
    from pandas.lazy.types import (
        Schema,
    )


_SAMPLED_ROWS = 1 << 12

# The bytes a value takes in a dictionary, for a text about the most
_VALUE_WIDTHS = {"INT32": 4, "INT64": 8, "FLOAT": 4, "DOUBLE": 8}
_TEXT_WIDTH = 64


def _decoded_size(
    metadata: pq.FileMetaData,
    columns: tuple[str, ...] | None,
    row_groups: list[int] | None = None,
) -> int:
    """About the bytes the ``columns`` of one Parquet file decode to: the
    first row group's uncompressed size for them, scaled to the rows of the
    file, or of those ``row_groups`` of it."""
    if metadata.num_row_groups == 0 or metadata.num_rows == 0:
        return 0
    n_rows = metadata.num_rows
    if row_groups is not None:
        n_rows = sum(metadata.row_group(g).num_rows for g in row_groups)
    group = metadata.row_group(0)
    if columns is None:
        size = group.total_byte_size
    else:
        wanted = set(columns)
        size = 0
        for i in range(group.num_columns):
            chunk = group.column(i)
            if chunk.path_in_schema.split(".")[0] in wanted:
                size += chunk.total_uncompressed_size
    return int(size * n_rows / max(group.num_rows, 1))


@dataclass
class ParquetInfo(PhysicalPlan):
    """What is scanned of the Parquet file(s) of ``path``, and what is known of it
    without reading it. (The fields: see ``PhysicalParquetScan``.)"""

    path: str
    schema: Schema
    columns: tuple[str, ...] | None = None
    predicate: Expr | None = None
    limit: int | None = None
    # As read_parquet's: None (eager defaults), "numpy_nullable" or "pyarrow"
    dtype_backend: str | None = None
    # The row groups to read; None reads all of ``path``
    pieces: ParquetPieces | None = None
    # The types of ``schema`` and of the columns that only the predicate reads, if any
    tested: Schema | None = None
    # The dataset once opened (``dataset``), shared by the copies of the
    # node made in one query: opening one lists the files and reads their
    # footers, ~5 ms, and a query asked 3 or 4 times.
    opened: dict[tuple[str, int], ds.Dataset] = field(
        default_factory=dict, compare=False, repr=False
    )
    # The columns that the files spell in two ways, with the error for a scan
    # that reads one (``check_kinds_agree``); shared as ``opened`` is.
    spelled_twice: dict[str, str] = field(
        default_factory=dict, compare=False, repr=False
    )

    @property
    def read_schema(self) -> Schema:
        """The types of all columns that are read."""
        return self.schema if self.tested is None else self.tested

    def dataset(self) -> ds.Dataset:
        """What is scanned, as an Arrow dataset."""
        # (by what it reads: a copy with other pieces opens its own)
        key = (str(self.path), id(self.pieces))
        dataset = self.opened.get(key)
        if dataset is None:
            dataset = self.opened[key] = self._open()
        if self.spelled_twice:
            for name in self.read_schema.names:
                if name in self.spelled_twice:
                    raise ValueError(self.spelled_twice[name])
        return dataset

    def _open(self) -> ds.Dataset:
        if self.pieces is not None:
            return self.pieces.dataset()

        dataset, twice, _ = self._whole()
        self.spelled_twice.update(twice)
        return dataset

    def _whole(self) -> tuple[ds.Dataset, dict[str, str], bool]:
        """All files at the path, the columns they spell in two ways, and whether they
        store string or binary views. Known until the files change."""

        def opened() -> tuple[ds.Dataset, dict[str, str], bool]:
            dataset = open_dataset(self.path)
            twice = check_kinds_agree(dataset, self.path)
            views = has_view_types(dataset.schema)
            if views:
                # read view columns as plain large strings (see without_view_types;
                # ``replace_schema`` refuses another type for a column)
                dataset = open_dataset(self.path, without_view_types(dataset.schema))
            return dataset, twice, views

        return kept("dataset", files_at(self.path), opened)

    def _row_groups(self) -> Iterator[tuple[pq.FileMetaData, list[int]]]:
        """Each file's footer with the row groups of it that are scanned."""
        for fragment in self.dataset().get_fragments():
            yield fragment.metadata, [group for group, _ in group_rows(fragment)]

    def file_rows(self) -> int:
        """The rows scanned, before the predicate and limit."""
        return sum(
            rows
            for fragment in self.dataset().get_fragments()
            for _, rows in group_rows(fragment)
        )

    def row_count(self) -> int | None:
        """The rows the scan gives; None when a predicate or limit makes
        that unknown before it runs."""
        if self.predicate is not None or self.limit is not None:
            return None
        return self.file_rows()

    def decoded_size(self) -> int:
        """About the bytes the scanned columns decode to (before the
        predicate)."""
        return sum(
            self.fragment_size(fragment, self.columns)
            for fragment in self.dataset().get_fragments()
        )

    def held_size(self, n_rows: int) -> int:
        """About the bytes ``n_rows`` rows of the scanned columns take in
        memory: numbers and times at their type's width, others as
        ``decoded_size`` (which counts a dictionary-coded column at its
        codes' width, a tenth of what TPC-H l_quantity takes)."""
        wide, others = 0, []
        for field_ in self.dataset().schema:
            if self.columns is not None and field_.name not in self.columns:
                continue
            if pa.types.is_primitive(field_.type):
                wide += max(field_.type.bit_width // 8, 1)
            else:
                others.append(field_.name)
        size = wide * n_rows
        if others:
            size += sum(
                self.fragment_size(fragment, tuple(others))
                for fragment in self.dataset().get_fragments()
            )
        return size

    def fragment_size(
        self, fragment: ds.ParquetFileFragment, columns: tuple[str, ...] | None
    ) -> int:
        """About the bytes that ``columns`` of one file's rows decode to."""
        if self.pieces is not None:
            read = [group for group, _ in group_rows(fragment)]
            return _decoded_size(fragment.metadata, columns, read)
        return kept(
            f"decoded size {columns}",
            [fragment.path],
            lambda: _decoded_size(fragment.metadata, columns),
        )

    def reads_whole(self) -> bool:
        """Whether the scan is read in one piece: Arrow decodes the row
        groups and columns on all cores, and the result is converted once.

        Not with a limit, where reading batch by batch stops early, and not
        when the columns read would take more than a share of the machine's
        memory, where batches let a filter above shrink them as they come."""
        if self.limit is not None:
            return False
        budget = whole_read_budget()
        if budget is None:
            return True
        dataset = self.dataset()
        size = 0
        for fragment in dataset.get_fragments():
            size += self.fragment_size(fragment, self.columns)
            if size > budget:
                return False
        return True

    def can_read_again(self, writes_to: str | None) -> bool:
        """Whether the files can be read a second time at the same cost, and not
        be other files then, as when the query writes to ``writes_to``."""
        if writes_to == "" or is_url(self.path):
            return False
        if writes_to is None or not os.path.exists(writes_to):
            return True
        written = os.path.realpath(writes_to)
        return not any(
            written.startswith(os.path.realpath(path))
            or os.path.samefile(path, writes_to)
            for path in files_at(self.path)
        )

    def key_range(self, column: str) -> tuple[int, int] | None:
        """An integer column's smallest and largest value, from the row
        groups' statistics; None when one has none."""
        found = self.number_range(column)
        if found is None or not isinstance(found[0], int):
            return None
        return found

    def number_range(self, column: str) -> tuple[Any, Any] | None:
        """As ``key_range``, for floats too."""
        low, high = [], []
        for _, chunk in self._number_chunks(column):
            stats = chunk.statistics
            if stats is None or not stats.has_min_max:
                return None
            low.append(stats.min)
            high.append(stats.max)
        if not low or not isinstance(low[0], (int, float)):
            return None
        return min(low), max(high)

    def has_ranges(self, column: str) -> bool:
        """Whether a row group has only a part of the range of a column of numbers, at
        most half of it on average."""
        ends = [chunk.statistics for _, chunk in self._number_chunks(column)]
        if not ends or not all(found and found.has_min_max for found in ends):
            return False
        whole = max(found.max for found in ends) - min(found.min for found in ends)
        return bool(
            2 * sum(found.max - found.min for found in ends) <= whole * len(ends)
        )

    def share_of_groups(self, test: RowGroupTest) -> float:
        """The share of the rows in row groups that ``test`` does not rule out."""
        rows = left = 0
        for n, chunk in self._number_chunks(test.column):
            rows += n
            left += 0 if test.rules_out(chunk) else n
        return left / rows if rows else 1.0

    def _number_chunks(self, column: str) -> list[tuple[int, pq.ColumnChunkMetaData]]:
        """A column of numbers in the row groups that are read, with their rows; none
        for other columns."""
        found: list[tuple[int, pq.ColumnChunkMetaData]] = []
        for metadata, groups in self._row_groups():
            if not groups:
                continue
            first = metadata.row_group(groups[0])
            index = next(
                (
                    i
                    for i in range(first.num_columns)
                    if first.column(i).path_in_schema == column
                ),
                None,
            )
            if index is None:
                return []
            kind = metadata.schema.column(index).logical_type.type
            if kind not in ("NONE", "INT"):
                # (reading a date of another age would raise)
                return []
            for g in groups:
                group = metadata.row_group(g)
                found.append((group.num_rows, group.column(index)))
        return found

    def codable(self, names: set[str], limit: int | None) -> dict[str, pa.DataType]:
        """The text columns of ``names`` to read as codes, by their type in
        the engine: every file stores them as dictionaries, and those, of all
        row groups together, take about ``limit`` bytes at most (None: any)."""
        dataset = self.dataset()
        if not names or not isinstance(dataset, ds.FileSystemDataset):
            return {}
        sizes = dict.fromkeys(sorted(names), 0)
        for fragment in dataset.get_fragments():
            sizes = {
                name: sizes[name] + size
                for name, size in coded_columns(
                    fragment.metadata,
                    fragment.physical_schema,
                    list(sizes),
                    many_values=limit is None,
                ).items()
            }
        few = [name for name, size in sizes.items() if limit is None or size <= limit]
        if not few:
            return {}
        empty = dataset.schema.empty_table().select(few)
        arrays = scanned_arrays(
            empty, self.dtype_backend, 0, schema=self.schema, index=False
        )
        return {
            name: arr.type
            for name, arr in arrays.items()
            if is_arrow(arr) and is_text_type(arr.type)
        }

    def least_values(self, columns: list[str]) -> float:
        """How many different values one of the ``columns`` has in the first row group
        at least, as a share of its rows, by the size of its dictionary; 0 if that is
        not known."""
        metadata, groups = next(self._row_groups(), (None, []))
        if metadata is None or not groups:
            return 0.0
        group = metadata.row_group(groups[0])
        most = 0.0
        for i in range(group.num_columns):
            chunk = group.column(i)
            if chunk.path_in_schema in columns:
                width = _VALUE_WIDTHS.get(chunk.physical_type, _TEXT_WIDTH)
                most = max(most, dictionary_page(chunk) / width)
        return most / max(group.num_rows, 1)

    def group_sample(
        self, keys: list[str], rows: int, place: float = 0.0
    ) -> tuple[pa.Table, int] | None:
        """The groups of ``keys`` among the first ``rows`` rows of a row group, and
        how many rows these are. The ``place`` is 0 for the first row group and 1
        for the last. None when a key is not a column of the file, or there is
        nothing to sample."""
        dataset = self.dataset()
        if not set(keys) <= set(dataset.schema.names) or not isinstance(
            dataset, ds.FileSystemDataset
        ):
            return None
        if place:
            found = self.matching_groups()
            if not found:
                return None
            fragment, group, _ = found[int(place * (len(found) - 1))]
        else:
            fragment = next(iter(dataset.get_fragments()), None)
            all_groups = [] if fragment is None else group_rows(fragment)
            if not all_groups:
                return None
            group, _ = all_groups[0]
        try:
            file = pq.ParquetFile(
                fragment.path,
                filesystem=fragment.filesystem,
                metadata=fragment.metadata,
            )
            # (the first batch only: its pages, not the whole row group)
            batch = next(file.iter_batches(rows, [group], keys, use_threads=False))
            # (Arrow joins no categories of two groups' samples: it takes the codes
            # that it leaves unset for missing values as places)
            plain = [
                pa.field(
                    f.name,
                    f.type.value_type if pa.types.is_dictionary(f.type) else f.type,
                )
                for f in batch.schema
            ]
            sample = pa.Table.from_batches([batch]).cast(pa.schema(plain))
            groups = distinct_rows(sample.select(keys))
        except (pa.ArrowException, OSError, StopIteration):
            return None
        return groups, batch.num_rows

    def sample(self, column: str) -> list[KeySample]:
        """Values of ``column`` from up to ``SAMPLED_GROUPS`` row groups spread
        over the files, evenly spaced in each, with the bytes of scanned rows
        that each value stands for (before the predicate)."""
        dataset = self.dataset()
        found = [
            (fragment, info)
            for fragment in dataset.get_fragments()
            for info in fragment.row_groups
            if info.num_rows
        ]
        every = max(-(-len(found) // SAMPLED_GROUPS), 1)
        width = self.held_size(1 << 20) / (1 << 20)

        def values(at: int) -> KeySample:
            fragment, info = found[at]
            table = fragment.subset(row_group_ids=[info.id]).to_table(
                schema=dataset.schema, columns=[column], use_threads=False
            )
            step = max(info.num_rows // _SAMPLED_ROWS, 1)
            picked = table.column(0).take(pa.array(np.arange(0, info.num_rows, step)))
            return picked, width * every * info.num_rows / len(picked)

        pool = shared_pool("lazy-sample")
        return list(pool.map(values, range(0, len(found), every)))

    def _reads_view_types(self) -> bool:
        """Whether the file stores a string or binary *view* column (as
        tpchgen-cli 4 writes text). Arrow's dataset filter tests the stored
        type, for which it has no kernel (``array_filter`` of
        ``string_view``) whichever column the predicate reads, so such a
        scan filters after reading."""
        cached = getattr(self, "_view_types", None)
        if cached is None:
            if self.pieces is not None:
                cached = has_view_types(self.pieces.schema)
            else:
                cached = self._whole()[2]
            object.__setattr__(self, "_view_types", cached)
        return cached

    def arrow_filter(self, predicate: Expr) -> Any:
        """
        Convert a lazy predicate to a PyArrow dataset filter expression.

        Returns None if the predicate cannot be pushed down. A predicate
        that reads no column (``lit(1) > 5`` once a constant column is
        substituted into it) is not pushed: Arrow would fold it to a
        scalar, which a scanner does not take as a filter.
        """
        if self._reads_view_types():
            return None
        types = lambda: self.dataset().schema
        return ArrowFilter(self.read_schema, self.dtype_backend, types).of(predicate)

    def pruning_filter(self) -> pc.Expression | None:
        """The conditions of the predicate that Arrow's filter can express,
        to rule row groups out by their statistics; None for none."""
        if self.predicate is None:
            return None
        found = None
        for part in split_conjuncts(self.predicate._ir):
            test = self.arrow_filter(Expr(part))
            if test is not None:
                found = test if found is None else found & test
        return found

    def matching_groups(self) -> list[tuple[ds.ParquetFileFragment, int, int]]:
        """The row groups that may have rows the predicate keeps, by their
        statistics: the file, the number in it and the rows of each."""
        dataset = self.dataset()
        test = self.pruning_filter()
        tests = comparisons(self.predicate)
        found = []
        for fragment in dataset.get_fragments():
            matching = fragment
            if test is not None:
                matching = fragment.subset(filter=test, schema=dataset.schema)
            groups = dict(group_rows(matching))
            left = groups_left(fragment.metadata, set(groups), tests)
            found += [(fragment, i, n) for i, n in groups.items() if n and i in left]
        return found

    def pieces_that_can_match(self) -> ParquetPieces:
        """``pieces`` without the row groups in which, by their statistics, no
        row passes the predicate. The Arrow scanner skips the same ones."""
        assert self.pieces is not None
        if self.predicate is None or self.limit is not None:
            return self.pieces
        tests = [
            test
            for part in split_conjuncts(self.predicate._ir)
            if (test := self.arrow_filter(Expr(part))) is not None
        ]
        if not tests:
            return self.pieces
        files = []
        fragments = self.pieces.dataset().get_fragments()
        for piece, fragment in zip(self.pieces.files, fragments, strict=True):
            keep = set(piece.row_groups)
            for test in tests:
                kept = fragment.subset(filter=test, schema=self.pieces.schema)
                keep &= {group.id for group in kept.row_groups}
            groups = [
                (group, rows)
                for group, rows in zip(piece.row_groups, piece.rows, strict=True)
                if group in keep
            ]
            if groups:
                ids, counts = zip(*groups, strict=True)
                files.append(replace(piece, row_groups=ids, rows=counts))
        return replace(self.pieces, files=tuple(files))
