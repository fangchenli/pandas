"""The rows of Parquet files."""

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
    TypeVar,
)

import numpy as np
import pyarrow as pa
from pyarrow import acero
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pandas.lazy.backends.array_eval import (
    ArrayEvaluator,
)
from pandas.lazy.backends.arrow.chunks import (
    joined_as_large,
    one_chunk,
)
from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.backends.convert import (
    selection_mask,
    selection_to_arrow,
    selection_to_numpy,
)
from pandas.lazy.backends.parquet_files import (
    footer,
    parquet_file,
)
from pandas.lazy.backends.types import (
    INDEX_COL_NAME,
    ArrayDict,
    is_arrow,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    split_conjuncts,
)
from pandas.lazy.files import (
    files_at,
    is_url,
)
from pandas.lazy.ir import (
    Call,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.parquet_pieces import has_view_types
from pandas.lazy.physical.base import SELECTION_COL
from pandas.lazy.physical.batching import MIN_STREAM_ROWS
from pandas.lazy.physical.late import (
    raw_items,
    with_late,
)
from pandas.lazy.physical.scan import parquet_late
from pandas.lazy.physical.scan.arrays import (
    concat_scanned,
    cut,
    empty_scanned,
    index_if_read,
    plain_dtype,
    put_values,
    scanned_arrays,
    through_operators,
)
from pandas.lazy.physical.scan.first_rows import (
    FirstRows,
    with_first_rows,
)
from pandas.lazy.physical.scan.key_filter import takes_key_filters
from pandas.lazy.physical.scan.parquet_filter import (
    FilterFirst,
    joined,
)
from pandas.lazy.physical.scan.parquet_info import ParquetInfo
from pandas.lazy.physical.scan.row_groups import comparisons
from pandas.lazy.physical.scan.tasks import (
    READ_AHEAD,
    Task,
    fetched_dataset,
    placed_tasks,
    read_in_order,
    row_numbers,
    sampled_file,
    tasks_of,
)
from pandas.lazy.threads import (
    arrow_use_threads,
    in_parts,
    on_threads,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )
    from concurrent.futures import Future

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import (
        ExecutionContext,
        OnEachBatch,
        PhysicalPlan,
    )
    from pandas.lazy.physical.scan.key_filter import KeyFilter
    from pandas.lazy.physical.scan.row_groups import RowGroupTest
    from pandas.lazy.physical.scan.shared_reads import SharedRead
    from pandas.lazy.threads import LazyPool


# Rows of each batch Arrow's scanner decodes for a scan read whole without
# a filter: the batches are joined anyway, and small ones cost (20M URLs:
# 0.79 s in batches of 64K rows, 0.49 s in batches of 1M). With a filter,
# the batches read ahead are held before it: TPC-H q19 at SF-10 took
# 2.4 GB at the peak in batches of 1M rows, 1.3 GB in the usual ones.
_WHOLE_BATCH_ROWS = 1 << 20

# Rows of the row groups one task reads and tests when a scan read whole
# tests its predicate itself: smaller ones cost more to hand out and join
# than they gain (TPC-H orders at SF-10: 122 groups of 123K rows).
_TASK_ROWS = 1 << 19

# The same for one that keeps few rows by the keys of other tables
_KEYS_TASK_ROWS = 1 << 18


def searches_text(ir: IRNode) -> bool:
    """Whether a predicate looks for a substring, which the engine's
    kernels test much faster than Arrow's filter
    (``pc.match_substring``)."""
    if isinstance(ir, Call) and ir.function == "str_contains":
        return True
    return any(searches_text(c) for c in child_nodes(ir) or ())


def _arrow_mask(table: pa.Table, test: pc.Expression, predicate: Expr) -> np.ndarray:
    """The rows of ``table`` that ``predicate`` keeps, tested as the Arrow
    filter ``test``, as a mask."""
    read = table.select(sorted(get_referenced_columns(predicate)))

    def tested(lo: int, hi: int) -> np.ndarray:
        # (the test alone: ``Table.filter`` gathers the rows too)
        rows = acero.TableSourceNodeOptions(read.slice(lo, hi - lo))
        steps = [
            acero.Declaration("table_source", rows),
            acero.Declaration("project", acero.ProjectNodeOptions([test], ["kept"])),
        ]
        found = acero.Declaration.from_sequence(steps).to_table(use_threads=False)
        return selection_to_numpy(found.column("kept"))

    return np.concatenate(in_parts(table.num_rows, tested, _TASK_ROWS))


def _narrowed(mask: np.ndarray, among: np.ndarray | None) -> np.ndarray:
    return mask if among is None else np.logical_and(mask, among)


_PLACED_MIN_ROWS = 1 << 20


_Rows = TypeVar("_Rows", pa.Table, pa.RecordBatch)


@dataclass
class PhysicalParquetScan(ParquetInfo):
    """
    Physical scan of Parquet file(s).

    Supports predicate and projection pushdown to minimize I/O.
    Uses PyArrow for efficient Parquet reading.

    Streaming Execution
    -------------------
    This operator supports streaming execution via `execute_batches()`.
    When a `limit` is set, it enables early termination - only reading
    enough row groups to satisfy the limit. This can provide significant
    speedups for `head()` operations on large files.

    Parameters
    ----------
    path : str
        Path to Parquet file(s). Supports local paths, globs, and URLs.
    schema : Schema
        Output schema (after column pruning if applicable).
    columns : tuple[str, ...] | None
        Columns to read. None means all columns.
    predicate : Expr | None
        Filter predicate to push down to Parquet reader.
    limit : int | None
        Maximum number of rows to return. Enables early termination
        during streaming execution.
    """

    # Set by the planner when a top-k above keeps few of the scanned rows:
    # the columns the predicate does not read may then be read late
    top_k_above: bool = False
    # Only the first rows by a column are wanted (set by the planner for a top-k)
    first_rows: FirstRows | None = None
    # Rows per batch when a group-by takes the batches as they are read
    # (set by the pipeline engine, physical/groupby/stream.py): such a scan
    # is never read in one piece. None reads ``MIN_STREAM_ROWS``.
    stream_rows: int | None = None
    # Row-wise operators run on each batch on the thread that read it, for
    # a scan whose batches a group-by takes (set by the pipeline engine)
    batch_ops: tuple[PhysicalPlan, ...] = field(default=(), compare=False, repr=False)
    # Whether each batch of ``stream_rows`` says which of its rows count
    # (``SELECTION_COL``): where most do, the others are not cut out. For a group-by,
    # over ``batch_ops`` that may see the others too (set by the pipeline engine)
    marks_rows: bool = False
    # What else is done with each batch after ``batch_ops`` (set by the engine)
    on_each: OnEachBatch | None = field(default=None, compare=False, repr=False)
    # Text columns that ``stream_rows`` batches hold as Arrow dictionaries,
    # with the type of their values (set by the pipeline engine for a sort
    # that carries them or a distinct, physical/text_codes.py)
    coded: dict[str, pa.DataType] = field(
        default_factory=dict, compare=False, repr=False
    )
    # The read that other scans of the query use too (set by the planner)
    shared: SharedRead | None = field(default=None, compare=False, repr=False)

    # Keys of the tables this one is joined to: other rows may be left out (set by
    # engine/key_filters.py)
    key_filters: tuple[KeyFilter, ...] = field(default=(), compare=False, repr=False)
    # ... and those that only leave out whole row groups
    group_filters: tuple[KeyFilter, ...] = field(default=(), compare=False, repr=False)

    # The rows being read on another thread (engine/small_reads.py)
    ahead: Future[ArrayDict] | None = field(default=None, compare=False, repr=False)

    @property
    def supports_streaming(self) -> bool:
        return True

    def starts_at_once(self) -> bool:
        """Whether the row groups are so few that the first batch asked for starts the
        read of all of them."""
        groups = sum(len(groups) for _, groups in self._row_groups())
        return groups <= thread_count() + READ_AHEAD and self.limit is None

    def _limit_readers(self) -> Iterator[tuple[pq.ParquetFile, list[int] | None]]:
        """The files opened one after the other, each with the row groups to
        read (None: all)."""
        if self.pieces is not None:
            footers = self.pieces.metadata()
            for piece, (known, groups) in zip(self.pieces.files, footers, strict=True):
                file = pq.ParquetFile(
                    piece.file, metadata=known, filesystem=self.pieces.filesystem
                )
                yield file, list(groups)
            return
        paths = files_at(self.path)
        if not is_url(self.path) and os.path.isdir(self.path):
            # (a local folder is Arrow's to list)
            paths = list(self.dataset().files)
        for path in paths:
            yield parquet_file(path, footer(path)), None

    def sample_rows(
        self, groups: Sequence[tuple[ds.ParquetFileFragment, int, int]], rows: int
    ) -> tuple[ArrayDict, int] | None:
        """The first ``rows`` rows of each of the row groups, without those that
        the predicate drops, and how many were read. None when none is left, or
        the files differ."""
        schema = self.dataset().schema
        names = list(self.columns) if self.columns else schema.names
        tested = set()
        if self.predicate is not None:
            tested = get_referenced_columns(self.predicate)
        read = [*names, *sorted(tested - set(names))]
        if not all(f.physical_schema.equals(schema) for f, _, _ in groups):
            return None

        def first_of(
            place: tuple[ds.ParquetFileFragment, int, int],
        ) -> tuple[pa.Table, int]:
            fragment, group, _ = place
            file = sampled_file(fragment, group, read, self.path)
            # (the first batch only: its pages, not the whole row group)
            batches = file.iter_batches(rows, [group], read, use_threads=False)
            table = pa.Table.from_batches([next(batches)]).select(read)
            n_read = table.num_rows
            if self.predicate is not None:
                kept = self._test_table(table, self.predicate, None)
                if kept.dtype == np.bool_:
                    kept = np.flatnonzero(kept)
                table = table.take(pa.array(kept))
            return table.select(names), n_read

        found = on_threads(first_of, groups)
        parts = [table for table, _ in found]
        n_read = sum(n for _, n in found)
        sample = pa.concat_tables(parts) if parts else None
        if sample is None or not sample.num_rows:
            return None
        return self._engine_arrays(sample.combine_chunks(), None), n_read

    def _execute_small_limit_batches(
        self, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """Direct ParquetFile streaming for small unfiltered limits.

        Reads files in order with iter_batches, stopping as soon as the
        limit is satisfied - no Dataset scanner, no fragment readahead.
        """

        columns = list(self.columns) if self.columns else None
        remaining = self.limit
        assert remaining is not None
        row_offset = 0

        if remaining <= 0:
            return
        for pf, row_groups in self._limit_readers():
            for batch in pf.iter_batches(
                batch_size=max(remaining, 1024),
                row_groups=row_groups,
                columns=columns,
            ):
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)
                arrays = scanned_arrays(
                    batch, self.dtype_backend, row_offset, schema=self.schema
                )
                context.number_rows()
                yield arrays
                row_offset += batch.num_rows
                remaining -= batch.num_rows
                if remaining <= 0:
                    return

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """
        Stream batches from Parquet file(s).

        Uses PyArrow's Dataset API for efficient batch iteration with
        predicate pushdown. Supports early termination when a limit
        is set.

        Yields
        ------
        ArrayDict
            Batches of data from the Parquet file(s).
        """

        if context.source_index_read and self.predicate is not None:
            yield from self._numbered_batches(context)
            return
        if not context.stop_early and self.stream_rows is None and self.reads_whole():
            yield self._read_or_share(context)
            return

        # Handles a single file, a list of files or a directory
        dataset = self.dataset()

        # Small unfiltered limits bypass the Dataset scanner entirely:
        # the scanner pays ~50 ms of fixed startup on a multi-file
        # dataset (fragment readahead opens and pre-decodes across all
        # files) regardless of batch size, while ParquetFile.iter_batches
        # reads the first 1,000 rows of the first file in ~6 ms. Streams
        # files in order, stopping at the limit.
        if (
            self.predicate is None
            and self.limit is not None
            and self.limit <= MIN_STREAM_ROWS
        ):
            yield from self._execute_small_limit_batches(context)
            return

        if self.batch_ops or self.on_each is not None:
            yield from self._batches_through_ops(dataset, context)
            return
        if self.stream_rows is not None and self.limit is None:
            groups = self._row_group_batches(dataset, self.stream_rows)
            if groups is not None:
                yield from self._converted_row_groups(groups, context)
                return

        scanner, fallback_predicate = self._dataset_scanner(
            dataset, self.stream_rows or MIN_STREAM_ROWS
        )
        rows_yielded = 0
        row_offset = 0  # Track row offset for index generation

        for batch in scanner.to_batches():
            batch_len = batch.num_rows
            if batch_len == 0:
                continue

            if fallback_predicate is not None:
                batch = self._keep_matching(batch, fallback_predicate)
                batch_len = batch.num_rows
                if batch_len == 0:
                    continue

            # Check limit for early termination
            if self.limit is not None:
                remaining = self.limit - rows_yielded
                if remaining <= 0:
                    return
                if batch_len > remaining:
                    # Slice the batch to exact limit
                    batch = batch.slice(0, remaining)
                    batch_len = remaining

            arrays = scanned_arrays(
                batch, self.dtype_backend, row_offset, schema=self.schema
            )
            context.number_rows()

            yield arrays

            rows_yielded += batch_len
            row_offset += batch_len

            # Early termination check
            if self.limit is not None and rows_yielded >= self.limit:
                return

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """
        Execute and return all data at once.

        For non-streaming execution or when downstream operators need
        all data. Materializes batches from execute_batches() into
        a single ArrayDict.
        """

        if context.source_index_read and self.predicate is not None:
            batches = list(self._numbered_batches(context))
        elif not context.stop_early and self.reads_whole():
            return self._read_or_share(context)
        else:
            batches = list(self.execute_batches(context))

        if not batches:
            return empty_scanned(self.schema)

        if len(batches) == 1:
            return index_if_read(batches[0], context)

        return index_if_read(concat_scanned(batches), context)

    def _dataset_scanner(
        self, dataset: ds.Dataset, batch_size: int
    ) -> tuple[ds.Scanner, IRNode | None]:
        """The Arrow scanner of this scan, and the predicate it could not
        take (to be applied to what it yields)."""
        filter_expr = None
        if self.predicate is not None:
            filter_expr = self.arrow_filter(self.predicate)
        columns = list(self.columns) if self.columns else None
        if columns and self.predicate is not None and filter_expr is None:
            tested = get_referenced_columns(self.predicate)
            columns += sorted(tested.difference(columns))
        if self.limit is None:
            read = set(columns or dataset.schema.names)
            if self.predicate is not None:
                read |= get_referenced_columns(self.predicate)
            dataset = fetched_dataset(dataset, sorted(read), self.path)
        scanner = dataset.scanner(
            columns=columns,
            filter=filter_expr,
            batch_size=batch_size,
            use_threads=arrow_use_threads(),
        )
        # Pushdown is BEST-EFFORT: arrow_filter returns None for
        # predicates Arrow dataset expressions can't represent (e.g. regex
        # contains). The Filter node was already removed from the plan by
        # the optimizer, so when conversion fails the predicate MUST be
        # applied to the scanned rows: silently dropping it returned every
        # row (TPC-H q16/q13 through scans gave wrong results).
        left_over = (
            self.predicate._ir
            if self.predicate is not None and filter_expr is None
            else None
        )
        return scanner, left_over

    def _converted_row_groups(
        self, groups: Iterator[ArrayDict], context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """``_row_group_batches``, each numbered on from the one before
        (the row index)."""
        row_offset = 0
        for arrays in groups:
            n = len(next(iter(arrays.values())))
            if INDEX_COL_NAME in arrays:
                # numbered by place in the file (``_numbered_batches``)
                pass
            elif context.source_index_read or not arrays:
                arrays[INDEX_COL_NAME] = np.arange(
                    row_offset, row_offset + n, dtype=np.int64
                )
            row_offset += n
            context.number_rows()
            yield arrays

    def _read_rows(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        columns: list[str],
        numbers: np.ndarray | None,
        use_threads: bool,
    ) -> ArrayDict | None:
        """All rows of the row groups as engine arrays, with ``numbers`` as
        the row index if given; None when they hold none."""
        table = file.read_row_groups(groups, columns=columns, use_threads=use_threads)
        if table.num_rows == 0:
            return None
        return self._engine_arrays(table, numbers)

    def _read_kept_rows(
        self,
        file: pq.ParquetFile,
        groups: list[int],
        first: FilterFirst,
        numbers: np.ndarray | None,
        use_threads: bool,
    ) -> ArrayDict | None:
        """The rows of the row groups that the predicate keeps, as engine
        arrays (as ``_read_rows``); its columns are read and tested first."""
        from pandas.lazy.physical.fused import DEFER_SELECTION_MIN_FRACTION

        least = DEFER_SELECTION_MIN_FRACTION if self.marks_rows else None
        found = first.read(file, groups, self._test_table, use_threads, least)
        if found is None:
            return None
        table, rows = found
        if self.marks_rows:
            chosen = rows if rows.dtype == bool else np.ones(len(rows), dtype=bool)
            return {**self._engine_arrays(table, None), SELECTION_COL: chosen}
        return self._engine_arrays(table, None if numbers is None else numbers[rows])

    def _engine_arrays(self, table: pa.Table, numbers: np.ndarray | None) -> ArrayDict:
        """A row-group batch as engine arrays, with ``numbers`` as the row
        index if given, else none."""
        names = table.column_names
        codes = {name: table.column(name) for name in self.coded if name in names}
        if codes:
            table = table.drop_columns(list(codes))
        arrays = scanned_arrays(
            table, self.dtype_backend, 0, schema=self.schema, index=False
        )
        arrays.pop(INDEX_COL_NAME, None)
        if codes:
            arrays = {n: codes[n] if n in codes else arrays[n] for n in names}
        if numbers is not None:
            # each row numbered by its place in the file
            arrays[INDEX_COL_NAME] = numbers
        return arrays

    def _test_table(
        self, table: pa.Table, predicate: Expr, among: np.ndarray | None
    ) -> np.ndarray:
        """The rows of ``table`` that ``predicate`` keeps among those of the
        mask ``among`` (all: None), as a mask or as their positions; tested
        on the columns as eager reads them."""
        from pandas.lazy.physical.fused import kept_rows

        parts = split_conjuncts(predicate._ir)
        if self.dtype_backend is None and any(
            pa.types.is_date(kind) for kind in table.schema.types
        ):
            # eager reads a date as a Python object: Arrow's filter tests
            # the days in place
            by_arrow: list[IRNode] = []
            left: list[IRNode] = []
            for part in parts:
                read = get_referenced_columns(Expr(part))
                dates = any(pa.types.is_date(table.field(c).type) for c in read)
                (by_arrow if dates else left).append(part)
            days = joined(by_arrow) if by_arrow else None
            test = None if days is None else self.arrow_filter(days)
            if days is None or test is None:
                left = parts
            else:
                among = _narrowed(_arrow_mask(table, test, days), among)
            if not left:
                assert among is not None
                return among
            if len(left) < len(parts):
                predicate = joined(left)
                table = table.select(sorted(get_referenced_columns(predicate)))
        arrays = scanned_arrays(
            table, self.dtype_backend, 0, schema=self.read_schema, index=False
        )
        try:
            rows = kept_rows(arrays, predicate._ir, self.read_schema, among)
            if rows is not None:
                return rows
            mask = self._mask(arrays, table.num_rows, predicate)
        except TypeError:
            # a comparison eager refuses on the converted column that
            # Arrow's filter takes, as the dataset scanner applied it
            test = self.arrow_filter(predicate)
            if test is None:
                raise
            mask = _arrow_mask(table, test, predicate)
        return _narrowed(mask, among)

    def _mask(
        self, arrays: ArrayDict, n: int, predicate: Expr | None = None
    ) -> np.ndarray:
        """``predicate`` (the scan's: None) tested on converted columns, as
        a NumPy mask."""
        predicate = self.predicate if predicate is None else predicate
        assert predicate is not None
        mask = ArrayEvaluator(arrays, schema=self.read_schema).evaluate(predicate._ir)
        if not isinstance(mask, (np.ndarray, pa.Array, pa.ChunkedArray)):
            mask = selection_mask(mask, n)
        if is_arrow(mask):
            mask = selection_to_numpy(pc.fill_null(mask, False))
        return np.asarray(mask, dtype=bool)

    def _numbered_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The scan's batches with the row index read: eager reads the
        file and then filters, so each kept row is numbered by its place in
        the file, not among the kept rows. The row groups are read and
        tested on all cores, each row numbered from its row group's first;
        where they cannot be (a limit, a partitioned dataset), the file is
        read without the predicate, which is then tested on each batch."""
        assert self.predicate is not None
        dataset = self.dataset()
        if self.limit is None:
            groups = self._row_group_batches(
                dataset, self.stream_rows or _TASK_ROWS, numbered=True
            )
            if groups is not None:
                yield from self._converted_row_groups(groups, context)
                return
        keep = list(self.columns) if self.columns else None
        columns = None
        if keep is not None:
            tested = sorted(get_referenced_columns(self.predicate))
            columns = (*keep, *(c for c in tested if c not in keep))
        plain = replace(self, predicate=None, limit=None, columns=columns)
        left = self.limit
        for arrays in plain.execute_batches(context):
            if left is not None and left <= 0:
                return
            n = len(arrays[INDEX_COL_NAME])
            part = cut(
                arrays,
                self._mask(arrays, n),
                None if keep is None else [*keep, INDEX_COL_NAME],
            )
            if part is None:
                continue
            if left is not None:
                rows = len(part[INDEX_COL_NAME])
                if rows > left:
                    part = {name: arr[:left] for name, arr in part.items()}
                left -= rows
            yield part

    def _batches_through_ops(
        self, dataset: ds.Dataset, context: ExecutionContext
    ) -> Iterator[ArrayDict]:
        """The batches run through ``batch_ops``: on the reading threads
        where the row groups are read as tasks, else as they come."""

        def through(arrays: ArrayDict | None) -> ArrayDict | None:
            if arrays is None:
                return None
            chosen = arrays.pop(SELECTION_COL, None)
            out = through_operators(self.batch_ops, arrays, context)
            if chosen is not None:
                out = {**out, SELECTION_COL: chosen}
            run = None if self.on_each is None else self.on_each.run
            return out if run is None else run(out)

        plain = replace(self, batch_ops=(), on_each=None)
        if self.stream_rows is not None and self.limit is None:
            groups = plain._row_group_batches(dataset, self.stream_rows, then=through)
            if groups is not None:
                yield from groups
                return
        for arrays in plain.execute_batches(context):
            out = through(arrays)
            if out is not None:
                yield out

    def _row_group_batches(
        self,
        dataset: ds.Dataset,
        rows: int,
        numbered: bool = False,
        then: Callable[[ArrayDict | None], ArrayDict | None] | None = None,
    ) -> Iterator[ArrayDict] | None:
        """The rows of the scan as batches of whole row groups of about
        ``rows`` rows, in order, each read and cut to the rows the
        predicate keeps on one thread, a few side by side; None when the
        files are not plain Parquet files holding every column read.

        For a group-by that takes the batches as they come. The dataset
        scanner reads ahead as fast as it decodes, so when the batches are
        used more slowly than they are read it holds much of the file: on
        TPC-H SF-10 q1, 4.1 GB at the peak against 1.1 GB this way, which
        holds the batches being read and two more. Row groups the
        predicate rules out by their statistics are skipped as the scanner
        skips them; the batches hold the columns the predicate reads, for
        the caller to test it on each."""
        if not isinstance(dataset, ds.FileSystemDataset):
            return None
        partitioning = getattr(dataset, "partitioning", None)
        if partitioning is not None and partitioning.schema.names:
            return None
        columns = list(self.columns) if self.columns else list(dataset.schema.names)
        needed = list(columns)
        if self.predicate is not None:
            for name in sorted(get_referenced_columns(self.predicate)):
                if name not in needed:
                    needed.append(name)
        fragments = list(dataset.get_fragments())
        if not all(set(needed) <= set(f.physical_schema.names) for f in fragments):
            return None
        if any(has_view_types(f.physical_schema, needed) for f in fragments):
            return None  # (read cast, see ``_open``)
        keys = self._usable_keys(self.key_filters, fragments)
        if any(
            pa.types.is_dictionary(dataset.schema.field(c).type)
            for c in columns
            if c in dataset.schema.names
        ):
            # (a categorical's categories are the values of every row group)
            tasks = tasks_of(fragments, None, rows)
        else:
            tests: list[RowGroupTest] = [
                *comparisons(self.predicate),
                *keys,
                *self._usable_keys(self.group_filters, fragments),
            ]
            tasks = tasks_of(fragments, self.pruning_filter(), rows, tests)
        filters: dict[str, FilterFirst] = {}
        if self.predicate is not None or keys:
            for fragment in fragments:
                filters[fragment.path] = FilterFirst.of(
                    fragment.metadata,
                    fragment.physical_schema,
                    columns,
                    self.predicate,
                    frozenset(self.coded),
                    keys,
                )

        def read(
            file: pq.ParquetFile, task: Task, use_threads: bool
        ) -> ArrayDict | None:
            numbers = row_numbers(task) if numbered else None
            first = filters.get(task[0].path)
            arrays = (
                self._read_rows(file, task[1], needed, numbers, use_threads)
                if first is None
                else self._read_kept_rows(file, task[1], first, numbers, use_threads)
            )
            return arrays if then is None else then(arrays)

        return read_in_order(
            tasks,
            read,
            lambda task: [
                *(filters[task[0].path].coded if filters else ()),
                *self.coded,
            ],
            [*needed, *(key.column for key in keys)],
            self.path,
        )

    def _usable_keys(
        self, filters: tuple[KeyFilter, ...], fragments: list[ds.ParquetFileFragment]
    ) -> tuple[KeyFilter, ...]:
        """Those of ``filters`` whose columns all files have as integers."""
        schemas = [fragment.physical_schema for fragment in fragments]
        return tuple(
            key
            for key in filters
            if all(takes_key_filters(s.field(key.column).type) for s in schemas)
        )

    def _keep_matching(self, rows: _Rows, predicate: IRNode) -> _Rows:
        """The rows of an Arrow batch or table that ``predicate`` keeps, without the
        columns that only the predicate reads."""
        kept = rows.filter(selection_to_arrow(self._matching_mask(rows, predicate)))
        return kept.select(list(self.columns)) if self.columns else kept

    def _matching_mask(self, rows: _Rows, predicate: IRNode) -> ArrayLike:
        """The mask of the rows of an Arrow batch or table that
        ``predicate`` keeps."""
        assert self.predicate is not None
        # evaluate on the columns as eager reads them, so a missing
        # value compares as eager's NaN/NaT does, not as Arrow null
        cols0 = scanned_arrays(
            rows,
            self.dtype_backend,
            0,
            columns=sorted(get_referenced_columns(self.predicate)),
            schema=self.read_schema,
        )
        mask = ArrayEvaluator(cols0, schema=self.read_schema).evaluate(predicate)
        if not isinstance(mask, (np.ndarray, pa.Array, pa.ChunkedArray)):
            mask = selection_mask(mask, rows.num_rows)
        return mask

    def _read_or_share(self, context: ExecutionContext) -> ArrayDict:
        """The scan read in one piece, by this scan or another one of the query."""
        ahead, self.ahead = self.ahead, None
        if ahead is not None and not ahead.cancel():
            context.number_rows()
            return ahead.result()
        if (
            self.shared is None
            or context.source_index_read
            or not self.shared.fits(context)
        ):
            return index_if_read(self._read_whole(context), context)
        arrays = self.shared.arrays(context)
        context.number_rows()
        return with_late({n: a for n, a in raw_items(arrays) if n in self.schema.names})

    def read_ahead(self, pool: LazyPool, context: ExecutionContext) -> None:
        """Start to read the rows on a thread of ``pool``, for ``execute``."""
        own = context.clone_for_subplan()
        self.ahead = pool.submit(lambda: index_if_read(self._read_whole(own), own))

    def stop_ahead(self) -> None:
        """Drop what ``read_ahead`` started, if nothing has taken it."""
        if self.ahead is not None:
            self.ahead.cancel()
            self.ahead = None

    def _read_whole(self, context: ExecutionContext) -> ArrayDict:
        if self.first_rows is not None:
            scan = with_first_rows(self, self.first_rows, context)
            return scan._read_whole(context)
        dataset = self.dataset()
        context.number_rows()
        first = self._read_filtered_first(dataset)
        if first is not None:
            return first
        if self.predicate is not None or self.key_filters or self.group_filters:
            # the row groups are read and tested on all cores, the
            # predicate's columns first
            rows = _KEYS_TASK_ROWS if self.key_filters else _TASK_ROWS
            groups = self._row_group_batches(dataset, rows)
            if groups is not None:
                parts = list(self._converted_row_groups(groups, context))
                if not parts:
                    return empty_scanned(self.schema)
                return concat_scanned(parts)
        placed: ArrayDict = {}
        if self.predicate is None:
            placed = {**self._read_numbers(dataset), **self._read_few_texts(dataset)}
        if placed:
            names = list(self.columns) if self.columns else dataset.schema.names
            rest = tuple(name for name in names if name not in placed)
            if rest:
                placed |= replace(self, columns=rest)._read_whole(context)
            arrays = {name: placed[name] for name in names}
            if context.source_index_read:
                n = len(next(iter(placed.values())))
                arrays[INDEX_COL_NAME] = np.arange(n, dtype=np.int64)
            return arrays
        scanner, left_over = self._dataset_scanner(
            dataset,
            MIN_STREAM_ROWS if self.predicate is not None else _WHOLE_BATCH_ROWS,
        )
        table = scanner.to_table()
        if left_over is not None and table.num_rows:
            table = self._keep_matching(table, left_over)
        if table.num_rows == 0:
            return empty_scanned(self.schema)
        if self.dtype_backend is None:
            # (eager's strings have 64-bit offsets: joined and cast in one go)
            for i, column in enumerate(table.columns):
                if pa.types.is_string(column.type):
                    joined = joined_as_large(column)
                    if joined is not None:
                        table = table.set_column(i, table.field(i).name, joined)
        arrays = scanned_arrays(
            table,
            self.dtype_backend,
            0,
            schema=self.schema,
            index=context.source_index_read,
        )
        for name, arr in arrays.items():
            if isinstance(arr, pa.ChunkedArray):
                arrays[name] = one_chunk(arr)
        return arrays

    def _read_numbers(self, dataset: ds.Dataset) -> ArrayDict:
        """The number and timestamp columns that eager reads as NumPy, all row
        groups. Each thread decodes some rows and writes them to their place in
        the result: the decoded columns are never held whole beside it, and are
        copied while they are in the cache. Empty where that is not done: small
        files, or a column without any."""
        if self.dtype_backend is not None or not isinstance(
            dataset, ds.FileSystemDataset
        ):
            return {}
        fragments = list(dataset.get_fragments())
        schemas = [fragment.physical_schema for fragment in fragments]
        out: ArrayDict = {}
        kinds = {}
        for name in self.columns or dataset.schema.names:
            at = dataset.schema.get_field_index(name)
            kind = None if at < 0 else dataset.schema.field(at).type
            dtype = None
            if kind is not None and name in self.schema:
                dtype = plain_dtype(kind, self.schema[name])
            if dtype is not None and all(
                schema.get_field_index(name) >= 0 and schema.field(name).type == kind
                for schema in schemas
            ):
                kinds[name] = dtype
        if not kinds:
            return {}
        tasks, n = placed_tasks(fragments)
        if n < _PLACED_MIN_ROWS:
            return {}
        out = {name: np.empty(n, dtype) for name, dtype in kinds.items()}
        names = list(kinds)
        failed: list[str] = []

        def read(file: pq.ParquetFile, task: Task, use_threads: bool) -> None:
            _, groups, (start,) = task
            if failed:
                return
            table = file.read_row_groups(groups, names, use_threads=use_threads)
            for name, column in zip(table.column_names, table.columns, strict=True):
                if not put_values(column, out[name], start):
                    failed.append(name)

        for _ in read_in_order(tasks, read, lambda task: None, names, self.path):
            pass
        # (missing integers that the file's statistics do not tell of)
        return {} if failed else out

    def _read_few_texts(self, dataset: ds.Dataset) -> ArrayDict:
        """The text columns of few different texts, all row groups. Arrow reads the
        codes that the file has, in a tenth of the time it takes to make them into
        texts, and ``texts_of`` writes the texts side by side."""
        rows = self.file_rows()
        if (
            rows < _PLACED_MIN_ROWS
            or self.dtype_backend is not None
            or not isinstance(dataset, ds.FileSystemDataset)
        ):
            return {}
        # (Arrow hashes each text of a dictionary: with more than about a byte a row
        # of them, that takes as long as reading the texts)
        columns = set(self.columns or dataset.schema.names)
        names = [
            name
            for name, kind in self.codable(columns, limit=rows).items()
            if pa.types.is_large_string(kind)
        ]
        if not names:
            return {}

        def read(file: pq.ParquetFile, task: Task, use_threads: bool) -> ArrayDict:
            table = file.read_row_groups(task[1], names, use_threads=use_threads)
            return dict(zip(table.column_names, table.columns, strict=True))

        tasks, _ = placed_tasks(list(dataset.get_fragments()))
        chunks: dict[str, list[pa.DictionaryArray]] = {name: [] for name in names}
        for part in read_in_order(tasks, read, lambda task: names, names, self.path):
            for name in names:
                chunks[name] += part[name].chunks  # type: ignore[union-attr]
        return {name: texts_of(chunks.pop(name)) for name in names}

    def _read_filtered_first(self, dataset: ds.Dataset) -> ArrayDict | None:
        """The scan read as the predicate's columns first and the other
        columns late, for the rows a top-k above keeps only
        (physical/scan/parquet_late.py). None when that does not pay: no
        predicate, no top-k above, or narrow other columns.

        Without a top-k above, all matching rows are read in the end, and
        the row groups without a match are already skipped by the filtered
        read through their statistics: reading the predicate's columns
        first only adds a pass."""
        from pandas import get_option

        if (
            self.predicate is None
            or not self.top_k_above
            or self.key_filters
            or self.group_filters
            or not get_option("compute.lazy.late_gather")
        ):
            return None
        names = list(self.columns) if self.columns else dataset.schema.names
        tested = sorted(get_referenced_columns(self.predicate))
        rest = [n for n in names if n not in tested]
        if not rest or any(n not in dataset.schema.names for n in tested):
            return None
        fragments = list(dataset.get_fragments())
        width = sum(self.fragment_size(f, tuple(rest)) for f in fragments)
        tested_width = sum(self.fragment_size(f, tuple(tested)) for f in fragments)
        if width < parquet_late.LATE_MIN_WIDTH * max(tested_width, 1):
            return None
        table = fetched_dataset(dataset, tested, self.path).to_table(
            columns=tested, use_threads=arrow_use_threads()
        )
        file_rows = parquet_late.ParquetRows.of(dataset, self._convert_read, self.path)
        if table.num_rows != file_rows.num_rows:
            return None
        filter_expr = (
            None
            if searches_text(self.predicate._ir)
            else self.arrow_filter(self.predicate)
        )
        if filter_expr is not None:
            kept = _arrow_mask(table, filter_expr, self.predicate)
        else:
            kept = selection_to_numpy(self._matching_mask(table, self.predicate._ir))
        rows = np.flatnonzero(kept)
        if len(rows) == 0:
            return empty_scanned(self.schema)
        tested_out = [n for n in names if n in tested]
        arrays: dict[str, Any] = {}
        if tested_out:
            arrays.update(
                self._convert_read(
                    parquet_late.take_sorted(table.select(tested_out), rows),
                    tested_out,
                )
            )
            arrays.pop(INDEX_COL_NAME, None)
        for name in rest:
            arrays[name] = parquet_late.ParquetLateColumn(file_rows, rows, name)
        out = {name: arrays[name] for name in names}
        out[INDEX_COL_NAME] = np.arange(len(rows), dtype=np.int64)
        return with_late(out)

    def _convert_read(self, table: pa.Table, names: list[str]) -> ArrayDict:
        """Columns of a read Arrow table as the scan converts them."""
        arrays = scanned_arrays(table, self.dtype_backend, 0, names, self.schema)
        for name, arr in arrays.items():
            if isinstance(arr, pa.ChunkedArray):
                arrays[name] = one_chunk(arr)
        return arrays
