"""Row groups of Parquet files read side by side, and handed on in order."""

from __future__ import annotations

from collections import deque
from concurrent.futures import wait
import itertools
from typing import TYPE_CHECKING

import numpy as np
from pyarrow.fs import LocalFileSystem

from pandas.lazy.backends.parquet_files import (
    LocalFile,
    group_rows,
)
from pandas.lazy.fetch import (
    Ahead,
    Fetched,
    StoredFile,
    ranges_of,
)
from pandas.lazy.physical.scan.row_groups import groups_left
from pandas.lazy.threads import (
    READ_PREFIX,
    arrow_use_threads,
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )
    from concurrent.futures import Future

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.physical.scan.row_groups import RowGroupTest


# Tasks read beyond one per thread, so that a thread that finishes before
# the task the batches wait on starts another
READ_AHEAD = 2


# With more files than these, one is closed after each task
_FILES_KEPT_OPEN = 32


# A read of a file's row groups: (file fragment, row group ids, the number
# in the whole scan of each row group's first row).
Task = tuple["ds.ParquetFileFragment", list[int], list[int]]


def tasks_of(
    fragments: list[ds.ParquetFileFragment],
    test: pc.Expression | None,
    rows: int,
    tests: Sequence[RowGroupTest] = (),
) -> list[Task]:
    """The row groups that may have rows for which ``test`` holds, by their statistics
    (None: all), without those that ``tests`` rule out. In tasks of ``rows`` rows or a
    little more; each a task of its own if they are too few for a task per core."""
    # (of each file, with their sizes and the number of their first row)
    found: list[tuple[ds.ParquetFileFragment, list[tuple[int, int, int]]]] = []
    start = 0
    for fragment in fragments:
        pieces = [fragment] if test is None else fragment.split_by_row_group(test)
        kept = {group for piece in pieces for group, _ in group_rows(piece)}
        kept = groups_left(fragment.metadata, kept, tests)
        groups = []
        for group, size in group_rows(fragment):
            if group in kept:
                groups.append((group, size, start))
            start += size
        found.append((fragment, groups))
    if sum(n for _, groups in found for _, n, _ in groups) < rows * thread_count():
        rows = 1
    tasks: list[Task] = []
    for fragment, groups in found:
        ids: list[int] = []
        firsts: list[int] = []
        n = 0
        for group, size, first in groups:
            ids.append(group)
            firsts.append(first)
            n += size
            if n >= rows:
                tasks.append((fragment, ids, firsts))
                ids, firsts, n = [], [], 0
        if ids:
            tasks.append((fragment, ids, firsts))
    return tasks


def read_in_order(
    tasks: list[Task],
    read_task: Callable[[pq.ParquetFile, Task, bool], ArrayDict | None],
    coded: Callable[[Task], list[str] | None],
    columns: Sequence[str],
) -> Iterator[ArrayDict]:
    """``read_task`` of the open file and row groups of each task, in order
    (None results left out); up to a thread per core read side by side, each
    decoding its own row groups. With fewer tasks than cores each is told
    (its last argument) to decode its columns side by side too. ``coded``:
    the text columns of a task's file to read as dictionary codes. ``columns``: all
    that ``read_task`` reads, which for files at a URL is fetched ahead."""
    if not tasks:
        return
    metadata: dict[str, pq.FileMetaData] = {}
    for fragment, _, _ in tasks:
        if fragment.path not in metadata:
            metadata[fragment.path] = fragment.metadata

    # Files that no thread reads at the moment. (Opening one takes 1 to 3 ms, a
    # tenth of reading a task; one reader serves one thread at a time.)
    idle: dict[tuple[str, tuple[str, ...]], list[pq.ParquetFile]] = {}

    def read(task: Task, fetched: Fetched | None) -> ArrayDict | None:
        fragment = task[0]
        names = coded(task) or []
        if fetched is not None:
            return read_task(fetched.parquet(metadata[fragment.path], names), task, few)
        files = idle.setdefault((fragment.path, tuple(names)), [])
        try:
            file = files.pop()
        except IndexError:
            file = LocalFile(
                fragment.path,
                filesystem=fragment.filesystem,
                metadata=metadata[fragment.path],
                read_dictionary=names,
            )
        arrays = read_task(file, task, few)
        if len(metadata) <= _FILES_KEPT_OPEN:
            files.append(file)
        return arrays

    width = max(thread_count(), 1)
    few = len(tasks) < width and arrow_use_threads()
    ahead = None
    todo: Iterator[tuple[Task, Fetched | None]] = zip(
        tasks, itertools.repeat(None), strict=False
    )
    if not isinstance(tasks[0][0].filesystem, LocalFileSystem):
        todo = ahead = _fetched_ahead(tasks, columns)
    if len(tasks) == 1:
        arrays = read(*next(todo))
        if arrays is not None:
            yield arrays
        return
    # (with cores to spare, the kernels may use them too)
    pool = shared_pool("lazy-scan-read" if few else READ_PREFIX, workers=width)
    pending: deque[Future[ArrayDict | None]] = deque()
    try:
        for task, fetched in itertools.islice(todo, width + READ_AHEAD):
            pending.append(pool.submit(read, task, fetched))
        while pending:
            arrays = pending[0].result()
            pending.popleft()
            for task, fetched in itertools.islice(todo, 1):
                pending.append(pool.submit(read, task, fetched))
            if arrays is not None:
                yield arrays
            if ahead is not None:
                ahead.go_on()
    finally:
        # (an error, or no more rows are wanted)
        if ahead is not None:
            ahead.stop()
        wait([future for future in pending if not future.cancel()])


def _fetched_ahead(tasks: list[Task], columns: Sequence[str]) -> Ahead[Task]:
    """The tasks with the bytes of ``columns`` in their row groups."""
    files: dict[str, StoredFile] = {}

    def fetch(task: Task) -> Fetched:
        fragment, groups, _ = task
        path = fragment.path
        if path not in files:
            files[path] = StoredFile(fragment.filesystem, path)
        return Fetched(files[path], ranges_of(fragment.metadata, groups, columns))

    return Ahead(tasks, fetch)


def row_numbers(task: Task) -> np.ndarray:
    """The number in the whole scan of each row of a task's row groups."""
    fragment, groups, firsts = task
    sizes = dict(group_rows(fragment))
    return np.concatenate(
        [
            np.arange(f, f + sizes[g], dtype=np.int64)
            for g, f in zip(groups, firsts, strict=True)
        ]
    )


# Rows of the row groups that a thread decodes at once for ``_read_numbers``: more
# do not stay in its cache. (Below as many rows as the second, there is little to
# gain.)
_PLACED_ROWS = 1 << 18


def placed_tasks(
    fragments: list[ds.ParquetFileFragment],
) -> tuple[list[Task], int]:
    """All row groups in tasks of ``_PLACED_ROWS`` or a little more, each with the
    number of its first row, and how many rows there are."""
    tasks: list[Task] = []
    n = 0
    for fragment in fragments:
        groups: list[int] = []
        start = n
        for group, rows in group_rows(fragment):
            groups.append(group)
            n += rows
            if n - start >= _PLACED_ROWS:
                tasks.append((fragment, groups, [start]))
                groups, start = [], n
        if groups:
            tasks.append((fragment, groups, [start]))
    return tasks, n
