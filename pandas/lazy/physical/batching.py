"""
Batches of a stream: how many rows they have within a memory budget, and
reading the next ones ahead on a thread of their own.
"""

from __future__ import annotations

from contextvars import copy_context
from queue import (
    Full,
    Queue,
)
import sys
import threading
from typing import TYPE_CHECKING

from pandas.lazy.backends.types import n_rows
from pandas.lazy.physical.base import concat_batches
from pandas.lazy.physical.partitions import grouped

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
    )

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.types import Schema

STREAM_ROWS = 1 << 20
MIN_STREAM_ROWS = 1 << 16

# batches of a stream in memory at once: those being read (a thread per
# core), those read ahead, the one aggregated and its temporaries
_BATCHES_HELD = 10


def stream_rows(budget: MemoryBudget | None, schema: Schema | None) -> int:
    """Rows per batch of a stream into a group-by: ``STREAM_ROWS``, or
    fewer when the batches held at once would pass a quarter of the
    budget (each per-batch step costs about the same however many rows it
    takes, so batches are kept as large as the budget allows)."""
    if budget is None or schema is None:
        return STREAM_ROWS
    row_bytes = sum(
        dt.numpy_dtype.itemsize
        if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "iufbmM"
        else 16
        for dt in schema.fields.values()
    )
    rows = budget.share(0.25) // max(row_bytes * _BATCHES_HELD, 1)
    return int(min(STREAM_ROWS, max(rows, MIN_STREAM_ROWS)))


class _Closed(BaseException):
    """Nobody takes what is made any more."""


def read_ahead(batches: Iterator[ArrayDict], depth: int = 2) -> Generator[ArrayDict]:
    """``batches``, made on a thread of their own up to ``depth`` ahead of
    their use: the scan's decoding and the operators above it run while
    the group-by works on the batch before."""

    def run(give: Callable[[ArrayDict], None]) -> None:
        for batch in batches:
            give(batch)

    return given_by(run, depth)


def given_by[T](run: Callable[[Callable[[T], None]], None], depth: int) -> Generator[T]:
    """What ``run`` gives to the function it is called with, in that order. It runs on
    a thread of its own, up to ``depth`` ahead, and stops when this iterator is closed.
    Its error is raised here, after all that it gave."""
    # ("given", a value), ("error", the exception) or ("done", None)
    queue: Queue[tuple[str, T | BaseException | None]] = Queue(maxsize=depth)
    closed = threading.Event()

    def put(kind: str, value: T | BaseException | None) -> None:
        while not closed.is_set():
            try:
                queue.put((kind, value), timeout=0.1)
            except Full:
                continue
            return
        raise _Closed

    def produce() -> None:
        try:
            try:
                run(lambda value: put("given", value))
            except _Closed:
                raise
            except BaseException as error:
                put("error", error)
            else:
                put("done", None)
        except _Closed:
            pass

    # (the conversion ledger of a strict collect is a context variable)
    thread = threading.Thread(
        target=copy_context().run, args=(produce,), name="stream-read", daemon=True
    )
    thread.start()
    try:
        while True:
            kind, value = queue.get()
            if kind == "done":
                return
            if kind == "error":
                assert isinstance(value, BaseException)
                raise value
            yield value  # type: ignore[misc]
    finally:
        closed.set()
        # A generator kept alive by an error's traceback may be closed only
        # as the interpreter exits, when daemon threads no longer run
        if not sys.is_finalizing():
            thread.join()


def gathered(batches: Iterable[ArrayDict], rows: int) -> Iterator[ArrayDict]:
    """``batches`` joined into pieces of about ``rows`` rows (``grouped``)."""
    for group in grouped(batches, rows, n_rows):
        yield concat_batches(group, None)


def with_first(
    first: ArrayDict | None, rest: Iterator[ArrayDict]
) -> Iterator[ArrayDict]:
    """``first`` again, which was looked at, and the ``rest`` of its batches
    (closed with this one, as ``itertools.chain`` does not)."""
    if first is not None:
        yield first
    yield from rest
