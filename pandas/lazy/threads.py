"""How many threads the lazy engine uses, in one place.

Every parallel stage (the morsel scheduler, the join, group-by and
elementwise pools, the per-call fan-outs) asks ``thread_count()``. It is
the ``compute.lazy.threads`` option when set, else the CPUs this process
may run on, capped at ``cost.MAX_WORKERS``. The shared pools are sized by
it and rebuilt when it changes (``shared_pool``).
"""

from __future__ import annotations

from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from contextlib import contextmanager
from contextvars import copy_context
from functools import (
    cache,
    partial,
)
import itertools
import os
from pathlib import Path
from queue import (
    Empty,
    SimpleQueue,
)
import threading
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
)

from pandas.lazy.control_groups import control_groups
from pandas.lazy.cost import MAX_WORKERS

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

_T = TypeVar("_T")

# The option's value, kept here by its callback so that a hot path does not
# go through ``get_option``. None: not set.
_configured: int | None = None
_lock = threading.Lock()


def usable_cpus() -> int:
    """CPUs this process may run on (its affinity mask where the platform has one, and
    the processor time that its container gets: often fewer than the machine has)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(n, _cpus_of_container() or n))


@cache
def _cpus_of_container() -> int | None:
    """How many CPUs the limits of this process's control groups are worth, rounded up;
    None without one. With more threads, all of them stop once the time is used up."""
    found = []
    for group in control_groups("cpu"):
        try:
            if (group / "cpu.max").exists():
                time, period = (group / "cpu.max").read_text(encoding="ascii").split()
            else:
                time = (group / "cpu.cfs_quota_us").read_text(encoding="ascii")
                period = (group / "cpu.cfs_period_us").read_text(encoding="ascii")
            if int(time) > 0:
                found.append(-(-int(time) // int(period)))
        except (OSError, ValueError):  # no limit: "max"
            continue
    return min(found, default=None)


@cache
def usable_cores() -> int:
    """The processor cores behind ``usable_cpus``: often two of these are the two
    hardware threads of one core. As many as those where that is not known."""
    try:
        cores = {
            Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            .read_text(encoding="ascii")
            .strip()
            for cpu in os.sched_getaffinity(0)
        }
    except (AttributeError, OSError):
        return usable_cpus()
    return max(1, min(len(cores), usable_cpus()))


def thread_count() -> int:
    """Threads a parallel stage may use."""
    if _configured is not None:
        return _configured
    return min(MAX_WORKERS, usable_cpus())


# The rows from which a stage pays for threads were measured on this many of them.
_GATES_MEASURED_ON = 4


def threads_for(n: int, min_rows: int) -> int:
    """Threads for a stage over ``n`` rows that pays for them from ``min_rows`` on:
    none has fewer rows than each of four threads has there. (Sixteen threads on
    the rows of four took longer: TPC-DS at scale 1, 4.3 s against 3.6.) Nor more than
    one for each core: such a stage waits for memory, and a core's second thread only
    adds to that (scale 10, 8 cores: 17.9 s on 8 threads, 18.7 on 16). The morsel
    scheduler, whose work is in the processor's cache, does use it."""
    if n < min_rows:
        return 1
    most = min(thread_count(), usable_cores())
    return min(most, max(2, _GATES_MEASURED_ON * n // max(min_rows, 1)))


# The turns that threads take at the cores (``core_turn``), for each number of them
_turns: dict[int, SimpleQueue[None]] = {}
_turn = threading.local()

# A thread that waited this long (seconds) for a turn goes ahead without one: who
# holds the turns may be waiting for it.
_LONGEST_WAIT = 0.05


@contextmanager
def core_turn() -> Iterator[None]:
    """Hold one of as many turns as the engine may use threads. The inputs of a join
    that run side by side each hand work to the pools, and with more busy threads than
    cores the one with the interpreter lock is often not running: the others wait
    milliseconds for it (TPC-DS q4, q14 and q23 were 10% faster on 2 threads than
    on 4)."""
    if getattr(_turn, "held", False):
        yield
        return
    n = thread_count()
    turns = _turns.get(n)
    if turns is None:
        with _lock:
            turns = _turns.get(n)
            if turns is None:
                turns = SimpleQueue()
                for _ in range(n):
                    turns.put(None)
                _turns[n] = turns
    try:
        turns.get(timeout=_LONGEST_WAIT)
    except Empty:
        turns = None
    _turn.held = True
    try:
        yield
    finally:
        _turn.held = False
        if turns is not None:
            turns.put(None)


def _in_turn[T](fn: Callable[..., T], /, *args: object, **kwargs: object) -> T:
    with core_turn():
        return fn(*args, **kwargs)


# Every pool of the engine names its threads ``lazy-...``; the elementwise
# pool and the morsel scheduler share the longer prefix below (a kernel
# inside a morsel must not fan out again).
_ENGINE_PREFIX = "lazy-"
_ELEMENTWISE_PREFIX = "lazy-arrow-elementwise"
# The threads that read a file's row groups side by side and test the
# scan's predicate on each: its kernels must not fan out either
READ_PREFIX = f"{_ELEMENTWISE_PREFIX}-read"


# The threads that run the inputs of a join or concat side by side
INPUTS_PREFIX = f"{_ENGINE_PREFIX}inputs"


# The pool whose task the calling thread is running in place of one of the
# pool's workers (``LazyPool.map`` runs its first task on the caller): that
# task is treated as running on the pool.
_standing_in = threading.local()


def pool_name() -> str:
    """The name of the thread that the caller runs on, or stands in for."""
    return getattr(_standing_in, "prefix", None) or threading.current_thread().name


def on_engine_thread() -> bool:
    """Is the caller a worker of one of the lazy engine's pools? Such a
    caller runs its work inline: waiting on a pool from inside it can
    deadlock, and its siblings already hold the cores. (Not one that runs an input of
    a join: it may wait for the pools, and the other inputs often leave cores free.)"""
    name = pool_name()
    return name.startswith(_ENGINE_PREFIX) and not name.startswith(INPUTS_PREFIX)


def on_elementwise_thread() -> bool:
    """Is the caller a worker of the elementwise pool or the morsel
    scheduler?"""
    return pool_name().startswith(_ELEMENTWISE_PREFIX)


@contextmanager
def standing_in_for(prefix: str) -> Iterator[None]:
    """Mark the calling thread as running one of the pool ``prefix``'s
    tasks (an empty prefix: no pool of the engine)."""
    before = getattr(_standing_in, "prefix", None)
    _standing_in.prefix = prefix or None
    try:
        yield
    finally:
        _standing_in.prefix = before


def arrow_use_threads() -> bool:
    """May an Arrow call made here use Arrow's own thread pool?

    Not with one thread configured, and not from inside one of the lazy
    engine's own pools (their threads are named ``lazy-...``): there the
    cores are already taken by sibling tasks, and a multi-threaded Arrow
    kernel under each would run workers times Arrow's pool. Arrow sizes
    that pool itself (``pyarrow.set_cpu_count``); the lazy engine does
    not change it.
    """
    if thread_count() <= 1:
        return False
    return not on_engine_thread()


def _set_configured(value: int | None) -> None:
    global _configured
    _configured = value


def _on_option_change(key: str) -> None:
    from pandas._config import get_option

    _set_configured(get_option(key))


class LazyPool(ThreadPoolExecutor):
    """Thread pool whose tasks run in a copy of the submitting thread's
    context, so what a query scopes with context variables (its conversion
    and strict-mode ledgers, NumPy's error state) holds in its workers and
    never reaches another query's. Every pool of the engine is one."""

    # Whether each task holds a ``core_turn``: for tasks that compute and wait for none
    takes_turns = False

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        run = copy_context().run
        if self.takes_turns:
            return super().submit(run, _in_turn, fn, *args, **kwargs)
        return super().submit(run, fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        # (what a failed query leaves may be collected on a thread of its own pool,
        # which cannot wait for itself)
        super().shutdown(wait=False, cancel_futures=cancel_futures)
        if wait:
            for thread in self._threads - {threading.current_thread()}:
                thread.join()

    def map(
        self,
        fn: Callable[..., _T],
        *iterables: Iterable[object],
        timeout: float | None = None,
        chunksize: int = 1,
    ) -> Iterator[_T]:
        """``Executor.map`` whose tasks are taken in turn by the calling thread and by
        no more workers than there are tasks for: the caller would only wait, and
        handing a task to a sleeping worker costs ~0.03-0.2 ms, as much as a whole
        cheap kernel over 2M rows. The caller runs them as if on the pool
        (``on_engine_thread`` is true in them). The first error is raised when the
        results reach it, and the tasks after it may not have run."""
        calls = list(zip(*iterables, strict=False))
        if not calls:
            return iter(())
        tasks = _Tasks(fn, calls)
        helpers = [
            self.submit(tasks.run)
            for _ in range(min(self._max_workers, len(calls)) - 1)
        ]
        with standing_in_for(self._thread_name_prefix or ""):
            copy_context().run(tasks.run)
        for helper in reversed(helpers):
            if not helper.cancel():
                break
        return tasks.results(timeout)


class _Tasks[T]:
    """Calls of ``fn`` that several threads take in turn."""

    def __init__(self, fn: Callable[..., T], calls: list[tuple[object, ...]]) -> None:
        self._fn = fn
        self._calls = calls
        self._next = itertools.count()
        self._found: dict[int, T] = {}
        self._failed: dict[int, BaseException] = {}
        self._ended: SimpleQueue[None] = SimpleQueue()

    def run(self) -> None:
        """Take calls until there are no more; after a failed one they are not run."""
        while (i := next(self._next)) < len(self._calls):
            try:
                if not self._failed:
                    self._found[i] = self._fn(*self._calls[i])
            except BaseException as err:
                self._failed[i] = err
            self._ended.put(None)

    def results(self, timeout: float | None) -> Iterator[T]:
        """In the order of the calls, up to the first that failed, once all ended.
        (A thread that has not begun by then finds nothing left to do.)"""
        for _ in self._calls:
            try:
                self._ended.get(timeout=timeout)
            except Empty:
                raise TimeoutError from None
        return self._in_order()

    def _in_order(self) -> Iterator[T]:
        for i in range(len(self._calls)):
            if i in self._failed:
                raise self._failed[i]
            yield self._found.pop(i)


def in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` bound to a copy of the calling thread's context, for a thread
    started by hand."""
    return partial(copy_context().run, fn)


_pools: dict[str, LazyPool] = {}


def shared_pool(
    prefix: str,
    limit: int | None = None,
    workers: int | None = None,
    takes_turns: bool = False,
) -> LazyPool:
    """The engine's pool whose threads are named ``prefix...``, created on
    first use. It has ``thread_count()`` workers (at most ``limit``, and one for each
    core: ``threads_for``), or
    ``workers`` when given, and is replaced when that number changes: the
    old pool finishes its running tasks and winds down. ``takes_turns``: as in
    ``LazyPool``."""
    if workers is None:
        workers = min(thread_count(), usable_cores())
        if limit is not None:
            workers = min(workers, limit)
    pool = _pools.get(prefix)
    if pool is not None and pool._max_workers == workers:
        return pool
    with _lock:
        pool = _pools.get(prefix)
        if pool is None or pool._max_workers != workers:
            if pool is not None:
                pool.shutdown(wait=False)
            pool = LazyPool(max_workers=workers, thread_name_prefix=prefix)
            pool.takes_turns = takes_turns
            _pools[prefix] = pool
        return pool


def _after_fork() -> None:
    """A child process has none of its parent's threads: tasks given to the parent's
    pools would wait forever."""
    global _lock
    _lock = threading.Lock()
    _pools.clear()
    _turns.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def elementwise_pool() -> LazyPool:
    """The pool row slices of elementwise kernels run on. Work already on
    one of its threads (``on_elementwise_thread``) must not wait on it."""
    return shared_pool(_ELEMENTWISE_PREFIX, takes_turns=True)


def in_parts[T](
    n: int,
    run: Callable[[int, int], T],
    min_rows: int,
    pool: Callable[[], LazyPool] = elementwise_pool,
    part_rows: int | None = None,
) -> list[T]:
    """What ``run(lo, hi)`` returns for each part of ``n`` rows, by the threads of
    ``pool``: parts of ``part_rows`` rows, or one for each thread (``threads_for``). One
    call for all rows if they are fewer than ``min_rows``, or if the caller is itself a
    worker of one of the engine's pools."""
    threads = threads_for(n, max(min_rows, 1))
    if threads < 2 or on_engine_thread():
        return [run(0, n)]
    size = part_rows or -(-n // threads)
    return list(pool().map(lambda lo: run(lo, min(lo + size, n)), range(0, n, size)))


def on_threads[T, R](run: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """``run`` of each item, several at a time but for a caller that is itself a worker
    of one of the engine's pools."""
    if thread_count() < 2 or on_engine_thread():
        return list(map(run, items))
    return list(elementwise_pool().map(run, items))


# Rows from which cheap elementwise work is done in slices, and those of a slice for
# each thread there is
SLICED_MIN_ROWS = 500_000
SLICE_ROWS = 1 << 16


def slice_rows() -> int:
    """The rows of a slice. It stays in the processor's cache, but the threads take
    turns at Python's lock between two slices, and with short ones they mostly wait for
    it: the smallest of 16M numbers took 29 ms on four threads by 16K rows, 5 ms by 64K
    and 3 ms by 256K."""
    return SLICE_ROWS * min(thread_count(), usable_cores())


def in_slices(n: int, run: Callable[[int, int], object]) -> None:
    """``run(lo, hi)`` for each slice of ``n`` rows, or once for a short column."""
    if n < max(SLICED_MIN_ROWS, 1):
        run(0, n)
        return

    def part(lo: int, hi: int) -> None:
        step = slice_rows()
        for at in range(lo, hi, step):
            run(at, min(at + step, hi))

    in_parts(n, part, SLICED_MIN_ROWS)
