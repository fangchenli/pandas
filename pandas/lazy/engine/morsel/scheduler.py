"""
The morsel scheduler: one process-wide worker pool over a passive claim
structure.

A query hands the scheduler a tree of pipelines (a pipeline depends on the
pipelines that build what its operators read, such as join tables). Workers
dispatch themselves: each claims the next morsel of a ready pipeline, runs
the pipeline's whole operator chain on it and hands the result to the
pipeline's sink, keeping its own state per pipeline. The worker that
finishes a pipeline's last morsel finalizes it and readies its parent.
The thread that asked is the first worker; those of the pool, which all
queries share, join as there is work for them.
"""

from __future__ import annotations

from contextlib import nullcontext
import itertools
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy import cost
from pandas.lazy.threads import (
    core_turn,
    pool_name,
    shared_pool,
    standing_in_for,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from pandas.lazy.threads import LazyPool


# Workers carry the elementwise pool's prefix: every kernel that checks it
# before fanning out stays single-threaded inside a morsel.
WORKER_PREFIX = "lazy-arrow-elementwise-morsel"


def worker_count() -> int:
    return thread_count()


def on_worker() -> bool:
    return pool_name().startswith(WORKER_PREFIX)


def _pool() -> LazyPool:
    return shared_pool(WORKER_PREFIX, workers=worker_count())


class MorselPipeline:
    """A source cut into morsels, an operator chain and a sink.

    Subclasses set ``n_rows`` and ``morsel_size`` (by the end of
    ``prepare``) and implement the four hooks. ``deps`` are the pipelines
    whose results this one reads; they are finalized before ``prepare``.
    """

    deps: tuple[MorselPipeline, ...] = ()
    n_rows: int = 0
    morsel_size: int = 1

    def prepare(self) -> None:
        """Runs once, on one thread, after every dependency is finalized
        and before the first morsel."""

    def new_state(self) -> Any:
        """A worker's own state for this pipeline (scratch buffers, the
        sink's thread-local part)."""
        return None

    def run_morsel(self, state: Any, lo: int, hi: int) -> int:
        """Run the operator chain on source rows ``lo:hi`` and hand the result to
        the sink's part in ``state``. How many rows it kept."""
        raise NotImplementedError

    def flush(self, state: Any) -> None:
        """Runs on a worker, with its own state, when it finds the source
        exhausted after a morsel: work the state still holds back (a
        partial batch) is done here, by several workers at once, not in
        ``finalize``. Maybe more than once, if parts of a long morsel come up. Not
        every state is flushed: a worker that moved on before the last morsel was
        claimed never comes back."""

    def finalize(self, states: list[Any]) -> None:
        """Runs once, on one thread, after the last morsel: merge the
        workers' states into the pipeline's result. Independent parts of
        the merge go through ``fork`` to use the idle workers."""


# A morsel of so many times the least rows is given back in parts, of so many times
# these, if its first ones keep at least this share
_LONG_FROM = 4
_PART = 2
_MANY_KEPT = 1 / 8


class _Group:
    """The tasks of one ``fork`` call."""

    __slots__ = ("error", "remaining", "results")

    def __init__(self, n: int) -> None:
        self.remaining = n
        self.results: list[Any] = [None] * n
        self.error: BaseException | None = None


_current = threading.local()


def fork(tasks: list[Callable[..., Any]]) -> list[int | None]:
    """Run the zero-argument callables ``tasks`` and return their results
    in order. Inside a scheduler run the idle workers take them (the
    caller works too); elsewhere they run one after the other."""
    run = getattr(_current, "run", None)
    if run is None or len(tasks) < 2:
        return [task() for task in tasks]
    return run.fork(tasks)


class _Node:
    __slots__ = (
        "cursor",
        "finalizing",
        "in_flight",
        "n_morsels",
        "parent",
        "parts",
        "pending",
        "pipeline",
        "states",
    )

    def __init__(self, pipeline: MorselPipeline, parent: _Node | None) -> None:
        self.pipeline = pipeline
        self.parent = parent
        self.pending = len(pipeline.deps)
        self.cursor = 0
        self.n_morsels = 0
        self.parts: list[tuple[int, int]] = []  # of long morsels, to be claimed
        self.in_flight = 0
        self.finalizing = False
        self.states: dict[int, Any] = {}

    def has_rows(self) -> bool:
        """Whether there is a morsel to claim, or a part of one."""
        return self.cursor < self.n_morsels or bool(self.parts)

    def claim(self) -> tuple[int, int]:
        """The rows of the next one. (Under the lock.)"""
        self.in_flight += 1
        if self.parts:
            return self.parts.pop()
        size = max(1, int(self.pipeline.morsel_size))
        lo = self.cursor * size
        self.cursor += 1
        return lo, min(lo + size, self.pipeline.n_rows)


class _Run:
    """Pipelines being run by the thread that asked for them and by workers of the
    pool, which join as there is work for them: at most ``n_threads`` in all."""

    def __init__(self, n_threads: int = 1) -> None:
        self.cond = threading.Condition()
        # (for those that wait for the tasks of their ``fork``)
        self.joined = threading.Condition(self.cond._lock)  # type: ignore[attr-defined]
        self.idle = 1  # those that wait for work, at first the thread itself
        self.spare = n_threads - 1  # the workers that have not been asked to join
        self.workers: list[Future[None]] = []
        self.ready: list[_Node] = []
        self.error: BaseException | None = None
        self.done = False
        self.tasks: list[Any] = []
        self.inline = False

    def _call_workers(self, n: int) -> None:
        """Get ``n`` more threads to work, if there are as many. (Under the lock.)"""
        woken = min(n, self.idle)
        self.idle -= woken
        self.cond.notify(woken)
        joining = min(n - woken, self.spare)
        if joining > 0:
            self.spare -= joining
            pool = _pool()
            self.workers.extend(pool.submit(self.work) for _ in range(joining))

    def fork(self, tasks: list[Callable[..., Any]]) -> list[int | None]:
        if self.inline:
            return [task() for task in tasks]
        group = _Group(len(tasks))
        with self.cond:
            self.tasks.extend(
                (group, i, task) for i, task in enumerate(reversed(tasks))
            )
            self._call_workers(len(tasks) - 1)
            self.joined.notify_all()
        while True:
            with self.cond:
                while True:
                    if self.tasks:
                        item = self.tasks.pop()
                        break
                    if group.remaining == 0 or self.error is not None:
                        item = None
                        break
                    self.joined.wait()
            if item is None:
                break
            self._run_task(item)
        if group.error is not None:
            raise group.error
        if self.error is not None:
            raise self.error
        return group.results[::-1]

    def _run_task(self, item: tuple[Any, int, Callable[..., Any]]) -> None:
        group, i, task = item
        try:
            group.results[i] = task()
        except BaseException as exc:
            if group.error is None:
                group.error = exc
        finally:
            with self.cond:
                group.remaining -= 1
                if group.remaining == 0:
                    self.joined.notify_all()

    def activate(self, node: _Node) -> None:
        """Prepare a node whose dependencies are done and make its morsels
        claimable; a node with no rows is finalized on the spot."""
        while True:
            pipeline = node.pipeline
            pipeline.prepare()
            size = max(1, int(pipeline.morsel_size))
            node.n_morsels = -(-int(pipeline.n_rows) // size)
            if node.n_morsels:
                with self.cond:
                    self.ready.append(node)
                    # (a worker that came here goes on with one of them)
                    working = getattr(_current, "run", None) is self
                    self._call_workers(node.n_morsels - working)
                return
            pipeline.finalize([])
            parent = self._finished(node)
            if parent is None:
                return
            node = parent

    def _finished(self, node: _Node) -> _Node | None:
        """Record a finalized node; return its parent when that is now
        ready to activate."""
        with self.cond:
            if node in self.ready:
                self.ready.remove(node)
            parent = node.parent
            if parent is None:
                self.done = True
                self.cond.notify_all()
                return None
            parent.pending -= 1
            return parent if parent.pending == 0 else None

    def fail(self, exc: BaseException) -> None:
        with self.cond:
            if self.error is None:
                self.error = exc
            self.cond.notify_all()
            self.joined.notify_all()

    def work(self) -> None:
        previous = getattr(_current, "run", None)
        _current.run = self
        try:
            self._work()
        finally:
            _current.run = previous

    def _run_morsel(self, node: _Node, state: Any, lo: int, hi: int) -> None:
        """Run a morsel, or its first rows: the others go back in parts if most of the
        work is still to come. (Where a filter keeps the rows of one month, few morsels
        have nearly all of it, and one thread each would be left with them.)"""
        run = node.pipeline.run_morsel
        first = cost.MORSEL_SIZE
        if self.inline or hi - lo < _LONG_FROM * first:
            run(state, lo, hi)
            return
        # (by the rows, not by the time: sums of floats are the same every time)
        kept = run(state, lo, lo + first)
        lo += first
        if kept < _MANY_KEPT * first:
            run(state, lo, hi)
            return
        n = (hi - lo) // (_PART * first)
        cuts = [lo + (hi - lo) * i // n for i in range(n + 1)]
        with self.cond:
            node.parts.extend(itertools.pairwise(cuts))
            self._call_workers(n - 1)

    def _work(self) -> None:
        ident = threading.get_ident()
        while True:
            task = None
            with self.cond:
                while True:
                    if self.error is not None or self.done:
                        return
                    if self.tasks:
                        task = self.tasks.pop()
                        break
                    node = None
                    for cand in self.ready:
                        if cand.has_rows():
                            node = cand
                            break
                    if node is not None:
                        lo, hi = node.claim()
                        break
                    self.idle += 1
                    self.cond.wait()
            if task is not None:
                self._run_task(task)
                continue
            assert node is not None
            try:
                pipeline = node.pipeline
                state = node.states.get(ident)
                if state is None:
                    state = node.states[ident] = pipeline.new_state()
                with core_turn():
                    self._run_morsel(node, state, lo, hi)
                if not node.has_rows():
                    # no morsel left to claim: this state is complete
                    pipeline.flush(state)
                with self.cond:
                    node.in_flight -= 1
                    last = (
                        not node.has_rows()
                        and node.in_flight == 0
                        and not node.finalizing
                    )
                    if last:
                        node.finalizing = True
                if last:
                    pipeline.finalize(list(node.states.values()))
                    parent = self._finished(node)
                    if parent is not None:
                        self.activate(parent)
            except BaseException as exc:
                self.fail(exc)
                return


def run_pipelines(root: MorselPipeline, n_threads: int | None = None) -> None:
    """Run ``root`` and everything it depends on to completion."""
    if n_threads is None:
        n_threads = worker_count()
    if on_worker():
        n_threads = 1
    run = _Run(n_threads)
    leaves: list[_Node] = []

    # depth first, as a recursion would (a closure that calls itself is a
    # reference cycle, which would keep the pipelines until the garbage
    # collector ran)
    stack: list[tuple[MorselPipeline, _Node | None]] = [(root, None)]
    while stack:
        pipeline, parent = stack.pop()
        node = _Node(pipeline, parent)
        if not pipeline.deps:
            leaves.append(node)
        stack.extend((dep, node) for dep in reversed(pipeline.deps))
    try:
        for leaf in leaves:
            run.activate(leaf)
    except BaseException as exc:
        run.fail(exc)
    # (nested or single-threaded: this thread is the only worker)
    run.inline = n_threads <= 1
    with nullcontext() if on_worker() else standing_in_for(WORKER_PREFIX):
        run.work()
    for worker in run.workers:
        if not worker.cancel():
            worker.result()
    if run.error is not None:
        raise run.error
    if not run.done:  # pragma: no cover - a scheduler bug, never a user error
        raise RuntimeError("morsel scheduler stopped before the root finished")
