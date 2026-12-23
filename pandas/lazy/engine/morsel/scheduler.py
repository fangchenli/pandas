"""
The morsel scheduler: one process-wide worker pool over a passive claim
structure.

A query hands the scheduler a tree of pipelines (a pipeline depends on the
pipelines that build what its operators read, such as join tables). Workers
dispatch themselves: each claims the next morsel of a ready pipeline, runs
the pipeline's whole operator chain on it and hands the result to the
pipeline's sink, keeping its own state per pipeline. The worker that
finishes a pipeline's last morsel finalizes it and readies its parent.
No thread hands work to another, and every query shares the same threads,
so the thread budget holds however many pipelines are in flight.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from pandas.lazy.threads import (
    shared_pool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.threads import LazyPool


# Workers carry the elementwise pool's prefix: every kernel that checks it
# before fanning out stays single-threaded inside a morsel.
WORKER_PREFIX = "lazy-arrow-elementwise-morsel"


def worker_count() -> int:
    return thread_count()


def on_worker() -> bool:
    return threading.current_thread().name.startswith(WORKER_PREFIX)


def _pool() -> LazyPool:
    return shared_pool(WORKER_PREFIX)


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

    def run_morsel(self, state: Any, seq: int, lo: int, hi: int) -> None:
        """Run the operator chain on source rows ``lo:hi`` (morsel number
        ``seq``) and hand the result to the sink's part in ``state``."""
        raise NotImplementedError

    def flush(self, state: Any) -> None:
        """Runs on a worker, with its own state, when it finds the source
        exhausted after a morsel: work the state still holds back (a
        partial batch) is done here, by several workers at once, not in
        ``finalize``. Not every state is flushed: a worker that moved on
        before the last morsel was claimed never comes back."""

    def finalize(self, states: list[Any]) -> None:
        """Runs once, on one thread, after the last morsel: merge the
        workers' states into the pipeline's result. Independent parts of
        the merge go through ``fork`` to use the idle workers."""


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
        self.in_flight = 0
        self.finalizing = False
        self.states: dict[int, Any] = {}


class _Run:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.ready: list[_Node] = []
        self.error: BaseException | None = None
        self.done = False
        self.tasks: list[Any] = []
        self.inline = False

    def fork(self, tasks: list[Callable[..., Any]]) -> list[int | None]:
        if self.inline:
            return [task() for task in tasks]
        group = _Group(len(tasks))
        with self.cond:
            self.tasks.extend(
                (group, i, task) for i, task in enumerate(reversed(tasks))
            )
            self.cond.notify_all()
        while True:
            with self.cond:
                while True:
                    if self.tasks:
                        item = self.tasks.pop()
                        break
                    if group.remaining == 0 or self.error is not None:
                        item = None
                        break
                    self.cond.wait()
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
                self.cond.notify_all()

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
                    self.cond.notify_all()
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

    def work(self) -> None:
        previous = getattr(_current, "run", None)
        _current.run = self
        try:
            self._work()
        finally:
            _current.run = previous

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
                        if cand.cursor < cand.n_morsels:
                            node = cand
                            break
                    if node is not None:
                        seq = node.cursor
                        node.cursor += 1
                        node.in_flight += 1
                        break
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
                size = max(1, int(pipeline.morsel_size))
                lo = seq * size
                pipeline.run_morsel(state, seq, lo, min(lo + size, pipeline.n_rows))
                if node.cursor >= node.n_morsels:
                    # no morsel left to claim: this state is complete
                    pipeline.flush(state)
                with self.cond:
                    node.in_flight -= 1
                    last = (
                        node.cursor >= node.n_morsels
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
    run = _Run()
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
    if n_threads is None:
        n_threads = worker_count()
    if n_threads <= 1 or on_worker():
        # nested or single-threaded: this thread is the only worker
        run.inline = True
        run.work()
    else:
        pool = _pool()
        futures = [pool.submit(run.work) for _ in range(n_threads)]
        for fut in futures:
            fut.result()
    if run.error is not None:
        raise run.error
    if not run.done:  # pragma: no cover - a scheduler bug, never a user error
        raise RuntimeError("morsel scheduler stopped before the root finished")
