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

import os
import threading
from typing import Any

from pandas.lazy.cost import MAX_WORKERS

# Workers carry the elementwise pool's prefix: every kernel that checks it
# before fanning out stays single-threaded inside a morsel.
WORKER_PREFIX = "lazy-arrow-elementwise-morsel"

_POOL = None
_POOL_LOCK = threading.Lock()


def worker_count() -> int:
    return max(1, min(MAX_WORKERS, os.cpu_count() or 1))


def on_worker() -> bool:
    return threading.current_thread().name.startswith(WORKER_PREFIX)


def _pool():
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                from concurrent.futures import ThreadPoolExecutor

                _POOL = ThreadPoolExecutor(
                    worker_count(), thread_name_prefix=WORKER_PREFIX
                )
    return _POOL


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

    def finalize(self, states: list) -> None:
        """Runs once, on one thread, after the last morsel: merge the
        workers' states into the pipeline's result."""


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
            node = self._finished(node)
            if node is None:
                return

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
        ident = threading.get_ident()
        while True:
            with self.cond:
                while True:
                    if self.error is not None or self.done:
                        return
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
            try:
                pipeline = node.pipeline
                state = node.states.get(ident)
                if state is None:
                    state = node.states[ident] = pipeline.new_state()
                size = max(1, int(pipeline.morsel_size))
                lo = seq * size
                pipeline.run_morsel(state, seq, lo, min(lo + size, pipeline.n_rows))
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

    def build(pipeline: MorselPipeline, parent: _Node | None) -> None:
        node = _Node(pipeline, parent)
        if not pipeline.deps:
            leaves.append(node)
        for dep in pipeline.deps:
            build(dep, node)

    build(root, None)
    try:
        for leaf in leaves:
            run.activate(leaf)
    except BaseException as exc:
        run.fail(exc)
    if n_threads is None:
        n_threads = worker_count()
    if n_threads <= 1 or on_worker():
        # nested or single-threaded: this thread is the only worker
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
