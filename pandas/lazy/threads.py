"""How many threads the lazy engine uses, in one place.

Every parallel stage (the morsel scheduler, the join, group-by and
elementwise pools, the per-call fan-outs) asks ``thread_count()``. It is
the ``compute.lazy.threads`` option when set, else the CPUs this process
may run on, capped at ``cost.MAX_WORKERS``. The shared pools are sized by
it and rebuilt when it changes (``shared_pool``).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from contextvars import copy_context
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.cost import MAX_WORKERS

if TYPE_CHECKING:
    from collections.abc import Callable

# The option's value, kept here by its callback so that a hot path does not
# go through ``get_option``. None: not set.
_configured: int | None = None
_lock = threading.Lock()


def usable_cpus() -> int:
    """CPUs this process may run on (its affinity mask where the platform
    has one: a container or ``taskset`` often allows fewer than the
    machine has)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def thread_count() -> int:
    """Threads a parallel stage may use."""
    if _configured is not None:
        return _configured
    return min(MAX_WORKERS, usable_cpus())


# Every pool of the engine names its threads ``lazy-...``; the elementwise
# pool and the morsel scheduler share the longer prefix below (a kernel
# inside a morsel must not fan out again).
_ENGINE_PREFIX = "lazy-"
_ELEMENTWISE_PREFIX = "lazy-arrow-elementwise"


def on_engine_thread() -> bool:
    """Is the caller a worker of one of the lazy engine's pools? Such a
    caller runs its work inline: waiting on a pool from inside it can
    deadlock, and its siblings already hold the cores."""
    return threading.current_thread().name.startswith(_ENGINE_PREFIX)


def on_elementwise_thread() -> bool:
    """Is the caller a worker of the elementwise pool or the morsel
    scheduler?"""
    return threading.current_thread().name.startswith(_ELEMENTWISE_PREFIX)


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

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        return super().submit(copy_context().run, fn, *args, **kwargs)


def in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` bound to a copy of the calling thread's context, for a thread
    started by hand."""
    return partial(copy_context().run, fn)


_pools: dict[str, LazyPool] = {}


def shared_pool(
    prefix: str, limit: int | None = None, workers: int | None = None
) -> LazyPool:
    """The engine's pool whose threads are named ``prefix...``, created on
    first use. It has ``thread_count()`` workers (at most ``limit``), or
    ``workers`` when given, and is replaced when that number changes: the
    old pool finishes its running tasks and winds down."""
    if workers is None:
        workers = thread_count()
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
            _pools[prefix] = pool
        return pool


def elementwise_pool() -> LazyPool:
    """The pool row slices of elementwise kernels run on. Work already on
    one of its threads (``on_elementwise_thread``) must not wait on it."""
    return shared_pool(_ELEMENTWISE_PREFIX)
