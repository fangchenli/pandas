"""
The memory of large NumPy columns, kept for the next ones while queries run.

``kept_memory`` surrounds a query. What its columns free is used again
(``_libs/lazy_memory.pyx``), up to a share of its budget, and goes back to the system
once no query has run for a moment.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from typing import TYPE_CHECKING

from pandas._libs import lazy_memory

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.budget import MemoryBudget

# Share of a query's budget that freed blocks may take, and of one that the user set
_KEPT_SHARE = 1 / 4
_KEPT_SHARE_OF_EXPLICIT = 1 / 8
# How long they stay after the last query
_KEPT_SECONDS = 0.5

_lock = threading.Lock()
_running = 0
_last_end = 0.0
_giving_back: threading.Thread | None = None


@contextmanager
def kept_memory(budget: MemoryBudget | None) -> Iterator[None]:
    """Run a query whose large columns use the memory of freed ones again."""
    global _running, _last_end, _giving_back
    most = 0
    if budget is not None:
        share = _KEPT_SHARE_OF_EXPLICIT if budget.explicit else _KEPT_SHARE
        most = budget.share(share)
    before = lazy_memory.use_kept_memory() if most else None
    if before is None:
        yield
        return
    with _lock:
        _running += 1
        lazy_memory.keep_idle(most)
    try:
        yield
    finally:
        lazy_memory.use_memory_of(before)
        with _lock:
            _running = max(_running - 1, 0)  # (0 before, in a fork of the process)
            _last_end = time.monotonic()
            if _running or _giving_back is not None:
                pass
            elif not lazy_memory.idle_bytes():
                lazy_memory.keep_idle(0)
            else:
                _giving_back = threading.Thread(
                    target=_give_back_later, name="lazy-memory", daemon=True
                )
                _giving_back.start()


def _give_back_later() -> None:
    global _giving_back
    while True:
        time.sleep(_KEPT_SECONDS / 2)
        with _lock:
            if _running == 0 and time.monotonic() - _last_end >= _KEPT_SECONDS:
                lazy_memory.keep_idle(0)
                lazy_memory.give_back_idle()
                _giving_back = None
                return


def _after_fork_in_child() -> None:
    global _lock, _running, _giving_back
    lazy_memory.after_fork()
    _lock, _running, _giving_back = threading.Lock(), 0, None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=lazy_memory.before_fork,
        after_in_parent=lazy_memory.after_fork,
        after_in_child=_after_fork_in_child,
    )
