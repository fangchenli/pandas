"""
One memory budget per query.

A query gets a ``MemoryBudget`` when it starts (``collect(memory_budget=...)``
or the option ``compute.lazy.memory_budget``). An operator that keeps state
(a group-by's running table, a join's build side, a sort's rows) reserves the
bytes of that state before it grows it and releases them when it is done.
When a reservation is refused, the operator writes part of its state to disk
and carries on (``pandas/lazy/physical/groupby/stream.py``).

Bytes are counted from the buffers of NumPy and Arrow arrays, so Python
objects, allocator retention and short-lived temporaries are not seen: the
process may peak somewhat above the budget.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
)
import weakref

from pandas._config import get_option

from pandas._libs import lazy_memory
from pandas.errors import PerformanceWarning

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import ArrayDict

T = TypeVar("T")

# share of the memory free when the query starts that the default budget gets
DEFAULT_SHARE = 0.6
# A file scan that decodes to more than this share of the budget is read in
# batches by the group-by, distinct or join chain over it
STREAM_SHARE = 0.25
# The state of the operators takes at most this share; the rest is for the batch
# being read and what is made of it
STATE_SHARE = 0.5
# Seconds between two looks at the memory that the process holds
_LOOK_EVERY = 0.02

_UNITS = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}
_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")


def parse_size(value: int | float | str) -> int:
    """Bytes from an int or a size such as ``"2GB"``, ``"512 MiB"``."""
    if isinstance(value, bool):
        raise TypeError("a memory budget is a number of bytes or a size like '2GB'")
    if isinstance(value, (int, float)):
        size = int(value)
    elif isinstance(value, str):
        match = _SIZE.match(value)
        unit = match.group(2).lower() if match else None
        if match is None or unit not in _UNITS:
            raise ValueError(
                f"cannot read {value!r} as a size: use a number of bytes or "
                "a size like '2GB' or '512MiB'"
            )
        size = int(float(match.group(1)) * _UNITS[unit])
    else:
        raise TypeError("a memory budget is a number of bytes or a size like '2GB'")
    if size <= 0:
        raise ValueError("a memory budget must be positive")
    return size


def available_memory() -> int | None:
    """Bytes of memory free for new allocations, of the machine or of the container
    this runs in; None when unknown."""
    free = _machine_memory()
    for group, most in _memory_limits():
        left = most - _number_in(group, "memory.current", "memory.usage_in_bytes")
        if free is None or left < free:
            # (cached files give way)
            free = max(min(left + _cached_files(group), free or most), 1)
    return free


_CONTROL_GROUPS = Path("/sys/fs/cgroup")


@functools.cache
def _memory_limits() -> list[tuple[Path, int]]:
    """Linux's control groups that this process is in and that have a memory limit,
    with that."""
    try:
        own = Path("/proc/self/cgroup").read_text(encoding="ascii")
    except (OSError, ValueError):
        return []
    found = []
    for line in own.splitlines():
        _, names, path = line.split(":", 2)
        if names and "memory" not in names.split(","):
            continue
        root = _CONTROL_GROUPS / "memory" if names else _CONTROL_GROUPS
        group = root / path.strip("/")
        for at in (group, *group.parents):
            most = _number_in(at, "memory.max", "memory.limit_in_bytes")
            if 0 < most < 1 << 60:
                found.append((at, most))
            if at == root:
                break
    return found


def _number_in(group: Path, *names: str) -> int:
    """The number in the first of these files that the group has; 0 for none ("max")."""
    for name in names:
        try:
            return int((group / name).read_bytes())
        except (OSError, ValueError):
            continue
    return 0


def _cached_files(group: Path) -> int:
    """Bytes of the group that are cached files. The system gives up those that were
    read again (active) as well, as ``MemAvailable`` counts them: else a query that
    is repeated would find less memory than at first."""
    try:
        stat = (group / "memory.stat").read_text(encoding="ascii")
    except (OSError, ValueError):
        return 0
    sizes = dict(line.split() for line in stat.splitlines())
    return sum(
        int(sizes.get(f"total_{kind}_file", sizes.get(f"{kind}_file", 0)))
        for kind in ("inactive", "active")
    )


def _machine_memory() -> int | None:
    """Linux's ``MemAvailable``, else from psutil."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


class MemoryBudgetWarning(PerformanceWarning):
    """
    A join has to hold more in memory than the query's memory budget.

    Raised before the query reads any data, from the row counts, key ranges
    and column sizes in the Parquet footers. The query still runs, and may
    run out of memory.
    """


# the processes that run queries at a time on this machine, for ``share_budget``
_shared_by = 1


def budget_setting(value: float | str | None) -> float | str | None:
    """``value``, or the option when it is None, checked before it is sent to worker
    processes."""
    if value is None:
        return _option("memory_budget")
    parse_size(value)
    return value


def share_budget(processes: int) -> None:
    """Divide the budget that queries get in this process, unless they ask for one,
    by the number of worker processes on this machine that each take as much."""
    global _shared_by
    _shared_by = processes


class MemoryBudget:
    """The bytes the operators of one query may hold at once.

    ``reserve`` grants bytes while the total stays within ``limit``;
    ``release`` gives them back. ``explicit`` tells a budget the user set
    from the default one, which only matters to choices that trade memory
    for speed (reading a file in one piece).
    """

    def __init__(self, limit: int, *, explicit: bool = True) -> None:
        if limit <= 0:
            raise ValueError("a memory budget must be positive")
        self.limit = int(limit)
        self.explicit = explicit
        # what the process held before the query, its tables above all: the default
        # budget is a share of the memory that was free beside it
        self._held_before = 0 if explicit else _resident_bytes()
        self._looked_at = time.monotonic()
        self._used = 0
        self._peak = 0
        self._lock = threading.Lock()
        self._spill_root: str | Path | None = _option("spill_dir")
        self._spill_dir: Path | None = None
        self.spilled_bytes = 0
        # choices made once a query for a plan node: (id, what) -> (node, value)
        self._choices: dict[tuple[int, str], tuple[object, object]] = {}

    @classmethod
    def from_setting(
        cls, value: int | float | str | MemoryBudget | None
    ) -> MemoryBudget | None:
        """The budget for ``value`` (a size, a budget, or None for the
        option ``compute.lazy.memory_budget``, whose None default is a share
        of the free memory). None when the free memory is not known."""
        if isinstance(value, MemoryBudget):
            return value
        if value is not None:
            return cls(parse_size(value))
        from pandas.lazy import file_cache

        option = _option("memory_budget")
        if option is not None:
            return cls(max(parse_size(option) // _shared_by, 1))
        free = available_memory()
        if free is None:
            return None
        # (parts of files kept for later queries give way)
        free += file_cache.held()
        return cls(max(int(free * DEFAULT_SHARE / _shared_by), 1), explicit=False)

    @property
    def used(self) -> int:
        return self._used

    @property
    def peak(self) -> int:
        """The most bytes held at once so far."""
        return self._peak

    def share(self, fraction: float) -> int:
        """``fraction`` of the limit, in bytes."""
        return max(int(self.limit * fraction), 1)

    def too_big_to_read_whole(self, nbytes: int) -> bool:
        """Whether a file scan whose columns decode to ``nbytes`` is read in
        batches by the group-by, distinct or join chain it feeds, rather
        than whole (``STREAM_SHARE`` of the limit)."""
        return nbytes > self.share(STREAM_SHARE)

    def reserve(self, nbytes: int) -> bool:
        """Take ``nbytes`` if they fit; False (nothing taken) if not."""
        with self._lock:
            if self._used + nbytes > self.limit:
                return False
            self._used += nbytes
            self._peak = max(self._peak, self._used)
            return True

    def release(self, nbytes: int) -> None:
        with self._lock:
            self._used = max(self._used - nbytes, 0)

    def trim(self) -> None:
        """Give freed heap memory back to the system (``trim_heap``) when
        the query holds much: always under a budget the user set, else
        past half the budget (a small query does not pay for it)."""
        from pandas.lazy import file_cache

        if file_cache.make_room():
            trim_heap()
            return
        if self.explicit:
            trim_heap()
            return
        # (the system takes up to 0.1 ms to tell the memory held, and no query fills
        # half the budget in this time)
        now = time.monotonic()
        if now - self._looked_at > _LOOK_EVERY:
            self._looked_at = now
            if _resident_bytes() - self._held_before > self.limit // 2:
                trim_heap()

    def choice(self, node: object, what: str, make: Callable[[], T]) -> T:
        """``make()``, made once a query for ``node`` (pipelines that each
        need the same choice about a plan node ask for it here)."""
        key = (id(node), what)
        with self._lock:
            hit = self._choices.get(key)
        if hit is not None and hit[0] is node:
            return hit[1]  # type: ignore[return-value]
        value = make()
        with self._lock:
            self._choices[key] = (node, value)
        return value

    def choose(self, node: object, what: str, value: object) -> None:
        """Let ``choice`` give ``value`` from now on."""
        with self._lock:
            self._choices[id(node), what] = (node, value)

    def use_spill_root(self, root: str | Path | None) -> None:
        """Put spill files under ``root`` (None: the system's temp folder)."""
        self._spill_root = root

    def spill_dir(self) -> Path:
        """This query's spill folder, made on first use; ``close`` removes it."""
        with self._lock:
            if self._spill_dir is None:
                root = self._spill_root
                if root is not None:
                    Path(root).mkdir(parents=True, exist_ok=True)
                self._spill_dir = Path(
                    tempfile.mkdtemp(
                        prefix="pandas-lazy-spill-",
                        dir=None if root is None else os.fspath(root),
                    )
                )
                # (a budget that the caller made may never be closed)
                weakref.finalize(
                    self, shutil.rmtree, self._spill_dir, ignore_errors=True
                )
            return self._spill_dir

    def close(self) -> None:
        """Remove the spill folder and everything in it."""
        with self._lock:
            folder, self._spill_dir = self._spill_dir, None
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)

    def __repr__(self) -> str:
        return f"MemoryBudget(limit={self.limit:,}, used={self._used:,})"


def _option(name: str) -> Any:
    return get_option(f"compute.lazy.{name}")


@functools.cache
def _malloc_trim() -> Callable[[int], int] | None:
    """glibc's ``malloc_trim``, where the C library has one."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        return libc.malloc_trim
    except (OSError, AttributeError):
        return None


def _resident_bytes() -> int:
    """The process's resident memory (0 where it cannot be read)."""
    try:
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def trim_heap() -> None:
    """Give the C heap's free pages back to the system. glibc keeps what
    freed arrays leave in its per-thread arenas: on TPC-H SF-10 q21 under
    a 2 GB budget, about 1 GB at the start of the last pipeline, of which
    nothing was in use."""
    lazy_memory.give_back_idle()
    trim = _malloc_trim()
    if trim is not None:
        trim(0)
    import pyarrow as pa

    # Arrow's own allocator keeps freed blocks too
    pa.default_memory_pool().release_unused()


def arrays_nbytes(arrays: ArrayDict) -> int:
    """Bytes held by the buffers of ``arrays``."""
    return sum(arr.nbytes for arr in arrays.values())


class HeldMemory:
    """What one operator holds of a query's budget, if that has one. It gets more only
    while all operators together hold no more than ``share`` of the budget."""

    def __init__(self, budget: MemoryBudget | None, share: float = STATE_SHARE) -> None:
        self.budget = budget
        self.share = share
        self.nbytes = 0

    def fits(self, size: int) -> bool:
        budget = self.budget
        return budget is None or budget.used + size <= budget.share(self.share)

    def reserve(self, size: int) -> bool:
        """Take ``size`` bytes of the budget, which the caller counts itself."""
        return self.fits(size) and (self.budget is None or self.budget.reserve(size))

    def release(self, size: int) -> None:
        """Give back bytes that ``reserve`` took."""
        if self.budget is not None:
            self.budget.release(size)

    def take(self, size: int) -> bool:
        """Hold ``size`` bytes more; False if they do not fit."""
        if not self.reserve(size):
            return False
        self.nbytes += size
        return True

    def give(self, size: int | None = None) -> None:
        """Give back ``size`` bytes, or all."""
        size = self.nbytes if size is None else size
        self.release(size)
        self.nbytes -= size
