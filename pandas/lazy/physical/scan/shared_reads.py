"""
Parquet scans of one query that read the same rows: read once.

A query often names a file twice, as TPC-H q21 does with the late line items, which it
joins and counts. Scans with the same filter share one read (``share_reads``, at the
end of planning) where one of them has all columns of the others, so that nothing is
read that was not read before. The first to run reads, the last drops the columns.

Only for scans read in one piece that fit the memory budget: batches are not kept.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
    fields,
    replace,
)
import threading
from typing import TYPE_CHECKING

from pandas.lazy.ir import IRNode

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.scan.parquet import PhysicalParquetScan


# A scan is not read with others of more than this many times its bytes
_MOST_READ = 2
# To read a file whole and keep it takes about twice as long as to read it in batches
_MANY_USERS = 3


@dataclass(eq=False)
class SharedRead:
    """The scan that reads for ``users`` scans, itself among them."""

    scan: PhysicalParquetScan
    users: int

    def fits(self, context: ExecutionContext) -> bool:
        """Whether the query may hold the columns between their uses."""
        budget = context.memory_budget
        return self.scan.reads_whole() and (
            budget is None or not budget.too_big_to_read_whole(self.scan.decoded_size())
        )

    def has_many_users(self, context: ExecutionContext) -> bool:
        """Whether one read for all is faster than one in batches for each."""
        return self.users >= _MANY_USERS and self.fits(context)

    def arrays(self, context: ExecutionContext) -> ArrayDict:
        """The columns of ``scan``, for one of the users."""
        held = self._held(context)
        with held.lock:
            arrays = held.arrays
            if arrays is None:
                arrays = self.scan.execute(context)
            held.taken += 1
            held.arrays = arrays if held.taken < self.users else None
        return arrays

    def leave(self, context: ExecutionContext) -> None:
        """One of the users reads alone: nothing is held for it."""
        held = self._held(context)
        with held.lock:
            held.taken += 1
            if held.taken == self.users:
                held.arrays = None

    def _held(self, context: ExecutionContext) -> _Held:
        with context.subplan_lock:
            return context.subplan_cache.setdefault(("read", id(self)), _Held())


@dataclass
class _Held:
    """What a query holds of a shared read."""

    arrays: ArrayDict | None = None
    taken: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def share_reads(scans: list[PhysicalParquetScan]) -> None:
    """Let the scans of a query that read the same rows share a read (``shared``)."""
    # (a scan of no columns gives the number of rows only; a top-k reads few columns)
    whole = [
        scan
        for scan in scans
        if scan.limit is None and not scan.top_k_above and scan.schema.names
    ]
    widest_first = sorted(whole, key=lambda scan: -len(scan.schema.names))
    groups: list[list[PhysicalParquetScan]] = []
    for scan in widest_first:
        group = next((g for g in groups if _reads_all_of(g[0], scan)), None)
        if group is None:
            groups.append([scan])
        else:
            group.append(scan)
    for group in groups:
        if len(group) > 1:
            shared = SharedRead(replace(group[0], first_rows=None), len(group))
            for scan in group:
                scan.shared = shared


def _reads_all_of(wide: PhysicalParquetScan, scan: PhysicalParquetScan) -> bool:
    """Whether ``wide`` reads the rows and columns of ``scan``, and not much more: it
    may turn out to be read in batches, and then nothing is shared."""
    return (
        wide.path == scan.path
        and wide.dtype_backend == scan.dtype_backend
        and wide.pieces is None
        and scan.pieces is None
        and all(
            wide.schema.fields.get(name) == dtype
            for name, dtype in scan.schema.fields.items()
        )
        and _same_filter(wide.predicate, scan.predicate)
        and (
            len(wide.schema.names) == len(scan.schema.names)
            or _size_read(wide) <= _MOST_READ * _size_read(scan)
        )
    )


def _size_read(scan: PhysicalParquetScan) -> int:
    """About the bytes of all columns that ``scan`` reads, also for its filter only."""
    if scan.tested is not None:
        scan = replace(scan, columns=tuple(scan.tested.names))
    return scan.held_size(scan.file_rows())


def _same_filter(left: Expr | None, right: Expr | None) -> bool:
    if left is None or right is None:
        return left is right
    return _same(left._ir, right._ir)


def _same(left: object, right: object) -> bool:
    """Whether two expressions, or values in them, are the same; False when in doubt
    (1 and True are not, and an array is only itself)."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, IRNode):
        return all(
            _same(getattr(left, part.name), getattr(right, part.name))
            for part in fields(left)
        )
    if isinstance(left, (tuple, list)):
        assert isinstance(right, (tuple, list))
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, dict):
        assert isinstance(right, dict)
        return left.keys() == right.keys() and all(
            _same(value, right[key]) for key, value in left.items()
        )
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False
