"""
What crosses between NumPy and Arrow while a query runs, and what goes to eager pandas.

A ledger that is open around a query (``conversion_ledger``) is told of each crossing.
Nothing here decides anything: it only counts, and with no ledger open it costs one
lookup of a context variable.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import (
    dataclass,
    field,
)
import sys
from time import perf_counter
from typing import (
    TYPE_CHECKING,
    Literal,
)

import pyarrow as pa

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    import numpy as np

    from pandas.api.extensions import ExtensionArray

# Storage decides: a column comes out of the engine in the format it is stored
# in (NumPy or Arrow), and no step converts it for the steps after it. Inside
# one step values do cross (lazy_dev/docs/STORAGE_DECIDES.md), and each
# crossing is told to the ledgers that are open:
#
# - ``source``: a file scan turns Arrow batches into the dtypes eager pandas
#   gives them (``read_parquet``/``read_csv``). The one place a column's
#   format is chosen.
# - ``spill``: a NumPy column written to a spill file and restored to NumPy
#   on reload (a serialization boundary; storage is unchanged).
# - ``output``: at collect, a column computed in one format is returned in
#   the dtype eager pandas gives it (e.g. an Arrow ``str`` comparison is a
#   NumPy ``bool`` in eager pandas).
# - ``selection``: a derived selection vector (boolean mask or take indices)
#   is reformatted so it can be applied to a column of the other format.
#
# and, as a ``CopyEvent`` with its bytes and seconds, what an operator reads of
# the columns it computes on (``copied_to_numpy``, ``copied_to_arrow``): values,
# keys, masks, codes, results put back into the column's type, and the
# selection vectors above.

ConversionKind = Literal["selection", "output", "source", "spill"]
CopyOf = Literal["values", "key", "mask", "codes", "result", "selection"]
Direction = Literal["numpy->arrow", "arrow->numpy"]


@dataclass(frozen=True)
class ConversionEvent:
    kind: ConversionKind
    direction: Direction
    length: int
    site: str


@dataclass(frozen=True)
class CopyEvent:
    """What one step read of a column in the other format.

    ``copied`` is False where the values were read in place. ``seconds`` is the
    time of the call, on the thread that made it.
    """

    what: CopyOf
    direction: Direction
    nbytes: int
    copied: bool
    seconds: float
    site: str


# Why an operation was handed to eager pandas:
#
# - ``coercion``: its inputs are in different storage (NumPy and Arrow). The
#   engine has no mixed-storage kernels by design; resolving such an
#   operation needs a deterministic coercion rule (which format, which
#   dtype), the job of a unified type system. Until then pandas' own
#   semantics decide. These are *required* resolutions, not gaps.
# - ``coverage``: every input shares one storage but that storage has no
#   kernel for the operation. A kernel gap to close.
#
FallbackKind = Literal["coercion", "coverage"]


@dataclass(frozen=True)
class FallbackEvent:
    op: str
    reason: str
    kind: FallbackKind


@dataclass(eq=False)  # identity: nested ledgers must not compare equal
class ConversionLedger:
    """Conversions recorded while a :func:`conversion_ledger` is active."""

    raise_on_fallback: bool = False
    events: list[ConversionEvent] = field(default_factory=list)
    # what operators read of their columns in the other format
    copies: list[CopyEvent] = field(default_factory=list)
    # every expression/operator handed to eager pandas
    fallback_events: list[FallbackEvent] = field(default_factory=list)

    @property
    def fallbacks(self) -> list[tuple[str, str]]:
        """(operation, reason) of every eager fallback."""
        return [(e.op, e.reason) for e in self.fallback_events]

    @property
    def coercions(self) -> list[FallbackEvent]:
        """Fallbacks forced by mixed NumPy/Arrow inputs."""
        return [e for e in self.fallback_events if e.kind == "coercion"]

    @property
    def coverage_gaps(self) -> list[FallbackEvent]:
        """Fallbacks for a missing kernel in the inputs' own storage."""
        return [e for e in self.fallback_events if e.kind == "coverage"]

    def copied(self, *what: CopyOf) -> list[CopyEvent]:
        """The copies of these kinds (all if none is named), without what was
        read in place."""
        return [e for e in self.copies if e.copied and (not what or e.what in what)]

    def copied_bytes(self, *what: CopyOf) -> int:
        return sum(e.nbytes for e in self.copied(*what))

    @property
    def output(self) -> list[ConversionEvent]:
        return [e for e in self.events if e.kind == "output"]

    @property
    def selection(self) -> list[ConversionEvent]:
        return [e for e in self.events if e.kind == "selection"]


# Ledgers open around the running query, innermost last. A context variable:
# each thread (and each asyncio task) that collects has its own, and the
# engine's pools run their tasks in a copy of the submitting context
# (pandas.lazy.threads.LazyPool), so a worker reports to the ledgers of the
# query it works for and to no other.
_LEDGERS: ContextVar[tuple[ConversionLedger, ...]] = ContextVar(
    "pandas_lazy_ledgers", default=()
)


class StrictModeError(RuntimeError):
    """``collect(strict=True)`` needed an eager fallback."""


@contextmanager
def conversion_ledger(*, raise_on_fallback: bool = False) -> Iterator[ConversionLedger]:
    """
    Record what crosses between NumPy and Arrow, and what goes to eager pandas.

    Parameters
    ----------
    raise_on_fallback : bool, default False
        Raise :class:`StrictModeError` at the first operation handed to eager
        pandas instead of warning.
    """
    ledger = ConversionLedger(raise_on_fallback=raise_on_fallback)
    token = _LEDGERS.set((*_LEDGERS.get(), ledger))
    try:
        yield ledger
    finally:
        _LEDGERS.reset(token)


def _site(depth: int) -> str:
    frame = sys._getframe(depth)
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def record_conversion(kind: ConversionKind, direction: Direction, length: int) -> None:
    ledgers = _LEDGERS.get()
    if not ledgers:
        return
    # (the caller of the helper that reports)
    event = ConversionEvent(kind, direction, length, _site(3))
    for ledger in ledgers:
        ledger.events.append(event)


def copied_to_numpy(values: pa.Array | pa.ChunkedArray, what: CopyOf) -> np.ndarray:
    """``values.to_numpy(zero_copy_only=False)``, told to the open ledgers: Arrow
    hands out its own memory where it can, and copies otherwise."""
    ledgers = _LEDGERS.get()
    if not ledgers:
        return values.to_numpy(zero_copy_only=False)
    start = perf_counter()
    out = values.to_numpy(zero_copy_only=False)
    seconds = perf_counter() - start
    # (Arrow's own memory is handed out read-only)
    event = CopyEvent(
        what, "arrow->numpy", out.nbytes, out.flags.writeable, seconds, _site(2)
    )
    for ledger in ledgers:
        ledger.copies.append(event)
    return out


def copied_to_arrow(
    values: np.ndarray | ExtensionArray | Sequence[object],
    what: CopyOf,
    type: pa.DataType | None = None,
    mask: np.ndarray | None = None,
    from_pandas: bool | None = None,
) -> pa.Array:
    """``pa.array(values, ...)`` of a NumPy array, told to the open ledgers."""
    ledgers = _LEDGERS.get()
    if not ledgers:
        return pa.array(values, type=type, mask=mask, from_pandas=from_pandas)
    start = perf_counter()
    out = pa.array(values, type=type, mask=mask, from_pandas=from_pandas)
    seconds = perf_counter() - start
    # (numbers without a mask are wrapped, not copied)
    buffers = out.buffers()
    held = getattr(values, "__array_interface__", None)
    values_at = held["data"][0] if held else None
    wrapped = (
        len(buffers) == 2 and buffers[1] is not None and buffers[1].address == values_at
    )
    event = CopyEvent(what, "numpy->arrow", out.nbytes, not wrapped, seconds, _site(2))
    for ledger in ledgers:
        ledger.copies.append(event)
    return out


def counted_in_numpy(
    out: np.ndarray, what: CopyOf, *, copied: bool, since: float | None = None
) -> np.ndarray:
    """``out``, told to the open ledgers as the values of an Arrow column that a step
    got in another way than ``copied_to_numpy``; ``since`` is the ``perf_counter()``
    at which a copy began."""
    ledgers = _LEDGERS.get()
    if ledgers:
        seconds = 0.0 if since is None else perf_counter() - since
        event = CopyEvent(what, "arrow->numpy", out.nbytes, copied, seconds, _site(2))
        for ledger in ledgers:
            ledger.copies.append(event)
    return out
