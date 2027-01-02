"""
Parts of files at URLs, kept in memory from one query to the next.

Downloading takes most of the time of a query on files in a store, and in a notebook the
next query reads many of the same columns. The bytes are kept as the files have them,
compressed. A part is found again only if the store says that the file has the same time
of change and size as when it was read.

The parts take at most a share of the memory that is free without them, and the oldest
give way to new ones and to queries that need the memory (``make_room``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
import time
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

from pandas._config import get_option

from pandas.lazy.backends.budget import (
    available_memory,
    parse_size,
)
from pandas.lazy.files import changed_at

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyarrow as pa

# What is kept by default of the memory that is free without it. A query's budget is
# 60% of the same memory, and some has to be left for what the budget does not count.
_SHARE = 0.3
# A file that changed less than this many seconds ago may change again without another
# time of change: stores tell it in whole seconds
_SETTLED = 2.0
# Seconds between two looks at the free memory
_LOOK_EVERY = 0.05


class Range(NamedTuple):
    start: int
    stop: int


@dataclass(frozen=True)
class Version:
    """A file at a URL as it was when it last changed."""

    url: str
    changed: int
    size: int


@dataclass(eq=False)
class _Block:
    """Bytes that one download brought, for one or more parts of a file."""

    data: pa.Buffer
    parts: list[tuple[Version, Range]]


_lock = threading.Lock()
# by part: what has it, and where that starts in the file. The one used last is last
_parts: dict[tuple[Version, Range], tuple[_Block, int]] = {}
_blocks: OrderedDict[int, _Block] = OrderedDict()
_held = 0
# when the free memory was last looked at, and the limit from that
_looked: tuple[float, int] = (0.0, 0)


def limit() -> int:
    """The bytes that may be kept now."""
    global _looked
    option = get_option("compute.lazy.file_cache")
    if option is not None:
        return parse_size(option) if option != 0 else 0
    now = time.monotonic()
    at, most = _looked
    if now - at > _LOOK_EVERY:
        most = int(((available_memory() or 0) + _held) * _SHARE)
        _looked = now, most
    return most


def held() -> int:
    """The bytes that are kept."""
    return _held


def versions(urls: Sequence[str]) -> dict[str, Version]:
    """Files whose parts may be kept: not those that changed just now, or of which the
    store does not tell when they did."""
    if get_option("compute.lazy.file_cache") == 0:
        return {}
    found = changed_at(urls)
    if found is None:
        return {}
    settled = time.time_ns() - int(_SETTLED * 1e9)
    return {
        url: Version(url, changed, size)
        for url, (changed, size) in zip(urls, found, strict=True)
        if changed <= settled
    }


def find(version: Version, part: Range) -> pa.Buffer | None:
    """The bytes of ``part``, if they are kept."""
    with _lock:
        found = _parts.get((version, part))
        if found is None:
            return None
        block, start = found
        _blocks.move_to_end(id(block))
    return block.data.slice(part.start - start, part.stop - part.start)


def keep(version: Version, start: int, data: pa.Buffer, parts: Sequence[Range]) -> None:
    """Keep the bytes ``data`` of a file, from ``start`` on, to find ``parts`` there."""
    global _held
    most = limit()
    with _lock:
        new = [(version, part) for part in parts if (version, part) not in _parts]
        if new and data.size <= most:
            block = _Block(data, new)
            _blocks[id(block)] = block
            _parts.update((part, (block, start)) for part in new)
            _held += data.size
        _shrink(most)


def _shrink(most: int) -> bool:
    global _held
    gone = False
    while _held > most and _blocks:
        _, block = _blocks.popitem(last=False)
        for part in block.parts:
            del _parts[part]
        _held -= block.data.size
        gone = True
    return gone


def make_room() -> bool:
    """Let go of what no longer fits beside what this and other processes hold. Returns
    whether that was anything."""
    if not _held:
        return False
    most = limit()
    with _lock:
        return _shrink(most)


def clear() -> None:
    """Let go of everything."""
    with _lock:
        _shrink(0)
