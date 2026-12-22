"""
Which files a plan of captured code reads, and what runs it.

Eager reads a file at the call, a scan when a query runs: a file that has
changed in between is an error.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.plan import LogicalPlan

_READ = "_capture_read"


@dataclass(frozen=True)
class Read:
    """A read of a file by captured code. The plan's source node has it."""

    path: str
    files: tuple[tuple[str, int, int], ...]
    workers: Workers | None
    refused: Callable[[str], None]  # told why workers could not run a query

    def check(self) -> None:
        if files_of(self.path) != self.files:
            raise RuntimeError(
                f"{self.path} has changed since it was read. Captured code reads "
                "a file when a result is needed: load it with the real pandas "
                "before you write to it."
            )


def mark(
    plan: LogicalPlan,
    path: str,
    workers: Workers | None,
    refused: Callable[[str], None],
) -> None:
    """Remember that ``plan``, a scan of ``path``, is such a read."""
    plan.__dict__[_READ] = Read(path, files_of(path), workers, refused)


def reads(plan: LogicalPlan) -> list[Read]:
    """The reads that ``plan`` depends on."""
    found: dict[int, Read] = {}
    seen: set[int] = set()

    def visit(node: LogicalPlan) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        read = node.__dict__.get(_READ)
        if read is not None:
            found[id(read)] = read
        for child in node.children():
            visit(child)

    visit(plan)
    return list(found.values())


def workers_of(plan: LogicalPlan) -> Workers | None:
    """The workers to run ``plan`` on, None for this process."""
    return next((r.workers for r in reads(plan) if r.workers is not None), None)


def files_of(path: str) -> tuple[tuple[str, int, int], ...]:
    """The files under ``path``, each with what changes when it is written."""

    def each() -> Iterator[tuple[str, int, int]]:
        names = [path]
        if os.path.isdir(path):
            names = [
                os.path.join(folder, name)
                for folder, _, found in os.walk(path)
                for name in found
            ]
        for name in names:
            try:
                info = os.stat(name)
            except FileNotFoundError:
                continue  # that is a change too
            yield name, info.st_mtime_ns, info.st_size

    return tuple(sorted(each()))
