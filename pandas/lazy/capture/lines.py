"""Which lines of captured code ran queries or eager pandas, and for how long."""

from __future__ import annotations

from collections import (
    Counter,
    defaultdict,
)
import contextlib
import functools
import linecache
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from types import TracebackType

type Event = tuple[str, str, str]
type Line = tuple[str, int]

_PANDAS = str(Path(pd.__file__).parent)
_TESTS = str(Path(_PANDAS) / "tests")
_SHOWN = 72  # characters of a line in the report


@functools.cache
def in_pandas(file: str) -> bool:
    return file.startswith(_PANDAS) and not file.startswith(_TESTS)


def calling_line() -> Line:
    """The file and line of the code that called pandas."""
    frame = sys._getframe(1)
    while frame.f_back is not None:
        name = frame.f_code.co_filename
        if not in_pandas(name) and name != contextlib.__file__:
            break
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno


def shown_line(file: str, number: int) -> str:
    """The line under the text of an error; empty if it is not at hand."""
    code = " ".join(linecache.getline(file, number).split())
    return f"\n  {Path(file).name}:{number}  {code}" if code else ""


class Lines:
    """What each line of the caller's code ran, and the time that it took.

    As a context manager it times a call from the caller's code. What such a
    call does by calling others, a function of the caller included, is part of
    the outer one.
    """

    def __init__(self) -> None:
        self.events: dict[Line, Counter[Event]] = {}
        self.seconds: defaultdict[Line, float] = defaultdict(float)
        self._depth = 0
        self._start = 0.0

    def record(self, event: Event) -> None:
        self.events.setdefault(calling_line(), Counter())[event] += 1

    def __enter__(self) -> None:
        if self._depth == 0:
            self._start = time.perf_counter()
        self._depth += 1

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._depth -= 1
        if self._depth == 0:
            self.seconds[calling_line()] += time.perf_counter() - self._start

    def report(self) -> str:
        """The lines that ran something, those that took longest first."""
        out = []
        for line in sorted(self.events, key=lambda line: -self.seconds[line]):
            file, number = line
            code = " ".join(linecache.getline(file, number).split())
            if len(code) > _SHOWN:
                code = f"{code[:_SHOWN]}..."
            where = f"{Path(file).name}:{number}"
            out.append(f"{self.seconds[line] * 1e3:8.1f} ms  {where}  {code}".rstrip())
            out += [
                f"{'':13}{kind:8}  {what}: {why}{f'  ({n} times)' if n > 1 else ''}"
                for (kind, what, why), n in self.events[line].items()
            ]
        rest = sum(self.seconds.values()) - sum(self.seconds[n] for n in self.events)
        out.append(f"{rest * 1e3:8.1f} ms  the other lines, which only add to a plan")
        return "\n".join(out)
