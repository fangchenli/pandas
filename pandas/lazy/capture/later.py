"""
What the calling code still uses after the call that runs now.

A query that has to run early, for a number that Python needs, computes rows
that other lines may need too. Whether they do decides if the rows are worth
keeping. This reads it from the bytecode of the calling functions: which local
variables are read after this point, and which column names are written there.

It only decides what is kept for later queries, never what a call returns. A
wrong guess costs time, not a wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass
import dis
import functools
from pathlib import Path
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

from pandas.lazy.capture import kinds

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import CodeType

_HERE = str(Path(__file__).parent)
# beyond this many callers, or instructions of one, nothing is known
_MAX_FRAMES = 50
_MAX_INSTRUCTIONS = 20_000
_MAX_ITEMS = 100


@dataclass(frozen=True)
class Later:
    """The variables of the calling functions, by whether they are read again."""

    live: tuple[Any, ...]  # stand-ins for frames and columns
    done: frozenset[int]  # the ids of those that no variable read again holds
    words: frozenset[str]  # names of columns, among other text


class Calling:
    """The code that called capture, looked at when that is needed."""

    @functools.cached_property
    def later(self) -> Later | None:
        return used_later()


def used_later() -> Later | None:
    """What captured code does after this call; None if that is not known."""
    frame = sys._getframe(1)
    live: dict[int, Any] = {}
    done: set[int] = set()
    words: set[str] = set()
    for _ in range(_MAX_FRAMES):
        while frame is not None and frame.f_code.co_filename.startswith(_HERE):
            if frame.f_code.co_name == "wrapper":  # of the decorated function
                return Later(
                    tuple(live.values()), frozenset(done - {*live}), frozenset(words)
                )
            frame = frame.f_back  # type: ignore[assignment]
        if frame is None or frame.f_code.co_name == "<module>":
            # a notebook may go on with any variable
            return None
        reads = _read_after(frame.f_code, frame.f_lasti)
        if reads is None:
            return None
        words |= reads.words
        for name, value in frame.f_locals.items():
            for proxy in _stand_ins(value):
                if name in reads.names or name in reads.begun:
                    live[id(proxy)] = proxy
                else:
                    done.add(id(proxy))
        frame = frame.f_back  # type: ignore[assignment]
    return None


def _stand_ins(value: Any) -> Iterator[Any]:
    """The captured frames and columns that a variable holds."""
    if isinstance(value, kinds.groupby):
        value = value._frame
    if type(value) in (list, tuple, dict):
        items = value.values() if type(value) is dict else value
        if len(items) <= _MAX_ITEMS:
            for item in items:
                if type(item) in (kinds.frame, kinds.series):
                    yield item
    elif type(value) in (kinds.frame, kinds.series):
        yield value


class _Reads(NamedTuple):
    """What a function reads after an instruction."""

    names: frozenset[str]  # variables
    begun: frozenset[str]  # those that the statement it is in read before
    words: frozenset[str]  # text constants and attributes, of that statement too


@functools.lru_cache(maxsize=512)
def _read_after(code: CodeType, instruction: int) -> _Reads | None:
    if len(code.co_code) > 2 * _MAX_INSTRUCTIONS:
        return None
    instructions = list(dis.get_instructions(code))
    start = instruction + 1
    # in a loop, the lines above may run again
    for each in reversed(instructions):
        if (
            each.offset > instruction
            and each.opname.startswith("JUMP_BACKWARD")
            and each.argval < start
        ):
            start = each.argval
    before: list[str] = []  # read by this statement, whose values wait for the call
    words: set[str] = set()
    for each in instructions:
        if each.offset > instruction:
            break
        if each.opname.startswith(("STORE_", "POP_TOP", "RETURN")):
            before.clear()
            words.clear()
        before.extend(_variables(each))
        words.update(_words(each))
    # the call itself is of what was read last, or of a part of it
    begun = {name for name in before if name != before[-1]} | {
        name for name in before if before.count(name) > 1
    }
    names = {*code.co_cellvars, *code.co_freevars}  # inner functions may read them
    written: set[str] = set()  # before anything reads it, for sure
    straight = start > instruction
    for each in instructions:
        if each.offset < start:
            continue
        if "JUMP" in each.opname or each.opname in ("FOR_ITER", "SEND"):
            straight = False
        names.update(set(_variables(each)) - written)
        words.update(_words(each))
        if each.opname == "STORE_FAST" and straight:
            written.add(each.argval)
    return _Reads(frozenset(names), frozenset(begun), frozenset(words))


def _variables(instruction: dis.Instruction) -> tuple[str, ...]:
    """The local variables that an instruction reads."""
    name, value = instruction.opname, instruction.argval
    if name.startswith("STORE_FAST_LOAD_FAST"):
        return (value[1],)
    if name.startswith("LOAD_FAST"):
        return value if isinstance(value, tuple) else (value,)
    return ()


def _words(instruction: dis.Instruction) -> Iterator[str]:
    if instruction.opname == "LOAD_CONST":
        yield from _text(instruction.argval)
    elif instruction.opname.startswith("LOAD_ATTR"):
        yield instruction.argval


def _text(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (tuple, frozenset)):
        for item in value:
            yield from _text(item)
