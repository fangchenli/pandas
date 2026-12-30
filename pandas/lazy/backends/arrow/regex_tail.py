"""
Regex replace of a pattern that ends in ``.*$``.

``^https?://(?:www\\.)?([^/]+)/.*$`` replaced by ``\\1`` (ClickBench q29)
costs about 900 ns a row in Arrow's ``replace_substring_regex``: RE2 finds
the capture groups by walking the whole match, and the ``.*$`` makes that
the rest of every URL. Polars does the same work in 260 ns because it
splits such a pattern (``MatchesToEnd`` in polars-ops): in a string
without a newline, ``.*$`` matches whatever follows, so the whole match
runs from the match of the head (the pattern before ``.*$``) to the end of
the string, with the head's groups. Only the head's groups are looked for.

Here the head must also be anchored at the start (``^``), so a matching
row's result is the replacement with the head's groups filled in, and any
other row is unchanged. Rows holding a newline (``.`` does not match one)
take the ordinary kernel. The split is used only when Python's own parser
reads the pattern as ``^ <head> .* $`` at the top level, with no flags,
and the replacement only refers to groups by number; anything else takes
the ordinary kernel.
"""

from __future__ import annotations

import functools
import re
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.gaps import if_else

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray

# steps the byte matcher may take on one row before the regex engine
# answers it instead (a host is a few dozen steps)
_BUDGET = 100_000

_REPLACEMENT_PIECE = re.compile(r"\\(\d)|\\\\|([^\\]+)")


class TailSplit:
    """A pattern ``^<head>.*$`` split for ``replace(pattern, replacement)``.

    ``named_head`` is the head with its groups named ``g1``, ``g2``, ... so
    ``extract_regex`` can return them; ``pieces`` is the replacement as
    literal strings and group numbers."""

    __slots__ = ("head", "named_head", "pattern", "pieces", "replacement")

    def __init__(
        self,
        pattern: str,
        replacement: str,
        named_head: str,
        pieces: list[str | int],
    ) -> None:
        self.pattern = pattern
        self.replacement = replacement
        self.named_head = named_head
        self.pieces = pieces
        self.head = compile_head(pattern)

    def apply(self, arr: PyArrowArray) -> PyArrowArray:
        """``replace_substring_regex(arr, pattern, replacement)``."""
        if isinstance(arr, pa.ChunkedArray):
            return pa.chunked_array(
                [self.apply(chunk) for chunk in arr.chunks], type=arr.type
            )
        if len(arr) == 0:
            return pc.replace_substring_regex(arr, self.pattern, self.replacement)
        if self.head is not None:
            done = self._apply_program(arr, self.head)
            if done is not None:
                return done
        found = pc.extract_regex(arr, self.named_head)
        result = if_else(pc.is_valid(found), self._fill(found, arr.type), arr)
        if _has_newline(arr):
            newline = pc.fill_null(pc.match_substring(arr, "\n"), False)
            rows = pc.filter(arr, newline)
            if len(rows):
                result = pc.replace_with_mask(
                    result,
                    newline,
                    pc.replace_substring_regex(rows, self.pattern, self.replacement),
                )
        return result

    def _apply_program(self, arr: pa.Array, head: HeadProgram) -> pa.Array | None:
        """``apply`` through the byte matcher; None for a column it does not
        take (not plain UTF-8 strings, or a result too long for 32-bit
        offsets)."""
        from pandas._libs.lazy_string import (
            head_program_fill,
            head_program_match,
        )

        large = pa.types.is_large_string(arr.type)
        if not (large or pa.types.is_string(arr.type)):
            return None
        n = len(arr)
        validity, offsets_buf, data_buf = arr.buffers()
        offsets = np.frombuffer(
            offsets_buf,
            dtype=np.int64 if large else np.int32,
            count=n + 1,
            offset=arr.offset * (8 if large else 4),
        ).astype(np.int64)
        data = (
            np.frombuffer(data_buf, dtype=np.uint8)
            if data_buf is not None
            else np.zeros(0, dtype=np.uint8)
        )
        caps = np.full((n, max(2 * head.groups, 1)), -1, dtype=np.int64)
        state = np.zeros(n, dtype=np.int8)
        head_program_match(
            offsets, data, 0, n, head.program, head.sets, caps, state, _BUDGET
        )
        literals = [p.encode() for p in self.pieces if isinstance(p, str)]
        codes = []
        k = 0
        for piece in self.pieces:
            if isinstance(piece, int):
                codes.append(piece)
            else:
                codes.append(-1 - k)
                k += 1
        lengths = np.diff(offsets)
        undecided = np.flatnonzero(state == 2)
        answers: list[bytes] = []
        if len(undecided):
            # a newline, or too many steps: the regex engine answers
            rows = arr.take(pa.array(undecided))
            answers = [
                b"" if v is None else v.encode()
                for v in pc.replace_substring_regex(
                    rows, self.pattern, self.replacement
                ).to_pylist()
            ]
            lengths[undecided] = [len(a) for a in answers]
        matched = state == 1
        if matched.any():
            new = np.full(n, sum(len(b) for b in literals), dtype=np.int64)
            for piece in self.pieces:
                if isinstance(piece, int):
                    a, b = caps[:, 2 * piece - 2], caps[:, 2 * piece - 1]
                    new += np.where(a >= 0, b - a, 0)
            lengths = np.where(matched, new, lengths)
        out_offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lengths, out=out_offsets[1:])
        total = int(out_offsets[-1])
        if not large and total >= 1 << 31:
            return None
        out = np.empty(total, dtype=np.uint8)
        literal_offsets = np.zeros(len(literals) + 1, dtype=np.int64)
        np.cumsum([len(b) for b in literals], out=literal_offsets[1:])
        head_program_fill(
            offsets,
            data,
            0,
            n,
            state,
            caps,
            np.array(codes, dtype=np.int32),
            np.frombuffer(b"".join(literals), dtype=np.uint8),
            literal_offsets,
            out_offsets,
            out,
        )
        for row, answer in zip(undecided, answers, strict=True):
            at = int(out_offsets[row])
            out[at : at + len(answer)] = np.frombuffer(answer, dtype=np.uint8)
        if arr.null_count == 0:
            validity = None
        elif arr.offset:
            validity = pc.is_valid(arr).buffers()[1]
        result = pa.Array.from_buffers(
            arr.type,
            n,
            [
                validity,
                pa.py_buffer(out_offsets if large else out_offsets.astype(np.int32)),
                pa.py_buffer(out),
            ],
            null_count=arr.null_count,
        )
        return result

    def _fill(self, found: pa.StructArray, type_: pa.DataType) -> pa.Array:
        parts = []
        for piece in self.pieces:
            if isinstance(piece, int):
                parts.append(pc.struct_field(found, [piece - 1]).cast(type_))
            else:
                parts.append(pa.scalar(piece, type=type_))
        if len(parts) == 1 and not isinstance(parts[0], pa.Scalar):
            return parts[0]
        if not parts:
            return pa.array([""] * len(found), type=type_)
        return pc.binary_join_element_wise(*parts, pa.scalar("", type=type_))


def _has_newline(arr: pa.Array) -> bool:
    """Does any value of ``arr`` (a slice included) hold a newline byte?"""
    data = arr.buffers()[2]
    if data is None:
        return False
    width = np.int64 if pa.types.is_large_string(arr.type) else np.int32
    offsets = np.frombuffer(
        arr.buffers()[1],
        dtype=width,
        count=len(arr) + 1,
        offset=arr.offset * 8 if width is np.int64 else arr.offset * 4,
    )
    lo, hi = int(offsets[0]), int(offsets[-1])
    view = np.frombuffer(data, dtype=np.uint8, count=hi - lo, offset=lo)
    return bool((view == 10).any())


def _is_any_star(item: object) -> bool:
    """Is ``item`` Python's parse of a greedy ``.*``?"""
    c = re._constants  # type: ignore[attr-defined]
    if not (isinstance(item, tuple) and item[0] == c.MAX_REPEAT):
        return False
    lo, hi, sub = item[1]
    return lo == 0 and hi == c.MAXREPEAT and list(sub) == [(c.ANY, None)]


@functools.lru_cache(maxsize=64)
def cached_split_tail(pattern: str, replacement: str) -> TailSplit | None:
    """``split_tail``, remembered per pattern and replacement."""
    return split_tail(pattern, replacement)


def split_tail(pattern: str, replacement: str) -> TailSplit | None:
    """The split of ``pattern`` (see the module docstring), or None when the
    pattern or the replacement is not of the kind it handles."""
    if not pattern.endswith(".*$") or "(?" in pattern.replace("(?:", ""):
        return None
    head = pattern[:-3]
    # an odd run of backslashes escapes the dot: ``\.*$`` is not ``.*$``
    if (len(head) - len(head.rstrip("\\"))) % 2:
        return None
    parsed = _parse(pattern)
    if parsed is None:
        return None
    c = re._constants  # type: ignore[attr-defined]
    items, groups = parsed
    if (
        len(items) < 3
        or items[0] != (c.AT, c.AT_BEGINNING)
        or items[-1] != (c.AT, c.AT_END)
        or not _is_any_star(items[-2])
    ):
        return None
    if groups < 1 or groups > 9:
        return None
    pieces = _replacement_pieces(replacement, groups)
    if pieces is None:
        return None
    named = _name_groups(head)
    if named is None:
        return None
    reparsed = _parse(named)
    if reparsed is None or str(reparsed[0]) != str(items[:-2]):
        return None
    return TailSplit(pattern, replacement, named, pieces)


def _parse(pattern: str) -> tuple[list[object], int] | None:
    """Python's parse of ``pattern`` as (top-level items, number of
    capturing groups), or None where Python cannot read it or warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            parsed = re._parser.parse(pattern)  # type: ignore[attr-defined]
        except (re.error, OverflowError, RecursionError, Warning):
            return None
    return list(parsed), parsed.state.groups - 1


def _replacement_pieces(replacement: str, groups: int) -> list[str | int] | None:
    """RE2 rewrite text as literals and group numbers; None for ``\\0``
    (the whole match, which runs past the head), a group the pattern lacks,
    or any other backslash sequence."""
    pieces: list[str | int] = []
    at = 0
    for m in _REPLACEMENT_PIECE.finditer(replacement):
        if m.start() != at:
            return None
        at = m.end()
        if m.group(1) is not None:
            number = int(m.group(1))
            if number == 0 or number > groups:
                return None
            pieces.append(number)
        else:
            literal = "\\" if m.group(2) is None else m.group(2)
            if pieces and isinstance(pieces[-1], str):
                pieces[-1] += literal
            else:
                pieces.append(literal)
    if at != len(replacement):
        return None
    return pieces


def _name_groups(head: str) -> str | None:
    """``head`` with each capturing group named ``g<k>``; None when the text
    has something this scan does not follow (a POSIX class, a stray
    bracket). The caller checks the result parses as the head does."""
    out = []
    count = 0
    i = 0
    n = len(head)
    in_class = False
    while i < n:
        c = head[i]
        if c == "\\":
            out.append(head[i : i + 2])
            i += 2
            continue
        if in_class:
            if c == "[" and head.startswith("[:", i):
                return None
            if c == "]":
                in_class = False
            out.append(c)
            i += 1
            continue
        if c == "[":
            in_class = True
            j = i + 1
            if head.startswith("^", j):
                j += 1
            if head.startswith("]", j):
                j += 1  # a leading ] is a literal
            out.append(head[i:j])
            i = j
            continue
        if c == "(" and not head.startswith("(?", i):
            count += 1
            out.append(f"(?P<g{count}>")
            i += 1
            continue
        out.append(c)
        i += 1
    if in_class:
        return None
    return "".join(out)


# ---------------------------------------------------------------------------
# The head as a program for the byte matcher in ``_libs/lazy_string.pyx``
# (``head_program_match``): RE2 finds the head's groups at about 300 ns a
# row (q29); a backtracking walk over the few bytes of a URL's host takes a
# small part of that. Only a head built from literals, classes of ASCII
# characters, ``.``, groups, alternatives and repeats compiles; a row the
# matcher leaves undecided (a newline, or too many steps) takes the regex
# engine. Python and RE2 agree on these patterns: both take the first
# alternative and the longest (or, lazy, shortest) repeat that lets the
# rest match.

(
    _OP_MATCH,
    _OP_CHAR,
    _OP_SET,
    _OP_ANY,
    _OP_SPLIT,
    _OP_JMP,
    _OP_SAVE,
    _OP_SETREP,
) = range(8)
_MAX_PROGRAM = 4096
_MAX_COPIES = 64
# flags that change what a head means: IGNORECASE, LOCALE, MULTILINE,
# DOTALL, ASCII (re.U is Python's default for a str pattern; re.X only
# changes how the text reads)
_REFUSED_FLAGS = re.I | re.L | re.M | re.S | re.A


class _Refused(Exception):
    pass


class HeadProgram:
    """A compiled head: instructions (op, a, b), byte tables of its classes,
    and the number of capturing groups."""

    __slots__ = ("groups", "program", "sets")

    def __init__(self, program: np.ndarray, sets: np.ndarray, groups: int) -> None:
        self.program = program
        self.sets = sets
        self.groups = groups


def compile_head(pattern: str) -> HeadProgram | None:
    """The program of ``pattern``'s head (``^<head>.*$``, as ``split_tail``
    accepts it), or None when the head holds something it does not
    compile."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            parsed = re._parser.parse(pattern)  # type: ignore[attr-defined]
        except (re.error, OverflowError, RecursionError, Warning):
            return None
    if parsed.state.flags & _REFUSED_FLAGS:
        return None
    items = list(parsed)[1:-2]  # between ^ and .*$
    builder = _Builder()
    try:
        builder.sequence(items)
    except _Refused:
        return None
    builder.emit(_OP_MATCH)
    if len(builder.code) > _MAX_PROGRAM:
        return None
    program = np.array(builder.code, dtype=np.int32).reshape(-1)
    sets = np.concatenate(builder.sets) if builder.sets else np.zeros(0, dtype=np.uint8)
    return HeadProgram(program, sets, parsed.state.groups - 1)


def _min_length(items: list[object]) -> int:
    """The fewest bytes ``items`` can match (0: it can match nothing)."""
    c = re._constants  # type: ignore[attr-defined]
    total = 0
    op: object
    av: Any
    for op, av in items:  # type: ignore[misc]
        if op == c.LITERAL:
            total += len(chr(av).encode())
        elif op in (c.NOT_LITERAL, c.IN, c.ANY):
            total += 1
        elif op == c.SUBPATTERN:
            total += _min_length(list(av[3]))
        elif op in (c.MAX_REPEAT, c.MIN_REPEAT):
            total += av[0] * _min_length(list(av[2]))
        elif op == c.BRANCH:
            total += min(_min_length(list(alt)) for alt in av[1])
    return total


class _Builder:
    def __init__(self) -> None:
        self.code: list[list[int]] = []
        self.sets: list[np.ndarray] = []

    def emit(self, op: int, a: int = 0, b: int = 0) -> int:
        self.code.append([op, a, b])
        if len(self.code) > _MAX_PROGRAM:
            raise _Refused
        return len(self.code) - 1

    def sequence(self, items: list[object]) -> None:
        for item in items:
            self.item(item)

    def table(self, members: list[int], negate: bool) -> int:
        """A byte table: ASCII bytes by ``members``; a byte of 0x80 or more
        (the first byte of a character outside ASCII) is in a negated class
        only."""
        table = np.zeros(256, dtype=np.uint8)
        table[members] = 1
        if negate:
            table[:128] ^= 1
            table[128:] = 1
        self.sets.append(table)
        return len(self.sets) - 1

    def class_table(self, item: object) -> int | None:
        """The byte table of a one-character item (a literal, a class,
        ``.``), or None for any other item."""
        c = re._constants  # type: ignore[attr-defined]
        op: object
        av: Any
        op, av = item  # type: ignore[misc]
        if op == c.LITERAL and av < 128:
            return self.table([av], negate=False)
        if op == c.NOT_LITERAL and av < 128:
            return self.table([av], negate=True)
        if op == c.ANY:
            return self.table([10], negate=True)  # all but a newline
        if op == c.IN:
            return self._in_table(av)
        return None

    def _in_table(self, av: list[tuple[object, object]]) -> int:
        c = re._constants  # type: ignore[attr-defined]
        members: list[int] = []
        negate = False
        for kind, value in av:
            if kind == c.NEGATE:
                negate = True
            elif kind == c.LITERAL and value < 128:  # type: ignore[operator]
                members.append(value)  # type: ignore[arg-type]
            elif kind == c.RANGE and value[1] < 128:  # type: ignore[index]
                members.extend(range(value[0], value[1] + 1))  # type: ignore[index]
            else:
                raise _Refused  # \d, \w, a character outside ASCII
        return self.table(members, negate)

    def item(self, item: object) -> None:
        c = re._constants  # type: ignore[attr-defined]
        op: object
        av: Any
        op, av = item  # type: ignore[misc]
        if op == c.LITERAL:
            for byte in chr(av).encode():
                self.emit(_OP_CHAR, byte)
        elif op == c.NOT_LITERAL:
            if av >= 128:
                raise _Refused
            self.emit(_OP_SET, self.table([av], negate=True))
        elif op == c.ANY:
            self.emit(_OP_ANY)
        elif op == c.IN:
            self.emit(_OP_SET, self._in_table(av))
        elif op == c.SUBPATTERN:
            group, add_flags, del_flags, sub = av
            if add_flags or del_flags:
                raise _Refused
            if group is not None:
                self.emit(_OP_SAVE, 2 * group - 2)
            self.sequence(list(sub))
            if group is not None:
                self.emit(_OP_SAVE, 2 * group - 1)
        elif op in (c.MAX_REPEAT, c.MIN_REPEAT):
            self.repeat(av, greedy=op == c.MAX_REPEAT)
        elif op == c.BRANCH:
            self.branch([list(alt) for alt in av[1]])
        else:
            raise _Refused  # anchors, back-references, look-arounds

    def repeat(self, av: tuple[int, int, object], greedy: bool) -> None:
        c = re._constants  # type: ignore[attr-defined]
        lo, hi, sub = av
        items = list(sub)  # type: ignore[call-overload]
        unbounded = hi == c.MAXREPEAT
        if lo > _MAX_COPIES or (not unbounded and hi > _MAX_COPIES):
            raise _Refused
        if unbounded and _min_length(items) == 0:
            raise _Refused  # a loop that can match nothing
        for _ in range(lo):
            self.sequence(items)
        if unbounded and greedy and len(items) == 1:
            table = self.class_table(items[0])
            if table is not None:
                # the longest run of one class: one step, not a loop
                self.emit(_OP_SETREP, table)
                return
        if unbounded:
            loop = self.emit(_OP_SPLIT)
            self.sequence(items)
            self.emit(_OP_JMP, loop)
            self._point(loop, loop + 1, len(self.code), greedy)
            return
        splits = []
        for _ in range(hi - lo):
            splits.append(self.emit(_OP_SPLIT))
            self.sequence(items)
        end = len(self.code)
        for split in splits:
            self._point(split, split + 1, end, greedy)

    def _point(self, split: int, body: int, past: int, greedy: bool) -> None:
        first, second = (body, past) if greedy else (past, body)
        self.code[split][1] = first
        self.code[split][2] = second

    def branch(self, alternatives: list[list[object]]) -> None:
        jumps = []
        for k, alt in enumerate(alternatives):
            last = k == len(alternatives) - 1
            split = None if last else self.emit(_OP_SPLIT)
            self.sequence(alt)
            if not last:
                jumps.append(self.emit(_OP_JMP))
                assert split is not None
                self.code[split][1] = split + 1
                self.code[split][2] = len(self.code)
        for jump in jumps:
            self.code[jump][1] = len(self.code)
