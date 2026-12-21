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
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from pandas.lazy.backends.types import PyArrowArray

_REPLACEMENT_PIECE = re.compile(r"\\(\d)|\\\\|([^\\]+)")


class TailSplit:
    """A pattern ``^<head>.*$`` split for ``replace(pattern, replacement)``.

    ``named_head`` is the head with its groups named ``g1``, ``g2``, ... so
    ``extract_regex`` can return them; ``pieces`` is the replacement as
    literal strings and group numbers."""

    __slots__ = ("named_head", "pattern", "pieces", "replacement")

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

    def apply(self, arr: PyArrowArray) -> PyArrowArray:
        """``replace_substring_regex(arr, pattern, replacement)``."""
        if isinstance(arr, pa.ChunkedArray):
            return pa.chunked_array(
                [self.apply(chunk) for chunk in arr.chunks], type=arr.type
            )
        if len(arr) == 0:
            return pc.replace_substring_regex(arr, self.pattern, self.replacement)
        found = pc.extract_regex(arr, self.named_head)
        result = pc.if_else(pc.is_valid(found), self._fill(found, arr.type), arr)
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
