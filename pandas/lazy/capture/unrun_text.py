"""Parts of texts, for code that is not run: ``str.split`` and ``str.extract``."""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.backends.text_reading import SPECIAL
from pandas.lazy.capture.unrun import NeedsRows
from pandas.lazy.expr import Expr
from pandas.lazy.ir import Call

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.capture.series import CaptureSeries


class Parts:
    """The columns, or the lists, that the text of each row falls into.

    How many a split gives, only the rows know: a part that a text does not have is
    missing.
    """

    def __init__(
        self, take: Callable[[int], CaptureSeries], how_many: int | None = None
    ) -> None:
        self._take = take
        self.how_many = how_many

    def __getitem__(self, at: Any) -> CaptureSeries:
        if type(at) is not int or at < 0:
            raise NeedsRows("parts of texts other than by their number from 0")
        if self.how_many is not None and at >= self.how_many:
            raise KeyError(at)
        return self._take(at)

    get = __getitem__

    def __getattr__(self, name: str) -> object:
        if name == "str":
            return self
        if name.startswith("__"):
            raise AttributeError(name)
        raise NeedsRows(f"``.{name}`` of the parts of texts is not written as SQL")


def split_unrun(
    text: CaptureSeries,
    pat: Any = None,
    *,
    n: Any = -1,
    expand: Any = False,
    regex: Any = None,
) -> Parts:
    if not isinstance(pat, str) or not pat or n not in (-1, 0, 1):
        raise NeedsRows("str.split at blanks, or into two or more parts and a rest")
    if (regex or (regex is None and len(pat) > 1)) and SPECIAL & {*pat}:
        raise NeedsRows("str.split by a pattern")

    def take(at: int) -> CaptureSeries:
        how = {"by": pat, "at": at, "in_two": n == 1}
        return _text_of(text, "text_part", how, at if expand else text.name)

    return Parts(take)


def extract_unrun(
    text: CaptureSeries, pat: Any, flags: Any = 0, expand: Any = True
) -> Parts | CaptureSeries:
    if not isinstance(pat, str) or flags != 0:
        raise NeedsRows("str.extract with flags")
    pattern = re.compile(pat)
    if pattern.groups == 0:
        raise ValueError("pattern contains no capture groups")
    if pattern.groupindex or re.search(r"\)[?*{]|\|", pat):
        raise NeedsRows("str.extract with names, choices or groups that may be missing")

    def take(at: int) -> CaptureSeries:
        name = at if expand or pattern.groups > 1 else text.name
        return _text_of(text, "text_group", {"pattern": pat, "at": at}, name)

    if not expand and pattern.groups == 1:
        return take(0)
    return Parts(take, pattern.groups)


def as_category(text: Expr) -> Expr:
    return Expr(Call("as_category", (text._ir,)))


def _text_of(
    text: CaptureSeries, function: str, how: dict[str, Any], name: Any
) -> CaptureSeries:
    """A function of a text that only ``sql_writer`` knows."""
    return text._with(Expr(Call(function, (text._plan()[1]._ir,), how)), name)
