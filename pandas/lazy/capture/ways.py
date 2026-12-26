"""The ways through the branches of a function that is called with stand-ins."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    NamedTuple,
    NoReturn,
)

from pandas.lazy.capture.rows import (
    Unsupported,
    key_of,
    reason,
)
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.expr import Expr

_ERROR = object()  # what a way that raises gives
_MAX_WAYS = 64


class Branch(NamedTuple):
    """What a function gives where ``test`` holds, and where not.

    Each side is a value for the rows, or another branch.
    """

    test: Expr
    first: object
    second: object


class Ways:
    """One way through a function at a time, and the ways not yet taken."""

    def __init__(self) -> None:
        self.failed: str | None = None
        self._runs = 0
        self._ahead: list[bool] = []  # the way to take, as far as it is known
        self._taken: list[tuple[Expr, bool]] = []
        self.troubles: list[Expr] = []  # true for a row the plan cannot answer for

    def fail(self, why: str) -> NoReturn:
        self.failed = self.failed or why
        raise Unsupported(why)

    def decide(self, test: Expr) -> bool:
        key = key_of(test._ir)
        for other, answer in self._taken:
            if other is test or (key is not None and key_of(other._ir) == key):
                return answer
        at = len(self._taken)
        if at >= _MAX_WAYS:
            self.fail("a function with too many branches")
        answer = self._ahead[at] if at < len(self._ahead) else True
        self._taken.append((test, answer))
        return answer

    def error_if(self, test: Expr, error: type[Exception]) -> None:
        """What Python does with a row for which ``test`` holds."""
        if self.decide(test):
            raise error("a value of a row")

    def last_digits(self, test: Expr) -> None:
        """Rows for which the plan may differ in the last digits, or is out of the
        range of a type. In a database that is so for every step."""
        if not UNRUN.get():
            self.trouble(test)

    def trouble(self, test: Expr | None = None) -> None:
        """Rows on this way for which ``test`` holds are for eager pandas.

        In code that is not run, they are the rows for which Python raises.
        """
        if test is not None and len(self._taken) < len(self._ahead):
            return  # noted when this way was taken before
        for other, answer in reversed(self._taken):
            step = other if answer else ~other
            test = step if test is None else step & test
        if test is None:
            raise Unsupported("a function that raises an error")
        self.troubles.append(test)

    def grow(self, call: Callable[[], object], ahead: list[bool]) -> object:
        self._runs += 1
        if self._runs > _MAX_WAYS:
            raise Unsupported("a function with too many branches")
        self._ahead, self._taken = ahead, []
        try:
            out = call()
        except Exception as err:  # code of the caller, which may raise anything
            out = _ERROR
            if self.failed is None:
                if not self._taken:
                    raise Unsupported(reason(err)) from err
                self.trouble()
        if self.failed is not None:
            raise Unsupported(self.failed)
        taken = self._taken
        if len(taken) < len(ahead):
            raise Unsupported("a function that is not the same each time")
        for at in range(len(taken) - 1, len(ahead) - 1, -1):
            way = [answer for _, answer in taken[:at]]
            other = self.grow(call, [*way, False])
            if out is _ERROR or other is _ERROR:
                out = other if out is _ERROR else out
            else:
                out = Branch(taken[at][0], out, other)
        return out


def leaves(tree: object) -> list[object]:
    """What each way gives."""
    if isinstance(tree, Branch):
        return [*leaves(tree.first), *leaves(tree.second)]
    return [tree]


def nearest(value: Expr) -> Expr:
    """The nearest whole number, the even one of two."""
    below = value // lit(1.0)
    past = value - below
    up = (past > lit(0.5)) | ((past == lit(0.5)) & (below % lit(2.0) == lit(1.0)))
    return when(up).then(below + lit(1.0)).otherwise(below)


def beyond(value: Expr, bound: float) -> Expr:
    return (value >= lit(bound)) | (value <= lit(-bound))
