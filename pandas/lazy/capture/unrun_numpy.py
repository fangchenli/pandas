"""The functions of NumPy that choose values, for code that is not run.

NumPy calls them with arrays only, so the code gets this module in the place of
``numpy``. The others are NumPy's own: those of each value reach the stand-ins as
universal functions.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.capture import kinds
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
    reason,
)
from pandas.lazy.capture.unrun import (
    ByPosition,
    NeedsRows,
)
from pandas.lazy.capture.values import (
    dtype_of,
    is_missing,
    literal,
    may_miss,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr


class UnrunNumpy:
    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    def where(self, condition: Any, *choices: Any) -> Any:
        if not _is_captured([condition, *choices]):
            return np.where(condition, *choices)
        if len(choices) != 2:
            raise NeedsRows("the positions that numpy.where gives")
        return _choose("where", [condition], [choices[0]], choices[1])

    def select(self, condlist: Any, choicelist: Any, default: Any = 0) -> Any:
        if not _is_captured([*condlist, *choicelist, default]):
            return np.select(condlist, choicelist, default)
        if len(condlist) != len(choicelist) or len(condlist) == 0:
            raise ValueError("as many conditions as choices are needed")
        return _choose("select", condlist, choicelist, default)


def _is_captured(values: Sequence[Any]) -> bool:
    return any(isinstance(v, (kinds.series, kinds.frame, ByPosition)) for v in values)


def _choose(
    name: str, tests: Sequence[Any], choices: Sequence[Any], default: Any
) -> ByPosition:
    try:
        first = tests[0]
        if not isinstance(first, kinds.series):
            raise Unsupported("a condition that is not a column")
        rows = first._plan()[0]
        kinds_found: set[str] = set()
        out: Any = None
        for test, choice in zip(tests, choices, strict=True):
            chosen = _column(rows, choice, kinds_found)
            out = (when if out is None else out.when)(_test(rows, test)).then(chosen)
        expr = out.otherwise(_column(rows, default, kinds_found))
        if len(kinds_found) != 1:
            # (to text, NumPy writes numbers as text)
            raise Unsupported("choices of several types, or only missing ones")
        return ByPosition(first._with(expr, None))
    except REFUSALS as err:
        raise NeedsRows(f"numpy.{name} is not written as SQL: {reason(err)}") from None


def _test(rows: Rows, test: Any) -> Expr:
    if not isinstance(test, kinds.series) or test._rows is not rows:
        raise Unsupported("a condition of other rows")
    dtype = test._dtype()
    if not dtype.is_boolean() or may_miss(dtype):
        raise Unsupported("a condition that is not true or false")
    return test._plan()[1]


def _column(rows: Rows, value: Any, found: set[str]) -> Expr:
    """A choice as a column; its type is added to ``found``."""
    if isinstance(value, ByPosition):
        value = value.beside(rows)
    if isinstance(value, kinds.series):
        if value._rows is not rows:
            raise Unsupported("a choice of other rows")
        expr = value._plan()[1]
    elif is_missing(value):
        return lit(None)
    else:
        expr = literal(value)
    dtype = dtype_of(rows, expr)
    if dtype.is_boolean():
        found.add("true or false")
    elif dtype.is_numeric():
        found.add("number")
    elif dtype.is_string():
        found.add("text")
    elif isinstance(value, kinds.series):
        found.add(str(dtype.to_pandas_dtype()))
    else:
        raise Unsupported("a constant that is not a number or text")
    return expr
