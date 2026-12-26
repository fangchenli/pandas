"""``interpolate`` in code that is not run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.values import (
    dtype_of,
    holds_numbers,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr


def interpolated(rows: Rows, expr: Expr, keys: list[str | Expr] | None) -> Expr:
    """Each missing number on the line between those before and after it.

    Rows after the last number get that one, and rows before the first get none.
    """
    if not UNRUN.get():
        raise Unsupported("not captured")
    if not holds_numbers(dtype_of(rows, expr)):
        raise Unsupported("interpolate of other values than numbers")
    value = rows.as_column("number", expr.cast(np.dtype("float64")))

    def over(window: Expr) -> Expr:
        return window if keys is None else window.over(keys)

    place = over(value.row_number()).cast(np.dtype("float64"))
    known = when(value.is_not_null()).then(place).otherwise(lit(np.nan))
    before, after = over(value.ffill()), over(value.bfill())
    start, end = over(known.ffill()), over(known.bfill())
    between = before + (after - before) * ((place - start) / (end - start))
    filled = when(after.is_null()).then(before).otherwise(between)
    return when(value.is_null()).then(filled).otherwise(value)
