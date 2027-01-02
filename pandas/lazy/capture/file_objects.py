"""The Decimal and date objects that pandas makes of DECIMAL and DATE columns.

A plan knows such columns of a file (``LazyDtype.objects``). What pandas does with the
objects has a plan. What is an error in pandas is refused with the line that helps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.capture.numbered import holds_numbers
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.values import is_whole

if TYPE_CHECKING:
    from pandas.lazy.types import LazyDtype


COMPARISONS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")


AS_TIMES = "a column of dates, not times: use pandas.to_datetime(column) first"


def holds_decimals(dtype: LazyDtype) -> bool:
    return dtype.objects == "decimal"


def holds_dates(dtype: LazyDtype) -> bool:
    return dtype.objects == "date"


def check_operator(name: str, left: LazyDtype, right: LazyDtype) -> None:
    """Raise for an operator that pandas does not have for dates or decimals."""
    compares = name in COMPARISONS
    if holds_dates(left) or holds_dates(right):
        if compares and not (holds_dates(left) and holds_dates(right)):
            raise Unsupported(
                "dates compared with something else: compare with a datetime.date, "
                "or use pandas.to_datetime(column) first"
            )
    elif holds_decimals(left) or holds_decimals(right):
        other = right if holds_decimals(left) else left
        if holds_decimals(other) or is_whole(other):
            return
        if compares and holds_numbers(other):
            return
        if holds_numbers(other):
            raise Unsupported(
                "arithmetic of Decimal and float, an error in pandas too: "
                "use column.astype(float) first"
            )
        raise Unsupported("a Decimal beside a value that is not a number")
