"""
Operations on pyarrow arrays that pyarrow.compute does not offer directly.

The functions take and return pyarrow data, so that the array classes can share them.
"""

from __future__ import annotations

from datetime import date
import re
from typing import TYPE_CHECKING

from pandas.compat import HAS_PYARROW

if HAS_PYARROW:
    import pyarrow as pa
    import pyarrow.compute as pc

if TYPE_CHECKING:
    import pyarrow

# strftime directives whose output is the same for all times of a day
_DAY_DIRECTIVES = frozenset("aAbBCdDeFgGhjmuUVwWxyY%")


def strftime(values: pyarrow.ChunkedArray, format: str) -> pyarrow.ChunkedArray:
    """
    Format timestamps, each distinct day only once if ``format`` has no time in it.
    """
    if _DAY_DIRECTIVES.issuperset(re.findall("%(.)", format, re.DOTALL)):
        # the cast gives the local date of a timestamp with a time zone
        days = values.cast(pa.date32())
        unique_days = pc.unique(days)
        if len(unique_days) <= len(days) // 2:
            formatted = pc.strftime(unique_days, format=format)
            return pc.take(formatted, pc.index_in(days, value_set=unique_days))
    return pc.strftime(values, format=format)


def day_name(values: pyarrow.ChunkedArray, locale: str) -> pyarrow.ChunkedArray:
    # 1970-01-05 was a Monday, which pc.day_of_week numbers 0
    week = pa.array(range(4, 11), type=pa.date32())
    names = pc.strftime(week, format="%A", locale=locale)
    return pc.take(names, pc.day_of_week(values))


def month_name(values: pyarrow.ChunkedArray, locale: str) -> pyarrow.ChunkedArray:
    # pc.month starts at 1, so position 0 is not used
    months = pa.array([None, *(date(1970, month, 1) for month in range(1, 13))])
    names = pc.strftime(months, format="%B", locale=locale)
    return pc.take(names, pc.month(values))
