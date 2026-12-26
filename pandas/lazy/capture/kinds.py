"""
The classes of stand-ins, for modules that those classes need themselves.

A frame gives columns and a column gives frames, so one of the two modules
cannot import the other. Each puts its class here once it is defined, and the
others read it from here when they run.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    TypeGuard,
)

from pandas import (
    DataFrame,
    Series,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.groupby import CaptureGroupBy
    from pandas.lazy.capture.indexing import Indexer
    from pandas.lazy.capture.unrun_labels import Labels
    from pandas.lazy.capture.series import (
        CaptureSeries,
        SplitText,
    )

frame: type[CaptureFrame]
series: type[CaptureSeries]
groupby: type[CaptureGroupBy]
indexer: type[Indexer]
labels: type[Labels]
split_text: type[SplitText]


# A stand-in says it is an instance of what it stands for, as libraries ask.


def is_real_frame(value: object) -> TypeGuard[DataFrame]:
    """Whether ``value`` is a DataFrame, and not a stand-in for one."""
    return issubclass(type(value), DataFrame)


def is_real_series(value: object) -> TypeGuard[Series]:
    """Whether ``value`` is a Series, and not a stand-in for one."""
    return issubclass(type(value), Series)
