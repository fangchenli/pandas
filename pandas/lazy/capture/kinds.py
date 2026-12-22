"""
The classes of stand-ins, for modules that those classes need themselves.

A frame gives columns and a column gives frames, so one of the two modules
cannot import the other. Each puts its class here once it is defined, and the
others read it from here when they run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.groupby import CaptureGroupBy
    from pandas.lazy.capture.indexing import Indexer
    from pandas.lazy.capture.series import (
        CaptureSeries,
        SplitText,
    )

frame: type[CaptureFrame]
series: type[CaptureSeries]
groupby: type[CaptureGroupBy]
indexer: type[Indexer]
split_text: type[SplitText]
