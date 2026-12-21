"""Putting the frames of several partitions together."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pandas import DataFrame


def together(frames: list[DataFrame]) -> DataFrame:
    """The rows of ``frames``, one frame after the other."""
    # a frame without rows may not have the types that values would give it
    filled = [frame for frame in frames if len(frame)]
    if len(filled) <= 1:
        return (filled or frames)[0].reset_index(drop=True)
    first = filled[0].dtypes
    for frame in filled[1:]:
        if not frame.dtypes.equals(first):
            differ = [
                f"{name!r}: {first[name]} and {frame.dtypes[name]}"
                for name in first.index
                if frame.dtypes[name] != first[name]
            ]
            raise NotImplementedError(
                f"partitions that disagree about the types of {', '.join(differ)}"
            )
    return pd.concat(filled, ignore_index=True)
