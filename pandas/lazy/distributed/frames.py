"""Putting the frames of several partitions together."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pandas import (
        DataFrame,
        Series,
    )


def together(frames: list[DataFrame]) -> DataFrame:
    """The rows of ``frames``, one frame after the other."""
    # a frame without rows may not have the types that values would give it
    filled = [frame for frame in frames if len(frame)]
    if len(filled) <= 1:
        return (filled or frames)[0].reset_index(drop=True)
    check_types([frame.dtypes for frame in filled])
    return pd.concat(filled, ignore_index=True)


def check_types(types: list[Series]) -> None:
    """Raise when the types of the columns are not the same in all parts."""
    first = types[0]
    for others in types[1:]:
        if not others.equals(first):
            differ = [
                f"{name!r}: {first[name]} and {others[name]}"
                for name in first.index
                if others[name] != first[name]
            ]
            raise NotImplementedError(
                f"partitions that disagree about the types of {', '.join(differ)}"
            )
