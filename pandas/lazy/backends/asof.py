"""
The as-of join both evaluators hand to pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAlias,
)

if TYPE_CHECKING:
    from pandas import (
        DataFrame,
        Timedelta,
    )
    from pandas._typing import DtypeObj

AsofStrategy: TypeAlias = Literal["backward", "forward", "nearest"]


@dataclass(frozen=True)
class AsofSpec:
    """What an as-of join matches on.

    For each left row, the right row of the same ``by`` values whose key is
    the last one at or before the left key ("backward"), the first one at or
    after it ("forward") or the closest one ("nearest"); no further away than
    ``tolerance`` when one is given, and not equal to the left key when
    ``allow_exact_matches`` is False.
    """

    left_on: str
    right_on: str
    left_by: tuple[str, ...] = ()
    right_by: tuple[str, ...] = ()
    strategy: AsofStrategy = "backward"
    # a number, or a Timedelta for a datetime key
    tolerance: float | Timedelta | None = None
    allow_exact_matches: bool = True
    suffix: tuple[str, str] = ("_x", "_y")

    def merged_right_columns(self) -> set[str]:
        """Right key columns the result does not repeat: those named as
        their left counterpart."""
        merged = {self.right_on} if self.left_on == self.right_on else set()
        merged.update(
            right
            for left, right in zip(self.left_by, self.right_by, strict=True)
            if left == right
        )
        return merged


def asof_join_in_pandas(
    left: DataFrame, right: DataFrame, spec: AsofSpec, dtypes: dict[str, DtypeObj]
) -> DataFrame:
    """``pandas.merge_asof`` of the two frames, with every column in its
    planned type (``dtypes``).

    Eager types a right column from the data: a NumPy integer column stays
    integer when every left row found a match and becomes float64 when one
    did not. Here it is always the type that can hold a missing row.
    """
    from pandas import merge_asof

    merged = merge_asof(
        left,
        right,
        left_on=spec.left_on,
        right_on=spec.right_on,
        left_by=list(spec.left_by) or None,
        right_by=list(spec.right_by) or None,
        suffixes=spec.suffix,
        # the annotation leaves out the float tolerance of a float key
        tolerance=spec.tolerance,  # type: ignore[arg-type]
        allow_exact_matches=spec.allow_exact_matches,
        direction=spec.strategy,
    )
    casts = {
        name: dtype
        for name, dtype in dtypes.items()
        if name in merged.columns and merged[name].dtype != dtype
    }
    return merged.astype(casts) if casts else merged
