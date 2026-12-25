"""A single value that only the database will know."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan


@dataclass(frozen=True, eq=False)
class Total:
    """The one value of a plan of one row and one column.

    Code that is written as SQL has it as the value of a ``Literal``. The text gets
    a subquery in its place. The engine cannot run a plan that holds one.
    """

    plan: LogicalPlan
