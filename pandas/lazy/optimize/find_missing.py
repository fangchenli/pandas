"""
Column types that a file does not tell: whole numbers or bools with a missing value are
float64 or object in eager pandas, and a Parquet file without statistics shows missing
values only when it is read. A CSV file shows the types of its first rows, and those
of the others to a query that read them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import (
    CSVSource,
    ParquetSource,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.csv_reader import (
        ColumnType,
        SourceKey,
    )
    from pandas.lazy.plan import LogicalPlan


class FindMissing(PlanVisitor):
    """Give the file sources of a plan the types of the columns they read
    (``with_missing_found``). Last, when they read no others."""

    def _visit_default(self, plan: LogicalPlan) -> LogicalPlan:
        if isinstance(plan, (ParquetSource, CSVSource)):
            return plan.with_missing_found()
        return plan


class WithTypes(PlanVisitor):
    """Give the CSV sources ``key`` of a plan other ``types``."""

    def __init__(self, key: SourceKey, types: dict[str, ColumnType]) -> None:
        self.key = key
        self.types = types

    def _visit_default(self, plan: LogicalPlan) -> LogicalPlan:
        if isinstance(plan, CSVSource) and plan.key() == self.key:
            return plan.with_types(self.types)
        return plan
