"""
Column types that a file does not tell: whole numbers or bools with a missing value are
float64 or object in eager pandas, and a Parquet file without statistics shows missing
values only when it is read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.plan import ParquetSource

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan


class FindMissing(PlanVisitor):
    """Give the Parquet sources of a plan the types of the columns they read
    (``ParquetSource.with_missing_found``). Last, when they read no others."""

    def _visit_default(self, plan: LogicalPlan) -> LogicalPlan:
        return plan.with_missing_found() if isinstance(plan, ParquetSource) else plan
