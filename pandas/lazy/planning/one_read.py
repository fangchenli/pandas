"""
Aggregates of one Parquet file under different filters: the file read once.

TPC-DS q9 takes 15 averages and counts of its sales, each of another range of
quantities. Each would read the same few columns with its filter. Read once without a
filter (``share_reads``), and each filter then applied to the columns in memory, most of
that work is done once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.expr import col
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    ParquetSource,
    Project,
    with_fields,
)
from pandas.lazy.walk import each_node

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import Schema

# The filters pay with the read where each column is read this often on average (a
# filtered read does not write the rows it drops)
_MIN_READS = 1.5


def filters_after_one_read(
    plan: LogicalPlan,
    scan_of: Callable[[ParquetSource], PhysicalParquetScan],
    memory_budget: int | str | MemoryBudget | None,
) -> LogicalPlan:
    """``plan`` with the filters of such scans above them, and the scans alike."""
    by_file: dict[tuple[str, str | None], dict[int, ParquetSource]] = {}
    for node in each_node(plan):
        source = _file_aggregated(node)
        if source is not None:
            key = source.path, source.dtype_backend
            by_file.setdefault(key, {})[id(source)] = source
    alike: dict[int, ParquetSource] = {}
    for sources in by_file.values():
        one = _read_for_all(list(sources.values()))
        if (
            one is not None
            and _fits(scan := scan_of(one), memory_budget)
            and _values_read(map(scan_of, sources.values()))
            >= _MIN_READS * _values_read([scan])
        ):
            alike |= dict.fromkeys(sources, one)
    return _FiltersApart(alike).optimize(plan) if alike else plan


def _file_aggregated(node: LogicalPlan) -> ParquetSource | None:
    """The filtered file whose rows alone an aggregate takes."""
    if not isinstance(node, Aggregate):
        return None
    below = node.input
    while isinstance(below, (Project, Filter)):
        below = below.input
    if (
        isinstance(below, ParquetSource)
        and below.predicate is not None
        and below.limit is None
        and below.pieces is None
    ):
        return below
    return None


def _read_for_all(sources: list[ParquetSource]) -> ParquetSource | None:
    """All columns of the ``sources`` of one file without a filter; None where each
    source is better read on its own."""
    columns = [
        _columns_read(source.resolve_schema(), source.predicate) for source in sources
    ]
    together = frozenset().union(*columns)
    if sum(map(len, columns)) < _MIN_READS * len(together):
        return None  # (told sooner than ``_values_read`` does)
    schemas = [source.file_schema() for source in sources]
    # (one may have dates in Arrow that the others read as objects)
    if any(schema[n] != schemas[0][n] for schema in schemas for n in together):
        return None
    names = tuple(name for name in schemas[0].names if name in together)
    one = with_fields(sources[0], columns=names, predicate=None)
    # (a scan's filter compares such objects faster, and with text too)
    return None if one.date_columns() or one.decimal_columns() else one


def _columns_read(schema: Schema, predicate: Expr | None) -> frozenset[str]:
    names = frozenset(schema.names)
    return names if predicate is None else names | get_referenced_columns(predicate)


def _values_read(scans: Iterable[PhysicalParquetScan]) -> int:
    """How many values these scans read, without the row groups that their filters rule
    out by the statistics."""
    return sum(
        rows * len(_columns_read(scan.schema, scan.predicate))
        for scan in scans
        for _, _, rows in scan.matching_groups()
    )


def _fits(
    scan: PhysicalParquetScan, memory_budget: int | str | MemoryBudget | None
) -> bool:
    """Whether the query may hold what ``scan`` reads."""
    budget = MemoryBudget.from_setting(memory_budget)
    return scan.reads_whole() and (
        budget is None or not budget.too_big_to_read_whole(scan.decoded_size())
    )


class _FiltersApart(PlanVisitor):
    """The sources ``alike`` (by id) replaced: the filter of each over what is read
    for all."""

    def __init__(self, alike: dict[int, ParquetSource]) -> None:
        self.alike = alike

    def visit_file(self, plan: LogicalPlan) -> LogicalPlan:
        one = self.alike.get(id(plan))
        if one is None:
            return plan
        assert isinstance(plan, ParquetSource) and plan.predicate is not None
        kept = Filter(one, plan.predicate)
        names = plan.resolve_schema().names
        return Project(kept, tuple(col(name) for name in names))
