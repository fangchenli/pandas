"""CSV sources of a query in the form that can be read in parts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import (
    fields,
    replace,
)
from typing import TypeAlias

from pandas.lazy.csv_pieces import (
    CSVFormat,
    find_csv_pieces,
)
from pandas.lazy.physical.base import ExecutionContext
from pandas.lazy.plan import (
    CSVSource,
    LogicalPlan,
)

# by the path of a source, columns that turned out to have missing values
NullColumns: TypeAlias = Mapping[str, frozenset[str]]


def with_csv_pieces(root: LogicalPlan, nulls: NullColumns) -> dict[int, LogicalPlan]:
    """By ``id``, what each node of ``root`` becomes when the CSV sources know
    their files and types. Nodes without one below them stay the same."""
    new: dict[int, LogicalPlan] = {}

    def visit(node: LogicalPlan) -> LogicalPlan:
        if id(node) not in new:
            new[id(node)] = (
                _divisible(node)
                if isinstance(node, CSVSource)
                else (_with_inputs(node))
            )
        return new[id(node)]

    def _with_inputs(node: LogicalPlan) -> LogicalPlan:
        changed: dict[str, object] = {}
        for field in fields(node):  # type: ignore[arg-type]
            value = getattr(node, field.name)
            if isinstance(value, LogicalPlan):
                if (one := visit(value)) is not value:
                    changed[field.name] = one
            elif field.name == "inputs":
                several = tuple(map(visit, value))
                if any(a is not b for a, b in zip(several, value, strict=True)):
                    changed[field.name] = several
        return replace(node, **changed) if changed else node  # type: ignore[type-var]

    def _divisible(source: CSVSource) -> CSVSource:
        if source.pieces is not None or source.n_rows is not None:
            return source
        csv_format = CSVFormat(
            source.sep,
            source.header,
            source.skip_rows,
            # as PhysicalCSVScan
            ExecutionContext.batch_size * 1024,
        )
        known = nulls.get(source.path, frozenset())
        pieces = find_csv_pieces(source.path, csv_format, known)
        return source if pieces is None else source.part(pieces)

    visit(root)
    return new
