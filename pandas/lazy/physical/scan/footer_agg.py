"""Whole-file ``count`` / ``min`` / ``max`` answered from Parquet footers.

A Parquet file records, for every column of every row group, how many
values are null and (for most types) the smallest and largest value. A
query that asks only for those over a whole file needs no data page:

    scan(path).agg(col("day").min(), col("day").max(), col("id").count())

The node below answers such an aggregate from the footers when they hold
what it needs, and otherwise runs the ordinary plan it was built beside.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy import engine_entry
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.backends.parquet_files import group_rows
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalPlan,
)
from pandas.lazy.physical.scan.arrays import scanned_arrays

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
    from pandas.lazy.types import Schema

# (output, column, function)
FooterSpec = tuple[str, str, str]

_FOOTER_AGGS = frozenset({"count", "min", "max"})


def footer_specs(agg_exprs: tuple[Expr, ...]) -> tuple[FooterSpec, ...] | None:
    """The aggregates as ``(output, column, function)`` when every one is a
    plain ``count``, ``min`` or ``max`` of a column; None otherwise."""
    specs = []
    for expr in agg_exprs:
        ir = expr._ir
        if not isinstance(ir, Alias) or not isinstance(ir.arg, Call):
            return None
        call = ir.arg
        if (
            not call.is_aggregate
            or call.function not in _FOOTER_AGGS
            or call.kwargs
            or len(call.args) != 1
            or not isinstance(call.args[0], FieldRef)
        ):
            return None
        specs.append((ir.name, call.args[0].name, call.function))
    return tuple(specs) if specs else None


def _counts_from_footer(t: pa.DataType) -> bool:
    """Types whose missing values are exactly Parquet's nulls (a float NaN
    is missing to pandas and a value to Parquet)."""
    return (
        pa.types.is_integer(t)
        or pa.types.is_boolean(t)
        or pa.types.is_date(t)
        or pa.types.is_timestamp(t)
    )


def _extremes_from_footer(t: pa.DataType) -> bool:
    """Types whose footer minimum and maximum are the values' own, in the
    values' order (text statistics may be cut short; float ones leave NaN
    and the sign of zero open)."""
    return pa.types.is_signed_integer(t) or pa.types.is_date32(t)


@dataclass
class PhysicalFooterAggregate(PhysicalPlan):
    """A whole-file ``count`` / ``min`` / ``max`` from the Parquet footers,
    with the ordinary aggregate to run when a footer lacks a statistic.

    Childless: the ordinary plan runs through the pipeline engine as a
    query of its own, and only when it is needed.
    """

    scan: PhysicalParquetScan
    aggregate: PhysicalHashAggregate
    specs: tuple[FooterSpec, ...]
    schema: Schema

    def execute(self, context: ExecutionContext) -> ArrayDict:
        answered = self._from_footers(context)
        if answered is not None:
            return answered
        return engine_entry.execute_plan(self.aggregate, context)

    def _from_footers(self, context: ExecutionContext) -> ArrayDict | None:
        dataset = self.scan.dataset()
        file_schema = dataset.schema
        columns = list(dict.fromkeys(column for _, column, _ in self.specs))
        for _, column, func in self.specs:
            if column not in file_schema.names:
                return None
            t = file_schema.field(column).type
            if not (
                _counts_from_footer(t) if func == "count" else _extremes_from_footer(t)
            ):
                return None

        present = dict.fromkeys(columns, 0)  # values that are not null
        # per column: each row group's smallest and largest value
        extremes: dict[str, list[object]] = {column: [] for column in columns}
        any_null = dict.fromkeys(columns, False)
        for fragment in dataset.get_fragments():
            physical = fragment.physical_schema
            if physical.names != file_schema.names or any(
                physical.field(c).type != file_schema.field(c).type for c in columns
            ):
                return None  # a file of another schema: read it properly
            metadata = fragment.metadata
            if metadata.num_columns != len(file_schema):
                return None  # nested columns: leaves do not line up
            groups = [group for group, _ in group_rows(fragment)]
            for column in columns:
                index = file_schema.get_field_index(column)
                for g in groups:
                    chunk = metadata.row_group(g).column(index)
                    stats = chunk.statistics
                    if stats is None or not stats.has_null_count:
                        return None
                    values = chunk.num_values - stats.null_count
                    present[column] += values
                    any_null[column] = any_null[column] or stats.null_count > 0
                    if values and stats.has_min_max:
                        extremes[column] += [stats.min, stats.max]
                    elif values:
                        extremes[column] = [None]  # unknown: poisons the column
                        break

        wanted = [spec for spec in self.specs if spec[2] != "count"]
        surrogate = {}
        for _, column, _ in wanted:
            found = extremes[column]
            if not found or any(v is None for v in found):
                return None  # no value at all, or a group without statistics
            if any_null[column]:
                found = [*found, None]
            try:
                surrogate[column] = copied_to_arrow(
                    found, "values", type=file_schema.field(column).type
                )
            except (TypeError, ValueError, OverflowError, pa.ArrowInvalid):
                return None

        # (columns of one length: any value again changes no result)
        most = max(map(len, surrogate.values()), default=0)
        for column, found_values in surrogate.items():
            places = np.minimum(np.arange(most), len(found_values) - 1)
            surrogate[column] = found_values.take(pa.array(places))

        context.number_rows()
        out: ArrayDict = {}
        if wanted:
            # the row groups' extremes stand in for the column: the ordinary
            # kernels reduce them, so the result has the ordinary type
            arrays = scanned_arrays(
                pa.table(surrogate), self.scan.dtype_backend, 0, schema=self.scan.schema
            )
            out = self.aggregate._execute_global_aggregation(arrays, list(wanted))
        for name, column, func in self.specs:
            if func == "count":
                out[name] = np.array([present[column]], dtype=np.int64)
        return {name: out[name] for name, _, _ in self.specs}

    def __repr__(self) -> str:
        aggs = ", ".join(f"{func}({column})" for _, column, func in self.specs)
        return f"PhysicalFooterAggregate({aggs}; else {type(self.aggregate).__name__})"
