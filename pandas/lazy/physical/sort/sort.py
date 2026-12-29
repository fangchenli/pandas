"""The operator of a sort."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.spill import ExternalSorter
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.base import (
    ExecutionContext,
    PhysicalUnary,
    StreamedBatches,
    concat_batches,
)
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.sort.order import (
    row_order,
    sort_keys,
)
from pandas.lazy.physical.sort.stream import sorted_stream
from pandas.lazy.physical.sort.ties import (
    check_tied,
    checks_ties,
    tied_rows,
)
from pandas.lazy.physical.text_codes import TextCodes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.physical.distinct.distinct import PhysicalDistinct
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.physical.sort.top_k import PhysicalTopK
    from pandas.lazy.types import Schema


def sorts_in_parts(node: PhysicalSort | PhysicalTopK) -> bool:
    """Whether parts of the input of ``node`` can be sorted alone. A key that
    is not row-wise (``x - x.mean()``, a running sum) has another value in a
    part, and the order of a categorical is that of its categories, which are
    known once every batch is read."""
    schema = node.input.output_schema
    kinds = [
        schema[name]
        for expr in node.by
        for name in get_referenced_columns(expr)
        if name in schema
    ]
    return all(is_row_wise(expr._ir) for expr in node.by) and not any(
        kind.categorical is not None
        or (kind.arrow_type is not None and pa.types.is_dictionary(kind.arrow_type))
        for kind in kinds
    )


@dataclass
class PhysicalSort(PhysicalUnary):
    """The rows in the order of ``by``: a stable sort, missing values last.

    Batches of a file (``StreamedBatches``) are sorted within the memory budget
    (sort/stream.py); under a ``SpillConfig`` runs of a set size are sorted, written to
    disk and merged."""

    is_pipeline_breaker: ClassVar[bool] = True

    by: tuple[Expr, ...]
    descending: tuple[bool, ...]
    schema: Schema
    algorithm: Literal["quicksort", "mergesort", "heapsort", "stable"] = "quicksort"
    # Whether rows that tie may come in any order (``Sort.any_ties``)
    any_ties: bool = False
    # Set by the decision layer when the order of the input was not kept
    # (engine/decisions.py): raise ``TiesSeen`` if two rows tie
    check_ties: bool = False
    # Group-bys and joins below that may drop their order (set by the
    # decision layer): ties are checked as with ``check_ties`` if one did
    # (``order_dropped``).
    tie_sources: tuple[
        PhysicalHashAggregate | PhysicalHashJoin | PhysicalDistinct, ...
    ] = dataclasses.field(default=(), compare=False)
    # Whether its batches may hold Arrow dictionaries for the text columns
    # that it was given as codes (set by the pipeline engine)
    codes_out: bool = dataclasses.field(default=False, compare=False)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if isinstance(self.input, StreamedBatches):
            out = concat_batches(list(self.execute_batches(context)), self.schema)
        else:
            out = self._execute(context)
        if checks_ties(self):
            check_tied(out, tied_rows(out, self.by, self.schema))
        return out

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The sorted rows in batches: a file scan's batches (a
        ``StreamedBatches`` input) are sorted in runs that spill past the
        budget and merged as a stream (physical/sort/stream.py)."""
        budget = context.memory_budget
        if not isinstance(self.input, StreamedBatches) or budget is None:
            yield self.execute(context)
            return
        batches = self.input.execute_batches(context)
        schema = self.input.output_schema
        read: set[str] = set().union(*map(get_referenced_columns, self.by))
        # (a constant key reads none, but takes its length from one)
        keys = sorted(read) or schema.names[:1]
        lead = (lambda arrays: self._keys(arrays, 1)[0], self.descending[0])
        coded = dict(self.input.coded or {})
        for name, dtype in schema.fields.items():
            if dtype.arrow_type is not None and pa.types.is_dictionary(
                dtype.arrow_type
            ):
                coded[name] = dtype.arrow_type
        codes = TextCodes(coded) if coded else None
        parts = sorted_stream(
            batches if codes is None else map(codes.encode, batches),
            self._order,
            budget,
            schema,
            keys,
            lead,
        )
        for part in parts:
            yield part if codes is None else codes.decode(part, self.codes_out)

    def _execute(self, context: ExecutionContext) -> ArrayDict:
        irs = [unaliased(expr._ir) for expr in self.by]
        names = [ir.name for ir in irs if isinstance(ir, FieldRef)]
        if (
            context.spill_enabled
            and context.spill_manager is not None
            and context._spill_config is not None
            and len(names) == len(irs)
        ):
            sorter = ExternalSorter(
                spill_manager=context.spill_manager,
                name="sort",
                run_size_mb=context._spill_config.operator_budget_mb,
                descending=tuple(self.descending),
                order=row_order,
            )
            for batch in self.input.execute_batches(context):
                sorter.add_batch(batch, sort_keys=names)
            return sorter.finish(sort_keys=names)
        arrays = self.input.execute(context)
        return take_all_columns(arrays, self._order(arrays))

    def _order(self, arrays: ArrayDict) -> np.ndarray:
        """The rows of ``arrays`` in the order of the sort."""
        keys = sort_keys(arrays, self.by, self.input.output_schema, ranks=True)
        return np.asarray(row_order(keys, self.descending))

    def _keys(self, arrays: ArrayDict, n: int) -> list[ArrayLike]:
        """The first ``n`` keys of the rows of ``arrays``."""
        return sort_keys(arrays, self.by[:n], self.input.output_schema)
