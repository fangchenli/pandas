"""
What a join plans with of a table read from CSV files (physical/join/memory.py).

A Parquet scan answers from its footers, and has the filter in it. A CSV file is judged
by its first block, and the operators that work row by row, a filter among them, are
above its scan. So sizes and rows are estimates here, and the range of a key is not
known.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.physical.base import ExecutionContext
from pandas.lazy.physical.by_row import (
    filters,
    works_by_row,
)
from pandas.lazy.physical.range_parts import evenly
from pandas.lazy.physical.scan.arrays import through_operators
from pandas.lazy.physical.scan.csv import PhysicalCSVScan

if TYPE_CHECKING:
    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.physical.range_parts import KeySample
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

# The values taken from one place of a file for a sample
_PLACE_ROWS = 1 << 12
# The bytes of a computed text, and those of an object with its pointer
_TEXT_BYTES = 32
_OBJECT_BYTES = 56


@dataclass(frozen=True)
class CSVTable:
    """The rows of ``scan`` after ``operators``, which work row by row.

    Parameters
    ----------
    scan : PhysicalCSVScan
    operators : tuple of PhysicalPlan
        From the scan up.
    schema : Schema
    """

    scan: PhysicalCSVScan
    operators: tuple[PhysicalPlan, ...]
    schema: Schema
    limit: None = None

    @classmethod
    def of(cls, plan: PhysicalPlan) -> CSVTable | None:
        """``plan`` as such a table; None when it is another one, or Arrow has to read
        the files."""
        schema = plan.output_schema
        operators: list[PhysicalPlan] = []
        while works_by_row(plan):
            operators.append(plan)
            plan = plan.children()[0]
        if not isinstance(plan, PhysicalCSVScan) or not plan.in_batches():
            return None
        return cls(plan, tuple(reversed(operators)), schema)

    @property
    def path(self) -> str:
        return self.scan.path

    def file_rows(self) -> int:
        """The rows before any filter."""
        return self.scan.file_rows()

    def row_count(self) -> int | None:
        """The rows of the table; None when a filter makes that unknown."""
        return None if any(map(filters, self.operators)) else self.file_rows()

    def decoded_size(self) -> int:
        """The bytes of the columns that are read, before any filter."""
        return self.scan.decoded_size()

    def held_size(self, n_rows: int) -> int:
        """The bytes that ``n_rows`` rows take in memory."""
        return int(self._width() * n_rows)

    def _width(self) -> float:
        read = self.scan.widths()[1]
        return sum(
            _width(dt, read.get(name)) for name, dt in self.schema.fields.items()
        )

    def key_range(self, column: str) -> tuple[int, int] | None:
        """The smallest and largest value: not known."""
        return None

    def sample(self, column: str) -> list[KeySample]:
        """Values of ``column`` from places spread over the files, with the bytes of
        rows that each value stands for."""
        context = ExecutionContext()
        columns = self.scan.sampled(
            lambda arrays: evenly(
                through_operators(self.operators, arrays, context)[column], _PLACE_ROWS
            )
        )
        size = self.held_size(self.file_rows())
        n_values = max(sum(map(len, columns)), 1)
        return [(values, size / n_values) for values in columns]


def _width(dtype: LazyDtype, read: float | None) -> float:
    """The bytes of a value of ``dtype``; ``read`` are those of a column of its name in
    the file."""
    if dtype.arrow_type is not None:
        if pa.types.is_primitive(dtype.arrow_type):
            return max(dtype.arrow_type.bit_width / 8, 1)
        return _TEXT_BYTES if read is None else read
    numpy_dtype = dtype.numpy_dtype
    if numpy_dtype is None or numpy_dtype == np.dtype(object):
        # (bools beside missing values: read as bits, True and False are shared)
        return 8 if read is not None and read < 1 else _OBJECT_BYTES
    return numpy_dtype.itemsize
