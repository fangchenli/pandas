"""
Filters joined by AND and OR, tested where the columns lie.

``(price >= 100 & price <= 150) | (price >= 50 & price <= 100) | ...`` evaluated
one comparison at a time writes a column of booleans for each. ``filter_mask`` runs the
whole filter over a few thousand rows at a time (``_libs/lazy_filter.pyx``): numbers
and dates are read in place, Arrow's pieces too, a test of a text column looks up the
result of its code, and any other test is evaluated once for the whole column.

A missing result keeps no row, so it can count as False from the start: an AND or an
OR of tests has the same true rows either way. (NOT has not, and is left to the
evaluator as one test.)
"""

from __future__ import annotations

import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import numpy as np
import pyarrow as pa

from pandas._libs.lazy_filter import (
    AND,
    OR,
    ColumnTest,
    run_tests,
)

from pandas.lazy.backends.array_eval import (
    _CHUNKED_PREDICATE_MIN_ROWS,
    ArrayEvaluator,
)
from pandas.lazy.backends.arrow.codes import (
    coded_test_column,
    selection_table,
)
from pandas.lazy.backends.convert import (
    arrow_values,
    selection_mask,
    valid_bits,
)
from pandas.lazy.expr_props import split_operands
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.physical.range_mask import (
    datetime_value,
    is_number,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema

_COMPARISONS = ("equal", "greater", "greater_equal", "less", "less_equal")
# From this many rows times tests on, several threads.
_PARALLEL_MIN_TESTS = 1_000_000
# An ``isin`` of more values is left to the evaluator.
_MOST_VALUES = 8
# The results of tests on codes.
_YES = np.arange(256, dtype=np.uint8) != 0


class _Column(NamedTuple):
    """A column of numbers, as the pieces it lies in."""

    dtype: np.dtype
    unit: str | None  # of points in time, "D" for dates
    pieces: list[tuple[np.ndarray, np.ndarray | None, int]]  # see ``ColumnTest``


def _column(arr: object, n_rows: int) -> _Column | None:
    """None for a column that is not of numbers, dates or times without a zone."""
    unit = None
    if isinstance(arr, np.ndarray):
        if (
            arr.shape != (n_rows,)
            or arr.dtype not in (np.int64, np.int32, np.float64)
            or not arr.flags.c_contiguous
        ):
            return None
        return _Column(arr.dtype, None, [(arr, None, 0)])
    if not isinstance(arr, (pa.Array, pa.ChunkedArray)) or len(arr) != n_rows:
        return None
    kind = arr.type
    if pa.types.is_date32(kind):
        unit, stored = "D", pa.int32()
    elif pa.types.is_timestamp(kind) and kind.tz is None:
        unit, stored = kind.unit, pa.int64()
    elif kind in (pa.int64(), pa.int32(), pa.float64()):
        stored = kind
    else:
        return None
    pieces = [
        (arrow_values(chunk.view(stored)), *valid_bits(chunk))
        for chunk in (arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr])
        if len(chunk)
    ]
    return _Column(np.dtype(stored.to_pandas_dtype()), unit, pieces)


def _stored(value: Any, column: _Column) -> int | float | None:
    """A literal as the column stores it; None when it is not exactly that."""
    if column.unit == "D":
        if type(value) is not datetime.date:
            return None
        return (value - datetime.date(1970, 1, 1)).days
    if column.unit is not None:
        return datetime_value(value, column.unit)
    if not is_number(value):
        return None
    if column.dtype == np.float64:
        return float(value) if float(value) == value else None
    if not isinstance(value, (int, np.integer)):
        return None
    limits = np.iinfo(column.dtype)
    return int(value) if limits.min <= value <= limits.max else None


class _Filter:
    """The tests of one filter over ``n`` rows, and the steps that join them."""

    def __init__(self, arrays: ArrayDict, evaluator: ArrayEvaluator, n: int) -> None:
        self.arrays = arrays
        self.evaluator = evaluator
        self.n = n
        self.columns: dict[str, _Column | None] = {}
        self.tests: list[ColumnTest | IRNode] = []  # a node: for the evaluator
        self.steps: list[int] = []

    def add(self, node: IRNode) -> None:
        """The steps that test ``node``."""
        for function, joined in (("and_", AND), ("or_", OR)):
            parts = split_operands(node, function)
            if len(parts) > 1 and self.of_codes(node) is None:
                for i, part in enumerate(parts):
                    self.add(part)
                    if i:
                        self.steps.append(joined)
                return
        tests: Sequence[ColumnTest | IRNode] | None = self.in_place(node)
        for i, test in enumerate([node] if tests is None else tests):
            self.steps.append(len(self.tests))
            self.tests.append(test)
            if i:
                self.steps.append(OR)

    def in_place(self, node: IRNode) -> list[ColumnTest] | None:
        """Tests one of which passes where ``node`` does; None for a node that must be
        evaluated."""
        coded = self.of_codes(node)
        if coded is not None:
            return [coded]
        if not (isinstance(node, Call) and isinstance(node.args[0], FieldRef)):
            return None
        name = node.args[0].name
        values: Sequence[object] = ()
        if node.function in _COMPARISONS and not node.kwargs:
            other = node.args[1]
            values = [other.value] if isinstance(other, Literal) else ()
            comparison = node.function
        elif node.function == "isin" and set(node.kwargs) == {"values"}:
            given = node.kwargs["values"]
            values = given if isinstance(given, (list, tuple)) else ()
            comparison = "equal"
        else:
            return None
        if not 0 < len(values) <= _MOST_VALUES:
            return None
        if name not in self.columns:
            self.columns[name] = _column(self.arrays.get(name), self.n)
        column = self.columns[name]
        if column is None:
            return None
        tests = []
        for value in values:
            stored = _stored(value, column)
            if stored is None:
                return None
            tests.append(ColumnTest(column.pieces, comparison, stored))
        return tests

    def of_codes(self, node: IRNode) -> ColumnTest | None:
        """A test of a text column that has codes."""
        coded = self.evaluator._coded_test(node)
        table = None if coded is None else selection_table(coded[1], coded[0])
        if coded is None or table is None or len(coded[0].codes) != self.n:
            return None
        codes = np.ascontiguousarray(coded[0].codes)
        return ColumnTest([(codes, None, 0)], "in", table.view(np.uint8))


def _is_boolean(result: object) -> bool:
    if isinstance(result, (pa.Array, pa.ChunkedArray, pa.Scalar)):
        return pa.types.is_boolean(result.type)
    if isinstance(result, np.ndarray):
        return result.dtype == bool
    return isinstance(result, (bool, np.bool_))


def filter_mask(
    arrays: ArrayDict, node: IRNode, schema: Schema | None, n: int
) -> np.ndarray:
    """The rows (of ``n``) that a filter keeps, a missing result keeping none."""
    evaluator = ArrayEvaluator(arrays, schema=schema)
    found = _Filter(arrays, evaluator, n)
    # (NumPy columns alone have a compiled pass of their own, for times too)
    if n < _CHUNKED_PREDICATE_MIN_ROWS or evaluator._predicate_tree(node) is None:
        found.add(node)
    tests: list[ColumnTest] = []
    if not any(isinstance(test, ColumnTest) for test in found.tests):
        return selection_mask(evaluator.evaluate(node), n)
    # (a test of a text column was counted above, see ``column_codes``)
    without_codes = ArrayEvaluator(arrays, schema=schema)
    without_codes._no_codes = True
    for test in found.tests:
        if not isinstance(test, ColumnTest):
            of_text = coded_test_column(test) is not None
            result = (without_codes if of_text else evaluator).evaluate(test)
            if not _is_boolean(result):  # (``~number & test`` joins their bits)
                return selection_mask(evaluator.evaluate(node), n)
            mask = selection_mask(result, n)
            passes = np.ascontiguousarray(mask).view(np.uint8)
            test = ColumnTest([(passes, None, 0)], "in", _YES.view(np.uint8))
        tests.append(test)
    out = np.empty(n, dtype=np.uint8)
    pool = elementwise_pool()
    step = max(n, 1)
    if n * len(tests) >= _PARALLEL_MIN_TESTS and not on_elementwise_thread():
        step = -(-n // pool._max_workers)

    def run(start: int) -> None:
        run_tests(tests, found.steps, start, min(start + step, n), out)

    list((map if step >= n else pool.map)(run, range(0, n, step)))
    return out.view(bool)
