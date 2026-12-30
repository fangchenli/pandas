"""A table's own filters as kernels that narrow a selection of rows."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa

from pandas._libs import lazy_morsel as lm

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.codes import (
    coded_test_column,
    column_codes,
    selection_table,
)
from pandas.lazy.backends.arrow.conditions import (
    columns_in_place,
    floats_with_gaps,
)
from pandas.lazy.backends.arrow.views import (
    InPlace,
    viewed_dtype,
)
from pandas.lazy.backends.convert import (
    arrow_values,
    selection_to_numpy,
    valid_bits,
)
from pandas.lazy.backends.ledger import counted_in_numpy
from pandas.lazy.backends.types import is_arrow
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.optimize.utils import collect_columns
from pandas.lazy.physical.range_mask import (
    as_range,
    datetime_value,
    int_bounds,
    is_number,
    literal_bound,
    pair_ranges,
    range_spec,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        ArrayDict,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema

    # A test that no kernel runs: "expr", the condition, its columns, their types
    ExprTest = tuple[str, IRNode, ArrayDict, Schema | None]


_I64_MIN = -(2**63)


_I64_MAX = 2**63 - 1


def _bound_test(source: ArrayDict, part: IRNode) -> tuple[Any, ...] | None:
    """A one-sided comparison of a NumPy int64 / datetime64 / float64
    column with a literal, as a range test."""

    bound = literal_bound(part)
    if bound is None:
        return None
    name, is_lower, strict, value = bound
    arr = source.get(name)
    if not (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.flags.c_contiguous):
        return None
    if arr.dtype == np.int64 or arr.dtype.kind == "M":
        if arr.dtype.kind == "M":
            value = datetime_value(value, np.datetime_data(arr.dtype)[0])
            if value is None:
                return None
            vals = arr.view(np.int64)
            floor = _I64_MIN + 1  # NaT never passes
        else:
            vals = arr
            floor = _I64_MIN
        if is_lower:
            bounds = int_bounds((value, strict), (_I64_MAX, False))
        else:
            bounds = int_bounds((floor, False), (value, strict))
        if bounds is None:
            return None
        lo, hi = max(bounds[0], floor), bounds[1]
        if lo > hi:
            return ("empty",)
        return ("i8", vals, lo, hi)
    if arr.dtype == np.float64:
        if not is_number(value):
            return None
        as_float = float(value)
        if as_float != value:  # inexact int -> float, or NaN
            return None
        if is_lower:
            return ("f8", arr, as_float, np.inf, strict, False)
        return ("f8", arr, -np.inf, as_float, False, strict)
    return None


def _present_test(source: ArrayDict, part: IRNode) -> tuple[object, ...] | None:
    """``is_not_null`` of a NumPy column of numbers or times, as a range test."""
    if not (
        isinstance(part, Call)
        and part.function == "is_not_null"
        and isinstance(part.args[0], FieldRef)
    ):
        return None
    arr = source.get(part.args[0].name)
    if not (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.flags.c_contiguous):
        return None
    if arr.dtype == np.float64:
        return ("f8", arr, -np.inf, np.inf, False, False)
    if arr.dtype.kind in "mM":
        return ("i8", arr.view(np.int64), _I64_MIN + 1, _I64_MAX)
    return None


def _stored_test(source: ArrayDict, part: IRNode) -> tuple[object, ...] | None:
    """A range test, ``is_null`` or ``is_not_null`` of an Arrow column in several pieces
    or with missing values, whose numbers and bits the kernel reads where they lie."""
    name = _tested_column(part)
    arr = None if name is None else source.get(name)
    if name is None or not is_arrow(arr):
        return None
    dtype = viewed_dtype(arr.type)
    if dtype is None or not (dtype.kind == "M" or dtype.name in _STORED):
        return None
    floats = dtype.kind == "f"
    function = part.function if isinstance(part, Call) else ""
    spec: tuple[Any, ...] | None
    if function in ("is_null", "is_not_null"):
        if floats:  # (NaN is there, and has rules of its own)
            return None
        spec = ("i8", None, _I64_MIN, _I64_MAX)
    else:
        # (the bounds as they are for a column of that type)
        like = {name: np.empty(0, np.int64 if dtype == np.int32 else dtype)}
        spec = range_spec(like, part) or _bound_test(like, part)
        if spec is None:
            return None
        if spec[0] == "empty":
            return ("empty",)
    held = pa.int64() if dtype.kind == "M" else arr.type
    pieces = [
        (
            counted_in_numpy(arrow_values(chunk.view(held)), "values", copied=False),
            *valid_bits(chunk),
        )
        for chunk in (arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr])
    ]
    least, most, *strict = spec[2:]
    above, below = strict or (False, False)
    absent = function == "is_null"
    return "stored", lm.StoredRange(pieces, least, most, above, below, absent)


# Types of values that ``StoredRange`` reads (times as int64)
_STORED = ("int64", "int32", "float64")


def _tested_column(part: IRNode) -> str | None:
    """The column of a range, of one of its bounds, or of a test for missing values."""
    found = as_range(part) or literal_bound(part)
    if found is not None:
        return found[0]
    if (
        isinstance(part, Call)
        and part.function in ("is_null", "is_not_null")
        and isinstance(part.args[0], FieldRef)
    ):
        return part.args[0].name
    return None


_RANK = {"empty": 0, "i8": 1, "f8": 1, "stored": 1, "code": 2, "expr": 3}


def compile_tests(
    source: ArrayDict, irs: list[IRNode], schema: Schema | None
) -> list[Any] | None:
    """The filters ``irs`` (all must hold) as tests a morsel can run on its
    selection, cheapest first; None when some conjunct needs whole columns
    (a non-row-wise expression, a string column without codes)."""

    parts = pair_ranges([c for ir in irs for c in split_conjuncts(ir)])
    tests: list[Any] = []
    seen = InPlace(source)
    for part in parts:
        spec = range_spec(seen, part)
        if spec is not None:
            tests.append(("empty",) if spec[0] == "empty" else spec)
            continue
        spec = _bound_test(seen, part) or _present_test(seen, part)
        spec = spec or _stored_test(source, part)
        if spec is not None:
            tests.append(spec)
            continue
        name = coded_test_column(part)
        if name is not None and column_codes(source.get(name)) is not None:
            got = ArrayEvaluator(source, schema=schema)._coded_test(part)
            if got is None:
                return None
            table = selection_table(got[1], got[0])
            if table is None:
                return None
            tests.append(
                ("code", got[0].codes, np.ascontiguousarray(table).view(np.uint8))
            )
            continue
        if not is_row_wise(part):
            return None
        names: set[str] = set()
        collect_columns(part, names)
        read = {name: source.get(name) for name in names}
        found = columns_in_place(part, read) or floats_with_gaps(part, read)
        if not names or found is None:
            return None
        columns, viewed = found
        tests.append(("expr", part, columns, None if viewed else schema))
    tests.sort(key=lambda t: _RANK[t[0]])
    return tests


def run_test(
    test: tuple[Any, ...], sel: np.ndarray | None, lo: int, n: int, out: np.ndarray
) -> int:
    """Apply one test to the live rows; the survivors go to ``out``."""
    kind = test[0]
    if kind == "i8":
        return lm.range_sel_i8(test[1], sel, lo, n, test[2], test[3], out)
    if kind == "f8":
        a, b, a_strict, b_strict = test[2:]
        return lm.range_sel_f8(test[1], sel, lo, n, a, b, a_strict, b_strict, out)
    if kind == "stored":
        return test[1].keep(sel, lo, n, out)
    if kind == "code":
        return lm.code_sel(test[1], test[2], sel, lo, n, out)
    if kind == "empty":
        return 0

    mask = np.ascontiguousarray(expr_mask(test, sel, lo, n), dtype=bool)
    return lm.mask_sel(mask.view(np.uint8), sel, lo, n, out)


def expr_mask(test: ExprTest, sel: np.ndarray | None, lo: int, n: int) -> np.ndarray:
    """Which of the live rows pass a test that no kernel runs."""
    _, ir, columns, schema = test
    if sel is None:
        local = {c: a[lo : lo + n] for c, a in columns.items()}
    else:
        local = {c: a.take(sel[:n]) for c, a in columns.items()}
    return selection_to_numpy(ArrayEvaluator(local, schema=schema).evaluate(ir))
