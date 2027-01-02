"""
Array-based expression evaluation for lazy pandas.

This module provides the ArrayEvaluator class that executes IR nodes
directly on arrays (Arrow or NumPy) using the kernel dispatch system.

Unlike the DataFrame-based Evaluator, this evaluator:
- Works directly on ArrayDict (dict of arrays)
- Dispatches to registered kernels (Arrow or NumPy)
- Avoids pandas overhead for supported operations
- Uses NumExpr expression fusion for large NumPy arrays
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from datetime import datetime
from itertools import chain
import operator
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    get_kernel,
)
from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.arrow.codes import (
    coded_test_column,
    column_codes,
    spread,
)
from pandas.lazy.backends.arrow.core import (
    arrow_nan_to_null,
    parallel_elementwise,
)
from pandas.lazy.backends.arrow.decimals import decimals_as_floats
from pandas.lazy.backends.arrow.gaps import (
    if_else,
    value_where,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    arrow_times,
    broadcast_scalar,
    extract_array,
    frame_of_arrays,
    is_arrow_backed,
    is_zoned_timestamp,
    record_fallback,
    selection_to_arrow,
    selection_to_numpy,
    series_of_array,
)
from pandas.lazy.backends.domain import outside_kernel_domain
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.numpy.core import UFUNCS
from pandas.lazy.backends.numpy.slices import (
    any_row,
    by_slices,
    where,
)
from pandas.lazy.backends.router import (
    decide_expr_backend,
)
from pandas.lazy.backends.text_reading import (
    dates,
    numbers,
)
from pandas.lazy.backends.times import held_by
from pandas.lazy.backends.types import (
    is_arrow,
    is_text_type,
    n_rows,
)
from pandas.lazy.equivalents import (
    filled_in_common_type,
    shifted_in_groups,
)
from pandas.lazy.eval import (
    Evaluator,
    reads_a_column,
)
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal as LiteralNode,
    unaliased,
)
from pandas.lazy.threads import (
    elementwise_pool,
    in_parts,
    on_elementwise_thread,
    on_engine_thread,
    threads_for,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.types import (
    LazyDtype,
    Schema,
    arrow_type_of_times,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )
    from datetime import tzinfo

    from pandas._typing import Dtype

    from pandas import Timestamp
    from pandas.lazy.backends.arrow.codes import CodedColumn
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.ir import IRNode


# Minimum elements for NumExpr to be beneficial
_NUMEXPR_MIN_ELEMENTS = 100_000
# NumPy ufuncs release the GIL: at this size a pooled elementwise call is
# split across threads (column-at-a-time pipelines otherwise run it on one).
_PARALLEL_UFUNC_MIN_ROWS = 1_000_000
# From this many rows a result is written into an array that is not read again (to find
# out that it is no column takes longer than a new short array).
_REUSED_ARRAY_MIN_ROWS = 4096
# A filter that ands / ors comparisons of plain NumPy columns with literals
# runs slice by slice, every test of a slice while it is in cache, the
# slices side by side (``_chunked_predicate``): from this many rows.
_CHUNKED_PREDICATE_MIN_ROWS = 1_000_000
_PREDICATE_CHUNK_ROWS = 262_144
_COMPILED_PREDICATE_CHUNK_ROWS = 32_768
# An ``isin`` of at most this many values joins a sliced predicate as ORed
# equality tests.
_PREDICATE_ISIN_MAX = 8
_PREDICATE_COMPARISONS: dict[str, np.ufunc] = {
    "equal": np.equal,
    "not_equal": np.not_equal,
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
}
# a predicate as a tree: ("cmp", ufunc, left, right) with each side a NumPy
# column or a scalar; ("and_" | "or_", left, right); ("invert", operand)
PredicateTree = tuple[object, ...]


def _Timestamp() -> type[Timestamp]:
    from pandas import Timestamp

    return Timestamp


def _parallel_ufunc(
    ufunc: Callable[..., Any], args: list[Any], out: np.ndarray
) -> np.ndarray:
    """``ufunc(*args, out=out)``, a long column on several threads."""

    def run(lo: int, hi: int) -> None:
        # division by zero and overflow give no warning, as in pandas
        with np.errstate(all="ignore"):
            ufunc(
                *(a[lo:hi] if isinstance(a, np.ndarray) else a for a in args),
                out=out[lo:hi],
            )

    in_parts(len(out), run, _PARALLEL_UFUNC_MIN_ROWS)
    return out


def _comparable(left: object, right: object) -> tuple[object, object] | None:
    """The two sides of a comparison as NumPy would take them without
    surprise: columns of numbers / bools, or of datetimes of one unit, and
    literals that fit them exactly (an int in the column's range, a
    tz-naive time in the column's unit). None otherwise (the general path
    decides)."""
    arrays = [side for side in (left, right) if isinstance(side, np.ndarray)]
    if not arrays:
        return None
    kinds = {a.dtype.kind for a in arrays}
    if kinds <= set("iufb"):
        temporal = None
    elif len({a.dtype for a in arrays}) == 1 and kinds == {"M"}:
        temporal = arrays[0].dtype
    else:
        return None
    sides: list[object] = []
    for side in (left, right):
        if isinstance(side, np.ndarray):
            sides.append(side)
            continue
        if temporal is not None:
            value = held_by(side, temporal)
            if value is None:
                return None
            sides.append(value)
            continue
        if isinstance(side, bool) or not isinstance(side, (int, float)):
            return None
        if isinstance(side, int):
            for a in arrays:
                if a.dtype.kind in "iu" and not (
                    np.iinfo(a.dtype).min <= side <= np.iinfo(a.dtype).max
                ):
                    return None
                if a.dtype.kind == "b":
                    return None
        elif any(a.dtype.kind in "b" for a in arrays):
            return None
        sides.append(side)
    if len({len(a) for a in arrays}) != 1:
        return None
    return sides[0], sides[1]


def _text_offsets(values: object) -> np.ndarray | None:
    """The offsets of a ``large_string`` column in one piece with no
    missing value, as int64 (``len + 1`` of them); None otherwise."""
    if isinstance(values, pa.ChunkedArray):
        if values.num_chunks != 1:
            return None
        values = values.chunk(0)
    if (
        not isinstance(values, pa.Array)
        or not pa.types.is_large_string(values.type)
        or values.null_count
    ):
        return None
    start = values.offset
    return np.frombuffer(values.buffers()[1], dtype=np.int64)[
        start : start + len(values) + 1
    ]


def _blank_text_sides(
    func: str, left: object, right: object
) -> tuple[np.ufunc, np.ndarray, np.ndarray] | None:
    """``text == ""`` / ``text != ""`` as a comparison of the column's
    offsets with themselves shifted by one (a value is empty when its end
    is its start): an 8-byte read a row, no string kernel (ClickBench's
    ``SearchPhrase <> ''``: 3.7 -> 0.8 ms on 2M rows). None for any other
    comparison."""
    if func not in ("equal", "not_equal"):
        return None
    column, other = (left, right) if isinstance(right, str) else (right, left)
    if not isinstance(other, str) or other != "":
        return None
    offsets = _text_offsets(column)
    if offsets is None:
        return None
    ufunc = np.equal if func == "equal" else np.not_equal
    return ufunc, offsets[1:], offsets[:-1]


def _category_matches(chunk: pa.DictionaryArray, value: object) -> np.ndarray:
    """The rows of ``chunk`` whose category equals ``value`` (missing rows
    match nothing), from the raw codes."""
    hits = np.flatnonzero(
        copied_to_numpy(pc.fill_null(pc.equal(chunk.dictionary, value), False), "mask")
    )
    n = len(chunk)
    if len(hits) == 0:
        return np.zeros(n, dtype=bool)
    indices = chunk.indices
    codes = np.frombuffer(
        indices.buffers()[1],
        dtype=indices.type.to_pandas_dtype(),
        count=indices.offset + n,
    )[indices.offset :]
    if len(hits) == 1:
        found = codes == hits[0]
    else:
        table = np.zeros(len(chunk.dictionary), dtype=bool)
        table[hits] = True
        found = table.take(codes, mode="clip")
    if indices.null_count:
        # a missing row's code is whatever the producer left there
        found &= copied_to_numpy(indices.is_valid(), "mask")
    return found


_NAT_TICKS = np.iinfo(np.int64).min
# the comparisons NaT's ticks (the smallest int64) would pass on the left
_TRUE_FOR_SMALLEST = {np.less, np.less_equal, np.not_equal}


def _on_ticks(ufunc: np.ufunc, left: object, right: object) -> PredicateTree:
    """A comparison of a datetime column with a literal on the int64 ticks
    (NumPy's datetime comparison is three times slower), and with a test
    that keeps NaT out where its ticks would pass (``d <= t``); NumPy's
    own answer for NaT (False, True for ``!=``) either way."""
    column = left if isinstance(left, np.ndarray) else right
    other = right if column is left else left
    if (
        not isinstance(column, np.ndarray)
        or column.dtype.kind != "M"
        or isinstance(other, np.ndarray)
    ):
        return ("cmp", ufunc, left, right)
    ticks = column.view(np.int64)
    value = np.asarray(other).view(np.int64)[()]
    if column is left:
        leaf: PredicateTree = ("cmp", ufunc, ticks, value)
        passes = ufunc in _TRUE_FOR_SMALLEST
    else:
        leaf = ("cmp", ufunc, value, ticks)
        passes = ufunc in (np.greater, np.greater_equal, np.not_equal)
    if not passes or ufunc is np.not_equal:
        return leaf
    return ("and_", ("cmp", np.not_equal, ticks, _NAT_TICKS), leaf)


def _predicate_rows(tree: PredicateTree) -> int | None:
    """The rows of the columns a predicate tree tests."""
    if tree[0] == "cmp":
        for side in tree[2:]:
            if isinstance(side, np.ndarray):
                return len(side)
        return None
    found = {_predicate_rows(sub) for sub in tree[1:]}  # type: ignore[arg-type]
    return found.pop() if len(found) == 1 else None


# conjunction_mask's codes of a column's type and of a comparison
_CONJ_KINDS = {
    np.dtype(t): k
    for k, t in enumerate(
        (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32)
    )
}
_CONJ_KINDS[np.dtype(np.float64)] = 8
_CONJ_OPS = {np.less: 0, np.less_equal: 1, np.greater: 2, np.greater_equal: 3}
_CONJ_OPS.update({np.equal: 4, np.not_equal: 5})
# a comparison with the literal on the left, as the column's
_CONJ_FLIPPED = {0: 2, 1: 3, 2: 0, 3: 1, 4: 4, 5: 5}


@dataclass
class _Conjunction:
    """A predicate tree that is an AND of column-literal comparisons, in
    the form of ``conjunction_mask``'s arguments."""

    cols: list[np.ndarray] = field(default_factory=list)
    kinds: list[int] = field(default_factory=list)
    ops: list[int] = field(default_factory=list)
    ilits: list[int] = field(default_factory=list)
    dlits: list[float] = field(default_factory=list)
    as_double: list[int] = field(default_factory=list)

    def add(self, tree: PredicateTree) -> bool:
        """Take in ``tree``; False when some part of it does not fit."""
        if tree[0] == "and_":
            return self.add(tree[1]) and self.add(tree[2])  # type: ignore[arg-type]
        if tree[0] != "cmp":
            return False
        op = _CONJ_OPS.get(tree[1])  # type: ignore[call-overload]
        left, right = tree[2], tree[3]
        if op is None:
            return False
        if isinstance(right, np.ndarray) and not isinstance(left, np.ndarray):
            left, right, op = right, left, _CONJ_FLIPPED[op]
        if not isinstance(left, np.ndarray) or left.ndim != 1:
            return False
        dtype = left.dtype
        if dtype == np.bool_:
            left, dtype = left.view(np.uint8), np.dtype(np.uint8)
        kind = _CONJ_KINDS.get(dtype)
        if kind is None or not left.flags.c_contiguous:
            return False
        if isinstance(right, np.generic):
            right = right.item()
        if isinstance(right, bool):
            right = int(right)
        if isinstance(right, int) and dtype.kind != "f":
            if not -(2**63) <= right < 2**63:
                return False
            self.ilits.append(right)
            self.dlits.append(0.0)
            self.as_double.append(0)
        elif isinstance(right, (int, float)):
            self.ilits.append(0)
            self.dlits.append(float(right))
            self.as_double.append(1)
        else:
            return False
        self.cols.append(left)
        self.kinds.append(kind)
        self.ops.append(op)
        return True

    def mask_parts(self, out: np.ndarray, starts: range, piece: int) -> None:
        """The booleans of the rows ``lo:lo + piece`` for ``lo`` in
        ``starts``."""
        from pandas._libs.lazy_fused_agg import conjunction_mask

        conjunction_mask(
            self.cols,
            np.array(self.kinds, dtype=np.int64),
            np.array(self.ops, dtype=np.int64),
            np.array(self.ilits, dtype=np.int64),
            np.array(self.dlits, dtype=np.float64),
            np.array(self.as_double, dtype=np.uint8),
            out.view(np.uint8),
            starts.start,
            starts.stop,
            piece,
            starts.step,
        )


def _compiled_conjunction(tree: PredicateTree) -> _Conjunction | None:
    """``tree`` for ``conjunction_mask`` (comparisons of int, bool and
    float64 columns with number literals under ANDs), else None."""
    found = _Conjunction()
    return found if found.add(tree) else None


def _predicate_slice(tree: PredicateTree, lo: int, hi: int) -> np.ndarray:
    """The booleans of ``tree`` for rows ``lo..hi-1``."""
    kind = tree[0]
    if kind == "cmp":
        ufunc = tree[1]
        assert isinstance(ufunc, np.ufunc)
        return ufunc(*(s[lo:hi] if isinstance(s, np.ndarray) else s for s in tree[2:]))
    if kind == "invert":
        inner = _predicate_slice(tree[1], lo, hi)  # type: ignore[arg-type]
        return np.logical_not(inner, out=inner)
    left = _predicate_slice(tree[1], lo, hi)  # type: ignore[arg-type]
    if kind == "and_":
        if not left.any():
            return left  # nothing left for the other side to drop
        return np.logical_and(left, _predicate_slice(tree[2], lo, hi), out=left)  # type: ignore[arg-type]
    if left.all():
        return left
    return np.logical_or(left, _predicate_slice(tree[2], lo, hi), out=left)  # type: ignore[arg-type]


def _condition_to_bool_array(condition: ArrayLike) -> np.ndarray:
    """Coerce a when()/case condition to a null-free NumPy bool array.

    Nulls (Arrow null, pandas NA, or ``None`` in an object array) become
    ``False`` so the row falls through to the otherwise branch, matching
    pandas semantics and avoiding ``bool(NA)`` errors in ``np.where``.
    """
    if is_arrow(condition):
        # A condition is a selection vector, not a column: applying it to
        # NumPy values reformats the mask only (nulls -> False).
        condition = selection_to_numpy(condition)
    elif hasattr(condition, "fillna"):  # pandas Series / masked ExtensionArray
        condition = condition.fillna(False)
        condition = (
            condition.to_numpy() if hasattr(condition, "to_numpy") else condition
        )
    condition = np.asarray(condition)
    if condition.dtype == object:
        import pandas as pd

        condition = (
            pd.array(condition, dtype="boolean").fillna(False).to_numpy(dtype=bool)
        )
    return condition.astype(bool, copy=False)


def _coerce_temporal_scalar(arg: Any) -> Any:
    """Coerce a pandas Timestamp/Timedelta scalar to its NumPy equivalent.

    ``np.greater_equal(datetime64_array, pd.Timestamp)`` (and the other
    comparisons) fall to a ~1000x-slower element-wise object path, whereas the
    same against a ``np.datetime64``/``np.timedelta64`` is vectorized. The
    duck-typed ``getattr`` checks are cheap and avoid importing pandas on the
    hot path (a non-temporal scalar returns immediately).
    """
    # A PyArrow scalar (e.g. a scalar aggregate result) is not a NumPy operand;
    # unwrap it to its Python value so the NumPy kernels can use it (otherwise
    # np.multiply(Int64Scalar, DoubleScalar) etc. raise TypeError).
    if isinstance(arg, pa.Scalar):
        arg = arg.as_py()
    to_dt64 = getattr(arg, "to_datetime64", None)
    if to_dt64 is not None:
        return to_dt64()
    to_td64 = getattr(arg, "to_timedelta64", None)
    if to_td64 is not None:
        return to_td64()
    return arg


def _in_a_zone(value: object) -> bool:
    """Whether ``value`` is one time in a zone."""
    return isinstance(value, datetime) and value.tzinfo is not None


def _times_without_zone(values: object) -> bool:
    if isinstance(values, np.ndarray):
        return values.dtype.kind == "M"
    return (
        isinstance(values, (pa.Array, pa.ChunkedArray))
        and pa.types.is_timestamp(values.type)
        and values.type.tz is None
    )


_MASK_COMBINATORS = frozenset({"and_", "or_", "xor"})
_ARITHMETIC = frozenset(
    {"add", "subtract", "multiply", "divide", "floor_divide", "modulo", "power"}
)


def _arrow_bool_scalars(args: list[Any]) -> list[Any]:
    """Box a Python bool operand as the numeric Arrow operand's type.

    Arrow has no ``add(int16, bool)`` kernel; eager pandas boxes the scalar
    to the array's type (``int16[pyarrow] + True`` is int16).
    """
    numeric = next(
        (
            a.type
            for a in args
            if is_arrow(a)
            and (pa.types.is_integer(a.type) or pa.types.is_floating(a.type))
        ),
        None,
    )
    if numeric is None:
        return args
    return [
        pa.scalar(int(a), type=numeric) if isinstance(a, (bool, np.bool_)) else a
        for a in args
    ]


# Comparisons and string predicates: their result's missing-value semantics
# follow the operands' dtype, which the Arrow storage alone does not tell.
_TWO_VALUED_FUNCS = frozenset(
    {
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "str_contains",
        "str_startswith",
        "str_endswith",
    }
)


_MASKED_ARITHMETIC = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "floor_divide": operator.floordiv,
    "modulo": operator.mod,
    "power": operator.pow,
}


def _in_column_type(value: Any, t: pa.DataType) -> pa.Scalar | None:
    """A Python number in the type ``t`` of the nullable column beside it, as NumPy
    takes it; None when it is no such number."""
    if type(value) is int and pa.types.is_integer(t):
        kind = np.dtype(t.to_pandas_dtype())
        return pa.scalar(int(np.array(value, dtype=kind)), t)
    if type(value) in (int, float) and pa.types.is_floating(t):
        return pa.scalar(float(value), t)
    return None


def _to_plain_integers(arr: PyArrowArray, to: pa.DataType) -> PyArrowArray:
    """An Arrow column cast to a NumPy integer type as NumPy does it: without the
    fractions, and wrapped around. (A float that no such integer is near raises.)"""
    if pa.types.is_floating(arr.type):
        arr = pc.trunc(arr)
    elif pa.types.is_integer(arr.type):
        return pc.cast(
            arr, options=pc.CastOptions(target_type=to, allow_int_overflow=True)
        )
    return arr.cast(to)


def _is_number(arg: object) -> bool:
    """Whether an operand is an Arrow column of numbers or bools, or a number."""
    if isinstance(arg, pa.Scalar) or is_arrow(arg):
        t = arg.type
        return bool(
            pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)
        )
    return isinstance(arg, (int, float, np.number)) and not isinstance(
        arg, np.timedelta64
    )


def _beside_single_precision(args: list[object]) -> list[object]:
    """The operands of a comparison, a Python float in single precision beside a
    ``Float32`` column, as NumPy compares them."""
    if not any(is_arrow(arg) and pa.types.is_float32(arg.type) for arg in args):
        return args
    return [pa.scalar(a, pa.float32()) if type(a) is float else a for a in args]


def _masked_operands(func: str, args: list[object]) -> list[object] | None:
    """The operands of an arithmetic call on nullable columns for Arrow's kernel,
    where that gives what NumPy does; None elsewhere."""
    types = {arg.type for arg in args if is_arrow(arg)}
    if func not in ("add", "subtract", "multiply", "divide") or not all(
        pa.types.is_integer(t) or pa.types.is_floating(t) for t in types
    ):
        return None
    if len(types) > 1:
        # (Arrow computes a float32 beside a wider number in float32)
        return None if any(map(pa.types.is_floating, types)) else args
    (t,) = types
    if func == "divide" and pa.types.is_integer(t):
        return args
    out = [arg if is_arrow(arg) else _in_column_type(arg, t) for arg in args]
    return None if any(arg is None for arg in out) else out


def _eager_string_column(arr: PyArrowArray) -> bool:
    """An object or categorical column, whose string methods eager runs."""
    if isinstance(arr, np.ndarray):
        return arr.dtype == object
    return is_arrow(arr) and pa.types.is_dictionary(arr.type)


def _all_boolean(args: list[Any]) -> bool:
    """Whether every array argument is a boolean NumPy or Arrow array."""
    for a in args:
        if isinstance(a, np.ndarray):
            if a.dtype != np.bool_:
                return False
        elif is_arrow(a):
            if not pa.types.is_boolean(a.type):
                return False
    return True


_ZERO_DIVISION_OPS = {"floor_divide": operator.floordiv, "modulo": operator.mod}


_PANDAS_REDUCTIONS = frozenset({"any", "all", "median", "product", "quantile"})
_TEMPORAL_KERNEL_REDUCTIONS = frozenset(
    {"count", "n_unique", "first", "last", "min", "max"}
)


def _reduces_in_pandas(func: str, values: ArrayLike) -> bool:
    """Whether a whole-column aggregate is left to pandas: one of
    ``_PANDAS_REDUCTIONS``, any but ``_TEMPORAL_KERNEL_REDUCTIONS`` of a temporal
    column, or a sum, mean and the like of Python objects."""
    if func == "median" and is_arrow(values):
        # (Arrow's own is twice as fast)
        of = values.type
        return not (pa.types.is_integer(of) or pa.types.is_floating(of))
    if func in _PANDAS_REDUCTIONS:
        return True
    if func in _TEMPORAL_KERNEL_REDUCTIONS:
        return False
    if isinstance(values, np.ndarray):
        return values.dtype.kind in "mM" or (
            values.dtype == object and func in ("sum", "mean", "std", "var")
        )
    if is_arrow(values):
        return pa.types.is_temporal(values.type)
    return False


# What a kernel raises for operands or arguments outside its domain (the
# Arrow errors derive from these: ArrowInvalid is a ValueError, ArrowTypeError
# a TypeError, ArrowNotImplementedError a NotImplementedError).
_KERNEL_REFUSALS = (TypeError, ValueError, NotImplementedError, AttributeError)
# Calls evaluated by other parts of the engine, with their own fallbacks.
_NOT_RETRIED = frozenset({"window", "case_when", "row_index", "row_number"})


class _EagerError(Exception):
    """Marks an error eager pandas raised for a call: the final answer."""


_EAGER_ERROR_CLASSES: dict[type, type] = {}


def _arrow_scalar(value: object) -> pa.Scalar:
    """An Arrow scalar of ``value``, ``pd.NA`` for the extreme of no values."""
    import pandas as pd

    return pa.scalar(None if value is pd.NA else value)


def _is_one_value(arg: object) -> bool:
    """Whether ``arg`` is a literal or a whole-column aggregate, not a column."""
    if is_arrow(arg):
        return False  # (``np.ndim`` would convert the column to NumPy)
    return isinstance(arg, pa.Scalar) or np.ndim(arg) == 0  # type: ignore[arg-type]


def _type_of_mixed_numbers(
    planned: LazyDtype | None, values: list[object]
) -> pa.DataType | None:
    """The Arrow type for the branches of a ``when`` that are Arrow numbers beside NumPy
    ones or bools; None for any other branches."""
    if (
        planned is None
        or planned.numpy_dtype is None
        or planned.numpy_dtype.kind not in "iuf"
        or not any(map(is_arrow, values))
        or not all(_is_missing(value) or _is_plain(value) for value in values)
        or not any(_is_bool(v) or isinstance(v, np.ndarray) for v in values)
    ):
        return None
    return pa.from_numpy_dtype(planned.numpy_dtype)


def _is_plain(value: object) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "biuf"
    return _is_number(value)


def _is_bool(value: object) -> bool:
    if is_arrow(value) or isinstance(value, pa.Scalar):
        return bool(pa.types.is_boolean(value.type))
    return getattr(value, "dtype", type(value)) in (bool, np.dtype(bool))


def _as_numbers(value: Any, to: pa.DataType) -> Any:
    """A branch of a ``when`` as numbers of the type ``to``, True as 1."""
    if _is_missing(value):
        return value
    if isinstance(value, np.ndarray):
        value = copied_to_arrow(value, "values", from_pandas=True)
    if is_arrow(value) or isinstance(value, pa.Scalar):
        if pa.types.is_boolean(value.type):
            value = value.cast(pa.uint8())
        return value.cast(to, safe=False)
    return pa.array(np.asarray([value]).astype(to.to_pandas_dtype()))[0]


def _is_missing(value: object) -> bool:
    """Whether a branch's value is the constant None (or ``pd.NA``)."""
    import pandas as pd

    return value is None or value is pd.NA


def _beside_missing(func: str, args: list[object]) -> ArrayLike | None:
    """A column computed with the constant None or ``pd.NA``, as eager gives it:
    arithmetic is missing in an Arrow (or nullable, or text) column, and a comparison
    of a NumPy column is false. None for any other call."""
    if len(args) != 2 or not (_is_missing(args[0]) or _is_missing(args[1])):
        return None
    column = args[0] if _is_missing(args[1]) else args[1]
    if is_arrow(column) and (
        (func in _ARITHMETIC and _is_number(column))
        or (func == "add" and is_text_type(column.type))
    ):
        t = column.type
        whole = func == "divide" and not pa.types.is_floating(t)
        return pa.nulls(len(column), pa.float64() if whole else t)
    if isinstance(column, np.ndarray) and func in _PREDICATE_COMPARISONS:
        if column.dtype.kind in "biuf":
            return np.full(len(column), func == "not_equal")
    return None


def _as_planned_time(value: object, planned: pa.DataType) -> object:
    """A time, constant or Arrow column, as one of the ``planned`` type."""
    import pandas as pd

    if isinstance(value, pd.Timestamp):
        return pa.scalar(value, type=planned)
    if is_arrow(value) and pa.types.is_timestamp(value.type) and value.type != planned:
        return value.cast(planned)
    return value


def _condition_of_rows(condition: object, n: int) -> ArrayLike:
    """A condition of ``when`` for ``n`` rows, also a constant one."""
    if not _is_one_value(condition):
        return condition
    if isinstance(condition, pa.Scalar):
        condition = condition.as_py()
    return np.full(n, not _is_missing(condition) and bool(condition))


def _as_float64(value: Any) -> Any:
    in_float32 = is_arrow(value) and pa.types.is_float32(value.type)
    return value.cast(pa.float64()) if in_float32 else value


def _arrow_case_when(
    otherwise: Any, cases: list[tuple[ArrayLike, object]], n: int
) -> pa.Array | pa.ChunkedArray:
    """``when`` of Arrow columns and constants; ``cases`` from the last to the first."""
    result = otherwise if is_arrow(otherwise) else _arrow_scalar(otherwise)
    for condition, value in cases:
        # A null condition must fall through to the otherwise branch
        # (treat null as False), matching pandas when() semantics.
        condition = selection_to_arrow(condition)
        if condition.null_count:
            condition = pc.fill_null(condition, False)
        if not is_arrow(value):
            value = _arrow_scalar(value)
        elif isinstance(result, pa.Scalar) and not result.is_valid:
            chosen = value_where(condition, value)
            if chosen is not None:
                result = chosen
                continue
        result = parallel_elementwise(if_else, condition, value, result)
    return result if is_arrow(result) else pa.repeat(result, n)


def _numpy_case_when(
    otherwise: Any, cases: list[tuple[ArrayLike, object]], known: list[Any], n: int
) -> ArrayLike:
    """``when`` of NumPy columns and constants; ``cases`` from the last to the first,
    ``known`` the values that are not the constant None. Rows that take None are
    missing in the type of the others: integers and booleans become a masked column."""
    # which rows are missing: of each row, or one value for all
    missing: np.ndarray | bool | None = None
    if len(known) <= len(cases):
        missing = _is_missing(otherwise)
        if missing:
            first = next((v for v in known if isinstance(v, np.ndarray)), known[0])
            otherwise = np.zeros((), dtype=np.asarray(first).dtype)
    result = np.asarray(otherwise)
    for condition, value in cases:
        # a missing condition is False (it falls through to otherwise)
        condition = _condition_to_bool_array(condition)
        if missing is not None:
            missing = _missing_after(missing, condition, _is_missing(value))
        if _is_missing(value):
            continue
        if not isinstance(value, np.ndarray):
            # a fraction taken into an int column makes it float
            try:
                # a text value by its own width (NumPy takes a
                # Python str as weak: "positive" into <U4 is "posi")
                own: Any = (
                    np.asarray(value) if isinstance(value, (str, bytes)) else value
                )
                common = np.result_type(result, own)
            except TypeError:
                common = result.dtype
            value = np.asarray(value, dtype=common)
        result = where(condition, value, result)
    if not result.ndim:
        result = np.full(n, result)
    if missing is None:
        return result
    if isinstance(missing, bool):
        missing = np.full(n, missing)
    if result.dtype.kind in "iub":
        return copied_to_arrow(result, "result", mask=missing)
    if result.dtype.kind in "fmM":
        gap = np.nan if result.dtype.kind == "f" else "NaT"
        return where(missing, np.array(gap, dtype=result.dtype), result)
    result = result.astype(object)
    result[missing] = None
    return result


def _missing_after(
    missing: np.ndarray | bool, condition: np.ndarray, takes_none: bool
) -> np.ndarray | bool:
    """Which rows are missing once those of ``condition`` take None, or a value."""
    if isinstance(missing, bool):
        if missing == takes_none:
            return missing
        return condition if takes_none else ~condition
    before = missing

    def rows(lo: int, hi: int) -> np.ndarray:
        if takes_none:
            return before[lo:hi] | condition[lo:hi]
        return before[lo:hi] & ~condition[lo:hi]

    return by_slices(len(condition), bool, rows)


def _columns_read(node: IRNode) -> set[str] | None:
    """The names of the columns in ``node``; None if a part of it is not known."""
    if isinstance(node, FieldRef):
        return {node.name}
    names: set[str] = set()
    children = child_nodes(node)
    for child in () if children is None else children:
        below = _columns_read(child)
        if below is None:
            return None
        names |= below
    return None if children is None else names


def _decoded(arr: ArrayLike) -> ArrayLike:
    """Text held as codes into a dictionary, as text."""
    if is_arrow(arr) and pa.types.is_dictionary(arr.type):
        return arr.cast(arr.type.value_type)
    return arr


def _is_text_dtype(target: Dtype) -> bool:
    """Whether ``target`` is pandas' ``str`` or ``string`` type."""
    from pandas.core.dtypes.common import pandas_dtype

    from pandas.core.arrays.string_ import StringDtype

    try:
        return isinstance(pandas_dtype(target), StringDtype)
    except TypeError:
        return False


def _as_eager_error(err: Exception) -> Exception:
    """``err`` as an instance of a class that is both its own and
    ``_EagerError``, so callers catch it as what pandas raised and the
    engine does not ask pandas again."""
    if isinstance(err, _EagerError):
        return err
    cls = type(err)
    marked = _EAGER_ERROR_CLASSES.get(cls)
    if marked is None:
        try:
            # (pickled, from a worker, as what pandas raised)
            marked = type(
                cls.__name__,
                (cls, _EagerError),
                {"__reduce__": lambda err: (cls, err.args)},
            )
        except TypeError:
            return err
        _EAGER_ERROR_CLASSES[cls] = marked
    try:
        new = marked(*err.args)
    except Exception:  # any class's constructor: the error as it was
        return err
    return new


# Regex calls that take Python's semantics on a str / string[pyarrow]
# column (backends/arrow/regex_compat.py).
_REGEX_FUNCS = frozenset({"str_contains", "str_replace", "str_count", "str_match"})

_MISSING_IS_FALSE = frozenset(
    {
        "between",
        "str_match",
        *(
            f"str_is_{kind}"
            for kind in (
                *("alnum", "alpha", "decimal", "digit", "lower"),
                *("numeric", "space", "title", "upper"),
            )
        ),
    }
)
_WIDE_NUMBER_FUNCTIONS = frozenset(
    {"diff", "pct_change", "cum_sum", "cum_prod", "cum_min", "cum_max", "cum_mean"}
)
_FILL_FUNCTIONS = frozenset({"ffill", "bfill"})
# numbers and flags read off a time
_TIME_PARTS = frozenset(
    {
        *("dt_year", "dt_month", "dt_day", "dt_hour", "dt_minute", "dt_second"),
        *("dt_weekday", "dt_dayofyear", "dt_quarter", "dt_days_in_month"),
        *("dt_is_month_start", "dt_is_month_end"),
        *("dt_is_year_start", "dt_is_year_end"),
    }
)
_TIME_ROUNDING_FUNCTIONS = frozenset({"dt_floor", "dt_ceil", "dt_round"})
_ROUNDED_TIMES = _TIME_ROUNDING_FUNCTIONS | {
    "dt_normalize",
    "dt_truncate",
    "dt_month_end",
}
# functions of what the clock of a zone shows
_OF_LOCAL_TIMES = (
    _TIME_PARTS
    | _ROUNDED_TIMES
    | {"dt_date", "dt_time", "dt_strftime", "dt_tz_localize"}
)
# directives of strftime that ask for more than the clock
_ZONE_IN_FORMAT = re.compile(r"%[^A-Za-z%]*[zZsc+]")


def _computes_in_pandas(func: str, values: Any) -> bool:
    """Whether ``func`` over ``values`` is left to pandas: the cumulative
    and difference kernels compute on float64 / int64 only, the fill
    kernels on floats (NumPy) or any Arrow column, and the time rounding
    kernels on NumPy datetimes."""
    numpy = isinstance(values, np.ndarray)
    arrow = is_arrow(values)
    if not (numpy or arrow):
        return False
    if func in _WIDE_NUMBER_FUNCTIONS:
        if numpy:
            return values.dtype not in (np.dtype("float64"), np.dtype("int64"))
        return values.type not in (pa.float64(), pa.int64())
    if func in _FILL_FUNCTIONS:
        return numpy and values.dtype.kind != "f"
    if func == "clip":
        # NumPy's clip follows eager's result type; Arrow's widens
        return arrow and values.type not in (pa.float64(), pa.int64())
    if func in _TIME_ROUNDING_FUNCTIONS:
        return arrow or values.dtype.kind != "M"
    return False


def _clips_integers_to_fractions(values: ArrayLike, bounds: dict[str, Any]) -> bool:
    """Whether a clip has a fractional bound on an integer column."""
    if isinstance(values, np.ndarray):
        integers = values.dtype.kind in "iu"
    elif is_arrow(values):
        integers = pa.types.is_integer(values.type)
    else:
        return False
    return integers and any(
        isinstance(bound, (float, np.floating)) and not float(bound).is_integer()
        for bound in (bounds or {}).values()
    )


def _is_numpy_integer(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iub"
    return isinstance(value, (int, np.integer, np.bool_))


def _objects_as_bools(args: Sequence[object]) -> list[object]:
    """Bools that are held as objects, as tests of an object column of texts are, in the
    storage of the other operands. A missing one is false beside NumPy's."""
    if not any(isinstance(arg, np.ndarray) and arg.dtype == object for arg in args):
        return list(args)
    in_arrow = any(map(is_arrow, args))
    out: list[object] = []
    for arg in args:
        if isinstance(arg, np.ndarray) and arg.dtype == object:
            try:
                bools = copied_to_arrow(arg, "values", from_pandas=True)
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                return list(args)
            if not (pa.types.is_boolean(bools.type) or pa.types.is_null(bools.type)):
                return list(args)
            arg = bools.cast(pa.bool_())
            if not in_arrow:
                arg = copied_to_numpy(arg.fill_null(False), "mask")
        out.append(arg)
    return out


def _integers_divided_by_zero(func: str, left: Any, right: Any) -> np.ndarray | None:
    """``left // right`` or ``left % right`` of NumPy integers when a
    divisor is zero, as eager pandas gives it: a float64 result with
    ``inf`` / ``-inf`` / ``NaN`` in those rows (NumPy alone returns 0
    there). None when no divisor is zero or an operand is not a NumPy
    integer; the kernels then keep the integer result."""
    if not (
        _is_numpy_integer(left)
        and _is_numpy_integer(right)
        and (isinstance(left, np.ndarray) or isinstance(right, np.ndarray))
    ):
        return None
    if isinstance(right, np.ndarray):
        if right.all():
            return None
    elif right != 0:
        return None
    from pandas.core.ops.missing import dispatch_fill_zeros

    ufunc = np.floor_divide if func == "floor_divide" else np.mod
    with np.errstate(all="ignore"):
        result = ufunc(left, right)
    fill: Any = dispatch_fill_zeros
    return fill(_ZERO_DIVISION_OPS[func], left, right, result)


def _reject_number_with_temporal(node: Call, args: list[Any]) -> None:
    """Refuse ``datetime + 1`` as eager does. NumPy would add the bare
    number as that many of the column's unit."""
    if len(args) != 2:
        return
    for literal, other in ((node.args[0], args[1]), (node.args[1], args[0])):
        if (
            isinstance(literal, LiteralNode)
            and isinstance(literal.value, (int, float, np.integer, np.floating))
            and isinstance(other, np.ndarray)
            and other.dtype.kind in "mM"
        ):
            kind = "datetime" if other.dtype.kind == "M" else "timedelta"
            raise TypeError(
                f"Addition/subtraction of a number and a {kind} column is not "
                "supported. Add or subtract a Timedelta instead."
            )


def _arrow_cast_target(dtype: object) -> pa.DataType | None:
    """The Arrow type the engine holds a cast's target in when it is a
    masked number or boolean type (held in Arrow), an Arrow number, boolean
    or time type, or pandas' Arrow text (``str``, ``string``); None for
    any other target."""
    import pandas as pd
    from pandas.core.arrays.masked import BaseMaskedDtype

    if isinstance(dtype, BaseMaskedDtype):
        return pa.from_numpy_dtype(dtype.numpy_dtype)
    if isinstance(dtype, pd.ArrowDtype):
        t = dtype.pyarrow_dtype
        if (
            pa.types.is_integer(t)
            or pa.types.is_floating(t)
            or pa.types.is_boolean(t)
            or pa.types.is_timestamp(t)
            or pa.types.is_duration(t)
        ):
            return t
        return None
    if isinstance(dtype, pd.StringDtype) and dtype.storage == "pyarrow":
        return pa.large_string()
    return None


def _arrow_cast(arr: ArrayLike, dtype: object) -> PyArrowArray | None:
    """A cast to a type the engine holds in Arrow (``_arrow_cast_target``)
    done by Arrow's checked cast: of NumPy numbers or booleans (NaN
    missing, as eager's ``astype`` to a nullable type makes it), of Arrow
    numbers, booleans or times, of Arrow text to text and of integers and
    dates to text (as eager writes them). None where
    eager decides (text to anything else, objects, a value the checked
    cast refuses: eager then raises or rounds as it does)."""
    target = _arrow_cast_target(dtype)
    if target is None:
        return None
    text_target = pa.types.is_large_string(target)
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind not in ("iu" if text_target else "iufb"):
            return None  # (a float or boolean as text is eager's to write)
        source: PyArrowArray = copied_to_arrow(arr, "values", from_pandas=True)
    elif is_arrow(arr):
        source = arr
        t = arr.type
        if is_text_type(t):
            if not text_target:
                return None
        elif text_target:
            if not (pa.types.is_integer(t) or pa.types.is_date32(t)):
                return None
        elif not (
            pa.types.is_integer(t)
            or pa.types.is_floating(t)
            or pa.types.is_boolean(t)
            or pa.types.is_temporal(t)
        ):
            return None
    else:
        return None
    timed = pa.types.is_temporal(source.type) and not text_target
    if timed != (pa.types.is_timestamp(target) or pa.types.is_duration(target)):
        return None  # (eager refuses times to numbers and back)
    if source.type == target:
        return source
    try:
        return source.cast(target)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        return None


class ArrayEvaluator:
    """
    Evaluates IR expressions directly on arrays.

    Uses kernel dispatch to execute operations on Arrow or NumPy arrays
    without going through pandas DataFrame operations.
    """

    def __init__(
        self,
        arrays: ArrayDict,
        use_numexpr: bool = True,
        schema: Schema | None = None,
        repeated: Mapping[int, IRNode] | None = None,
    ) -> None:
        """
        Initialize evaluator with arrays.

        Parameters
        ----------
        arrays : ArrayDict
            Dictionary mapping column names to arrays.
        use_numexpr : bool, default True
            Whether to use NumExpr for expression fusion when beneficial.
        schema : Schema, optional
            The dtypes of ``arrays``. The storage does not tell every dtype
            apart (``str``, ``string[pyarrow]`` and
            ``ArrowDtype(large_string)`` all store ``large_string``); with
            the schema, comparisons and string predicates get the
            missing-value semantics of the declared dtype, and eager
            fallbacks see the columns as eager holds them. Without it, a
            ``large_string`` column is taken to be ``str``.
        repeated : mapping of int to IRNode, optional
            By their ids the nodes that the expressions to evaluate have in
            several places (``repeated_parts``): each is computed once.
        """
        self._repeated = repeated or {}
        self._kept: dict[int, object] = {}  # the values of these
        self._arrays = arrays
        self._schema = schema
        # set on the evaluator of a coded test's values, which must not
        # look for codes again
        self._no_codes = False
        self._dtype_cache: dict[int, LazyDtype | None] = {}
        self._use_numexpr = use_numexpr

        # Determine array size for NumExpr threshold check
        self._array_size = 0
        # (``dict.values``: a late column is gathered when an expression
        # reads it, not for the size)
        for arr in dict.values(arrays):
            if isinstance(arr, np.ndarray):
                self._array_size = len(arr)
                break
            elif is_arrow(arr):
                self._array_size = len(arr)
                break

    def evaluate(self, node: IRNode) -> ArrayLike | Any:
        """
        Evaluate an IR node and return the result.

        Parameters
        ----------
        node : IRNode
            The IR node to evaluate.

        Returns
        -------
        ArrayLike or scalar
            The result of the evaluation.
        """
        if self._repeated.get(id(node)) is node:
            if id(node) not in self._kept:
                self._kept[id(node)] = self._evaluate(node)
            value: Any = self._kept[id(node)]
        else:
            value = self._evaluate(node)
        return value

    def _evaluate(self, node: IRNode) -> object:
        from pandas.lazy.ir import Literal

        if isinstance(node, FieldRef):
            return self._arrays[node.name]

        elif isinstance(node, Literal):
            return node.value

        elif isinstance(node, Alias):
            return self.evaluate(node.arg)

        elif isinstance(node, Call):
            if node.function in _MASK_COMBINATORS or node.function == "invert":
                chunked = self._chunked_predicate(node)
                if chunked is not None:
                    return chunked
            elif node.function in ("equal", "not_equal"):
                coded = self._category_code_test(node)
                if coded is not None:
                    return coded
                blank = self._blank_text_test(node)
                if blank is not None:
                    ufunc, ends, starts = blank
                    out = np.empty(len(ends), dtype=bool)
                    if len(out) >= _CHUNKED_PREDICATE_MIN_ROWS and not (
                        on_elementwise_thread()
                    ):
                        return _parallel_ufunc(ufunc, [ends, starts], out)
                    return ufunc(ends, starts, out=out)
            # Try NumExpr fusion for complex arithmetic on large NumPy arrays
            if self._should_try_numexpr(node):
                result = self._try_numexpr_fusion(node)
                if result is not None:
                    return result
            try:
                result = self._evaluate_call(node)
            except _KERNEL_REFUSALS as err:
                result = self._refused_call(node, err)
            if node.function in _TIME_PARTS and not isinstance(result, np.ndarray):
                result = self._part_of_numpy_time(node, result)
            if node.function in _ARITHMETIC and is_arrow(result):
                result = self._planned_timedelta(node, result)
            if (
                node.function in _MISSING_IS_FALSE
                and is_arrow(result)
                and result.null_count
                and self._two_valued(node)
            ):
                # a test of a ``str`` column is False on a missing row
                result = pc.fill_null(result, False)
            return result

        elif isinstance(node, Cast):
            result = self.evaluate(node.arg)
            source = self._node_dtype(node.arg)
            if not isinstance(result, (np.ndarray, pa.Array, pa.ChunkedArray)):
                # a literal or a whole-column aggregate: a column of it, whose
                # type is then the wanted one
                length = n_rows(self._arrays)
                if isinstance(result, str) and _is_text_dtype(node.target_dtype):
                    # text to text: Arrow from the start (a NumPy column of
                    # it is parsed into Arrow string by string, 70 ms a
                    # million rows)
                    result = pa.repeat(pa.scalar(result, pa.large_string()), length)
                else:
                    result = broadcast_scalar(result, length, source)
            try:
                return self._cast_array(result, node.target_dtype, source, node.rounds)
            except Exception as err:
                node.note(err)
                raise

        else:
            raise NotImplementedError(f"Unknown IR node type: {type(node)}")

    @staticmethod
    def _input_storage(
        input_arrays: list[ArrayLike],
    ) -> Literal["arrow", "numpy", "mixed", "none"]:
        """Storage of the array inputs: one format, a mix, or none (scalars)."""
        seen: set[str] = set()
        for a in input_arrays:
            if is_arrow(a):
                seen.add("arrow")
            elif isinstance(a, np.ndarray):
                seen.add("numpy")
        if not seen:
            return "none"
        if len(seen) > 1:
            return "mixed"
        return seen.pop()  # type: ignore[return-value]

    def _get_backend_for_func(
        self, func: str, input_arrays: list[ArrayLike]
    ) -> Literal["arrow", "numpy", "eager"]:
        """Storage decides: the kernels of the inputs' format, or eager."""
        return decide_expr_backend(self._input_storage(input_arrays))

    def _node_dtype(self, node: IRNode) -> LazyDtype | None:
        """The declared dtype of a (non-literal) IR node, if the schema is
        known and covers it."""
        from pandas.lazy.ir import Literal as IRLiteral

        if self._schema is None or isinstance(node, IRLiteral):
            return None
        key = id(node)
        if key not in self._dtype_cache:
            try:
                self._dtype_cache[key] = infer_expr_dtype(node, self._schema)
            except (KeyError, TypeError, ValueError):
                self._dtype_cache[key] = None
        return self._dtype_cache[key]

    def _planned_timedelta(self, node: Call, result: PyArrowArray) -> ArrayLike:
        """A nullable number times a Timedelta, computed by Arrow, as the NumPy column
        that is planned, with NaT where it is missing."""
        if not pa.types.is_duration(result.type):
            return result
        planned = self._node_dtype(node)
        if planned is None or planned.na_semantics != "nan":
            return result
        return copied_to_numpy(result, "values").astype(planned.numpy_dtype, copy=False)

    def _integers_widened_to_plan(self, node: Call, args: list[object]) -> list[object]:
        """Narrow NumPy or nullable integer columns of an arithmetic call with a scalar
        operand cast to the planned integer type first: beside a Python int
        (a whole-column count, n_unique or sum) NumPy keeps the column's
        width, so ``int32 + n_unique`` wrapped around although planned
        int64, and ``int32 + sum`` raised when the sum left int32."""
        if not any(
            isinstance(a, (int, np.integer, pa.Scalar)) and not isinstance(a, bool)
            for a in args
        ):
            return args
        planned = self._node_dtype(node)
        if (
            planned is None
            or planned.arrow_type is not None
            or planned.numpy_dtype is None
            or planned.numpy_dtype.kind not in "iu"
        ):
            return args
        target = planned.numpy_dtype
        if planned.na_semantics == "na":
            wide = pa.from_numpy_dtype(target)
            args = [
                a.cast(wide)
                if is_arrow(a)
                and pa.types.is_integer(a.type)
                and a.type.bit_width < wide.bit_width
                else a
                for a in args
            ]
        return [
            a.astype(target)
            if isinstance(a, np.ndarray)
            and a.dtype.kind in "iu"
            and a.dtype.itemsize < target.itemsize
            else a
            for a in args
        ]

    def _python_regex(self, node: Call) -> bool:
        """Does eager answer this regex call with Python's ``re`` semantics:
        is its column a ``str`` / ``string[pyarrow]`` one (Arrow data that
        eager runs through RE2 only where the two agree)? An ``ArrowDtype``
        column is run through RE2 as it is."""
        import pandas as pd

        dtype = self._node_dtype(node.args[0]) if node.args else None
        if dtype is None:
            return False
        pandas_dtype = dtype.to_pandas_dtype()
        return (
            isinstance(pandas_dtype, pd.StringDtype)
            and pandas_dtype.storage == "pyarrow"
        )

    def _two_valued(self, node: Call) -> bool | None:
        """Whether a comparison/string predicate has eager's NumPy-bool
        semantics (``str``, categorical), by the operands' declared dtypes (an
        operand that keeps missing values apart decides for both); None when they
        are not known."""
        from pandas.lazy.ir import Literal as IRLiteral

        dtypes = [
            self._node_dtype(arg) for arg in node.args if not isinstance(arg, IRLiteral)
        ]
        if not dtypes or any(d is None for d in dtypes):
            return None
        return all(d is not None and d.na_semantics == "nan" for d in dtypes)

    def _refused_call(self, node: Call, err: Exception) -> ArrayLike:
        """
        A call its kernel refused (operand types it has no loop for, a value
        it cannot convert), decided by eager pandas instead: pandas either
        computes it by its own rules or raises its own error for it.

        An error that eager pandas raised already (``_EagerError``), or one
        from a part of the engine that is not a kernel call over the node's
        arguments, is not retried.
        """
        if isinstance(err, _EagerError) or node.function in _NOT_RETRIED:
            raise err
        args = [self.evaluate(arg) for arg in node.args]
        return self._eager_call(node, args, f"kernel refused: {type(err).__name__}")

    def _part_of_numpy_time(self, node: Call, part: ArrayLike) -> ArrayLike:
        """The year of a time and the like as pandas has it for a NumPy column that is
        in Arrow here: a flag is False where the time is missing, and a number makes
        the column ``float64``."""
        planned = self._node_dtype(node.args[0])
        if planned is None or planned.arrow_type is not None or not is_arrow(part):
            return part
        if node.function.startswith("dt_is_"):
            return selection_to_numpy(part)
        # (numbers just made for a NumPy column: no conversion of the user's data)
        numbers = part if part.null_count else part.cast(pa.int32())
        return copied_to_numpy(numbers, "values")

    def _texts_of_days(self, node: Call, times: ArrayLike) -> pa.Array | None:
        """``strftime`` of a NumPy column of days (which may be in Arrow here)."""
        from pandas.lazy.backends.numpy.datetime import texts_of_days

        planned = self._node_dtype(node.args[0])
        if planned is None or planned.arrow_type is not None:
            return None
        if is_zoned_timestamp(times):
            return None  # (the format asks for the zone, see ``_of_local_times``)
        if not isinstance(times, np.ndarray) and is_arrow_backed(times):
            times = copied_to_numpy(one_chunk(times), "values")
        if not isinstance(times, np.ndarray) or times.ndim != 1:
            return None
        return texts_of_days(times, node.kwargs["format"])

    def _of_local_times(self, node: Call, times: ArrayLike) -> ArrayLike | None:
        """A function that reads the clock of the times' zone, computed as on times
        without a zone; None if it has to go another way."""
        from pandas._libs.tslibs.timezones import maybe_get_tz

        from pandas.lazy.backends.zones import local_times

        if node.function == "dt_tz_localize" and node.kwargs["tz"] is not None:
            return self._moments_of_local_times(node, times)
        planned = self._node_dtype(node.args[0])
        if planned is None or not is_zoned_timestamp(times):
            return None
        if node.function == "dt_strftime" and _ZONE_IN_FORMAT.search(
            node.kwargs["format"]
        ):
            return None
        in_numpy = planned.arrow_type is None
        tz = planned.pandas_dtype.tz if in_numpy else maybe_get_tz(times.type.tz)
        if tz is None:
            return None
        shown = local_times(copied_to_numpy(one_chunk(times), "values"), tz)
        if shown is None:
            return None
        local: ArrayLike = shown
        if in_numpy:
            dtype = LazyDtype("datetime", shown.dtype, None, planned.nullable)
        else:
            kind = pa.timestamp(np.datetime_data(shown.dtype)[0])
            local = pa.chunked_array([arrow_times(shown, kind)])
            dtype = LazyDtype.from_arrow_type(local.type)
        if node.function == "dt_tz_localize":
            return local
        result = ArrayEvaluator(
            {"local": local}, schema=Schema({"local": dtype})
        ).evaluate(Call(node.function, (FieldRef("local"),), node.kwargs))
        if node.function not in _ROUNDED_TIMES:
            return result
        return self._as_moments(node, times, result, tz)

    def _moments_of_local_times(self, node: Call, local: ArrayLike) -> ArrayLike | None:
        """Times without a zone, taken as local times of the zone of ``tz_localize``."""
        from pandas._libs.tslibs.timezones import maybe_get_tz

        kind = arrow_type_of_times(self._node_dtype(node))
        if kind is None or (
            local.dtype.kind != "M"
            if isinstance(local, np.ndarray)
            else not is_arrow_backed(local)
            or not pa.types.is_timestamp(local.type)
            or local.type.tz is not None
        ):
            return None
        return self._as_moments(node, local, local, maybe_get_tz(node.kwargs["tz"]))

    def _as_moments(
        self, node: Call, times: ArrayLike, local: ArrayLike, tz: tzinfo | None
    ) -> ArrayLike | None:
        """``local``, computed by ``node`` from ``times``, as Arrow timestamps with the
        zone. Pandas computes the rows whose local time comes twice or never."""
        from pandas.lazy.backends.zones import moments

        kind = arrow_type_of_times(self._node_dtype(node))
        if not isinstance(local, np.ndarray):
            local = copied_to_numpy(one_chunk(local), "values")
        if (
            kind is None
            or tz is None
            or np.datetime_data(local.dtype) != (kind.unit, 1)
        ):
            return None
        found = moments(local, tz)
        if found is None:
            return None
        utc, rows = found
        if len(rows):
            few = times[rows] if isinstance(times, np.ndarray) else times.take(rows)
            exact = self._eager_call(node, [few], "a time that comes twice or never")
            if not is_zoned_timestamp(exact) or exact.type.unit != kind.unit:
                return None
            utc[rows] = copied_to_numpy(one_chunk(exact), "values")
        moved = arrow_times(utc, kind)
        return moved if isinstance(times, np.ndarray) else pa.chunked_array([moved])

    def _of_one_value(self, node: Call, args: list[object]) -> object:
        """A function of a literal or a whole-column aggregate."""
        value = self._eager_call(node, args, "a function of a single value")
        planned = self._node_dtype(node)
        if (
            isinstance(value, (float, np.floating))
            and np.isnan(value)
            and planned is not None
            and planned.arrow_type is not None
        ):
            return pa.scalar(None, planned.arrow_type)
        return value

    def _eager_call(
        self, node: Call, args: list[Any], reason: str, kind: str = "coverage"
    ) -> ArrayLike:
        """
        Evaluate ``node`` with eager pandas over its already-evaluated args.

        The array arguments are wrapped zero-copy (NumPy stays NumPy, Arrow
        stays Arrow); pandas' own semantics decide the result's format, and
        the result is taken back without conversion.
        """
        import pandas as pd
        from pandas.api.extensions import ExtensionArray
        from pandas.lazy.ir import (
            Literal as IRLiteral,
        )

        record_fallback(node.function, reason, kind)  # type: ignore[arg-type]
        columns = {}
        new_args: list[IRNode] = []
        for i, arg in enumerate(args):
            if isinstance(arg, (np.ndarray, pa.Array, pa.ChunkedArray, ExtensionArray)):
                name = f"__eager_arg_{i}__"
                dtype = self._node_dtype(node.args[i]) if i < len(node.args) else None
                wrapped: Any = (
                    arg
                    if isinstance(arg, ExtensionArray)  # (a window's result)
                    else array_to_pandas(arg, dtype)
                )
                columns[name] = wrapped
                new_args.append(FieldRef(name))
            else:
                if isinstance(arg, pa.Scalar):
                    arg = arg.as_py()
                new_args.append(IRLiteral(arg))
        if columns:
            df = frame_of_arrays(columns)
        else:
            df = pd.DataFrame(index=pd.RangeIndex(self._array_size))
        call = Call(
            node.function,
            tuple(new_args),
            node.kwargs,
            is_aggregate=node.is_aggregate,
        )
        try:
            result = Evaluator(df).evaluate(call)
        except _KERNEL_REFUSALS as err:
            # eager's own verdict: final (see ``_refused_call``)
            raise _as_eager_error(err) from None
        if result is pd.NaT:
            # typed by the plan (a bare NaT has no unit, nor a kind)
            planned = self._node_dtype(node)
            numpy_dtype = planned.numpy_dtype if planned is not None else None
            if numpy_dtype is not None and np.dtype(numpy_dtype).kind in "mM":
                return np.array("NaT", dtype=numpy_dtype)[()]
        elif isinstance(result, pd.Timedelta) or (
            isinstance(result, pd.Timestamp) and result.tz is None
        ):
            result = result.to_numpy()
        if isinstance(result, np.generic):
            # a reduction's NumPy scalar: broadcast by the caller (as a 0-d
            # array it would pass for a column)
            return result
        if isinstance(result, (pd.Series, pd.Index)) or hasattr(result, "dtype"):
            return extract_array(result)
        return result

    def _coded_test(self, node: IRNode) -> tuple[CodedColumn, PyArrowArray, str] | None:
        """``(codes, result on the dictionary, column)`` when ``node`` tests
        one dictionary-coded string column against literals: the test runs
        on the column's distinct values (plus a null, if it has one) with
        the ordinary kernels, so its result per row is a table lookup. None
        for any other node (see ``backends.arrow.codes``)."""
        if self._no_codes:
            return None

        name = coded_test_column(node)
        if name is None:
            return None
        coded = column_codes(self._arrays.get(name))
        if coded is None:
            return None
        sub = ArrayEvaluator({name: coded.test_values()}, schema=self._schema)
        sub._no_codes = True
        return coded, sub.evaluate(node), name

    def _chunked_predicate(self, node: Call) -> np.ndarray | None:
        """A filter of and / or / not over comparisons of plain NumPy
        columns with literals (``CounterID == 62 & EventDate >= d & ...``),
        computed slice by slice, on the elementwise pool: each slice's tests
        stay in cache and no whole-column mask is made per test (ClickBench
        q39's six tests over 2M rows: 15 -> 4 ms). The same booleans as
        the ufuncs over whole columns. None for any other shape."""
        tree = self._predicate_tree(node)
        if tree is None:
            return None
        n = _predicate_rows(tree)
        if n is None or n < _CHUNKED_PREDICATE_MIN_ROWS:
            return None
        # on a thread of the pool (a Parquet scan's row groups), the slices
        # run one after the other: the other cores have their own
        inline = on_elementwise_thread()
        pool = elementwise_pool()
        if pool._max_workers <= 1 and not inline:
            return None
        out = np.empty(n, dtype=bool)
        compiled = _compiled_conjunction(tree)
        if compiled is not None:
            # in Cython, without the GIL; each thread takes every
            # ``workers``-th slice, so a filter whose rows sit together is
            # shared out (q43: CounterID 62 is one run of 600K of 2M rows)
            step = _COMPILED_PREDICATE_CHUNK_ROWS
            if inline:
                compiled.mask_parts(out, range(0, n, step), step)
                return out
            workers = threads_for(n, _CHUNKED_PREDICATE_MIN_ROWS)
            list(
                pool.map(
                    lambda p: compiled.mask_parts(
                        out, range(p * step, n, workers * step), step
                    ),
                    range(workers),
                )
            )
            return out
        step = _PREDICATE_CHUNK_ROWS

        def run(lo: int) -> None:
            hi = min(lo + step, n)
            with np.errstate(all="ignore"):  # a pool thread has its own state
                out[lo:hi] = _predicate_slice(tree, lo, hi)

        list((map if inline else pool.map)(run, range(0, n, step)))
        return out

    def _predicate_tree(self, node: IRNode) -> PredicateTree | None:
        """``node`` as a ``PredicateTree``, None when any part of it is not
        a comparison of a plain NumPy column (number, bool, datetime) with
        a literal or another such column."""

        node = unaliased(node)
        if not isinstance(node, Call):
            return None
        func = node.function
        if func in ("and_", "or_") and len(node.args) == 2:
            left = self._predicate_tree(node.args[0])
            right = self._predicate_tree(node.args[1]) if left is not None else None
            return None if right is None else (func, left, right)
        if func == "invert" and len(node.args) == 1:
            inner = self._predicate_tree(node.args[0])
            return None if inner is None else ("invert", inner)
        if func == "isin" and len(node.args) == 1:
            return self._isin_tree(node)
        ufunc = _PREDICATE_COMPARISONS.get(func)
        if ufunc is None or len(node.args) != 2:
            return None
        blank = self._blank_text_test(node)
        if blank is not None:
            return ("cmp", *blank)
        sides = [self._predicate_side(arg) for arg in node.args]
        operands = _comparable(sides[0], sides[1])
        if operands is None:
            return None
        return _on_ticks(ufunc, operands[0], operands[1])

    def _category_code_test(self, node: Call) -> np.ndarray | None:
        """``categorical == value`` (or ``!=``) on the codes: the categories
        equal to the value, then a NumPy test of each row's code (1 ms on 1M
        rows; Arrow's dictionary comparison, and making its mask NumPy,
        took 6). Eager's NumPy-bool answer: a missing value is unequal to
        everything. None for other comparisons."""
        from pandas.lazy.ir import Literal

        if len(node.args) != 2:
            return None
        sides = [arg.arg if isinstance(arg, Alias) else arg for arg in node.args]
        fields = [arg for arg in sides if isinstance(arg, FieldRef)]
        literals = [arg for arg in sides if isinstance(arg, Literal)]
        if len(fields) != 1 or len(literals) != 1:
            return None
        column = self._arrays.get(fields[0].name)
        value = literals[0].value
        if (
            not is_arrow(column)
            or not pa.types.is_dictionary(column.type)
            or not isinstance(value, (str, int, float))
            or isinstance(value, bool)
            or (isinstance(value, float) and np.isnan(value))
            or self._two_valued(node) is not True
        ):
            return None
        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        if not chunks:
            return np.empty(0, dtype=bool)
        try:
            found = [_category_matches(chunk, value) for chunk in chunks]
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, TypeError):
            return None
        out = np.concatenate(found) if len(found) != 1 else found[0]
        return ~out if node.function == "not_equal" else out

    def _blank_text_test(
        self, node: Call
    ) -> tuple[np.ufunc, np.ndarray, np.ndarray] | None:
        """``_blank_text_sides`` of a comparison of a ``str`` column (NumPy
        bool semantics, so the NumPy booleans are its planned result) with
        the empty string."""
        from pandas.lazy.ir import Literal

        if node.function not in ("equal", "not_equal") or len(node.args) != 2:
            return None
        sides: list[object] = []
        for arg in node.args:
            arg = unaliased(arg)
            if isinstance(arg, FieldRef):
                sides.append(self._arrays.get(arg.name))
            elif isinstance(arg, Literal):
                sides.append(arg.value)
            else:
                return None
        found = _blank_text_sides(node.function, sides[0], sides[1])
        if found is None or self._two_valued(node) is not True:
            return None
        return found

    def _isin_tree(self, node: IRNode) -> PredicateTree | None:
        """``isin`` of an integer or bool column with a few literals, as
        equality tests joined by OR (no NaN: an ``isin`` NaN matches NaN,
        an equality does not)."""

        assert isinstance(node, Call)
        column = self._predicate_side(node.args[0])
        values = node.kwargs.get("values")
        if (
            not isinstance(column, np.ndarray)
            or column.dtype.kind not in "iub"
            or not isinstance(values, (list, tuple))
            or not 0 < len(values) <= _PREDICATE_ISIN_MAX
        ):
            return None
        tree: PredicateTree | None = None
        for value in values:
            operands = _comparable(column, value)
            if operands is None:
                return None
            leaf = _on_ticks(np.equal, operands[0], operands[1])
            tree = leaf if tree is None else ("or_", tree, leaf)
        return tree

    def _predicate_side(self, node: IRNode) -> object:
        """A column's NumPy array or a literal's value; None otherwise."""
        from pandas.lazy.ir import Literal

        node = unaliased(node)
        if isinstance(node, FieldRef):
            arr = self._arrays.get(node.name)
            if isinstance(arr, np.ndarray) and arr.ndim == 1:
                return arr
            return None
        if isinstance(node, Literal):
            return node.value
        return None

    def _evaluate_call(self, node: Call) -> Any:
        """Evaluate a Call node using kernel dispatch."""
        func = node.function
        if func == "window":
            # Eager pandas evaluates the inner expression per partition, so
            # evaluating it over the whole column first is wasted work.
            return self._evaluate_window(node)
        if func == "may_be_first":
            return self._evaluate_may_be_first(node)
        coded = self._coded_test(node)
        if coded is not None:
            column = self._arrays[coded[2]]
            result = spread(coded[1], coded[0], isinstance(column, pa.ChunkedArray))
            if result is not None:
                return result
        if func in ("fill_null", "coalesce") and self._schema is not None:
            node = filled_in_common_type(node, self._schema)
        args = [self.evaluate(arg) for arg in node.args]
        if func == "fill_null":
            self._check_category(node, args[1])
        missing = _beside_missing(func, args)
        if missing is not None:
            return missing
        if func in _ARITHMETIC:
            args = self._integers_widened_to_plan(node, args)
        if func in _MASK_COMBINATORS or func == "invert":
            args = _objects_as_bools(args)
        if func in ("add", "subtract"):
            _reject_number_with_temporal(node, args)
        if func in _OF_LOCAL_TIMES:
            by_the_clock = self._of_local_times(node, args[0])
            if by_the_clock is not None:
                return by_the_clock
        if func == "dt_strftime":
            texts = self._texts_of_days(node, args[0])
            if texts is not None:
                return texts
        reason = self._computed_by_pandas(node, args)
        if reason is not None:
            return self._eager_call(node, args, reason)
        if args and _is_one_value(args[0]) and reads_a_column(func):
            return self._of_one_value(node, args)
        if func in _ZERO_DIVISION_OPS and len(args) == 2:
            divided = _integers_divided_by_zero(func, args[0], args[1])
            if divided is not None:
                return divided

        # Storage decides the backend; mixed NumPy/Arrow inputs go to eager.
        backend, args = self._call_backend(node, args)
        if backend == "eager":
            return self._eager_call(
                node, args, "mixed NumPy/Arrow inputs", kind="coercion"
            )
        reason = self._refused_on_backend(node, args, backend)
        if reason is not None:
            return self._eager_call(node, args, reason)
        if backend == "arrow" and self._masked_binary(node, args):
            if func in _ARITHMETIC and all(map(_is_number, args)):
                return self._masked_arithmetic(node, args)
            if func in _PREDICATE_COMPARISONS:
                args = _beside_single_precision(args)

        kwargs = node.kwargs
        if func in _TWO_VALUED_FUNCS and backend == "arrow":
            two_valued = self._two_valued(node)
            if two_valued is not None:
                kwargs = {**kwargs, "two_valued": two_valued}

        if (
            func in _REGEX_FUNCS
            and backend == "arrow"
            and node.kwargs.get("regex", True)
            and self._python_regex(node)
        ):
            kwargs = {**kwargs, "python_regex": True}

        # Some functions have special kwargs structure and need custom handling
        # rather than direct kernel dispatch
        if func == "case_when":
            return self._fallback_evaluate_call(node, args, backend)

        if backend == "numpy" and not node.kwargs:
            result = self._try_ufunc(func, args, node.args)
            if result is not None:
                return result

        if func.startswith("str_") and args and _eager_string_column(args[0]):
            # np.strings has no object loops, and Arrow's string kernels take
            # no dictionary: eager runs an object column's string methods
            # element-wise, and a categorical's on its categories
            return self._eager_call(node, args, "object or categorical strings")
        return self._run_kernel(node, args, backend, kwargs)

    def _check_category(self, node: Call, value: object) -> None:
        """Refuse to fill a categorical with a value that is none of its categories
        (which would leave the rows missing)."""
        dtype = self._node_dtype(node.args[0])
        kind = None if dtype is None else dtype.categorical
        if (
            kind is not None
            and isinstance(value, (str, int, float))
            and value == value  # (not NaN)
            and value not in kind.categories
        ):
            raise TypeError(
                f"fill_null: {value!r} is not a category of the column, add it to the "
                "categories first"
            )

    def _computed_by_pandas(self, node: Call, args: list[Any]) -> str | None:
        """Why pandas computes this call whatever the storage of its
        operands (the reason, for the fallback ledger), or None when a
        kernel may."""
        func = node.function
        if any(
            d is not None and d.pandas_dtype is not None
            for d in map(self._node_dtype, node.args)
        ):
            # periods and intervals travel as Python objects, times with a zone
            # as Arrow timestamps: pandas computes on arrays of its own dtype
            return "extension dtype operand"
        if func in ("dt_tz_convert", "dt_tz_localize") and not is_arrow(args[0]):
            # (NumPy has no times with a zone)
            return "a time zone in NumPy storage"
        if outside_kernel_domain(func, args, node.kwargs):
            # operands the kernel is not written for: pandas computes the
            # call by its own rules, or raises its own error for it
            return "operands outside the kernel"
        if (func.startswith("str_") or func == "between") and node.args:
            first = self._node_dtype(node.args[0])
            if (
                first is not None
                and first.category == "object"
                and first.arrow_type != pa.date32()
            ):
                # text in an object column: pandas' own missing-value rules
                return "text in an object column"
        if node.is_aggregate and args and _reduces_in_pandas(func, args[0]):
            # a reduction whose result type follows pandas' rules more
            # than the values': a truth test, a median, a product, or any
            # statistic of datetimes and timedeltas
            return "reduction with pandas' result type"
        if args and _computes_in_pandas(func, args[0]):
            # the kernels of these functions compute on 64-bit numbers;
            # other value types follow pandas' own rules (a difference of
            # datetimes is a timedelta, an int8 keeps its width, ...)
            return "value type without a kernel"
        if func == "clip" and _clips_integers_to_fractions(args[0], node.kwargs):
            # a float column in the integers' storage (eval._call_clip)
            return "integers clipped to fractions"
        if func in ("str_split", "str_rsplit"):
            planned = self._node_dtype(node)
            if planned is not None and planned.arrow_type is None:
                # Python lists per row (and the column's own missing value):
                # only an Arrow string column gives an Arrow list column
                return "lists of a non-Arrow string"
        if func in ("lag", "lead"):
            # The lag/lead kernels shift, but lag/lead also make the result
            # masked (Int64/Float64) or fill it with ``default`` (a float
            # when the input was int). The type model cannot express masked
            # Float64, so pandas evaluates them.
            return "no lag/lead kernel"
        return None

    def _planned_numpy(self, node: IRNode, value: Any) -> Any:
        """Arrow numbers of a column planned in NumPy (the length of a text) in NumPy,
        as float64 if one is missing. Beside them NaN would become a missing value."""
        if not is_arrow(value) or not (
            pa.types.is_integer(value.type) or pa.types.is_floating(value.type)
        ):
            return value
        planned = self._node_dtype(node)
        if (
            planned is None
            or planned.category != "numeric"
            or planned.arrow_type is not None
            or planned.pandas_dtype is not None
            or planned.na_semantics != "nan"
        ):
            return value
        return copied_to_numpy(value, "values")

    def _call_backend(
        self, node: Call, args: list[Any]
    ) -> tuple[Literal["arrow", "numpy", "eager"], list[Any]]:
        """The backend the operands' storage selects, with the operands in
        its format: "numpy", "arrow", or "eager" for a mix no kernel takes."""
        func = node.function
        backend = self._get_backend_for_func(func, args)
        if backend == "eager" and len(args) == len(node.args):
            args = list(map(self._planned_numpy, node.args, args))
            backend = self._get_backend_for_func(func, args)
        if (
            backend == "eager"
            and func in _MASK_COMBINATORS
            and _all_boolean(args)
            and not any(a.null_count for a in args if is_arrow(a))
        ):
            # Null-free boolean masks are selection vectors: combining a NumPy
            # mask with an Arrow one (``(f > 3) & (s == "a")``) reformats the
            # Arrow mask. A mask with nulls needs Kleene logic (``NA & True``
            # is NA), so it goes to eager pandas.
            args = [selection_to_numpy(a) if is_arrow(a) else a for a in args]
            return "numpy", args
        return backend, args

    def _masked_binary(self, node: Call, args: list[Any]) -> bool:
        """A two-operand call with a masked (``pd.NA``) operand."""
        return len(args) == 2 and any(
            d is not None and d.na_semantics == "na"
            for d in map(self._node_dtype, node.args)
        )

    def _masked_arithmetic(self, node: Call, args: list[object]) -> PyArrowArray:
        """Arithmetic on nullable columns with eager's result: by Arrow's kernel or
        by pandas' masked arrays, which compute in NumPy."""
        operands = _masked_operands(node.function, args)
        if operands is not None:
            kernel = get_kernel(node.function, "arrow")
            assert kernel is not None
            return arrow_nan_to_null(kernel(*operands))
        sides = [
            array_to_pandas(arg, self._node_dtype(of))
            if is_arrow(arg)
            else (arg.as_py() if isinstance(arg, pa.Scalar) else arg)
            for of, arg in zip(node.args, args, strict=True)
        ]
        result = _MASKED_ARITHMETIC[node.function](*sides)
        return arrow_nan_to_null(result.__arrow_array__())

    def _refused_on_backend(
        self, node: Call, args: list[Any], backend: Literal["arrow", "numpy"]
    ) -> str | None:
        """Why this backend's kernel would give another answer than pandas
        for these operands, or None."""
        func = node.function
        if backend == "numpy" and (func in _TWO_VALUED_FUNCS or func == "isin"):
            if (
                func in ("equal", "not_equal")
                and len(args) == 2
                and all(isinstance(a, np.ndarray) for a in args)
                and any(a.dtype == object for a in args)
            ):
                # two object columns: NumPy calls None equal to None, eager
                # calls a missing value equal to nothing
                return "object column comparison"
            if any(
                d is not None and d.is_string() and d.na_semantics == "na"
                for d in map(self._node_dtype, node.args)
            ):
                # string[python] holds pd.NA in an object array, which the
                # NumPy kernels cannot compare; eager's results are Kleene
                return "string[python] comparison"
        return None

    def _run_kernel(
        self,
        node: Call,
        args: list[Any],
        backend: Literal["arrow", "numpy"],
        kwargs: Any,
    ) -> Any:
        """The backend's kernel for the call, or the special-cased
        operations and pandas when it has none."""
        func = node.function
        # Get kernel directly (single lookup instead of has_kernel + dispatch_kernel)
        kernel = get_kernel(func, backend)
        if kernel is None:
            return self._fallback_evaluate_call(node, args, backend)
        # Arrays already share the kernel's format (storage decides).
        # Scalars: coerce pandas temporal scalars to NumPy, since
        # np.greater_equal(datetime64_array, pd.Timestamp) falls to a
        # ~1000x-slower element-wise object comparison, where the same
        # against a np.datetime64 is vectorized.
        if any(map(_in_a_zone, args)) and any(map(_times_without_zone, args)):
            # eager raises: such times are not moments, so none is before another
            return self._eager_call(node, args, "a time in a zone beside times in none")
        converted_args = [
            arg
            if isinstance(arg, (np.ndarray, pa.Array, pa.ChunkedArray))
            else _coerce_temporal_scalar(arg)
            for arg in args
        ]
        arrow_arith = backend == "arrow" and func in _ARITHMETIC
        if arrow_arith and func != "divide":
            converted_args = _arrow_bool_scalars(converted_args)
        try:
            result = kernel(*converted_args, **kwargs)
        except KernelUnavailable as err:
            return self._eager_call(node, args, f"{backend} kernel: {err}")
        except pa.ArrowNotImplementedError as err:
            # no Arrow kernel for these input types (e.g. bool - int16,
            # which eager computes on its masked arrays)
            return self._eager_call(node, args, f"{backend} kernel: {err}")
        if type(result) in (np.int64, np.float64, np.bool_):
            # of two constants: Python's number beside a column, as they are
            return result.item()
        return arrow_nan_to_null(result) if arrow_arith else result

    def _fallback_evaluate_call(
        self, node: Call, args: list[Any], backend: Literal["arrow", "numpy"]
    ) -> ArrayLike:
        """
        Fallback for operations without registered kernels.

        This handles complex operations like window functions and case_when
        that don't map cleanly to simple kernels.
        """
        func = node.function

        if func == "case_when":
            return self._evaluate_case_when(node)

        # rank and dense_rank have registered kernels for both storages
        elif func == "row_number":
            return self._evaluate_row_number(args[0])

        # Cumulative operations
        elif func == "cum_sum":
            return self._evaluate_cumulative(args[0], "sum")
        elif func == "cum_min":
            return self._evaluate_cumulative(args[0], "min")
        elif func == "cum_max":
            return self._evaluate_cumulative(args[0], "max")
        elif func == "cum_mean":
            return self._evaluate_cumulative(args[0], "mean")
        elif func == "cum_prod":
            return self._evaluate_cumulative(args[0], "prod")

        # Row index generation
        elif func == "row_index":
            return self._evaluate_row_index(node.kwargs.get("offset", 0), backend)

        else:
            return self._eager_call(node, args, f"no {backend} kernel")

    def _cast_array(
        self,
        arr: Any,
        target_dtype: Dtype,
        source: LazyDtype | None = None,
        rounds: bool = False,
    ) -> ArrayLike:
        """Cast array to target dtype.

        A cast of numbers, bools or times to a NumPy number, bool or time
        type runs here (NumPy ``astype``, Arrow ``cast``). Any other target
        (``str``, ``string``, a masked or Arrow dtype, a categorical) and
        any cast of a categorical or text column is pandas' ``astype`` over
        the column in its own storage.
        """
        from pandas.core.dtypes.common import pandas_dtype

        try:
            dtype = pandas_dtype(target_dtype)
        except TypeError:
            dtype = None
        kind = dtype.kind if isinstance(dtype, np.dtype) else ""
        plain = kind != "" and kind in "iufbMm"
        if not plain:
            pass
        elif is_arrow_backed(arr):
            # pandas decides for a categorical, for text (the truth of a
            # string, what parses as a number) and for missing values going
            # to a type without room for them (it refuses)
            plain = not (
                pa.types.is_dictionary(arr.type)
                or is_text_type(arr.type)
                or (arr.null_count and kind in "iub")
            )
        else:
            # NaN or inf to an integer: pandas refuses (IntCastingNaNError),
            # NumPy would make up a number
            plain = arr.dtype != object and not (
                kind in "iu"
                and arr.dtype.kind == "f"
                and any_row(len(arr), lambda lo, hi: ~np.isfinite(arr[lo:hi]))
            )
        if dtype is None or plain:
            resolved = target_dtype if dtype is None else dtype
            if is_arrow_backed(arr):
                if isinstance(dtype, np.dtype) and kind == "f":
                    if pa.types.is_decimal(arr.type):
                        floats = decimals_as_floats(getattr(arr, "_pa_array", arr))
                        return floats.astype(dtype, copy=False)
                if kind == "b" and pa.types.is_boolean(arr.type):
                    # (a NumPy bool for what follows: Arrow's is three-valued, and
                    # eager has no product of one with objects)
                    return copied_to_numpy(getattr(arr, "_pa_array", arr), "values")
                to = self._dtype_to_arrow(resolved)
                if kind in "iu" and not rounds:
                    return _to_plain_integers(arr, to)
                return arr.cast(to, safe=not rounds)
            of_numbers = arr.dtype.kind in "iufb" and kind in "iufb"
            if of_numbers and isinstance(dtype, np.dtype):
                return by_slices(len(arr), dtype, lambda lo, hi: arr[lo:hi])
            return arr.astype(resolved)
        to_arrow = _arrow_cast(arr, dtype)
        if to_arrow is not None:
            return to_arrow

        column = series_of_array(array_to_pandas(arr, source))
        if kind and is_arrow(arr) and is_text_type(arr.type):
            read = dates(column) if kind == "M" else numbers(column, dtype)
            # (microseconds may not fit another unit, which pandas checks)
            if read is not None and read.dtype == dtype:
                return read.to_numpy()
        record_fallback("cast", f"no kernel for a cast to {dtype}", "coverage")
        return extract_array(column.astype(dtype))

    def _dtype_to_arrow(self, dtype: Dtype) -> pa.DataType:
        """Convert pandas/numpy dtype to Arrow type."""
        dtype_str = str(dtype)
        mapping = {
            "int64": pa.int64(),
            "int32": pa.int32(),
            "int16": pa.int16(),
            "int8": pa.int8(),
            "uint64": pa.uint64(),
            "uint32": pa.uint32(),
            "uint16": pa.uint16(),
            "uint8": pa.uint8(),
            "float64": pa.float64(),
            "float32": pa.float32(),
            "bool": pa.bool_(),
            "string": pa.string(),
            "object": pa.string(),
        }
        if dtype_str in mapping:
            return mapping[dtype_str]
        # Fall back to Arrow's own NumPy-dtype mapping (datetime64, timedelta64,
        # ...) rather than silently defaulting to pa.string(), which would
        # stringify the column and corrupt a cast to e.g. datetime64[ns].
        try:
            return pa.from_numpy_dtype(np.dtype(dtype_str))
        except (pa.ArrowNotImplementedError, TypeError, ValueError) as err:
            raise NotImplementedError(
                f"Arrow-backed cast to dtype {dtype!r} is not supported"
            ) from err

    def _evaluate_case_when(self, node: Call) -> ArrayLike:
        """Evaluate case_when expression."""
        cases = node.kwargs.get("cases", ())
        otherwise_node: Any = node.kwargs.get("otherwise")

        # Get array length from first array in context
        arr_len = n_rows(self._arrays)

        otherwise = self.evaluate(otherwise_node)
        evaluated = [
            (_condition_of_rows(self.evaluate(c), arr_len), self.evaluate(v))
            for c, v in reversed(cases)
        ]

        planned = self._node_dtype(node)
        numbers = _type_of_mixed_numbers(
            planned, [otherwise, *(v for _, v in evaluated)]
        )
        if numbers is not None:
            otherwise = _as_numbers(otherwise, numbers)
            evaluated = [(c, _as_numbers(v, numbers)) for c, v in evaluated]
        times = arrow_type_of_times(planned)
        if times is not None:
            otherwise = _as_planned_time(otherwise, times)
            evaluated = [(c, _as_planned_time(v, times)) for c, v in evaluated]

        # Storage decides on the *values* (otherwise + branch values); the
        # conditions are selection vectors and adapt to the values' format.
        # Values built only from scalars become a new NumPy column, as eager
        # builds them. Values mixing formats go to eager pandas.
        values = [otherwise] + [v for _, v in evaluated]
        value_storage = self._input_storage(values)
        if value_storage == "mixed":
            return self._eager_node(node, "mixed NumPy/Arrow inputs")
        known = [v for v in values if not _is_missing(v)]
        if not known:
            return np.full(arr_len, None, dtype=object)
        texts = len(known) < len(values) and all(isinstance(v, str) for v in known)
        if value_storage == "arrow" or times is not None or texts:
            if planned is not None and planned.numpy_dtype == np.dtype("float64"):
                # (Arrow takes a float32 column and whole numbers as float32)
                otherwise = _as_float64(otherwise)
                evaluated = [(c, _as_float64(v)) for c, v in evaluated]
            result = _arrow_case_when(otherwise, evaluated, arr_len)
            if (
                planned is not None
                and planned.na_semantics == "nan"
                and pa.types.is_floating(result.type)
            ):
                # (a masked integer beside NaN is a float: missing is NaN)
                return np.asarray(copied_to_numpy(result, "values"))
            return result
        if not any(getattr(v, "tzinfo", None) is not None for v in known):
            # (NumPy has no times with a zone)
            otherwise = _coerce_temporal_scalar(otherwise)
            evaluated = [(c, _coerce_temporal_scalar(v)) for c, v in evaluated]
            known = [_coerce_temporal_scalar(v) for v in known]
        chosen = _numpy_case_when(otherwise, evaluated, known, arr_len)
        if isinstance(chosen, np.ndarray) and chosen.dtype.kind in "mM":
            # (a constant has a unit of its own)
            if planned is not None and planned.numpy_dtype is not None:
                return chosen.astype(planned.numpy_dtype, copy=False)
        return chosen

    def _evaluate_window(self, node: Call) -> ArrayLike:
        """
        Evaluate window function.

        A rank within partitions runs here (``grouped_rank``, one sort);
        other window functions fall back to pandas.
        """
        if self._schema is not None:
            shifted = shifted_in_groups(node, self._schema)
            if shifted is not None:
                return self.evaluate(shifted)
        ranked = self._partitioned_rank(node)
        if ranked is not None:
            return ranked
        inner = node.args[0]
        if (
            not node.kwargs.get("partition_by")
            and isinstance(inner, Call)
            and inner.function in ("rank", "dense_rank")
            and isinstance(inner.args[0], FieldRef)
        ):
            return self.evaluate(inner)  # (in one partition of all rows)
        windowed = self._partitioned_window(node)
        if windowed is not None:
            # (a lag or lead of a NumPy column gives a masked array)
            return extract_array(windowed)
        return self._eager_node(node, "window functions run in eager pandas")

    def _evaluate_may_be_first(self, node: Call) -> np.ndarray:
        """Which rows ``optimize/first_rows.py`` may drop before a sort."""
        from pandas.lazy.backends.numpy.first_of_groups import first_of_groups

        values, *keys = (self.evaluate(arg) for arg in node.args)
        return first_of_groups(values, keys, **node.kwargs)

    def _partitioned_window(self, node: Call) -> ArrayLike | None:
        """``row_number`` / ``count`` / ``sum`` / ``mean`` / ``min`` / ``max``
        / ``cum_sum`` / ``cum_min`` / ``cum_max`` / ``lag`` / ``lead``, the
        rolling statistics and ``ffill`` / ``bfill`` of a plain NumPy column
        over plain key columns, on the group-by's key
        codes (``backends/numpy/grouped_window.py``). None for any other
        shape."""
        from pandas.lazy.backends.numpy.grouped_window import (
            WINDOW_FUNCTIONS,
            grouped_window,
        )

        inner = node.args[0] if node.args else None
        partition_by = node.kwargs.get("partition_by", ())
        if not (
            isinstance(inner, Call)
            and inner.function in WINDOW_FUNCTIONS
            and len(inner.args) == 1
            and partition_by
        ):
            return None
        if inner.function in ("lag", "lead") and (
            inner.kwargs.get("default") is not None
            or not isinstance(inner.kwargs.get("n", 1), int)
        ):
            return None
        # (a row number reads only the keys)
        values = None if inner.function == "row_number" else self._column(inner.args[0])
        keys = [self._column(p) for p in partition_by]
        if any(key is None for key in keys) or (
            values is None and inner.function != "row_number"
        ):
            return None
        return grouped_window(
            inner.function,
            values,
            keys,
            n=inner.kwargs.get("n", 1),
            options=inner.kwargs,
        )

    def _column(self, node: IRNode) -> ArrayLike | None:
        """A window's column or partition key: a column as it is stored, an
        expression evaluated to a NumPy or Arrow one, a single value repeated;
        None otherwise."""
        if isinstance(node, FieldRef):
            return self._arrays.get(node.name)
        found = self.evaluate(node)
        n = n_rows(self._arrays)
        if isinstance(found, (np.ndarray, pa.Array, pa.ChunkedArray)):
            return found if len(found) == n else None
        if _is_one_value(found):  # (it is there in every row)
            return broadcast_scalar(found, n, self._node_dtype(node))
        return None

    def _partitioned_rank(self, node: Call) -> ArrayLike | None:
        """``col(v).rank(...).over(keys)`` of plain columns, as eager's
        ``groupby(keys).rank``: float64 in the value's storage. None for
        any other shape or a column type the kernel does not cover."""
        from pandas.lazy.backends.numpy.grouped_rank import grouped_rank

        inner = node.args[0] if node.args else None
        partition_by = node.kwargs.get("partition_by", ())
        if not (
            isinstance(inner, Call)
            and inner.function in ("rank", "dense_rank")
            and len(inner.args) == 1
            and isinstance(inner.args[0], FieldRef)
            and partition_by
            and all(isinstance(p, FieldRef) for p in partition_by)
        ):
            return None
        names = [inner.args[0].name, *(p.name for p in partition_by)]
        if not all(name in self._arrays for name in names):
            return None
        values = self._arrays[names[0]]
        method = "dense" if inner.function == "dense_rank" else "min"
        ranks = grouped_rank(
            values,
            [self._arrays[name] for name in names[1:]],
            method=inner.kwargs.get("method", method),
            ascending=inner.kwargs.get("ascending", True),
        )
        if ranks is None:
            return None
        if is_arrow_backed(values):
            return copied_to_arrow(ranks, "result", from_pandas=True)
        return ranks

    def _eager_node(self, node: Call, reason: str) -> ArrayLike:
        """Evaluate a whole IR subtree with eager pandas over the input columns.

        Columns are wrapped in their planned type, which decides what a comparison
        with a missing value gives; the result is taken back in whatever format
        pandas produced.
        """
        import pandas as pd
        from pandas.api.extensions import ExtensionArray

        record_fallback(getattr(node, "function", type(node).__name__), reason)
        fields = self._schema.fields if self._schema is not None else {}
        read = _columns_read(node)
        if read is None or not read & self._arrays.keys():
            read = set(self._arrays)
        columns = {}
        for name in self._arrays:
            if name not in read:
                continue
            arr = self._arrays[name]
            dtype = fields.get(name)
            if dtype is not None and dtype.is_string():
                arr = _decoded(arr)
            columns[name] = array_to_pandas(arr, dtype)
        result = Evaluator(frame_of_arrays(columns)).evaluate(node)
        if isinstance(result, (pd.Series, ExtensionArray)):
            # (a lag or lead gives a bare masked array)
            return extract_array(result)
        return result

    def _evaluate_row_number(self, arr: ArrayLike) -> np.ndarray:
        """Evaluate row_number: a new int64 column (NumPy, as eager builds it)."""
        return np.arange(1, len(arr) + 1)

    def _evaluate_row_index(
        self, offset: int, backend: Literal["arrow", "numpy"]
    ) -> np.ndarray:
        """Evaluate row_index: a new int64 column (NumPy, as eager builds it)."""
        if not self._arrays:
            return np.array([], dtype=np.int64)

        length = n_rows(self._arrays)
        return np.arange(offset, offset + length, dtype=np.int64)

    def _evaluate_cumulative(self, arr: ArrayLike, agg: str) -> ArrayLike:
        """Evaluate cumulative operation (cumsum, cummin, cummax, cummean, cumprod).

        Dispatches to the registered per-backend kernels (preserving the input
        backend) instead of a bespoke inline implementation. Both honour pandas
        skipna semantics -- skip the missing value in the running accumulation
        but keep it (NaN/null) at that row: the NumPy kernels handle float NaN,
        and the Arrow kernels use skip_nulls=True (verified to keep the null at
        position, matching pandas). The previous inline code used plain
        np.cumsum / pc.cumulative_* with NaN-propagation, diverging from pandas.
        """
        backend: Literal["arrow", "numpy"] = (
            "arrow" if is_arrow_backed(arr) else "numpy"
        )
        kernel = get_kernel(f"cumulative_{agg}", backend)
        if kernel is None:
            raise NotImplementedError(f"cumulative_{agg} has no {backend} kernel")
        return kernel(arr)

    # =========================================================================
    # NumExpr Expression Fusion
    # =========================================================================

    def _should_try_numexpr(self, node: Call) -> bool:
        """Check if NumExpr fusion should be attempted for this node."""
        if not self._use_numexpr:
            return False

        # Only worthwhile for large arrays, and not beside other threads of the engine:
        # NumExpr with threads of its own runs one expression at a time in a process
        if self._array_size < _NUMEXPR_MIN_ELEMENTS or on_engine_thread():
            return False

        # Storage decides: NumExpr only ever sees NumPy columns. A mixed frame
        # can still fuse an expression over its NumPy columns;
        # can_fuse_expression rejects any FieldRef that is not NumPy.
        return any(isinstance(arr, np.ndarray) for arr in dict.values(self._arrays))

    def _try_numexpr_fusion(self, node: Call) -> ArrayLike | None:
        """
        Try to evaluate expression using NumExpr fusion.

        Returns None if fusion is not possible or not beneficial.
        """
        try:
            from pandas.lazy.backends.numexpr_fusion import (
                can_fuse_expression,
                fuse_expression,
            )
        except ImportError:
            return None

        # Check if expression can be fused
        if not can_fuse_expression(node, self._arrays):
            return None

        try:
            return fuse_expression(node, self._arrays)
        except (ValueError, TypeError, KeyError):
            # Fusion failed - fall back to regular evaluation
            return None

    # =========================================================================
    # NumPy ufuncs into a reused array
    # =========================================================================

    # Operations that return boolean
    _BOOLEAN_OPS = frozenset(
        {
            "equal",
            "not_equal",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "and_",
            "or_",
            "invert",
        }
    )

    def _is_ephemeral(self, node: IRNode) -> bool:
        """Whether evaluating ``node`` yields a freshly-owned array.

        A ``Call``/``Cast`` produces a single-use intermediate that is safe to
        overwrite in place; a ``FieldRef`` returns a shared source column that
        must never be mutated. ``Alias`` is transparent. Anything else (e.g.
        ``Literal``, and a repeated node) is treated as non-ephemeral
        (conservative = safe).
        """

        node = unaliased(node)
        return isinstance(node, (Call, Cast)) and id(node) not in self._kept

    def _is_of_column(self, arr: np.ndarray) -> bool:
        """Whether ``arr`` is a column or the value of a repeated node, or a view of
        one: a call that has nothing to change (a forward fill of integers) returns
        its input."""
        return any(
            isinstance(column, np.ndarray) and np.may_share_memory(arr, column)
            for column in chain(dict.values(self._arrays), self._kept.values())
        )

    def _try_ufunc(
        self, func: str, args: list[Any], nodes: tuple[IRNode, ...]
    ) -> ArrayLike | None:
        """``func`` by its NumPy ufunc, written into the first argument that was
        computed for this call alone and has the type of the result (never into a
        column); None if a ufunc does not give pandas' result."""
        ufunc = UFUNCS.get(func)
        if ufunc is None:
            return None

        # Check if all args are numpy arrays or scalars
        numpy_args: list[Any] = []
        size = None
        dt_unit = None
        for arg in args:
            if isinstance(arg, np.ndarray):
                numpy_args.append(arg)
                if size is None:
                    size = len(arg)
                if arg.dtype.kind == "M":
                    dt_unit = np.datetime_data(arg.dtype)[0]
            elif isinstance(arg, (int, float, bool)):
                numpy_args.append(arg)
            elif isinstance(arg, (np.datetime64, _Timestamp())):
                numpy_args.append(arg)  # resolved against the array unit below
            else:
                # Unsupported type
                return None

        if any(isinstance(a, (np.datetime64, _Timestamp())) for a in numpy_args):
            # tz-naive datetime literal against a datetime64 column: compare
            # in the column's unit when the literal converts exactly (else a
            # whole-column unit cast, or pandas' slower Timestamp path)
            if dt_unit is None or func not in self._BOOLEAN_OPS:
                return None
            conv = []
            for a in numpy_args:
                if isinstance(a, (np.datetime64, _Timestamp())):
                    a = held_by(a, np.dtype(f"M8[{dt_unit}]"))
                    if a is None:
                        return None  # left to the general comparison
                conv.append(a)
            numpy_args = conv

        if size is None:
            return None
        times = {a.dtype for a in numpy_args if getattr(a, "dtype", None) is not None}
        if len(times) > 1 and func in self._BOOLEAN_OPS and dt_unit is not None:
            # of different units: NumPy may not hold one in the unit of the other
            return None

        # Determine output dtype
        if func in self._BOOLEAN_OPS:
            out_dtype = np.dtype(np.bool_)
        else:
            out_dtype = np.result_type(
                *[a for a in numpy_args if isinstance(a, np.ndarray)]
            )

        out = None
        long = size >= _REUSED_ARRAY_MIN_ROWS
        for arg, node in zip(args, nodes, strict=True):
            if (
                long
                and self._is_ephemeral(node)
                and isinstance(arg, np.ndarray)
                and arg.dtype == out_dtype
                and arg.shape == (size,)
                and not self._is_of_column(arg)
            ):
                out = arg
                break
        if out is None:
            out = np.empty(size, dtype=out_dtype)

        try:
            return _parallel_ufunc(ufunc, numpy_args, out)
        except (TypeError, ValueError, ArithmeticError):
            # Some edge cases may fail (ArithmeticError: a Decimal beside NaN)
            return None
