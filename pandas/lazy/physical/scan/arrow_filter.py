"""Predicates as filters for Arrow's reader of datasets."""

from __future__ import annotations

from dataclasses import (
    dataclass,
)
from datetime import (
    datetime,
    timedelta,
)
from decimal import Decimal
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._config import is_nan_na

from pandas._libs.tslibs import (
    NaT,
    Timestamp,
)

from pandas.core.dtypes.dtypes import DatetimeTZDtype

from pandas.lazy.backends.arrow.core import (
    time_set,
    time_test,
    with_both_zeros,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal as IRLiteral,
    unaliased,
)
from pandas.lazy.physical.scan.arrays import (
    masked_arrow_type,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import (
        Schema,
    )

# Comparisons pushed into the Arrow dataset filter
_ARROW_COMPARISONS = {
    "greater": pc.greater,
    "greater_equal": pc.greater_equal,
    "less": pc.less,
    "less_equal": pc.less_equal,
    "equal": pc.equal,
    "not_equal": pc.not_equal,
}


@dataclass
class ArrowFilter:
    """Predicates on the columns of ``schema``, as read with ``dtype_backend``, as
    filters that keep the rows that eager pandas keeps."""

    schema: Schema
    dtype_backend: str | None
    # The types in the files, for a constant beside a column of Decimal objects
    # (without them, such a comparison gets no filter)
    file_schema: Callable[[], pa.Schema] | None = None

    def of(self, predicate: Expr) -> pc.Expression | None:
        """The filter for ``predicate``; None if Arrow has none, or it reads no
        column."""
        expr = self._converted(predicate._ir)
        return expr if isinstance(expr, pc.Expression) else None

    def _converted(self, ir: IRNode, negated: bool = False) -> Any:
        """Convert an IR predicate to a PyArrow compute expression.

        The filter keeps rows where the expression is True, so null acts as
        False. For a column with eager NaN semantics (see ``_nan_semantics``)
        that matches eager under an even number of inversions, because AND/OR
        are monotone; there the raw comparison is kept, which lets Arrow prune
        row groups by their statistics. ``!=`` is True for a missing value in
        eager, and under an inversion a leaf must be False rather than null
        before it is inverted, so those leaves are rewritten.
        """
        if isinstance(ir, FieldRef):
            return pc.field(ir.name)

        if isinstance(ir, IRLiteral):
            return ir.value

        if not isinstance(ir, Call):
            return None

        func = ir.function
        if func in _ARROW_COMPARISONS and len(ir.args) == 2:
            return self._compared(ir, negated)
        if func in ("and_", "or_") and len(ir.args) == 2:
            left = self._converted(ir.args[0], negated)
            right = self._converted(ir.args[1], negated)
            if left is None or right is None:
                return None
            combine = pc.and_kleene if func == "and_" else pc.or_kleene
            return combine(left, right)
        if func == "invert" and len(ir.args) == 1:
            arg = self._converted(ir.args[0], not negated)
            return None if arg is None else pc.invert(arg)
        if func in ("is_null", "is_not_null") and len(ir.args) == 1:
            return self._null_test(ir)
        if func == "isin" and len(ir.args) >= 1:
            return self._membership(ir, negated)
        if func in ("str_startswith", "str_endswith", "str_contains") and ir.args:
            return self._text_test(ir, negated)
        return None

    def _compared(self, ir: Call, negated: bool) -> pc.Expression | None:
        """A comparison, with the answer that eager gives for a missing value."""
        func = ir.function
        sides = [unaliased(arg) for arg in ir.args]
        if any(_is_text(side) for side in sides):
            read = self._text_as_time(sides)
            if read is not None:
                sides = read
                ir = Call(func, tuple(sides), ir.kwargs, ir.is_aggregate)
            elif not all(_is_text(side) or self._holds_text(side) for side in sides):
                # Arrow has no such comparison: the engine's own gives eager's
                # answer or its error
                return None
        if any(map(self._holds_decimals, sides)):
            exact = self._beside_decimals(sides)
            if exact is None:
                return None
            ir = Call(func, tuple(exact), ir.kwargs, ir.is_aggregate)
            expr = self._comparison(func, *ir.args)
        elif any(map(_is_time, sides)):
            expr = self._time_test(ir, sides[0], sides[1])
        elif len({kind for kind in map(self._time_type, sides) if kind}) > 1:
            return None  # (Arrow may not hold one in the unit of the other)
        else:
            expr = self._comparison(func, *ir.args)
        if expr is None:
            return None
        nan_fields = self._nan_fields(ir)
        if nan_fields and func == "not_equal":
            for name in nan_fields:
                expr = pc.or_kleene(expr, pc.is_null(pc.field(name), nan_is_null=True))
            return expr
        if negated or func == "not_equal":
            # a NaN in a masked float column is a missing value: the
            # comparison is null there, not True
            for name in self._masked_float_fields(ir):
                expr = pc.if_else(
                    pc.is_nan(pc.field(name)), pa.scalar(None, pa.bool_()), expr
                )
        return self._two_valued(expr, ir, negated)

    def _null_test(self, ir: Call) -> pc.Expression | None:
        arg = self._converted(ir.args[0])
        if arg is None:
            return None
        target = ir.args[0]
        # eager's isna counts a float NaN as missing; Arrow keeps NaN valid
        nan_is_null = (
            isinstance(target, FieldRef)
            and self._nan_semantics(target.name)
            and self._is_float(target.name)
        ) or bool(self._masked_float_fields(ir))
        expr = pc.is_null(arg, nan_is_null=nan_is_null)
        return pc.invert(expr) if ir.function == "is_not_null" else expr

    def _membership(self, ir: Call, negated: bool) -> pc.Expression | None:
        col = self._converted(ir.args[0])
        # Values can be in args[1] or kwargs["values"]
        values: Any = ir.args[1] if len(ir.args) > 1 else ir.kwargs.get("values")
        if col is None or values is None:
            return None
        target = ir.args[0]
        if self._holds_decimals(target):
            objects = self._of_objects(target)
            held = self._decimal_type(target)
            exact = [_as_decimal(value, objects, held) for value in values]
            if None not in exact:
                values = exact
            elif objects or any(isinstance(value, Decimal) for value in values):
                return None
        stored = self._time_type(target)
        value_set = None if stored is None else time_set(list(values), stored)
        if value_set is None:
            if any(map(_has_nanoseconds, values)):
                return None
            try:
                value_set = pa.array(list(values))
            except (TypeError, ValueError):
                # Cannot convert values to Arrow, fall back
                return None
        if not isinstance(target, FieldRef):
            if any(value == 0 for value in value_set.to_pylist()):
                return None  # (0.0 and -0.0, see with_both_zeros)
        elif self._is_float(target.name):
            kind = self.schema.fields[target.name].numpy_dtype
            value_set = with_both_zeros(value_set, pa.from_numpy_dtype(kind))
        return self._two_valued(pc.is_in(col, value_set=value_set), ir, negated)

    def _text_test(self, ir: Call, negated: bool) -> pc.Expression | None:
        func = ir.function
        col = self._converted(ir.args[0])
        key = {
            "str_startswith": "prefix",
            "str_endswith": "suffix",
            "str_contains": "pattern",
        }[func]
        arg = ir.args[1] if len(ir.args) > 1 else ir.kwargs.get(key)
        # Extract value if it's a Literal
        value = arg.value if isinstance(arg, IRLiteral) else arg
        if col is None or not isinstance(value, str):
            return None
        if self._is_categorical(ir.args[0]):
            return None  # Arrow has no text kernel for a dictionary
        if func == "str_startswith":
            expr = pc.starts_with(col, value)
        elif func == "str_endswith":
            expr = pc.ends_with(col, value)
        else:
            # Expr.str.contains defaults to REGEX semantics (pandas
            # str.contains), but pc.match_substring is LITERAL — a
            # regex pattern pushed as a literal silently filters
            # everything out (TPC-H q16's 'Customer.*Complaints'
            # matched 0 rows through a scan). Push down only when
            # the match is literal-safe; otherwise leave the filter
            # in-engine where the regex kernel evaluates it.
            regex = ir.kwargs.get("regex", True)
            if regex and set(".^$*+?{}[]\\|()") & set(value):
                return None
            expr = pc.match_substring(col, value)
        return self._two_valued(expr, ir, negated)

    def _comparison(self, func: str, *args: IRNode) -> pc.Expression | None:
        left, right = map(self._converted, args)
        if left is None or right is None:
            return None
        if any(map(self._is_masked_single, args)):
            # a Python float beside a ``Float32`` column is one of single precision
            left, right = (
                pa.scalar(side, pa.float32()) if type(side) is float else side
                for side in (left, right)
            )
        if not isinstance(left, pc.Expression):
            if not isinstance(right, pc.Expression):
                return None
            left = pc.scalar(left)  # (Arrow looks at the first one only)
        return _ARROW_COMPARISONS[func](left, right)

    def _holds_decimals(self, ir: IRNode) -> bool:
        """Whether ``ir`` is a column of decimals: Arrow's, or Decimal objects."""
        dtype = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        if dtype is None:
            return False
        if dtype.arrow_type is not None:
            return pa.types.is_decimal(dtype.arrow_type)
        return dtype.objects == "decimal"

    def _of_objects(self, ir: IRNode) -> bool:
        """Whether ``ir`` is a column of Decimal objects in eager pandas, which
        compare exactly, and not with every number."""
        if not isinstance(ir, FieldRef):
            return False
        return self._holds_decimals(ir) and self.schema[ir.name].arrow_type is None

    def _beside_decimals(self, sides: list[IRNode]) -> list[IRNode] | None:
        """``sides`` with a constant as Arrow compares it exactly with the column of
        decimals beside it. None where Arrow would not answer as the Decimal objects
        of eager pandas do: it rounds a decimal beside a float. None too for a Decimal
        that the column's type does not hold."""
        objects = any(map(self._of_objects, sides))
        stored = [
            self._decimal_type(side) if self._holds_decimals(side) else None
            for side in sides
        ]
        out = []
        for side, other in zip(sides, stored[::-1], strict=True):
            if isinstance(side, IRLiteral):
                value = _as_decimal(side.value, objects, other)
                if value is not None:
                    side = IRLiteral(value)
                elif objects or isinstance(side.value, Decimal):
                    # (digits that the column does not hold: the dataset filter of
                    # Arrow before 22 compares as if the places were the same)
                    return None
            elif objects and not self._of_objects(side):
                return None
            out.append(side)
        left, right = stored
        if left is not None and right is not None and left.scale != right.scale:
            # (Arrow may have no type for both, and the dataset filter of Arrow
            # before 22 compares them as if the places were the same)
            return None
        return out

    def _decimal_type(self, ir: IRNode) -> pa.DataType | None:
        """The Arrow type of a column of decimals, if it is known."""
        assert isinstance(ir, FieldRef)
        held = self.schema[ir.name].arrow_type
        if held is not None or self.file_schema is None:
            return held
        types = self.file_schema()
        at = types.get_field_index(ir.name)
        kind = types.field(at).type if at >= 0 else None
        return kind if kind is not None and pa.types.is_decimal(kind) else None

    def _text_as_time(self, sides: list[IRNode]) -> list[IRNode] | None:
        """``sides`` with a date written as text as the time that eager pandas
        reads beside a ``datetime64`` column (``df["t"] >= "2023-03-01"``); None
        if they are not that."""
        column, text = sides if _is_text(sides[1]) else sides[::-1]
        dt = (
            self.schema.fields.get(column.name)
            if isinstance(column, FieldRef)
            else None
        )
        if (
            dt is None
            or dt.arrow_type is not None
            or dt.pandas_dtype is not None
            or dt.numpy_dtype is None
            or dt.numpy_dtype.kind != "M"
        ):
            return None
        assert isinstance(text, IRLiteral)
        try:
            time = Timestamp(text.value)
        except ValueError:
            return None
        if time is NaT or time.tzinfo is not None:
            return None
        read = IRLiteral(time)
        return [column, read] if _is_text(sides[1]) else [read, column]

    def _holds_text(self, ir: IRNode) -> bool:
        """Whether ``ir`` is a column that a text can be compared with."""
        dt = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        if dt is None:
            return not isinstance(ir, FieldRef)  # (a call: as before)
        kind = dt.arrow_type
        if kind is None:
            # (a column of objects is one of dates, decimals or lists in a file)
            return dt.is_string()
        return (
            pa.types.is_string(kind)
            or pa.types.is_large_string(kind)
            or pa.types.is_dictionary(kind)
        )

    def _is_masked_single(self, ir: IRNode) -> bool:
        dt = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        kind = None if dt is None else masked_arrow_type(dt)
        return kind is not None and pa.types.is_float32(kind)

    def _time_test(self, ir: Call, left: IRNode, right: IRNode) -> pc.Expression | None:
        """The comparison ``ir`` with a constant time, exact in a column of any
        unit."""
        first = isinstance(right, IRLiteral)
        column, time = (left, right) if first else (right, left)
        assert isinstance(time, IRLiteral)
        stored = self._time_type(column)
        found = None
        if stored is not None:
            found = time_test(ir.function, stored, time.value, first)
        if found is not None:
            return _ARROW_COMPARISONS[found[0]](self._converted(column), found[1])
        # (Arrow takes a Timestamp by its microseconds)
        if _has_nanoseconds(time.value):
            return None
        return self._comparison(ir.function, left, right)

    def _time_type(self, ir: IRNode) -> pa.DataType | None:
        """The Arrow type of a column of times or of spans of time."""
        dt = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        if dt is None:
            return None
        if dt.arrow_type is not None:
            kind = dt.arrow_type
        elif isinstance(dt.pandas_dtype, DatetimeTZDtype):
            return pa.timestamp(dt.pandas_dtype.unit, "UTC")
        elif dt.numpy_dtype is not None and dt.numpy_dtype.kind in "mM":
            kind = pa.from_numpy_dtype(dt.numpy_dtype)
        else:
            return None
        is_time = pa.types.is_timestamp(kind) or pa.types.is_duration(kind)
        return kind if is_time else None

    def _two_valued(self, expr: Any, ir: Call, negated: bool) -> Any:
        """``expr`` with a missing value as False where eager has no null.

        Only needed under an inversion: elsewhere a null result is already
        dropped by the filter, as eager's False would be.
        """
        if negated and self._nan_fields(ir):
            return pc.coalesce(expr, False)
        return expr

    def _nan_semantics(self, name: str) -> bool:
        """Whether eager reads column ``name`` with NaN-like missing values.

        A NumPy float, datetime, object or ``str`` column holds NaN/NaT, which
        compares False (and ``!=`` True) and so drops out of a filter only
        where the comparison is False. The Arrow filter sees those rows as
        null instead. A masked or Arrow column compares as Kleene null, which
        a pandas boolean filter also treats as False, so Arrow's semantics are
        eager's there. (``numpy_nullable`` leaves times and objects in NumPy.)
        """
        dt = self.schema.fields.get(name)
        if dt is None or self.dtype_backend == "pyarrow":
            return self.dtype_backend is None
        return dt.na_semantics == "nan"

    def _is_categorical(self, ir: IRNode) -> bool:
        """Whether ``ir`` is a column read as an Arrow dictionary."""
        dt = self.schema.fields.get(ir.name) if isinstance(ir, FieldRef) else None
        return (
            dt is not None
            and dt.arrow_type is not None
            and pa.types.is_dictionary(dt.arrow_type)
        )

    def _nan_fields(self, ir: Call) -> list[str]:
        """The NaN-semantics columns a leaf predicate's arguments reference."""
        return [
            a.name
            for a in ir.args
            if isinstance(a, FieldRef) and self._nan_semantics(a.name)
        ]

    def _masked_float_fields(self, ir: Call) -> list[str]:
        """The masked float columns (``Float64``) a leaf predicate's
        arguments reference, unless a NaN is kept apart from a missing
        value (``future.distinguish_nan_and_na``)."""
        if not is_nan_na():
            return []
        out = []
        for arg in ir.args:
            dt = self.schema.fields.get(arg.name) if isinstance(arg, FieldRef) else None
            kind = None if dt is None else masked_arrow_type(dt)
            if kind is not None and pa.types.is_floating(kind):
                out.append(cast("FieldRef", arg).name)
        return out

    def _is_float(self, name: str) -> bool:
        dt = self.schema.fields.get(name)
        return (
            dt is not None
            and dt.numpy_dtype is not None
            and np.dtype(dt.numpy_dtype).kind == "f"
        )


def _as_decimal(value: object, objects: bool, stored: pa.DataType | None) -> object:
    """``value`` as Arrow takes it beside a column of decimals of type ``stored``;
    None for a value that Arrow would compare otherwise than Decimal objects do.
    ``objects``: the column is one of objects in eager pandas."""
    # (a Decimal does not compare with a NumPy integer)
    if isinstance(value, (int, bool) if objects else (int, bool, np.integer)):
        value = Decimal(int(value))
    if not isinstance(value, Decimal) or not value.is_finite() or stored is None:
        return None
    _, digits, exponent = value.normalize().as_tuple()
    assert isinstance(exponent, int)
    whole = len(digits) + exponent if value else 0
    if -exponent > stored.scale or whole > stored.precision - stored.scale:
        # digits that the column does not hold: Arrow may have no type for both
        return None
    return pa.scalar(value, stored)


def _is_text(ir: IRNode) -> bool:
    return isinstance(ir, IRLiteral) and isinstance(ir.value, str)


def _is_time(ir: IRNode) -> bool:
    return isinstance(ir, IRLiteral) and isinstance(
        ir.value, (datetime, timedelta, np.datetime64, np.timedelta64)
    )


def _has_nanoseconds(value: object) -> bool:
    return bool(getattr(value, "nanosecond", 0) or getattr(value, "nanoseconds", 0))
