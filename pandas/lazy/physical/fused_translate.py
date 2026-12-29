"""Plan-time translation of filter + project + aggregate onto the fused
kernel's ``FusedAggSpec`` (see ``physical/fused.py``).

``translate(fused, agg)`` returns the spec, or None when any part of the
shape is not the kernel's: the operators then run as planned.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.backends.arrow.views import viewed_dtype
from pandas.lazy.expr_props import split_conjuncts
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.physical import bounds
from pandas.lazy.physical.fused import FusedAggSpec

if TYPE_CHECKING:
    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.fused import (
        FusedOperation,
        PhysicalFusedPipeline,
    )
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate


# Kernel aggregate kinds: (out_name, kind, col_a, col_b, col_c).
_SUM = 0  # sum(a)
_SUM_PRODUCT = 1  # sum(a * b)
_COUNT = 2
_MIN = 3
_MAX = 4
_SUM_MINUS = 5  # sum(a * (1 - b))
_SUM_MINUS_PLUS = 6  # sum(a * (1 - b) * (1 + c))

_COMPARISONS = {
    "greater_equal": "ge",
    "greater": "gt",
    "less_equal": "le",
    "less": "lt",
    "equal": "eq",
}
_FLIPPED = {"ge": "le", "gt": "lt", "le": "ge", "lt": "gt", "eq": "eq"}


def _column_dtypes(
    fused: PhysicalFusedPipeline,
) -> tuple[dict[str, str], dict[str, Any]]:
    """``(kinds, plain)``: the NumPy kind of each input column that has
    one, and the dtype of each column whose values the kernel can read: a
    plain NumPy one (NaN semantics: its values are all there is), or an Arrow
    one of a type with a view (whether it has missing values shows later)."""
    kinds: dict[str, str] = {}
    plain: dict[str, Any] = {}
    schema = fused.input.output_schema
    for name in schema.names:
        lazy_dtype = schema[name]
        dt = getattr(lazy_dtype, "numpy_dtype", None)
        if dt is not None:
            dt = np.dtype(dt)
            kinds[name] = dt.kind
            if lazy_dtype.arrow_type is None and lazy_dtype.na_semantics == "nan":
                plain[name] = dt
        viewed = viewed_dtype(lazy_dtype.arrow_type)
        if viewed is not None:
            kinds[name] = viewed.kind
            plain[name] = viewed
    return kinds, plain


def _literal_value(ir: IRNode) -> tuple[Any] | None:
    """``(value,)`` of a number or datetime literal, else None."""
    if not isinstance(ir, Literal):
        return None
    v = ir.value
    if isinstance(v, (bool, np.bool_)) or v is None:
        return None
    if hasattr(v, "tz") or isinstance(
        v, (int, float, np.integer, np.floating, np.datetime64)
    ):
        return (v,)
    return None


def _is_one(ir: IRNode) -> bool:
    return isinstance(ir, Literal) and ir.value == 1


def _one_minus(x: IRNode) -> str | None:
    """The column ``F`` of ``1 - F``."""
    if (
        isinstance(x, Call)
        and x.function == "subtract"
        and len(x.args) == 2
        and _is_one(x.args[0])
        and isinstance(x.args[1], FieldRef)
    ):
        return x.args[1].name
    return None


def _one_plus(x: Any) -> str | None:
    """The column ``F`` of ``1 + F`` or ``F + 1``."""
    if isinstance(x, Call) and x.function == "add" and len(x.args) == 2:
        a0, a1 = x.args
        if _is_one(a0) and isinstance(a1, FieldRef):
            return a1.name
        if _is_one(a1) and isinstance(a0, FieldRef):
            return a0.name
    return None


def _classify(a: IRNode) -> tuple[Any, ...] | None:
    """An aggregate's argument as ``(kind, col_a, col_b, col_c)``: a column,
    a product of two columns, ``F * (1 - F)`` or that times ``(1 + F)``."""
    if isinstance(a, FieldRef):
        return (_SUM, a.name, None, None)
    if not (isinstance(a, Call) and a.function == "multiply"):
        return None
    if len(a.args) != 2:
        return None
    x, y = a.args
    if isinstance(x, FieldRef) and isinstance(y, FieldRef):
        return (_SUM_PRODUCT, x.name, y.name, None)
    if isinstance(x, FieldRef) and _one_minus(y) is not None:
        return (_SUM_MINUS, x.name, _one_minus(y), None)
    if isinstance(y, FieldRef) and _one_minus(x) is not None:
        return (_SUM_MINUS, y.name, _one_minus(x), None)
    # (F * (1-F)) * (1+F) in either nesting order
    inner, outer = (x, y) if isinstance(x, Call) else (y, x)
    if (
        isinstance(inner, Call)
        and inner.function == "multiply"
        and len(inner.args) == 2
    ):
        sub = _classify(inner)
        if sub is not None and sub[0] == _SUM_MINUS:
            cc = _one_plus(outer)
            if cc is not None:
                return (_SUM_MINUS_PLUS, sub[1], sub[2], cc)
    return None


class _Translation:
    """The spec under construction: the columns in scope after each
    projection, and the range each filtered column is held to."""

    def __init__(self, fused: PhysicalFusedPipeline) -> None:
        self.spec = FusedAggSpec()
        self.col_kinds, self.col_dtypes = _column_dtypes(fused)
        self.env: dict[str, Any] = {}
        self.i64_ranges: dict[str, tuple[Any, Any]] = {}
        self.f64_ranges: dict[str, tuple[Any, Any]] = {}

    def resolve(self, ir: IRNode) -> IRNode:
        """``ir`` over the scan's columns: projected names are replaced by
        what they stand for."""
        if isinstance(ir, Alias):
            return self.resolve(ir.arg)
        if isinstance(ir, FieldRef):
            return self.env.get(ir.name, ir)
        if isinstance(ir, Call):
            return Call(ir.function, tuple(self.resolve(a) for a in ir.args))
        return ir

    def _add_range(self, col_ir: IRNode, op: str, val: tuple[Any, ...]) -> bool:
        # A predicate becomes a closed range of the column's stored values
        # only where that is exact for the column's dtype (bounds.py):
        # `l_quantity < 24` over float64 is a float range, a float32 column
        # compares in float32, a datetime bound is in the column's unit.
        if not isinstance(col_ir, FieldRef):
            return False
        name = col_ir.name
        dtype = self.col_dtypes.get(name)
        if dtype is None:
            return False
        rng = bounds.closed_range(dtype, op, val[0])
        if rng is None:
            return False
        ranges = self.f64_ranges if dtype.kind == "f" else self.i64_ranges
        current: Any = ranges.get(name, bounds.unbounded(dtype))
        ranges[name] = bounds.intersect(current, rng)
        return True

    def add_filter(self, op: FusedOperation) -> bool:
        pred = getattr(op, "predicate", None)
        if pred is None:
            pred = getattr(op, "expr", None)
        if pred is None:
            return False
        for c in split_conjuncts(self.resolve(pred._ir)):
            if not (isinstance(c, Call) and len(c.args) == 2):
                return False
            a, b = c.args
            cmp = _COMPARISONS.get(c.function)
            if cmp is None:
                return False
            va, vb = _literal_value(a), _literal_value(b)
            if vb is not None and not isinstance(a, Literal):
                if not self._add_range(a, cmp, vb):
                    return False
            elif va is not None and not isinstance(b, Literal):
                if not self._add_range(b, _FLIPPED[cmp], va):
                    return False
            else:
                return False
        return True

    def add_project(self, op: FusedOperation) -> None:
        new_env = {}
        for e in op.exprs or ():
            ir = e._ir
            name = extract_output_name(e)
            ir = unaliased(ir)
            new_env[name] = self.resolve(ir)
        self.env = new_env

    def add_group_keys(self, agg: PhysicalHashAggregate) -> bool:
        for g in agg.group_by:
            g_ir = unaliased(self.resolve(g._ir))
            if not isinstance(g_ir, FieldRef):
                return False
            self.spec.group_cols.append(g_ir.name)
            self.spec.group_names.append(extract_output_name(g))
        return True

    def add_aggregate(self, e: Expr) -> bool:
        spec = self.spec
        out_name = extract_output_name(e)
        if out_name.startswith("__fused_"):
            # the prefix of this path's own helper columns
            return False
        ir = unaliased(e._ir)
        if not (isinstance(ir, Call) and ir.is_aggregate and ir.args):
            return False
        fn = ir.function
        arg = self.resolve(ir.args[0])
        cls = _classify(arg)
        if fn == "count":
            # count(col) excludes nulls; remember the counted column so the
            # kernel can fall back when it actually contains NaNs (a bare
            # count()/count(*) or count(expr) keeps the row-count path).
            if cls is not None and cls[0] == _SUM:
                count_col = cls[1]
            elif isinstance(arg, Literal) and arg.value is not None:
                # a constant is counted once per kept row
                count_col = None
            else:
                # count(expr) counts the rows where expr is not missing,
                # which the kernel cannot tell for a computed value
                return False
            spec.aggs.append((out_name, _COUNT, count_col, None, None))
        elif fn == "sum":
            if cls is None:
                return False
            kind, ca, cb, cc = cls
            spec.aggs.append((out_name, kind, ca, cb, cc))
        elif fn in ("min", "max"):
            if cls is None or cls[0] != _SUM:
                return False
            kind = _MIN if fn == "min" else _MAX
            spec.aggs.append((out_name, kind, cls[1], None, None))
        elif fn == "mean":
            if cls is None or cls[0] != _SUM:
                return False
            s_slot = len(spec.aggs)
            spec.aggs.append((f"__fused_sum_{out_name}", _SUM, cls[1], None, None))
            c_slot = len(spec.aggs)
            spec.aggs.append((f"__fused_cnt_{out_name}", _COUNT, None, None, None))
            spec.mean_outs[out_name] = (s_slot, c_slot)
        else:
            return False
        return True

    def finish(self) -> FusedAggSpec | None:
        spec = self.spec
        for name, (lo, hi) in self.i64_ranges.items():
            if lo > hi:
                lo, hi = bounds.EMPTY_I64
            spec.i64_preds.append((name, lo, hi, self.col_dtypes[name]))
        for name, (lo, hi) in self.f64_ranges.items():
            spec.f64_preds.append((name, lo, hi, self.col_dtypes[name]))
        if not spec.aggs:
            return None
        if not spec.group_cols and any(
            a[1] in (_SUM_MINUS, _SUM_MINUS_PLUS) for a in spec.aggs
        ):
            return None  # product-minus forms only in the grouped kernel
        if spec.group_cols and any(
            self.col_kinds.get(g) not in (None, "O", "U") for g in spec.group_cols
        ):
            # Grouped fusion only for string keys, which run on their
            # one-byte code buffers (q1's returnflag/linestatus: 331 -> 148
            # ms at SF-1). Numeric keys stay on the coded / direct-address
            # paths: measured losses when fused (q15 69 -> 77 ms, q20
            # 231 -> 263 ms), since their code spaces are large and the
            # per-row scatter can't vectorize.
            return None
        return spec


def translate(fused: PhysicalFusedPipeline, agg: Any) -> FusedAggSpec | None:
    """The fused-kernel spec of ``agg`` over the filters and projections of
    ``fused``, or None when the kernel cannot run them."""
    work = _Translation(fused)
    for op in fused.operations:
        if op.op_type == "filter":
            if not work.add_filter(op):
                return None
        elif op.op_type == "project":
            work.add_project(op)
        else:
            return None  # limit etc: not fusable
    if not work.add_group_keys(agg):
        return None
    for e in agg.agg_exprs:
        if not work.add_aggregate(e):
            return None
    return work.finish()
