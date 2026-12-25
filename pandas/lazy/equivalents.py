"""
Calls that both evaluators compute as other calls.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.ir import (
    Call,
    Cast,
    Literal,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )


def filled_in_common_type(node: Call, schema: Schema) -> Call:
    """``fill_null`` or ``coalesce`` of integers and floats, with each column in the
    type of the result: a nullable column of integers takes no fraction."""
    planned = infer_expr_dtype(node, schema)
    if planned.numpy_dtype is None or np.dtype(planned.numpy_dtype).kind != "f":
        return node
    args = tuple(
        Cast(arg, planned.to_pandas_dtype())
        if not isinstance(arg, Literal)
        and infer_expr_dtype(arg, schema).to_pandas_dtype() != planned.to_pandas_dtype()
        else arg
        for arg in node.args
    )
    return replace(node, args=args)


def shifted_in_groups(node: Call, schema: Schema) -> IRNode | None:
    """``shift``, ``diff`` or ``pct_change`` within groups, by a ``lag`` within them.
    None for any other window."""
    inner = node.args[0]
    if not isinstance(inner, Call) or not node.kwargs.get("partition_by"):
        return None
    if inner.function not in ("shift", "diff", "pct_change"):
        return None
    column = inner.args[0]
    planned = infer_expr_dtype(node, schema)
    fill = inner.kwargs.get("fill_value")
    if fill is not None and not isinstance(fill, Literal):
        fill = Literal(fill)
    options = {"n": inner.kwargs.get("periods", 1), "default": fill}
    before: IRNode = replace(node, args=(Call("lag", (column,), options),))
    if inner.function == "shift":
        return _as_planned(before, planned, schema)
    source = infer_expr_dtype(column, schema)
    if source.is_boolean():
        return _as_planned(Call("not_equal", (column, before)), planned, schema)
    column = _as_planned(column, planned, schema)
    before = _as_planned(before, planned, schema)
    if inner.function == "diff":
        return Call("subtract", (column, before))
    ratio = Call("subtract", (Call("divide", (column, before)), Literal(1)))
    return _as_planned(ratio, planned, schema)


def _as_planned(node: IRNode, planned: LazyDtype, schema: Schema) -> IRNode:
    """``node`` cast to a planned number or boolean, unless it is one."""
    if not (planned.is_numeric() or planned.is_boolean()):
        return node
    target = planned.to_pandas_dtype()
    if infer_expr_dtype(node, schema).to_pandas_dtype() == target:
        return node
    return Cast(node, target)
