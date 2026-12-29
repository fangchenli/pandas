"""Parts that the expressions of a projection have more than once, such as
``price * (1 - discount)`` or the difference that every branch of a CASE tests."""

from __future__ import annotations

import datetime
import decimal
from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    is_row_wise,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)

if TYPE_CHECKING:
    from collections.abc import (
        Hashable,
        Iterable,
    )

# A longer list of values (of an ``isin``) is only the same as itself
_MOST_VALUES = 20
# Constants that are told apart by type and text: 1, 1.0 and True, and both zeros
_CONSTANTS = (
    str,
    bytes,
    int,
    float,
    np.generic,
    decimal.Decimal,
    datetime.date,
    datetime.time,
    datetime.timedelta,
)


def repeated_parts(
    exprs: Iterable[Expr],
) -> tuple[tuple[Expr, ...], dict[int, IRNode]]:
    """``exprs`` with one node for all parts that are the same, and by their ids the
    calls and casts that this leaves with several places. (An ``ArrayEvaluator`` with
    these computes each of them once.)"""
    one_of: dict[Hashable, IRNode] = {}
    places: dict[int, int] = {}
    seen = []  # (keys hold ids: nothing may take the place of one in memory)

    def one(node: IRNode) -> IRNode:
        merged = with_child_nodes(node, one)
        seen.append(merged)
        key = _key(merged)
        known = one_of.get(key)
        if known is None:
            known = one_of[key] = merged
            for child in child_nodes(merged) or ():
                places[id(child)] = places.get(id(child), 0) + 1
        return known

    exprs = tuple(exprs)
    if sum(isinstance(e._ir, FieldRef) for e in exprs) == len(exprs):
        return exprs, {}
    merged = []
    for expr in exprs:
        if not is_row_wise(expr._ir):
            merged.append(expr)
            continue
        ir = one(expr._ir)
        places[id(ir)] = places.get(id(ir), 0) + 1
        merged.append(expr if ir is expr._ir else Expr(ir))
    repeated: dict[int, IRNode] = {
        id(node): node
        for node in one_of.values()
        if isinstance(node, (Call, Cast)) and places[id(node)] > 1
    }
    return (tuple(merged), repeated) if repeated else (exprs, repeated)


def _key(node: IRNode) -> Hashable:
    """The same for two nodes that compute the same from the same children."""
    children = tuple(map(id, child_nodes(node) or ()))
    if isinstance(node, FieldRef):
        return FieldRef, node.name
    if isinstance(node, Literal):
        return Literal, _value_key(node.value), repr(node.dtype)
    if isinstance(node, Cast):
        return Cast, children, repr(node.target_dtype), node.rounds
    if isinstance(node, Call):
        options = tuple((k, _value_key(v)) for k, v in sorted(node.kwargs.items()))
        return Call, node.function, children, options
    return id(node)


def _value_key(value: object) -> Hashable:
    if isinstance(value, IRNode):
        return id(value)
    if isinstance(value, (tuple, list)) and len(value) <= _MOST_VALUES:
        return type(value), tuple(map(_value_key, value))
    if value is None or isinstance(value, _CONSTANTS):
        return type(value), repr(value)
    return id(value)
