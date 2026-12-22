"""Totals of rows, computed together with those the calling code asks for next."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from pandas.lazy.capture import (
    ahead,
    kinds,
)
from pandas.lazy.capture.base import planned_method
from pandas.lazy.capture.reductions import (
    REDUCTIONS,
    reduce_by,
)
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
)
from pandas.lazy.capture.values import is_label

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.expr import Expr


def total_of(rows: Rows, reduced: Expr | None) -> Any:
    """One value over ``rows`` (None: how many there are).

    Totals of the same rows that the calling code asks for next are computed
    in the same query (see ``ahead``).
    """
    known = rows.has_count() if reduced is None else rows.has_value(reduced)
    if not known:
        exprs, count = [] if reduced is None else [reduced], reduced is None
        for value, func in ahead.totals(_LOOKED_FOR, _read_ahead):
            if value._rows is not rows:
                continue
            if func == "len":
                count = True
            elif isinstance(value, kinds.series):
                try:
                    exprs.append(reduce_by(rows, value._plan()[1], func))
                except Unsupported:
                    continue
        if len(exprs) + count > 1:
            try:
                rows.aggregate(exprs, with_count=count)
            except REFUSALS:
                pass  # the one asked for alone, or its own error
    return rows.count() if reduced is None else rows.aggregate([reduced])[0]


_LOOKED_FOR = frozenset(REDUCTIONS)


def _read_ahead(node: ast.expr, lookup: Callable[[str], Any]) -> Any:
    """The captured frame or column that an expression would give.

    None for whatever is not made of columns, numbers and operators. Nothing
    here runs a query, calls the user's code or records a fallback.
    """
    if isinstance(node, ast.Name):
        value = lookup(node.id)
        return value if isinstance(value, (kinds.frame, kinds.series)) else None
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        frame = _read_ahead(node.value, lookup)
        if isinstance(node, ast.Attribute):
            label: object = node.attr
            if hasattr(kinds.frame, node.attr):
                return None
        else:
            label = getattr(node.slice, "value", None)
        if not isinstance(frame, kinds.frame) or not is_label(label):
            return None
        if frame._rows is None or label not in frame._columns:
            return None
        return kinds.series(frame._session, label, frame._rows, frame._columns[label])
    if isinstance(node, ast.BinOp):
        left, op, right = node.left, node.op, node.right
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = node.left, node.comparators[0]
        op = node.ops[0]  # type: ignore[assignment]
    else:
        return None
    name = ahead.OPERATORS.get(type(op))
    if name is None:
        return None
    sides = [_operand_ahead(side, lookup) for side in (left, right)]
    if any(side is None for side in sides):
        return None
    if not isinstance(sides[0], kinds.series):
        if isinstance(node, ast.Compare):
            return None
        name, sides = f"r{name}", sides[::-1]
    if not isinstance(sides[0], kinds.series):
        return None
    try:
        return planned_method(kinds.series, f"__{name}__")(*sides)
    except REFUSALS:
        return None


def _operand_ahead(node: ast.expr, lookup: Callable[[str], Any]) -> Any:
    number = ahead.constant(node)
    if number is not None:
        return number
    if isinstance(node, ast.Name) and ahead.is_number(value := lookup(node.id)):
        return value
    value = _read_ahead(node, lookup)
    return value if isinstance(value, kinds.series) else None
