"""``DataFrame.query`` and ``eval``: their text as steps on captured columns."""

from __future__ import annotations

import ast
import io
import operator
import re
import sys
import tokenize
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.capture.rows import Unsupported

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

_LOCAL = "__capture_local_"
_BINARY: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_COMPARE: dict[type, Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _source(text: str) -> str:
    """The text as Python: ``&`` is ``and`` in it, and ``@x`` a local name."""
    tokens = []
    local = False
    for kind, value, *_ in tokenize.generate_tokens(io.StringIO(text).readline):
        if kind == tokenize.OP and value == "@":
            local = True
            continue
        if kind == tokenize.OP and value in ("&", "|"):
            kind, value = tokenize.NAME, {"&": "and", "|": "or"}[value]
        elif local:
            value = _LOCAL + value
        local = False
        tokens.append((kind, value))
    return tokenize.untokenize(tokens)


def caller() -> dict[str, Any]:
    """The names that the code calling into capture sees."""
    frame = sys._getframe(1)
    while frame.f_back is not None and str(frame.f_globals.get("__name__")).startswith(
        "pandas.lazy.capture"
    ):
        frame = frame.f_back
    return {**frame.f_globals, **frame.f_locals}


def with_names(text: object, options: dict[str, Any]) -> dict[str, Any]:
    """``options`` for eager pandas, with the names of the caller in ``text``.

    It would look for them in the code that calls it, which is capture's.
    """
    names = caller()
    for given in ("global_dict", "local_dict"):
        names.update(options.get(given) or {})
    used = set(re.findall(r"[^\W\d]\w*", text)) if isinstance(text, str) else set()
    rest = {key: value for key, value in options.items() if key != "global_dict"}
    return {**rest, "local_dict": {name: names[name] for name in used & names.keys()}}


def parse(text: object) -> ast.expr:
    """The one expression in ``text``."""
    if not isinstance(text, str) or "\n" in text.strip() or "`" in text:
        raise Unsupported("a text of several lines or quoted names")
    try:
        return ast.parse(_source(text.strip()), mode="eval").body
    except (SyntaxError, tokenize.TokenError):
        raise Unsupported("not one expression") from None


def evaluate(
    node: ast.expr, columns: Mapping[Any, Any], names: Mapping[str, Any]
) -> Any:
    """What the expression gives, from the values of ``columns``."""

    def visit(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id.startswith(_LOCAL):
                name = node.id.removeprefix(_LOCAL)
                if name not in names:
                    raise Unsupported("an unknown name")
                return names[name]
            if node.id not in columns:
                raise Unsupported("a name that is not a column")
            return columns[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [visit(item) for item in node.elts]
        if isinstance(node, ast.BoolOp):
            parts = [visit(value) for value in node.values]
            both = isinstance(node.op, ast.And)
            out = parts[0]
            for part in parts[1:]:
                out = out & part if both else out | part
            return out
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                if isinstance(value, bool):
                    raise Unsupported("not of a constant")
                return ~value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Compare):
            sides = [visit(side) for side in (node.left, *node.comparators)]
            out = None
            for op, left, right in zip(node.ops, sides, sides[1:], strict=False):
                part = compare(op, left, right)
                out = part if out is None else out & part
            return out
        raise Unsupported(f"{type(node).__name__} in the text")

    def compare(op: ast.cmpop, left: Any, right: Any) -> Any:
        if isinstance(right, (list, tuple, set)) or isinstance(op, (ast.In, ast.NotIn)):
            # == a list means in it
            if isinstance(left, (list, tuple, set, str)) or isinstance(right, str):
                raise Unsupported("a list on the left, or in a text")
            found = left.isin(right)
            if isinstance(op, (ast.In, ast.Eq)):
                return found
            if isinstance(op, (ast.NotIn, ast.NotEq)):
                return ~found
        if type(op) not in _COMPARE:
            raise Unsupported("a comparison of another kind")
        return _COMPARE[type(op)](left, right)

    return visit(node)
