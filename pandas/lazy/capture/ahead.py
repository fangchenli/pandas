"""
The totals that the caller's code asks for next, to compute them together.

``df["x"].sum()`` returns a number, so its query runs before Python reaches the
next line. When it does, this reads the source of the calling function from the
call onwards and finds the other totals of the same rows::

    a = df["x"].sum()
    b = (df["y"] * 2).max()  # found, and computed with the first

The second total then finds its value kept by the rows (``Rows.aggregate``). It
is looked up by what it computes, so what is found here only decides what is
computed early, never what a call returns: source that is missing, out of date
or misread costs time, not a wrong answer.

Only straight-line code counts: nothing in or after a branch, a loop or an
early return, and no name that is assigned in between.
"""

from __future__ import annotations

import ast
import functools
import inspect
import linecache
from pathlib import Path
import sys
import textwrap
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from types import (
        CodeType,
        FrameType,
    )

_HERE = str(Path(__file__).parent)
# a longer function takes longer to parse than a query does to run
_MAX_LINES = 2_000
_MAX_TOTALS = 64

_STRAIGHT = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)
# their parts run later, more than once, or not always
_NOT_ALWAYS = (
    *(ast.Lambda, ast.IfExp, ast.BoolOp, ast.NamedExpr),
    *(ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
    *(ast.Await, ast.Yield, ast.YieldFrom),
)

OPERATORS: dict[type, str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "truediv",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}


def totals(
    reductions: frozenset[str], read: Callable[[ast.expr, Callable[[str], Any]], Any]
) -> list[tuple[Any, str]]:
    """What the calling code reduces next: ``(what read gives, function)``.

    ``read(node, lookup)`` gives the captured object of an expression, or None;
    ``len(x)`` is the function ``"len"``.
    """
    frame: FrameType | None = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_HERE):
        frame = frame.f_back
    if frame is None:
        return []
    code = frame.f_code
    try:
        found = _after(code, frame.f_lasti, reductions)
    except (OSError, SyntaxError, ValueError, RecursionError):
        return []
    if not found:
        return []
    local, shared = frame.f_locals, frame.f_globals

    def lookup(name: str) -> Any:
        return local[name] if name in local else shared.get(name)

    out = []
    for node, func in found:
        if func == "len" and lookup("len") is not None:
            continue
        value = read(node, lookup)
        if value is not None:
            out.append((value, func))
    return out


@functools.lru_cache(maxsize=512)
def _after(
    code: CodeType, instruction: int, reductions: frozenset[str]
) -> list[tuple[ast.expr, str]]:
    """The totals in straight-line code after an instruction."""
    positions = list(code.co_positions())[instruction // 2]
    parsed = _parsed(code)
    if parsed is None or None in positions:
        return []
    tree, indent = parsed
    _, end_line, _, end_col = positions
    assert end_line is not None and end_col is not None
    at = (end_line - code.co_firstlineno + 1, end_col - indent)
    block = _block_at(tree.body, at)
    found: list[tuple[ast.expr, str]] = []
    assigned: set[str] = set()
    for statement in block:
        if not isinstance(statement, _STRAIGHT):
            break
        value = statement.value
        for node in _calls(value) if value is not None else ():
            if (node.lineno, node.col_offset) < at:
                continue
            total = _total(node, reductions)
            if total is None:
                continue
            names = {n.id for n in ast.walk(total[0]) if isinstance(n, ast.Name)}
            if not names & assigned:
                found.append(total)
        if isinstance(statement, ast.Return):
            break
        assigned |= {
            n.id
            for target in getattr(statement, "targets", None) or [statement]
            for n in ast.walk(target)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
    return found[:_MAX_TOTALS]


@functools.lru_cache(maxsize=128)
def _parsed(code: CodeType) -> tuple[ast.Module, int] | None:
    """A function's source, or a module's, and the columns it was moved left."""
    if code.co_name == "<module>":
        lines = linecache.getlines(code.co_filename)
    elif code.co_name.startswith("<"):
        return None
    else:
        lines = linecache.getlines(code.co_filename)[code.co_firstlineno - 1 :]
        lines = inspect.getblock(lines)
    if not 0 < len(lines) <= _MAX_LINES:
        return None
    source = "".join(lines)
    moved = textwrap.dedent(source)
    indent = len(lines[0]) - len(moved.splitlines(keepends=True)[0])
    return ast.parse(moved), indent


def _block_at(body: list[ast.stmt], at: tuple[int, int]) -> list[ast.stmt]:
    """The statements from the innermost one at a position to its block's end."""
    for i, statement in enumerate(body):
        end = (statement.end_lineno or 0, statement.end_col_offset or 0)
        if (statement.lineno, statement.col_offset) <= at <= end:
            for name in ("body", "orelse", "finalbody"):
                inner = getattr(statement, name, None)
                if isinstance(inner, list) and (found := _block_at(inner, at)):
                    return found
            return body[i:]
    return []


def _calls(node: ast.AST) -> Iterator[ast.Call]:
    """The calls that evaluating ``node`` surely makes."""
    if isinstance(node, _NOT_ALWAYS):
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _calls(child)


def _total(node: ast.Call, reductions: frozenset[str]) -> tuple[ast.expr, str] | None:
    func = node.func
    if node.keywords:
        return None
    if isinstance(func, ast.Attribute) and not node.args and func.attr in reductions:
        return func.value, func.attr
    if isinstance(func, ast.Name) and func.id == "len" and len(node.args) == 1:
        return node.args[0], "len"
    return None


def constant(node: ast.expr) -> Any:
    """The number that a node writes out, or None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = constant(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def is_number(value: object) -> bool:
    return type(value) in (int, float) or isinstance(value, np.number)
